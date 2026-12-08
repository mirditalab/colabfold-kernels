"""AF3's swish-GLU transition on e4m3 tensor cores (compute capability 8.9 on), in Pallas: two kernels.

up: a row block LayerNorm'd once (e4m3 at X_SCALE), then every hidden column block: h = swish(y wa) * (y wb) * keep,
written e4m3, unscaled and saturating. down: out = x + h wo, wo e4m3 at a power-of-two scale, fp32 accumulation.
colabfold-cuda's FP8 transition (ef2/src/transf8.cuh and its fp8 down GEMM) in the same numerics.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from colabfold_kernels.fp8_tri import F8, X_SCALE, _chunk, _e4m3, _weight_scale, available, ln_rows  # noqa: F401


def supported(c, hdim, rows):
  """Power-of-two channels Triton's dot takes whole, the hidden width whole column blocks, whole row blocks."""
  # (the tiles swept on sm_120 at 256 channels and 1,024 hidden, 262,144 rows: up 128 x 64 on 4 warps, down 64 x 256 x 128)
  return _chunk(c) is not None and c <= 512 and hdim % 64 == 0 and rows % 128 == 0


def _up_kernel(x_ref, s_ref, o_ref, wa_ref, wb_ref, ia_ref, ib_ref, *rest, eps, block_n, has_keep, chunk):
  keep_ref, h_ref = rest if has_keep else (None, rest[0])
  xqs = [_e4m3(y * X_SCALE) for y in ln_rows(x_ref, s_ref, o_ref, eps, chunk)]
  ia, ib = ia_ref[...], ib_ref[...]
  keep = None if keep_ref is None else keep_ref[...][:, None].astype(jnp.float32)
  # (the weights K-contiguous, [H, C]: an e4m3 MMA takes both operands K-major)
  dot1 = lambda a, w: jax.lax.dot_general(a, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
  dot = lambda w_ref, cols: sum(dot1(xq, w_ref[cols, pl.ds(i * chunk, chunk)]) for i, xq in enumerate(xqs))

  def body(t, carry):
    cols = pl.ds(pl.multiple_of(t * block_n, block_n), block_n)
    a = dot(wa_ref, cols) * ia
    b = dot(wb_ref, cols) * ib
    h = a * jax.nn.sigmoid(a) * b
    if keep is not None:
      h = jnp.where(keep > 0, h * keep, 0.0)
    h_ref[:, cols] = _e4m3(h)
    return carry
  jax.lax.fori_loop(0, wa_ref.shape[0] // block_n, body, 0)


def _down_kernel(h_ref, w_ref, io_ref, x_ref, o_ref, *, block_k, add_input):
  def body(k, acc):
    ks = pl.ds(pl.multiple_of(k * block_k, block_k), block_k)
    return acc + jax.lax.dot_general(h_ref[:, ks], w_ref[:, ks], (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)
  acc = jnp.zeros((h_ref.shape[0], w_ref.shape[0]), jnp.float32)
  acc = jax.lax.fori_loop(0, h_ref.shape[1] // block_k, body, acc) * io_ref[...]
  if add_input:
    acc = acc + x_ref[...].astype(jnp.float32)
  o_ref[...] = acc.astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("eps", "add_input", "block_m", "block_n", "num_warps", "down_block_m",
                                             "down_block_n", "down_block_k", "down_warps", "down_stages"))
def glu_transition(x, ln_scale, ln_offset, wa, wb, wo, keep=None, *, eps=1e-5, add_input=False, block_m=None,
                   block_n=None, num_warps=4, down_block_m=64, down_block_n=256, down_block_k=128, down_warps=4,
                   down_stages=2):
  """x [..., C], wa/wb [C, H], wo [H, C], keep [...] (row scale) -> (x +) LN(x)'s swish-GLU through wo, in x's type."""
  c, hdim = x.shape[-1], wa.shape[1]
  down_block_n = min(down_block_n, _chunk(c))
  # swept on sm_120: up 128 x 64 at 256 channels, 64 x 32 at 512 (3.34 ms against the bf16 kernel's 5.54)
  block_m, block_n = (block_m or (128 if c <= 256 else 64)), (block_n or (64 if c <= 256 else 32))
  xf = x.reshape(-1, c)
  m = xf.shape[0]
  sa, sb, so = _weight_scale(wa), _weight_scale(wb), _weight_scale(wo)
  q = lambda w, s: _e4m3(w.astype(jnp.float32).T * s)      # K-contiguous
  inv = lambda v: jnp.reshape(v, (1,)).astype(jnp.float32)
  vec = lambda n: pl.BlockSpec((n,), lambda i: (0,))
  full = lambda a, b: pl.BlockSpec((a, b), lambda i: (0, 0))
  keeps = [] if keep is None else [keep.reshape(-1)]
  h = pl.pallas_call(
      functools.partial(_up_kernel, eps=eps, block_n=block_n, has_keep=keep is not None, chunk=_chunk(c)),
      grid=(m // block_m,),
      in_specs=[pl.BlockSpec((block_m, c), lambda i: (i, 0)), vec(c), vec(c), full(hdim, c), full(hdim, c), vec(1),
                vec(1)] + [pl.BlockSpec((block_m,), lambda i: (i,))] * len(keeps),
      out_specs=pl.BlockSpec((block_m, hdim), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((m, hdim), F8),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=1), name="fp8_glu_up",
  )(xf, ln_scale.astype(jnp.float32), ln_offset.astype(jnp.float32), q(wa, sa), q(wb, sb),
    inv(1.0 / (X_SCALE * sa)), inv(1.0 / (X_SCALE * sb)), *keeps)
  out = pl.pallas_call(
      functools.partial(_down_kernel, block_k=down_block_k, add_input=add_input),
      grid=(m // down_block_m, c // down_block_n),
      in_specs=[pl.BlockSpec((down_block_m, hdim), lambda i, j: (i, 0)),
                pl.BlockSpec((down_block_n, hdim), lambda i, j: (j, 0)),
                pl.BlockSpec((1,), lambda i, j: (0,)),
                pl.BlockSpec((down_block_m, down_block_n), lambda i, j: (i, j))],
      out_specs=pl.BlockSpec((down_block_m, down_block_n), lambda i, j: (i, j)),
      out_shape=jax.ShapeDtypeStruct((m, c), x.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=down_warps, num_stages=down_stages), name="fp8_glu_down",
  )(h, q(wo, so), inv(1.0 / so), xf)
  return out.reshape(x.shape)
