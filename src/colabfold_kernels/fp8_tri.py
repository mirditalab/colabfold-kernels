"""The triangle multiplication's projection and contraction on e4m3 tensor cores (compute capability 8.9 on), in Pallas.

project: LN(x) -> e4m3 at X_SCALE, times the projection and gate weights each e4m3 at a power-of-two scale, fp32
accumulators scaled back; left/right = mask * proj * sigmoid(gate), written e4m3 (unscaled, saturating) as channel-major
planes [ci, rows, k] whose last axis is the one the contraction sums over (the pair read transposed for incoming edges).
contract: out[c, i, j] = sum_k a[c, i, k] b[c, j, k], e4m3 operands, fp32 accumulation, bf16 out.

colabfold-cuda's FP8 triangle (ef2/src/fp8tri.cu, af3's fp8 forms) in the same numerics: LayerNorm'd rows at a scale of
16, weights at 2^floor(log2(448 / max|w|)), the gated planes unscaled.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

F8 = jnp.float8_e4m3fn
E4M3_MAX = 448.0
X_SCALE = 16.0          # the LayerNorm'd rows' scale (colabfold-cuda's XN_SCALE: a LayerNorm keeps them near +-5)


def available():
  """An NVIDIA card with 8-bit MMAs: compute capability 8.9 on."""
  from colabfold_kernels.device import compute_capability, is_rocm
  cc = compute_capability()
  return cc is not None and cc >= 89 and not is_rocm()


def supported(n, channels, ci):
  """Whole tiles: the pair's length a multiple of 64 (the row and K tiles), the channels a power of two from 32 or
  whole 128-channel chunks to 512 (OpenDDE's 384), the hidden width whole column blocks."""
  return n % 64 == 0 and _chunk(channels) is not None and channels <= 512 and ci % 64 == 0


def _chunk(c):
  """The piece a row is read in: all of it at a power of two, else 128 channels (Triton's blocks are powers of two)."""
  if c & (c - 1) == 0 and c >= 32:
    return c
  return 128 if c % 128 == 0 else None


def ln_rows(x_ref, s_ref, o_ref, eps, chunk):
  """A row block's LayerNorm in float32, as chunk-wide pieces of its channels (the statistics over all of them)."""
  k = x_ref.shape[-1]
  parts = [x_ref[:, pl.ds(i * chunk, chunk)].astype(jnp.float32) for i in range(k // chunk)]
  mean = sum(jnp.sum(p, axis=1, keepdims=True) for p in parts) / k
  var = sum(jnp.sum((p - mean) ** 2, axis=1, keepdims=True) for p in parts) / k
  rstd = jax.lax.rsqrt(var + eps)
  return [(p - mean) * rstd * s_ref[pl.ds(i * chunk, chunk)][None, :] + o_ref[pl.ds(i * chunk, chunk)][None, :]
          for i, p in enumerate(parts)]


def _e4m3(x):
  return jnp.clip(x, -E4M3_MAX, E4M3_MAX).astype(F8)


def _weight_scale(w):
  """A power of two taking max|w| to at most 448 (exact to undo)."""
  m = jnp.maximum(jnp.max(jnp.abs(w.astype(jnp.float32))), 1e-30)
  return jnp.exp2(jnp.floor(jnp.log2(E4M3_MAX / m)))


def _proj_kernel(x_ref, s_ref, o_ref, wp_ref, wg_ref, bp_ref, bg_ref, m_ref, ip_ref, ig_ref, l_ref, r_ref, *, eps,
                 block_n, fp8, chunk):
  # a row block normed once, then every column block of both halves from it
  ys = ln_rows(x_ref, s_ref, o_ref, eps, chunk)
  xqs = [_e4m3(y * X_SCALE) if fp8 else y.astype(wp_ref.dtype) for y in ys]
  keep = m_ref[...][:, None].astype(jnp.float32)
  ip, ig = ip_ref[...], ig_ref[...]
  # (the weights K-contiguous, [2 ci, K]: an e4m3 MMA takes both operands K-major)
  dot1 = lambda a, w: jax.lax.dot_general(a, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
  dot = lambda w_ref, cols: sum(dot1(xq, w_ref[cols, pl.ds(i * chunk, chunk)]) for i, xq in enumerate(xqs))
  ci = l_ref.shape[0]
  for half, out_ref in ((0, l_ref), (1, r_ref)):
    def body(t, carry, half=half, out_ref=out_ref):
      cols = pl.ds(pl.multiple_of(half * ci + t * block_n, block_n), block_n)
      p = dot(wp_ref, cols) * ip + bp_ref[cols][None, :].astype(jnp.float32)
      g = dot(wg_ref, cols) * ig + bg_ref[cols][None, :].astype(jnp.float32)
      # a row keep leaves out is zeros, by a select: padding may hold anything (NaN included)
      v = jnp.where(keep > 0, keep * p * jax.nn.sigmoid(g), 0.0)
      out_ref[pl.ds(pl.multiple_of(t * block_n, block_n), block_n), :] = (_e4m3(v) if fp8 else v.astype(out_ref.dtype)).T
      return carry
    jax.lax.fori_loop(0, ci // block_n, body, 0)


@functools.partial(jax.jit, static_argnames=("eps", "transpose", "block_m", "block_n", "num_warps", "fp8"))
def project(x, ln_scale, ln_offset, wp, bp, wg, bg, mask, *, eps=1e-5, transpose=False, block_m=None, block_n=None,
            num_warps=4, fp8=True):
  """x [A, B, K] (the pair), mask [A, B] -> left, right e4m3 [ci, A, B] (transpose: [ci, B, A], the pair read along
  its columns), each plane's last axis the contraction's."""
  A, B, K = x.shape
  ci = wp.shape[1] // 2
  # swept on sm_120, 512 tokens: 64 x 64 tiles at 256 channels; at 512 (IntelliFold-2) 64 x 32
  block_m, block_n = block_m or 64, block_n or (64 if K <= 256 else 32)
  if fp8:
    sp, sg = _weight_scale(wp), _weight_scale(wg)
    wp8 = _e4m3(wp.astype(jnp.float32).T * sp)
    wg8 = _e4m3(wg.astype(jnp.float32).T * sg)
    ip, ig = (jnp.reshape(1.0 / (X_SCALE * v), (1,)).astype(jnp.float32) for v in (sp, sg))
  else:
    # the same kernel in x's half type: the planes in it, no scales
    wp8, wg8 = wp.astype(x.dtype).T, wg.astype(x.dtype).T
    ip = ig = jnp.ones((1,), jnp.float32)
  odt = F8 if fp8 else x.dtype
  vec = lambda n: pl.BlockSpec((n,), lambda a, b: (0,))
  wspec = pl.BlockSpec((2 * ci, K), lambda a, b: (0, 0))
  if transpose:
    # block_m rows down column b: out[c, b, a-block]
    grid = (A // block_m, B)
    xspec = pl.BlockSpec((block_m, None, K), lambda a, b: (a, b, 0))
    mspec = pl.BlockSpec((block_m, None), lambda a, b: (a, b))
    ospec = pl.BlockSpec((ci, None, block_m), lambda a, b: (0, b, a))
    out_shape = jax.ShapeDtypeStruct((ci, B, A), odt)
  else:
    grid = (A, B // block_m)
    xspec = pl.BlockSpec((None, block_m, K), lambda a, b: (a, b, 0))
    mspec = pl.BlockSpec((None, block_m), lambda a, b: (a, b))
    ospec = pl.BlockSpec((ci, None, block_m), lambda a, b: (0, a, b))
    out_shape = jax.ShapeDtypeStruct((ci, A, B), odt)
  return pl.pallas_call(
      functools.partial(_proj_kernel, eps=eps, block_n=block_n, fp8=fp8, chunk=_chunk(K)), grid=grid,
      in_specs=[xspec, vec(K), vec(K), wspec, wspec, vec(2 * ci), vec(2 * ci), mspec, vec(1), vec(1)],
      out_specs=[ospec, ospec], out_shape=[out_shape, out_shape],
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=1), name="fp8_tri_project",
  )(x, ln_scale.astype(jnp.float32), ln_offset.astype(jnp.float32), wp8, wg8, bp, bg, mask, ip, ig)


def _contract_kernel(a_ref, b_ref, o_ref, *, block_k):
  def body(k, acc):
    ks = pl.ds(pl.multiple_of(k * block_k, block_k), block_k)
    return acc + jax.lax.dot_general(a_ref[:, ks], b_ref[:, ks], (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)
  acc = jnp.zeros((a_ref.shape[0], b_ref.shape[0]), jnp.float32)
  acc = jax.lax.fori_loop(0, a_ref.shape[1] // block_k, body, acc)
  o_ref[...] = acc.astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("block_m", "block_n", "block_k", "num_warps", "num_stages", "out_dtype"))
def contract(a, b, *, block_m=64, block_n=64, block_k=64, num_warps=4, num_stages=3, out_dtype=jnp.bfloat16):
  """out[c, i, j] = sum_k a[c, i, k] b[c, j, k]: a [C, I, K], b [C, J, K] e4m3 -> [C, I, J]."""
  C, I, K = a.shape
  J = b.shape[1]
  return pl.pallas_call(
      functools.partial(_contract_kernel, block_k=block_k), grid=(C, I // block_m, J // block_n),
      in_specs=[pl.BlockSpec((None, block_m, K), lambda c, i, j: (c, i, 0)),
                pl.BlockSpec((None, block_n, K), lambda c, i, j: (c, j, 0))],
      out_specs=pl.BlockSpec((None, block_m, block_n), lambda c, i, j: (c, i, j)),
      out_shape=jax.ShapeDtypeStruct((C, I, J), out_dtype),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages), name="fp8_tri_contract",
  )(a, b)


def ref_project(x, ln_scale, ln_offset, wp, bp, wg, bg, mask, *, eps=1e-5, transpose=False, **_):
  """The same in float32, no rounding."""
  if transpose:
    x, mask = jnp.swapaxes(x, 0, 1), mask.T
  x = x.astype(jnp.float32)
  mean = x.mean(-1, keepdims=True)
  y = (x - mean) * jax.lax.rsqrt(((x - mean) ** 2).mean(-1, keepdims=True) + eps) * ln_scale + ln_offset
  v = mask[..., None] * (y @ wp.astype(jnp.float32) + bp) * jax.nn.sigmoid(y @ wg.astype(jnp.float32) + bg)
  ci = wp.shape[1] // 2
  return jnp.moveaxis(v[..., :ci], -1, 0), jnp.moveaxis(v[..., ci:], -1, 0)


def ref_contract(a, b, **_):
  return jnp.einsum('cik,cjk->cij', a.astype(jnp.float32), b.astype(jnp.float32))
