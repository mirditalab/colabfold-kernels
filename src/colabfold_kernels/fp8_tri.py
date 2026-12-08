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


def _ln_cols(xt_ref, s_ref, o_ref, eps, chunk):
  """ln_rows for a channel-major block [C, bm]: the rows are its columns, read in chunk-channel pieces, transposed."""
  k = xt_ref.shape[0]
  parts = [xt_ref[pl.ds(i * chunk, chunk), :].astype(jnp.float32).T for i in range(k // chunk)]
  mean = sum(jnp.sum(p, axis=1, keepdims=True) for p in parts) / k
  var = sum(jnp.sum((p - mean) ** 2, axis=1, keepdims=True) for p in parts) / k
  rstd = jax.lax.rsqrt(var + eps)
  return [(p - mean) * rstd * s_ref[pl.ds(i * chunk, chunk)][None, :] + o_ref[pl.ds(i * chunk, chunk)][None, :]
          for i, p in enumerate(parts)]


def _epi_kernel(xcm_ref, x_ref, is_ref, io_ref, ls_ref, lo_ref, wo_ref, bo_ref, wg_ref, bg_ref, so_ref, sg_ref, *rest, eps,
                block_n, chunk_c, chunk_a, has_keep, add_input, fp8):
  keep_ref, out_ref = rest if has_keep else (None, rest[0])
  # both inputs' rows normed once, here (no statistics pass), then every output column block from them
  q8 = lambda y: _e4m3(y * X_SCALE) if fp8 else y.astype(wo_ref.dtype)
  aq = [q8(y) for y in _ln_cols(xcm_ref, ls_ref, lo_ref, eps, chunk_c)]
  xq = [q8(y) for y in ln_rows(x_ref, is_ref, io_ref, eps, chunk_a)]
  dot1 = lambda a, w: jax.lax.dot_general(a, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
  so, sg = so_ref[...], sg_ref[...]
  keep = None if keep_ref is None else keep_ref[...][:, None].astype(jnp.float32)

  def body(t, carry):
    cols = pl.ds(pl.multiple_of(t * block_n, block_n), block_n)
    o = sum(dot1(q, wo_ref[cols, pl.ds(i * chunk_c, chunk_c)]) for i, q in enumerate(aq)) * so
    g = sum(dot1(q, wg_ref[cols, pl.ds(i * chunk_a, chunk_a)]) for i, q in enumerate(xq)) * sg
    v = (o + bo_ref[cols][None, :].astype(jnp.float32)) * jax.nn.sigmoid(g + bg_ref[cols][None, :].astype(jnp.float32))
    if keep is not None:
      # a row keep leaves out is the contraction's unwritten padding: zeros, by a select, whatever it holds
      v = jnp.where(keep > 0, v, 0.0)
    if add_input:
      v = v + x_ref[:, cols].astype(jnp.float32)
    out_ref[:, cols] = v.astype(out_ref.dtype)
    return carry
  jax.lax.fori_loop(0, out_ref.shape[1] // block_n, body, 0)


def bf16_epilogue_wins(c, ca):
  """Where the same row-owning epilogue in bfloat16 beats trimul_epilogue_ln (its statistics pass included), measured
  at 512 tokens: the A100 at 128 channels 0.308 against 0.395 ms and at 256 0.820 against 1.022 (512: 4.46 against
  2.88, no); a GH200 at 128 0.154 against 0.190 (256: 0.409 against Hopper's Mosaic kernel's 0.382, no)."""
  from colabfold_kernels.device import compute_capability, is_rocm
  cc = compute_capability()
  if is_rocm() or c & (c - 1) or ca & (ca - 1):
    return False
  return cc == 80 and max(c, ca) <= 256 or cc == 90 and max(c, ca) <= 128


def epilogue_supported(rows, c, ca, o):
  """The epilogue's widths: c and ca as the projection's channels (_chunk), o whole column blocks, whole row blocks."""
  return rows % 64 == 0 and _chunk(c) is not None and _chunk(ca) is not None and max(c, ca) <= 512 and o % 64 == 0


@functools.partial(jax.jit, static_argnames=("eps", "add_input", "block_m", "block_n", "num_warps", "fp8"))
def epilogue(x_cm, x, in_scale, in_offset, ln_scale, ln_offset, wo, bo, wg, bg, keep=None, *, eps=1e-5,
             add_input=False, block_m=None, block_n=None, num_warps=4, fp8=True):
  """tri_mul.trimul_epilogue_ln on e4m3 MMAs: (x +) (LN(x_cm^T) wo + bo) * sigmoid(LN(x) wg + bg), x_cm [c, M] (the
  contraction's output), x [M, ca] the module's raw input, wo [c, o], wg [ca, o]; keep [M] zeroes the rows it leaves out."""
  c, m = x_cm.shape
  ca, o = x.shape[1], wo.shape[1]
  # swept on sm_120 at 512 tokens: 64 x 64 to 256 channels (256: 0.339 ms against row statistics + the bf16 kernel's
  # 0.642), 32 x 128 at 512 (1.38 against 1.85)
  wide = max(c, ca) > 256
  if fp8:
    tiles = (32, 128) if wide else (64, 64)
  else:
    # bf16_epilogue_wins' tiles, swept there: A100 128 channels 128 x 64, 256 64 x 128; GH200 128 64 x 32
    from colabfold_kernels.device import compute_capability
    tiles = (64, 32) if compute_capability() == 90 else (128, 64) if max(c, ca) <= 128 else (64, 128)
  block_m, block_n = block_m or tiles[0], min(block_n or tiles[1], o)
  if fp8:
    so, sg = _weight_scale(wo), _weight_scale(wg)
    wo8 = _e4m3(wo.astype(jnp.float32).T * so)       # K-contiguous, [o, c]
    wg8 = _e4m3(wg.astype(jnp.float32).T * sg)
    inv = lambda v: jnp.reshape(1.0 / (X_SCALE * v), (1,)).astype(jnp.float32)
  else:
    # the same kernel in x's half type, no scales
    so = sg = jnp.float32(1.0 / X_SCALE)
    wo8, wg8 = wo.astype(x.dtype).T, wg.astype(x.dtype).T
    inv = lambda v: jnp.ones((1,), jnp.float32)
  vec = lambda n: pl.BlockSpec((n,), lambda i: (0,))
  full = lambda a, b: pl.BlockSpec((a, b), lambda i: (0, 0))
  keeps = [] if keep is None else [keep.reshape(-1)]
  zero = lambda n: jnp.zeros((n,), jnp.float32)
  bo = zero(o) if bo is None else bo
  bg = zero(o) if bg is None else bg
  return pl.pallas_call(
      functools.partial(_epi_kernel, eps=eps, block_n=block_n, chunk_c=_chunk(c), chunk_a=_chunk(ca),
                        has_keep=keep is not None, add_input=add_input, fp8=fp8),
      grid=(m // block_m,),
      in_specs=[pl.BlockSpec((c, block_m), lambda i: (0, i)), pl.BlockSpec((block_m, ca), lambda i: (i, 0)),
                vec(ca), vec(ca), vec(c), vec(c), full(o, c), vec(o), full(o, ca), vec(o), vec(1), vec(1)]
               + [pl.BlockSpec((block_m,), lambda i: (i,))] * len(keeps),
      out_specs=pl.BlockSpec((block_m, o), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((m, o), x.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=1), name="fp8_tri_epilogue",
  )(x_cm, x, in_scale.astype(jnp.float32), in_offset.astype(jnp.float32), ln_scale.astype(jnp.float32),
    ln_offset.astype(jnp.float32), wo8, bo, wg8, bg, inv(so), inv(sg), *keeps)
