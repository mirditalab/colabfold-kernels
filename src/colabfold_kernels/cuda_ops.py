"""colabfold_cuda_kernels' sm_80+ AF2 kernels other than the attention (cuda_attn): CckMsaTransition and the triangle
multiplication's two sides (CckTriMulIn, CckTriMulOut)."""
import ctypes
import functools

import jax
import jax.numpy as jnp
import numpy as np

MSA_TRANSITION = "CckMsaTransition"
TRIMUL_IN, TRIMUL_OUT = "CckTriMulIn", "CckTriMulOut"
TRI_ATTN_IN = "CckTriAttnIn"
# a local build of the library, for development: set before the first call
LIB = None
# cuBLASLt's workspace a call
_WORKSPACE = 32 << 20


@functools.lru_cache(maxsize=None)
def available(kernel, target):
  """True once colabfold_cuda_kernels' target is registered: NVIDIA, compute capability 8.0 on."""
  from colabfold_kernels.device import compute_capability, is_rocm
  cc = compute_capability()
  if cc is None or cc < 80 or is_rocm():
    return False
  try:
    if LIB is None:
      import colabfold_cuda_kernels as cck
      path = cck.library_path(kernel, cc)
    else:
      path = LIB
    lib = ctypes.cdll.LoadLibrary(path)
    for t in (target,) if isinstance(target, str) else target:
      jax.ffi.register_ffi_target(t, jax.ffi.pycapsule(getattr(lib, t)), platform="CUDA")
  except (ImportError, FileNotFoundError, KeyError, OSError, AttributeError):
    return False
  return True


def msa_transition_supported(c, hdim, m, dtypes):
  return c == 256 and hdim == 1024 and m >= 16_384 and all(d == jnp.bfloat16 for d in dtypes)


def msa_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, y=None, *, eps):
  """x + ReLU(LN(x) w1 + b1) w2 + b2 for bf16 x [M, 256], in place: a LayerNorm and two cuBLASLt GEMMs, the bias and
  ReLU in the first's epilogue, the bias and the residual in the second's. y: LN(x) already made (bf16), the LayerNorm
  then skipped."""
  m = x.shape[0]
  y = jnp.zeros((0,), jnp.bfloat16) if y is None else y.reshape(m, 256).astype(jnp.bfloat16)
  return jax.ffi.ffi_call(MSA_TRANSITION, (jax.ShapeDtypeStruct(x.shape, x.dtype),
                                           jax.ShapeDtypeStruct((m, 256), jnp.bfloat16),
                                           jax.ShapeDtypeStruct((m, 1024), jnp.bfloat16),
                                           jax.ShapeDtypeStruct((_WORKSPACE,), jnp.uint8)),
                          input_output_aliases={0: 0}, vmap_method="sequential")(
      x, y, ln_scale.astype(jnp.float32), ln_offset.astype(jnp.float32), w1, b1, w2, b2, eps=np.float32(eps))[0]


# below this length the Pallas kernels: the input kernel's 128-row blocks leave most of the A100 idle (72 residues: 41
# blocks on 108 SMs) and a call's weight tiling costs more than the kernels save (72: 70 against 63 us a call; 96: 68
# against 73)
# - and since the Pallas kernels' later tuning they are the faster pair to 512 (264 tokens: 167 us against these kernels'
# 184; level by 528)
TRIMUL_MIN_N = 512
# the triangle attention's projection, and with it CckAttention for the triangle: from 768 tokens. Below, the Pallas
# attention on ln_projection's seq_minor layout is the faster pair (folds at 261 / 522 residues: 276 against 284 ms,
# 1052 against 1064); at 1,048 tokens CckAttention is 5.01 ms a call against 5.20
TRI_ATTN_MIN_N = 768


def trimul_supported(cz, ci, n, dtype):
  """AF2's 128-channel triangle on a bf16 pair whose length is a multiple of 8 (ColabFold pads it to 8)."""
  return cz == 128 and ci == 128 and n % 8 == 0 and n >= TRIMUL_MIN_N and dtype == jnp.bfloat16


def trimul_available():
  return available("trimul", (TRIMUL_IN, TRIMUL_OUT))


def trimul_in(x, ln_scale, ln_offset, wp, bp, wg, bg, wgl, bgl, mask, *, eps):
  """x [n, n, 128] bf16 -> left, right [128, n, n] bf16 (mask * (LN(x) wp + bp) * sigmoid(LN(x) wg + bg), its halves)
  and t2 [n, n, 128] f16, the output gate LN(x) wgl + bgl before its sigmoid."""
  n, c = x.shape[0], x.shape[2]
  f16, f32 = lambda t: t.astype(jnp.float16), lambda t: t.astype(jnp.float32)
  # the kernel's weight stages, each [c, 16] contiguous: step j < 16 a tile of the projection (left channels 8j..8j+7,
  # then right's) and one of the gate the same, steps 16..19 the gating linear's columns 32i..32i+31 as two tiles
  ab = lambda w: f16(w).reshape(c, 2, 16, 8).transpose(2, 0, 1, 3).reshape(16, c, 16)
  wt = jnp.concatenate([jnp.stack([ab(wp), ab(wg)], 1),
                        f16(wgl).reshape(c, 4, 2, 16).transpose(1, 2, 0, 3)]).reshape(-1)
  return jax.ffi.ffi_call(TRIMUL_IN, (jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                                      jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                                      jax.ShapeDtypeStruct((n, n, c), jnp.float16)), vmap_method="sequential")(
      x, mask, f32(ln_scale), f32(ln_offset), wt, f32(bp), f32(bg), f32(bgl),
      eps=np.float32(eps))


def trimul_out(prod, t2, x, ln_scale, ln_offset, wo, bo, *, eps, add_input):
  """(x +) (LN(prod^T) wo + bo) * sigmoid(t2): prod [128, n, n] bf16 (the contraction, channel major) -> [n, n, 128]
  bf16; with add_input in place of x."""
  return jax.ffi.ffi_call(TRIMUL_OUT, jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
                          input_output_aliases={2: 0} if add_input else {}, vmap_method="sequential")(
      prod.astype(jnp.bfloat16), t2, x, ln_scale.astype(jnp.float32), ln_offset.astype(jnp.float32),
      wo.astype(jnp.float16).reshape(-1, 8, 16).transpose(1, 0, 2).reshape(-1), bo.astype(jnp.float32),
      eps=np.float32(eps), add_input=bool(add_input))


def tri_attn_in_supported(a, heads, key_dim, n, dtype):
  """The triangle attention's projection: 128 channels, 32-wide heads (up to 16), a bf16 pair a multiple of 8 long."""
  return (a == 128 and key_dim == 32 and heads * key_dim == 128 and n % 8 == 0 and n >= TRI_ATTN_MIN_N
          and dtype == jnp.bfloat16)


def tri_attn_in_available():
  return available("tri_attn_in", TRI_ATTN_IN)


def tri_attn_in(x, ln_scale, ln_offset, w, wb, *, eps, column):
  """LN(x) for x [n, n, 128] bf16 -> p [n, n, 4, H, 32] f16 (q, k, v, gate: w [128, 4, H, 32]) and the pair bias
  LN(x) wb [128, H] as CckAttention takes it (cuda_attn.attention's bias_log2): f16, scaled by log2(e), [H, n, ld] -
  [h, i, j] from pair row (i, j), or from (j, i) with column; ld n, or n padded to 64 (unwritten) from SMALL_N tokens."""
  n, a = x.shape[0], x.shape[2]
  heads, kd = w.shape[2], w.shape[3]
  wb = jnp.pad(wb.astype(jnp.float16), ((0, 0), (0, 16 - heads)))
  from colabfold_kernels.cuda_attn import SMALL_N
  # rows padded to 64 keys from SMALL_N on, as cuda_attn pads them (left unwritten: CckAttention reads no key from n on): unpadded, the A100's
  # attention at 528 tokens is 3% slower
  ld = -(-n // 64) * 64 if n >= SMALL_N else n
  p, bias = jax.ffi.ffi_call(TRI_ATTN_IN, (jax.ShapeDtypeStruct((n, n, 4, heads, kd), jnp.float16),
                                           jax.ShapeDtypeStruct((heads, n, ld), jnp.float16)), vmap_method="sequential")(
      x, ln_scale.astype(jnp.float32), ln_offset.astype(jnp.float32), w.astype(jnp.float16).reshape(-1), wb.reshape(-1),
      eps=np.float32(eps), column=bool(column))
  return p, bias

