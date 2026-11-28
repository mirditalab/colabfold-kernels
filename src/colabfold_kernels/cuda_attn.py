"""packed_attention's sm_80+ CUDA kernel (colabfold_cuda_kernels' CckAttention): 32-wide heads, gated, f16 projection.

The Triton kernel spends ~1.4x the instructions a score of a hand-scheduled one on the A100 (the f16 row maximum, the
rescale, the address arithmetic), which no tile choice recovers; this kernel reads the same packed projection in
place and runs two query tiles a warp, two batches a block sharing the bias tile, and a speculative softmax.

It reads the key mask itself, only in the key tiles from a batch's first masked key on (ColabFold masks padding, at
the end). A batch with no key (padding) attends over all of them instead of averaging, which only padding sees; with
trim it gives zeros, as packed_attention's trim does.
"""
import ctypes
import functools

import jax
import numpy as np
import jax.numpy as jnp

from colabfold_kernels.tri_flash import LOG2E

TARGET = "CckAttention"
# the kernel's single-launch form below this many tokens (attention.cu's SMALL_N): it reads the bias in bf16
SMALL_N = 256
# a local build of the library, for development: set before the first call
LIB = None


@functools.lru_cache(maxsize=None)
def available():
  """True once CckAttention is registered: NVIDIA, compute capability 8.0 on."""
  from colabfold_kernels.device import compute_capability, is_rocm
  cc = compute_capability()
  if cc is None or cc < 80 or is_rocm():
    return False
  path = LIB
  if path is None:
    try:
      import colabfold_cuda_kernels as cck
      path = cck.library_path("attention", cc)
    except (ImportError, FileNotFoundError, KeyError):
      return False
  try:
    lib = ctypes.cdll.LoadLibrary(path)
    jax.ffi.register_ffi_target(TARGET, jax.ffi.pycapsule(getattr(lib, TARGET)), platform="CUDA")
  except (OSError, AttributeError):
    return False
  return True


def supported(p, kv, half, fp8, column):
  """32-wide gated heads from an f16 projection, and enough batches to fill the A100 two a block (a single-sequence
  MSA row is one batch, which the Triton kernel's grid spreads wider)."""
  X, Y, G, H, D = p.shape
  return (half and kv is None and not fp8 and G == 4 and D == 32 and p.dtype == jnp.float16
          and (Y if column else X) >= 64)


def _limit(kmask):
  """trim's query limit: past the last key any batch lets through."""
  s = kmask.shape[1]
  return (s - jnp.argmax(kmask.any(axis=0)[::-1])).astype(jnp.int32).reshape(1) * kmask.any().astype(jnp.int32)


def attention(p, bias, kmask, gate_bias, *, sm_scale, column, out_dtype, trim=False, bias_log2=False):
  """p [X, Y, 4, H, 32] f16; bias [H, S, S] or None; kmask [batches, S] bool; gate_bias [H, 32].
  trim (packed_attention's): a batch with no key and every query past the longest batch's keys give zeros.
  bias_log2: the bias is already the kernel's own, f16 scaled by log2(e) with rows a multiple of 8 (cuda_ops.tri_attn_in)."""
  from colabfold_kernels.packed_attn import split_kmask
  kmask = split_kmask(kmask)[0]
  X, Y, _, H, D = p.shape
  s = X if column else Y
  if bias is None:
    b = jnp.zeros((0,), jnp.float16)
  elif bias_log2:
    if bias.dtype != jnp.float16 or bias.shape[2] % 8:
      raise ValueError(f"bias_log2 wants an f16 bias with rows a multiple of 8, got {bias.dtype} {bias.shape}")
    b = bias
  elif s < SMALL_N and bias.dtype == jnp.bfloat16:
    # as given: the kernel takes it into the log2 domain itself (its conversion here would be a launch of its own,
    # which is what a small call costs); rows of 8 for its 16-byte copies, which ColabFold's lengths already are
    b = bias if s % 8 == 0 else jnp.pad(bias, ((0, 0), (0, 0), (0, -s % 8)))
  else:
    # rows padded to 64 keys: a key block's slice of the bias does not straddle one more 32-byte sector
    sp = -(-s // 64) * 64
    b = jnp.pad((bias.astype(jnp.float32) * LOG2E).astype(jnp.float16), ((0, 0), (0, 0), (0, sp - s)))
  nb = Y if column else X
  # the second output is the kernel's workspace: each batch's last unmasked and first masked key, and a flag
  return jax.ffi.ffi_call(TARGET, (jax.ShapeDtypeStruct((X, Y, H, D), out_dtype),
                                   jax.ShapeDtypeStruct((2 * nb + 2,), jnp.int32)), vmap_method="sequential")(
      p, b, kmask, _limit(kmask) if trim else jnp.zeros((1,), jnp.int32), gate_bias.astype(jnp.float32).reshape(-1),
      scale=np.float32(sm_scale), column=bool(column), trim=bool(trim))[0]
