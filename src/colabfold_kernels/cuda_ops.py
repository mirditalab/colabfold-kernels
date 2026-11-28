"""colabfold_cuda_kernels' sm_80+ AF2 kernels other than the attention (cuda_attn): CckMsaTransition."""
import ctypes
import functools

import jax
import jax.numpy as jnp
import numpy as np

MSA_TRANSITION = "CckMsaTransition"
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
    import colabfold_cuda_kernels as cck
    lib = ctypes.cdll.LoadLibrary(cck.library_path(kernel, cc))
    jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(lib, target)), platform="CUDA")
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
