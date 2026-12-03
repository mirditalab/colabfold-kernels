"""What the GPUs here can run, so a caller need not work it out itself."""
import functools


def compute_capability():
  """The NVIDIA compute capability as an integer, e.g. 75, or None."""
  try:
    import jax
    cc = str(jax.devices()[0].compute_capability)
    return int(round(float(cc) * 10)) if "." in cc else int(cc)
  except Exception:
    return None


def ampere_or_newer():
  """sm_80 on: the cuBLAS projection, LayerNorm chain and single-sequence kernels (measured on the A100 and sm_120)."""
  return (compute_capability() or 0) >= 80


# the A100's tile tables on the HBM cards (164-228 KB of shared memory): the H100 r261 -21%, r1044 -15%, r261 + MSA -7%;
# B200/B300 compile-checked only; on sm_120 they lose 3-5% and on the L40S they are level
HBM_CC = (80, 90, 100, 103)


def msa_ln_chain():
  """The MSA output projection writing the transition's LayerNorm: r261 with MSA -10 to -23% on the A100, H100 and
  sm_120, +5% on the L40S (sm_89; sm_86 is the same GDDR class, not measured)."""
  return ampere_or_newer() and compute_capability() not in (86, 89)


@functools.lru_cache(maxsize=None)
def is_rocm():
  """True on an AMD GPU, where Triton tiles want other sizes than on NVIDIA."""
  import jax
  return "rocm" in (jax.default_backend() + jax.devices()[0].client.platform_version).lower()


@functools.lru_cache(maxsize=None)
def l2_cache_size():
  """The GPU's L2 in bytes, from XLA's description of it (jaxlib 0.11.2+; jax has no device attribute), or None."""
  try:
    import re
    import jax
    from jax._src.lib import xla_client
    m = re.search(rb"(\d+)B L2\$", xla_client.get_topology_for_devices(jax.devices()[:1]).serialize())
    return int(m.group(1)) if m else None
  except Exception:
    return None


@functools.lru_cache(maxsize=None)
def multiprocessor_count():
  """The first GPU's streaming multiprocessors (compute units on AMD), or None."""
  try:
    import jax
    return getattr(jax.devices()[0], "core_count", None) or None
  except Exception:
    return None


def shared_memory_limit():
  """The smallest shared memory budget across the GPUs here, or None."""
  import jax
  limits = [getattr(d, "shared_memory_per_block_optin", 0) for d in jax.local_devices()
            if d.platform == "gpu"]
  limits = [limit for limit in limits if limit]
  return min(limits) if limits else None


def dispatch(backend="auto"):
  """The mapping the fused_ops selectors read. 'auto' picks what this GPU supports."""
  cc = compute_capability()
  if backend == "auto":
    # XLA gates Pallas/Triton to sm_80+, so older NVIDIA parts take the CUDA kernels
    backend = "cuda_legacy" if cc is not None and cc < 80 else "pallas"
  return {"use_pallas": True, "kernel_backend": backend, "compute_capability": cc}
