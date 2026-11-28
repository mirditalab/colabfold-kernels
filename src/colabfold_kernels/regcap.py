"""A register cap for a Pallas Triton kernel: pallas_call(..., metadata={"maxnreg": "112"}).

Triton's maxnreg (ptxas's register limit for the kernel) is a module attribute, ttg.maxnreg, which XLA's Triton
pipeline honours; Pallas's triton.CompilerParams has no field for it. install() wraps the Pallas Triton lowering so a
pallas_call whose metadata names maxnreg gets the attribute on its module, and no other kernel is touched. Measured on
the A100 (packed_attention at 528 tokens): a capped kernel keeps more warps resident where Triton's own choice of
registers halved them - rows 0.90 -> 0.84 ms, columns 0.99 -> 0.92.

It wraps two jax internals (jax._src.pallas.triton.pallas_call_registration.pallas_call_lowering, also re-registered
as triton.CompilerParams' lowering rule, and its lowering.lower_jaxpr_to_triton_module) and raises if they are not
there: a cap asked for is never silently dropped.
"""
import threading

_STATE = threading.local()
_INSTALLED = False


def install():
  global _INSTALLED
  if _INSTALLED:
    return
  from jax._src.pallas.triton import pallas_call_registration as reg
  from jax._src.lib.mlir import ir
  if not (callable(getattr(reg, "pallas_call_lowering", None))
          and callable(getattr(getattr(reg, "lowering", None), "lower_jaxpr_to_triton_module", None))):
    raise RuntimeError("colabfold_kernels.regcap: this jax's Pallas Triton lowering has changed; the register cap "
                       "cannot be applied")
  lower_module, lower_call = reg.lowering.lower_jaxpr_to_triton_module, reg.pallas_call_lowering

  def lower(*args, **kwargs):
    result = lower_module(*args, **kwargs)
    cap = getattr(_STATE, "maxnreg", None)
    if cap:
      op = result.module.operation
      with op.context:
        op.attributes["ttg.maxnreg"] = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cap)
    return result

  def call(ctx, *nodes, metadata=None, **params):
    previous = getattr(_STATE, "maxnreg", None)
    _STATE.maxnreg = int(metadata["maxnreg"]) if metadata and "maxnreg" in metadata else None
    try:
      return lower_call(ctx, *nodes, metadata=metadata, **params)
    finally:
      _STATE.maxnreg = previous

  reg.lowering.lower_jaxpr_to_triton_module = lower
  reg.pallas_call_lowering = call
  # (pallas_call's GPU lowering looks the rule up by compiler-params class before the module's attribute)
  from jax._src.pallas import core as pallas_core
  from jax._src.pallas.triton import core as triton_core
  pallas_core.register_lowering_rule(triton_core.CompilerParams, call, "gpu")
  _INSTALLED = True


def metadata(maxnreg):
  """pallas_call's metadata for a register cap (None: no cap), installing the hook when one is asked for."""
  if not maxnreg:
    return None
  install()
  return {"maxnreg": str(int(maxnreg))}
