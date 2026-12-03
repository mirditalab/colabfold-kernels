"""A register cap for a Pallas Triton kernel: pallas_call(..., metadata={"maxnreg": "112"}).

Sets ttg.maxnreg, which Pallas's CompilerParams cannot, by wrapping jax internals; if they have moved a kernel runs
uncapped.
"""
import threading

_STATE = threading.local()
_INSTALLED = False


def install():
  """Wraps the lowering once; False where this jax has no pallas_call metadata or its internals have moved."""
  global _INSTALLED
  if _INSTALLED:
    return True
  try:
    from jax._src.pallas.triton import pallas_call_registration as reg
    from jax._src.lib.mlir import ir
  except ImportError:
    return False
  import inspect
  from jax.experimental import pallas as pl
  if not ("metadata" in inspect.signature(pl.pallas_call).parameters
          and callable(getattr(reg, "pallas_call_lowering", None))
          and callable(getattr(getattr(reg, "lowering", None), "lower_jaxpr_to_triton_module", None))):
    return False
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
  return True


def metadata(maxnreg):
  """pallas_call's keyword arguments for a register cap ({} for none: jax before 0.7 has no metadata), installing the
  hook when one is asked for."""
  if not maxnreg or not install():
    return {}
  return {"metadata": {"maxnreg": str(int(maxnreg))}}
