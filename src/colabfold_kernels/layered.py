"""A layer stack's weights read in place.

A stack of layers run as a loop holds each parameter stacked, [layers, ...], and every layer slices its own out: under
XLA a copy kernel per group of parameters per layer, then one more for each stack or cast made of them - about fifteen
tiny launches a layer, which at AF2's small sizes is a tenth of the pass. Here the loop's body registers each slice
with the stacked array it came from (register), a kernel that takes a registered weight binds the stacked array and
indexes it by the layer inside the kernel (pallas_call), and what is derived from weights is derived once for every
layer, outside the loop (map).

Nothing changes for a weight that is not registered: every call here then is the plain one.
"""
import contextlib
import contextvars
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

_STATE = contextvars.ContextVar("layered", default=None)


class _State:
  def __init__(self, index):
    self.index = index          # s32[1]: the layer, in the loop's body
    self.entries = {}           # id(slice) -> (slice, stacked)


def _core():
  from jax._src import core
  return core


def _outer_trace(arrays):
  """The trace the stacked arrays belong to when it is not the one being traced now (a loop body's), else None."""
  core = _core()
  traces = {id(a._trace): a._trace for a in arrays if isinstance(a, core.Tracer)}
  if len(traces) > 1:
    return None
  trace = next(iter(traces.values())) if traces else core.eval_trace
  if trace is core.trace_ctx.trace or not (trace is core.eval_trace or type(trace).__name__ == "DynamicJaxprTrace"):
    return None
  return trace


@contextlib.contextmanager
def stack(index):
  """A loop body's layer: index is the layer as an s32[1] array made in the body. Yields whether weights can be
  registered (False where this jax has not the tracing interface used here: the plain path then)."""
  try:
    core = _core()
    ok = hasattr(core, "set_current_trace") and hasattr(core, "trace_ctx") and hasattr(core, "eval_trace")
  except ImportError:
    ok = False
  token = _STATE.set(_State(index) if ok else None)
  try:
    yield ok
  finally:
    _STATE.reset(token)


@contextlib.contextmanager
def suspended():
  """No layered weights inside (a transformation's own retracing, where the registered slices are not the tracers)."""
  token = _STATE.set(None)
  try:
    yield
  finally:
    _STATE.reset(token)


def active():
  return _STATE.get() is not None


def index():
  return _STATE.get().index


def outside(fn, *arrays):
  """fn(*arrays), made where the arrays were made when that is outside what is being traced now - a loop's body
  reading parameters, say: a cast of a whole stacked parameter is then made once, not in every layer."""
  try:
    trace = _outer_trace(arrays)
  except (ImportError, AttributeError):
    trace = None
  if trace is None:
    return fn(*arrays)
  with _core().set_current_trace(trace):
    return fn(*arrays)


def register(sliced, stacked, next_layer=False):
  """sliced is stacked[layer] in the current stack's body - stacked[min(layer + 1, last)] with next_layer. Ignored
  outside a stack, or where stacked was not made outside the body."""
  state = _STATE.get()
  if state is None:
    return sliced
  trace = _outer_trace([stacked])
  if trace is None:
    return sliced
  if next_layer:
    with _core().set_current_trace(trace):
      stacked = jnp.concatenate([stacked[1:], stacked[-1:]])
  state.entries[id(sliced)] = (sliced, stacked)
  return sliced


def stacked(w):
  """The stacked array w was sliced from, or None."""
  state = _STATE.get()
  entry = None if state is None or w is None else state.entries.get(id(w))
  return None if entry is None or entry[0] is not w else entry[1]


def map(fn, *ws):  # pylint: disable=redefined-builtin
  """fn(*ws), an array or a tuple of arrays. When every array in ws is a registered slice, fn is also run once on the
  stacked arrays, outside the loop, and what it returns registered: fn must treat a leading axis as jax.vmap gives
  it."""
  out = fn(*ws)
  state = _STATE.get()
  if state is None:
    return out
  stacks = [stacked(w) for w in ws]
  if any(s is None for s in stacks):
    return out
  trace = _outer_trace(stacks)
  if trace is None:
    return out
  with _core().set_current_trace(trace):
    whole = jax.vmap(fn)(*stacks)
  for o, w in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(whole)):
    state.entries[id(o)] = (o, w)
  return out


class _LayerRef:
  """A kernel's view of one layer of a stacked weight's block: indexed as the layer's own block."""

  def __init__(self, ref, layer):
    self._ref, self._layer = ref, layer

  shape = property(lambda self: tuple(self._ref.shape[1:]))
  dtype = property(lambda self: self._ref.dtype)
  ndim = property(lambda self: len(self._ref.shape) - 1)

  def _idx(self, idx):
    return (self._layer,) + (idx if isinstance(idx, tuple) else (idx,))

  def __getitem__(self, idx):
    return self._ref[self._idx(idx)]

  @property
  def at(self):
    outer = self

    class _At:
      def __getitem__(self, idx):
        return outer._ref.at[outer._idx(idx)]
    return _At()


def pallas_call(kernel, *, weights, in_specs=None, **kwargs):
  """pl.pallas_call(kernel, in_specs=in_specs, **kwargs), for a kernel whose inputs at the positions in weights are
  weights. For each of them that is a registered slice the kernel binds the stacked array instead and reads the
  layer's block of it - no slice is made. Their specs must hold whole trailing axes or blocks of them; the kernel may
  index a weight's ref, take its .at[...], .shape and .dtype."""
  plain = pl.pallas_call(kernel, **({} if in_specs is None else {"in_specs": in_specs}), **kwargs)
  weights = tuple(weights)

  def call(*args):
    stacks = {p: stacked(args[p]) for p in weights} if active() else {}
    stacks = {p: s for p, s in stacks.items() if s is not None}
    if not stacks:
      return plain(*args)

    def layered_kernel(i_ref, *refs):
      layer = i_ref[0]
      refs = list(refs)
      for p in stacks:
        refs[p] = _LayerRef(refs[p], layer)
      return kernel(*refs)

    def whole(spec, n):
      if spec.block_shape is None:  # (the whole array)
        return spec
      index_map = spec.index_map
      return pl.BlockSpec((n, *spec.block_shape), lambda *g: (0, *index_map(*g)))

    specs, args = [pl.BlockSpec()] * len(args) if in_specs is None else list(in_specs), list(args)
    for p, s in stacks.items():
      specs[p], args[p] = whole(specs[p], s.shape[0]), s
    aliases = {k + 1: v for k, v in kwargs.get("input_output_aliases", {}).items()}
    kw = {**kwargs, "input_output_aliases": aliases} if "input_output_aliases" in kwargs else kwargs
    return pl.pallas_call(layered_kernel, in_specs=[pl.BlockSpec((1,), lambda *g: (0,))] + specs, **kw)(
        index(), *args)

  return call


def jit(**jit_kwargs):
  """jax.jit(fn, **jit_kwargs), entered only outside a layer stack's body: inside it the function is traced in place,
  so the weights it is handed are still the registered slices."""
  def decorate(fn):
    jitted = jax.jit(fn, **jit_kwargs)

    @functools.wraps(fn)
    def call(*args, **kwargs):
      return fn(*args, **kwargs) if active() else jitted(*args, **kwargs)
    return call
  return decorate


def rebind(fn, args):
  """fn, for a caller that hands it through a transformation which retraces it (a custom_vjp, whose arguments inside
  are new tracers): called there, the arguments at the positions of registered slices in args are registered again,
  with the same stacked arrays."""
  state = _STATE.get()
  if state is None:
    return fn
  stacks = tuple(stacked(a) for a in args)
  if all(s is None for s in stacks):
    return fn
  layer = state.index

  @functools.wraps(fn)
  def call(*inner, **kwargs):
    inner_state = _State(layer)
    for a, s in zip(inner, stacks):
      if s is not None:
        inner_state.entries[id(a)] = (a, s)
    token = _STATE.set(inner_state)
    try:
      return fn(*inner, **kwargs)
    finally:
      _STATE.reset(token)
  return call
