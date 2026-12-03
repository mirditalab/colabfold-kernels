"""Inside a layer stack's body a kernel reads its weights from the stacked parameters (colabfold_kernels.layered): the
same output as from each layer's slices, and no slice of a weight left in the loop."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from colabfold_kernels import fused_ops, layered

GC = {"use_pallas": True}


def _scan(layer, x, weights, count, register):
  """layer(x, *slices) over count layers of the stacked weights, as alphafold's layer_stack runs it."""
  def body(carry, i):
    x, n = carry
    def run():
      slices = [jax.lax.dynamic_index_in_dim(w, i, 0, keepdims=False) for w in weights]
      if register:
        for s, w in zip(slices, weights):
          layered.register(s, w)
      return layer(x, *slices)
    if not register:
      return (run(), n), None
    with layered.stack(jnp.reshape(n, (1,))):
      return (run(), n + 1), None
  return jax.lax.scan(body, (x, jnp.zeros((), jnp.int32)), jnp.arange(count, dtype=jnp.int32))[0][0]


def _slices(fn, *args):
  """How many dynamic slices the compiled fn makes (each a copy kernel a layer)."""
  return jax.jit(fn).lower(*args).compile().as_text().count(" dynamic-slice(")


def _weights(rng, count, c, h):
  f = lambda *s: jnp.asarray(rng.standard_normal(s).astype(np.float32))
  return [1 + 0.1 * f(count, c), 0.1 * f(count, c), (f(count, c, h) / np.sqrt(c)).astype(jnp.bfloat16),
          (0.1 * f(count, h)).astype(jnp.bfloat16), (f(count, h, c) / np.sqrt(h)).astype(jnp.bfloat16),
          (0.1 * f(count, c)).astype(jnp.bfloat16)]


# (5,184 rows of 128 channels go to XLA's GEMMs on an A100, which take the slices)
@pytest.mark.parametrize("rows,expect", [(72 * 72, True), (300 * 64, True)])
def test_transition_reads_stacked_weights(rows, expect):
  rng = np.random.default_rng(0)
  count, c, h = 5, 128, 512
  x = jnp.asarray(rng.standard_normal((rows, c)).astype(np.float32)).astype(jnp.bfloat16)
  weights = _weights(rng, count, c, h)
  fused = fused_ops.transition(GC, x.dtype, c, h)
  layer = lambda x, *w: fused(x, *w, add_input=True)
  f_plain = lambda x, *w: _scan(layer, x, w, count, False)
  f_stacked = lambda x, *w: _scan(layer, x, w, count, True)
  np.testing.assert_array_equal(np.asarray(jax.jit(f_plain)(x, *weights), np.float32),
                                np.asarray(jax.jit(f_stacked)(x, *weights), np.float32))
  if expect:
    assert _slices(f_plain, x, *weights) > 0 and _slices(f_stacked, x, *weights) == 0


def test_gradient_is_the_plain_one():
  """The backward goes through the reference on the slices, whatever the forward read."""
  rng = np.random.default_rng(1)
  count, c, h, rows = 3, 128, 256, 64 * 90  # (past transition.SMALL_XLA: the fused kernel on every card)
  x = jnp.asarray(rng.standard_normal((rows, c)).astype(np.float32)).astype(jnp.bfloat16)
  weights = _weights(rng, count, c, h)
  fused = fused_ops.transition(GC, x.dtype, c, h)
  layer = lambda x, *w: fused(x, *w, add_input=True)
  loss = lambda register: lambda x, *w: jnp.sum(_scan(layer, x, w, count, register).astype(jnp.float32) ** 2)
  plain = jax.jit(jax.grad(loss(False), argnums=(0, 3)))(x, *weights)
  stacked = jax.jit(jax.grad(loss(True), argnums=(0, 3)))(x, *weights)
  for a, b in zip(plain, stacked):
    np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=2e-2, atol=1e-2)


def test_derived_weights_are_made_outside_the_loop():
  """layered.map: what a layer derives from its weights is derived once for every layer, and a kernel reads it."""
  from colabfold_kernels import packed_attn as pa
  rng = np.random.default_rng(2)
  count, a, heads, d, n = 4, 128, 4, 32, 72
  f = lambda *s: jnp.asarray(rng.standard_normal(s).astype(np.float32))
  x = f(n * n, a).astype(jnp.bfloat16)
  weights = [1 + 0.1 * f(count, a), 0.1 * f(count, a)] + [(f(count, a, heads, d) / np.sqrt(a)).astype(jnp.bfloat16)
                                                         for _ in range(4)]

  def layer(x, scale, offset, *slots):
    w = layered.map(lambda *ws: jnp.stack(ws).reshape(-1, a, heads * d), *slots)
    p, _ = pa.ln_projection(x, scale, offset, w)
    return (x.astype(jnp.float32) + 0.01 * p[:, :a].astype(jnp.float32)).astype(x.dtype)

  f_plain = lambda x, *w: _scan(layer, x, w, count, False)
  f_stacked = lambda x, *w: _scan(layer, x, w, count, True)
  np.testing.assert_array_equal(np.asarray(jax.jit(f_plain)(x, *weights), np.float32),
                                np.asarray(jax.jit(f_stacked)(x, *weights), np.float32))
  assert _slices(f_stacked, x, *weights) == 0
  assert _slices(f_plain, x, *weights) > 0
