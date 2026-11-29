"""small.py: a few rows against wide weights (a single sequence's MSA track), a weight's columns split over the grid."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from colabfold_kernels import fused_ops, layered, packed_attn as pa, small, transition as t
from colabfold_kernels.device import compute_capability

pytestmark = pytest.mark.skipif(compute_capability() != 80, reason="the small kernels run on the A100")
GC = {"use_pallas": True}
B = jnp.bfloat16


def _f(rng, *s):
  return jnp.asarray(rng.standard_normal(s).astype(np.float32))


def _close(a, b, tol):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  assert np.abs(a - b).max() <= tol * max(1.0, np.abs(b).max()), np.abs(a - b).max()


@pytest.mark.parametrize("m", [1, 72, 137, 600])
@pytest.mark.parametrize("mode", ["linear", "relu", "gated"])
def test_ln_linear(m, mode):
  rng = np.random.default_rng(m)
  k, n = 256, 512
  x = _f(rng, m, k).astype(B)
  scale, offset = 1 + 0.1 * _f(rng, k), 0.1 * _f(rng, k)
  w, b = (_f(rng, k, n) / 16).astype(B), (0.1 * _f(rng, n)).astype(B)
  gate = [(_f(rng, k, n) / 16).astype(B), (0.1 * _f(rng, n)).astype(B)] if mode == "gated" else [None, None]
  for ln in ([scale, offset], [None, None]):
    for bias in (b, None):
      got = small.ln_linear(x, *ln, w, bias, *gate, mode=mode, out_dtype=jnp.float16)
      _close(got, small.ref_ln_linear(x, *ln, w, bias, *gate, mode=mode, out_dtype=jnp.float32), 2e-2)


@pytest.mark.parametrize("m,k", [(1, 256), (72, 1024), (137, 256), (600, 1024)])
def test_linear_add(m, k):
  rng = np.random.default_rng(m)
  c = 256
  h, w, b = _f(rng, m, k).astype(B), (_f(rng, k, c) / 32).astype(B), (0.1 * _f(rng, c)).astype(B)
  r = _f(rng, m, c).astype(B)
  _close(small.linear_add(h, w, b, r), small.ref_linear_add(h.astype(jnp.float32), w, b, r.astype(jnp.float32)), 2e-2)
  _close(small.linear_add(h, w, b), small.ref_linear_add(h.astype(jnp.float32), w, b), 2e-2)


def test_the_callers_take_it():
  """The transition and the q/k/v/gate projection of a few rows run the small kernels, to their references."""
  rng = np.random.default_rng(3)
  m, c, hd = 72, 256, 1024
  x = _f(rng, m, c).astype(B)
  w = [1 + 0.1 * _f(rng, c), 0.1 * _f(rng, c), (_f(rng, c, hd) / 16).astype(B), (0.1 * _f(rng, hd)).astype(B),
       (_f(rng, hd, c) / 320).astype(B), (0.1 * _f(rng, c)).astype(B)]
  fused = fused_ops.transition(GC, x.dtype, c, hd)
  text = jax.jit(lambda x: fused(x, *w, add_input=True)).lower(x).compile().as_text()
  assert "small_ln_linear" in text and "small_linear_add" in text
  _close(fused(x, *w, add_input=True), t.ref_transition(x, *w, add_input=True), 2e-2)
  slots = (_f(rng, 4, c, 256) / 16).astype(B)
  p, _ = pa.ln_projection(x, w[0], w[1], slots, p_dtype=jnp.float16)
  ref, _ = pa.ref_ln_projection(x, w[0], w[1], slots)
  _close(p, ref, 2e-2)
  text = jax.jit(lambda x: pa.ln_projection(x, w[0], w[1], slots, p_dtype=jnp.float16)[0]).lower(x).compile().as_text()
  assert "small_ln_linear" in text


def test_gated_values_gradient():
  rng = np.random.default_rng(4)
  m, a, n = 72, 256, 256
  x = _f(rng, m, a).astype(jnp.float16)
  wv, wg, bg = (_f(rng, a, n) / 16).astype(jnp.float16), (_f(rng, a, n) / 16).astype(jnp.float16), _f(rng, n).astype(jnp.float16)
  gated = fused_ops.gated_values(GC, x.dtype, m, a, n)
  assert gated is not None
  loss = lambda f: lambda x: jnp.sum(f(x).astype(jnp.float32) ** 2)
  got = jax.grad(loss(lambda x: gated(x, None, None, wv, None, wg, bg, out_dtype=jnp.float16)))(x)
  ref = jax.grad(loss(lambda x: small.ref_ln_linear(x.astype(jnp.float32), None, None, wv, None, wg, bg, mode="gated",
                                                    out_dtype=jnp.float32)))(x)
  _close(got, ref, 3e-2)


def test_in_a_layer_stack_no_slices():
  """Inside a stack the small kernels read the stacked weights too."""
  rng = np.random.default_rng(5)
  count, m, c, hd = 3, 72, 256, 1024
  x = _f(rng, m, c).astype(B)
  weights = [1 + 0.1 * _f(rng, count, c), 0.1 * _f(rng, count, c), (_f(rng, count, c, hd) / 16).astype(B),
             (0.1 * _f(rng, count, hd)).astype(B), (_f(rng, count, hd, c) / 320).astype(B), (0.1 * _f(rng, count, c)).astype(B)]
  fused = fused_ops.transition(GC, x.dtype, c, hd)

  def run(register):
    def body(carry, i):
      x, n = carry
      slices = [jax.lax.dynamic_index_in_dim(w, i, 0, keepdims=False) for w in weights]
      if not register:
        return (fused(x, *slices, add_input=True), n), None
      with layered.stack(jnp.reshape(n, (1,))):
        for s, w in zip(slices, weights):
          layered.register(s, w)
        return (fused(x, *slices, add_input=True), n + 1), None
    return lambda x: jax.lax.scan(body, (x, jnp.zeros((), jnp.int32)), jnp.arange(count, dtype=jnp.int32))[0][0]

  np.testing.assert_array_equal(np.asarray(jax.jit(run(False))(x), np.float32), np.asarray(jax.jit(run(True))(x), np.float32))
  assert jax.jit(run(True)).lower(x).compile().as_text().count(" dynamic-slice(") == 0
