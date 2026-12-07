"""The one-kernel LN statistics against XLA's, with rows keep leaves out (written too, as zeros' statistics)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from colabfold_kernels import tri_mul as tm
from colabfold_kernels.device import compute_capability


def xla_stats(x, axis, keep, eps=1e-5):
  if keep is not None:
    x = jnp.where(jnp.expand_dims(keep, axis) > 0, x, 0)
  xf = x.astype(jnp.float32)
  mean = xf.mean(axis)
  return jnp.stack([mean, jax.lax.rsqrt(jnp.mean(jnp.square(xf - jnp.expand_dims(mean, axis)), axis) + eps)])


@pytest.mark.skipif(compute_capability() not in (80, 90, 120), reason="the kernels run on the A100, the H100, sm_120")
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("k", [256, 320])
def test_row_stats(axis, masked, k):
  m = 2 ** 25 // k + 1000  # past the kernels' size thresholds, not a multiple of their blocks
  shape = (m, k) if axis == 1 else (k, m)
  x = (3 * jax.random.normal(jax.random.PRNGKey(0), shape) + 1).astype(jnp.bfloat16)
  keep = (jnp.arange(m) % 7 != 3).astype(jnp.bfloat16) if masked else None
  if masked:  # rows keep leaves out are unwritten padding in a fold: NaN there must not reach the statistics
    x = jnp.where(jnp.expand_dims(keep, axis) > 0, x, jnp.nan)
  got = np.asarray(jax.jit(lambda x, keep: tm._row_stats(x, axis, 1e-5, keep))(x, keep))
  want = np.asarray(xla_stats(x, axis, keep))
  assert np.isfinite(got).all()
  np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5)
