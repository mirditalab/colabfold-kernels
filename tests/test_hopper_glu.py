import jax
import jax.numpy as jnp
import pytest

from colabfold_kernels.device import compute_capability


@pytest.mark.skipif(compute_capability() != 90, reason="Mosaic GPU Hopper kernel (sm_90)")
@pytest.mark.parametrize("c", [256, 384])
def test_hopper_glu_up(c):
  from colabfold_kernels import hopper_glu
  from colabfold_kernels.tri_mul import _row_stats
  m, h = 256 * 64, 4 * c
  r = lambda i, s, sc=1.0: sc * jax.random.normal(jax.random.key(i), s)
  keep = (jnp.arange(m) % 37 != 5).astype(jnp.bfloat16)
  x = jnp.where(keep[:, None] > 0, r(0, (m, c), 2.0), jnp.nan).astype(jnp.bfloat16)  # padding rows may hold NaN
  ls, lo = r(1, (c,)) + 1, r(2, (c,))
  wa, wb = (r(i, (c, h), c ** -.5).astype(jnp.bfloat16) for i in (3, 4))
  got = hopper_glu.glu_up(x, _row_stats(x, 1, 1e-5, keep), keep, ls, lo, wa, wb).astype(jnp.float32)
  xf = jnp.where(keep[:, None] > 0, x, 0).astype(jnp.float32)
  y = (xf - xf.mean(1, keepdims=True)) * jax.lax.rsqrt(xf.var(1, keepdims=True) + 1e-5) * ls + lo
  a, b = y @ wa.astype(jnp.float32), y @ wb.astype(jnp.float32)
  want = jax.nn.swish(a) * b * keep.astype(jnp.float32)[:, None]
  assert jnp.isfinite(got).all()
  assert jnp.linalg.norm(got - want) / jnp.linalg.norm(want) < 1e-2
