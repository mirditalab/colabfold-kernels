import jax
import jax.numpy as jnp
import pytest

from colabfold_kernels.device import compute_capability


@pytest.mark.skipif(compute_capability() != 90, reason="Mosaic GPU Hopper kernel (sm_90)")
def test_hopper_gated_dual_proj():
  from colabfold_kernels import hopper_gdp
  m, k, ci = 128 * 64, 256, 256
  r = lambda i, s, sc=1.0: sc * jax.random.normal(jax.random.key(i), s)
  y = r(0, (m, k)).astype(jnp.bfloat16)
  wp, wg = (r(i, (k, 2 * ci), k ** -.5).astype(jnp.bfloat16) for i in (1, 2))
  bp, bg = r(3, (2 * ci,)), r(4, (2 * ci,))
  mask = jnp.where(jnp.arange(m) % 50 == 7, -1.0, jnp.where(jnp.arange(m) % 13 == 1, 0.0, 1.0)).astype(jnp.bfloat16)
  left, right = hopper_gdp.gated_dual_proj(y, wp, bp, wg, bg, mask)
  pg = jnp.dot(y, jnp.concatenate([wp, wg], 1), preferred_element_type=jnp.float32)
  want = ((pg[:, :2 * ci] + bp) * jax.nn.sigmoid(pg[:, 2 * ci:] + bg) * jnp.maximum(mask, 0).astype(jnp.float32)[:, None]).T
  for got, w in ((left, want[:ci]), (right, want[ci:])):
    err = jnp.linalg.norm(got.astype(jnp.float32) - w) / jnp.linalg.norm(w)
    assert err < 5e-3, err
