import jax
import jax.numpy as jnp
import pytest

from colabfold_kernels.device import compute_capability


@pytest.mark.skipif(compute_capability() != 90, reason="Mosaic GPU Hopper kernel (sm_90)")
def test_hopper_epilogue_nan_padding():
  from colabfold_kernels import tri_mul as tm
  m, c = 256 * 64, 256
  r = lambda i, s, sc=1.0: sc * jax.random.normal(jax.random.key(i), s)
  keep = jnp.where(jnp.arange(m) % 50 == 7, -1.0, jnp.where(jnp.arange(m) % 13 == 1, 0.0, 1.0)).astype(jnp.bfloat16)
  # the contraction leaves the rows keep drops unwritten: NaN there must not reach the output
  xcm = jnp.where(keep[None] > 0, r(0, (c, m), 3.0), jnp.nan).astype(jnp.bfloat16)
  x = r(1, (m, c), 2.0).astype(jnp.bfloat16)
  ls, lo, ins, ino = r(2, (c,)) + 1, r(3, (c,)), r(4, (c,)) + 1, r(5, (c,))
  wo, wg = (r(i, (c, c), c ** -.5).astype(jnp.bfloat16) for i in (6, 7))
  bo, bg = r(8, (c,)), r(9, (c,))
  got = tm.trimul_epilogue_ln(xcm, x, ins, ino, ls, lo, wo, bo, wg, bg, keep, eps=1e-5, add_input=True)
  want = tm.ref_trimul_epilogue_ln(jnp.where(keep[None] > 0, xcm, 0), x, ins, ino, ls, lo, wo, bo, wg, bg, keep,
                                   eps=1e-5, add_input=True)
  upd = want.astype(jnp.float32) - x.astype(jnp.float32)
  err = jnp.linalg.norm(got.astype(jnp.float32) - want.astype(jnp.float32)) / jnp.linalg.norm(upd)
  assert jnp.isfinite(got).all() and err < 1e-2, err
