import jax
import jax.numpy as jnp
import pytest

from colabfold_kernels import local_attn as la
from colabfold_kernels.device import compute_capability


@pytest.mark.skipif(compute_capability() not in (80, 90, 120), reason="NVIDIA, sm_80 on")
@pytest.mark.parametrize("edge", ["slide", "clamp"])
def test_local_attention(edge):
  b, nq, nk, h, d = 96, 32, 128, 4, 32
  n = b * nq
  r = lambda i, s, sc=1.0: sc * jax.random.normal(jax.random.PRNGKey(i), s)
  q, k, v = r(0, (b, nq, h, d)), r(1, (b, nq, h, d)), r(2, (b, nq, h, d))
  start = jnp.arange(b) * nq - (nk - nq) // 2
  idx = start[:, None] + jnp.arange(nk)[None]
  if edge == "slide":  # the window kept inside the atoms
    idx = jnp.clip(start, 0, n - nk)[:, None] + jnp.arange(nk)[None]
    gm = jnp.ones((b, nk), jnp.float32)
  else:  # clamped, the clamped keys masked out of the gather
    gm = ((idx >= 0) & (idx < n)).astype(jnp.float32)
    idx = jnp.clip(idx, 0, n - 1)
  bias = jnp.where(r(3, (b * h, nq, nk)) > 1.5, -1e4, r(4, (b * h, nq, nk), 2.0)).astype(jnp.float16)
  got = la.local_attention(q, k, v, idx.astype(jnp.int32), gm, bias, scale=d ** -0.5)
  want = la.ref_local_attention(q, k, v, idx, gm, bias, scale=d ** -0.5)
  err = jnp.linalg.norm((got - want).ravel()) / jnp.linalg.norm(want.ravel())
  assert jnp.isfinite(got).all() and err < 2e-3, err
