import jax
import jax.numpy as jnp
import pytest

from colabfold_kernels.device import compute_capability

fp8 = pytest.mark.skipif((compute_capability() or 0) < 89, reason="e4m3 MMAs (compute capability 8.9 on)")
r = lambda i, s, sc=1.0: sc * jax.random.normal(jax.random.key(i), s)
rel = lambda a, b: float(jnp.linalg.norm(a.astype(jnp.float32) - b) / jnp.linalg.norm(b))


@fp8
@pytest.mark.parametrize("c,ci", [(128, 128), (256, 256), (384, 128), (512, 128)])
@pytest.mark.parametrize("transpose", [False, True])
def test_fp8_triangle(c, ci, transpose):
  from colabfold_kernels import fp8_tri
  n = 192
  mask = (jnp.arange(n) < n - 7)[:, None] & (jnp.arange(n) < n - 7)[None, :]
  x = jnp.where(mask[..., None], r(0, (n, n, c), 2.0) + 1, jnp.nan).astype(jnp.bfloat16)  # padding may hold NaN
  ls, lo = r(1, (c,)) * 0.1 + 1, r(2, (c,)) * 0.1
  wp, wg = (r(i, (c, 2 * ci), c ** -.5).astype(jnp.bfloat16) for i in (3, 4))
  bp, bg = r(5, (2 * ci,), 0.1), jnp.ones((2 * ci,))
  m = mask.astype(jnp.bfloat16)
  a, b = fp8_tri.project(x, ls, lo, wp, bp, wg, bg, m, transpose=transpose)
  ra, rb = fp8_tri.ref_project(jnp.where(mask[..., None], x, 0), ls, lo, wp, bp, wg, bg, m, transpose=transpose)
  assert jnp.isfinite(a.astype(jnp.float32)).all() and jnp.isfinite(b.astype(jnp.float32)).all()
  # e4m3 keeps three mantissa bits: about 4% of a value, rounded once on the way in and once out
  assert rel(a, ra) < 0.08 and rel(b, rb) < 0.08
  out = fp8_tri.contract(a, b)
  assert rel(out, fp8_tri.ref_contract(a, b)) < 1e-2
  assert rel(out, fp8_tri.ref_contract(ra, rb)) < 0.1


@fp8
@pytest.mark.parametrize("c", [128, 256, 384, 512])
def test_fp8_glu(c):
  from colabfold_kernels import fp8_glu, transition
  m, h = 128 * 96, 4 * c
  keep = (jnp.arange(m) % 37 != 5).astype(jnp.bfloat16)
  x = jnp.where(keep[:, None] > 0, r(0, (m, c), 2.0), jnp.nan).astype(jnp.bfloat16)
  ls, lo = r(1, (c,)) * 0.1 + 1, r(2, (c,)) * 0.1
  wa, wb = (r(i, (c, h), c ** -.5).astype(jnp.bfloat16) for i in (3, 4))
  wo = r(5, (h, c), h ** -.5).astype(jnp.bfloat16)
  got = fp8_glu.glu_transition(x, ls, lo, wa, wb, wo, keep, add_input=False)
  xz = jnp.where(keep[:, None] > 0, x, 0)
  want = transition.ref_glu_transition(xz, ls, lo, wa, wb, wo, keep)
  assert jnp.isfinite(got.astype(jnp.float32)).all()
  assert rel(got, want) < 0.1


@fp8
@pytest.mark.parametrize("c,ca", [(128, 128), (256, 256), (128, 384)])
@pytest.mark.parametrize("add_input", [False, True])
def test_fp8_epilogue(c, ca, add_input):
  from colabfold_kernels import fp8_tri, tri_mul
  m = 128 * 64
  keep = (jnp.arange(m) % 37 != 5).astype(jnp.bfloat16)
  x_cm = jnp.where(keep[None, :] > 0, r(0, (c, m), 3.0) + 1, jnp.nan).astype(jnp.bfloat16)
  x = r(1, (m, ca), 2.0).astype(jnp.bfloat16)
  ins, ino, ls, lo = r(2, (ca,)) * .1 + 1, r(3, (ca,)) * .1, r(4, (c,)) * .1 + 1, r(5, (c,)) * .1
  wo, wg = r(6, (c, ca), c ** -.5).astype(jnp.bfloat16), r(7, (ca, ca), ca ** -.5).astype(jnp.bfloat16)
  bo, bg = r(8, (ca,), .1), jnp.ones((ca,))
  got = fp8_tri.epilogue(x_cm, x, ins, ino, ls, lo, wo, bo, wg, bg, keep, add_input=add_input)
  xz = jnp.where(keep[None, :] > 0, x_cm, 0)
  want = tri_mul.ref_trimul_epilogue_ln(xz, x, ins, ino, ls, lo, wo, bo, wg, bg, keep, add_input=add_input)
  assert jnp.isfinite(got.astype(jnp.float32)).all()
  # (rows keep leaves out are the bucket's padding, masked downstream: only the rows that matter are compared)
  upd = lambda y: jnp.where(keep[:, None] > 0, y.astype(jnp.float32) - (x.astype(jnp.float32) if add_input else 0), 0)
  assert rel(upd(got), upd(want)) < 0.1


@pytest.mark.skipif((compute_capability() or 0) < 80, reason="Triton (sm_80 on)")
@pytest.mark.parametrize("c", [128, 256])
def test_bf16_epilogue(c):
  from colabfold_kernels import fp8_tri, tri_mul
  m = 128 * 64
  keep = (jnp.arange(m) % 37 != 5).astype(jnp.bfloat16)
  x_cm = jnp.where(keep[None, :] > 0, r(0, (c, m), 3.0) + 1, jnp.nan).astype(jnp.bfloat16)
  x = r(1, (m, c), 2.0).astype(jnp.bfloat16)
  ins, ino, ls, lo = r(2, (c,)) * .1 + 1, r(3, (c,)) * .1, r(4, (c,)) * .1 + 1, r(5, (c,)) * .1
  wo, wg = r(6, (c, c), c ** -.5).astype(jnp.bfloat16), r(7, (c, c), c ** -.5).astype(jnp.bfloat16)
  bo, bg = r(8, (c,), .1), jnp.ones((c,))
  got = fp8_tri.epilogue(x_cm, x, ins, ino, ls, lo, wo, bo, wg, bg, keep, add_input=True, fp8=False)
  want = tri_mul.ref_trimul_epilogue_ln(jnp.where(keep[None, :] > 0, x_cm, 0), x, ins, ino, ls, lo, wo, bo, wg, bg, keep,
                                        add_input=True)
  upd = lambda y: jnp.where(keep[:, None] > 0, y.astype(jnp.float32) - x.astype(jnp.float32), 0)
  assert jnp.isfinite(got.astype(jnp.float32)).all()
  assert rel(upd(got), upd(want)) < 2e-2
