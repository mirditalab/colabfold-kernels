"""Slab row map of ln_projection / output_projection (rows read and written in place) vs gathering the slab first:
row and column slabs, a remainder slab, keep; rows outside the slab stay untouched."""
import os, sys, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, os.environ.get(
    "CK_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")))
from colabfold_kernels import packed_attn as pa

bad = 0
N, a, G, n = 600, 128, 4, 128
ks = jax.random.split(jax.random.key(0), 6)
x = jax.random.normal(ks[0], (N * N, a), jnp.bfloat16)
sc, of = 1 + 0.1 * jax.random.normal(ks[1], (a,)), 0.1 * jax.random.normal(ks[2], (a,))
w = (jax.random.normal(ks[3], (G, a, n)) * a ** -0.5).astype(jnp.bfloat16)
wo = (jax.random.normal(ks[4], (n, a)) * n ** -0.5).astype(jnp.bfloat16)
bo = 0.1 * jax.random.normal(ks[5], (a,), jnp.bfloat16)
keep = (jnp.arange(N) < 560).astype(jnp.bfloat16)
keep2 = keep[:, None] * keep[None, :]
f = lambda v: np.asarray(v, np.float32)
for col in (False, True):
  for j0, s in ((256, 256), (512, 88)):
    xx, yy = (N, s) if col else (s, N)
    slab = (xx * yy, s, N) if col else (xx * yy,) * 3
    st = jnp.array([j0 if col else j0 * N], jnp.int32)
    kp = jax.lax.dynamic_slice_in_dim(keep2, j0, s, 1 if col else 0).reshape(-1)
    p, _ = pa.ln_projection(x, sc, of, w, None, kp, st, slab=slab)
    p0, _ = pa.ln_projection(pa.slab_rows(x, st, slab), sc, of, w, None, kp)
    o = p[:, :n]
    r = pa.output_projection(o, wo, bo, x, kp, st, slab=slab)
    i = pa.slab_index(st, slab)
    r0 = x.at[i].set(pa.output_projection(o, wo, bo, x[i], kp))
    errs = (float(np.abs(f(p) - f(p0)).max()), float(np.abs(f(r) - f(r0)).max()),
            float(np.abs(f(jnp.delete(r, i, 0)) - f(jnp.delete(x, i, 0))).max()))
    ok = max(errs) == 0
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {'column' if col else 'row'} slab {s}: projection {errs[0]:.2e} "
          f"output {errs[1]:.2e} untouched {errs[2]:.2e}")

# transposed_slab: the projection of the pair's transpose and the update of it, the kernels' rows the gathered forms'
for nt in (72, 137):
  xt = jax.random.normal(ks[0], (nt * nt, a), jnp.bfloat16)
  slab, st = pa.transposed_slab(nt), jnp.zeros((1,), jnp.int32)
  i = pa.slab_index(st, slab)
  wb = 0.09 * jax.random.normal(ks[2], (a, 4), jnp.bfloat16)
  p, bh = pa.ln_projection(xt, sc, of, w, wb, None, st, slab=slab)
  p0, bh0 = pa.ln_projection(xt[i], sc, of, w, wb)
  r = pa.output_projection(p[:, :n], wo, bo, xt, None, st, slab=slab)
  r0 = xt.at[i].set(pa.output_projection(p[:, :n], wo, bo, xt[i]))
  errs = (float(np.abs(f(p) - f(p0)).max()), float(np.abs(f(bh) - f(bh0)).max()), float(np.abs(f(r) - f(r0)).max()))
  ok = max(errs) == 0 and bool(jnp.all(i.reshape(nt, nt) == jnp.arange(nt * nt).reshape(nt, nt).T))
  bad += not ok
  print(f"{'ok ' if ok else 'BAD'} transposed slab n={nt}: projection {errs[0]:.2e} bias {errs[1]:.2e} output {errs[2]:.2e}")

# seq_minor: ln_projection's [X, G, H, Y, D] layout is the packed one's values, with and without a transposed read,
# and packed_attention reads it to the same output
from colabfold_kernels.device import compute_capability, is_rocm
if compute_capability() == 80 and not is_rocm():
  for nt in (200, 264):
    xt = jax.random.normal(ks[0], (nt * nt, a), jnp.bfloat16)
    w4 = 0.09 * jax.random.normal(ks[1], (4, a, 128), jnp.bfloat16)
    wb = 0.09 * jax.random.normal(ks[2], (a, 4), jnp.bfloat16)
    st = jnp.zeros((1,), jnp.int32)
    for slab in (None, pa.transposed_slab(nt)):
      kw = {} if slab is None else {'slab': slab}
      p0, b0 = pa.ln_projection(xt, sc, of, w4, wb, None, st, p_dtype=jnp.float16, **kw)
      p1, b1 = pa.ln_projection(xt, sc, of, w4, wb, None, st, p_dtype=jnp.float16, seq_minor=(nt, 4), **kw)
      pr, _ = pa.ref_ln_projection(xt, sc, of, w4, wb, None, st, seq_minor=(nt, 4), **kw)
      packed, minor = p0.reshape(nt, nt, 4, 4, 32), p1.reshape(nt, 4, 4, nt, 32)
      bias = jax.random.normal(ks[3], (4, nt, nt), jnp.bfloat16)
      km, gb = jnp.ones((nt, nt), bool), jnp.ones((4, 32), jnp.bfloat16)
      o0 = pa.packed_attention(packed, bias, km, gb, sm_scale=32 ** -.5, out_dtype=jnp.bfloat16, cuda=False)
      o1 = pa.packed_attention(minor, bias, km, gb, sm_scale=32 ** -.5, out_dtype=jnp.bfloat16, cuda=False, seq_minor=True)
      rel = float(np.abs(f(p1) - f(pr)).max() / np.abs(f(pr)).max())
      ok = (bool(jnp.all(jnp.transpose(packed, (0, 2, 3, 1, 4)) == minor)) and bool(jnp.all(b0 == b1))
            and bool(jnp.all(o0 == o1)) and rel < 2e-2)
      bad += not ok
      print(f"{'ok ' if ok else 'BAD'} seq_minor n={nt} transposed={slab is not None}: against the reference {rel:.2e}")

print("FAILED" if bad else "all ok")
sys.exit(bool(bad))
