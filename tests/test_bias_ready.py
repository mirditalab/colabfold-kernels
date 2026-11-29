"""ln_projection's bias_rows (the bias written as packed_attention's half softmax reads it) vs the plain bias converted
by packed_attention: the projection unchanged, the bias within rounding of the reference's, the attention within an ulp
with the padding columns poisoned (they are unwritten memory), with the seq_minor layout, a transposed slab and keep."""
import os, sys, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, os.environ.get(
    "CK_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")))
from colabfold_kernels import packed_attn as pa
from colabfold_kernels.device import compute_capability

if compute_capability() != 80:
  print("skipped: the bias dot is the A100's")
  sys.exit(0)
bad = 0
f = lambda v: np.asarray(v, np.float32)
a, D = 128, 32
for n, H, minor, tr in ((72, 4, False, False), (264, 4, True, False), (100, 4, False, False), (264, 4, True, True), (136, 8, False, False)):
  ks = jax.random.split(jax.random.key(n + H), 6)
  x = jax.random.normal(ks[0], (n * n, a), jnp.bfloat16)
  sc, of = 1 + 0.1 * jax.random.normal(ks[1], (a,)), 0.1 * jax.random.normal(ks[2], (a,))
  w = (0.1 * jax.random.normal(ks[3], (4, a, 4 * D))).astype(jnp.bfloat16)
  wb = (0.1 * jax.random.normal(ks[4], (a, H))).astype(jnp.bfloat16)
  sp = pa.bias_stride(n)
  kw = dict(p_dtype=jnp.float16)
  args = [x, sc, of, w, wb]
  if tr:
    args += [None, jnp.zeros((1,), jnp.int32)]
    kw["slab"] = pa.transposed_slab(n)
  if minor:
    kw["seq_minor"] = (n, 4)
  p0, b0 = pa.ln_projection(*args, **kw)
  p1, b1 = pa.ln_projection(*args, **kw, bias_rows=(n, sp))
  br = pa.ref_ln_projection(*args, **{k: v for k, v in kw.items() if k != "p_dtype"}, bias_rows=(n, sp))[1]
  live = lambda b: f(b.reshape(H, n, sp)[..., :n])
  err = float(np.abs(live(b1) - live(br)).max() / np.abs(live(br)).max())
  ok = bool(jnp.all(p0 == p1)) and err < 5e-3
  if H == 4:
    pp = p0.reshape(n, 4, 4, n, D) if minor else p0.reshape(n, n, 4, 4, D)
    gb, km = jnp.zeros((4, D), jnp.float32), jnp.ones((n, n), bool)
    akw = dict(sm_scale=D ** -0.5, out_dtype=jnp.bfloat16, cuda=False, seq_minor=minor)
    o0 = pa.packed_attention(pp, b0.reshape(H, n, n), km, gb, **akw)
    poisoned = b1.reshape(H, n, sp).at[..., n:].set(jnp.nan)
    o1 = pa.packed_attention(pp, poisoned, km, gb, **akw, bias_ready=True)
    d = float(np.abs(f(o0) - f(o1)).max() / np.abs(f(o0)).max())
    ok = ok and not bool(jnp.isnan(o1.astype(jnp.float32)).any()) and d < 1e-2
  else:
    d = 0.0
  bad += not ok
  print(f"{'ok ' if ok else 'BAD'} n={n} heads={H} seq_minor={minor} transposed={tr}: bias {err:.2e}, attention {d:.2e}")
# keep: a row block left out writes zeros at its places
n, H = 128, 4
ks = jax.random.split(jax.random.key(7), 6)
x = jax.random.normal(ks[0], (n * n, a), jnp.bfloat16)
sc, of = 1 + 0.1 * jax.random.normal(ks[1], (a,)), 0.1 * jax.random.normal(ks[2], (a,))
wb = (0.1 * jax.random.normal(ks[4], (a, H))).astype(jnp.bfloat16)
keep = (jnp.arange(n * n) < 96 * n).astype(jnp.bfloat16)
sp = pa.bias_stride(n)
b0 = pa.ln_projection(x, sc, of, None, wb, keep)[1]
b1 = pa.ln_projection(x, sc, of, None, wb, keep, bias_rows=(n, sp))[1].reshape(H, n, sp)[..., :n]
want = (b0.reshape(H, n, n).astype(jnp.float32) * -pa.LOG2E)
err = float(np.abs(f(b1) - f(want)).max() / np.abs(f(want)).max())
ok = err < 5e-3 and bool(jnp.all(b1[:, 96:] == 0))
bad += not ok
print(f"{'ok ' if ok else 'BAD'} keep (bias only): {err:.2e}")
print("FAILED" if bad else "all ok")
sys.exit(bool(bad))
