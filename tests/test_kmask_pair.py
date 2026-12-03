"""packed_attention given a (kmask, key_lead[, key_limits]) pair or triple: forward and gradients through fused_ops
match the plain mask's, and the legacy (volta) entry takes the pair too.

  python tests/test_kmask_pair.py
"""
import os, sys
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from colabfold_kernels import fused_ops, packed_attn as pa, volta

X, Y, H, D = 8, 96, 4, 32
rng = np.random.default_rng(0)
f = lambda *sh: jnp.asarray(rng.standard_normal(sh) * .5, jnp.bfloat16)
p, bias, gb, do = f(X, Y, 4, H, D), f(H, Y, Y), f(H, D), f(X, Y, H, D)
kmask = jnp.asarray(rng.random((X, Y)) > .2) & (jnp.arange(Y) < Y - 7)[None]
forms = {"plain": kmask, "pair": (kmask, pa.key_lead(kmask)),
         "triple": (kmask, pa.key_lead(kmask), pa.key_limits(kmask))}

bad = 0
gc = {"use_pallas": True, "kernel_backend": "pallas"}
fn = fused_ops.packed_attention(gc, jnp.bfloat16, D, D)
loss = lambda p, bias, km: jnp.sum(fn(p, bias, km, gb, sm_scale=D ** -.5).astype(jnp.float32) * do)
want = None
for name, km in forms.items():
  out = jax.jit(lambda p, bias, km: fn(p, bias, km, gb, sm_scale=D ** -.5))(p, bias, km)
  dp, db = jax.jit(jax.grad(loss, argnums=(0, 1)))(p, bias, km)
  got = [np.asarray(t, np.float32) for t in (out, dp, db)]
  want = want or got
  err = max(float(np.abs(g - w).max()) for g, w in zip(got, want))
  ok = err == 0
  bad += not ok
  print(f"{'ok ' if ok else 'BAD'} pallas {name:6s} forward + grad vs plain: {err:.3g}")

# the legacy entry only traces here (its kernels are sm_70/75): it must take the pair's mask
for name, km in forms.items():
  try:
    jax.eval_shape(lambda p, bias, km: volta.volta_packed_attention(p, bias, km, gb, sm_scale=.1, cc=75), p, bias, km)
    print(f"ok  volta  {name:6s} traces")
  except Exception as e:
    bad += 1
    print(f"BAD volta  {name:6s} {type(e).__name__}: {str(e)[:80]}")
print("RESULT:", "PASS" if not bad else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
