"""CckTriMulIn/Out (cuda_ops.trimul_in/_out) against AF2's fused triangle multiplication in float32."""
import jax
import jax.numpy as jnp
import pytest

from colabfold_kernels import cuda_ops

pytestmark = pytest.mark.skipif(not cuda_ops.trimul_available(), reason="needs colabfold_cuda_kernels' CckTriMul")


def _ln(x, s, o):
  m = x.mean(-1, keepdims=True)
  return (x - m) / jnp.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5) * s + o


def _ref(x, mask, p, incoming):
  a = _ln(x.astype(jnp.float32), p['ls'], p['lo'])
  pg = mask[..., None] * (a @ p['wp'] + p['bp']) * jax.nn.sigmoid(a @ p['wg'] + p['bg'])
  t = jnp.einsum('kjc,kic->ijc' if incoming else 'ikc,jkc->ijc', pg[..., :128], pg[..., 128:])
  y = _ln(t, p['cs'], p['co']) @ p['wo'] + p['bo']
  return x.astype(jnp.float32) + y * jax.nn.sigmoid(a @ p['wgl'] + p['bgl'])


def _cuda(x, mask, p, incoming):
  left, right, t2 = cuda_ops.trimul_in(x, p['ls'], p['lo'], p['wp'], p['bp'], p['wg'], p['bg'], p['wgl'], p['bgl'],
                                       mask, eps=1e-5)
  t = jnp.einsum('ckj,cki->cij' if incoming else 'cik,cjk->cij', left, right,
                 preferred_element_type=jnp.float32).astype(jnp.bfloat16)
  return cuda_ops.trimul_out(t, t2, x, p['cs'], p['co'], p['wo'], p['bo'], eps=1e-5, add_input=True)


@pytest.mark.parametrize('n', [64, 136])
@pytest.mark.parametrize('incoming', [False, True])
@pytest.mark.parametrize('mask_dtype', [jnp.float32, jnp.bfloat16])
def test_trimul_matches_reference(n, incoming, mask_dtype):
  k = jax.random.split(jax.random.PRNGKey(0), 16)
  r = lambda i, sh, sc=1.: jax.random.normal(k[i], sh) * sc
  p = dict(ls=1 + r(1, (128,), .1), lo=r(2, (128,), .1), wp=r(3, (128, 256), .09), bp=r(4, (256,), .1),
           wg=r(5, (128, 256), .09), bg=1 + r(6, (256,), .1), wgl=r(7, (128, 128), .09), bgl=1 + r(8, (128,), .1),
           cs=1 + r(9, (128,), .1), co=r(10, (128,), .1), wo=r(11, (128, 128), .09), bo=r(12, (128,), .1))
  x = r(13, (n, n, 128)).astype(jnp.bfloat16)
  live = n - 5          # a padded tail, masked
  mask = (jnp.arange(n)[:, None] < live) & (jnp.arange(n)[None] < live)
  want = _ref(x, mask.astype(jnp.float32), p, incoming)
  got = jax.jit(_cuda, static_argnums=3)(x, mask.astype(mask_dtype), p, incoming).astype(jnp.float32)
  d = (got - want)[:live, :live]
  u = (want - x.astype(jnp.float32))[:live, :live]
  # bf16 operands and output: the Pallas path reads 5.2e-3 here, this 4.0e-3
  assert float(jnp.sqrt((d ** 2).mean() / (u ** 2).mean())) < 6e-3
