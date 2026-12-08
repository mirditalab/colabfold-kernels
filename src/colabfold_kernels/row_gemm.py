"""A tiled row GEMM with the element-wise work around it in the same kernel: a diffusion transformer block's pieces.

One tiled row GEMM, out[M, N] = epilogue(prep(x)[M, K] @ w[K, N]), program (row tile, column tile), looping over K:

  prep 'adaln': ((x - mean) rstd) g + b   - an adaptive LayerNorm whose gate g and bias b [M, K] were made from the
                conditioning outside; the rows' statistics are taken in a first pass over K in the kernel
       'gate' : x g                        - an attention's values times their gate
       'none' : x
  epi  'split': acc + bias, columns dealt in equal runs to len(outs) outputs (the last through a sigmoid if gate_last)
       'glu'  : swish(acc[:, n]) * acc[:, H + n]   (w holds 2 H columns)
       'gres' : (acc + bias) z + res               (an AdaLN-zero output: gate z [M, N], residual res [M, N])
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from colabfold_kernels.transition import fast

_dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)


def _kernel(*refs, prep, epi, m, k, n, n_out, block_m, block_n, block_k, eps, gate_last):
  refs = list(refs)
  x_ref = refs.pop(0)
  g_ref = refs.pop(0) if prep in ("adaln", "gate") else None
  b_ref = refs.pop(0) if prep == "adaln" else None
  w_ref = refs.pop(0)
  bias_ref = refs.pop(0) if epi in ("split", "gres") else None
  z_ref = refs.pop(0) if epi == "gres" else None
  res_ref = refs.pop(0) if epi == "gres" else None
  o_refs = refs
  i, j = pl.program_id(0), pl.program_id(1)
  span = pl.ds(pl.multiple_of(i * block_m, block_m), block_m)
  rows = i * block_m + jnp.arange(block_m) < m
  cols = pl.ds(pl.multiple_of(j * block_n, block_n), block_n)
  steps = k // block_k

  def ks_of(t):
    return pl.ds(pl.multiple_of(t * block_k, block_k), block_k)

  if prep == "adaln":
    def stat(t, acc):
      x = plgpu.load(x_ref.at[span, ks_of(t)], mask=rows[:, None], other=0.0).astype(jnp.float32)
      return acc[0] + jnp.sum(x, axis=1), acc[1] + jnp.sum(x * x, axis=1)
    zero = jnp.zeros((block_m,), jnp.float32)
    s1, s2 = jax.lax.fori_loop(0, steps, stat, (zero, zero))
    mean = s1 / k
    rstd = jax.lax.rsqrt(jnp.maximum(s2 / k - mean * mean, 0.0) + eps)

  def xin(t):
    ks = ks_of(t)
    x = plgpu.load(x_ref.at[span, ks], mask=rows[:, None], other=0.0)
    if prep == "none":
      return x
    x = x.astype(jnp.float32)
    g = plgpu.load(g_ref.at[span, ks], mask=rows[:, None], other=0.0).astype(jnp.float32)
    if prep == "gate":
      return (x * g).astype(x_ref.dtype)
    b = plgpu.load(b_ref.at[span, ks], mask=rows[:, None], other=0.0).astype(jnp.float32)
    return ((x - mean[:, None]) * rstd[:, None] * g + b).astype(x_ref.dtype)

  zero = jnp.zeros((block_m, block_n), jnp.float32)
  if epi == "glu":
    h = n // 2
    cols2 = pl.ds(pl.multiple_of(h + j * block_n, block_n), block_n)

    def body(t, acc):
      x = xin(t)
      ks = ks_of(t)
      return acc[0] + _dot(x, w_ref[ks, cols]), acc[1] + _dot(x, w_ref[ks, cols2])
    a, b2 = jax.lax.fori_loop(0, steps, body, (zero, zero))
    out = fast(jax.nn.swish)(a) * b2
    plgpu.store(o_refs[0].at[span, cols], out.astype(o_refs[0].dtype), mask=rows[:, None])
    return

  def body(t, acc):
    return acc + _dot(xin(t), w_ref[ks_of(t), cols])
  acc = jax.lax.fori_loop(0, steps, body, zero)
  if bias_ref is not None:
    acc = acc + bias_ref[cols][None, :].astype(jnp.float32)
  if epi == "gres":
    z = plgpu.load(z_ref.at[span, cols], mask=rows[:, None], other=0.0).astype(jnp.float32)
    r = plgpu.load(res_ref.at[span, cols], mask=rows[:, None], other=0.0).astype(jnp.float32)
    plgpu.store(o_refs[0].at[span, cols], (acc * z + r).astype(o_refs[0].dtype), mask=rows[:, None])
    return
  per = n // n_out // block_n            # column tiles an output
  ocols = pl.ds(pl.multiple_of(j % per * block_n, block_n), block_n)
  for q, o_ref in enumerate(o_refs):
    val = fast(jax.nn.sigmoid)(acc) if (gate_last and q == n_out - 1) else acc

    @pl.when(j // per == q)
    def _(o_ref=o_ref, val=val):
      plgpu.store(o_ref.at[span, ocols], val.astype(o_ref.dtype), mask=rows[:, None])


# (block_m, block_n, block_k, num_warps) by what the kernel is for, swept on the H100 at 512 rows of 768 channels
TILES = {"adaln_split": (64, 256, 64, 8), "gate_gres": (64, 64, 64, 4), "adaln_glu": (64, 128, 64, 8),
         "none_gres": (64, 64, 64, 4)}


def supported(k, n, n_out=1, epi="split"):
  """Channels the tiles above divide: k in 64s; an output's columns in its tile's width."""
  width = TILES.get(f"adaln_{epi}" if epi != "gres" else "gate_gres", (64, 256, 64, 8))[1]
  cols = n // 2 if epi == "glu" else n // n_out
  return k % 64 == 0 and cols % width == 0


def row_gemm(x, w, *, prep="none", g=None, b=None, epi="split", bias=None, z=None, res=None, n_out=1, gate_last=False,
             eps=1e-5, block_m=None, block_n=None, block_k=None, num_warps=None, num_stages=3, name="row_gemm"):
  m, k = x.shape
  n = w.shape[1]
  tm, tn, tk, tw = TILES.get(f"{prep}_{epi}", (32, 128, 32, 4))
  block_m, block_n, block_k, num_warps = block_m or tm, block_n or tn, block_k or tk, num_warps or tw
  assert k % block_k == 0, (k, block_k)
  args = [x]
  if prep in ("adaln", "gate"): args.append(g)
  if prep == "adaln": args.append(b)
  args.append(w)
  if epi in ("split", "gres"): args.append(jnp.zeros((n,), jnp.float32) if bias is None else bias.astype(jnp.float32))
  if epi == "gres": args += [z, res]
  if epi == "glu":
    cols, shapes = n // 2 // block_n, [(m, n // 2)]
  else:
    cols, shapes = n // block_n, [(m, n // n_out)] * n_out
  assert (n // 2 if epi == "glu" else n // n_out) % block_n == 0, (n, n_out, block_n)
  out = pl.pallas_call(
      functools.partial(_kernel, prep=prep, epi=epi, m=m, k=k, n=n, n_out=n_out, block_m=block_m, block_n=block_n,
                        block_k=block_k, eps=eps, gate_last=gate_last),
      grid=(pl.cdiv(m, block_m), cols),
      out_shape=[jax.ShapeDtypeStruct(s, x.dtype) for s in shapes],
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages), name=name,
  )(*args)
  return out[0] if len(out) == 1 else out
