"""An atom transformer's local attention with its key windows gathered inside the kernel.

AF3's atom attention gives each subset of Q query atoms a window of K keys out of the same flat atom list, and a key
window repeats every atom K / Q times. The plain form gathers the projected keys and values into the keys' layout
(K / Q copies of each), reorders them into a heads layout and runs a flash kernel over subsets x heads. Here k and v
stay in the queries' layout, [atoms, H * D], and each (subset, head) program loads its window's rows by index: no
gathered copy is written or read back.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu


def supported(queries, keys, head_dim):
  """Tile shapes Triton takes whole: powers of two, 16 on."""
  return all(n >= 16 and n & (n - 1) == 0 for n in (queries, keys, head_dim))


def _kernel(q_ref, k_ref, v_ref, idx_ref, gm_ref, b_ref, o_ref, *, scale, d):
  h = pl.program_id(1)
  cols = pl.ds(pl.multiple_of(h * d, d), d)
  rows = idx_ref[0, :]
  keep = gm_ref[0, :].astype(jnp.float32)[:, None]  # the gather's mask: a key it leaves out is zeros, as convert writes it
  q = q_ref[0, :, cols].astype(jnp.float16)
  k = (k_ref[rows, cols].astype(jnp.float32) * keep).astype(jnp.float16)
  v = (v_ref[rows, cols].astype(jnp.float32) * keep).astype(jnp.float16)
  s = jnp.dot(q, k.T, preferred_element_type=jnp.float32) * scale + b_ref[0].astype(jnp.float32)
  p = jnp.exp(s - jnp.max(s, axis=1, keepdims=True))
  o = jnp.dot(p.astype(jnp.float16), v, preferred_element_type=jnp.float32) / jnp.sum(p, axis=1, keepdims=True)
  o_ref[0, :, cols] = o.astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("scale", "num_warps"))
def local_attention(q, k, v, idx, gather_mask, bias, *, scale, num_warps=2):
  """softmax(q k_w^T * scale + bias) v_w for each subset's window w, every head.

  q [B, Q, H, D]; k, v the keys' projections in the QUERIES' layout, [B * Q, H, D] (or [B, Q, H, D]); idx [B, K] the
  window's flat atom indices and gather_mask [B, K] its mask (atom_layout's GatherInfo, as convert applies them); bias
  [B * H, Q, K], everything added to the logits. q, k and v are read in their own type and multiplied in float16,
  accumulated in float32. Returns [B, Q, H, D] in q's type.
  """
  b, nq, h, d = q.shape
  nk = idx.shape[-1]
  n = k.size // (h * d)
  flat = lambda a: a.reshape(n, h * d)
  out = pl.pallas_call(
      functools.partial(_kernel, scale=scale, d=d), grid=(b, h),
      in_specs=[pl.BlockSpec((1, nq, h * d), lambda i, j: (i, 0, 0)), pl.BlockSpec((n, h * d), lambda i, j: (0, 0)),
                pl.BlockSpec((n, h * d), lambda i, j: (0, 0)), pl.BlockSpec((1, nk), lambda i, j: (i, 0)),
                pl.BlockSpec((1, nk), lambda i, j: (i, 0)), pl.BlockSpec((1, nq, nk), lambda i, j: (i * h + j, 0, 0))],
      out_specs=pl.BlockSpec((1, nq, h * d), lambda i, j: (i, 0, 0)),
      out_shape=jax.ShapeDtypeStruct((b, nq, h * d), q.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=1), name="local_attention",
  )(q.reshape(b, nq, h * d), flat(k), flat(v), idx.astype(jnp.int32), gather_mask, bias)
  return out.reshape(b, nq, h, d)


def ref_local_attention(q, k, v, idx, gather_mask, bias, *, scale, **_):
  """The plain form in float32: the windows gathered, then softmax attention."""
  b, nq, h, d = q.shape
  n = k.size // (h * d)
  win = lambda a: a.reshape(n, h, d)[idx] * gather_mask[..., None, None]
  logits = jnp.einsum('bqhd,bkhd->bhqk', q.astype(jnp.float32), win(k).astype(jnp.float32)) * scale
  logits = logits + bias.reshape(b, h, nq, -1).astype(jnp.float32)
  return jnp.einsum('bhqk,bkhd->bqhd', jax.nn.softmax(logits, -1), win(v).astype(jnp.float32)).astype(q.dtype)
