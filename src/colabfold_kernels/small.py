"""A few rows against wide weights: a single sequence's MSA track.

AF2 without an alignment runs its MSA modules on one row of the MSA - a few hundred rows of 256 channels through
weights of up to a megabyte. A kernel that walks row blocks streams the whole weight through every block (the fused
transition at 72 rows: 41 us), so those calls went to XLA: a GEMM and two or three elementwise kernels a projection,
each a launch (the transition five, 20 us). Here a program owns a chunk of the weight's COLUMNS and every row of a
block, so the weight is read once across the grid, and the bias, activation, gate and residual stay in the kernel:

  ln_linear    act(LN(x) @ W + b), optionally times sigmoid(LN(x) @ Wg + bg)      4.4 us at 72 x 256 -> 1024
  linear_add   h @ W + b + residual                                                5.1 us at 72 x 1024 -> 256

A LayerNorm cannot be emitted for the next module from here (a program holds a chunk of a row's columns, not the row),
so ln_linear takes the raw rows and norms them itself: its programs each read whole rows anyway.

The A100 only (compute capability 80): the tiles were swept there.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from colabfold_kernels import layered
from colabfold_kernels.device import compute_capability, is_rocm
from colabfold_kernels.transition import ln_rows, ref_ln, sigmoid

_dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)

# rows up to which these kernels take a call: a single sequence's MSA at any length ColabFold folds; an MSA of a few
# rows keeps the paths tuned for it
MAX_ROWS = 2048


def supported(m, k, n):
  """m rows of k channels into n: the A100, k a whole power-of-two tile, n in 64-column chunks."""
  return (not is_rocm() and compute_capability() == 80 and m <= MAX_ROWS and k & (k - 1) == 0 and 64 <= k <= 256
          and n % 64 == 0)


def _rows(m):
  # (swept at 72, 136 and 264 rows: 16-row blocks, more of them than warps would fill)
  return 16 if m <= 512 else 32


def _ln_linear_kernel(x_ref, *refs, eps, m, block_m, norm, bias, mode):
  # program (row block, column chunk): act(LN(x) @ W[:, chunk] + b[chunk])
  refs = list(refs)
  s_ref, o_ref = (refs.pop(0), refs.pop(0)) if norm else (None, None)
  w_ref = refs.pop(0)
  b_ref = refs.pop(0) if bias else None
  wg_ref, bg_ref = (refs.pop(0), refs.pop(0)) if mode == "gated" else (None, None)
  out_ref, = refs
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m
  x = plgpu.load(x_ref, mask=rows[:, None], other=0.0)
  y = ln_rows(x.astype(jnp.float32), s_ref, o_ref, eps).astype(w_ref.dtype) if norm else x.astype(w_ref.dtype)
  v = _dot(y, w_ref[...])
  if b_ref is not None:
    v = v + b_ref[...][None, :].astype(jnp.float32)
  if mode == "relu":
    v = jnp.maximum(v, 0.0)
  elif mode == "gated":
    v = v * sigmoid(_dot(y, wg_ref[...]) + bg_ref[...][None, :].astype(jnp.float32))
  plgpu.store(out_ref, v.astype(out_ref.dtype), mask=rows[:, None])


@layered.jit(static_argnames=("mode", "eps", "out_dtype", "block_m", "block_n", "num_warps"))
def ln_linear(x, ln_scale, ln_offset, w, b=None, wg=None, bg=None, *, mode="linear", eps=1e-5, out_dtype=None,
              block_m=None, block_n=64, num_warps=4):
  """act(LN(x) @ w + b) for x [M, K], w [K, N]: mode "linear", "relu", or "gated", which multiplies by
  sigmoid(LN(x) @ wg + bg). ln_scale None: x is normed already. w and wg in one dtype, the dot's; the result in
  out_dtype, else x's."""
  m, k = x.shape
  n = w.shape[1]
  assert (mode == "gated") == (wg is not None) and n % block_n == 0, (mode, n)
  block_m = block_m or _rows(m)
  norm, bias = ln_scale is not None, b is not None
  vec = pl.BlockSpec((k,), lambda i, j: (0,))
  wspec = pl.BlockSpec((k, block_n), lambda i, j: (0, j))
  bspec = pl.BlockSpec((block_n,), lambda i, j: (j,))
  args, specs = [x], [pl.BlockSpec((block_m, k), lambda i, j: (i, 0))]
  if norm:
    args, specs = args + [ln_scale, ln_offset], specs + [vec, vec]
  args, specs = args + [w], specs + [wspec]
  if bias:
    args, specs = args + [b], specs + [bspec]
  if mode == "gated":
    args, specs = args + [wg, bg], specs + [wspec, bspec]
  return layered.pallas_call(
      functools.partial(_ln_linear_kernel, eps=eps, m=m, block_m=block_m, norm=norm, bias=bias, mode=mode),
      grid=(pl.cdiv(m, block_m), n // block_n),
      in_specs=specs,
      out_specs=pl.BlockSpec((block_m, block_n), lambda i, j: (i, j)),
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.dtype(out_dtype) if out_dtype is not None else x.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=2),
      name="small_ln_linear",
      weights=range(1, len(args)),
  )(*args)


def ref_ln_linear(x, ln_scale, ln_offset, w, b=None, wg=None, bg=None, *, mode="linear", eps=1e-5, out_dtype=None,
                  **_):
  xf = x.astype(jnp.float32)
  y = xf if ln_scale is None else ref_ln(xf, ln_scale, ln_offset, eps)
  v = y @ w.astype(jnp.float32)
  if b is not None:
    v = v + b.astype(jnp.float32)
  if mode == "relu":
    v = jax.nn.relu(v)
  elif mode == "gated":
    v = v * jax.nn.sigmoid(y @ wg.astype(jnp.float32) + bg.astype(jnp.float32))
  return v.astype(out_dtype or x.dtype)


def _linear_add_kernel(h_ref, w_ref, b_ref, *refs, m, block_m, block_k, residual):
  # program (row block, column chunk): h @ W[:, chunk] + b[chunk] + residual, h's channels streamed block_k at a time
  r_ref, out_ref = refs if residual else (None,) + refs
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m

  def body(k, acc):
    ks = pl.ds(pl.multiple_of(k * block_k, block_k), block_k)
    return acc + _dot(plgpu.load(h_ref.at[:, ks], mask=rows[:, None], other=0.0), w_ref[ks, :])

  acc = jnp.zeros((block_m, w_ref.shape[1]), jnp.float32)
  out = jax.lax.fori_loop(0, h_ref.shape[1] // block_k, body, acc) + b_ref[...][None, :].astype(jnp.float32)
  if r_ref is not None:
    out = out + plgpu.load(r_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
  plgpu.store(out_ref, out.astype(out_ref.dtype), mask=rows[:, None])


@layered.jit(static_argnames=("block_m", "block_n", "block_k", "num_warps"))
def linear_add(h, w, b, residual=None, *, block_m=None, block_n=32, block_k=None, num_warps=4):
  """h [M, K] @ w [K, C] + b, plus residual [M, C] when given (whose buffer and dtype the result takes; else h's)."""
  m, k = h.shape
  c = w.shape[1]
  block_m = block_m or _rows(m)
  block_k = block_k or min(k, 256)
  assert c % block_n == 0 and k % block_k == 0, (k, c)
  rows = pl.BlockSpec((block_m, block_n), lambda i, j: (i, j))
  extra = [] if residual is None else [residual]
  return layered.pallas_call(
      functools.partial(_linear_add_kernel, m=m, block_m=block_m, block_k=block_k, residual=residual is not None),
      grid=(pl.cdiv(m, block_m), c // block_n),
      in_specs=[pl.BlockSpec((block_m, k), lambda i, j: (i, 0)), pl.BlockSpec((k, block_n), lambda i, j: (0, j)),
                pl.BlockSpec((block_n,), lambda i, j: (j,))] + [rows] * len(extra),
      out_specs=rows,
      out_shape=jax.ShapeDtypeStruct((m, c), h.dtype if residual is None else residual.dtype),
      input_output_aliases={} if residual is None else {3: 0},
      # (three stages: the K loop's tiles in flight - 8.4 against 9.0 us a call in the sweep)
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=3),
      name="small_linear_add",
      weights=(1, 2),
  )(h, w, b, *extra)


def ref_linear_add(h, w, b, residual=None, **_):
  out = h.astype(jnp.float32) @ w.astype(jnp.float32) + b.astype(jnp.float32)
  if residual is None:
    return out.astype(h.dtype)
  return (out + residual.astype(jnp.float32)).astype(residual.dtype)


def transition(x, ln_scale, ln_offset, w1, b1, w2, b2, *, eps=1e-5, add_input=False):
  """relu(LN(x) @ w1 + b1) @ w2 + b2 (+ x): the transition in two launches."""
  h = ln_linear(x, ln_scale, ln_offset, w1, b1, mode="relu", eps=eps, out_dtype=w2.dtype)
  return linear_add(h, w2, b2, x) if add_input else linear_add(h, w2, b2).astype(x.dtype)
