"""Pallas/Triton fused AF2 transition: LayerNorm -> Linear -> relu -> Linear in one kernel.

fused_ops pairs it with a backward through the reference. The [M, factor*C] hidden activation never leaves the SM: each row
tile streams the hidden dim in chunks, accumulating the second projection in fp32.

  out = relu(LN(x) @ w1 + b1) @ w2 + b2
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from colabfold_kernels import cuda_ops, layered
from colabfold_kernels.device import compute_capability, is_rocm

_dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)


def ln_rows(x, scale_ref, offset_ref, eps):
  """In a kernel: the float32 rows x [block_m, C] layer-normed, scaled and offset."""
  mean = jnp.mean(x, axis=-1, keepdims=True)
  d = x - mean
  var = jnp.mean(d * d, axis=-1, keepdims=True)
  y = d * jax.lax.rsqrt(var + eps)
  return y * scale_ref[...][None, :].astype(jnp.float32) + offset_ref[...][None, :].astype(jnp.float32)


def unless_padding(keep_ref, rows, compute, padding, other=-1):
  """In a kernel: compute() for a row block with a row keep_ref marks (> 0), padding() for one of zeros (the bucket's
  padding: its rows then skip the work and get what padding() stores), nothing for one below zero everywhere (outside
  what any consumer reads: not even written). Rows past the array count as other. keep_ref None: always compute()."""
  if keep_ref is None:
    compute()
    return
  top = jnp.max(plgpu.load(keep_ref, mask=rows, other=other).astype(jnp.float32))
  pl.when(top > 0)(compute)
  pl.when(top == 0)(padding)


def _ptx(op, x):
  """In a kernel: one f32 PTX instruction op on x."""
  [r] = plgpu.elementwise_inline_asm(f"{op} $0, $1;", args=[x], constraints="=f,f", pack=1,
                                     result_shape_dtypes=[jax.ShapeDtypeStruct(x.shape, jnp.float32)])
  return r


def sigmoid(x):
  """In a kernel: t / (1 + t) or 1 / (1 + t), t = 2^(-|x| log2 e), as ex2 and rcp.approx on CUDA. Exact in both tails,
  unlike 0.5 + 0.5 tanh(x / 2), which cancels below x ~ -8, where IntelliFold-v2's gates and swish inputs sit."""
  if is_rocm():
    return jax.nn.sigmoid(x)
  x = x.astype(jnp.float32)
  t = _ptx("ex2.approx.ftz.f32", jnp.abs(x) * -1.4426950408889634)
  r = _ptx("rcp.approx.ftz.f32", 1.0 + t)
  return jnp.where(x >= 0, r, t * r)


def swish(x):
  """In a kernel: x sigmoid(x)."""
  if is_rocm():
    return jax.nn.swish(x)
  return x * sigmoid(x)


def tanh_sigmoid(x):
  """A sigmoid whose in-kernel form (fast) is 0.5 + 0.5 tanh(x / 2) on one tanh.approx.f32 (CUDA): 3 instructions where
  sigmoid's ex2/rcp form is 8, |error| <= ~2.5e-4 absolute - for a gate where that is below the rounding of what it
  gates (AF2's triangle multiplication, as its CUDA kernel takes it), not one whose values sit in the lower tail."""
  return jax.nn.sigmoid(x)


def _tanh_sigmoid(x):
  if is_rocm():
    return jax.nn.sigmoid(x)
  return _ptx("tanh.approx.f32", x.astype(jnp.float32) * 0.5) * 0.5 + 0.5


def fast(activation):
  """The in-kernel form of a sigmoid or swish activation; any other passes through."""
  return {jax.nn.sigmoid: sigmoid, jax.nn.swish: swish, tanh_sigmoid: _tanh_sigmoid}.get(activation, activation)


def ref_ln(xf, scale, offset, eps):
  """The float32 reference LayerNorm over the last axis."""
  mean = xf.mean(-1, keepdims=True)
  var = ((xf - mean) ** 2).mean(-1, keepdims=True)
  return (xf - mean) * jax.lax.rsqrt(var + eps) * scale + offset


def _kernel(x_ref, s_ref, o_ref_ln, w1_ref, b1_ref, w2_ref, b2_ref, *refs, eps, m, block_m, chunk, add_input, acc16=False,
            keep=False, next_ln=False, reload=False):
  # next_ln: a LayerNorm's scale and offset follow, and a second output takes LN(the output) from the rows in registers
  # reload (with add_input, whose output is x's buffer): the residual is read again from that buffer at the end, where
  # the f32 rows held through the loop are block_m * C / threads registers a thread (128 at the widths that take it)
  refs = list(refs)
  keep_ref = refs.pop(0) if keep else None
  ns_ref, no_ref = (refs.pop(0), refs.pop(0)) if next_ln else (None, None)
  o_ref = refs.pop(0)
  y_ref = refs.pop(0) if next_ln else None
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m

  def compute():
    x = plgpu.load(x_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
    y = ln_rows(x, s_ref, o_ref_ln, eps)
    y = y.astype(w1_ref.dtype)

    def body(k, acc):
      ks = pl.ds(pl.multiple_of(k * chunk, chunk), chunk)
      h = _dot(y, w1_ref[:, ks]) + b1_ref[ks][None, :].astype(jnp.float32)
      if acc16:
        return acc + jnp.dot(jnp.maximum(h, 0.0).astype(jnp.float16), w2_ref[ks, :].astype(jnp.float16),
                             preferred_element_type=jnp.float16)
      h = jnp.maximum(h, 0.0).astype(w2_ref.dtype)
      return acc + _dot(h, w2_ref[ks, :])

    acc = jnp.zeros((block_m, w2_ref.shape[1]), jnp.float16 if acc16 else jnp.float32)
    acc = jax.lax.fori_loop(0, w1_ref.shape[1] // chunk, body, acc).astype(jnp.float32)
    out = acc + b2_ref[...][None, :].astype(jnp.float32)
    if add_input and reload:
      # (through o_ref, the same memory: a second load of x_ref is merged with the first, and the rows stay held)
      out = out + plgpu.load(o_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
    elif add_input:
      out = out + x
    rounded = out.astype(o_ref.dtype)
    plgpu.store(o_ref, rounded, mask=rows[:, None])
    if y_ref is not None:
      plgpu.store(y_ref, ln_rows(rounded.astype(jnp.float32), ns_ref, no_ref, eps).astype(y_ref.dtype),
                  mask=rows[:, None])

  def padding():  # a block keep marks nowhere: zeros; with add_input the output is x's buffer, which holds x already
    if not add_input:
      plgpu.store(o_ref, jnp.zeros(o_ref.shape, o_ref.dtype), mask=rows[:, None])
    if y_ref is not None:
      kept = (plgpu.load(x_ref, mask=rows[:, None], other=0.0).astype(jnp.float32) if add_input
              else jnp.zeros(o_ref.shape, jnp.float32))
      plgpu.store(y_ref, ln_rows(kept, ns_ref, no_ref, eps).astype(y_ref.dtype), mask=rows[:, None])

  unless_padding(keep_ref, rows, compute, padding)


def supported(c, hdim):
  # gfx1151: 1.9x over XLA at 128 channels, no faster at 256; the A100 keeps 256 too, as keep skips an MSA's padded rows
  return c & (c - 1) == 0 and 16 <= c <= (128 if is_rocm() else 256) and hdim % 64 == 0


def emits_ln(c, hdim, m, dtypes):
  """Whether fused_transition_ln's kernel is the one fused_transition runs for these shapes: AF2's MSA transition on
  the A100 where neither CckMsaTransition nor the small pairs' XLA GEMMs take it."""
  return (not is_rocm() and compute_capability() == 80 and c == 256 and hdim % 64 == 0 and m * c > SMALL_XLA
          and not (cuda_ops.msa_transition_supported(c, hdim, m, dtypes)
                   and cuda_ops.available("msa_transition", cuda_ops.MSA_TRANSITION)))


@functools.partial(jax.jit, static_argnames=("eps", "ln_dtype"))
def fused_transition_ln(x, ln_scale, ln_offset, w1, b1, w2, b2, next_scale, next_offset, keep=None, *, eps=1e-5,
                        ln_dtype=None):
  """(x + transition(x), LN(that) with next_scale and next_offset in ln_dtype): the residual update and the next
  module's LayerNorm from the same rows in registers, where that LayerNorm is a pass of its own over the MSA (AF2's
  next block's row attention). For the shapes emits_ln names."""
  return fused_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep, eps=eps, add_input=True,
                          next_ln=(next_scale, next_offset, jnp.dtype(ln_dtype or x.dtype).name))


def ref_transition_ln(x, ln_scale, ln_offset, w1, b1, w2, b2, next_scale, next_offset, keep=None, *, eps=1e-5,
                      ln_dtype=None):
  out = ref_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep, eps=eps, add_input=True).astype(x.dtype)
  return out, ref_ln(out.astype(jnp.float32), next_scale, next_offset, eps).astype(ln_dtype or x.dtype)


def fused_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep=None, *, eps=1e-5, add_input=False, block_m=None,
                     chunk=None, num_warps=None, num_stages=None, acc16=None, next_ln=None):
  """fused_transition's jitted body takes next_ln's arrays apart from its static dtype."""
  if next_ln is None:
    return _fused_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep, eps=eps, add_input=add_input,
                             block_m=block_m, chunk=chunk, num_warps=num_warps, num_stages=num_stages, acc16=acc16)
  return _fused_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep, next_ln[0], next_ln[1], eps=eps,
                           add_input=add_input, block_m=block_m, chunk=chunk, num_warps=num_warps,
                           num_stages=num_stages, acc16=acc16, ln_dtype=next_ln[2])


@layered.jit(static_argnames=("eps", "add_input", "block_m", "chunk", "num_warps", "num_stages", "acc16", "ln_dtype"))
def _fused_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep=None, next_scale=None, next_offset=None, *, eps=1e-5,
                      add_input=False, block_m=None, chunk=None, num_warps=None, num_stages=None, acc16=None,
                      ln_dtype=None):
  """x [..., C]; ln_scale/ln_offset [C]; w1 [C, H]; b1 [H]; w2 [H, C]; b2 [C]. Returns x's shape.

  add_input returns x + transition(x), the residual update, from the tile already loaded.
  keep [...]: a row block it marks nowhere (padding) skips the transition; the rows it marks are computed as without it.
  With add_input the output aliases x, so a skipped block writes nothing.
  """
  c = x.shape[-1]
  hdim = w1.shape[1]
  xf = x.reshape(-1, c)
  m = xf.shape[0]
  # swept on sm_120 and gfx1151: the fp32 [block_m, C] accumulator lives in registers
  wide, rocm = c > 128, is_rocm()
  emit = next_scale is not None
  if (not rocm and add_input and block_m is None and compute_capability() == 80 and not emit
      and cuda_ops.msa_transition_supported(c, hdim, m, (x.dtype, w1.dtype, b1.dtype, w2.dtype, b2.dtype))
      and cuda_ops.available("msa_transition", cuda_ops.MSA_TRANSITION)):
    # AF2's MSA transition on the A100: cuBLASLt's GEMMs with the bias, ReLU and residual in their epilogues, 1.15x the
    # fused kernel (whose 16 x 256 output a warp reads each weight fragment for one MMA). keep: every row is computed,
    # as the kernel computes a live block's
    return cuda_ops.msa_transition(xf, ln_scale, ln_offset, w1, b1, w2, b2, eps=eps).reshape(x.shape)
  if not rocm and compute_capability() == 80 and m * c <= SMALL_XLA and block_m is None and not emit:
    # a few row blocks stream the whole weights through one or two SMs: on the A100 cuBLAS's split GEMMs are 5-12x
    # faster below ~half a million elements (AF2's single-sequence MSA, small pairs). Same roundings as the kernel.
    from colabfold_kernels import small
    if small.supported(m, c, hdim) and x.dtype == w1.dtype == w2.dtype:
      # a single sequence's MSA (a few hundred rows): two kernels that split the weights' columns over the grid, where
      # XLA ran two GEMMs and three elementwise kernels (20 -> 9.5 us a call at 72 rows). keep: as below
      return small.transition(xf, ln_scale, ln_offset, w1, b1, w2, b2, eps=eps, add_input=add_input).reshape(x.shape)
    return _xla_transition(xf, ln_scale, ln_offset, w1, b1, w2, b2, keep, eps=eps, add_input=add_input).reshape(x.shape)
  sm80_128 = not rocm and compute_capability() == 80 and c == 128 and hdim % 128 == 0 and m <= 300_000
  # the A100 below 16,384 rows (a pair under ~128 residues): 64-row blocks fill more of the GPU, the intermediate in
  # 128-column chunks - 1.37x at 5,184 rows, and 1.2-1.35x slower from 69,696 up
  sm80_small = sm80_128 and m < 16_384
  # (264^2: 64-row blocks, 1.05x) - without keep. With it (the model's call: a block's branch on its rows) 128-row
  # blocks and an f32 accumulator are the faster form from 16,384 rows: 136 / 200 / 264 / 392 / 528 tokens
  # 0.064 -> 0.054, 0.093 -> 0.081, 0.150 -> 0.122, 0.290 -> 0.269, 0.476 -> 0.452 ms, level at 784
  kept = sm80_128 and m >= 16_384  # (and without keep now the accumulator is f32 either way)
  sm80_mid = sm80_128 and m < 131_072 and not kept
  block_m = block_m or (64 if wide or rocm or sm80_small or sm80_mid else 128)
  chunk = chunk or (128 if sm80_small else None)
  # the A100 at 128 channels: 64-column chunks over 4 warps, 1.09x over 128 x 8 at 528 tokens
  chunk = chunk or (64 if wide or sm80_128 else 32)
  # and at 256 (AF2's MSA): 4 warps, 1.33x over 8 at 135,168 rows
  sm80_wide = wide and not rocm and compute_capability() == 80
  num_warps = num_warps or (8 if wide and not sm80_wide else 4)
  # and its second dot accumulated in f16 from 16,384 rows (half the output tile's registers): 0.315 -> 0.294 ms at
  # 32,768 rows, 1.12 -> 1.06 at 135,168, 4.25 -> 4.03 at 540,672, the error against the f32 reference unchanged
  # (3.8e-3); 3% slower at 4,096 rows. Not at 128 channels (AF2's pair): 3% there without keep, and slower with it
  # (above) - and keep's rows are computed as without it, so one accumulator serves both
  acc16 = (sm80_wide and m >= 16_384) if acc16 is None else acc16
  num_stages = num_stages or (1 if wide or rocm else 2)
  assert c & (c - 1) == 0 and 16 <= c <= 256 and hdim % 64 == 0, (c, hdim)
  vec = lambda n: pl.BlockSpec((n,), lambda i: (0,))
  rows = pl.BlockSpec((block_m, c), lambda i: (i, 0))
  n_in = 7 + (keep is not None) + 2 * emit
  out = layered.pallas_call(
      functools.partial(_kernel, eps=eps, m=m, block_m=block_m, chunk=chunk, add_input=add_input, acc16=acc16,
                        keep=keep is not None, next_ln=emit,
                        # the A100 where a block's rows are 16,384 elements (AF2's MSA, and its pair from 131,072 rows):
                        # 135,168 x 256 1.054 -> 1.024 ms, 278,784 x 128 0.530 -> 0.507; slower with half the rows
                        # (69,696 x 128: 0.160 -> 0.168)
                        reload=add_input and not rocm and compute_capability() == 80 and block_m * c >= 16_384),
      grid=(pl.cdiv(m, block_m),),
      in_specs=[rows, vec(c), vec(c),
                pl.BlockSpec((c, hdim), lambda i: (0, 0)), vec(hdim),
                pl.BlockSpec((hdim, c), lambda i: (0, 0)), vec(c)]
           + ([] if keep is None else [pl.BlockSpec((block_m,), lambda i: (i,))])
           + ([vec(c), vec(c)] if emit else []),
      out_specs=[rows, rows] if emit else rows,
      out_shape=([jax.ShapeDtypeStruct((m, c), x.dtype), jax.ShapeDtypeStruct((m, c), jnp.dtype(ln_dtype))] if emit
                 else jax.ShapeDtypeStruct((m, c), x.dtype)),
      input_output_aliases={0: 0} if add_input else {},
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
      name="fused_transition",
      # (the LayerNorms and both linears: read from the stack's parameters inside a layer stack)
      weights=(1, 2, 3, 4, 5, 6) + ((n_in - 2, n_in - 1) if emit else ()),
  )(xf, ln_scale, ln_offset, w1, b1, w2, b2, *([] if keep is None else [keep.reshape(m)]),
    *([next_scale, next_offset] if emit else []))
  return (out[0].reshape(x.shape), out[1].reshape(x.shape)) if emit else out.reshape(x.shape)


def split_supported(c, hdim, m, dtypes):
  """Whether split_transition is the form to run: AF2's MSA transition on the A100 where CckMsaTransition is not there
  to take it, from SPLIT_ROWS rows. The caller then has LN(x) made by the module before (output_projection_ln)."""
  return (not is_rocm() and compute_capability() == 80 and c == 256 and hdim == 1024 and m >= SPLIT_ROWS
          and not (cuda_ops.msa_transition_supported(c, hdim, m, dtypes)
                   and cuda_ops.available("msa_transition", cuda_ops.MSA_TRANSITION)))


def _relu_proj_kernel(h_ref, b1_ref, w2_ref, b2_ref, *refs, eps, m, block_m, chunk, keep=False, next_ln=False):
  # split_transition's second half: x + ReLU(h + b1) w2 + b2 for a block of rows, h streamed chunk columns at a time;
  # next_ln as _kernel's. The output is x's buffer, read at the end.
  refs = list(refs)
  keep_ref = refs.pop(0) if keep else None
  ns_ref, no_ref = (refs.pop(0), refs.pop(0)) if next_ln else (None, None)
  _, o_ref = refs.pop(0), refs.pop(0)
  y_ref = refs.pop(0) if next_ln else None
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m

  def emit(out):
    if y_ref is not None:
      plgpu.store(y_ref, ln_rows(out, ns_ref, no_ref, eps).astype(y_ref.dtype), mask=rows[:, None])

  def compute():
    def body(k, acc):
      ks = pl.ds(pl.multiple_of(k * chunk, chunk), chunk)
      h = plgpu.load(h_ref.at[:, ks], mask=rows[:, None], other=0.0).astype(jnp.float32)
      h = jnp.maximum(h + b1_ref[ks][None, :].astype(jnp.float32), 0.0).astype(w2_ref.dtype)
      return acc + _dot(h, w2_ref[ks, :])

    acc = jax.lax.fori_loop(0, h_ref.shape[1] // chunk, body, jnp.zeros((block_m, w2_ref.shape[1]), jnp.float32))
    out = acc + b2_ref[...][None, :].astype(jnp.float32)
    out = out + plgpu.load(o_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
    rounded = out.astype(o_ref.dtype)
    plgpu.store(o_ref, rounded, mask=rows[:, None])
    emit(rounded.astype(jnp.float32))

  def padding():  # a block keep marks nowhere: the output's buffer holds x already
    emit(plgpu.load(o_ref, mask=rows[:, None], other=0.0).astype(jnp.float32))

  unless_padding(keep_ref, rows, compute, padding)


def split_transition(x, y, w1, b1, w2, b2, keep=None, *, eps=1e-5):
  """x + ReLU(y w1 + b1) w2 + b2 for y = LN(x) already made, x's shape: fused_transition's residual update with the
  first projection a GEMM of XLA's (cuBLAS) and the bias, ReLU, second projection and residual one kernel reading its
  result. For the shapes split_supported names, against fused_transition_ln (whose kernel holds both projections' tiles,
  two blocks an SM): 512 x 72 / 136 / 264 / 528 rows 0.349 -> 0.305, 0.614 -> 0.510, 1.07 -> 0.92, 2.07 -> 1.81 ms, the
  error against the f32 reference 3.8e-3 -> 3.5e-3; LN(x) not counted - the module before emits it from its rows
  (0.05 ms at 512 x 264). The kernel is bound by the hidden activation's traffic: no tile, warp count or cap moves it.
  keep as fused_transition's."""
  return _split_transition(x, y, w1, b1, w2, b2, keep, eps=eps)


def split_transition_ln(x, y, w1, b1, w2, b2, next_scale, next_offset, keep=None, *, eps=1e-5, ln_dtype=None):
  """split_transition's (x + transition(x), LN(that) with next_scale and next_offset in ln_dtype), as
  fused_transition_ln's."""
  return _split_transition(x, y, w1, b1, w2, b2, keep, next_scale, next_offset, eps=eps,
                           ln_dtype=jnp.dtype(ln_dtype or x.dtype).name)


@functools.partial(jax.jit, static_argnames=("eps", "ln_dtype"))
def _split_transition(x, y, w1, b1, w2, b2, keep=None, next_scale=None, next_offset=None, *, eps=1e-5, ln_dtype=None):
  c, hdim = w1.shape
  xf = x.reshape(-1, c)
  m = xf.shape[0]
  emit = next_scale is not None
  # f16 for the GEMM and its result (cuBLAS's fp16 kernel; 2% over bf16), the second dot accumulated in f32
  h = jnp.dot(y.reshape(m, c).astype(jnp.float16), w1.astype(jnp.float16))
  block_m, chunk = 64, 64
  vec = lambda n: pl.BlockSpec((n,), lambda i: (0,))
  rows = pl.BlockSpec((block_m, c), lambda i: (i, 0))
  out = pl.pallas_call(
      functools.partial(_relu_proj_kernel, eps=eps, m=m, block_m=block_m, chunk=chunk, keep=keep is not None,
                        next_ln=emit),
      grid=(pl.cdiv(m, block_m),),
      in_specs=[pl.BlockSpec((block_m, hdim), lambda i: (i, 0)), vec(hdim), pl.BlockSpec((hdim, c), lambda i: (0, 0)),
                vec(c)]
           + ([] if keep is None else [pl.BlockSpec((block_m,), lambda i: (i,))])
           + ([vec(c), vec(c)] if emit else []) + [rows],
      out_specs=[rows, rows] if emit else rows,
      out_shape=([jax.ShapeDtypeStruct((m, c), x.dtype), jax.ShapeDtypeStruct((m, c), jnp.dtype(ln_dtype))] if emit
                 else jax.ShapeDtypeStruct((m, c), x.dtype)),
      input_output_aliases={4 + (keep is not None) + 2 * emit: 0},
      # three stages: 0.94 -> 0.89 ms over two at 135,168 rows
      compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=3),
      name="relu_projection",
  )(h, b1, w2, b2, *([] if keep is None else [keep.reshape(m)]), *([next_scale, next_offset] if emit else []), xf)
  return (out[0].reshape(x.shape), out[1].reshape(x.shape)) if emit else out.reshape(x.shape)


def ref_split_transition(x, y, w1, b1, w2, b2, keep=None, *, eps=1e-5):
  """float32 reference."""
  f = lambda a: a.astype(jnp.float32)
  return f(x) + jax.nn.relu(f(y) @ f(w1) + f(b1)) @ f(w2) + f(b2)


def ref_split_transition_ln(x, y, w1, b1, w2, b2, next_scale, next_offset, keep=None, *, eps=1e-5, ln_dtype=None):
  out = ref_split_transition(x, y, w1, b1, w2, b2, keep, eps=eps).astype(x.dtype)
  return out, ref_ln(out.astype(jnp.float32), next_scale, next_offset, eps).astype(ln_dtype or x.dtype)


SMALL_XLA = 1 << 19
SPLIT_ROWS = 16_384


def _xla_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep, *, eps, add_input):
  xf = x.astype(jnp.float32)
  y = ref_ln(xf, ln_scale, ln_offset, eps).astype(w1.dtype)
  h = jax.nn.relu(jnp.dot(y, w1, preferred_element_type=jnp.float32) + b1.astype(jnp.float32)).astype(w2.dtype)
  # keep: the kernel computes a live block's rows whatever keep says, and padding rows only feed masked work
  out = jnp.dot(h, w2, preferred_element_type=jnp.float32) + b2.astype(jnp.float32)
  return (out + xf if add_input else out).astype(x.dtype)


def ref_transition(x, ln_scale, ln_offset, w1, b1, w2, b2, keep=None, *, eps=1e-5, add_input=False):
  """float32 reference."""
  xf = x.astype(jnp.float32)
  y = ref_ln(xf, ln_scale, ln_offset, eps)
  h = jax.nn.relu(y @ w1.astype(jnp.float32) + b1.astype(jnp.float32))
  return h @ w2.astype(jnp.float32) + b2.astype(jnp.float32) + (xf if add_input else 0)


def _glu_kernel(x_ref, s_ref, o_ref_ln, wa_ref, wb_ref, wo_ref, *refs, eps, m, block_m, chunk, add_input,
                activation):
  keep_ref, o_ref = refs if len(refs) == 2 else (None,) + refs
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m

  def compute():
    x = plgpu.load(x_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
    y = ln_rows(x, s_ref, o_ref_ln, eps)
    y = y.astype(wa_ref.dtype)

    def body(k, acc):
      ks = pl.ds(pl.multiple_of(k * chunk, chunk), chunk)
      h = fast(activation)(_dot(y, wa_ref[:, ks])) * _dot(y, wb_ref[:, ks])
      return acc + _dot(h.astype(wo_ref.dtype), wo_ref[ks, :])

    acc = jnp.zeros((block_m, wo_ref.shape[1]), jnp.float32)
    acc = jax.lax.fori_loop(0, wa_ref.shape[1] // chunk, body, acc)
    if keep_ref is not None:
      keep = plgpu.load(keep_ref, mask=rows, other=0.0).astype(jnp.float32)
      acc = acc * jnp.maximum(keep, 0.0)[:, None]
    if add_input:
      acc = acc + x
    plgpu.store(o_ref, acc.astype(o_ref.dtype), mask=rows[:, None])

  def padding():  # keep 0 on every row: what compute() gives them, without the transition
    out = plgpu.load(x_ref, mask=rows[:, None], other=0.0) if add_input else jnp.zeros(o_ref.shape, o_ref.dtype)
    plgpu.store(o_ref, out.astype(o_ref.dtype), mask=rows[:, None])

  unless_padding(keep_ref, rows, compute, padding)


def glu_supported(c, hdim):
  return c & (c - 1) == 0 and 16 <= c <= 512 and hdim % 64 == 0


@functools.partial(jax.jit, static_argnames=("eps", "add_input", "activation", "block_m", "chunk", "num_warps",
                                             "num_stages"))
def fused_glu_transition(x, ln_scale, ln_offset, wa, wb, wo, keep=None, *, eps=1e-5, add_input=False,
                         activation=jax.nn.swish, block_m=None, chunk=32, num_warps=None, num_stages=None):
  """AF3's transition: LN(x) -> activation(. @ wa) * (. @ wb) -> @ wo, no biases; x [..., C], wa/wb [C, H], wo [H, C].

  keep [...] scales each output row (OpenFold3's output mask); add_input returns x + that from the tile already loaded.
  A row block keep zeroes entirely skips the transition (the bucket's padding). The output does not alias x: aliased,
  Triton compiled the 512-channel kernel 9x slower (226 vs 25 ms at 262,144 rows), even with no block skipped.
  """
  c, hdim = x.shape[-1], wa.shape[1]
  assert glu_supported(c, hdim), (c, hdim)
  # swept on sm_120 at 832 tokens: 128 channels 1.00 ms vs 2.06 unfused, 64 channels 0.20 vs 0.71;
  # ROCm takes the AF2 transition's tiles, three 128-channel stages would not fit gfx1151's 64 KB
  wide = c >= 128 and not is_rocm()
  if c > 128:
    # the fp32 [block_m, C] accumulator takes the registers: 32 rows x 4 warps, swept on gfx1151 at 256 tokens
    # (256 channels: 8.4 against XLA's 40 ms, 512: 91 against 148)
    block_m, num_warps, num_stages = block_m or 32, num_warps or 4, num_stages or 1
  block_m = block_m or (128 if wide else 64)
  num_warps = num_warps or (8 if wide else 4)
  num_stages = num_stages or (3 if wide else 1)
  xf = x.reshape(-1, c)
  m = xf.shape[0]
  vec = pl.BlockSpec((c,), lambda i: (0,))
  full = lambda a, b: pl.BlockSpec((a, b), lambda i: (0, 0))
  out = pl.pallas_call(
      functools.partial(_glu_kernel, eps=eps, m=m, block_m=block_m, chunk=chunk, add_input=add_input,
                        activation=activation),
      grid=(pl.cdiv(m, block_m),),
      in_specs=[pl.BlockSpec((block_m, c), lambda i: (i, 0)), vec, vec, full(c, hdim), full(c, hdim), full(hdim, c)]
           + ([] if keep is None else [pl.BlockSpec((block_m,), lambda i: (i,))]),
      out_specs=pl.BlockSpec((block_m, c), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((m, c), x.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
      name="fused_glu_transition",
  )(xf, ln_scale, ln_offset, wa.astype(x.dtype), wb.astype(x.dtype), wo.astype(x.dtype),
    *([] if keep is None else [keep.reshape(m)]))
  return out.reshape(x.shape)


def ref_glu_transition(x, ln_scale, ln_offset, wa, wb, wo, keep=None, *, eps=1e-5, add_input=False,
                       activation=jax.nn.swish):
  """float32 reference."""
  xf = x.astype(jnp.float32)
  y = ref_ln(xf, ln_scale, ln_offset, eps)
  h = activation(y @ wa.astype(jnp.float32)) * (y @ wb.astype(jnp.float32))
  out = h @ wo.astype(jnp.float32)
  if keep is not None:
    out = out * keep.astype(jnp.float32)[..., None]
  return out + (xf if add_input else 0)
