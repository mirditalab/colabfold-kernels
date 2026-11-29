"""Pallas/Triton flash attention reading q/k/v/gate in place from one packed projection.

fused_ops pairs it with a backward through tri_flash. p is [X, Y, G, H, D] with slots q, k, v and, when G == 4, the gate,
as produced by a single [X*Y, a] x [a, G*H*D] GEMM. Rows attend along Y (batch X); columns
attend along X (batch Y), so column attention needs no transposed copy of its input or output.

  o[x, y, h] = sigmoid(g + gb_h) * softmax_k(scale * q . k + bias_{h,q,k} if kmask else -inf) . v

Output is [X, Y, H, D] in the input's layout.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from colabfold_kernels.device import HBM_CC, ampere_or_newer, compute_capability, is_rocm, l2_cache_size
from colabfold_kernels.transition import ln_rows, ref_ln, unless_padding
from colabfold_kernels.tri_flash import LOG2E, NEG, _chunks, _kernel, _pow2_tile, e4m3, fp8_supported
from colabfold_kernels.tri_mul import pallas_layer_norm
from colabfold_kernels import layered, regcap

_dot = functools.partial(jnp.dot, preferred_element_type=jnp.float32)
SLOT_LOOP = True
WIDE_SPLIT = True
# compute capabilities whose half-precision attention takes the narrow-tile options below
HALF_TUNED_CC = (80, 90)
GEMM_KEEP = True


@layered.jit(static_argnames=(
    "sm_scale", "column", "block_q", "block_k", "num_warps", "num_stages", "half", "out_dtype", "group", "trim",
    "maxnreg", "bias_ready", "seq_minor"))
def packed_attention(p, bias, kmask, gate_bias=None, kv=None, *, sm_scale, column=False, block_q=None,
                     block_k=None, num_warps=None, num_stages=None, half=None, out_dtype=None, group=None, trim=False,
                     maxnreg=None, bias_ready=False, seq_minor=False):
  """p [X, Y, G, H, D] (G = 3, or 4 with a gate); bias [H, Sq, Sk] or None; kmask [batch, Sk] bool;
  gate_bias [H, D] when G == 4. Rows: batch X, sequence Y; column: batch Y, sequence X.
  kv [X, Y, 2, H, D], the k and v slots in e4m3, leaves p with q and the gate: both dots then run e4m3.
  half: the softmax in f16, by default when p is f16 (a bf16 p's conversion in the kernel costs what it saves).
  The output is out_dtype, else p's. group: batches a q block runs adjacent (see the grid), 0 for none; by default 16
  once the bias outgrows half the L2, else none.
  trim: skip what padding costs (see trim_limits): a row's key blocks past its last unmasked key, and every query past
  the last token any row lets through; those queries and rows with no unmasked key give zeros.
  bias_ready: the bias comes [H, Sq, bias_stride(Sk)] in the half softmax's own form (f16, times -log2 e, the padding
  columns unwritten), as ln_projection's bias_rows writes it: no conversion pass over it here.
  seq_minor (rows only): p is [X, G, H, Y, D], ln_projection's seq_minor layout - a (slot, head)'s keys contiguous
  along the sequence, where the packed layout spreads a key tile's 64-byte pieces over a kilobyte each. The A100's
  triangle attention at 264 / 528 / 1,048 tokens: 0.164 -> 0.156, 0.772 -> 0.742, 5.42 -> 5.30 ms, the same bits."""
  kmask, lead, limits = split_kmask(kmask)
  if seq_minor:
    assert not column and kv is None
    X, G, H, Y, D = p.shape
  else:
    X, Y, G, H, D = p.shape
  rocm = is_rocm()
  half = (p.dtype == jnp.float16 and kv is None) if half is None else half
  assert not (half and kv is not None)
  G += 0 if kv is None else 2
  gated = G == 4
  assert G in (3, 4) and (gate_bias is not None) == gated
  nb, s = (Y, X) if column else (X, Y)
  chunks = _chunks(D)
  dk = chunks[-1][0] + chunks[-1][1]
  biased = bias is not None
  # a wide pair's triangle attention (256 channels and up: Chai-1's 4 heads of 64, IntelliFold-2's 8 of 64, Protenix-2's
  # 8 of 32, OpenDDE's 12 of 32; f16, biased, gated), swept at 512 tokens on the A100 and the H100. us a call, as it
  # was -> with these: A100 4x64 rows 1,113 -> 996, columns 1,111 -> 1,037; 8x64 2,149 -> 1,939, 2,170 -> 2,056; 8x32
  # rows 1,287 -> 1,208; 12x32 rows 1,955 -> 1,816 (their columns level). H100 4x64 623 -> 564, 753 -> 585; 8x64
  # 1,199 -> 1,074, 1,450 -> 1,111; 8x32 762 -> 701, 775 -> 716; 12x32 1,130 -> 1,038, 1,137 -> 1,059
  wide_pair = (half and biased and gate_bias is not None and kv is None and not rocm and H * D >= 256 and nb == s
               and D in (32, 64) and block_q is None and block_k is None and num_warps is None and maxnreg is None
               and num_stages is None and compute_capability() in (80, 90))
  if wide_pair and compute_capability() == 90:
    if D == 64:
      block_q, block_k, num_warps, num_stages, maxnreg = 128, 32, 4, 3, 128
    elif column:
      block_q, block_k, num_warps, num_stages, maxnreg = 128, 64, 4, 2, 128
    else:
      block_q, block_k, num_warps, num_stages, maxnreg = 64, 64, 2, 2, 128
  elif wide_pair and (D == 64 or not column):
    if D == 64 and column:
      block_q, block_k, num_warps, num_stages, maxnreg = 128, 32, 4, 2, 128
    elif D == 64:
      block_q, block_k, num_warps, num_stages = 128, 64, 4, 3
    else:
      block_q, block_k, num_warps, num_stages, maxnreg = 128, 32, 4, 3, 128
  # the A100's triangle attention (4 heads of 32, f16, biased): Triton's own register choice for 64 queries on 2 warps
  # halves the warps an SM holds; capped (regcap) that form wins for rows and short columns, longer columns cap at 96
  elif (half and biased and gate_bias is not None and kv is None and not rocm and H * D == 128 and D == 32
      and block_q is None and block_k is None and num_warps is None and maxnreg is None
      and compute_capability() in HBM_CC):
    if not column or s < 192:
      # (32 queries below 128 tokens; rows hold at 96 from 192 tokens)
      block_q, block_k, num_warps, maxnreg = 32 if s < 128 else 64, 32, 2, 112 if column or s < 192 else 96
      # rows from 256 tokens take 128 queries on 4 warps: capped at 128 with no query left over, else at 96 from 512
      if not column and s >= 256 and s % 128 == 0:
        block_q, num_warps, maxnreg = 128, 4, 128
      elif not column and s >= 512:
        block_q, num_warps, maxnreg = 128, 4, 96
        # seq_minor's contiguous keys take 64 a tile from 768 tokens, under 160 registers and three stages: 784 / 912 /
        # 1,048 / 1,304 tokens 2.24 -> 2.17, 3.50 -> 3.35, 5.30 -> 5.19, 9.97 -> 9.64 ms (656: 1% slower)
        if seq_minor and s >= 768 and num_stages is None:
          # (uncapped from 1,024: 1,048 / 1,304 tokens 5.20 -> 5.12, 9.64 -> 9.55 ms; slower uncapped below)
          block_k, maxnreg, num_stages = 64, 160 if s < 1024 else None, 3
    else:
      maxnreg = 128 if s % 128 == 0 else 96  # (128 with no query left over)
  # AF2's MSA attention on the A100 (8 heads of 32, f16), capped the same way: rows (biased) from 64 MSA rows, columns
  # (unbiased) on 128 queries x 32 keys for 256..768 MSA rows
  elif (half and gate_bias is not None and kv is None and not rocm and H * D == 256 and D == 32
        and block_q is None and block_k is None and num_warps is None and maxnreg is None
        and compute_capability() in HBM_CC):
    if biased and not column and nb >= 64:
      block_q, block_k, num_warps, maxnreg = 64, 32, 2, 128
    elif not biased and column and 256 <= s <= 768:
      block_q, block_k, num_warps, maxnreg = 128, 32, 4, 96
  # and the extra MSA stack's rows (8 heads of 8, f16, biased): 64 x 32 on 2 warps, two stages, below 512 tokens
  elif (half and biased and gate_bias is not None and kv is None and not rocm and H * D == 64 and D == 8 and not column
        and block_q is None and block_k is None and num_warps is None and maxnreg is None and num_stages is None
        and compute_capability() in HBM_CC and nb >= 32 and s < 512):
    block_q, block_k, num_warps, num_stages = 64, 32, 2, 2
  # bf16 on the H100 (the AF3 family): 64 x 64 on 4 warps, 3 stages, 7-22% over the default at the triangle and MSA shapes
  elif (not half and kv is None and not rocm and block_q is None and block_k is None and num_warps is None
        and num_stages is None and compute_capability() == 90):
    block_q, block_k, num_warps, num_stages = 64, 64, 4, 3
  num_warps = num_warps or 4
  # swept on sm_120 at the triangle and MSA shapes: 12-17% over block_q=64; half on the A100: rows 64 x 64, 1.2-1.4x
  # over 128 x 32 (fewer registers, more warps a scheduler), columns as they were when biased, 128 x 64 when unbiased
  # ROCm, swept for both softmaxes, rows and columns: 128 x 64 and one stage
  block_q = block_q or (128 if rocm else 64 if half and not column else 128)
  # the A100's half rows 256 wide (8 heads of 32, AF2's MSA): 32-key blocks
  a100_wide_rows = half and not column and not rocm and H * D >= 256 and compute_capability() in HBM_CC
  block_k = block_k or (32 if a100_wide_rows else 64 if rocm or (half and (not column or not biased))
                        else _pow2_tile(min(32, D)))
  fp8 = kv is not None
  assert not fp8 or fp8_supported(D, block_k), (D, block_k)
  # the A100's half rows: 3 stages
  num_stages = num_stages or (1 if rocm else 3 if column or (half and compute_capability() in HBM_CC and s > 128) else 2)
  # CUDA runs the grid's first axis fastest. grid (q_block, head, batch) sweeps every head's q blocks for one batch, so
  # each batch reads the whole bias; group G: (G batches x q_block, head, batch group), a q block's G batches adjacent
  # (one bias tile read for G) and a group's K/V in L2 across its q blocks
  nq = pl.cdiv(s, block_q)
  if group is None:
    # grouping pays once the bias outgrows half the L2, and costs while it fits; 20 MB where jax cannot tell the L2.
    # ROCm (jax reports no L2): 8 once the bias outgrows the last-level cache, and none while the cache holds it
    bias_bytes = H * s * s * 2 if biased else 0
    group = (8 if bias_bytes > 64 << 20 else 0) if rocm else 16 if bias_bytes >= (l2_cache_size() or 40 << 20) // 2 else 0
  if group:
    grid = (group * nq, H, pl.cdiv(nb, group))
    # a last group's batches past nb repeat the last one: the same output written twice
    idx = lambda x, h, g: (x // group, h, jnp.minimum(g * group + x % group, nb - 1))
  else:
    grid = (nq, H, nb)
    idx = lambda i, h, j: (i, h, j)
  at = lambda f: (lambda *a: f(*idx(*a)))
  if column:
    q_spec = lambda slot: pl.BlockSpec((block_q, None, None, None, dk), at(lambda i, h, j: (i, j, slot, h, 0)))
    kv_spec = lambda slot: pl.BlockSpec((s, None, None, None, dk), at(lambda i, h, j: (0, j, slot, h, 0)))
    o_spec = pl.BlockSpec((block_q, None, None, dk), at(lambda i, h, j: (i, j, h, 0)))
  elif seq_minor:
    q_spec = lambda slot: pl.BlockSpec((None, None, None, block_q, dk), at(lambda i, h, j: (j, slot, h, i, 0)))
    kv_spec = lambda slot: pl.BlockSpec((None, None, None, s, dk), at(lambda i, h, j: (j, slot, h, 0, 0)))
    o_spec = pl.BlockSpec((None, block_q, None, dk), at(lambda i, h, j: (j, i, h, 0)))
  else:
    q_spec = lambda slot: pl.BlockSpec((None, block_q, None, None, dk), at(lambda i, h, j: (j, i, slot, h, 0)))
    kv_spec = lambda slot: pl.BlockSpec((None, s, None, None, dk), at(lambda i, h, j: (j, 0, slot, h, 0)))
    o_spec = pl.BlockSpec((None, block_q, None, dk), at(lambda i, h, j: (j, i, h, 0)))
  # tri_flash's kernel: the BlockSpecs pick q/k/v/gate out of p, the kernel never sees the packing
  # the array and slot each of k, v and the gate is read from
  (ka, ks), (va, vs), gs = ((p, 1), (p, 2), 3) if kv is None else ((kv, 0), (kv, 1), 1)
  in_specs, args = [q_spec(0), kv_spec(ks), kv_spec(vs)], [p, ka, va]
  # half: the bias in f16 in the log2 domain, negated (the kernel subtracts it); ROCm's bf16 path takes it in log2 too
  log2_bias = rocm and not half and not fp8
  if biased:
    # every batch re-reads the bias, most of the kernel's L2 traffic: rows padded to 128 bytes keep a key block's
    # slice of it from straddling one more 32-byte sector (1,048 keys: 15% slower unpadded)
    sp = bias_stride(s)
    if bias_ready:
      assert half and bias.dtype == jnp.float16 and bias.shape[-1] == sp, (half, bias.dtype, bias.shape, sp)
    else:
      bias = ((bias.astype(jnp.float32) * -LOG2E).astype(jnp.float16) if half else
              (bias.astype(jnp.float32) * LOG2E).astype(p.dtype) if log2_bias else bias.astype(p.dtype))
      bias = jnp.pad(bias, ((0, 0), (0, 0), (0, sp - s)))
    in_specs.append(pl.BlockSpec((None, block_q, sp), at(lambda i, h, j: (h, i, 0))))
    args.append(bias)
  in_specs.append(pl.BlockSpec((None, s), at(lambda i, h, j: (j, 0))))
  args.append(kmask)
  # leading keys before a batch's first masked one skip the mask (ColabFold masks padding only): -25% loop instructions
  # on sm_80. A (kmask, lead) pair carries them made once outside the layer scan (key_lead); the kernel takes the blocks
  in_specs.append(pl.BlockSpec((1,), at(lambda i, h, j: (j,))))
  args.append((key_lead(kmask) if lead is None else lead).astype(jnp.int32))
  if trim:
    # each batch's keys to its last unmasked one and the queries' limit: from the kmask if it carries them, else reduced
    last, lim = trim_limits(kmask, 1) if limits is None else limits
    in_specs += [pl.BlockSpec((1,), at(lambda i, h, j: (j,))), pl.BlockSpec((1,), lambda *_: (0,))]
    args += [last.astype(jnp.int32), lim.astype(jnp.int32)]
  if gated:
    in_specs += [q_spec(gs), pl.BlockSpec((None, dk), at(lambda i, h, j: (h, 0)))]
    args += [p, gate_bias]
  # The A100's half path (from the A100 pull request, colabfold-kernels#7): P.V accumulated in f16 and the row maximum
  # taken in f32; the row sum's dot one tensor-core tile wide; the last q block, which holds s % block_q queries and
  # costs a whole block's time, on a narrow tile when they fit half block_q or less; the last key tile 16 keys wide
  # when s % block_k fit. Triangle attention at 522 residues: 561 -> 307 ms of a 1,306 ms AlphaFold 2 fold.
  a100_half = bool(half) and not rocm and not fp8 and compute_capability() in HALF_TUNED_CC
  tail = s % block_q
  narrow = max(16, 1 << (tail - 1).bit_length()) if a100_half and tail else None
  narrow = (narrow, block_k) if narrow and narrow <= block_q // 2 else None
  return layered.pallas_call(
      functools.partial(_kernel, sm_scale=sm_scale, block_q=block_q, block_k=block_k, sq=s, d=D,
                        chunks=chunks, gated=gated, fp8=fp8, prefix=True, half=half, group=group or 1, trim=trim,
                        log2_bias=log2_bias, biased=biased, acc16=a100_half, max32=a100_half,
                        sum_cols=8 if a100_half else 16, narrow=narrow,
                        tail_k=16 if a100_half and block_k > 16 and 0 < s % block_k <= 16 else None),
      grid=grid,
      in_specs=in_specs,
      out_specs=o_spec,
      out_shape=jax.ShapeDtypeStruct((X, Y, H, D), out_dtype or p.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
      name="packed_attention",
      **regcap.metadata(maxnreg),
      weights=(len(args) - 1,) if gated else (),  # (the gate's bias)
  )(*args)


def key_lead(kmask):
  """Each batch's keys before its first masked one ([batch] int32): the keys packed_attention's kernel reads unmasked.
  Made once where the mask is (a (kmask, key_lead(kmask)) pair), it is no reduction a call."""
  s = kmask.shape[1]
  return jnp.where(kmask.all(axis=1), s, jnp.argmin(kmask, axis=1)).astype(jnp.int32)


def key_limits(kmask):
  """(last [batch] int32, lim [1] int32): trim_limits a key at a time, what packed_attention's trim reads. Made once
  where the mask is (a (kmask, key_lead, key_limits) triple), they are no reductions a call."""
  return trim_limits(kmask, 1)


def split_kmask(kmask):
  """(kmask, lead or None, limits or None) from a key mask, a (kmask, key_lead) pair or a (kmask, key_lead,
  key_limits) triple."""
  if not isinstance(kmask, (tuple, list)):
    return kmask, None, None
  return tuple(kmask) if len(kmask) == 3 else (*kmask, None)


def trim_limits(kmask, block_k):
  """(ends [batch] int32, lim [1] int32): each batch row's key blocks up to and including its last unmasked key, and
  the sequence position past which no row has an unmasked key. Queries share the keys' axis, so past lim they are
  padding."""
  s = kmask.shape[1]
  last = jnp.where(kmask.any(axis=1), s - jnp.argmax(kmask[:, ::-1], axis=1), 0)
  return (-(-last // block_k)).astype(jnp.int32), jnp.max(last, keepdims=True).astype(jnp.int32)


def ref_trimmed(o, kmask, column=False):
  """packed_attention's trim on a reference output o [X, Y, H, D]: zeros where trim gives them."""
  _, lim = trim_limits(kmask, 1)
  rows = kmask.any(axis=1)[:, None] & (jnp.arange(kmask.shape[1]) < lim)[None, :]  # [batch, sequence]
  rows = rows.T if column else rows
  return jnp.where(rows[:, :, None, None], o, 0)


def unsplit_kv(p, kv):
  """The packed [X, Y, G, H, D] layout from p (q, then the gate) and the e4m3 k and v."""
  return jnp.concatenate([p[:, :, :1], kv.astype(p.dtype), p[:, :, 1:]], axis=2)


def ref_packed_attention(p, bias, kmask, gate_bias=None, kv=None, *, sm_scale, column=False, out_dtype=None,
                         trim=False):
  """float32 reference."""
  kmask = split_kmask(kmask)[0]
  p = (p if kv is None else unsplit_kv(p, kv)).astype(jnp.float32)
  if column:
    p = jnp.swapaxes(p, 0, 1)
  q, k, v = p[:, :, 0], p[:, :, 1], p[:, :, 2]
  logits = jnp.einsum('bqhd,bkhd->bhqk', q, k) * sm_scale
  if bias is not None:
    logits = logits + bias.astype(jnp.float32)[None]
  logits = jnp.where(kmask[:, None, None, :], logits, NEG)
  o = jnp.einsum('bhqk,bkhd->bqhd', jax.nn.softmax(logits, axis=-1), v)
  if gate_bias is not None:
    o = o * jax.nn.sigmoid(p[:, :, 3] + gate_bias.astype(jnp.float32))
  o = jnp.swapaxes(o, 0, 1) if column else o
  return ref_trimmed(o, kmask, column) if trim else o


def bias_stride(s):
  """The key stride of packed_attention's bias over s keys: rows padded to 128 bytes."""
  return -(-s // 64) * 64


def attention_via(p, bias, kmask, gate_bias=None, kv=None, *, sm_scale, column=False, attention, out_dtype=None,
                  trim=False, bias_ready=False, seq_minor=False):
  """packed_attention through a differentiable heads-major attention(q, k, v, mask_bias, bias, scale):
  the backward's reference, so the backward runs that kernel's backward."""
  kmask = split_kmask(kmask)[0]
  if bias_ready:
    bias = bias[..., :kmask.shape[1]].astype(jnp.float32) / -LOG2E
  p = jnp.transpose(p, (0, 3, 1, 2, 4)) if seq_minor else p
  p = p if kv is None else unsplit_kv(p, kv)
  pp = jnp.swapaxes(p, 0, 1) if column else p
  q, k, v = (jnp.swapaxes(pp[:, :, i], 1, 2) for i in range(3))
  mask_bias = jnp.where(kmask, 0., -1e9).astype(p.dtype)[:, None, None, :]
  b = None if bias is None else bias.astype(p.dtype)
  o = jnp.swapaxes(attention(q, k, v, mask_bias, b, sm_scale), 1, 2)
  if gate_bias is not None:
    o = (o.astype(jnp.float32) * jax.nn.sigmoid(pp[:, :, 3].astype(jnp.float32)
                                               + gate_bias.astype(jnp.float32))).astype(p.dtype)
  o = jnp.swapaxes(o, 0, 1) if column else o
  return ref_trimmed(o, kmask, column) if trim else o


def projection_supported(*widths):
  """Whole-tile dots: power-of-two widths of at least 16 (Triton's dot K), at most 128 (shared memory)."""
  return all(w & (w - 1) == 0 and 16 <= w <= 128 for w in widths)


def slab_index(start, slab):
  """The rows of a whole [M, ...] array a slab (m, seg, stride) maps its m rows to: start + (r // seg) * stride + r % seg,
  start an int32 [1]. A slab of whole pair rows is one segment; a slab of columns one segment a row, strided by it.
  seg 'T' (transposed_slab): row r of a square [stride, stride] of rows maps to its transpose's, start unused."""
  m, seg, stride = slab
  r = jnp.arange(m)
  if seg == 'T':
    return (r % stride) * stride + r // stride
  return start.reshape(-1)[0] + (r // seg) * stride + r % seg


def transposed_slab(n):
  """The slab that reads (ln_projection) or updates (output_projection) a square pair [n * n, ...] transposed: row
  i * n + j is the pair's j * n + i. Column attention over the pair is then row attention over what ln_projection
  wrote, its keys contiguous - on the A100 5% of the attention (528 tokens: 0.817 -> 0.770 ms) for 0.011 ms in the two
  projections; start is unused (zeros)."""
  return (n * n, 'T', n)


def transposed_columns():
  """Whether column attention over a square pair is faster as row attention over transposed_slab's projection (the
  A100; elsewhere unmeasured)."""
  return compute_capability() == 80 and not is_rocm()


def seq_minor_layout(s):
  """Whether a triangle attention over s tokens runs faster from ln_projection's seq_minor layout (the A100 from 192
  tokens: below, the projection and the attention are both level or slower)."""
  return compute_capability() == 80 and not is_rocm() and s >= 192


def slab_rows(x, start, slab):
  """x's rows the slab maps to, gathered: the XLA form of ln_projection's and output_projection's slab."""
  return x[slab_index(start, slab)]


def _slab_index(start_ref, slab, block_m):
  """In a kernel: slab_index for this program's block of rows; slab is (seg, stride)."""
  seg, stride = slab
  r = pl.program_id(0) * block_m + jnp.arange(block_m)
  if seg == 'T':  # the transpose of a square [stride, stride] of rows
    return (r % stride) * stride + r // stride
  return start_ref[0] + (r // seg) * stride + r % seg


def ln_projection_supported(a, n=None):
  """ln_projection's LayerNorm holds a whole row: a a power of two to 256; slots past 128 columns go in 128s."""
  return a & (a - 1) == 0 and 16 <= a <= 256 and (n is None or projection_supported(n) or n in (256, 384, 512))


def _ln_proj_kernel(x_ref, s_ref, offset_ref, *refs, eps, m, block_m, slots, heads, f8_slots, f8_scales, keep, slab,
                    bias_dot, slab_loop=False, columns=128, bias_rows=None, seq_minor=None):
  # refs: w [slots, a, n] if slots, wb [a, heads padded] (bias_dot) or [heads, a] if heads, keep [block_m] if keep, then
  # the outputs in the same order, the e4m3 one last
  refs = list(refs)
  w_ref = refs.pop(0) if slots else None
  wb_ref = refs.pop(0) if heads else None
  keep_ref = refs.pop(0) if keep else None
  start_ref = refs.pop(0) if slab else None
  p_ref = refs.pop(0) if slots else None
  b_ref = refs.pop(0) if heads else None
  p8_ref = refs.pop(0) if f8_slots else None
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m
  hm = (jnp.arange(wb_ref.shape[1]) < heads) if heads and bias_dot else None
  bias_at = None
  if bias_rows is not None:
    r = pl.program_id(0) * block_m + jnp.arange(block_m)
    bias_at = (r // bias_rows[0]) * bias_rows[1] + r % bias_rows[0]
  bias_rows = None if hm is None else hm[:, None] & rows[None, :]
  outs = [r for r in (p_ref, p8_ref) if r is not None]

  def compute():
    xr = x_ref if slab is None else x_ref.at[_slab_index(start_ref, slab, block_m)]
    x = plgpu.load(xr, mask=rows[:, None], other=0.0).astype(jnp.float32)
    y = ln_rows(x, s_ref, offset_ref, eps).astype(x_ref.dtype)
    half = [g for g in range(slots) if g not in f8_slots]
    n = w_ref.shape[2] if slots else 0
    # a slot past 128 columns as several dots on the same normed tile: a whole one would outgrow shared memory
    chunk = min(n, columns)
    loop = slots and not f8_slots and slab_loop
    if loop:
      # the slots as a loop, not unrolled: one slot's accumulator live at a time (the unrolled form spills on the A100)
      def body(g, carry):
        for c0 in range(0, n, chunk):
          out = _dot(y, w_ref[g, :, pl.ds(c0, chunk)])
          if seq_minor is not None:
            # p_ref the whole [X * slots * H * Y, D] output: this (slot, head)'s chunk at the block's Y positions
            sy, sh = seq_minor
            r = pl.program_id(0) * block_m + jnp.arange(block_m)
            at = (r // sy) * (slots * sh * sy) + (g * sh + c0 // chunk) * sy + r % sy
            plgpu.store(p_ref.at[at], out.astype(p_ref.dtype), mask=rows[:, None])
            continue
          plgpu.store(p_ref.at[:, pl.ds(pl.multiple_of(g * n + c0, chunk), chunk)], out.astype(p_ref.dtype),
                      mask=rows[:, None])
        return carry

      jax.lax.fori_loop(0, slots, body, 0)
    for g in range(0 if loop else slots):
      for c0 in range(0, n, chunk):
        out = _dot(y, w_ref[g, :, pl.ds(c0, chunk)])
        if g in f8_slots:
          i = f8_slots.index(g)
          plgpu.store(p8_ref.at[:, pl.ds(i * n + c0, chunk)], e4m3(out * f8_scales[i]), mask=rows[:, None])
        else:
          plgpu.store(p_ref.at[:, pl.ds(half.index(g) * n + c0, chunk)], out.astype(p_ref.dtype),
                      mask=rows[:, None])
    if heads and bias_dot:
      wbt = plgpu.load(wb_ref.at[...], mask=hm[None, :], other=0.0)
      b = _dot(y, wbt).T
      if bias_at is None:
        plgpu.store(b_ref, b.astype(b_ref.dtype), mask=bias_rows)
      else:
        # b_ref the whole [heads, X * stride] bias in packed_attention's form: this block's rows at their (x, y) places
        plgpu.store(b_ref.at[jnp.arange(b.shape[0])[:, None], bias_at[None, :]],
                    (b.astype(jnp.float32) * -LOG2E).astype(b_ref.dtype), mask=bias_rows)
    for h in range(0 if bias_dot else heads):
      b = jnp.sum(y.astype(jnp.float32) * wb_ref[h][None, :].astype(jnp.float32), axis=1)
      plgpu.store(b_ref.at[h], b.astype(b_ref.dtype), mask=rows)

  def padding():  # rows keep leaves out: zeros
    for o in outs:
      plgpu.store(o, jnp.zeros(o.shape, jnp.float32).astype(o.dtype), mask=rows[:, None])
    if b_ref is not None and bias_at is not None:
      plgpu.store(b_ref.at[jnp.arange(wb_ref.shape[1])[:, None], bias_at[None, :]],
                  jnp.zeros((wb_ref.shape[1], block_m), b_ref.dtype), mask=bias_rows)
    elif b_ref is not None:
      plgpu.store(b_ref, jnp.zeros(b_ref.shape, b_ref.dtype), mask=rows[None, :] if hm is None else bias_rows)

  unless_padding(keep_ref, rows, compute, padding)


@layered.jit(static_argnames=("eps", "block_m", "num_warps", "num_stages", "f8_slots", "f8_scales",
                                             "p_dtype", "slab", "columns", "maxnreg", "bias_rows", "seq_minor"))
def ln_projection(x, ln_scale, ln_offset, w=None, wb=None, keep=None, start=None, *, eps=1e-5, block_m=None,
                  num_warps=None, num_stages=None, f8_slots=(), f8_scales=None, p_dtype=None, slab=None,
                  columns=None, maxnreg=None, bias_rows=None, seq_minor=None):
  """LN(x) projected by each slot of w and by wb, from one read of x [M, a].

  w [G, a, n] gives p [M, G*n], the packed projection; wb [a, h] gives the bias channel-major [h, M].
  Returns (p, bias), None for an absent weight. f8_slots, slots of w written e4m3 to a third output
  [M, len(f8_slots)*n] in that order, leave p with the others; f8_scales, one a slot, scale them before rounding.
  p_dtype: p's dtype, else x's (f16 for packed_attention's half softmax).
  keep [M]: the rows that matter; a row block with none (the bucket's padding) writes zeros without the work, one below
  zero everywhere nothing.
  slab (m, seg, stride), static, and start, int32 [1]: x is the whole pair and M the slab's m rows slab_index maps, read
  in place (a slab of triangle attention's batch, no copy of it).
  bias_rows (Y, stride): the M rows are [X, Y]; the bias comes [h, X * stride] in packed_attention's bias_ready form,
  each x's Y values at the start of its stride (bias_stride), so the attention makes no pass over it.
  seq_minor (Y, H): p comes [M / Y * G * H * Y, n / H], that is [X, G, H, Y, D] flat - packed_attention's seq_minor
  layout, each (slot, head) written as its own chunk at the block's Y positions (the A100, w with no keep or e4m3
  slots). Faster to write than the packed layout too: 264 / 528 / 1,048 tokens 0.106 -> 0.101, 0.332 -> 0.315,
  1.186 -> 1.141 ms.
  """
  f8_scales = f8_scales or (1.0,) * len(f8_slots)
  m, a = x.shape
  cc = compute_capability()
  if (slab is not None and ampere_or_newer() and a == 256 and w is not None and wb is None and not f8_slots
      and keep is None):
    # the A100 GEMM path below has no row map: the slab's rows gathered first
    x, slab = slab_rows(x, start, slab), None
  m = x.shape[0] if slab is None else slab[0]
  # keep only promises zeros in row blocks it leaves out entirely, and LN-projected padding rows are masked downstream
  # by every caller: the GEMM path takes keep too
  # ...and with the bias heads too (a 256-channel pair's triangle attention: Chai-1, Protenix-2) on the HBM cards: the
  # slots through the GEMM below and the heads from this kernel alone. H100, 512 tokens, 4 x 256 outputs and 4 heads:
  # 1,168 us as one kernel (32-row blocks, each streaming the weights), 319 us split
  split_bias = (wb is not None and cc in HBM_CC and slab is None and bias_rows is None and WIDE_SPLIT)
  if (ampere_or_newer() and a == 256 and w is not None and (wb is None or split_bias) and not f8_slots
      and (keep is None or GEMM_KEEP) and block_m is None and num_warps is None and num_stages is None):
    # on an A100 at 256 channels, 32-row blocks stream 512 KB of weights each (2.16 GB at 512x264); writing the
    # normed rows directly in p_dtype (f16 for half_attention) lets cuBLAS run one native GEMM with no conversion pass
    dt = p_dtype or x.dtype
    from colabfold_kernels import small
    if small.supported(m, a, w.shape[0] * w.shape[2]) and slab is None and wb is None:
      # a single sequence's MSA: the LayerNorm and the projection in one kernel over the weights' columns (small.py),
      # where a LayerNorm kernel and a GEMM ran
      wk = layered.map(lambda t: jnp.moveaxis(t.astype(dt), 0, 1).reshape(a, -1), w)
      return small.ln_linear(x, ln_scale, ln_offset, wk, out_dtype=dt), None
    y = pallas_layer_norm(x, ln_scale, ln_offset, eps=eps, out_dtype=dt)
    bias = None
    if wb is not None:
      bias = ln_projection(x, ln_scale, ln_offset, None, wb, keep, eps=eps)[1]
    return jnp.dot(y, jnp.moveaxis(w.astype(dt), 0, 1).reshape(a, -1)), bias
  # swept on the L40S at the triangle attention's 4 x 128 outputs: 30% over 64 rows x 4 warps; on the A100 128 x 8 is
  # 1.15-2.08x over 64 x 4 up to 128 channels, 32 x 4 1.15x at 256 (where 64 x 4 is 2.4x slower); on sm_120 at 128 channels
  # 64 x 8 is 1.39x over 32 x 8 at 1,024 tokens (1.45 -> 1.04 ms) and 1.37x at 512 (weights re-read from L2 per block)
  columns_, maxnreg_ = columns, maxnreg
  tiles_default = block_m is None and num_warps is None and maxnreg is None
  columns, maxnreg = 128, None
  if block_m is None or num_warps is None:
    if cc in HBM_CC and a <= 128 and m < 16_384 and w is not None and not f8_slots:
      # a small pair (under 16,384 rows): 64-row blocks on 8 warps fill more of the GPU
      m_, w_ = 64, 8
    elif cc in HBM_CC and a <= 128 and m < 16_384 and w is None:
      # the bias heads alone (the MSA row attention's pair bias) of a small pair: 32 x 4
      m_, w_ = 32, 4
    elif cc in HBM_CC and a <= 128 and m < 131_072 and w is not None and not f8_slots:
      # a mid-sized pair (264^2): 64 x 8 with the slot loop
      m_, w_ = 64, 8
    elif cc in HBM_CC and a <= 128 and SLOT_LOOP and w is not None and not f8_slots:
      # the slot loop holds one slot's accumulator: 128 x 4 at the triangle attention's 4 x 128
      m_, w_ = 128, 4
      # and up to 500,000 rows a slot's columns 32 at a time under a 160-register cap
      if m < 500_000 and block_m is None and num_warps is None:
        columns, maxnreg = 32, 160
    elif cc in HBM_CC and a <= 128:
      m_, w_ = 128, 8
    elif cc in HBM_CC:
      m_, w_ = 32, 4
    elif cc is not None and 120 <= cc < 130 and a <= 128:
      m_, w_ = 64, 8
    else:
      m_, w_ = 32, 8
    block_m, num_warps = block_m or m_, num_warps or w_
  if columns_ is not None:
    columns, maxnreg = columns_, maxnreg_
  if seq_minor is not None:
    assert w is not None and keep is None and not f8_slots and SLOT_LOOP and cc == 80 and a <= 128
    columns = w.shape[2] // seq_minor[1]
    if tiles_default:
      # swept at 136..1,048 tokens: 128 rows on 4 warps under a 160-register cap, 64 rows uncapped past 600,000 rows
      block_m, num_warps, maxnreg = (128, 4, 160) if m < 600_000 else (64, 4, None)
  # the A100 to 128 channels: two stages with these tiles (three for a small pair), keep's branch included
  num_stages = num_stages or (3 if cc in HBM_CC and a <= 128 and w is not None and m < 8192 else 2)
  slots = 0 if w is None else w.shape[0]
  heads = 0 if wb is None else wb.shape[1]
  vec = pl.BlockSpec((a,), lambda i: (0,))
  xs = pl.BlockSpec((block_m, a), lambda i: (i, 0)) if slab is None else pl.BlockSpec(x.shape, lambda i: (0, 0))
  in_specs, args, out_specs, out_shape = [xs, vec, vec], [], [], []
  if slots:
    n = w.shape[2]
    in_specs.append(pl.BlockSpec(w.shape, lambda i: (0, 0, 0)))
    args.append(w)
    if seq_minor is not None:
      shape = (m * slots * seq_minor[1], n // seq_minor[1])
      out_specs.append(pl.BlockSpec(shape, lambda i: (0, 0)))
      out_shape.append(jax.ShapeDtypeStruct(shape, p_dtype or x.dtype))
    else:
      out_specs.append(pl.BlockSpec((block_m, (slots - len(f8_slots)) * n), lambda i: (i, 0)))
      out_shape.append(jax.ShapeDtypeStruct((m, (slots - len(f8_slots)) * n), p_dtype or x.dtype))
  # the bias heads as one dot where that pays (sm_80); elsewhere row reductions: the dot pads a few heads to 16 columns
  bias_dot = cc in HBM_CC
  if heads:
    bh = max(16, 1 << (heads - 1).bit_length()) if bias_dot else heads
    in_specs.append(pl.BlockSpec((a, bh) if bias_dot else (heads, a), lambda i: (0, 0)))
    args.append(wb if bias_dot else layered.map(jnp.transpose, wb))
    if bias_rows is not None:
      assert bias_dot and m % bias_rows[0] == 0, (cc, m, bias_rows)
      shape = (heads, m // bias_rows[0] * bias_rows[1])
      out_specs.append(pl.BlockSpec(shape, lambda i: (0, 0)))
      out_shape.append(jax.ShapeDtypeStruct(shape, jnp.float16))
    else:
      out_specs.append(pl.BlockSpec((bh, block_m), lambda i: (0, i)))
      out_shape.append(jax.ShapeDtypeStruct((heads, m), x.dtype))
  if keep is not None:
    in_specs.append(pl.BlockSpec((block_m,), lambda i: (i,)))
    args.append(keep.reshape(m))
  if slab is not None:
    in_specs.append(pl.BlockSpec((1,), lambda i: (0,)))
    args.append(start.reshape(1).astype(jnp.int32))
  if f8_slots:
    out_specs.append(pl.BlockSpec((block_m, len(f8_slots) * n), lambda i: (i, 0)))
    out_shape.append(jax.ShapeDtypeStruct((m, len(f8_slots) * n), jnp.float8_e4m3fn))
  out = layered.pallas_call(
      functools.partial(_ln_proj_kernel, eps=eps, m=m, block_m=block_m, slots=slots, heads=heads,
                        f8_slots=f8_slots, f8_scales=f8_scales, keep=keep is not None, bias_dot=bias_dot,
                        slab=None if slab is None else slab[1:], slab_loop=SLOT_LOOP and cc in HBM_CC and a <= 128,
                        columns=columns, bias_rows=bias_rows, seq_minor=seq_minor),
      grid=(pl.cdiv(m, block_m),),
      in_specs=in_specs,
      out_specs=out_specs,
      out_shape=out_shape,
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
      name="ln_projection",
      **regcap.metadata(maxnreg),
      weights=range(1, 3 + bool(slots) + bool(heads)),  # (the LayerNorm, the slots' weights, the bias heads')
  )(x, ln_scale, ln_offset, *args)
  out = list(out)
  p, b = (out.pop(0) if slots else None), (out.pop(0) if heads else None)
  return (p, b, out.pop(0)) if f8_slots else (p, b)


def ref_ln_projection(x, ln_scale, ln_offset, w=None, wb=None, keep=None, start=None, *, eps=1e-5, f8_slots=(),
                      f8_scales=None, p_dtype=None, slab=None, bias_rows=None, seq_minor=None):
  if bias_rows is not None:
    out = ref_ln_projection(x, ln_scale, ln_offset, w, wb, keep, start, eps=eps, f8_slots=f8_slots,
                            f8_scales=f8_scales, p_dtype=p_dtype, slab=slab, seq_minor=seq_minor)
    sy, sp = bias_rows
    b = (out[1].reshape(out[1].shape[0], -1, sy) * -LOG2E).astype(jnp.float16)
    return (out[0], jnp.pad(b, ((0, 0), (0, 0), (0, sp - sy))).reshape(b.shape[0], -1), *out[2:])
  x = x if slab is None else slab_rows(x, start, slab)
  y = ref_ln(x.astype(jnp.float32), ln_scale, ln_offset, eps)
  if seq_minor is not None:
    sy, sh = seq_minor
    p = jnp.einsum('ma,gan->mgn', y, w.astype(jnp.float32)).reshape(-1, sy, w.shape[0], sh, w.shape[2] // sh)
    return jnp.transpose(p, (0, 2, 3, 1, 4)).reshape(-1, w.shape[2] // sh), None if wb is None else (y @ wb.astype(jnp.float32)).T
  b = None if wb is None else (y @ wb.astype(jnp.float32)).T
  if w is None:
    return None, b
  p = jnp.einsum('ma,gan->mgn', y, w.astype(jnp.float32))
  half = [g for g in range(w.shape[0]) if g not in f8_slots]
  flat = lambda gs: p[:, list(gs)].reshape(x.shape[0], -1)
  scale = jnp.repeat(jnp.asarray(f8_scales or (1.0,) * len(f8_slots), jnp.float32), w.shape[2])
  return (flat(half), b, flat(f8_slots) * scale) if f8_slots else (flat(half), b)


def _out_proj_kernel(o_ref, w_ref, b_ref, *rest, m, block_m, block_k, residual, keep, slab, ln=False, eps=1e-5):
  # ln: the LayerNorm's scale and offset follow, and a second output takes LN(out) from the rows in registers
  rest = list(rest)
  r_ref = rest.pop(0) if residual else None
  keep_ref = rest.pop(0) if keep else None
  start_ref = rest.pop(0) if slab else None
  s_ref, o_ln_ref = (rest.pop(0), rest.pop(0)) if ln else (None, None)
  out_ref = rest.pop(0)
  y_ref = rest.pop(0) if ln else None
  # a slab's rows of the whole residual and output, in place
  at = (lambda ref: ref) if slab is None else (lambda ref: ref.at[_slab_index(start_ref, slab, block_m)])
  rows = (pl.program_id(0) * block_m + jnp.arange(block_m)) < m

  def compute():
    # the weight streamed block_k rows at a time: a whole one past 128 channels outgrows shared memory
    def body(k, acc):
      ks = pl.ds(pl.multiple_of(k * block_k, block_k), block_k)
      return acc + _dot(plgpu.load(o_ref.at[:, ks], mask=rows[:, None], other=0.0), w_ref[ks, :])

    acc = jnp.zeros((block_m, w_ref.shape[1]), jnp.float32)
    out = jax.lax.fori_loop(0, o_ref.shape[1] // block_k, body, acc) + b_ref[...][None, :].astype(jnp.float32)
    if r_ref is not None:
      out = out + plgpu.load(at(r_ref), mask=rows[:, None], other=0.0).astype(jnp.float32)
    m_out = out.astype(out_ref.dtype)
    plgpu.store(at(out_ref), m_out, mask=rows[:, None])
    if y_ref is not None:
      plgpu.store(y_ref, ln_rows(m_out.astype(jnp.float32), s_ref, o_ln_ref, eps).astype(y_ref.dtype),
                  mask=rows[:, None])

  def padding():  # rows keep leaves out: zeros, or the residual, which the aliased output holds already
    if r_ref is None:
      plgpu.store(out_ref, jnp.zeros(out_ref.shape, out_ref.dtype), mask=rows[:, None])
    if y_ref is not None:
      kept = jnp.zeros(out_ref.shape, jnp.float32) if r_ref is None else plgpu.load(
          r_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
      plgpu.store(y_ref, ln_rows(kept, s_ref, o_ln_ref, eps).astype(y_ref.dtype), mask=rows[:, None])

  unless_padding(keep_ref, rows, compute, padding)


def output_projection_supported(k, c):
  """k a multiple of 64 or a whole tile, c a power of two from 16 to 256 (the fp32 accumulator's registers)."""
  return (k % 64 == 0 or projection_supported(k)) and c & (c - 1) == 0 and 16 <= c <= 256


@layered.jit(static_argnames=("block_m", "num_warps", "num_stages", "slab"))
def output_projection(o, w, b, residual=None, keep=None, start=None, *, block_m=None, num_warps=None, num_stages=None,
                      slab=None):
  """o [M, k] @ w [k, c] + b, plus residual [M, c] when given, in one pass.

  The result has residual's dtype, else o's, and aliases the residual. keep [M]: the rows that matter; a row block
  with none (the bucket's padding) leaves the residual unchanged, else writes zeros, without the work.
  slab and start (ln_projection's): residual is the whole pair, o the slab's rows, added into theirs in place.
  """
  assert slab is None or residual is not None
  m, k = o.shape
  c = w.shape[1]
  block_k = min(k, 64)
  cc = compute_capability()
  wide_m = cc in HBM_CC and c == 256 and m >= 4096
  # a single-sequence MSA's rows (a few hundred) at 256 channels: 16-row blocks spread them
  few_m = cc in HBM_CC and c == 256 and m < 1024
  block_m = block_m or (128 if wide_m else 16 if few_m else 64)
  # a small pair on the A100 (under 16,384 rows): 8 warps and three stages; mid-sized pairs keep 4 warps and two
  small_pair = cc in HBM_CC and c == 128 and m < 16_384
  num_warps = num_warps or (4 if few_m else 8 if c > 128 or small_pair else 4)
  num_stages = num_stages or (3 if wide_m or small_pair or few_m else 2)
  rows = (pl.BlockSpec((block_m, c), lambda i: (i, 0)) if slab is None
          else pl.BlockSpec(residual.shape, lambda i: (0, 0)))
  extra = [] if residual is None else [residual]
  specs = [rows] * len(extra)
  if keep is not None:
    extra.append(keep.reshape(m))
    specs.append(pl.BlockSpec((block_m,), lambda i: (i,)))
  if slab is not None:
    extra.append(start.reshape(1).astype(jnp.int32))
    specs.append(pl.BlockSpec((1,), lambda i: (0,)))
  return layered.pallas_call(
      functools.partial(_out_proj_kernel, m=m, block_m=block_m, block_k=block_k, residual=residual is not None,
                        keep=keep is not None, slab=None if slab is None else slab[1:]),
      grid=(pl.cdiv(m, block_m),),
      in_specs=[pl.BlockSpec((block_m, k), lambda i: (i, 0)), pl.BlockSpec((k, c), lambda i: (0, 0)),
                pl.BlockSpec((c,), lambda i: (0,))] + specs,
      out_specs=rows,
      out_shape=jax.ShapeDtypeStruct((m, c) if residual is None else residual.shape,
                                     o.dtype if residual is None else residual.dtype),
      input_output_aliases={} if residual is None else {3: 0},
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
      name="output_projection",
      weights=(1, 2),
  )(o, w, b, *extra)


@layered.jit(static_argnames=("eps", "ln_dtype", "block_m", "num_warps", "num_stages"))
def output_projection_ln(o, w, b, residual, ln_scale, ln_offset, keep=None, *, eps=1e-5, ln_dtype=None, block_m=None,
                         num_warps=None, num_stages=None):
  """output_projection's (o w + b + residual, in the residual's buffer) and LN(that) in ln_dtype from the same rows:
  the next module's LayerNorm without a pass of its own."""
  m, k = o.shape
  c = w.shape[1]
  block_k = min(k, 64)
  cc = compute_capability()
  few_m = cc in HBM_CC and c == 256 and m < 1024
  block_m = block_m or (16 if few_m else 64)
  num_warps = num_warps or 4
  # (the A100 at 256 channels, with keep: three stages 2-3% over two)
  num_stages = num_stages or (3 if few_m or (cc in HBM_CC and c == 256) else 2)
  rows = pl.BlockSpec((block_m, c), lambda i: (i, 0))
  vec = pl.BlockSpec((c,), lambda i: (0,))
  extra, specs = [residual], [rows]
  if keep is not None:
    extra.append(keep.reshape(m))
    specs.append(pl.BlockSpec((block_m,), lambda i: (i,)))
  return layered.pallas_call(
      functools.partial(_out_proj_kernel, m=m, block_m=block_m, block_k=block_k, residual=True, keep=keep is not None,
                        slab=None, ln=True, eps=eps),
      grid=(pl.cdiv(m, block_m),),
      in_specs=[pl.BlockSpec((block_m, k), lambda i: (i, 0)), pl.BlockSpec((k, c), lambda i: (0, 0)), vec] + specs
               + [vec, vec],
      out_specs=[rows, rows],
      out_shape=[jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                 jax.ShapeDtypeStruct(residual.shape, ln_dtype or residual.dtype)],
      input_output_aliases={3: 0},
      compiler_params=plgpu.CompilerParams(num_warps=num_warps, num_stages=num_stages),
      name="output_projection",
      weights=(1, 2, 3 + len(extra), 4 + len(extra)),
  )(o, w, b, *extra, ln_scale, ln_offset)


def ref_output_projection_ln(o, w, b, residual, ln_scale, ln_offset, keep=None, *, eps=1e-5, ln_dtype=None):
  out = ref_output_projection(o, w, b, residual)
  return out.astype(residual.dtype), ref_ln(out, ln_scale, ln_offset, eps).astype(ln_dtype or residual.dtype)


def ref_output_projection(o, w, b, residual=None, keep=None, start=None, *, slab=None):
  out = o.astype(jnp.float32) @ w.astype(jnp.float32) + b.astype(jnp.float32)
  if slab is not None:
    return residual.astype(jnp.float32).at[slab_index(start, slab)].add(out)
  return out if residual is None else out + residual.astype(jnp.float32)


# ---- AlphaFold 2 MSAColumnGlobalAttention (the extra MSA stack)
def global_attention_supported(c, h, d, o):
  hd = h * d
  return (c & (c - 1) == 0 and 16 <= c <= 128 and hd & (hd - 1) == 0 and 16 <= hd <= 128
          and o & (o - 1) == 0 and 16 <= o <= 128 and d >= 8 and d & (d - 1) == 0)


def _ga_single_kernel(x_ref, s_ref, o_ref, vw_ref, gw_ref, gb_ref, ow_ref, ob_ref, *rest, b, block_b, h, d, eps,
                      add_input):
  r_ref, out_ref = rest if len(rest) == 2 else (None, rest[0])
  cols = (pl.program_id(0) * block_b + jnp.arange(block_b)) < b
  x = plgpu.load(x_ref, mask=cols[:, None], other=0.0).astype(jnp.float32)
  y = ln_rows(x, s_ref, o_ref, eps).astype(x_ref.dtype)
  v = _dot(y, vw_ref[...]).astype(x_ref.dtype).astype(jnp.float32)
  g = jax.nn.sigmoid(_dot(y, gw_ref[...]) + gb_ref[...][None, :].astype(jnp.float32))
  gated = (g.reshape(block_b, h, d) * v[:, None, :]).reshape(block_b, h * d).astype(x_ref.dtype)
  out = _dot(gated, ow_ref[...]) + ob_ref[...][None, :].astype(jnp.float32)
  if add_input:
    out = out + x
  elif r_ref is not None:
    out = out + plgpu.load(r_ref, mask=cols[:, None], other=0.0).astype(jnp.float32)
  plgpu.store(out_ref, out.astype(out_ref.dtype), mask=cols[:, None])


def _ga_in_kernel(x_ref, m_ref, s_ref, o_ref, kw_ref, vw_ref, k_out, v_out, b_out, qp_out, mp_out, *, s, block_s, eps,
                  big_neg):
  rows = (pl.program_id(1) * block_s + jnp.arange(block_s)) < s
  x = plgpu.load(x_ref, mask=rows[:, None], other=0.0).astype(jnp.float32)
  y = ln_rows(x, s_ref, o_ref, eps).astype(x_ref.dtype)
  m = plgpu.load(m_ref, mask=rows, other=0.0).astype(jnp.float32)
  plgpu.store(k_out, _dot(y, kw_ref[...]).astype(x_ref.dtype), mask=rows[:, None])
  plgpu.store(v_out, _dot(y, vw_ref[...]).astype(x_ref.dtype), mask=rows[:, None])
  plgpu.store(b_out, (big_neg * (1.0 - m)).astype(b_out.dtype), mask=rows)
  qp_out[...] = jnp.sum(y.astype(jnp.float32) * m[:, None], axis=0, keepdims=True)
  mp_out[...] = jnp.sum(m, axis=0, keepdims=True)[:, None]


def _ga_out_kernel(x_ref, s_ref, o_ref, wavg_ref, gw_ref, gb_ref, ow_ref, ob_ref, *rest, s, b, step, block_b, eps,
                   add_input):
  r_ref, out_ref = rest if len(rest) == 2 else (None, rest[0])
  cols = (pl.program_id(0) * block_b + jnp.arange(block_b)) < b
  s0 = pl.program_id(1) * step
  sc = s_ref[...].astype(jnp.float32)[None, :]
  of = o_ref[...].astype(jnp.float32)[None, :]
  wavg = plgpu.load(wavg_ref, mask=cols[:, None], other=0.0).astype(jnp.float32)
  gw_v = gw_ref[...]
  gb_v = gb_ref[...].astype(jnp.float32)[None, :]
  ow_v = ow_ref[...]
  ob_v = ob_ref[...].astype(jnp.float32)[None, :]

  def body(t, _):
    valid = ((s0 + t) < s) & cols
    x = plgpu.load(x_ref.at[t, :, :], mask=valid[:, None], other=0.0).astype(jnp.float32)
    mean = jnp.mean(x, axis=-1, keepdims=True)
    d = x - mean
    y = (d * jax.lax.rsqrt(jnp.mean(d * d, axis=-1, keepdims=True) + eps) * sc + of).astype(x_ref.dtype)
    g = jax.nn.sigmoid(_dot(y, gw_v) + gb_v)
    gated = (g * wavg).astype(x_ref.dtype)
    out = _dot(gated, ow_v) + ob_v
    if add_input:
      out = out + x
    elif r_ref is not None:
      out = out + plgpu.load(r_ref.at[t, :, :], mask=valid[:, None], other=0.0).astype(jnp.float32)
    plgpu.store(out_ref.at[t, :, :], out.astype(out_ref.dtype), mask=valid[:, None])
    return None

  jax.lax.fori_loop(0, step, body, None)


@functools.partial(jax.jit, static_argnames=("eps", "add_input"))
def global_attention(x, mask, ln_scale, ln_offset, qw, kw, vw, gw, gb, ow, ob, residual=None, *, eps=1e-5,
                     add_input=False):
  """MSAColumnGlobalAttention in place on x [S, B, C] without transposing [S, B, C] <-> [B, S, C] or materializing
  the [S, B, H*D] gate tensor."""
  S, B, C = x.shape
  H, D = gb.shape
  O = ow.shape[-1]
  block_b = 64
  extra = [] if residual is None or add_input else [residual]
  if S == 1:
    vec = lambda n: pl.BlockSpec((n,), lambda jb: (0,))
    row_spec = pl.BlockSpec((None, block_b, O), lambda jb: (0, jb, 0))
    return pl.pallas_call(
        functools.partial(_ga_single_kernel, b=B, block_b=block_b, h=H, d=D, eps=eps, add_input=add_input),
        grid=(pl.cdiv(B, block_b),),
        in_specs=[pl.BlockSpec((None, block_b, C), lambda jb: (0, jb, 0)), vec(C), vec(C),
                  pl.BlockSpec((C, D), lambda jb: (0, 0)), pl.BlockSpec((C, H * D), lambda jb: (0, 0)), vec(H * D),
                  pl.BlockSpec((H * D, O), lambda jb: (0, 0)), vec(O)] + [row_spec] * len(extra),
        out_specs=row_spec,
        out_shape=jax.ShapeDtypeStruct((1, B, O), x.dtype),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
        name="global_attention_single",
    )(x, ln_scale, ln_offset, vw, gw.reshape(C, H * D), gb.reshape(H * D), ow.reshape(H * D, O), ob, *extra)
  block_s = 128
  ns = pl.cdiv(S, block_s)
  big_neg = -1e4 if x.dtype == jnp.float16 else -1e9
  clip = 1e4 if x.dtype == jnp.float16 else 1e8
  ko, vo, bo, qp, mp = pl.pallas_call(
      functools.partial(_ga_in_kernel, s=S, block_s=block_s, eps=eps, big_neg=big_neg),
      grid=(B, ns),
      in_specs=[pl.BlockSpec((block_s, None, C), lambda b, i: (i, b, 0)),
                pl.BlockSpec((block_s, None), lambda b, i: (i, b)),
                pl.BlockSpec((C,), lambda b, i: (0,)), pl.BlockSpec((C,), lambda b, i: (0,)),
                pl.BlockSpec((C, D), lambda b, i: (0, 0)), pl.BlockSpec((C, D), lambda b, i: (0, 0))],
      out_specs=[pl.BlockSpec((None, block_s, D), lambda b, i: (b, i, 0)),
                 pl.BlockSpec((None, block_s, D), lambda b, i: (b, i, 0)),
                 pl.BlockSpec((None, block_s), lambda b, i: (b, i)),
                 pl.BlockSpec((None, 1, C), lambda b, i: (b, i, 0)),
                 pl.BlockSpec((None, 1, 1), lambda b, i: (b, i, 0))],
      out_shape=[jax.ShapeDtypeStruct((B, S, D), x.dtype), jax.ShapeDtypeStruct((B, S, D), x.dtype),
                 jax.ShapeDtypeStruct((B, S), x.dtype), jax.ShapeDtypeStruct((B, ns, C), jnp.float32),
                 jax.ShapeDtypeStruct((B, ns, 1), jnp.float32)],
      compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
      name="global_attention_in",
  )(x, mask, ln_scale, ln_offset, kw, vw)
  q_avg = (jnp.sum(qp, axis=1) / (jnp.sum(mp, axis=1) + 1e-10)).astype(x.dtype)
  q = jnp.einsum('ba,ahc->bhc', q_avg, qw) * (D ** -0.5)
  logits = jnp.clip(jnp.einsum('bhc,bkc->bhk', q, ko) + bo[:, None, :], -clip, clip)
  w_avg = jnp.einsum('bhk,bkc->bhc', jax.nn.softmax(logits), vo).reshape(B, H * D)
  step = min(16, S)
  vec2 = lambda n: pl.BlockSpec((n,), lambda jb, is_: (0,))
  tile_spec = pl.BlockSpec((step, block_b, O), lambda jb, is_: (is_, jb, 0))
  return pl.pallas_call(
      functools.partial(_ga_out_kernel, s=S, b=B, step=step, block_b=block_b, eps=eps, add_input=add_input),
      grid=(pl.cdiv(B, block_b), pl.cdiv(S, step)),
      in_specs=[pl.BlockSpec((step, block_b, C), lambda jb, is_: (is_, jb, 0)), vec2(C), vec2(C),
                pl.BlockSpec((block_b, H * D), lambda jb, is_: (jb, 0)),
                pl.BlockSpec((C, H * D), lambda jb, is_: (0, 0)), vec2(H * D),
                pl.BlockSpec((H * D, O), lambda jb, is_: (0, 0)), vec2(O)] + [tile_spec] * len(extra),
      out_specs=tile_spec,
      out_shape=jax.ShapeDtypeStruct((S, B, O), x.dtype),
      compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1),
      name="global_attention_out",
  )(x, ln_scale, ln_offset, w_avg, gw.reshape(C, H * D), gb.reshape(H * D), ow.reshape(H * D, O), ob, *extra)


def ref_global_attention(x, mask, ln_scale, ln_offset, qw, kw, vw, gw, gb, ow, ob, residual=None, *, eps=1e-5,
                         add_input=False):
  D = kw.shape[-1]
  y = ref_ln(x.astype(jnp.float32), ln_scale, ln_offset, eps)
  m = mask.astype(jnp.float32)
  q_avg = jnp.sum(y * m[..., None], axis=0) / (jnp.sum(m, axis=0)[:, None] + 1e-10)
  q = jnp.einsum('ba,ahd->bhd', q_avg, qw.astype(jnp.float32)) * (D ** -0.5)
  k = jnp.einsum('sba,ad->bsd', y, kw.astype(jnp.float32))
  v = jnp.einsum('sba,ad->bsd', y, vw.astype(jnp.float32))
  big_neg = -1e4 if x.dtype == jnp.float16 else -1e9
  clip = 1e4 if x.dtype == jnp.float16 else 1e8
  logits = jnp.clip(jnp.einsum('bhd,bsd->bhs', q, k) + big_neg * (1.0 - m.T[:, None, :]), -clip, clip)
  w_avg = jnp.einsum('bhs,bsd->bhd', jax.nn.softmax(logits, axis=-1), v)
  g = jax.nn.sigmoid(jnp.einsum('sba,ahd->sbhd', y, gw.astype(jnp.float32)) + gb.astype(jnp.float32))
  out = jnp.einsum('sbhd,hdc->sbc', w_avg[None] * g, ow.astype(jnp.float32)) + ob.astype(jnp.float32)
  if add_input:
    return out + x.astype(jnp.float32)
  return out if residual is None else out + residual.astype(jnp.float32)
