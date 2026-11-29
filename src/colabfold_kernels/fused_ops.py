"""Pick the fused kernel (volta, Pallas, or None for XLA) for each op."""
import functools


def _legacy_cc(global_config):
  """Give the compute capability if the CUDA kernels were asked for, else None."""
  if global_config.get('kernel_backend', 'pallas') != 'cuda_legacy':
    return None
  return global_config.get('compute_capability')


def _volta():
  from colabfold_kernels import volta
  return volta


def register_ffi_targets(global_config):
  """Load and register the FFI kernels this config can call, as tracing does on first use: a model compiled earlier
  and loaded from disk calls them untraced."""
  if not global_config.get('use_pallas', False):
    return
  cc = _legacy_cc(global_config)
  if cc is not None:
    va = _volta()
    va.available(cc)
    va.ops_available(cc)
    va.packed_available(cc, 32)
    for kernel in va._FUSED_SYMBOLS:
      va.fused_available(cc, kernel)
  if global_config.get('fp8', False):
    from colabfold_kernels import contract
    contract.available()
  if global_config.get('length_buckets', False):
    from colabfold_kernels import contract
    contract.live_available()


def _legacy_half(global_config, dtype):
  """The compute capability when the CUDA kernels were asked for and dtype is float16, else None."""
  import jax.numpy as jnp
  if not global_config.get('use_pallas', False) or dtype != jnp.float16:
    return None
  return _legacy_cc(global_config)


def attention(global_config, dtype, key_dim, value_dim, layout='heads'):
  """-> f(q, k, v, mask_bias, nonbatched_bias, scale) or None.

  layout 'heads' takes q/k/v as [b, h, S, c], 'seq' as [b, S, h, c].
  """
  import jax.numpy as jnp
  if not global_config.get('use_pallas', False):
    return None
  cc = _legacy_cc(global_config)
  if dtype == jnp.float16 and cc is not None and layout == 'heads':
    va = _volta()
    # The kernels only handle a fixed set of head dims, and need key == value.
    if (va.available(cc) and key_dim == value_dim
        and va.supports(int(key_dim), cc)):
      return functools.partial(va.volta_attention, cc=cc)
  if (global_config.get('kernel_backend', 'pallas') == 'pallas'
      and dtype in (jnp.bfloat16, jnp.float16)):
    from colabfold_kernels.tri_flash import pallas_attention
    if layout == 'seq':
      return functools.partial(pallas_attention, seq_major=True)
    return pallas_attention
  return None


def _pallas_half(global_config, dtype):
  """The Pallas backend is on and dtype is a half type (the forward-only fused kernels)."""
  import jax.numpy as jnp
  return (global_config.get('use_pallas', False) and _legacy_cc(global_config) is None
          and global_config.get('kernel_backend', 'pallas') == 'pallas'
          and dtype in (jnp.bfloat16, jnp.float16))


def fp8_attention(global_config, key_dim):
  """The projection may write k and v in e4m3 for Triton's packed_attention (0.6.0's interface, AF2 calls it): not
  where the Mosaic GPU kernel runs, which wants q and k (fp8_attention_slots)."""
  if global_config.get('mosaic_gpu', True) and _mgpu_attn() is not None:
    return False
  return fp8_attention_slots(global_config, None, key_dim, 0) is not None


def fp8_attention_slots(global_config, dtype, key_dim, seq_len):
  """(f8_slots, f8_scales) for the projection to write in e4m3 for packed_attention, or None: asked for
  (global_config.fp8), on a card with 8-bit MMAs (NVIDIA, compute capability 8.9 on), at a head dim of a power of two
  from their K of 32. Triton's kernel takes k and v; the Mosaic GPU one q, pre-scaled, and k (its e4m3 p.v is no faster).
  """
  if not global_config.get('fp8', False) or key_dim & (key_dim - 1) or key_dim < 32:
    return None
  from colabfold_kernels.device import compute_capability, is_rocm
  from colabfold_kernels.tri_flash import LOG2E
  cc = compute_capability()
  if cc is None or cc < 89 or is_rocm():
    return None
  if dtype is not None and global_config.get('mosaic_gpu', True) and _mosaic_runs(key_dim, dtype, seq_len):
    return (0, 1), (key_dim ** -0.5 * LOG2E, 1.0)
  return (1, 2), (1.0, 1.0)


def _mosaic_runs(head_dim, dtype, seq_len):
  """The Mosaic GPU kernel runs here at this shape: _mosaic_or_triton and fp8_attention must agree on it."""
  mgpu_attn = _mgpu_attn()
  return mgpu_attn is not None and mgpu_attn.supported(head_dim, dtype, seq_len)


@functools.lru_cache(maxsize=None)
def _mgpu_attn():
  """mgpu_attn on sm_12x, None elsewhere or when this jax's Mosaic GPU API does not match."""
  from colabfold_kernels.device import compute_capability
  cc = compute_capability()
  if cc is None or not 120 <= cc < 130:
    return None
  try:
    import jax
    import jax.numpy as jnp
    from colabfold_kernels import mgpu_attn
    # a Mosaic GPU API this kernel does not match fails only once lowered, so lower a small call here (not compiled: ptxas is 0.7 s)
    sds = jax.ShapeDtypeStruct
    jax.jit(functools.partial(mgpu_attn.packed_attention, sm_scale=1.0)).lower(
        sds((8, 64, 4, 2, 32), jnp.bfloat16), sds((2, 64, 64), jnp.bfloat16), sds((8, 64), jnp.bool_),
        sds((2, 32), jnp.bfloat16))
    return mgpu_attn
  except Exception:
    return None


def _mosaic_or_triton(p, bias, kmask, gate_bias=None, p8=None, *, sm_scale, column=False, out_dtype=None, trim=False,
                      bias_ready=False, seq_minor=False):
  """The Mosaic GPU kernel where it runs, else Triton's. p8 holds the e4m3 slots fp8_attention chose for that kernel."""
  from colabfold_kernels import packed_attn as pa
  # without a bias Triton's kernel is the faster one at an MSA's depth: Mosaic GPU's overlaps the bias it no longer
  # reads; e4m3 slots fp8_attention_slots chose for Mosaic GPU stay there, on a zero bias
  s = p.shape[3 if seq_minor else 0 if column else 1]
  if not seq_minor and (bias is not None or p8 is not None) and _mosaic_runs(p.shape[-1], p.dtype, s):
    kmask = pa.split_kmask(kmask)[0]
    if bias is None:
      import jax.numpy as jnp
      bias = jnp.zeros((p.shape[3], s, s), p.dtype)
    return _mgpu_attn().packed_attention(p, bias, kmask, gate_bias, p8, sm_scale=sm_scale, column=column, trim=trim)
  return pa.packed_attention(p, bias, kmask, gate_bias, p8, sm_scale=sm_scale, column=column, out_dtype=out_dtype,
                             trim=trim, bias_ready=bias_ready, seq_minor=seq_minor)


def half_attention(global_config):
  """Triton's packed attention with its softmax in f16, from a projection written in f16: on Ampere and Hopper, where
  the f32 softmax is the kernel's bottleneck (A100: 1.2-1.4x), and on ROCm, where the bf16 softmax rounds p in software;
  not with FP8, nor where Mosaic GPU runs (sm_12x)."""
  from colabfold_kernels.device import compute_capability, is_rocm
  cc = compute_capability()
  return (global_config.get('half_attention', True) and not global_config.get('fp8', False)
          and (is_rocm() or cc is not None and 80 <= cc < 100))


def packed_attention(global_config, dtype, key_dim, value_dim):
  """-> f(p, bias, kmask, gate_bias, *, sm_scale, column) or None; p is the packed [X, Y, G, H, D] projection.

  global_config.trim_padding: skip the key blocks, query blocks and rows padding costs (packed_attention's trim); the
  padded rows then hold zeros, so only for a caller whose padding is masked everywhere downstream (AF3's pairformer).
  """
  import jax.numpy as jnp
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import packed_attn as pa
  heads = attention(global_config, dtype, key_dim, value_dim)
  if heads is None or key_dim != value_dim:
    return None
  ref = functools.partial(pa.attention_via, attention=heads)
  cc = _legacy_cc(global_config)
  if cc is not None and dtype == jnp.float16:
    va = _volta()
    if not va.packed_available(cc, key_dim):
      return None
    call = differentiable_via(functools.partial(va.volta_packed_attention, cc=cc), ref,
                              nondiff=('sm_scale', 'column', 'trim'))
    return functools.partial(call, trim=global_config.get('trim_padding', False))
  if not _pallas_half(global_config, dtype):
    return None
  fwd = _mosaic_or_triton if global_config.get('mosaic_gpu', True) else pa.packed_attention
  # a half-softmax p comes in f16; the output stays in the model's dtype
  call = differentiable_via(fwd, ref, nondiff=('sm_scale', 'column', 'out_dtype', 'trim', 'bias_ready', 'seq_minor'))
  return functools.partial(call, out_dtype=dtype, trim=global_config.get('trim_padding', False))


def gated_values(global_config, dtype, rows, num_channel, num_out):
  """-> f(x, None, None, wv, None, wg, bg, *, mode='gated', out_dtype) or None: (x @ wv) * sigmoid(x @ wg + bg) for a
  few normed rows - a single sequence's MSA column attention, whose softmax over one key is 1 (small.ln_linear)."""
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels import small
  from colabfold_kernels.grads import differentiable_via
  if not small.supported(rows, num_channel, num_out):
    return None
  return functools.partial(differentiable_via(small.ln_linear, small.ref_ln_linear, nondiff=('mode', 'eps', 'out_dtype')),
                           mode='gated')


def transition(global_config, dtype, num_channel, num_intermediate):
  """-> f(x, ln_scale, ln_offset, w1, b1, w2, b2, keep=None, *, eps) or None: the whole LN-MLP transition."""
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels import transition as t
    from colabfold_kernels.grads import differentiable_via
    va = _volta()
    if not (va.transition_supported(num_channel, num_intermediate) and va.fused_available(cc, 'transition')):
      return None
    return differentiable_via(functools.partial(va.volta_transition, cc=cc), t.ref_transition,
                              nondiff=('eps', 'add_input'))
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels import transition as t
  from colabfold_kernels.grads import differentiable_via
  if not t.supported(num_channel, num_intermediate):
    return None
  return differentiable_via(t.fused_transition, t.ref_transition, nondiff=('eps', 'add_input'))


def transition_ln(global_config, dtype, num_channel, num_intermediate, rows):
  """-> f(x, ln_scale, ln_offset, w1, b1, w2, b2, next_scale, next_offset, keep=None, *, eps, ln_dtype) ->
  (x + transition(x), LN(that)) or None, where the transition's own kernel runs (transition.emits_ln)."""
  if not _pallas_half(global_config, dtype) or _legacy_cc(global_config) is not None:
    return None
  from colabfold_kernels import transition as t
  from colabfold_kernels.grads import differentiable_via
  if not (t.supported(num_channel, num_intermediate) and t.emits_ln(num_channel, num_intermediate, rows)):
    return None
  return differentiable_via(t.fused_transition_ln, t.ref_transition_ln, nondiff=('eps', 'ln_dtype'))


def split_transition(global_config, dtype, num_channel, num_intermediate, rows):
  """-> (f(x, y, w1, b1, w2, b2, keep=None, *, eps), f_ln(..., next_scale, next_offset, keep=None, *, eps, ln_dtype))
  or None: the transition on y = LN(x) the module before emitted, where transition.split_supported."""
  if not _pallas_half(global_config, dtype) or _legacy_cc(global_config) is not None:
    return None
  from colabfold_kernels import transition as t
  from colabfold_kernels.grads import differentiable_via
  if not t.split_supported(num_channel, num_intermediate, rows):
    return None
  return (differentiable_via(t.split_transition, t.ref_split_transition, nondiff=('eps',)),
          differentiable_via(t.split_transition_ln, t.ref_split_transition_ln, nondiff=('eps', 'ln_dtype')))


def glu_transition(global_config, dtype, num_channel, num_intermediate):
  """-> f(x, ln_scale, ln_offset, wa, wb, wo, keep=None, *, eps, add_input) or None: AF3's whole swish-GLU transition."""
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels import transition as t
  from colabfold_kernels.grads import differentiable_via
  if not t.glu_supported(num_channel, num_intermediate):
    return None
  return differentiable_via(t.fused_glu_transition, t.ref_glu_transition, nondiff=('eps', 'add_input'))


def trimul_epilogue(global_config, dtype):
  """-> f(x_cm, act, ln_scale, ln_offset, wo, bo, wg, bg, *, eps) or None."""
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import tri_mul
  return differentiable_via(tri_mul.trimul_epilogue, tri_mul.ref_trimul_epilogue, nondiff=('eps',))


def _tanh_gate(tanh_gate):
  """tri_mul's tanh_gate where it was measured: the A100."""
  from colabfold_kernels.device import compute_capability
  return bool(tanh_gate) and compute_capability() == 80


def trimul_epilogue_ln(global_config, dtype, tanh_gate=False):
  """-> f(x_cm, x, in_scale, in_offset, ln_scale, ln_offset, wo, bo, wg, bg, *, eps, add_input) or None.
  tanh_gate: the caller's gate takes transition.tanh_sigmoid's error (AF2's)."""
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels.grads import differentiable_via
    from colabfold_kernels import tri_mul
    if not _volta().fused_available(cc, 'trimul_epilogue'):
      return None
    return differentiable_via(functools.partial(_volta().volta_trimul_epilogue_ln, cc=cc),
                              tri_mul.ref_trimul_epilogue_ln, nondiff=('eps', 'add_input'))
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import tri_mul
  fn = functools.partial(tri_mul.trimul_epilogue_ln, tanh_gate=True) if _tanh_gate(tanh_gate) else tri_mul.trimul_epilogue_ln
  return differentiable_via(fn, tri_mul.ref_trimul_epilogue_ln, nondiff=('eps', 'add_input'))


def ln_gated_dual_proj(global_config, dtype, num_channel, num_intermediate, tanh_gate=False):
  """-> f(x, ln_scale, ln_offset, wp, bp, wg, bg, mask, *, eps) -> (left, right) channel major, or None.
  tanh_gate: the caller's gate takes transition.tanh_sigmoid's error (AF2's)."""
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels.grads import differentiable_via
    from colabfold_kernels import tri_mul
    va = _volta()
    # the module follows it with trimul_epilogue_ln, so the library needs both
    if not (va.ln_gdp_supported(num_channel, num_intermediate) and va.fused_available(cc, 'ln_gated_dual_proj')
            and va.fused_available(cc, 'trimul_epilogue')):
      return None
    return differentiable_via(functools.partial(va.volta_ln_gated_dual_proj, cc=cc), tri_mul.ref_ln_gdp,
                              nondiff=('eps',))
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import tri_mul
  # streamed up to 256 channels; tiled with the LN folded in to 512, any multiple of 64 (Mol-1's 320 and 448)
  if not (tri_mul.epilogue_supported(num_channel, num_intermediate, num_intermediate)
          or tri_mul.stream_supported(num_channel, num_intermediate, widest=256)
          or tri_mul.tiled_supported(num_channel, num_intermediate)):
    return None
  fn = functools.partial(tri_mul.ln_gated_dual_proj, tanh_gate=True) if _tanh_gate(tanh_gate) else tri_mul.ln_gated_dual_proj
  return differentiable_via(fn, tri_mul.ref_ln_gdp, nondiff=('eps',))


def fp8_contraction(global_config, dtype, num_channel, num_intermediate, num_res):
  """-> (projection, contract) or None: ln_gated_dual_proj writing its halves e4m3, padded to 16, and their
  contraction through cuBLASLt's FP8 GEMM; global_config.fp8, on compute capability 8.9 on."""
  if not global_config.get('fp8', False) or ln_gated_dual_proj(global_config, dtype, num_channel,
                                                                num_intermediate) is None:
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import contract, tri_mul
  # the e4m3 projection streams: power-of-two widths only, the tiled widths (Mol-1's) stay bfloat16
  if not tri_mul.stream_supported(num_channel, num_intermediate, widest=256):
    return None
  # the product's rows are num_res wide: cuBLASLt wants them 16 bytes (ColabFold pads the length to 8)
  if not contract.supported(16, num_res) or not contract.available():
    return None
  proj = differentiable_via(functools.partial(tri_mul.ln_gated_dual_proj, fp8=True, pad=16),
                            functools.partial(tri_mul.ref_ln_gdp, pad=16), nondiff=('eps', 'transpose'))
  return proj, differentiable_via(contract.fp8_contract, contract.ref_fp8_contract)


def live_contraction(global_config, dtype):
  """-> (f(a, b, live, *, incoming), rounding) or None: the triangle contraction over a bucketed fold's live length
  only (contract.live_contract), which computes up to live rounded to rounding. None on ROCm, where only a GEMM over
  the whole padded length runs. Callers take fp8_contraction first (cuBLASLt over all of it is the faster), this where
  it declines. One kernel for every card: the legacy ones (sm_70/75, float16) get it from colabfold-cuda-kernels too."""
  from colabfold_kernels.grads import differentiable_via
  if _legacy_half(global_config, dtype) is None and not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels import contract
  if not contract.live_available():
    return None
  return (differentiable_via(contract.live_contract, contract.ref_live_contract, nondiff=('incoming',)),
          contract.LIVE_ROUND)


def _slab_gathered(fn):
  """An ln_projection without packed_attn's slab: the slab's rows gathered first."""
  def call(x, ln_scale, ln_offset, w=None, wb=None, keep=None, start=None, *, slab=None, **kw):
    from colabfold_kernels import packed_attn as pa
    return fn(x if slab is None else pa.slab_rows(x, start, slab), ln_scale, ln_offset, w, wb, keep, **kw)
  return call


def _slab_scattered(fn):
  """An output_projection without packed_attn's slab: the slab's residual rows gathered, the result put back."""
  def call(o, w, b, residual=None, keep=None, start=None, *, slab=None):
    from colabfold_kernels import packed_attn as pa
    if slab is None:
      return fn(o, w, b, residual, keep)
    i = pa.slab_index(start, slab)
    return residual.at[i].set(fn(o, w, b, residual[i], keep).astype(residual.dtype))
  return call


def ln_projection(global_config, dtype, num_channel, num_output=None):
  """-> f(x, ln_scale, ln_offset, w, wb, *, eps) -> (p, bias) or None: LayerNorm then the packed and bias projections.

  num_output is the width of each packed slot, None when only the bias is projected.
  """
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels.grads import differentiable_via
    from colabfold_kernels import packed_attn as pa
    va = _volta()
    if not (va.projection_supported(num_channel, *([] if num_output is None else [num_output]))
            and va.fused_available(cc, 'ln_projection')):
      return None
    return differentiable_via(_slab_gathered(functools.partial(va.volta_ln_projection, cc=cc)), pa.ref_ln_projection,
                              nondiff=('eps', 'f8_slots', 'f8_scales', 'slab'))
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import packed_attn as pa
  if not pa.ln_projection_supported(num_channel, num_output):
    return None
  call = differentiable_via(pa.ln_projection, pa.ref_ln_projection,
                            nondiff=('eps', 'f8_slots', 'f8_scales', 'p_dtype', 'slab', 'bias_rows', 'seq_minor'))
  # the packed slots in f16 for the half softmax packed_attention then runs (half_attention); the bias stays in dtype
  if num_output is not None and half_attention(global_config):
    import jax.numpy as jnp
    return functools.partial(call, p_dtype=jnp.float16)
  return call


def attention_bias_stride(global_config, dtype, s):
  """-> the stride at which ln_projection writes an attention over s keys its bias ready (bias_rows, bias_ready), or
  None where the attention takes the plain bias: Pallas's half softmax on the A100."""
  if not _pallas_half(global_config, dtype) or _legacy_cc(global_config) is not None or not half_attention(global_config):
    return None
  from colabfold_kernels.device import compute_capability, is_rocm
  if is_rocm() or compute_capability() != 80:
    return None
  if global_config.get('mosaic_gpu', True) and _mosaic_runs(32, dtype, s):
    return None
  from colabfold_kernels import packed_attn as pa
  return pa.bias_stride(s)


def transposed_columns(global_config, dtype, n):
  """-> the slab (packed_attn.transposed_slab) with which ln_projection and output_projection make column attention
  over a square [n, n] pair row attention over a transposed projection, or None where that is not the faster form."""
  if not _pallas_half(global_config, dtype) or _legacy_cc(global_config) is not None or not half_attention(global_config):
    return None
  from colabfold_kernels import packed_attn as pa
  return pa.transposed_slab(n) if pa.transposed_columns() else None


def seq_minor_layout(global_config, dtype, s):
  """Whether the triangle attention over s tokens takes ln_projection's and packed_attention's seq_minor layout
  (packed_attn.seq_minor_layout: Pallas's half softmax on the A100)."""
  if not _pallas_half(global_config, dtype) or _legacy_cc(global_config) is not None or not half_attention(global_config):
    return False
  if global_config.get('mosaic_gpu', True) and _mosaic_runs(32, dtype, s):
    return False
  from colabfold_kernels import packed_attn as pa
  return pa.seq_minor_layout(s)


def output_projection(global_config, dtype, num_input, num_output):
  """-> f(o, w, b, residual=None) or None: the attention output projection with its residual update."""
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels.grads import differentiable_via
    from colabfold_kernels import packed_attn as pa
    va = _volta()
    if not (va.projection_supported(num_input, num_output) and va.fused_available(cc, 'output_projection')):
      return None
    return differentiable_via(_slab_scattered(functools.partial(va.volta_output_projection, cc=cc)),
                              pa.ref_output_projection, nondiff=('slab',))
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import packed_attn as pa
  if not pa.output_projection_supported(num_input, num_output):
    return None
  return differentiable_via(pa.output_projection, pa.ref_output_projection, nondiff=('slab',))


def output_projection_ln(global_config, dtype, num_input, num_output):
  """-> f(o, w, b, residual, ln_scale, ln_offset, keep=None, *, eps, ln_dtype) -> (out, LN(out)) or None: the output
  projection emitting the next module's LayerNorm (Pallas, where msa_ln_chain says it pays)."""
  from colabfold_kernels.device import is_rocm, msa_ln_chain
  if (not _pallas_half(global_config, dtype) or _legacy_cc(global_config) is not None
      or not msa_ln_chain() or is_rocm()):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import packed_attn as pa
  if not pa.output_projection_supported(num_input, num_output):
    return None
  return differentiable_via(pa.output_projection_ln, pa.ref_output_projection_ln, nondiff=('eps', 'ln_dtype'))


def global_attention(global_config, dtype, num_channel, num_head, key_dim, value_dim, num_output=None):
  """-> f(x, mask, ln_scale, ln_offset, qw, kw, vw, gw, gb, ow, ob, *residual, eps, add_input) or None: AlphaFold 2's
  MSAColumnGlobalAttention on x [S, B, C] in place - no [S, B, C] <-> [B, S, C] transposes, no [S, B, H*D] gate tensor."""
  if not _pallas_half(global_config, dtype) or key_dim != value_dim:
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import packed_attn as pa
  if not pa.global_attention_supported(num_channel, num_head, key_dim, num_output or num_channel):
    return None
  return differentiable_via(pa.global_attention, pa.ref_global_attention, nondiff=('eps', 'add_input'))


def opm_update(global_config, dtype, num_inner, num_output):
  """-> f(lhs, t, bias, norm, residual=None, *, eps) or None: the shallow outer product mean's whole pair update."""
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels.grads import differentiable_via
    from colabfold_kernels import opm
    va = _volta()
    if not (opm.supported(num_inner, num_output) and va.fused_available(cc, 'opm_update')):
      return None
    return differentiable_via(functools.partial(va.volta_opm_update, cc=cc), opm.ref_opm_update, nondiff=('eps',))
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import opm
  if not opm.supported(num_inner, num_output):
    return None
  return differentiable_via(opm.opm_update, opm.ref_opm_update, nondiff=('eps',))


def opm_outer(global_config, dtype, rows, num_inner, d, num_output):
  """-> f(left, right, w) or None: the outer product mean in AF2's own order on 16 rows, its product never written."""
  cc = _legacy_half(global_config, dtype)
  if cc is not None:
    from colabfold_kernels.grads import differentiable_via
    from colabfold_kernels import opm
    va = _volta()
    if not (va.opm_outer_supported(rows, num_inner, d, num_output) and va.fused_available(cc, 'opm_outer')):
      return None
    return differentiable_via(functools.partial(va.volta_opm_outer, cc=cc), opm.ref_opm_outer)
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import opm
  if not opm.outer_supported(rows, num_inner, d, num_output):
    return None
  return differentiable_via(opm.opm_outer, opm.ref_opm_outer)


def opm_projection(global_config, dtype, num_channel, num_outer):
  """-> f(x, ln_scale, ln_offset, lw, lb, rw, rb, mask, *, eps) -> (left_act, right_act) or None."""
  if not _pallas_half(global_config, dtype):
    return None
  from colabfold_kernels.grads import differentiable_via
  from colabfold_kernels import opm
  if not opm.proj_supported(num_channel, num_outer):
    return None
  return differentiable_via(opm.opm_projection, opm.ref_opm_projection, nondiff=('eps',))


def layer_norm(global_config, dtype):
  """-> f(x, scale, offset, *, eps) or None. Last-axis, scale+offset only."""
  import jax.numpy as jnp
  if not global_config.get('use_pallas', False):
    return None
  from colabfold_kernels.grads import differentiable_layer_norm
  cc = _legacy_cc(global_config)
  if dtype == jnp.float16 and cc is not None:
    va = _volta()
    if va.ops_available(cc):
      return differentiable_layer_norm(va.volta_layer_norm)
  # f16 too where no legacy kernel took it (AF2's recycled pair comes back f16: without, it is upcast whole first)
  if (global_config.get('kernel_backend', 'pallas') == 'pallas'
      and dtype in (jnp.bfloat16, jnp.float32, jnp.float16)):
    from colabfold_kernels.tri_mul import pallas_layer_norm
    return differentiable_layer_norm(pallas_layer_norm)
  return None


def gated_dual_proj(global_config, dtype, activation=None):
  """-> f(x, wp, bp, wg, bg, mask, *, split) or None. activation defaults to sigmoid."""
  import jax
  import jax.numpy as jnp
  if not global_config.get('use_pallas', False):
    return None
  from colabfold_kernels.grads import differentiable_gated_dual_proj
  cc = _legacy_cc(global_config)
  act = jax.nn.sigmoid if activation is None else activation
  if dtype == jnp.float16 and cc is not None:
    va = _volta()
    # the prebuilt kernels gate with sigmoid or swish, nothing else
    if act in va.GDP_ACTIVATIONS and va.ops_available(cc):
      return differentiable_gated_dual_proj(
          functools.partial(va.volta_gated_dual_proj, cc=cc, activation=act), act)
  if (global_config.get('kernel_backend', 'pallas') == 'pallas'
      and dtype in (jnp.bfloat16, jnp.float16)):
    from colabfold_kernels.tri_mul import gated_dual_proj as gdp
    fwd = gdp if activation is None else functools.partial(gdp, activation=activation)
    return differentiable_gated_dual_proj(fwd, act)
  return None
