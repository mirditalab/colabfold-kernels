# Copyright 2025 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The triangle multiplication's epilogue on Hopper as one Mosaic GPU kernel, both LayerNorms folded into its GEMMs.

out = (LN(x_cm^T) wo + bo) * sigmoid(LN(x) wg + bg) + x, each LayerNorm folded (_fold): its scale into the weight and
rstd (acc - mean colsum) + offset w + b after the product, the rows' statistics from tri_mul._row_stats. The contraction's
output x_cm [c, rows] is read channel-major as wgmma's transposed operand, so it is neither transposed nor normed in a pass
of its own; the two products share one K loop. Built on JAX's Hopper matmul (pallas/ops/gpu/hopper_matmul_mgpu.py, Apache
2.0, above): its warp-specialised pipeline and tiled, swizzled TMA staging.
"""
import functools

import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp

TILE_M, TILE_N, TILE_K, STEPS, EPI = 128, 64, 64, 2, 64


def _num_sms():
  return backend.get_default_device().core_count


def supported(rows, c, ca, o):
  """Shapes the tiles divide (two warpgroups of TILE_M rows a CTA), the two products sharing K (c == ca)."""
  return rows % (2 * TILE_M) == 0 and c == ca and c % TILE_K == 0 and o % TILE_N == 0


def _kernel(xcm_gmem, x_gmem, wo_gmem, wg_gmem, vo_gmem, vg_gmem, sx_gmem, sa_gmem, keep_gmem, res_gmem, out_gmem):
  c, m = xcm_gmem.shape
  o = wo_gmem.shape[1]
  dtype = x_gmem.dtype
  cta_m = 2 * TILE_M
  m_iters, n_iters, k_iters = m // cta_m, o // TILE_N, c // TILE_K
  swizzle = plgpu.find_swizzle(TILE_K * jnp.dtype(dtype).itemsize * 8)
  elems = swizzle // jnp.dtype(dtype).itemsize
  tr = (plgpu.TilingTransform((8, elems)), plgpu.SwizzleTransform(swizzle))
  out_swizzle = plgpu.find_swizzle(EPI * jnp.dtype(dtype).itemsize * 8)
  out_tr = (plgpu.TilingTransform((8, out_swizzle // jnp.dtype(dtype).itemsize)), plgpu.SwizzleTransform(out_swizzle))

  def pipeline(body, context):
    spec = lambda shape, index: plgpu.BlockSpec(shape, index, transforms=tr, memory_space=plgpu.SMEM)
    return plgpu.emit_pipeline_warp_specialized(
        body, grid=(k_iters,), memory_registers=40,
        in_specs=[spec((TILE_K, cta_m), lambda k: (k, 0)), spec((cta_m, TILE_K), lambda k: (0, k)),
                  spec((TILE_K, TILE_N), lambda k: (k, 0)), spec((TILE_K, TILE_N), lambda k: (k, 0))],
        wg_axis="wg", num_compute_wgs=2, max_concurrent_steps=STEPS, compute_context=context)

  ignore = lambda *_, **__: None

  @functools.partial(
      pl.run_scoped,
      allocs=pipeline(ignore, ignore).get_allocations(xcm_gmem, x_gmem, wo_gmem, wg_gmem),
      out_smem=plgpu.SMEM((2, TILE_M // EPI, EPI, EPI), dtype, transforms=out_tr),
      vec_smem=plgpu.SMEM((2, 5, TILE_M), jnp.float32),     # per warpgroup: mean_x, rstd_x, mean_a, rstd_a, keep
      col_smem=plgpu.SMEM((2, 4, TILE_N), jnp.float32),     # colsum_o, b_o', colsum_g, b_g'
      bars=plgpu.Barrier(num_barriers=2 * (9 + TILE_M // EPI)),
      collective_axes="wg",
  )
  def _scope(allocs, out_smem, vec_smem, col_smem, bars):
    wg = lax.axis_index("wg")
    nb = 9 + TILE_M // EPI

    @plgpu.nd_loop((m_iters * n_iters,), collective_axes="cluster_grid")
    def _mn(info):
      (lin,) = info.index
      mi, ni = lax.div(lin, n_iters), lax.rem(lin, n_iters)
      cta_rows = pl.ds(mi * cta_m, cta_m)
      cols = pl.ds(ni * TILE_N, TILE_N)
      wg_rows = pl.ds(wg * TILE_M, TILE_M)
      rows = pl.ds(mi * cta_m + wg * TILE_M, TILE_M)

      def context(eval_pipeline):
        @functools.partial(pl.run_scoped, acc_o=plgpu.ACC((TILE_M, TILE_N), jnp.float32),
                           acc_g=plgpu.ACC((TILE_M, TILE_N), jnp.float32))
        def _accs(acc_o, acc_g):
          eval_pipeline((acc_o, acc_g))
          # the rows' statistics and the columns' fold vectors, each its own barrier
          for i, (src, j) in enumerate(((sx_gmem, 0), (sx_gmem, 1), (sa_gmem, 0), (sa_gmem, 1), (keep_gmem, 0))):
            plgpu.copy_gmem_to_smem(src.at[j, rows], vec_smem.at[wg, i], bars.at[wg * nb + i])
          for i, (src, j) in enumerate(((vo_gmem, 0), (vo_gmem, 1), (vg_gmem, 0), (vg_gmem, 1))):
            plgpu.copy_gmem_to_smem(src.at[j, cols], col_smem.at[wg, i], bars.at[wg * nb + 5 + i])
          for i in range(9):
            plgpu.barrier_wait(bars.at[wg * nb + i])
          row = lambda i: lax.broadcast_in_dim(
              plgpu.load(vec_smem.at[wg, i], (), layout=plgpu.Layout.WGMMA.reduce(1)), (TILE_M, TILE_N), [0])
          col = lambda i: lax.broadcast_in_dim(
              plgpu.load(col_smem.at[wg, i], (), layout=plgpu.Layout.WGMMA.reduce(0)), (TILE_M, TILE_N), [1])
          # a row keep leaves out is the contraction's unwritten padding: its LayerNorm reads zeros there, so the folded
          # product is the offset's alone - selected, so whatever the padding holds (NaN included) cannot reach it
          out = jnp.where(row(4) > 0, row(1) * (acc_o[...] - row(0) * col(0)) + col(1), col(1))
          gate = row(3) * (acc_g[...] - row(2) * col(2)) + col(3)
          result = (out * jax.nn.sigmoid(gate)).astype(dtype)
          plgpu.wait_smem_to_gmem(0, wait_read_only=True)
          for e in range(TILE_M // EPI):
            er = slice(e * EPI, (e + 1) * EPI)
            # the residual tile into the slot, then the update added to it there
            plgpu.copy_gmem_to_smem(res_gmem.at[rows, cols].at[er, :], out_smem.at[wg, e], bars.at[wg * nb + 9 + e])
            plgpu.barrier_wait(bars.at[wg * nb + 9 + e])
            out_smem[wg, e] += result[er, :]
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(out_smem.at[wg, e], out_gmem.at[rows, cols].at[er, :])

      def body(_, xcm_smem, x_smem, wo_smem, wg_smem, accs):
        acc_o, acc_g = accs
        plgpu.wgmma(acc_o, plgpu.transpose_ref(xcm_smem.at[:, wg_rows], (1, 0)), wo_smem)
        plgpu.wgmma(acc_g, x_smem.at[wg_rows], wg_smem)
        plgpu.wgmma_wait(0)
        return accs

      pipeline(body, context)(xcm_gmem.at[:, cta_rows], x_gmem.at[cta_rows, :], wo_gmem.at[:, cols],
                              wg_gmem.at[:, cols], allocations=allocs)
  plgpu.wait_smem_to_gmem(0, wait_read_only=True)


def _fold(w, scale, offset, b):
  """LN(x) w + b as x (scale w) - mean colsum + ...: (scale w in w's dtype, [colsum, offset w + b] float32)."""
  ws = (scale.astype(jnp.float32)[:, None] * w.astype(jnp.float32)).astype(w.dtype)
  bias = offset.astype(jnp.float32) @ w.astype(jnp.float32) + (0.0 if b is None else b.astype(jnp.float32))
  return ws, jnp.stack([ws.astype(jnp.float32).sum(0), bias])


@jax.jit
def epilogue(x_cm, x, stats_cm, stats_x, keep, in_scale, in_offset, ln_scale, ln_offset, wo, bo, wg, bg):
  """x + (LN(x_cm^T) wo + bo) * sigmoid(LN(x) wg + bg): x_cm [c, rows], x [rows, ca]; stats_* [2, rows] (mean, rstd) of
  x_cm's columns (as zeros where keep leaves a row out) and x's rows, keep [rows], ln_* x_cm's LayerNorm, in_* x's."""
  wo_s, vo = _fold(wo.astype(x.dtype), ln_scale, ln_offset, bo)
  wg_s, vg = _fold(wg.astype(x.dtype), in_scale, in_offset, bg)
  f = plgpu.kernel(
      _kernel, out_type=jax.ShapeDtypeStruct(x.shape[:1] + wo.shape[1:], x.dtype),
      grid=(_num_sms(),), grid_names=("cluster_grid",), num_threads=3, thread_name="wg",
      compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup))
  return f(x_cm, x, wo_s, wg_s, vo, vg, stats_cm.astype(jnp.float32), stats_x.astype(jnp.float32),
           keep.astype(jnp.float32).reshape(1, -1), x)
