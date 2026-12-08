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
"""The wide GLU transition's first product on Hopper: activation(LN(x) wa) * LN(x) wb as one Mosaic GPU GEMM.

The LayerNorm is folded into the weights (rstd (acc - mean colsum) + offset w after the product, the rows' statistics from
tri_mul._row_stats), each tile's columns are half wa's and half wb's, and the epilogue takes the activation, the product
and the row mask in registers, writing the hidden [rows, H] once. Built on JAX's Hopper matmul (pallas/ops/gpu/
hopper_matmul_mgpu.py, Apache 2.0, above): its warp-specialised pipeline and tiled, swizzled TMA staging.
"""
import functools

import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp

TILE_M, TILE_N, TILE_K, STEPS, EPI = 128, 128, 64, 3, 64


def supported(rows, c, hdim):
  """Shapes the tiles divide: two warpgroups of TILE_M rows a CTA, K by TILE_K, each half-tile of hidden columns."""
  return rows % (2 * TILE_M) == 0 and c % TILE_K == 0 and hdim % (TILE_N // 2) == 0


def _kernel(x_gmem, w_gmem, v_gmem, s_gmem, h_gmem, *, swish):
  m, c = x_gmem.shape
  n = w_gmem.shape[1]
  dtype = x_gmem.dtype
  cta_m, half = 2 * TILE_M, TILE_N // 2
  m_iters, n_iters, k_iters = m // cta_m, n // TILE_N, c // TILE_K
  swizzle = plgpu.find_swizzle(TILE_K * jnp.dtype(dtype).itemsize * 8)
  tr = (plgpu.TilingTransform((8, swizzle // jnp.dtype(dtype).itemsize)), plgpu.SwizzleTransform(swizzle))
  out_swizzle = plgpu.find_swizzle(EPI * jnp.dtype(dtype).itemsize * 8)
  out_tr = (plgpu.TilingTransform((8, out_swizzle // jnp.dtype(dtype).itemsize)), plgpu.SwizzleTransform(out_swizzle))
  epi_n = min(EPI, half)

  def pipeline(body, context):
    spec = lambda shape, index: plgpu.BlockSpec(shape, index, transforms=tr, memory_space=plgpu.SMEM)
    return plgpu.emit_pipeline_warp_specialized(
        body, grid=(k_iters,), memory_registers=40,
        in_specs=[spec((cta_m, TILE_K), lambda k: (0, k)), spec((TILE_K, TILE_N), lambda k: (k, 0))],
        wg_axis="wg", num_compute_wgs=2, max_concurrent_steps=STEPS, compute_context=context)

  ignore = lambda *_, **__: None

  @functools.partial(
      pl.run_scoped,
      allocs=pipeline(ignore, ignore).get_allocations(x_gmem, w_gmem),
      out_smem=plgpu.SMEM((2, 2, EPI, epi_n), dtype, transforms=out_tr),
      vec_smem=plgpu.SMEM((2, 3, TILE_M), jnp.float32),     # per warpgroup: mean, rstd, keep
      col_smem=plgpu.SMEM((2, 2, TILE_N), jnp.float32),     # colsum, offset w
      bars=plgpu.Barrier(num_barriers=2 * 5),
      collective_axes="wg",
  )
  def _scope(allocs, out_smem, vec_smem, col_smem, bars):
    wg = lax.axis_index("wg")

    @plgpu.nd_loop((m_iters * n_iters,), collective_axes="cluster_grid")
    def _mn(info):
      (lin,) = info.index
      # consecutive programs share a row block, so x's rows stay in L2 across its column tiles
      mi, ni = lax.div(lin, n_iters), lax.rem(lin, n_iters)
      cta_rows = pl.ds(mi * cta_m, cta_m)
      cols = pl.ds(ni * TILE_N, TILE_N)
      wg_rows = pl.ds(wg * TILE_M, TILE_M)
      rows = pl.ds(mi * cta_m + wg * TILE_M, TILE_M)

      def context(eval_pipeline):
        @functools.partial(pl.run_scoped, acc=plgpu.ACC((TILE_M, TILE_N), jnp.float32))
        def _acc(acc):
          eval_pipeline(acc)
          for i in range(3):
            plgpu.copy_gmem_to_smem(s_gmem.at[i, rows], vec_smem.at[wg, i], bars.at[wg * 5 + i])
          for i in range(2):
            plgpu.copy_gmem_to_smem(v_gmem.at[i, cols], col_smem.at[wg, i], bars.at[wg * 5 + 3 + i])
          for i in range(5):
            plgpu.barrier_wait(bars.at[wg * 5 + i])
          row = lambda i: lax.broadcast_in_dim(
              plgpu.load(vec_smem.at[wg, i], (), layout=plgpu.Layout.WGMMA.reduce(1)), (TILE_M, TILE_N), [0])
          col = lambda i: lax.broadcast_in_dim(
              plgpu.load(col_smem.at[wg, i], (), layout=plgpu.Layout.WGMMA.reduce(0)), (TILE_M, TILE_N), [1])
          y = row(1) * (acc[...] - row(0) * col(0)) + col(1)
          a, b = y[:, :half], y[:, half:]
          act = a * jax.nn.sigmoid(a) if swish else jax.nn.relu(a)
          # keep scales the hidden rows (a row it drops is zeros, which the second product then reads), by a select
          # so the padding's own values cannot reach them
          k = lax.broadcast_in_dim(plgpu.load(vec_smem.at[wg, 2], (), layout=plgpu.Layout.WGMMA.reduce(1)),
                                   (TILE_M, half), [0])
          h = jnp.where(k > 0, act * b * k, 0.0).astype(dtype)
          plgpu.wait_smem_to_gmem(0, wait_read_only=True)
          slot = 0
          for e in range(TILE_M // EPI):
            for f in range(half // epi_n):
              plgpu.wait_smem_to_gmem(1, wait_read_only=True)
              out_smem[wg, slot] = h[e * EPI:(e + 1) * EPI, f * epi_n:(f + 1) * epi_n]
              plgpu.commit_smem()
              plgpu.copy_smem_to_gmem(
                  out_smem.at[wg, slot],
                  h_gmem.at[rows, pl.ds(ni * half, half)].at[e * EPI:(e + 1) * EPI, f * epi_n:(f + 1) * epi_n])
              slot = 1 - slot

      def body(_, x_smem, w_smem, acc):
        plgpu.wgmma(acc, x_smem.at[wg_rows], w_smem)
        plgpu.wgmma_wait(0)
        return acc

      pipeline(body, context)(x_gmem.at[cta_rows, :], w_gmem.at[:, cols], allocations=allocs)
  plgpu.wait_smem_to_gmem(0, wait_read_only=True)


@functools.partial(jax.jit, static_argnames=("swish",))
def glu_up(x, stats, keep, ln_scale, ln_offset, wa, wb, swish=True):
  """activation(LN(x) wa) * LN(x) wb * keep: x [rows, C], stats [2, rows] (mean, rstd) of x's rows, keep [rows] (or
  ones), wa/wb [C, H] -> [rows, H] in x's dtype."""
  hdim = wa.shape[1]
  half = TILE_N // 2
  tiles = hdim // half
  idx = jnp.stack([jnp.arange(half) + t * half for t in range(tiles)])
  cols = jnp.concatenate([idx, idx + hdim], axis=1).reshape(-1)
  w = jnp.concatenate([wa, wb], axis=1).astype(jnp.float32)[:, cols]
  ws = (ln_scale.astype(jnp.float32)[:, None] * w).astype(x.dtype)
  v = jnp.stack([ws.astype(jnp.float32).sum(0), ln_offset.astype(jnp.float32) @ w])
  s = jnp.concatenate([stats.astype(jnp.float32), keep.astype(jnp.float32).reshape(1, -1)])
  f = plgpu.kernel(
      functools.partial(_kernel, swish=swish), out_type=jax.ShapeDtypeStruct((x.shape[0], hdim), x.dtype),
      grid=(backend.get_default_device().core_count,), grid_names=("cluster_grid",), num_threads=3, thread_name="wg",
      compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup))
  return f(x, ws, v, s)


def down_residual(h, wo, x):
  """x + h wo through JAX's Hopper matmul, the residual its C operand (added in the epilogue)."""
  from jax.experimental.pallas.ops.gpu import hopper_matmul_mgpu as hm  # pylint: disable=g-import-not-at-top
  cfg = hm.TuningConfig(tile_m=128, tile_n=128, tile_k=64, max_concurrent_steps=4, grid_minor_dim=hm.MatmulDimension.N,
                        grid_tile_width=4, wg_dimension=hm.MatmulDimension.M)
  return hm.matmul(h, wo, x, cfg)
