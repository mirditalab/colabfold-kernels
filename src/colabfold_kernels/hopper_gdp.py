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
"""The triangle multiplication's gated dual projection on Hopper: one Mosaic GPU GEMM with the gate in its epilogue.

Derived from JAX's Hopper matmul (jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py, Apache 2.0, above). Changed:
each tile's columns are half projection and half gate (the weights interleaved by gated_dual_proj), and the epilogue adds
the biases, takes (p + bp) * sigmoid(g + bg) * mask and stores the tile transposed, so left and right come out
channel-major [ci, rows] as the contraction reads them. Against cuBLAS's product and XLA's gate pass, which writes the
[rows, 4 ci] product and reads it back: 578 -> 419 us at 512 tokens and 256 channels on a GH200.
"""
import dataclasses
import enum
import functools
import jax
from jax import lax
import jax.experimental.pallas as pl
import jax.experimental.pallas.mosaic_gpu as plgpu
from jax.extend import backend
import jax.numpy as jnp


def get_num_sms() -> int:
  if abstract_device := jax.sharding.get_abstract_mesh().abstract_device:
    return abstract_device.num_cores
  return backend.get_default_device().core_count


class MatmulDimension(enum.IntEnum):
  M = 0
  N = 1

  def __str__(self):
    return self.name

  def __repr__(self):
    return self.name


@dataclasses.dataclass(frozen=True)
class TuningConfig:
  tile_m: int
  tile_n: int
  tile_k: int
  max_concurrent_steps: int
  epi_tile_n: int | None = 64  # This needs to be lowered for for small N.
  epi_tile_m: int | None = 64
  grid_minor_dim: MatmulDimension = MatmulDimension.N
  grid_tile_width: int = 1
  wg_dimension: MatmulDimension = MatmulDimension.N
  cluster_dimension: None | MatmulDimension = None


# pipeline_callback and delay_release are only used for collective matmuls.
def kernel(a_gmem, b_gmem, bias_gmem, mask_gmem, left_gmem, right_gmem, config: TuningConfig,
           pipeline_callback=None, delay_release=0):
  c_gmem = None
  out_gmem = left_gmem
  dtype = a_gmem.dtype
  out_dtype = out_gmem.dtype
  assert b_gmem.dtype == dtype
  if c_gmem is not None:
    assert c_gmem.dtype == out_dtype
  m, k = a_gmem.shape
  k2, n = b_gmem.shape
  assert k == k2
  tile_m, tile_n, tile_k = config.tile_m, config.tile_n, config.tile_k
  max_concurrent_steps = config.max_concurrent_steps
  swizzle = plgpu.find_swizzle(tile_k * jnp.dtype(dtype).itemsize * 8)
  swizzle_elems = swizzle // jnp.dtype(dtype).itemsize
  transforms = (
      plgpu.TilingTransform((8, swizzle_elems)), plgpu.SwizzleTransform(swizzle)
  )

  cta_tile_m = tile_m * (1 + (config.wg_dimension == MatmulDimension.M))
  cta_tile_n = tile_n * (1 + (config.wg_dimension == MatmulDimension.N))
  cluster_tile_m = cta_tile_m * (1 + (config.cluster_dimension == MatmulDimension.M))
  cluster_tile_n = cta_tile_n * (1 + (config.cluster_dimension == MatmulDimension.N))
  if m % cluster_tile_m != 0:
    raise ValueError(f"{m=} must be divisible by {cluster_tile_m} for the given config")
  if n % cluster_tile_n != 0:
    raise ValueError(f"{n=} must be divisible by {cluster_tile_n} for the given config")
  if k % tile_k != 0:
    raise ValueError(f"{k=} must be divisible by {tile_k=}")
  m_iters = m // cluster_tile_m
  n_iters = n // cluster_tile_n
  k_iters = k // tile_k

  epi_tile_m = config.epi_tile_m or tile_m
  epi_tile_n = config.epi_tile_n or tile_n
  # We don't need multiple slots if there's only one epilogue tile.
  num_out_slots = min(2, (tile_m * tile_n // 2) // (epi_tile_m * epi_tile_n))
  out_swizzle = plgpu.find_swizzle(epi_tile_m * jnp.dtype(out_dtype).itemsize * 8)
  out_swizzle_elems = out_swizzle // jnp.dtype(out_dtype).itemsize
  out_transforms = (
      plgpu.TilingTransform((8, out_swizzle_elems)),
      plgpu.SwizzleTransform(out_swizzle),
  )

  def get_pipeline(pipeline_body, compute_context):
    return plgpu.emit_pipeline_warp_specialized(
        pipeline_body,
        grid=(k_iters,),
        memory_registers=40,
        in_specs=[
            plgpu.BlockSpec(
                (cta_tile_m, tile_k),
                lambda k: (0, k),
                transforms=transforms,
                memory_space=plgpu.SMEM,
                delay_release=delay_release,
                collective_axes=("cluster",)
                if config.cluster_dimension == MatmulDimension.N
                else (),
            ),
            plgpu.BlockSpec(
                (tile_k, cta_tile_n),
                lambda k: (k, 0),
                transforms=transforms,
                memory_space=plgpu.SMEM,
                delay_release=delay_release,
                collective_axes=("cluster",)
                if config.cluster_dimension == MatmulDimension.M
                else (),
            ),
        ],
        wg_axis="wg",
        num_compute_wgs=2,
        max_concurrent_steps=max_concurrent_steps,
        compute_context=compute_context,
    )

  # Functions don't influence the allocations necessary to run the pipeline.
  ignore = lambda *_, **__: None
  @functools.partial(
      pl.run_scoped,
      pipeline_allocs=get_pipeline(ignore, ignore).get_allocations(a_gmem, b_gmem),
      out_smem=plgpu.SMEM(
          (2, num_out_slots, epi_tile_n, epi_tile_m),
          out_dtype,
          transforms=out_transforms,
      ),
      c_barrier=None,
      bias_smem=plgpu.SMEM((2, tile_n), jnp.float32),
      mask_smem=plgpu.SMEM((2, tile_m), jnp.float32),
      vec_bar=plgpu.Barrier(num_barriers=4),
      collective_axes="wg",
  )
  def _pipeline_scope(pipeline_allocs, out_smem, c_barrier, bias_smem, mask_smem, vec_bar):
    wg_idx = lax.axis_index("wg")
    cta_idx = lax.axis_index("cluster")
    @plgpu.nd_loop((m_iters * n_iters,), collective_axes="cluster_grid")
    def _mn_loop(loop_info: plgpu.NDLoopInfo):
      (lin_idx,) = loop_info.index
      m_cluster_idx, n_cluster_idx = plgpu.planar_snake(
          lin_idx,
          (m_iters, n_iters),
          config.grid_minor_dim,
          config.grid_tile_width,
      )
      m_idx = m_cluster_idx
      n_idx = n_cluster_idx
      if config.cluster_dimension == MatmulDimension.M:
        m_idx = m_cluster_idx * 2 + cta_idx
      elif config.cluster_dimension == MatmulDimension.N:
        n_idx = n_cluster_idx * 2 + cta_idx
      cta_m_slice = pl.ds(m_idx * cta_tile_m, cta_tile_m)
      cta_n_slice = pl.ds(n_idx * cta_tile_n, cta_tile_n)
      if config.wg_dimension == MatmulDimension.M:
        wg_m_slice = pl.ds(wg_idx * tile_m, tile_m)
        wg_n_slice = slice(None)
      else:
        wg_m_slice = slice(None)
        wg_n_slice = pl.ds(wg_idx * tile_n, tile_n)

      def compute_context(eval_pipeline):
        @functools.partial(
            pl.run_scoped, acc_ref=plgpu.ACC((tile_m, tile_n), jnp.float32)
        )
        def _acc_scope(acc_ref):
          eval_pipeline(acc_ref)
          plgpu.copy_gmem_to_smem(bias_gmem.at[cta_n_slice].at[wg_n_slice], bias_smem.at[wg_idx], vec_bar.at[2 * wg_idx])
          plgpu.copy_gmem_to_smem(mask_gmem.at[cta_m_slice].at[wg_m_slice], mask_smem.at[wg_idx], vec_bar.at[2 * wg_idx + 1])
          plgpu.barrier_wait(vec_bar.at[2 * wg_idx])
          plgpu.barrier_wait(vec_bar.at[2 * wg_idx + 1])
          acc32 = acc_ref[...]
          bias = plgpu.load(bias_smem.at[wg_idx], (), layout=plgpu.Layout.WGMMA.reduce(0))
          acc32 = acc32 + lax.broadcast_in_dim(bias, (tile_m, tile_n), [1])
          half = tile_n // 2
          acc = acc32[:, :half] * jax.nn.sigmoid(acc32[:, half:])
          keep = plgpu.load(mask_smem.at[wg_idx], (), layout=plgpu.Layout.WGMMA.reduce(1))
          acc = acc * lax.broadcast_in_dim(keep, (tile_m, half), [0])
          acc = acc.astype(out_dtype)
          plgpu.wait_smem_to_gmem(0, wait_read_only=True)
          for epi_mi in range(tile_m // epi_tile_m):
            for epi_ni in range((tile_n // 2) // epi_tile_n):
              epi_m_slice = slice(epi_mi * epi_tile_m, (epi_mi + 1) * epi_tile_m)
              epi_n_slice = slice(epi_ni * epi_tile_n, (epi_ni + 1) * epi_tile_n)
              slot = (epi_mi * ((tile_n // 2) // epi_tile_n) + epi_ni) % 2
              plgpu.wait_smem_to_gmem(1, wait_read_only=True)
              if c_gmem is None:
                plgpu.transpose_ref(out_smem.at[wg_idx, slot], (1, 0))[...] = acc[epi_m_slice, epi_n_slice]
              else:
                # TODO: Consider using triple-buffering so to not end up issuing
                # the copy and immediately blocking on it
                plgpu.copy_gmem_to_smem(
                    c_gmem.at[cta_m_slice, cta_n_slice]
                    .at[wg_m_slice, wg_n_slice]
                    .at[epi_m_slice, epi_n_slice],
                    out_smem.at[wg_idx, slot],
                    c_barrier.at[wg_idx * num_out_slots + slot],
                )
                plgpu.barrier_wait(c_barrier.at[wg_idx * num_out_slots + slot])
                out_smem[wg_idx, slot] += acc[epi_m_slice, epi_n_slice]
              plgpu.commit_smem()
              side_tiles = n_iters // 2
              col = lax.rem(n_idx, side_tiles) * (cta_tile_n // 2)
              for side, ref in ((0, left_gmem), (1, right_gmem)):
                @pl.when((n_idx >= side_tiles) == bool(side))
                def _():
                  plgpu.copy_smem_to_gmem(
                      out_smem.at[wg_idx, slot],
                      ref.at[pl.ds(col, cta_tile_n // 2), cta_m_slice]
                      .at[slice(None), wg_m_slice]
                      .at[epi_n_slice, epi_m_slice],
                  )

      def mma_body(idxs, a_smem, b_smem, acc_ref):
        plgpu.wgmma(acc_ref, a_smem.at[wg_m_slice], b_smem.at[:, wg_n_slice])
        if pipeline_callback is not None:
          (k_idx,) = idxs
          pipeline_callback(m_idx, n_idx, k_idx, a_smem, b_smem)
        plgpu.wgmma_wait(delay_release)
        return acc_ref

      get_pipeline(mma_body, compute_context)(
          a_gmem.at[cta_m_slice, :],
          b_gmem.at[:, cta_n_slice],
          allocations=pipeline_allocs,
      )
  # Await all transfers before we exit.
  plgpu.wait_smem_to_gmem(0, wait_read_only=True)


def gated_projection(a, b, bias, mask, config: TuningConfig):
  """(left, right) [n/4, m] channel-major: a [m, k] @ b [k, n] + bias, each tile_n of b's columns tile_n/2 projection
  then tile_n/2 gate, gated by sigmoid and scaled by mask [m]; the first half of the column tiles is left."""
  m, k = a.shape
  _, n = b.shape
  num_sms = get_num_sms()
  compiler_params = plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup)
  f = plgpu.kernel(
      functools.partial(kernel, config=config),
      out_type=(jax.ShapeDtypeStruct((n // 4, m), a.dtype),) * 2,
      grid=(num_sms,), grid_names=("cluster_grid",), cluster=(1,), cluster_names=("cluster",),
      num_threads=3, thread_name="wg", compiler_params=compiler_params,
  )
  return f(a, b, bias, mask)




TILE_M, TILE_N, TILE_K = 128, 128, 64


def supported(rows, channels, ci):
  """Tiles that divide: rows by TILE_M, channels by TILE_K, each side's 2 ci columns by TILE_N / 2."""
  return rows % TILE_M == 0 and channels % TILE_K == 0 and (2 * ci) % (TILE_N // 2) == 0


@functools.partial(jax.jit, static_argnames=())
def gated_dual_proj(y, wp, bp, wg, bg, mask):
  """y [rows, K] (normed) -> left, right [ci, rows]: (y wp + bp) * sigmoid(y wg + bg) * max(mask, 0), wp/wg [K, 2 ci]
  (left's ci columns, then right's), as tri_mul's gemm form computes them."""
  ci = wp.shape[1] // 2
  h = TILE_N // 2
  tiles = (2 * ci) // h
  # each TILE_N columns: h of the projection, then the same h of the gate
  idx = jnp.stack([jnp.arange(h) + t * h for t in range(tiles)])
  cols = jnp.concatenate([idx, idx + 2 * ci], axis=1).reshape(-1)
  w = jnp.concatenate([wp, wg], axis=1)[:, cols].astype(y.dtype)
  b = jnp.concatenate([bp.astype(jnp.float32), bg.astype(jnp.float32)])[cols]
  cfg = TuningConfig(tile_m=TILE_M, tile_n=TILE_N, tile_k=TILE_K, max_concurrent_steps=4,
                     grid_minor_dim=MatmulDimension.M, grid_tile_width=8, wg_dimension=MatmulDimension.M,
                     epi_tile_n=min(64, h), epi_tile_m=64)
  return gated_projection(y, w, b, jnp.maximum(mask.astype(jnp.float32), 0.0), cfg)
