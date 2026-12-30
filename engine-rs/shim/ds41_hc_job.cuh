// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// DeepSeek-V4.1 mHC mixes of a few rows (decode / verify) as side jobs of the GEMV that follows them (horizontal
// fusion, docs/07 10-26): the first CTAs of the GEMV's grid run the mix's partial sums (hc_part_kernel<1, 64>: 160
// slices of K) or its finalize (hc_fin_kernel<true>: one CTA per token), the other CTAs the GEMV. The single-CTA
// latency-bound mix kernels then leave the critical path (their inputs are ready one or two kernels before; their
// outputs are first read by the sublayer's hc_post). Each job does the operations of its kernel in the same order:
// per slice the same thread / K striding, warp shuffle tree and warp order; per component the same lane striding over
// the slices and shuffle tree; the same gate / softmax / Sinkhorn functions (mhc_common.cuh).
//
// for multi-row decode/verify (T >= 2, D = 5120 -> 1 K-step per slice), share the 1.97 MB `fn` weight load
// across all T rows in 80 CTAs (T <= 8, 2 slices/CTA, 1 sync) or 160 CTAs (T >= 9, 1 slice/CTA, 1 sync/16 rows) inside
// the caller's existing 4 KB reduction shared buffer (0 extra static SMEM, 0-ULP bit-identical to 40*T CTAs).
#pragma once
#include "pdl.cuh"
#include "mhc_common.cuh"
#include <cuda_bf16.h>

struct HcJob {
  int kind;            // 0 none, 1 partial sums, 2 finalize
  int ctas;            // the grid's first `ctas` CTAs run the job
  const __nv_bfloat16* h; const float* fn;   // kind 1: h [T, 4, D] BF16, fn [24, 4 D]
  float* part;         // [160][T][25]
  int T, D;
  const float* scale; const float* base;     // kind 2
  float* pre; float* post; float* comb;
  float norm_eps, eps; int iters;
};
namespace hcj {
constexpr int HC = 4, MIX = 24, SLICES = 160, PTH = 64;
__host__ __device__ inline bool fast_shared(int T, int D) { return T >= 2 && (HC * D == SLICES * 2 * PTH); }
// CTAs a job takes in a 256-thread grid
__host__ __device__ inline int ctas(int kind, int T, int D = 5120) {
  if (kind == 1) return fast_shared(T, D) ? (T <= 8 ? 80 : 160) : T * (SLICES / 4);
  return kind == 2 ? T : 0;
}

// hc_part_kernel<1, 64> for (token t, slice s) on the 64 threads tid of a group; red: the group's [2][25] floats.
// Every thread of the CTA calls it (the __syncthreads are the CTA's).
__device__ __forceinline__ void part(const HcJob& j, int t, int s, int tid, float (*red)[MIX + 1]) {
  const int K = HC * j.D, ks = K / SLICES, kb = s * ks;
  const int lane = tid & 31, warp = tid >> 5;
  if (ks == PTH * 2) {
    const int k = kb + tid * 2;
    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(j.h + (long long)t * K + k));
    {
      float v = xv.x * xv.x + xv.y * xv.y;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][MIX] = v;
    }
    for (int b = 0; b < MIX; ++b) {
      const float2 f = *reinterpret_cast<const float2*>(j.fn + (long long)b * K + k);
      float v = xv.x * f.x + xv.y * f.y;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][b] = v;
    }
  } else {
    {
      float v = 0.f;
      for (int k = kb + tid * 2; k < kb + ks; k += PTH * 2) {
        const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(j.h + (long long)t * K + k));
        v += xv.x * xv.x + xv.y * xv.y;
      }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][MIX] = v;
    }
    for (int b = 0; b < MIX; ++b) {
      float v = 0.f;
      for (int k = kb + tid * 2; k < kb + ks; k += PTH * 2) {
        const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(j.h + (long long)t * K + k));
        const float2 f = *reinterpret_cast<const float2*>(j.fn + (long long)b * K + k);
        v += xv.x * f.x + xv.y * f.y;
      }
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][b] = v;
    }
  }
  __syncthreads();
  for (int b = tid; b <= MIX; b += PTH) {
    float v = 0.f;
    for (int w = 0; w < PTH / 32; ++w) v += red[w][b];
    j.part[((long long)s * j.T + t) * (MIX + 1) + b] = v;
  }
}
// Shared-fn 80-CTA path (2 <= T <= 8, D = 5120): 2 slices/CTA x 2 b-halves, 1 __syncthreads(), uses 832 floats in sm.
__device__ __forceinline__ void part_s80(const HcJob& j, int cta, float* sm) {
  const int K = HC * j.D;
  const int sg = threadIdx.x >> 7, bh = (threadIdx.x >> 6) & 1, g = threadIdx.x >> 6;
  const int tid = threadIdx.x & 63, lane = tid & 31, warp = tid >> 5;
  const int s = cta * 2 + sg;
  const int k = s * 128 + tid * 2;
  const int T = j.T;
  float (*red)[2][13][8] = reinterpret_cast<float (*)[2][13][8]>(sm);
  float2 fv[12];
#pragma unroll
  for (int db = 0; db < 12; ++db)
    fv[db] = __ldcs(reinterpret_cast<const float2*>(j.fn + (long long)(bh * 12 + db) * K + k));
  for (int i = 0; i < T; ++i) {
    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(j.h + (long long)i * K + k));
#pragma unroll
    for (int db = 0; db < 12; ++db) {
      float v = xv.x * fv[db].x + xv.y * fv[db].y;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[g][warp][db][i] = v;
    }
    if (bh == 0) {
      float v = xv.x * xv.x + xv.y * xv.y;
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[g][warp][12][i] = v;
    }
  }
  __syncthreads();
  const int nb = (bh == 0) ? 13 : 12;
  for (int idx = tid; idx < nb * T; idx += 64) {
    const int db = idx / T, i = idx % T;
    const int b = (db == 12) ? MIX : (bh * 12 + db);
    j.part[((long long)s * T + i) * (MIX + 1) + b] = red[g][0][db][i] + red[g][1][db][i];
  }
}
// Shared-fn 160-CTA path (T >= 9, D = 5120): 1 slice/CTA x 4 b-quarters, 1 __syncthreads() per 16 rows, uses 896 floats.
__device__ __forceinline__ void part_s160(const HcJob& j, int cta, float* sm) {
  const int K = HC * j.D;
  const int s = cta, g = threadIdx.x >> 6;
  const int tid = threadIdx.x & 63, lane = tid & 31, warp = tid >> 5;
  const int k = s * 128 + tid * 2;
  const int T = j.T;
  float (*red)[2][7][16] = reinterpret_cast<float (*)[2][7][16]>(sm);
  float2 fv[6];
#pragma unroll
  for (int db = 0; db < 6; ++db)
    fv[db] = __ldg(reinterpret_cast<const float2*>(j.fn + (long long)(g * 6 + db) * K + k));
  for (int t0 = 0; t0 < T; t0 += 16) {
    const int tn = min(16, T - t0);
    for (int i = 0; i < tn; ++i) {
      const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(j.h + (long long)(t0 + i) * K + k));
#pragma unroll
      for (int db = 0; db < 6; ++db) {
        float v = xv.x * fv[db].x + xv.y * fv[db].y;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[g][warp][db][i] = v;
      }
      if (g == 0) {
        float v = xv.x * xv.x + xv.y * xv.y;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[0][warp][6][i] = v;
      }
    }
    __syncthreads();
    const int nb = (g == 0) ? 7 : 6;
    for (int idx = tid; idx < nb * tn; idx += 64) {
      const int db = idx / tn, i = idx % tn;
      const int b = (db == 6) ? MIX : (g * 6 + db);
      j.part[((long long)s * T + (t0 + i)) * (MIX + 1) + b] = red[g][0][db][i] + red[g][1][db][i];
    }
    if (t0 + 16 < T) __syncthreads();
  }
}
// One job CTA of kind 1; sm has at least 1024 floats (shared with caller's GEMV reduction buffer).
__device__ __forceinline__ void part_cta(const HcJob& j, int cta, float* sm) {
  if (fast_shared(j.T, j.D)) {
    if (j.T <= 8) part_s80(j, cta, sm);
    else part_s160(j, cta, sm);
    return;
  }
  float (*red)[PTH / 32][MIX + 1] = reinterpret_cast<float (*)[PTH / 32][MIX + 1]>(sm);
  const int t = cta / (SLICES / 4), g = threadIdx.x / PTH;
  part(j, t, (cta % (SLICES / 4)) * 4 + g, threadIdx.x % PTH, red[g]);
}
// hc_fin_kernel<true> of token t with 256 threads (component b by warp b % 8, as warp b does there).
__device__ __forceinline__ void fin_cta(const HcJob& j, int t, float* ms) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int S = SLICES, K = HC * j.D, T = j.T;
  for (int b = warp; b <= MIX; b += 8) {
    float v = 0.f;
    for (int s = lane; s < S; s += 32) v += j.part[((long long)s * T + t) * (MIX + 1) + b];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) ms[b] = v;
  }
  __syncthreads();
  if (warp) return;
  const float val = lane <= MIX ? ms[lane] : 0.f;
  const float rs = rsqrtf(__shfl_sync(0xffffffffu, val, MIX) / K + j.norm_eps);
  if (lane < HC) j.pre[t * HC + lane] = mhc_sigmoid(val * rs * j.scale[0] + j.base[lane]) + j.eps;
  else if (lane < 2 * HC) j.post[t * HC + lane - HC] = 2.f * mhc_sigmoid(val * rs * j.scale[1] + j.base[lane]);
  const int e = lane & 15;
  const float c = __shfl_sync(0xffffffffu, val, 2 * HC + e) * rs * j.scale[2] + j.base[2 * HC + e];
  const float v = mhc_sinkhorn16(mhc_row_softmax16(c, j.eps), j.iters > 0 ? 2 * j.iters - 1 : 0, j.eps);
  if (lane < 16) j.comb[t * HC * HC + e] = v;
}
// The job part of a fused kernel: true when this CTA ran a job (it then returns). Waits for the previous grid first.
__device__ __forceinline__ bool run(const HcJob& j, float* sm) {
  if (j.kind == 0 || (int)blockIdx.x >= j.ctas) return false;
  pdl_wait();
  if (j.kind == 1) part_cta(j, blockIdx.x, sm); else fin_cta(j, blockIdx.x, sm);
  return true;
}
}  // namespace hcj
