// src/kernels/cuda/q8_sm70_wmma.cuh - Volta (sm_70) bit-exact register-tiled multi-row Q8_0 decode GEMM
#pragma once

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace q8sm70fast {

constexpr int THREADS = 256;
constexpr int TPR = 32;
constexpr int RPB_GROUPS = THREADS / TPR;

inline bool enabled() {
    static const int on = [] {
        const char* e = std::getenv("STRATA_Q8_SM70_FAST");
        return e ? std::atoi(e) : 1;
    }();
    if (on <= 0) return false;
    static int arch_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (arch_ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        arch_ok[dev] = (major == 7 && minor == 0) ? 1 : -1;
    }
    return arch_ok[dev] == 1;
}

template<int NCOLS, int MROWS>
__launch_bounds__(THREADS)
__global__ void kernel(const int8_t* __restrict__ qs,
                       const half* __restrict__ dpl,
                       const Q81Block* __restrict__ x,
                       float* __restrict__ y,
                       int n_in,
                       int n_out) {
    extern __shared__ int4 q8sm70_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm70_smem);
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);
    const int nb = n_in >> 5;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int lane = int(threadIdx.x) & 31;
    const int wgrp = int(threadIdx.x) >> 5;
    const int nch = n_in >> 4;
    const int total_groups = (n_out + MROWS - 1) / MROWS;
    const int cta_groups = (total_groups + RPB_GROUPS - 1) / RPB_GROUPS;

    for (int g = int(blockIdx.x); g < cta_groups; g += int(gridDim.x)) {
        const int row0 = (g * RPB_GROUPS + wgrp) * MROWS;
        float acc[MROWS][NCOLS];
        #pragma unroll
        for (int m = 0; m < MROWS; ++m)
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[m][j] = 0.0f;

        if (row0 + MROWS <= n_out) {
            const int4* w_ptr[MROWS];
            const half* d_ptr[MROWS];
            #pragma unroll
            for (int m = 0; m < MROWS; ++m) {
                w_ptr[m] = reinterpret_cast<const int4*>(qs + std::size_t(row0 + m) * n_in);
                d_ptr[m] = dpl + std::size_t(row0 + m) * nb;
            }
            for (int c = lane; c < nch; c += TPR) {
                int4 wv[MROWS];
                float dw[MROWS];
                #pragma unroll
                for (int m = 0; m < MROWS; ++m) {
                    wv[m] = __ldg(w_ptr[m] + c);
                    dw[m] = __half2float(__ldg(d_ptr[m] + (c >> 1)));
                }
                #pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                    const float xscale = sd[j * nb + (c >> 1)];
                    #pragma unroll
                    for (int m = 0; m < MROWS; ++m) {
                        int s = STRATA_DP4A(wv[m].x, xv.x, 0);
                        s = STRATA_DP4A(wv[m].y, xv.y, s);
                        s = STRATA_DP4A(wv[m].z, xv.z, s);
                        s = STRATA_DP4A(wv[m].w, xv.w, s);
                        acc[m][j] += (dw[m] * xscale) * float(s);
                    }
                }
            }
        } else if (row0 < n_out) {
            for (int m = 0; m < MROWS && row0 + m < n_out; ++m) {
                const int4* wm = reinterpret_cast<const int4*>(qs + std::size_t(row0 + m) * n_in);
                const half* dm = dpl + std::size_t(row0 + m) * nb;
                for (int c = lane; c < nch; c += TPR) {
                    const int4 wv = __ldg(wm + c);
                    const float dw = __half2float(__ldg(dm + (c >> 1)));
                    #pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                        int s = STRATA_DP4A(wv.x, xv.x, 0);
                        s = STRATA_DP4A(wv.y, xv.y, s);
                        s = STRATA_DP4A(wv.z, xv.z, s);
                        s = STRATA_DP4A(wv.w, xv.w, s);
                        acc[m][j] += (dw * sd[j * nb + (c >> 1)]) * float(s);
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            const int r = row0 + m;
            #pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float v = acc[m][j];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
                if (lane == 0 && r < n_out) y[std::size_t(j) * n_out + r] = v;
            }
        }
    }
}

template<int NCOLS, int MROWS>
inline bool launch_mr(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const std::size_t smem = q8sm60::smem_bytes(NCOLS, n_in);
    if (smem > q8sm60::device_max_smem()) return false;
    static std::size_t configured[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (smem > q8sm60::MAX_SMEM && smem > configured[dev]) {
        if (cudaFuncSetAttribute(kernel<NCOLS, MROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        configured[dev] = smem;
    }
    const int total_groups = (n_out + MROWS - 1) / MROWS;
    const int cta_groups = (total_groups + RPB_GROUPS - 1) / RPB_GROUPS;
    const int cap = q8sm60::sm_count() * 4;
    const int blocks = cta_groups < cap ? cta_groups : cap;
    kernel<NCOLS, MROWS><<<unsigned(blocks), THREADS, smem, s>>>(qs, d, x, y, n_in, n_out);
    return true;
}

template<int NCOLS>
inline bool launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (NCOLS == 1) {
        if (n_out >= 4096) return launch_mr<1, 2>(qs, d, x, y, n_in, n_out, s);
        return launch_mr<1, 1>(qs, d, x, y, n_in, n_out, s);
    } else {
        if (n_out >= 4096) return launch_mr<NCOLS, 4>(qs, d, x, y, n_in, n_out, s);
        if (n_out >= 1024) return launch_mr<NCOLS, 2>(qs, d, x, y, n_in, n_out, s);
        return launch_mr<NCOLS, 1>(qs, d, x, y, n_in, n_out, s);
    }
}

inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (!enabled() || ncols < 1 || ncols > 8 || (n_in & 31) != 0 || n_in < 128 || n_out < 64) return false;
    switch (ncols) {
        case 1: return launch_cols<1>(qs, d, x, y, n_in, n_out, s);
        case 2: return launch_cols<2>(qs, d, x, y, n_in, n_out, s);
        case 3: return launch_cols<3>(qs, d, x, y, n_in, n_out, s);
        case 4: return launch_cols<4>(qs, d, x, y, n_in, n_out, s);
        case 5: return launch_cols<5>(qs, d, x, y, n_in, n_out, s);
        case 6: return launch_cols<6>(qs, d, x, y, n_in, n_out, s);
        case 7: return launch_cols<7>(qs, d, x, y, n_in, n_out, s);
        case 8: return launch_cols<8>(qs, d, x, y, n_in, n_out, s);
        default: return false;
    }
}

} // namespace q8sm70fast
#endif
