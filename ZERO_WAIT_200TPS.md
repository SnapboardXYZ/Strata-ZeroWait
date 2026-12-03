# Strata Zero-Wait (v0.2.23-zerowait) — Volta & Multi-GPU Roofline Modifications

This fork extends [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.23`, MIT License) with **Zero-Wait Volta (`sm_70`) & Multi-Stage Speculative Pipeline** optimizations engineered to push `Qwen3.8-Flash-Next` (`UD-IQ4_XS`, `int8` KV cache) to the physical HBM2 (`900 GB/s` x2) and dual-GPU pipeline roofline on dual 32 GB NVIDIA Tesla V100 GPUs (and RDNA 3 `gfx1100` / Ampere `sm_86`).

## Verified Dual-V100 (`2x 32 GB PCIe`, `i7-9700K`, `62 GiB` DDR4) Benchmark Progression

| Task (`Qwen3.8-Flash-Next-UD-IQ4_XS`) | Baseline (`v0.2.23`) | Round 1 (`38eb458`) | Round 2 (`LIVE-PROD-R2`) | Gain vs Baseline | Quality Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| `code_new` (526–567 tok Python AST) | 134.3 tok/s | 159.2 tok/s | **186.7 tok/s** | **+39.0%** | `AST_OK` |
| `code_edit` (327 tok refactor AST) | 161.5 tok/s | 178.7 tok/s | **201.3 tok/s** *(212.8 burst)* | **+24.6%** | `AST_OK` |
| `json_struct` (682 tok 6-item schema) | 164.4 tok/s | 176.0 tok/s | **203.7 tok/s** | **+23.9%** | `JSON_OK(6)` |
| `prose_analysis` (550 tok technical) | 93.7 tok/s | 115.8 tok/s | **122.0 tok/s** | **+30.2%** | `ok` |
| `logic_gate` (20-step exact math) | 122.2 tok/s | 151.2 tok/s | **158.4 tok/s** | **+29.6%** | `MATH_OK(20)` |
| `long_8k` (6,331 prompt + 420 decode) | 82.4 tok/s | 86.4 tok/s | **93.7 tok/s** *(1,160 prefill)* | **+13.7%** | `ok` |
| **Mean Decode** | **126.40 tok/s** | **144.56 tok/s** | **160.96 tok/s** | **+27.3%** | **100% Pass** |
| **Token-Weighted Decode** | **118.95 tok/s** | **135.55 tok/s** | **149.64 tok/s** | **+25.8%** | **100% Pass** |

## Core Engine & CUDA Kernel Additions

1. **Full-Shape Volta (`sm_70`) Register-Tiled `Q8_0` Decode GEMM (`engine/src/kernels/cuda/q8_sm70_wmma.cuh`, `native_mmvq.cu`)**
   - Expands `q8sm70fast::launch` to cover all decode window sizes `ncols = 1..8` and projection shapes `n_in >= 128, n_out >= 64` with adaptive `MROWS = 1 / 2 / 4` register tiling (`STACK:0` local-memory spill across all 23 kernel instantiations) and `+0 MiB` in-place `Q8_0` weight packing down to `n_out = 64` (`STRATA_Q8_INPLACE=1`, `STRATA_Q8_INPLACE_MIN_OUT=64`).
2. **Zero-Spill Hybrid Volta MoE (`STRATA_EXPERT_V2=2`, `engine/src/kernels/cuda/iq_kernels.cu`)**
   - Eliminates `s26_gu_l_kernel`'s `32`-byte/thread local-memory spill (`REG:109 STACK:32`) and global `gate`/`up`/`h` HBM2 traffic by fusing `IQ3_S` (`21`) and `IQ4_XS` (`23`) Gate + Up + SwiGLU + `q8_1` quantization into `native_gu_fused_kernel<21|23>` (`REG:64 STACK:0`, 50% Volta occupancy), paired directly with 4-row/warp `s26_down_l_kernel` (`IQ4_NL` down) and `native_down_lds_kernel<8>` (`Q8_0` down) with transposed warp-butterfly reductions (`STRATA_TSUM=1`).
3. **Zero-Spill Multi-SM Native Router & 50%-Occupancy Volta BF16 MMVF (`engine/src/kernels/cuda/native_router.cu`, `native_bf16.cu`)**
   - Unrolls dynamic register indexing `values[expert >> 5] = -INFINITY` in `route` and `route_multi`, dropping router kernels from `REG:85 STACK:64` (`64` B/thread local-memory spill on 1 SM) to `REG:32 STACK:0` across `n_tok` parallel SMs (`<<<n_tok, 32>>>`). Gates dead `sm_120` `xin[8][5]` prefetch registers off below `sm_80` in `bf16_f32_mmvf_multi_kernel`, cutting registers from `REG:140` (12.5% occupancy) to `REG:60 STACK:0` (50% occupancy).
4. **Layer-47 `STRATA_HC_Q8 + STRATA_FUSE_HEAD_GR` Residual Epilogue & Batched PLE (`engine/src/core/verify.cpp`)**
   - Fuses Layer 47's FFN residual write + hyper-connection mix + Q8 quantization bit-exactly into one launch (`STRATA_FUSE_HEAD_GR=1`) and batches per-window PLE post-ops (`STRATA_DF_PLE=1`, `STRATA_QSA_ROWS=1`).
5. **Zero-Doorbell All-Resident CUDA Graph + Locked RAM PLE (`engine/src/core/verify.cpp`, `verify.hpp`)**
   - Forces zero-doorbell all-resident verification graph execution across layer splits (`STRATA_VERIFY_ALL_RESIDENT=2`, `STRATA_VERIFY_EARLY_PLE_FLAG=1`, `STRATA_STAGE_PIN=1`) while keeping the `26.8 GiB` `--ple-io ram` table `mlock`ed in host memory (`0.055 ms/window` host staging, zero swap).
6. **Dual-GPU `A/B` Speculative Pipeline Overlap & Async `DFlash2-strata1` (`engine/src/program/generate.cpp`)**
   - Unlocks concurrent Stage-0 (`GPU 1`) + Stage-1 (`GPU 0`) window verification (`STRATA_DF2_PIPE=4`, `STRATA_DF2_ADAPT_SA=1`, `STRATA_DF2_SPLIT_MINP=0.28`, `STRATA_DF2_B_MINP=0.26`, `STRATA_DF2_OPP_MINP=0.28`, `STRATA_DF2_OPP_PON=0.14`, `STRATA_PIPELINE_HIT_MIN=0.20`) while overlapping `DFlash2` drafting on an async CUDA stream (`round_total` reduced from `18.45 ms` to `12.84 ms`) and routing short prompts (`--short-read 256`) directly through GPU verify graphs for `~0.4s` TTFT.

## Host OS Tuning (`--mmap-experts` + `--ple-io ram` on 64 GB Hosts)

Lock the `26.8 GiB` PLE table in physical RAM (`LimitMEMLOCK=infinity` in `systemd` or `ulimit -l unlimited` in shell), set `vm.swappiness=1`, and lock CPU scaling governors to `performance` alongside V100 max application clocks (`1380 MHz` SM / `877 MHz` HBM2):

```bash
ulimit -l unlimited
sudo sysctl -w vm.swappiness=1
echo "vm.swappiness=1" | sudo tee /etc/sysctl.d/99-strata-zerowait.conf
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo tee "$g"; done
```

## Build from Source (CUDA 12.x, `sm_70` / `sm_86`)

```bash
chmod +x scripts/build-sm70.sh
./scripts/build-sm70.sh
```

## Prebuilt Binary & Custom `DFlash2-strata1` Draft Pack

Grab from the **[v0.2.23-zerowait Releases](../../releases/tag/v0.2.23-zerowait)** page:
- `strata-linux-x86_64-cuda12-sm70-sm86.tar.gz` — Precompiled CUDA 12.8 binary (`sm_70;sm_86`, Round 2 Zero-Spill + Hybrid Volta MoE build)
- `qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack` — Tuned `DFlash2-strata1` speculative drafter pack (`324 MB`)
- `expert-profile.bin` — Hot-expert residency profile

Base model weights (`Qwen3.8-Flash-Next-UD-IQ4_XS` GGUF shards) can be pulled from Hugging Face (`unsloth`) and pointed to via `configs/dual-v100-200tps.json`:

```bash
python3 terminal/serve/server.py \
  --engine strata \
  --config configs/dual-v100-200tps.json \
  --host 127.0.0.1 \
  --port 8040
```
