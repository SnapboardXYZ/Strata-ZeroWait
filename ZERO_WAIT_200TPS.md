# Strata Zero-Wait (v0.2.23-zerowait) — Volta & Multi-GPU Roofline Modifications

This fork extends [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.23`, MIT License) with **Zero-Wait Volta (`sm_70`) & Multi-Stage Speculative Pipeline** optimizations engineered to push `Qwen3.8-Flash-Next` (`UD-IQ4_XS`, `int8` KV cache) to the physical HBM2 and PCIe roofline on dual 32 GB NVIDIA Tesla V100 GPUs (and RDNA 3 `gfx1100` / Ampere `sm_86`).

## Core Engine & CUDA Kernel Additions

1. **Volta (`sm_70`) Register-Tiled Multi-Row `Q8_0` Decode GEMM (`engine/src/kernels/cuda/q8_sm70_wmma.cuh`, `native_mmvq.cu`)**
   - Bit-exact `sm_70` shared-memory `Q8_1` activation staging + multi-row register tiling (`STRATA_Q8_SM70_FAST=1`, `STRATA_Q8_INPLACE=1`, `STRATA_MMVQ_IL_PF=1`), plus optional aligned `Q6_K` head packing (`STRATA_Q6_INPLACE`, `__launch_bounds__(128, 8)`).
2. **5-Layer `IQ3_S + Q8_0` MoE Grouped LDS Fusion (`engine/src/kernels/cuda/iq_kernels.cu`)**
   - Routes `gu_type == 21 && d_type == 8` MoE layers (`STRATA_S26_Q8D=1`, default ON) onto 4-row/warp shared-memory `s26_gu_l_kernel` + fused `s26_swiglu_q8_1_kernel` + butterfly-reduced `s27_down_kernel<8>` instead of ungrouped single-entry fallbacks.
3. **Layer-47 `STRATA_HC_Q8 + STRATA_FUSE_HEAD_GR` Residual Epilogue Fix (`engine/src/core/verify.cpp`)**
   - Fixes a bug where `STRATA_HC_Q8=1` (`mix_q8`) combined with `STRATA_FUSE_HEAD_GR=1` skipped `gr_write_multi` on the final layer while leaving `HeadMixMultiArgs.apply = false`; Layer 47's FFN residual write + hyper-connection mix + Q8 quantization now fuse bit-exactly into one launch.
4. **Zero-Doorbell All-Resident CUDA Graph + Locked RAM PLE (`engine/src/core/verify.cpp`, `verify.hpp`)**
   - Forces zero-doorbell all-resident verification graph execution across layer splits (`STRATA_VERIFY_ALL_RESIDENT=2`, `STRATA_VERIFY_EARLY_PLE_FLAG=1`, `STRATA_STAGE_PIN=1`) while keeping the `26.8 GiB` `--ple-io ram` table `mlock`ed in host memory (`0.058 ms/window` host staging, zero GGUF page-fault thrashing on 64 GB hosts).
5. **True Async `DFlash2-strata1` Stream Overlap & Calibrated Pipeline Gate (`engine/src/program/generate.cpp`)**
   - Launches `DFlash2` drafting on a non-blocking CUDA stream and promotes window `A = B` immediately (`STRATA_DF2_PIPE=4`, `STRATA_DF2_TAP_CAP=4096`), with configurable split/gate controls (`STRATA_PIPELINE_HIT_MIN`, `STRATA_PIPELINE_THETA`, `STRATA_DF2_SPLIT_MINP`, `STRATA_DF2_B_MINP`, `STRATA_DF2_ADAPT_SA`).
6. **2-GPU Pipelined Suffix Lookup-Chain Continuation & Short-Prompt Fast-Read (`engine/src/program/generate.cpp`, `engine/include/strata/spec/window_rule.hpp`)**
   - Populates lookup sources during 2-GPU pipelined decode (`extra_sources_append`), appends policy-verified continuation tokens onto unsplit windows (`--lookup-chain 8`, `STRATA_PIPELINE_LOOKUP_RUN=1`), and routes short prompts (`--short-read 256`) directly through GPU verify graphs for sub-`0.5s` TTFT.
7. **Native Router & Fused Verify Kernels (`engine/src/kernels/cuda/native_router.cu`, `verify_kernels.cu`, `expert_source.cpp`, `split/*`)**
   - Adds Volta router fast paths (`STRATA_GR_V70=1`, `STRATA_EXPERT_V2=1`, `STRATA_DEQUANT_SIDE=1`), fused decode verify kernels (`STRATA_FUSE_DECODE=1`), residency-biased routing (`STRATA_ROUTE_RESIDENT=100.0`), and `EH_CARS_DELTA` / `STRATA_ROUTE_TAIL_SKIP` zero-contribution tail pruning.

## Host OS Tuning (`--mmap-experts` + `--ple-io ram` on 64 GB Hosts)

Lock the `26.8 GiB` PLE table in physical RAM (`LimitMEMLOCK=infinity` in `systemd` or `ulimit -l unlimited` in shell), drain swap before startup if saturated, and set `vm.swappiness=1` so `--mmap-experts` file-cache streaming never reclaims or swaps PLE/heap pages:

```bash
ulimit -l unlimited
sudo sysctl -w vm.swappiness=1
echo "vm.swappiness=1" | sudo tee /etc/sysctl.d/99-strata-zerowait.conf
```

## Build from Source (CUDA 12.x, `sm_70` / `sm_86`)

```bash
chmod +x scripts/build-sm70.sh
./scripts/build-sm70.sh
```

## Prebuilt Binary & Custom `DFlash2-strata1` Draft Pack

Grab from the **[v0.2.23-zerowait Releases](../../releases/tag/v0.2.23-zerowait)** page:
- `strata-linux-x86_64-cuda12-sm70-sm86.tar.gz` — Precompiled CUDA 12.8 binary (`sm_70;sm_86`)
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
