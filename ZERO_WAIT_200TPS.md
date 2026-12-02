# Strata Zero-Wait (v0.2.23-zerowait) — 200+ tok/s Engine Modifications

This fork extends [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.23`, MIT License) with **Zero-Wait Volta (`sm_70`) & Multi-Stage Speculative Pipeline** optimizations engineered to drive `Qwen3.8-Flash-Next` (`UD-IQ4_XS`, 128K `int8` KV cache) past **200 tok/s** on dual 32 GB NVIDIA Tesla V100 GPUs.

## Core Engine & CUDA Kernel Additions

1. **Volta (`sm_70`) Register-Tiled Multi-Row `Q8_0` Decode GEMM (`engine/src/kernels/cuda/q8_sm70_wmma.cuh`, `native_mmvq.cu`)**
   - Bit-exact `sm_70` shared-memory `Q8_1` activation staging + multi-row register tiling (`STRATA_Q8_SM70_FAST=1`, `STRATA_Q8_INPLACE=1`, `STRATA_MMVQ_IL_PF=1`).
2. **Zero-Doorbell All-Resident CUDA Graph (`engine/src/core/verify.cpp`, `verify.hpp`)**
   - Forces zero-doorbell all-resident verification graph execution across layer splits (`STRATA_VERIFY_ALL_RESIDENT=2`, `STRATA_VERIFY_EARLY_PLE_FLAG=1`, `STRATA_STAGE_PIN=1`).
3. **True Async DFlash2 Stream Overlap (`engine/src/program/generate.cpp`)**
   - Launches `DFlash2` drafting on a non-blocking CUDA stream and immediately promotes window `A = B` so Stage-1 `V1(B).pl_launch` fires ~`1.8 ms` earlier on the second GPU (`STRATA_DF2_PIPE=4`, `STRATA_DF2_TAP_CAP=4096`).
4. **2D-Tap Pinned Host Pre-Staging (`engine/src/core/verify.cpp`)**
   - Pre-stages intermediate activation taps into pinned host RAM (`h_tap_`) behind Stage 1 while GPU 1 executes layers `25..47`.
5. **Suffix Lookup-Chain Continuation & Confidence Floor (`engine/src/program/generate.cpp`, `engine/include/strata/spec/window_rule.hpp`)**
   - Appends suffix-matched continuation tokens onto unsplit speculative windows (`--lookup-chain 4`, `STRATA_PIPELINE_LOOKUP_RUN=1`) and combines `DFlash2` step confidence with `--spec-min-p`.
6. **Native Router & Fused Verify Kernels (`engine/src/kernels/cuda/native_router.cu`, `verify_kernels.cu`, `expert_source.cpp`, `split/*`)**
   - Adds Volta router fast paths (`STRATA_GR_V70=1`), fused decode verify kernels (`STRATA_FUSE_DECODE=1`), host-pinned expert residency, and `EH_PRUNE` / `STRATA_ROUTE_TAIL_SKIP` zero-contribution pruning.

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
