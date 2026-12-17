# VeriDR: Dynamic Binocular Diminished Reality via Consistency-Gated Observation Memory

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Venue](https://img.shields.io/badge/WSR_2027-IEEE_VR_Workshop-teal.svg)](#citation)

Official core algorithm, live PC reconstruction server, and offline benchmark/ablation code for **VeriDR** (*6th Workshop on Seamless Reality (WSR), IEEE VR 2027*).

**Authors:** Songjun Du¹, Guifeng Deng¹, Shuying Rao¹, Junyi Xie¹, Xi'ang Chen¹, Haiteng Jiang²,³*  
¹ Zhejiang University · ² Affiliated Mental Health Center & Hangzhou Seventh People's Hospital, Zhejiang University School of Medicine · ³ Liangzhu Laboratory

<p align="center">
  <img src="assets/teaser.png" alt="VeriDR Teaser" width="96%"/>
</p>

## Overview

Concealing a moving physical object in a video see-through (VST) mixed-reality headset **without pre-scanning an empty room** is challenging: per-eye inpainting breaks stereo fusion, while cached single-eye synthesis hallucinates flat background once the object moves and compounds errors if written back into background memory.

**VeriDR** turns target motion into progressively revealed real background observations via two core principles:

1. **Consistency-Gated Observation Memory (0% Synthetic Write-Back):** Causal memory (`K=4` active views) stores strictly raw camera frames. A training-free binocular **Stereo Consistency Gate (SCG)** rejects hand, mask-leak, and off-plane parallax contamination before reuse, while an isolated stereo fallback covers unseen gaps without ever writing synthesized pixels back into memory.
2. **Decoupled Tracking and Native-HD Rendering:** Low-resolution (`640×480`) stereo frames drive fast tracking and fused CUDA-Graph warping (`5.91 ms` PC median), while asynchronous `2048×1536` keyframes and straight-alpha compositing restore sharp background detail (`2.63×` MTF50, `100%` chart glyph match).

<p align="center">
  <img src="assets/pipeline.png" alt="VeriDR Split-Compute Architecture" width="96%"/>
</p>

## Key Results

| Benchmark / Study | Highlight Metric | Result |
| :--- | :--- | :--- |
| **DeskStereo (No-Prescan)** | vs. Cached Stereo MI-GAN (Mean / Move P50) | **+3.36 dB** / **+7.43 dB** (1.16 px EPE) |
| **Write-Back Isolation Ablation** | PSNR drop when synthetic write-back is enabled | Prevents **−8.95 dB** Mean (**−10.92 dB** Move) collapse |
| **Matched-Retention SCG Ablation** | vs. Monocular Border-L1 Gate (37.1% obs.) | **+1.91 dB** Mean, **7.2×** lower contamination (1.45% vs. 10.39%) |
| **GPU Offline Replay** | RTX 5070 replay speed (excl. tracking) | **10.64 ms/pair (94.0 FPS)**, 69.1% frames skip neural calls |
| **HOT3D & DynamicReplica 3D** | Live-rule causal replay (36 / 30 calls) | **Lowest flicker** on both (7.98 / 4.20), 0 exposures |
| **Live PICO 4 Ultra + RTX 5070** | 407.6 s closed-loop study (6,829 target pairs) | **5.91 ms** PC P50, **121.2 ms** E2E P50, **0/7,810** write-back, **2.63×** MTF50 |

## Repository Structure

```text
VeriDR/
├── pc_server/                           # Live split-compute PC reconstruction server
│   ├── server.py                        # FastAPI + WebSocket stereo server (640x480 stream + async 2048x1536 HD keyframes)
│   ├── veridr_live_engine.py            # Core live engine (CUDA Graph warp, K=4 memory, SCG, SAM 2.1, arm guard, hollow masks)
│   ├── hd_synth.py                      # Fused GPU HD keyframe warping & isolated stereo fallback synthesis
│   ├── detail_repair.py                 # Asynchronous shared-plane Big-LaMa / MI-GAN detail repair (0% write-back)
│   ├── reveal_audit.py                  # Observation reveal & provenance auditing
│   └── session_recorder.py              # Structured telemetry and 4-quadrant snapshot logging
├── benchmarks/                          # Offline causal evaluation & paper ablation scripts
│   ├── wsr_eval_harness.py              # Self-contained offline VeriDR core (Observation Memory, Handoff, SCG, Tracking Hold)
│   ├── eval_deskstereo_sota.py          # DeskStereo pre-scan & no-prescan comparisons (Table 1)
│   ├── eval_deskstereo_ablations.py     # Decisive attribution ablations: Stereo-only+Cache, SCG-only, Cache-only (Table 1)
│   ├── eval_deskstereo_attribution.py   # Write-back collapse, matched-retention SCG, and independent DIS Flow/EPE (Table 1)
│   ├── eval_live_rules_replay.py        # Causal offline replay of deployed live rules on DeskStereo (Table 1)
│   ├── eval_hot3d.py                    # Meta Quest 3 HOT3D stereo evaluation (Table 2)
│   ├── eval_dynamic_replica.py          # DynamicReplica 3D non-planar stereo evaluation (Table 2)
│   ├── eval_public_live_rules.py        # Live-rule causal replay on HOT3D & DynamicReplica 3D (Table 2)
│   ├── eval_rtx5070_runtime.py          # RTX 5070 GPU replay timing & speedup profiling
│   └── analyze_live_motion_trace.py     # Live HMD optical-flow lag & velocity prediction analysis
├── tests/                               # Controlled component & regression tests (Figure 5)
│   ├── test_hd_clarity.py               # Rendered 2048x1536 chart MTF50, glyph match, and straight-alpha halo tests
│   ├── test_stereo_height.py            # Tabletop stereo relief height estimation tests
│   ├── test_reveal_audit.py             # Reveal boundary audit unit tests
│   ├── test_detail_repair.py            # Async detail-repair module tests
│   └── test_regressions.py              # End-to-end API, temporal damping, ringing clamp, and arm-guard regression suite
└── assets/                              # Paper figures for documentation
```

> **Note on Headset Client:** This repository releases the core VeriDR algorithms, the live PC reconstruction server, and the complete offline benchmark/ablation suite. The proprietary PICO Unity Integration SDK and headset Unity project are not bundled here; any stereo VST client implementing the binary WebSocket frame protocol in `pc_server/server.py` can connect directly to the server.

## Installation

```bash
conda create -n veridr python=3.12 -y
conda activate veridr

# Install PyTorch with CUDA matching your GPU (e.g., CUDA 12.x)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Optional: SAM 2.1 for live interactive object tracking on the PC server
pip install git+https://github.com/facebookresearch/sam2.git
```

### Pretrained Weights

Place the pretrained checkpoints under `weights/` (or override paths via environment variables `VERIDR_WEIGHTS_DIR`, `VERIDR_SAM2_CKPT`, `VERIDR_LAMA_PT`, `VERIDR_MIGAN_ONNX`):

| Model | Purpose | Expected File | Source |
| :--- | :--- | :--- | :--- |
| **SAM 2.1 Hiera Base+** | Live asynchronous interactive segmentation | `weights/sam2.1_hiera_base_plus.pt` | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) |
| **Big-LaMa** | Async shared-plane live fallback (`0%` write-back) | `weights/big-lama.pt` | [advimman/lama](https://github.com/advimman/lama) |
| **MI-GAN (ONNX)** | Offline causal stereo fallback (`0%` write-back) | `weights/migan_core.onnx` | [Picsart-AI-Research/MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) |

## Quick Start

### 1. Run Self-Contained Component Unit Tests

```bash
# Stereo relief & reveal audit unit tests
python -m unittest tests/test_stereo_height.py tests/test_reveal_audit.py -v

# Native-HD 2048x1536 chart sharpness (MTF50, glyph match) & straight-alpha halo tests
python tests/test_hd_clarity.py
```

### 2. Launch the Live Split-Compute PC Server

```bash
python pc_server/server.py \
  --host 0.0.0.0 \
  --port 8765 \
  --sam2-ckpt weights/sam2.1_hiera_base_plus.pt \
  --migan-onnx weights/migan_core.onnx
```

### 3. Reproduce Offline Benchmarks & Ablations

Set `VERIDR_DATA_DIR` (or `HOT3D_ROOT` / `DYNAMIC_REPLICA_ROOT`) to your local dataset directories:

```bash
# Core offline VeriDR harness (DeskStereo full-prescan & no-prescan)
python benchmarks/wsr_eval_harness.py --protocol no_prescan --data-dir data/deskstereo

# Table 1 decisive ablations & matched-retention SCG attribution
python benchmarks/eval_deskstereo_ablations.py
python benchmarks/eval_deskstereo_attribution.py
python benchmarks/eval_live_rules_replay.py

# Table 2 public benchmarks (HOT3D Quest 3 & DynamicReplica 3D)
python benchmarks/eval_hot3d.py
python benchmarks/eval_dynamic_replica.py
python benchmarks/eval_public_live_rules.py
```

For public benchmarks, download [HOT3D (Quest 3)](https://github.com/facebookresearch/hot3d) and [DynamicReplica](https://dynamic-stereo.github.io/) from their official releases.

## Citation

If you find VeriDR useful in your research, please cite:

```bibtex
@inproceedings{du2027veridr,
  title     = {VeriDR: Dynamic Binocular Diminished Reality via Consistency-Gated Observation Memory},
  author    = {Du, Songjun and Deng, Guifeng and Rao, Shuying and Xie, Junyi and Chen, Xi'ang and Jiang, Haiteng},
  booktitle = {Proceedings of the 6th Workshop on Seamless Reality (WSR), IEEE VR},
  year      = {2027}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE). Third-party model weights (SAM 2.1, Big-LaMa, MI-GAN) remain subject to their respective licenses.
