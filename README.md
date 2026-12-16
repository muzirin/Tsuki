# Tsuki — `arch/hit-v2.1-unstable` (HiT-NeuralGI v2.1 Experimental)

> **⚠️ UNSTABLE / EXPERIMENTAL BRANCH (`arch/hit-v2.1-unstable`)**  
> This branch tracks the experimental **HiT-NeuralGI v2.1 Metric 3D-Aware** upgrade (fixed-scale metric depth I/O `d_log` / `d_near`, patch discontinuity `Δd` routing, and 3D distance-decay bottleneck attention bias to fix long-range spurious color bleeding and cross-depth tile leakage).  
> **Breaking changes:** Incompatible with `v0.1.0` / `arch/hit-v2` checkpoints and ONNX/TensorRT `.plan` contracts. Not recommended for production use. See [`docs/PLAN_V2.1.md`](docs/PLAN_V2.1.md) and [`BRANCHING.md`](BRANCHING.md).

**Flagship Module (`v0.1.0`): HiT-NeuralGI** — Real-Time Forward Neural Global Illumination via Geometry-Guided Dynamic Token Grouping, Deep-Skip Temporal Caching (`8L -> 2L`), `8.2 KB` Zero-Leak Soft Prompts, and Dual-Engine TensorRT Deployment (**Unity 2022.3 URP 14 up to 180 FPS** on RTX 5060 Laptop + **Vulkan MoerEngine**).

📄 **Technical Report (JCGT Manuscript & PDF):** [`paper/main.tex`](paper/main.tex) · [Download Compiled PDF (`Release v0.1.0`)](https://github.com/muzirin/Tsuki/releases/tag/v0.1.0)  
📦 **Pretrained Weights & FP16 ONNX Exports:** [GitHub Releases `v0.1.0`](https://github.com/muzirin/Tsuki/releases/tag/v0.1.0)

<p align="center">
  <img src="assets/figures/fig_architecture.png" alt="HiT-NeuralGI Architecture" width="96%"/>
</p>

---

## Highlights
- **Single-Pass Forward Neural Radiosity (`~30.1M` params):** Replaces slow multi-step diffusion and VAE bottlenecks with an hourglass transformer operating at **$40\%$ bottleneck token capacity** via decoupled, load-balanced **`SlotRouter`** (`38.68 GFLOPs` vs. `83.16 GF` Uniform ViT and `106.43 GF` ConvNeXt U-Net), achieving **`4.24 ms` (`236.0 FPS`)** @ `256²` (`torch.compile` BF16 on Blackwell `sm_120`).
- **Beats Full-Token & CNN Baselines on Unseen Scenes:** Surpasses $100\%$-token Uniform ViT (`+0.55 dB` PSNR) and matched ConvNeXt U-Net (`+1.08 dB` PSNR) on unseen *Sponza* with zero `10k->30k` overfitting.
- **HiT-NeuralGI v2 (`14-ch indirect_full` + Deep-Skip Temporal Cache):** Reuses bottleneck radiosity patches across frames (`8L Keyframe -> 2L Delta`), reaching **`1.046 ms` (`955.7 FPS`)** FP16 ONNX on RTX 5090 with $<8.2\times 10^{-4}$ pure FP16 parity MAE.
- **Zero-Leak `8.2 KB` Soft Prompt Stylization:** Switches artistic GI looks (`warm_ghibli`, `cyber_neon`, `cold_noir`, `cel_amber`, held-out `emerald_forest`) via [`weights/style_packs/`](weights/style_packs/) (`4,096` floats / `8,288 B`) with exact zero-leak PBR fallback (`MAE = 3.01e-5`).
- **Production Real-Time Engine Integrations:**
  - **Unity 2022.3 URP 14 ([`integrations/unity-urp/`](integrations/unity-urp/)):** Forward+ & Deferred 2-pass resolve pipeline featuring **Albedo Demodulation / Half-Res G-Buffer Re-Modulation**, **Depth-Validated 3D Reprojection** (`.a` eye depth), **Half-Res 1-Frame Temporal Accumulation w/ `3×3` Variance Clipping**, **Full-Res URP SSAO**, interactive `Split Wipe` + `F9` HUD mouse unlock — **up to `180 FPS` peak** on an RTX 5060 Laptop (`9.055 ms` TRT inference).
  - **Vulkan MoerEngine ([`integrations/moer-engine/`](integrations/moer-engine/)):** Native Vulkan Raster RenderGraph TensorRT 10.13 integration (`19.4 FPS` on *Intel Jungle Ruins* w/ LOD under Debug+Validation).

<p align="center">
  <img src="assets/figures/hero2_pareto.png" alt="Efficiency-Quality Pareto" width="48%"/>
  <img src="assets/figures/sponza_5styles_grid.png" alt="Zero-Leak Soft Prompt Styles" width="48%"/>
</p>

---

## Verified Benchmarks

### 1. Stage-3 6-Way Multi-Scene Ablation (v1, 11 Train Scenes / 6,063 Frames, `sm_120`)
| Variant | Tokens | Params / GFLOPs | Unseen *Sponza* (400f) | *Breakfast Bright* (400f) | `256²` Compile (ms / FPS) |
|---|---:|---:|---:|---:|---:|
| **`exp5c_bal` (Ours, Slot+Decoup+Bal)** | `39.8%` | 30.18M / **38.68** | 18.31 / .179 / .732 | **25.55 / .0411 / .931** | **4.24 ms / 236.0** |
| `exp5b_no_geom` | `39.8%` | 30.06M / 38.44 | **18.45 / .177 / .741** | 24.28 / .0564 / .926 | 5.91 ms / 169.1 |
| `exp1_vit` (100% Baseline) | `100%` | 29.88M / 83.16 | 17.76 / .187 / .719 | 24.83 / .0495 / .929 | 3.68 ms / 271.5 |
| `exp6_unet` (ConvNeXt CNN) | CNN | 29.34M / 106.43 | 17.23 / .202 / .694 | 25.37 / .0505 / .930 | 3.47 ms / 288.1 |
| `exp3_bipartite` / `exp2_bipartite` | `40%` | ~30.0M / 46.3 | 15.70 / 15.10 dB | 24.59 / 23.58 dB | 4.40 / 4.31 ms |

### 2. HiT-NeuralGI v2, Static FP16 ONNX (RTX 5090), & Real-Time Engines (RTX 5060L)
- **v2 14-ch `indirect_full` Quality:** `26.21 dB` PSNR (`0.0364` LPIPS) on *Breakfast Bright*; `18.45 dB` (`22.92 dB` HDR-PSNR) on unseen *Sponza*; `27.53 dB` PSNR (`0.986` SSIM) on unseen 8K *Intel Jungle Ruins* (`512²`).
- **RTX 5090 ONNX (`torch.compile` FP16, `B=1`):** `hit_v2_keyframe_144x256_fp16.onnx` (`1.245 ms` / `803.2 FPS`), `hit_v2_delta_144x256_fp16.onnx` (`1.046 ms` / `955.7 FPS`, `160.8 MiB` VRAM).
- **Unity 2022.3 URP 14 (RTX 5060 Laptop):** `8.18–9.96 ms` standalone Keyframe (`0.24359` bit-exact deterministic), `9.055 ms` w/ `.a` depth packing & albedo demodulation, **up to `180 FPS` peak interactive** with 2-pass reprojected TAA.

---

## Branch Topology (Spark-Style Architecture & Engine Tracks)

Tsuki uses an Apache Spark-style branch layout to keep `main` unified while isolating release snapshots, neural rendering architectures, and runtime engine plugins:

- **`main`** — Unified trunk (v1, v2, CNN baselines, engine integrations, paper source)
- **`branch-0.1`** — Frozen `v0.1.0` / JCGT technical report maintenance branch
- **`arch/hit-v1`** — HiT-NeuralGI v1 (`SlotRouter`, `BipartiteSoftRouter`, `HiT-Small`, 10-ch)
- **`arch/hit-v2`** — HiT-NeuralGI v2 (14-ch, Deep-Skip Temporal Cache `8L -> 2L`, `8.2 KB` Soft Prompts)
- **`arch/hit-v2.1-unstable`** *(UNSTABLE / Experimental)* — Metric 3D-aware roadmap (metric depth I/O, patch discontinuity `Δd`, 3D distance-decay attention bias; breaking I/O contract)
- **`arch/conv-unet`** — Pure-CNN `ConvNeXtUNet` baseline (`configs/exp6_conv_unet.json`)
- **`engine/unity-urp`** — Self-contained Unity 2022.3 URP 14 UPM plugin (`https://github.com/muzirin/Tsuki.git?path=/integrations/unity-urp#engine/unity-urp`)
- **`engine/vulkan`** — Vulkan / MoerEngine RenderGraph + TensorRT integration

See [`BRANCHING.md`](BRANCHING.md) for maintenance rules and reserved future tracks.

---

## Repository Structure
```text
Tsuki/
  model/                   # HiT-NeuralGI v1 & v2 PyTorch models (SlotRouter, Temporal Cache, Soft Prompt)
  train/                   # BF16 AMP training, physical/perceptual losses, Soft Prompt trainer
  dataprep/                # Physical normalization, FP16 Safetensors sharding & float-domain QC
  eval/                    # Blind evaluation, slot collapse diagnostics, ONNX export, figure tools
  src/render/ & scenegen/  # Blender 5.2 Cycles OptiX+OIDN multi-pass renderers & glTF builders
  export/                  # TensorRT 10.13 FP16/BF16-safe .plan compiler & chained rollout bench
  configs/                 # Model & 16 scene configs
  weights/style_packs/     # 5 lightweight 8.2 KB Soft Prompt style packs (.safetensors)
  integrations/
    unity-urp/             # Unity 2022.3 URP 14 plugin (Shaders + C# + C++ TensorRT DLL source)
    moer-engine/           # Vulkan RenderGraph TensorRT integration summary
  paper/                   # Self-contained JCGT LaTeX source (main.tex, references.bib, jcgt.cls)
```

---

## Quickstart

### 1. Python Verification & ONNX Export
```bash
pip install -r requirements.txt
python test_model.py
python -m model.v2.test_v2
```

### 2. Build Local TensorRT 10.13 `.plan` Engines
Download the `.onnx` files from [Release `v0.1.0`](https://github.com/muzirin/Tsuki/releases/tag/v0.1.0), then build hardware-specific TensorRT plans:
```bash
python export/build_tensorrt_plans.py \
  --onnx-dir path/to/v2_onnx \
  --out-dir path/to/StreamingAssets/HiTNeuralGI
```

### 3. Run in Unity 2022.3 URP 14
Follow [`integrations/unity-urp/README.md`](integrations/unity-urp/README.md) to compile `HiTNeuralGIPlugin.cpp`, attach `HiTNeuralGIRendererFeature` via **`Tools -> HiT-NeuralGI -> Attach to Active URP Renderers`**, and press **Play** (`F9` unlocks mouse for the live HUD).

---

## Citation
```bibtex
@article{li2026tsuki,
  title={Tsuki / HiT-NeuralGI: Real-Time Forward Neural Global Illumination via Geometry-Guided Dynamic Token Grouping, Deep-Skip Temporal Caching, and Dual-Engine Deployment},
  author={Li, Shuling},
  institution={Jilin University},
  year={2026},
  note={Submitted to Journal of Computer Graphics Techniques (JCGT); \url{https://github.com/muzirin/Tsuki}}
}
```

## License
Code in this repository is released under the [Apache-2.0 License](LICENSE). Third-party scene datasets and NVIDIA TensorRT/CUDA SDKs retain their respective upstream licenses.
