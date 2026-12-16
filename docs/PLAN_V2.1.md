# HiT-NeuralGI v2.1 Roadmap — Metric 3D-Aware Tile Partitioning & Distance-Decayed Global Radiosity

> **Status: ⚠️ UNSTABLE / EXPERIMENTAL (`arch/hit-v2.1-unstable`)**  
> This branch tracks breaking experimental upgrades to HiT-NeuralGI v2 aimed at eliminating spurious long-range color bleeding and foreground/background tile mixing. The input tensor contract (`14/15-ch` fixed-scale metric depth) is incompatible with `v0.1.0` / `arch/hit-v2` checkpoints. Do **not** use in production until ablation validation passes.

---

## 1. Problem Diagnosis (Why v2 Exhibits Long-Range Color Bleeding)

Code-level inspection of the v2 pipeline highlights three root causes where metric 3D distance is lost:

1. **Scale-Blind Per-Frame Quantile Disparity (`dataprep/normalize.py`)**
   - Disparity `1 / (z + 1e-3)` is normalized per frame using `[p1, p99]` quantiles into `[-1, 1]`.
   - A `3 m` room and a `50 m` courtyard map to the same normalized interval, preventing the network from learning inverse-square ($1/r^2$) radiosity falloff.
   - A single close foreground object compresses mid/far depths into a narrow tail near `-1`, and camera motion across foreground edges induces frame-to-frame depth distribution drift.
2. **Depth-Discontinuity-Blind Tile Pooling (`SlotRouter3D`)**
   - `SlotRouter3D` derives a synthetic `z_proxy` clamped to `[0.4, 4.0]` from relative disparity and averages `8×8` patches via `F.avg_pool2d`.
   - Patches straddling occlusion edges produce a blended "floating" mid-depth, allowing foreground silhouettes and distant background walls to merge into shared radiosity slots.
3. **Unconstrained Global Attention in `SparseDeltaBottleneck`**
   - `group_geom` only passes 2D screen-space `(centroid_u, centroid_v, log_area)` to Stage 3.
   - Global 8-layer / 2-layer self-attention lacks metric 3D distance attenuation, permitting high-chroma objects tens of meters apart (or across occluders) to bleed color onto unrelated surfaces.

---

## 2. Planned v2.1 Upgrades

### 2.1 Fixed-Scale Metric Depth Input (`14-ch` or `15-ch`)
Replace per-frame quantile stretching with globally consistent metric depth encodings (natively available from both Blender Cycles Z-depth and Unity `LinearEyeDepth`):
- **Log-metric depth:**
  $$d_{\log} = \frac{\log(1 + z_{\text{metric}})}{4.0}$$
  Covers `0–55 m` smoothly in FP16 without frame-to-frame quantile drift.
- **Fixed-scale metric near-disparity (optional 15th channel):**
  $$d_{\text{near}} = \frac{1}{1 + z_{\text{metric}}} \in (0, 1]$$
  Preserves high precision at `0.2–3 m` for contact shadows and close-range color bleed while `d_log` preserves far-field separation.

### 2.2 Occlusion-Aware Tile Routing (`SlotRouter3D`)
- Extract per-patch depth discontinuity alongside pooled depth:
  $$\Delta d = \text{max\_pool}_{8\times 8}(d_{\log}) - \text{min\_pool}_{8\times 8}(d_{\log})$$
- Back-project `(u, v, z_metric)` into metric camera-space 3D coordinates $\mathbf{P}_{cs} = (X, Y, Z)$ using camera intrinsics / FOV, feeding `[X, Y, Z, d_log, Δd, n_cs]` into `key_mlp`.
- Prevents cross-depth mixing along occlusion edges and improves boundary sharpness.

### 2.3 Metric 3D Group Geometry & Distance-Decayed Attention (`SparseDeltaBottleneck`)
- Expand `group_geom` from 3D `(u, v, log_area)` to **7D**:
  `[centroid_X, centroid_Y, centroid_Z, mean_nx, mean_ny, mean_nz, log_world_area]`.
- Add a lightweight, zero-initialized, per-head learnable 3D physical distance-decay attention bias (Form-Factor prior, only `16` scalar parameters total, `< 0.05 ms` overhead, FP16 TensorRT safe):
  $$\text{Logits}_{h,i,j} = \frac{\mathbf{q}_{h,i} \cdot \mathbf{k}_{h,j}}{\sqrt{d_h}} - \alpha_h \cdot \log\!\left(1 + \frac{\|\mathbf{P}_i - \mathbf{P}_j\|^2}{\sigma_h^2}\right), \quad \alpha_h = \text{softplus}(\theta_h) \ge 0$$

---

## 3. Training & Verification Plan

1. **Data Contract Update:** Update `dataprep/normalize_v2.py` (metric `d_log`/`d_near` without per-frame `[p1, p99]` normalization) and matching HLSL prepare shaders (`NeuralGIPrepare.compute`).
2. **Warm-Start Fine-Tuning:** Initialize from trained `v2` weights (adapt first conv layer + zero-init 3D attention bias) to minimize compute vs. training from scratch.
3. **Ablation & Stress Evaluation:** Compare `v2` vs. `v2.1` on long-corridor / multi-depth scenes (`Sponza`, `Intel Jungle Ruins`, `Unity URP` indoor/outdoor transitions) checking long-range chroma bleed, occlusion tile separation, and TensorRT FP16 latency parity.
