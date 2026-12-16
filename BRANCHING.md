# Tsuki Branch Topology (Architecture & Engine Tracks)

**Tsuki** adopts an **Apache Spark-style branch model** tailored to long-horizon real-time neural rendering research:
`main` serves as the unified trunk, `branch-X.Y` tracks frozen release/paper reproducibility snapshots, `arch/*` isolates self-contained neural rendering architectures, and `engine/*` isolates runtime engine plugins.

---

## Active Branches

| Branch | Scope | Role & Contents | Base |
|---|---|---|---|
| **`main`** | Everything (Default) | Unified trunk containing v1, v2, CNN baselines, engine integrations, paper sources, and shared data/eval utilities. | — |
| **`branch-0.1`** | Release `v0.1.x` Maintenance | Frozen snapshot corresponding to release `v0.1.0` and the JCGT technical report. Only critical bugfixes cherry-picked from `main` land here. | `main` |
| **`arch/hit-v1`** | HiT-NeuralGI v1 | Geometry-guided dynamic token grouping (`SlotRouter` + `BipartiteSoftRouter`), `HiT-Small` (~30.1M), 10-ch inputs, JBU, and Stage-3 11-scene training/eval suite. | `main` |
| **`arch/hit-v2`** | HiT-NeuralGI v2 | 14-ch G-buffer inputs, Deep-Skip Temporal Cache (`8L → 2L`), `8.2 KB` Soft Prompt style adapters, ONNX/TensorRT export (`export/build_tensorrt_plans.py`), and `weights/style_packs/`. | `main` |
| **`arch/hit-v2.1-unstable`** | **UNSTABLE / Experimental** | Metric 3D-aware upgrade roadmap: fixed-scale metric depth I/O (`d_log`/`d_near`), patch discontinuity `Δd` routing, and 3D distance-decay attention bias to fix long-range color bleeding. **Breaking I/O contract — not for production.** | `main` |
| **`arch/conv-unet`** | Pure-CNN Baseline | `ConvNeXtUNet` (`model/conv_unet.py`, `configs/exp6_conv_unet.json`) + shared `train/` & `dataprep/` pipeline without Transformer token routers. | `main` |
| **`engine/unity-urp`** | Unity 2022.3 URP 14 | Self-contained UPM package (`integrations/unity-urp/` with `package.json`, HLSL shaders, C# RendererFeature, C++ TensorRT DLL), TensorRT `.plan` builder, and style packs. | `main` |
| **`engine/vulkan`** | Vulkan / MoerEngine | RenderGraph + TensorRT integration guide (`integrations/moer-engine/`), `.plan` builder, and style packs for native Vulkan renderers. | `main` |

---

## Unity Package Manager (UPM) Direct Install

You can add the Unity URP integration directly in Unity (`Window -> Package Manager -> + -> Add package from git URL...`) using the isolated engine branch:

```text
https://github.com/muzirin/Tsuki.git?path=/integrations/unity-urp#engine/unity-urp
```

*(Or replace `#engine/unity-urp` with `#branch-0.1` / `#main` to pin to the release snapshot or trunk.)*

---

## Branching & Maintenance Rules

1. **Develop on `main` or feature branches** (`feat/...`, `fix/...`), keeping shared `dataprep/`, `train/`, and `eval/` contracts consistent across architectures.
2. **Release snapshots (`branch-X.Y`):** Created prior to breaking architectural changes or alongside paper/release milestones. Fixes are cherry-picked cleanly from `main` (`git cherry-pick -x <sha>`).
3. **Architecture tracks (`arch/<name>`):** Each track holds only the model, config, training, and evaluation code specific to that neural rendering paradigm so researchers can clone or diff a clean architecture without unrelated baselines.
4. **Engine tracks (`engine/<name>`):** Each track holds only runtime deployment code, shaders, C++/C# bindings, and `.plan` export scripts without heavy offline Blender/PyTorch training dependencies.

---

## Reserved Future Conventions

As Tsuki expands beyond HiT-NeuralGI into broader neural rendering research, new long-lived tracks follow the same prefixes:

- `arch/neural-specular` — glossy/specular & microfacet neural shading
- `arch/radiance-cache` — world-space / probe neural radiance caches
- `arch/3dgs-gi` — 3D Gaussian Splatting + indirect lighting hybrids
- `engine/unreal` — Unreal Engine 5 RDG + TensorRT / NNE plugin
- `branch-0.2`, `branch-1.0`, ... — subsequent release maintenance lines
