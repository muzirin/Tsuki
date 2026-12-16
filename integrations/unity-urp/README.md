# HiT-NeuralGI v2 — Unity 2022.3 URP 14 Integration

Real-time TensorRT 10.13 neural indirect illumination plugin for **Unity 2022.3 LTS (URP 14.x)**, supporting both **Forward+** and **Deferred** renderers at up to **180 FPS** on an RTX 5060 Laptop GPU.

## Pipeline Architecture
1. **Low-Res PBR Capture (`NeuralGIPrepare.compute`):** Captures Half-Res `UniversalGBuffer` albedo + smoothness, 4-tap box-prefiltered direct HDR color, RH camera-space normals, linear depth, and L2 spherical harmonics ambient hint into a 16-channel planar buffer (`14-ch v2 + 2-ch motion_uv`).
2. **Async / Zero-Lag Native TensorRT (`HiTNeuralGIPlugin_v3`):**
   - Computes clipped-mean auto-exposure $k$ with continuous log-space temporal EMA.
   - Executes deterministic 8-layer Keyframe (`hit_v2_keyframe_144x256_fp16.plan`) or Deep-Skip Delta (`hit_v2_delta_144x256_fp16.plan`).
   - Packs source linear eye depth into `.a` and performs albedo demodulation to isolate smooth indirect irradiance.
3. **2-Pass Resolve & Composite (`NeuralGICompositeJBU.shader`):**
   - **Pass 0 (Half-Res):** Depth-validated 3D camera reprojection (`5×5` Normal/Depth JBU weighted by source depth `.a`) + 1-frame temporal accumulation (`R16G16B16A16_SFloat`) with `3×3` variance clipping.
   - **Pass 1 (Full-Res):** 4-tap depth-aware bilateral upsample, current-frame Half-Res `UniversalGBuffer` albedo re-modulation, and full-res URP `_ScreenSpaceOcclusionTexture` (SSAO) modulation.

## Quick Setup
1. **Build or install the native DLL + TensorRT runtime:**
   - Download the ONNX models from [Release `v0.1.0`](https://github.com/muzirin/Tsuki/releases/tag/v0.1.0) and build local `.plan` engines using `export/build_tensorrt_plans.py` (see repo root README).
   - Build `NativePlugin/` against CUDA Toolkit 12+ and TensorRT 10.13:
     ```bash
     cmake -S NativePlugin -B NativePlugin/build -DTENSORRT_ROOT=/path/to/TensorRT-10.13
     cmake --build NativePlugin/build --config Release
     ```
   - Copy `NativePlugin/bin/HiTNeuralGIPlugin.dll` as `Assets/Plugins/x86_64/HiTNeuralGIPlugin_v3.dll`, along with `nvinfer_10.dll` and `cudart64_12.dll` from your local NVIDIA TensorRT/CUDA SDKs (ensure `nvinfer_builder_resource_10.dll` / CUDA PATH is visible if building engines at runtime).
   - Place the compiled `.plan` files in `<UnityProject>/Assets/StreamingAssets/HiTNeuralGI/`.
2. **Import Scripts & Shaders:**
   - Copy `Assets/HiTNeuralGI/` into your Unity project's `Assets/` folder.
3. **Attach in Unity Editor (2 Clicks):**
   - Click `Tools -> HiT-NeuralGI -> Attach to Active URP Renderers`.
   - Click `Tools -> HiT-NeuralGI -> Add Live HUD Overlay to Scene` and press **Play**.

## Runtime HUD Hotkeys
- **`F9`**: Unlock mouse cursor to interact with HUD sliders/toggles (press `F9` again to resume camera lock).
- **`F8`**: Show / hide HUD overlay.
- **`F6`**: Toggle **Zero-Lag Sync Mode** (`0-frame` viewpoint lag vs. async overlapped reprojection).
- **`F7`**: Toggle Neural GI ON/OFF.
- **`F10`**: Cycle debug views (`FinalBeauty`, `NeuralGIOnly`, `DirectOnly`, `SplitWipe`).
