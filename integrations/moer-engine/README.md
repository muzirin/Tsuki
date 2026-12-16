# HiT-NeuralGI — MoerEngine Vulkan Integration Notes

HiT-NeuralGI was validated end-to-end inside Nanjing University's **MoerEngine** Vulkan Raster RenderGraph on an **NVIDIA RTX 5060 Laptop** using native C++ TensorRT 10.13 inference.

## Architecture Summary
- **Direct / ProbeGI Separation (`RasterLightingPass.frag.hlsl`):** Splits direct lighting from baked/probe indirect illumination so Neural GI replaces only the indirect bounce term without altering high-frequency direct shadows or specular highlights.
- **Planar Compute Prepare (`NeuralGIPrepare.comp.hlsl`):** Writes 16-channel planar NCHW features (`albedo`, `normal_cs`, `linear_depth`, `direct_rad`, `roughness`, `env_hint`, `motion_uv`) for TensorRT.
- **Native TensorRT Inference (`NeuralGIPass.h`):** Eliminates Python IPC overhead via startup TensorRT warmup, static-camera skip, single-in-flight throttling, and FP32/BF16-safe `.plan` execution (`build_tensorrt_plans.py`).
- **5×5 Normal/Depth JBU Composite (`NeuralGIComposite.hlsl`):** Restores full-resolution geometric sharpness prior to skybox/bloom/tonemapping.

## Measured RTX 5060 Laptop Results (Debug + Vulkan Validation)
- **Standalone TensorRT FP32 (`256×144`, v1 `exp5c_bal`):** `~6.1 ms` (`~164 FPS`) after startup warmup.
- **In-Engine GI Pass:** `22.5 ms` cold / `18.5 ms` steady (including staging readback & upload).
- **Intel Jungle Ruins (`meshoptimizer` LOD, 2.64M verts, 224 PBR foliage instances):** `4.4 FPS` (`228.7 ms`) $\to$ **`18.9 FPS` (`52.6 ms`)** even under Debug + Vulkan Validation; v2 upgrade verified compiling and running cleanly at **`19.4 FPS`**.
