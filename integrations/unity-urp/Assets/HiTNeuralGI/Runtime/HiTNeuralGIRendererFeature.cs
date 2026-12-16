using System;
using System.Collections.Generic;
using System.IO;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace HiTNeuralGI
{
    /// <summary>
    /// HiT-NeuralGI v2 URP 14 RendererFeature (Forward+ & Deferred):
    /// 1) Captures 256x144 UniversalGBuffer (Albedo + Roughness) for accurate PBR inputs;
    /// 2) Packs 16ch NCHW (14ch v2 + 2ch camera motion_uv) via ComputeShader;
    /// 3) Dispatches TensorRT 10.13 Keyframe(8L)/Delta(2L) asynchronously via HiTNeuralGIPlugin.dll;
    /// 4) Upsamples 256x144 -> full-res with 5x5 Normal/Depth-guided JBU and composites GI.
    /// </summary>
    public sealed class HiTNeuralGIRendererFeature : ScriptableRendererFeature
    {
        [Serializable]
        public sealed class Settings
        {
            [HideInInspector]
            public int settingsVersion = 0;
            public bool enabled = true;
            [Range(0.0f, 4.0f)]
            public float intensity = 1.0f;
            public bool useTemporalDelta = false;
            [Range(1, 16)]
            public int keyframeInterval = 8;
            public HiTStyleMode styleMode = HiTStyleMode.PBRDefault;
            public bool enableJBU = true;
            public bool enableReprojection = true;
            public bool enableAlbedoDetail = true;
            public bool enableTemporalAccum = true;
            [Range(0.03f, 1.0f)]
            public float temporalAlpha = 0.14f;
            [Range(0.0f, 1.0f)]
            public float ssaoStrength = 0.85f;
            public bool syncZeroLag = false;
            [Range(0.0f, 0.15f)]
            public float crossfadeSeconds = 0.0f;
            [Range(0.0f, 4.0f)]
            public float envHintScale = 1.0f;
            public HiTDebugView debugView = HiTDebugView.FinalBeauty;
            [Range(0.0f, 1.0f)]
            public float splitPosition = 0.5f;
            public bool suppressUnityAmbientWhileActive = false;

            [Header("Shaders (auto-wired by Tools/HiT-NeuralGI)")]
            public ComputeShader prepareCompute;
            public Shader compositeShader;
        }

        public Settings settings = new Settings();

        // Live telemetry for HUD / profiling
        public static Settings ActiveSettings { get; private set; }
        public static float LastInferMs { get; private set; }
        public static float LastUpdateHz { get; private set; }
        public static string LastModeName { get; private set; } = "Init";
        public static float LastExposureK { get; private set; } = 1.0f;
        public static int LastInvalidCount { get; private set; }
        public static bool HasValidGI { get; private set; }
        public static string StatusMessage { get; private set; } = "Initializing";

        private HiTNeuralGIRenderPass _pass;
        private HiTNeuralGINativeWorker _worker;
        private Material _compositeMaterial;
        private bool _initAttempted;

        private void ApplySettingsMigration()
        {
            if (settings != null && settings.settingsVersion < 3)
            {
                settings.useTemporalDelta = false;
                settings.enableReprojection = true;
                settings.enableAlbedoDetail = true;
                settings.enableTemporalAccum = true;
                settings.temporalAlpha = 0.14f;
                settings.ssaoStrength = 0.85f;
                settings.crossfadeSeconds = 0.0f;
                settings.keyframeInterval = 8;
                settings.syncZeroLag = false;
                settings.settingsVersion = 3;
            }
        }

        public override void Create()
        {
            ApplySettingsMigration();
            ActiveSettings = settings;
            if (_pass == null)
            {
                _pass = new HiTNeuralGIRenderPass();
            }
            EnsureShadersAndMaterial();
        }

        private void EnsureShadersAndMaterial()
        {
            if (_compositeMaterial == null && settings.compositeShader != null)
            {
                _compositeMaterial = CoreUtils.CreateEngineMaterial(settings.compositeShader);
            }
            if (settings.compositeShader == null)
            {
                Shader found = Shader.Find("Hidden/HiTNeuralGI/CompositeJBU");
                if (found != null)
                {
                    settings.compositeShader = found;
                    _compositeMaterial = CoreUtils.CreateEngineMaterial(found);
                }
            }
        }

        private void EnsureWorker()
        {
            if (_worker != null || _initAttempted)
            {
                return;
            }
            _initAttempted = true;
            string modelsDir = Path.Combine(Application.streamingAssetsPath, "HiTNeuralGI");
            try
            {
                _worker = new HiTNeuralGINativeWorker(modelsDir);
                StatusMessage = "TRT 10.13 Ready";
            }
            catch (Exception ex)
            {
                StatusMessage = $"Plugin Error: {ex.Message}";
                Debug.LogError($"[HiT-NeuralGI] Failed to initialize native worker: {ex}");
            }
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            ApplySettingsMigration();
            ActiveSettings = settings;
            if (!settings.enabled)
            {
                return;
            }

            ref var camData = ref renderingData.cameraData;
            Camera cam = camData.camera;
            if (cam == null || camData.renderType != CameraRenderType.Base || cam.targetTexture != null)
            {
                return;
            }

            var camType = camData.cameraType;
            if (camType == CameraType.Preview || camType == CameraType.Reflection ||
                UniversalRenderer.IsOffscreenDepthTexture(in renderingData.cameraData))
            {
                return;
            }

            if (Application.isPlaying)
            {
                Camera mainCam = Camera.main;
                if (camType != CameraType.Game || (mainCam != null && cam != mainCam))
                {
                    return;
                }
            }
            else if (camType != CameraType.SceneView)
            {
                return;
            }

            EnsureShadersAndMaterial();
            EnsureWorker();
            if (settings.prepareCompute == null || _compositeMaterial == null || _worker == null || !_worker.IsReady)
            {
                return;
            }

            _pass.Setup(settings, _worker, _compositeMaterial);
            renderer.EnqueuePass(_pass);
        }

        protected override void Dispose(bool disposing)
        {
            _pass?.Dispose();
            _pass = null;
            _worker?.Dispose();
            _worker = null;
            CoreUtils.Destroy(_compositeMaterial);
            _compositeMaterial = null;
            _initAttempted = false;
            HasValidGI = false;
        }

        private sealed class HiTNeuralGIRenderPass : ScriptableRenderPass, IDisposable
        {
            private const int W = HiTNeuralGINativeWorker.Width;
            private const int H = HiTNeuralGINativeWorker.Height;

            private static readonly ShaderTagId s_GBufferTag = new ShaderTagId("UniversalGBuffer");
            private static readonly int s_HitColorTexId = Shader.PropertyToID("_HitColorTex");
            private static readonly int s_HitLowAlbedoTexId = Shader.PropertyToID("_HitLowAlbedoTex");
            private static readonly int s_HitLowNormalSmoothTexId = Shader.PropertyToID("_HitLowNormalSmoothTex");
            private static readonly int s_OutputBufferId = Shader.PropertyToID("_OutputBuffer");
            private static readonly int s_HitDstResId = Shader.PropertyToID("_HitDstRes");
            private static readonly int s_HitFlagsId = Shader.PropertyToID("_HitFlags");
            private static readonly int s_HitWorld2ViewId = Shader.PropertyToID("_HitWorld2View");
            private static readonly int s_HitInvViewProjId = Shader.PropertyToID("_HitInvViewProj");
            private static readonly int s_HitPrevViewProjId = Shader.PropertyToID("_HitPrevViewProj");
            private static readonly int s_HitSHArId = Shader.PropertyToID("_HitSHAr");
            private static readonly int s_HitSHAgId = Shader.PropertyToID("_HitSHAg");
            private static readonly int s_HitSHAbId = Shader.PropertyToID("_HitSHAb");
            private static readonly int s_HitSHBrId = Shader.PropertyToID("_HitSHBr");
            private static readonly int s_HitSHBgId = Shader.PropertyToID("_HitSHBg");
            private static readonly int s_HitSHBbId = Shader.PropertyToID("_HitSHBb");
            private static readonly int s_HitSHCId = Shader.PropertyToID("_HitSHC");

            private static readonly int s_HiTNeuralGITexId = Shader.PropertyToID("_HiTNeuralGITex");
            private static readonly int s_HiTGIHistoryTexId = Shader.PropertyToID("_HiTGIHistoryTex");
            private static readonly int s_HiTGIResId = Shader.PropertyToID("_HiTGIRes");
            private static readonly int s_HiTCurrInvVPId = Shader.PropertyToID("_HiTCurrInvVP");
            private static readonly int s_HiTGISourceVPId = Shader.PropertyToID("_HiTGISourceVP");
            private static readonly int s_HiTGISourceViewId = Shader.PropertyToID("_HiTGISourceView");
            private static readonly int s_HiTPrevFrameVPId = Shader.PropertyToID("_HiTPrevFrameVP");
            private static readonly int s_HiTPrevFrameViewId = Shader.PropertyToID("_HiTPrevFrameView");
            private static readonly int s_HiTResolveParamsId = Shader.PropertyToID("_HiTResolveParams");

            private static readonly int s_HiTResolvedGITexId = Shader.PropertyToID("_HiTResolvedGITex");
            private static readonly int s_HiTHiAlbedoTexId = Shader.PropertyToID("_HiTHiAlbedoTex");
            private static readonly int s_HiTHalfResId = Shader.PropertyToID("_HiTHalfRes");
            private static readonly int s_HiTGIParamsId = Shader.PropertyToID("_HiTGIParams");
            private static readonly int s_HiTDetailParamsId = Shader.PropertyToID("_HiTDetailParams");

            private Settings _settings;
            private HiTNeuralGINativeWorker _worker;
            private Material _compositeMat;
            private int _kernelIndex = -1;
            private int _halfW = W;
            private int _halfH = H;

            private RTHandle _copiedColor;
            private RTHandle _lowGbuf0;
            private RTHandle _lowGbuf1;
            private RTHandle _lowGbuf2;
            private RTHandle _lowGbuf3;
            private RTHandle _lowDepth;
            private RTHandle _giHistoryRead;
            private RTHandle _giHistoryWrite;
            private readonly RenderTargetIdentifier[] _mrtIds = new RenderTargetIdentifier[4];

            private ComputeBuffer _prepareBuffer;
            private Texture2D _giTexture;
            private readonly float[] _rgbaUpload = new float[HiTNeuralGINativeWorker.OutputRgbaFloatCount];
            private readonly float[] _syncRaw = new float[HiTNeuralGINativeWorker.RawFloatCount];
            private bool _hasValidGI;
            private float _lastConsumeTime = -1.0f;
            private Matrix4x4 _giSourceVP = Matrix4x4.identity;
            private Matrix4x4 _giSourceView = Matrix4x4.identity;
            private bool _readbackPending;

            private readonly Dictionary<int, Matrix4x4> _prevViewProjByCam = new Dictionary<int, Matrix4x4>();
            private readonly Dictionary<int, Matrix4x4> _lastSubmitVpByCam = new Dictionary<int, Matrix4x4>();
            private readonly Dictionary<int, Matrix4x4> _prevFrameVPByCam = new Dictionary<int, Matrix4x4>();
            private readonly Dictionary<int, Matrix4x4> _prevFrameViewByCam = new Dictionary<int, Matrix4x4>();
            private readonly Dictionary<int, bool> _hasFrameHistoryByCam = new Dictionary<int, bool>();
            private HiTStyleMode _lastStyle;
            private bool _lastUseDelta;
            private int _lastKfInterval;
            private bool _lastAlbedoDetail;

            private readonly MaterialPropertyBlock _resolveProps = new MaterialPropertyBlock();
            private readonly MaterialPropertyBlock _blitProps = new MaterialPropertyBlock();

            public HiTNeuralGIRenderPass()
            {
                profilingSampler = new ProfilingSampler("HiT-NeuralGI v2");
                renderPassEvent = RenderPassEvent.AfterRenderingOpaques;
            }

            public void Setup(Settings s, HiTNeuralGINativeWorker worker, Material compositeMat)
            {
                _settings = s;
                _worker = worker;
                _compositeMat = compositeMat;
                if (_kernelIndex < 0 && s.prepareCompute != null)
                {
                    _kernelIndex = s.prepareCompute.FindKernel("CSMain");
                }
                ConfigureInput(ScriptableRenderPassInput.Depth | ScriptableRenderPassInput.Normal | ScriptableRenderPassInput.Color);
            }

            public override void OnCameraSetup(CommandBuffer cmd, ref RenderingData renderingData)
            {
                var colorDesc = renderingData.cameraData.cameraTargetDescriptor;
                colorDesc.msaaSamples = 1;
                colorDesc.depthBufferBits = (int)DepthBits.None;
                RenderingUtils.ReAllocateIfNeeded(
                    ref _copiedColor,
                    colorDesc,
                    FilterMode.Bilinear,
                    TextureWrapMode.Clamp,
                    name: "_HiTCopiedColor"
                );

                _halfW = Mathf.Max(W, Mathf.Max(1, colorDesc.width / 2));
                _halfH = Mathf.Max(H, Mathf.Max(1, colorDesc.height / 2));

                var desc0 = new RenderTextureDescriptor(
                    _halfW,
                    _halfH,
                    QualitySettings.activeColorSpace == ColorSpace.Linear
                        ? GraphicsFormat.R8G8B8A8_SRGB
                        : GraphicsFormat.R8G8B8A8_UNorm,
                    GraphicsFormat.None
                );
                var desc12 = new RenderTextureDescriptor(_halfW, _halfH, GraphicsFormat.R8G8B8A8_UNorm, GraphicsFormat.None);
                var desc3 = new RenderTextureDescriptor(_halfW, _halfH, GraphicsFormat.R16G16B16A16_SFloat, GraphicsFormat.None);
                var descDepth = new RenderTextureDescriptor(_halfW, _halfH, GraphicsFormat.None, GraphicsFormat.D24_UNorm_S8_UInt);

                RenderingUtils.ReAllocateIfNeeded(ref _lowGbuf0, desc0, FilterMode.Bilinear, TextureWrapMode.Clamp, name: "_HiTHalfGBuf0");
                RenderingUtils.ReAllocateIfNeeded(ref _lowGbuf1, desc12, FilterMode.Bilinear, TextureWrapMode.Clamp, name: "_HiTHalfGBuf1");
                RenderingUtils.ReAllocateIfNeeded(ref _lowGbuf2, desc12, FilterMode.Bilinear, TextureWrapMode.Clamp, name: "_HiTHalfGBuf2");
                RenderingUtils.ReAllocateIfNeeded(ref _lowGbuf3, desc3, FilterMode.Bilinear, TextureWrapMode.Clamp, name: "_HiTHalfGBuf3");
                RenderingUtils.ReAllocateIfNeeded(ref _lowDepth, descDepth, FilterMode.Point, TextureWrapMode.Clamp, name: "_HiTHalfDepth");
                RenderingUtils.ReAllocateIfNeeded(ref _giHistoryRead, desc3, FilterMode.Bilinear, TextureWrapMode.Clamp, name: "_HiTGIHistoryRead");
                RenderingUtils.ReAllocateIfNeeded(ref _giHistoryWrite, desc3, FilterMode.Bilinear, TextureWrapMode.Clamp, name: "_HiTGIHistoryWrite");

                if (_prepareBuffer == null || !_prepareBuffer.IsValid())
                {
                    _prepareBuffer = new ComputeBuffer(HiTNeuralGINativeWorker.RawFloatCount, sizeof(float));
                }

                if (_giTexture == null)
                {
                    _giTexture = new Texture2D(W, H, TextureFormat.RGBAFloat, false, true)
                    {
                        name = "HiTNeuralGI_Output",
                        filterMode = FilterMode.Bilinear,
                        wrapMode = TextureWrapMode.Clamp,
                    };
                }
            }

            public override void Execute(ScriptableRenderContext context, ref RenderingData renderingData)
            {
                if (_settings == null || _worker == null || !_worker.IsReady || _compositeMat == null)
                {
                    return;
                }

                // 1. Consume latest completed async TensorRT result if available
                if (!_settings.syncZeroLag &&
                    _worker.TryConsumeLatest(
                        _rgbaUpload,
                        out Matrix4x4 srcVP,
                        out Matrix4x4 srcView,
                        out float ms,
                        out bool isDelta,
                        out float expK,
                        out int invalid))
                {
                    _giTexture.SetPixelData(_rgbaUpload, 0);
                    _giTexture.Apply(false, false);
                    _giSourceVP = srcVP;
                    _giSourceView = srcView;
                    _hasValidGI = true;
                    HasValidGI = true;
                    LastInferMs = ms;
                    LastModeName = isDelta
                        ? (_settings.styleMode == HiTStyleMode.CyberNeonBaked ? "Delta(2L+Cyber)" : "Delta(2L)")
                        : "KF(8L)";
                    LastExposureK = expK;
                    LastInvalidCount = invalid;
                    RecordConsumeTiming();
                }

                ref var camData = ref renderingData.cameraData;
                Camera cam = camData.camera;
                int camId = cam.GetInstanceID();

                RTHandle camColor = camData.renderer.cameraColorTargetHandle;
                if (camColor == null || camColor.rt == null)
                {
                    return;
                }

                CommandBuffer cmd = CommandBufferPool.Get("HiT-NeuralGI v2");
                try
                {
                    using (new ProfilingScope(cmd, profilingSampler))
                    {
                        if (_settings.suppressUnityAmbientWhileActive)
                        {
                            cmd.SetGlobalVector("unity_SHAr", Vector4.zero);
                            cmd.SetGlobalVector("unity_SHAg", Vector4.zero);
                            cmd.SetGlobalVector("unity_SHAb", Vector4.zero);
                            cmd.SetGlobalVector("unity_SHBr", Vector4.zero);
                            cmd.SetGlobalVector("unity_SHBg", Vector4.zero);
                            cmd.SetGlobalVector("unity_SHBb", Vector4.zero);
                            cmd.SetGlobalVector("unity_SHC", Vector4.zero);
                        }

                        // 2. Copy active camera Direct HDR color BEFORE neural GI composite
                        Blitter.BlitCameraTexture(cmd, camColor, _copiedColor);

                        // 3. Decide whether to capture GBuffer + enqueue next async TRT frame
                        Matrix4x4 gpuProj = GL.GetGPUProjectionMatrix(cam.projectionMatrix, true);
                        Matrix4x4 view = cam.worldToCameraMatrix;
                        Matrix4x4 vp = gpuProj * view;

                        bool hasLastSubmit = _lastSubmitVpByCam.TryGetValue(camId, out Matrix4x4 lastSubmitVp);
                        bool optsChanged = _lastStyle != _settings.styleMode ||
                                           _lastUseDelta != _settings.useTemporalDelta ||
                                           _lastKfInterval != _settings.keyframeInterval ||
                                           _lastAlbedoDetail != _settings.enableAlbedoDetail;
                        bool cameraMoved = !hasLastSubmit || lastSubmitVp != vp;

                        bool shouldSubmitSync = _settings.syncZeroLag && (!_hasValidGI || cameraMoved || optsChanged);
                        bool shouldSubmitAsync = !_settings.syncZeroLag && !_readbackPending && !_worker.HasPending &&
                                                 (!_hasValidGI || cameraMoved || optsChanged);
                        bool needGBuffer = _settings.enableAlbedoDetail || shouldSubmitSync || shouldSubmitAsync;

                        if (needGBuffer)
                        {
                            // 3a. Capture Half-Res UniversalGBuffer (Albedo + Smoothness) on current frame
                            _mrtIds[0] = _lowGbuf0.nameID;
                            _mrtIds[1] = _lowGbuf1.nameID;
                            _mrtIds[2] = _lowGbuf2.nameID;
                            _mrtIds[3] = _lowGbuf3.nameID;
                            CoreUtils.SetRenderTarget(cmd, _mrtIds, _lowDepth.nameID, ClearFlag.All, Color.black);
                            context.ExecuteCommandBuffer(cmd);
                            cmd.Clear();

                            var drawSettings = CreateDrawingSettings(s_GBufferTag, ref renderingData, SortingCriteria.CommonOpaque);
                            var filterSettings = new FilteringSettings(RenderQueueRange.opaque);
                            context.DrawRenderers(renderingData.cullResults, ref drawSettings, ref filterSettings);
                        }

                        if (shouldSubmitSync || shouldSubmitAsync)
                        {
                            _lastSubmitVpByCam[camId] = vp;
                            _lastStyle = _settings.styleMode;
                            _lastUseDelta = _settings.useTemporalDelta;
                            _lastKfInterval = _settings.keyframeInterval;
                            _lastAlbedoDetail = _settings.enableAlbedoDetail;

                            // 3b. Run NeuralGIPrepare.compute -> 16ch float buffer
                            bool hasPrev = _prevViewProjByCam.TryGetValue(camId, out Matrix4x4 prevVp);
                            _prevViewProjByCam[camId] = vp;

                            ComputeShader cs = _settings.prepareCompute;
                            cmd.SetComputeTextureParam(cs, _kernelIndex, s_HitColorTexId, _copiedColor);
                            cmd.SetComputeTextureParam(cs, _kernelIndex, s_HitLowAlbedoTexId, _lowGbuf0);
                            cmd.SetComputeTextureParam(cs, _kernelIndex, s_HitLowNormalSmoothTexId, _lowGbuf2);
                            cmd.SetComputeBufferParam(cs, _kernelIndex, s_OutputBufferId, _prepareBuffer);

                            cmd.SetComputeVectorParam(cs, s_HitDstResId, new Vector4(W, H, 1.0f / W, 1.0f / H));
                            cmd.SetComputeVectorParam(
                                cs,
                                s_HitFlagsId,
                                new Vector4(hasPrev ? 1.0f : 0.0f, _settings.envHintScale, 1.0f, 0.0f)
                            );
                            cmd.SetComputeMatrixParam(cs, s_HitWorld2ViewId, view);
                            cmd.SetComputeMatrixParam(cs, s_HitInvViewProjId, vp.inverse);
                            cmd.SetComputeMatrixParam(cs, s_HitPrevViewProjId, hasPrev ? prevVp : vp);
                            UploadSH9Params(cmd, cs);

                            cmd.DispatchCompute(cs, _kernelIndex, (W + 7) / 8, (H + 7) / 8, 1);

                            bool effectiveUseDelta =
                                (_settings.styleMode == HiTStyleMode.CyberNeonBaked) || _settings.useTemporalDelta;
                            bool demodulate = _settings.enableAlbedoDetail;

                            if (shouldSubmitSync)
                            {
                                context.ExecuteCommandBuffer(cmd);
                                cmd.Clear();
                                _prepareBuffer.GetData(_syncRaw);
                                if (_worker.RunSync(
                                        _syncRaw,
                                        effectiveUseDelta,
                                        _settings.keyframeInterval,
                                        _settings.styleMode,
                                        flipYOutput: true,
                                        demodulateAlbedo: demodulate,
                                        _rgbaUpload,
                                        out float msSync,
                                        out bool isDeltaSync,
                                        out float expKSync,
                                        out int invalidSync))
                                {
                                    _giTexture.SetPixelData(_rgbaUpload, 0);
                                    _giTexture.Apply(false, false);
                                    _giSourceVP = vp;
                                    _giSourceView = view;
                                    _hasValidGI = true;
                                    HasValidGI = true;
                                    LastInferMs = msSync;
                                    LastModeName = isDeltaSync
                                        ? (_settings.styleMode == HiTStyleMode.CyberNeonBaked ? "Delta(2L+Cyber)" : "Delta(2L)")
                                        : "KF(8L)";
                                    LastExposureK = expKSync;
                                    LastInvalidCount = invalidSync;
                                    RecordConsumeTiming();
                                }
                            }
                            else
                            {
                                _readbackPending = true;
                                Matrix4x4 capturedVp = vp;
                                Matrix4x4 capturedView = view;
                                int capturedKfInt = _settings.keyframeInterval;
                                HiTStyleMode capturedStyle = _settings.styleMode;
                                cmd.RequestAsyncReadback(_prepareBuffer, req =>
                                {
                                    _readbackPending = false;
                                    if (!req.hasError && _worker != null && _worker.IsReady)
                                    {
                                        var data = req.GetData<float>();
                                        _worker.TryEnqueue(
                                            data,
                                            capturedVp,
                                            capturedView,
                                            effectiveUseDelta,
                                            capturedKfInt,
                                            capturedStyle,
                                            flipYOutput: true,
                                            demodulateAlbedo: demodulate
                                        );
                                    }
                                });
                            }
                        }

                        // 4. Pass 0: Half-Res Depth-Validated JBU + 1-Frame Temporal Accumulation w/ Variance Clipping
                        if (_hasValidGI)
                        {
                            bool hasPrevHist = _hasFrameHistoryByCam.TryGetValue(camId, out bool prevFlag) && prevFlag;
                            Matrix4x4 prevFrameVp = _prevFrameVPByCam.TryGetValue(camId, out Matrix4x4 pvp) ? pvp : vp;
                            Matrix4x4 prevFrameView = _prevFrameViewByCam.TryGetValue(camId, out Matrix4x4 pvw) ? pvw : view;
                            float effAlpha = _settings.enableTemporalAccum ? Mathf.Clamp(_settings.temporalAlpha, 0.03f, 1.0f) : 1.0f;

                            CoreUtils.SetRenderTarget(
                                cmd,
                                _giHistoryWrite,
                                RenderBufferLoadAction.DontCare,
                                RenderBufferStoreAction.Store
                            );

                            _resolveProps.Clear();
                            _resolveProps.SetVector("_BlitScaleBias", new Vector4(1f, 1f, 0f, 0f));
                            _resolveProps.SetTexture(s_HiTNeuralGITexId, _giTexture);
                            _resolveProps.SetTexture(s_HiTGIHistoryTexId, _giHistoryRead);
                            _resolveProps.SetVector(s_HiTGIResId, new Vector4(W, H, 1.0f / W, 1.0f / H));
                            _resolveProps.SetMatrix(s_HiTCurrInvVPId, vp.inverse);
                            _resolveProps.SetMatrix(s_HiTGISourceVPId, _giSourceVP);
                            _resolveProps.SetMatrix(s_HiTGISourceViewId, _giSourceView);
                            _resolveProps.SetMatrix(s_HiTPrevFrameVPId, prevFrameVp);
                            _resolveProps.SetMatrix(s_HiTPrevFrameViewId, prevFrameView);
                            _resolveProps.SetVector(
                                s_HiTResolveParamsId,
                                new Vector4(
                                    _settings.enableReprojection ? 1.0f : 0.0f,
                                    effAlpha,
                                    (hasPrevHist && _settings.enableTemporalAccum) ? 1.0f : 0.0f,
                                    _settings.enableJBU ? 1.0f : 0.0f
                                )
                            );

                            cmd.DrawProcedural(
                                Matrix4x4.identity,
                                _compositeMat,
                                0,
                                MeshTopology.Triangles,
                                3,
                                1,
                                _resolveProps
                            );

                            _prevFrameVPByCam[camId] = vp;
                            _prevFrameViewByCam[camId] = view;
                            _hasFrameHistoryByCam[camId] = true;
                        }

                        // 5. Pass 1: Full-Res Depth Bilateral Upsample + Half-Res Albedo Re-Modulation + Full-Res URP SSAO
                        CoreUtils.SetRenderTarget(
                            cmd,
                            camColor,
                            RenderBufferLoadAction.DontCare,
                            RenderBufferStoreAction.Store
                        );

                        _blitProps.Clear();
                        _blitProps.SetTexture("_BlitTexture", _copiedColor);
                        _blitProps.SetVector("_BlitScaleBias", new Vector4(1f, 1f, 0f, 0f));
                        _blitProps.SetTexture(s_HiTResolvedGITexId, _giHistoryWrite);
                        _blitProps.SetTexture(s_HiTHiAlbedoTexId, _lowGbuf0);
                        _blitProps.SetVector(s_HiTHalfResId, new Vector4(_halfW, _halfH, 1.0f / _halfW, 1.0f / _halfH));
                        _blitProps.SetVector(
                            s_HiTGIParamsId,
                            new Vector4(
                                _settings.intensity,
                                _settings.enableAlbedoDetail ? 1.0f : 0.0f,
                                _hasValidGI ? 1.0f : 0.0f,
                                (float)_settings.debugView
                            )
                        );
                        _blitProps.SetVector(
                            s_HiTDetailParamsId,
                            new Vector4(_settings.ssaoStrength, _settings.splitPosition, 0f, 0f)
                        );

                        cmd.DrawProcedural(
                            Matrix4x4.identity,
                            _compositeMat,
                            1,
                            MeshTopology.Triangles,
                            3,
                            1,
                            _blitProps
                        );

                        if (_hasValidGI)
                        {
                            RTHandle tmpHist = _giHistoryRead;
                            _giHistoryRead = _giHistoryWrite;
                            _giHistoryWrite = tmpHist;
                        }

                        RTHandle camDepth = camData.renderer.cameraDepthTargetHandle;
                        if (camDepth != null && camDepth.rt != null)
                        {
                            CoreUtils.SetRenderTarget(cmd, camColor, camDepth);
                        }
                    }

                    context.ExecuteCommandBuffer(cmd);
                    cmd.Clear();
                }
                finally
                {
                    CommandBufferPool.Release(cmd);
                }
            }

            private void RecordConsumeTiming()
            {
                float now = Time.realtimeSinceStartup;
                if (_lastConsumeTime > 0.0f)
                {
                    float dtConsume = Mathf.Max(now - _lastConsumeTime, 1e-4f);
                    float instHz = 1.0f / dtConsume;
                    LastUpdateHz = (LastUpdateHz > 0.0f) ? Mathf.Lerp(LastUpdateHz, instHz, 0.25f) : instHz;
                }
                _lastConsumeTime = now;
            }

            private static void UploadSH9Params(CommandBuffer cmd, ComputeShader cs)
            {
                SphericalHarmonicsL2 sh = RenderSettings.ambientProbe;
                cmd.SetComputeVectorParam(cs, s_HitSHArId, new Vector4(sh[0, 3], sh[0, 1], sh[0, 2], sh[0, 0] - sh[0, 6]));
                cmd.SetComputeVectorParam(cs, s_HitSHAgId, new Vector4(sh[1, 3], sh[1, 1], sh[1, 2], sh[1, 0] - sh[1, 6]));
                cmd.SetComputeVectorParam(cs, s_HitSHAbId, new Vector4(sh[2, 3], sh[2, 1], sh[2, 2], sh[2, 0] - sh[2, 6]));
                cmd.SetComputeVectorParam(cs, s_HitSHBrId, new Vector4(sh[0, 4], sh[0, 5], sh[0, 6] * 3.0f, sh[0, 7]));
                cmd.SetComputeVectorParam(cs, s_HitSHBgId, new Vector4(sh[1, 4], sh[1, 5], sh[1, 6] * 3.0f, sh[1, 7]));
                cmd.SetComputeVectorParam(cs, s_HitSHBbId, new Vector4(sh[2, 4], sh[2, 5], sh[2, 6] * 3.0f, sh[2, 7]));
                cmd.SetComputeVectorParam(cs, s_HitSHCId, new Vector4(sh[0, 8], sh[1, 8], sh[2, 8], 1.0f));
            }

            public void Dispose()
            {
                _copiedColor?.Release();
                _lowGbuf0?.Release();
                _lowGbuf1?.Release();
                _lowGbuf2?.Release();
                _lowGbuf3?.Release();
                _lowDepth?.Release();
                _giHistoryRead?.Release();
                _giHistoryWrite?.Release();
                _prepareBuffer?.Release();
                _prepareBuffer = null;
                if (_giTexture != null)
                {
                    UnityEngine.Object.DestroyImmediate(_giTexture);
                    _giTexture = null;
                }
            }
        }
    }
}
