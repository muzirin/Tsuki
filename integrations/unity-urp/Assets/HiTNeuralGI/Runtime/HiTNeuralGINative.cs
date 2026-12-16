using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Unity.Collections;
using UnityEngine;

namespace HiTNeuralGI
{
    public enum HiTStyleMode
    {
        PBRDefault = 0,
        CyberNeonBaked = 1,
    }

    public enum HiTDebugView
    {
        FinalBeauty = 0,
        NeuralGIOnly = 1,
        DirectOnly = 2,
        SplitWipe = 3,
    }

    /// <summary>
    /// Thread-safe P/Invoke wrapper over HiTNeuralGIPlugin.dll (TensorRT 10.13.3.9 v2).
    /// Runs Keyframe (8L) / Deep-Skip Delta (2L) asynchronously off the Unity main thread.
    /// </summary>
    public sealed class HiTNeuralGINativeWorker : IDisposable
    {
        public const int Width = 256;
        public const int Height = 144;
        public const int PrepareChannels = 16;
        public const int RawFloatCount = PrepareChannels * Width * Height;
        public const int OutputRgbaFloatCount = 4 * Width * Height;

        [DllImport("HiTNeuralGIPlugin_v3", CallingConvention = CallingConvention.Cdecl, EntryPoint = "HitGI_Create")]
        private static extern IntPtr HitGI_Create(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string modelsDirUtf8,
            StringBuilder errBuf,
            int errBufLen
        );

        [DllImport("HiTNeuralGIPlugin_v3", CallingConvention = CallingConvention.Cdecl, EntryPoint = "HitGI_Destroy")]
        private static extern void HitGI_Destroy(IntPtr handle);

        [DllImport("HiTNeuralGIPlugin_v3", CallingConvention = CallingConvention.Cdecl, EntryPoint = "HitGI_Run")]
        private static extern int HitGI_Run(
            IntPtr handle,
            IntPtr raw16ChNchw,
            int useDelta,
            int kfInterval,
            int styleMode,
            int outputFlags,
            IntPtr outRgbaF32,
            IntPtr outStats4f
        );

        private IntPtr _handle;
        private readonly object _lock = new object();
        private readonly object _queueLock = new object();
        private readonly float[] _pendingRaw = new float[RawFloatCount];
        private readonly float[] _workingRaw = new float[RawFloatCount];
        private readonly float[] _outStaging = new float[OutputRgbaFloatCount];
        private readonly float[] _readyRgba = new float[OutputRgbaFloatCount];
        private readonly float[] _stats = new float[4];
        private readonly float[] _syncStats = new float[4];

        private Matrix4x4 _pendingSourceVP = Matrix4x4.identity;
        private Matrix4x4 _pendingSourceView = Matrix4x4.identity;
        private bool _pendingUseDelta;
        private int _pendingKfInterval;
        private HiTStyleMode _pendingStyle;
        private int _pendingOutputFlags;
        private bool _hasPending;
        private int _hasPendingFlag;

        private int _inFlight;
        private bool _disposed;
        private bool _hasReady;
        private Matrix4x4 _lastSourceVP = Matrix4x4.identity;
        private Matrix4x4 _lastSourceView = Matrix4x4.identity;
        private float _lastMs;
        private bool _lastIsDelta;
        private float _lastExposureK = 1.0f;
        private int _lastInvalidCount;

        public bool IsReady => _handle != IntPtr.Zero && !_disposed;
        public bool IsBusy => Volatile.Read(ref _inFlight) != 0;
        public bool HasPending => Volatile.Read(ref _hasPendingFlag) != 0;

        public HiTNeuralGINativeWorker(string modelsDir)
        {
            if (string.IsNullOrEmpty(modelsDir) || !Directory.Exists(modelsDir))
            {
                throw new DirectoryNotFoundException($"HiT-NeuralGI models dir not found: {modelsDir}");
            }
            var err = new StringBuilder(512);
            _handle = HitGI_Create(modelsDir, err, err.Capacity);
            if (_handle == IntPtr.Zero)
            {
                throw new InvalidOperationException($"HitGI_Create failed: {err}");
            }
        }

        public bool TryEnqueue(
            NativeArray<float> rawData,
            Matrix4x4 sourceVP,
            Matrix4x4 sourceView,
            bool useDelta,
            int kfInterval,
            HiTStyleMode styleMode,
            bool flipYOutput,
            bool demodulateAlbedo
        )
        {
            if (!IsReady || !rawData.IsCreated || rawData.Length != RawFloatCount)
            {
                return false;
            }

            int outputFlags = (flipYOutput ? 1 : 0) | (demodulateAlbedo ? 2 : 0);

            lock (_queueLock)
            {
                rawData.CopyTo(_pendingRaw);
                _pendingSourceVP = sourceVP;
                _pendingSourceView = sourceView;
                _pendingUseDelta = useDelta;
                _pendingKfInterval = kfInterval;
                _pendingStyle = styleMode;
                _pendingOutputFlags = outputFlags;
                _hasPending = true;
                Volatile.Write(ref _hasPendingFlag, 1);

                if (Interlocked.CompareExchange(ref _inFlight, 1, 0) == 0)
                {
                    StartWorkerLoop();
                }
            }

            return true;
        }

        private void StartWorkerLoop()
        {
            Task.Run(() =>
            {
                try
                {
                    while (true)
                    {
                        Matrix4x4 curVP;
                        Matrix4x4 curView;
                        int useDeltaInt;
                        int kfInt;
                        int styleInt;
                        int outFlagsInt;

                        lock (_queueLock)
                        {
                            if (_disposed || _handle == IntPtr.Zero || !_hasPending)
                            {
                                Interlocked.Exchange(ref _inFlight, 0);
                                break;
                            }
                            Array.Copy(_pendingRaw, _workingRaw, RawFloatCount);
                            curVP = _pendingSourceVP;
                            curView = _pendingSourceView;
                            useDeltaInt = _pendingUseDelta ? 1 : 0;
                            kfInt = _pendingKfInterval;
                            styleInt = (int)_pendingStyle;
                            outFlagsInt = _pendingOutputFlags;
                            _hasPending = false;
                            Volatile.Write(ref _hasPendingFlag, 0);
                        }

                        GCHandle hIn = GCHandle.Alloc(_workingRaw, GCHandleType.Pinned);
                        GCHandle hOut = GCHandle.Alloc(_outStaging, GCHandleType.Pinned);
                        GCHandle hStats = GCHandle.Alloc(_stats, GCHandleType.Pinned);
                        int ok = 0;
                        try
                        {
                            ok = HitGI_Run(
                                _handle,
                                hIn.AddrOfPinnedObject(),
                                useDeltaInt,
                                kfInt,
                                styleInt,
                                outFlagsInt,
                                hOut.AddrOfPinnedObject(),
                                hStats.AddrOfPinnedObject()
                            );
                        }
                        finally
                        {
                            hIn.Free();
                            hOut.Free();
                            hStats.Free();
                        }

                        if (ok == 1)
                        {
                            lock (_lock)
                            {
                                Array.Copy(_outStaging, _readyRgba, OutputRgbaFloatCount);
                                _lastSourceVP = curVP;
                                _lastSourceView = curView;
                                _lastMs = _stats[0];
                                _lastIsDelta = _stats[1] > 0.5f;
                                _lastExposureK = _stats[2];
                                _lastInvalidCount = Mathf.RoundToInt(_stats[3]);
                                _hasReady = true;
                            }
                        }
                    }
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[HiT-NeuralGI] Async inference exception: {ex.Message}");
                    lock (_queueLock)
                    {
                        _hasPending = false;
                        Volatile.Write(ref _hasPendingFlag, 0);
                        Interlocked.Exchange(ref _inFlight, 0);
                    }
                }
            });
        }

        public bool TryConsumeLatest(
            float[] dstRgba,
            out Matrix4x4 sourceVP,
            out Matrix4x4 sourceView,
            out float inferMs,
            out bool isDelta,
            out float exposureK,
            out int invalidCount
        )
        {
            lock (_lock)
            {
                if (!_hasReady)
                {
                    sourceVP = _lastSourceVP;
                    sourceView = _lastSourceView;
                    inferMs = _lastMs;
                    isDelta = _lastIsDelta;
                    exposureK = _lastExposureK;
                    invalidCount = _lastInvalidCount;
                    return false;
                }
                Array.Copy(_readyRgba, dstRgba, OutputRgbaFloatCount);
                _hasReady = false;
                sourceVP = _lastSourceVP;
                sourceView = _lastSourceView;
                inferMs = _lastMs;
                isDelta = _lastIsDelta;
                exposureK = _lastExposureK;
                invalidCount = _lastInvalidCount;
                return true;
            }
        }

        public bool RunSync(
            float[] rawData,
            bool useDelta,
            int kfInterval,
            HiTStyleMode styleMode,
            bool flipYOutput,
            bool demodulateAlbedo,
            float[] dstRgba,
            out float inferMs,
            out bool isDelta,
            out float exposureK,
            out int invalidCount
        )
        {
            inferMs = _lastMs;
            isDelta = _lastIsDelta;
            exposureK = _lastExposureK;
            invalidCount = _lastInvalidCount;
            if (!IsReady || rawData == null || dstRgba == null ||
                rawData.Length != RawFloatCount || dstRgba.Length != OutputRgbaFloatCount)
            {
                return false;
            }

            var deadline = DateTime.UtcNow.AddMilliseconds(50);
            while (Volatile.Read(ref _inFlight) != 0 && DateTime.UtcNow < deadline)
            {
                Thread.Sleep(1);
            }

            int outputFlags = (flipYOutput ? 1 : 0) | (demodulateAlbedo ? 2 : 0);

            GCHandle hIn = GCHandle.Alloc(rawData, GCHandleType.Pinned);
            GCHandle hOut = GCHandle.Alloc(dstRgba, GCHandleType.Pinned);
            GCHandle hStats = GCHandle.Alloc(_syncStats, GCHandleType.Pinned);
            int ok = 0;
            try
            {
                ok = HitGI_Run(
                    _handle,
                    hIn.AddrOfPinnedObject(),
                    useDelta ? 1 : 0,
                    kfInterval,
                    (int)styleMode,
                    outputFlags,
                    hOut.AddrOfPinnedObject(),
                    hStats.AddrOfPinnedObject()
                );
            }
            finally
            {
                hIn.Free();
                hOut.Free();
                hStats.Free();
            }

            if (ok == 1)
            {
                inferMs = _syncStats[0];
                isDelta = _syncStats[1] > 0.5f;
                exposureK = _syncStats[2];
                invalidCount = Mathf.RoundToInt(_syncStats[3]);
                return true;
            }
            return false;
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            // Wait briefly for in-flight native call before destroying handle
            var deadline = DateTime.UtcNow.AddMilliseconds(250);
            while (Volatile.Read(ref _inFlight) != 0 && DateTime.UtcNow < deadline)
            {
                Thread.Sleep(2);
            }
            if (_handle != IntPtr.Zero)
            {
                HitGI_Destroy(_handle);
                _handle = IntPtr.Zero;
            }
        }
    }
}
