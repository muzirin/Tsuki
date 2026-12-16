using System;
using System.Collections.Generic;
using System.Reflection;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace HiTNeuralGI
{
    /// <summary>
    /// Live runtime telemetry & controls HUD for HiT-NeuralGI v2 in URP.
    /// F8: Show/Hide HUD | F9: Unlock Mouse for HUD | F6: Zero-Lag Sync | F7: Toggle GI | F10: Cycle Debug View
    /// </summary>
    public sealed class HiTNeuralGIHudOverlay : MonoBehaviour
    {
        public KeyCode toggleKey = KeyCode.F8;
        public bool showHud = true;
        public bool hudInteractMode = false;

        private float _smoothedFps = 60.0f;
        private readonly string[] _styleLabels = { "PBR Default (v2)", "Cyber Neon (Baked)" };
        private readonly string[] _viewLabels = { "Final Beauty", "Neural GI Only", "Direct Only", "Split Wipe" };

        private sealed class SavedStarterInput
        {
            public MonoBehaviour comp;
            public FieldInfo fCursorLocked;
            public FieldInfo fCursorInputForLook;
            public FieldInfo fLook;
            public FieldInfo fMove;
            public bool prevCursorLocked;
            public bool prevCursorInputForLook;
        }

        private readonly List<SavedStarterInput> _savedStarterInputs = new List<SavedStarterInput>();
#if ENABLE_INPUT_SYSTEM
        private readonly List<(PlayerInput pi, bool prevEnabled)> _savedPlayerInputs = new List<(PlayerInput, bool)>();
#endif
        private bool _isInputSuppressed;
        private CursorLockMode _prevLockMode = CursorLockMode.Locked;
        private bool _prevCursorVisible = false;

        private void Update()
        {
            bool pressedF6 = false;
            bool pressedF7 = false;
            bool pressedF8 = false;
            bool pressedF9 = false;
            bool pressedF10 = false;

#if ENABLE_INPUT_SYSTEM
            if (Keyboard.current != null)
            {
                pressedF6 = Keyboard.current.f6Key.wasPressedThisFrame;
                pressedF7 = Keyboard.current.f7Key.wasPressedThisFrame;
                pressedF8 = Keyboard.current.f8Key.wasPressedThisFrame;
                pressedF9 = Keyboard.current.f9Key.wasPressedThisFrame;
                pressedF10 = Keyboard.current.f10Key.wasPressedThisFrame;
            }
#elif ENABLE_LEGACY_INPUT_MANAGER
            pressedF6 = Input.GetKeyDown(KeyCode.F6);
            pressedF7 = Input.GetKeyDown(KeyCode.F7);
            pressedF8 = Input.GetKeyDown(toggleKey);
            pressedF9 = Input.GetKeyDown(KeyCode.F9);
            pressedF10 = Input.GetKeyDown(KeyCode.F10);
#endif

            if (pressedF8)
            {
                showHud = !showHud;
                if (!showHud && hudInteractMode)
                {
                    SetHudInteractMode(false);
                }
            }

            if (pressedF9)
            {
                bool nextMode = !hudInteractMode;
                if (nextMode && !showHud)
                {
                    showHud = true;
                }
                SetHudInteractMode(nextMode);
            }

            var s = HiTNeuralGIRendererFeature.ActiveSettings;
            if (s != null)
            {
                if (pressedF6)
                {
                    s.syncZeroLag = !s.syncZeroLag;
                }
                if (pressedF7)
                {
                    s.enabled = !s.enabled;
                }
                if (pressedF10)
                {
                    s.debugView = (HiTDebugView)(((int)s.debugView + 1) % 4);
                }
            }

            float dt = Mathf.Max(Time.unscaledDeltaTime, 1e-4f);
            _smoothedFps = Mathf.Lerp(_smoothedFps, 1.0f / dt, 0.08f);
        }

        private void LateUpdate()
        {
            if (hudInteractMode)
            {
                if (!_isInputSuppressed)
                {
                    SetHudInteractMode(true);
                }
                Cursor.lockState = CursorLockMode.None;
                Cursor.visible = true;
                for (int i = 0; i < _savedStarterInputs.Count; ++i)
                {
                    var item = _savedStarterInputs[i];
                    if (item.comp == null)
                    {
                        continue;
                    }
                    item.fCursorLocked?.SetValue(item.comp, false);
                    item.fCursorInputForLook?.SetValue(item.comp, false);
                    item.fLook?.SetValue(item.comp, Vector2.zero);
                    item.fMove?.SetValue(item.comp, Vector2.zero);
                }
            }
            else if (_isInputSuppressed)
            {
                SetHudInteractMode(false);
            }
        }

        private void OnDisable()
        {
            if (_isInputSuppressed)
            {
                SetHudInteractMode(false);
            }
        }

        private void SetHudInteractMode(bool enable)
        {
            hudInteractMode = enable;
            if (enable)
            {
                if (!_isInputSuppressed)
                {
                    _prevLockMode = Cursor.lockState;
                    _prevCursorVisible = Cursor.visible;

                    _savedStarterInputs.Clear();
                    var behaviours = FindObjectsOfType<MonoBehaviour>();
                    for (int i = 0; i < behaviours.Length; ++i)
                    {
                        MonoBehaviour b = behaviours[i];
                        if (b == null)
                        {
                            continue;
                        }
                        Type t = b.GetType();
                        if (t.FullName == "StarterAssets.StarterAssetsInputs")
                        {
                            FieldInfo fLocked = t.GetField("cursorLocked");
                            FieldInfo fLookFor = t.GetField("cursorInputForLook");
                            FieldInfo fLook = t.GetField("look");
                            FieldInfo fMove = t.GetField("move");
                            var entry = new SavedStarterInput
                            {
                                comp = b,
                                fCursorLocked = fLocked,
                                fCursorInputForLook = fLookFor,
                                fLook = fLook,
                                fMove = fMove,
                                prevCursorLocked = fLocked != null && (bool)fLocked.GetValue(b),
                                prevCursorInputForLook = fLookFor == null || (bool)fLookFor.GetValue(b),
                            };
                            fLocked?.SetValue(b, false);
                            fLookFor?.SetValue(b, false);
                            fLook?.SetValue(b, Vector2.zero);
                            fMove?.SetValue(b, Vector2.zero);
                            _savedStarterInputs.Add(entry);
                        }
                    }

#if ENABLE_INPUT_SYSTEM
                    _savedPlayerInputs.Clear();
                    var players = FindObjectsOfType<PlayerInput>();
                    for (int i = 0; i < players.Length; ++i)
                    {
                        PlayerInput pi = players[i];
                        if (pi != null)
                        {
                            _savedPlayerInputs.Add((pi, pi.enabled));
                            pi.enabled = false;
                        }
                    }
#endif
                    _isInputSuppressed = true;
                }
                Cursor.lockState = CursorLockMode.None;
                Cursor.visible = true;
            }
            else if (_isInputSuppressed)
            {
                for (int i = 0; i < _savedStarterInputs.Count; ++i)
                {
                    var item = _savedStarterInputs[i];
                    if (item.comp == null)
                    {
                        continue;
                    }
                    item.fCursorLocked?.SetValue(item.comp, item.prevCursorLocked);
                    item.fCursorInputForLook?.SetValue(item.comp, item.prevCursorInputForLook);
                }
                _savedStarterInputs.Clear();

#if ENABLE_INPUT_SYSTEM
                for (int i = 0; i < _savedPlayerInputs.Count; ++i)
                {
                    var item = _savedPlayerInputs[i];
                    if (item.pi != null)
                    {
                        item.pi.enabled = item.prevEnabled;
                    }
                }
                _savedPlayerInputs.Clear();
#endif
                Cursor.lockState = _prevLockMode == CursorLockMode.None ? CursorLockMode.Locked : _prevLockMode;
                Cursor.visible = _prevCursorVisible;
                _isInputSuppressed = false;
            }
        }

        private void OnGUI()
        {
            if (!showHud)
            {
                return;
            }

            var s = HiTNeuralGIRendererFeature.ActiveSettings;
            GUILayout.BeginArea(new Rect(14, 14, 365, 560), "HiT-NeuralGI v2 (URP + TRT 10.13)", GUI.skin.window);

            GUILayout.Label(
                $"Unity FPS: {_smoothedFps:F1} ({1000.0f / Mathf.Max(_smoothedFps, 1f):F2} ms/frame)"
            );
            string reprojState = (s != null && s.enableReprojection) ? "ON" : "OFF";
            string syncState = (s != null && s.syncZeroLag) ? "Sync" : "Async";
            GUILayout.Label(
                $"GI: {HiTNeuralGIRendererFeature.LastUpdateHz:F1} Hz | {syncState} | Reproj: {reprojState}"
            );
            GUILayout.Label(
                $"TRT: {HiTNeuralGIRendererFeature.LastModeName} | {HiTNeuralGIRendererFeature.LastInferMs:F2} ms | k={HiTNeuralGIRendererFeature.LastExposureK:F3}"
            );

            if (s != null)
            {
                s.enabled = GUILayout.Toggle(s.enabled, "Enable Neural GI [F7]");
                s.syncZeroLag = GUILayout.Toggle(s.syncZeroLag, "Zero-Lag Sync Mode (0-frame lag) [F6]");
                s.enableReprojection = GUILayout.Toggle(s.enableReprojection, "Depth-Validated Reprojection");
                s.enableJBU = GUILayout.Toggle(s.enableJBU, "5x5 Normal/Depth JBU Upsample");
                s.enableAlbedoDetail = GUILayout.Toggle(s.enableAlbedoDetail, "Albedo Detail + SSAO Remodulate");
                s.enableTemporalAccum = GUILayout.Toggle(s.enableTemporalAccum, "Half-Res Temporal Accumulation");
                s.useTemporalDelta = GUILayout.Toggle(s.useTemporalDelta, "Experimental 2L Delta Cache (PBR)");

                GUILayout.Label($"Temporal Blend Alpha: {s.temporalAlpha:F2}");
                s.temporalAlpha = GUILayout.HorizontalSlider(s.temporalAlpha, 0.03f, 1.0f);

                GUILayout.Label($"SSAO Detail Strength: {s.ssaoStrength:F2}");
                s.ssaoStrength = GUILayout.HorizontalSlider(s.ssaoStrength, 0.0f, 1.0f);

                GUILayout.Label($"GI Intensity: {s.intensity:F2}");
                s.intensity = GUILayout.HorizontalSlider(s.intensity, 0.0f, 3.0f);

                GUILayout.Label($"Keyframe Interval: {s.keyframeInterval}");
                s.keyframeInterval = Mathf.RoundToInt(GUILayout.HorizontalSlider(s.keyframeInterval, 1.0f, 16.0f));

                GUILayout.Label("Style Preset:");
                s.styleMode = (HiTStyleMode)GUILayout.SelectionGrid((int)s.styleMode, _styleLabels, 2);

                GUILayout.Label("Debug View [F10]:");
                s.debugView = (HiTDebugView)GUILayout.SelectionGrid((int)s.debugView, _viewLabels, 2);

                if (s.debugView == HiTDebugView.SplitWipe)
                {
                    GUILayout.Label($"Split Wipe Position: {s.splitPosition:F2}");
                    s.splitPosition = GUILayout.HorizontalSlider(s.splitPosition, 0.0f, 1.0f);
                }
            }
            else
            {
                GUILayout.Label("Feature not attached yet. Run Tools -> HiT-NeuralGI -> Attach to Active URP Renderers.");
            }

            string mouseHint = hudInteractMode
                ? "[F9] Mouse Unlocked (HUD Active) — Press F9 to Resume Game"
                : "[F9] Unlock Mouse for HUD | [F8] Hide HUD";
            GUILayout.Label(mouseHint);
            GUILayout.EndArea();
        }
    }
}
