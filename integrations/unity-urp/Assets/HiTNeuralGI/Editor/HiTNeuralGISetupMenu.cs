#if UNITY_EDITOR
using System.Collections.Generic;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering.Universal;

namespace HiTNeuralGI.Editor
{
    public static class HiTNeuralGISetupMenu
    {
        private const string PreparePath = "Assets/HiTNeuralGI/Shaders/NeuralGIPrepare.compute";
        private const string CompositePath = "Assets/HiTNeuralGI/Shaders/NeuralGICompositeJBU.shader";

        private static readonly string[] RendererPaths =
        {
            "Assets/Settings/PC/PC_High_Renderer.asset",
            "Assets/Settings/PC/PC_Low_Renderer.asset",
        };

        private static readonly string[] ScreenRendererPaths =
        {
            "Assets/Settings/PC/PC_High_ScreenRenderer.asset",
            "Assets/Settings/PC/PC_Low_ScreenRenderer.asset",
        };

        [MenuItem("Tools/HiT-NeuralGI/Attach to Active URP Renderers", false, 10)]
        public static void AttachToRenderers()
        {
            ComputeShader prepCs = AssetDatabase.LoadAssetAtPath<ComputeShader>(PreparePath);
            Shader compShader = AssetDatabase.LoadAssetAtPath<Shader>(CompositePath);
            if (prepCs == null || compShader == null)
            {
                Debug.LogError("[HiT-NeuralGI] Missing shaders under Assets/HiTNeuralGI/Shaders/");
                return;
            }

            int detached = 0;
            foreach (string screenPath in ScreenRendererPaths)
            {
                var rendererData = AssetDatabase.LoadAssetAtPath<ScriptableRendererData>(screenPath);
                if (rendererData == null)
                {
                    continue;
                }
                var so = new SerializedObject(rendererData);
                SerializedProperty prop = so.FindProperty("m_RendererFeatures");
                bool changed = false;
                for (int i = prop.arraySize - 1; i >= 0; --i)
                {
                    var obj = prop.GetArrayElementAtIndex(i).objectReferenceValue;
                    if (obj is HiTNeuralGIRendererFeature feat)
                    {
                        prop.DeleteArrayElementAtIndex(i);
                        AssetDatabase.RemoveObjectFromAsset(feat);
                        Object.DestroyImmediate(feat, true);
                        changed = true;
                        detached++;
                    }
                }
                if (changed)
                {
                    so.ApplyModifiedProperties();
                    EditorUtility.SetDirty(rendererData);
                    rendererData.SetDirty();
                }
            }

            int updated = 0;
            foreach (string path in RendererPaths)
            {
                var rendererData = AssetDatabase.LoadAssetAtPath<ScriptableRendererData>(path);
                if (rendererData == null)
                {
                    continue;
                }

                HiTNeuralGIRendererFeature existing = null;
                foreach (var feat in rendererData.rendererFeatures)
                {
                    if (feat is HiTNeuralGIRendererFeature f)
                    {
                        existing = f;
                        break;
                    }
                }

                if (existing == null)
                {
                    existing = ScriptableObject.CreateInstance<HiTNeuralGIRendererFeature>();
                    existing.name = "HiTNeuralGIRendererFeature";
                    AssetDatabase.AddObjectToAsset(existing, rendererData);

                    var so = new SerializedObject(rendererData);
                    SerializedProperty prop = so.FindProperty("m_RendererFeatures");
                    prop.arraySize++;
                    prop.GetArrayElementAtIndex(prop.arraySize - 1).objectReferenceValue = existing;
                    so.ApplyModifiedProperties();
                }

                existing.settings.prepareCompute = prepCs;
                existing.settings.compositeShader = compShader;
                existing.settings.settingsVersion = 3;
                existing.settings.useTemporalDelta = false;
                existing.settings.enableReprojection = true;
                existing.settings.enableAlbedoDetail = true;
                existing.settings.enableTemporalAccum = true;
                existing.settings.temporalAlpha = 0.14f;
                existing.settings.ssaoStrength = 0.85f;
                existing.settings.crossfadeSeconds = 0.0f;
                existing.settings.keyframeInterval = 8;
                existing.settings.syncZeroLag = false;
                EditorUtility.SetDirty(existing);
                EditorUtility.SetDirty(rendererData);
                rendererData.SetDirty();
                updated++;
            }

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();
            Debug.Log($"[HiT-NeuralGI] Attached/updated {updated} primary URP renderers (detached {detached} offscreen screen renderers).");
        }

        [MenuItem("Tools/HiT-NeuralGI/Add Live HUD Overlay to Scene", false, 20)]
        public static void AddHudToScene()
        {
            var existing = Object.FindObjectOfType<HiTNeuralGIHudOverlay>();
            if (existing != null)
            {
                Selection.activeGameObject = existing.gameObject;
                Debug.Log("[HiT-NeuralGI] HUD overlay already exists in active scene.");
                return;
            }

            var go = new GameObject("HiTNeuralGI_HUD");
            go.AddComponent<HiTNeuralGIHudOverlay>();
            EditorSceneManager.MarkSceneDirty(go.scene);
            Selection.activeGameObject = go;
            Debug.Log("[HiT-NeuralGI] Added HiTNeuralGI_HUD (press F8 in Play mode to toggle).");
        }
    }
}
#endif
