Shader "Hidden/HiTNeuralGI/CompositeJBU"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" }
        ZWrite Off
        ZTest Always
        Cull Off

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        #include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareDepthTexture.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareNormalsTexture.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/AmbientOcclusion.hlsl"

        float2 ScreenToTexture2DUV(float2 screenUV)
        {
        #if UNITY_UV_STARTS_AT_TOP
            return float2(screenUV.x, 1.0 - screenUV.y);
        #else
            return screenUV;
        #endif
        }

        float3 ReconstructWorldPos(float2 uv, float rawDepth, float4x4 invVP)
        {
        #if UNITY_UV_STARTS_AT_TOP
            float2 currNDC = float2(uv.x, 1.0 - uv.y);
        #else
            float2 currNDC = uv;
        #endif
            return ComputeWorldSpacePosition(currNDC, rawDepth, invVP);
        }

        float2 ProjectWorldToScreenUV(float3 worldPos, float4x4 vp, out bool valid)
        {
            float4 clipPos = mul(vp, float4(worldPos, 1.0));
            if (clipPos.w <= 1e-5)
            {
                valid = false;
                return float2(-1.0, -1.0);
            }
        #if UNITY_UV_STARTS_AT_TOP
            clipPos.y = -clipPos.y;
        #endif
            float2 ndc = (clipPos.xy / clipPos.w) * 0.5 + 0.5;
        #if UNITY_UV_STARTS_AT_TOP
            float2 screenUV = float2(ndc.x, 1.0 - ndc.y);
        #else
            float2 screenUV = ndc;
        #endif
            valid = (screenUV.x >= 0.0 && screenUV.x <= 1.0 && screenUV.y >= 0.0 && screenUV.y <= 1.0);
            return screenUV;
        }
        ENDHLSL

        // Pass 0: Half-Res Depth-Validated JBU + 1-Frame Temporal Accumulation w/ Variance Clipping
        Pass
        {
            Name "HiTNeuralGITemporalResolve"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragResolve
            #pragma multi_compile _ _GBUFFER_NORMALS_OCT

            TEXTURE2D(_HiTNeuralGITex);
            SAMPLER(sampler_HiTNeuralGITex);
            TEXTURE2D(_HiTGIHistoryTex);
            SAMPLER(sampler_HiTGIHistoryTex);

            float4   _HiTGIRes;         // (256, 144, 1/256, 1/144)
            float4x4 _HiTCurrInvVP;
            float4x4 _HiTGISourceVP;
            float4x4 _HiTGISourceView;
            float4x4 _HiTPrevFrameVP;
            float4x4 _HiTPrevFrameView;
            float4   _HiTResolveParams; // x = enableReproj, y = temporalAlpha, z = hasHistory, w = enableJBU

            half4 FragResolve(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                float2 uv = input.texcoord;

                float rawDepth = SampleSceneDepth(uv);
            #if UNITY_REVERSED_Z
                bool isFG = (rawDepth > 1e-5);
            #else
                bool isFG = (rawDepth < 1.0 - 1e-5);
            #endif
                if (!isFG)
                {
                    return half4(0.0, 0.0, 0.0, 0.0);
                }

                float zC = LinearEyeDepth(rawDepth, _ZBufferParams);
                float3 nC = SampleSceneNormals(uv);
                float lenC = dot(nC, nC);
                nC = (lenC > 1e-6) ? (nC * rsqrt(lenC)) : float3(0.0, 1.0, 0.0);

                float3 worldPos = ReconstructWorldPos(uv, rawDepth, _HiTCurrInvVP);

                float2 srcUV = uv;
                float zSrcExpected = zC;
                if (_HiTResolveParams.x > 0.5)
                {
                    bool validSrc;
                    float2 projUV = ProjectWorldToScreenUV(worldPos, _HiTGISourceVP, validSrc);
                    if (projUV.x > -0.5)
                    {
                        srcUV = projUV;
                    }
                    zSrcExpected = max(-mul(_HiTGISourceView, float4(worldPos, 1.0)).z, 1e-3);
                }

                float2 giRes = max(_HiTGIRes.xy, float2(1.0, 1.0));
                float2 invGiRes = 1.0 / giRes;
                float2 centerOffset = srcUV - uv;
                bool useJBU = (_HiTResolveParams.w > 0.5);

                float2 pixF = uv * giRes - 0.5;
                float2 basePix = floor(pixF);

                float3 sumGI = 0.0;
                float  sumW  = 0.0;
                float3 m1    = 0.0;
                float3 m2    = 0.0;
                float  varW  = 0.0;

                [unroll]
                for (int dy = -2; dy <= 2; ++dy)
                {
                    [unroll]
                    for (int dx = -2; dx <= 2; ++dx)
                    {
                        float2 tapPix = basePix + float2((float)dx, (float)dy);
                        float2 tapScreenUV = clamp((tapPix + 0.5) * invGiRes, 0.5 * invGiRes, 1.0 - 0.5 * invGiRes);

                        float2 giSampleUV = clamp(tapScreenUV + centerOffset, 0.5 * invGiRes, 1.0 - 0.5 * invGiRes);
                        float4 tapSample = SAMPLE_TEXTURE2D_LOD(
                            _HiTNeuralGITex,
                            sampler_HiTNeuralGITex,
                            ScreenToTexture2DUV(giSampleUV),
                            0
                        );
                        if (tapSample.a <= 1e-4)
                        {
                            continue;
                        }

                        float w = 1.0;
                        float2 diffXY = pixF - tapPix;
                        float wSp = exp(-0.5 * dot(diffXY, diffXY));

                        float reprojRel = abs(tapSample.a - zSrcExpected) / max(zSrcExpected, 0.1);
                        float wReprojDepth = exp(-0.5 * (reprojRel * reprojRel) / (0.10 * 0.10));
                        w = wSp * wReprojDepth;

                        if (useJBU)
                        {
                            float dT = SampleSceneDepth(tapScreenUV);
                        #if UNITY_REVERSED_Z
                            if (dT <= 1e-5) continue;
                        #else
                            if (dT >= 1.0 - 1e-5) continue;
                        #endif
                            float3 nT = SampleSceneNormals(tapScreenUV);
                            float lenT = dot(nT, nT);
                            nT = (lenT > 1e-6) ? (nT * rsqrt(lenT)) : float3(0.0, 1.0, 0.0);
                            float zT = LinearEyeDepth(dT, _ZBufferParams);

                            float nDist = 1.0 - max(dot(nC, nT), 0.0);
                            float wN = exp(-0.5 * (nDist * nDist) / (0.25 * 0.25));

                            float zRel = abs(zC - zT) / max(zC, 1e-3);
                            float wD = exp(-0.5 * (zRel * zRel) / (0.05 * 0.05));

                            w *= wN * wD;
                        }

                        sumGI += w * tapSample.rgb;
                        sumW  += w;

                        if (abs(dx) <= 1 && abs(dy) <= 1)
                        {
                            m1   += w * tapSample.rgb;
                            m2   += w * (tapSample.rgb * tapSample.rgb);
                            varW += w;
                        }
                    }
                }

                float3 currIrr;
                if (sumW > 1e-6)
                {
                    currIrr = sumGI / sumW;
                }
                else
                {
                    float2 fallbackUV = clamp(srcUV, 0.5 * invGiRes, 1.0 - 0.5 * invGiRes);
                    currIrr = SAMPLE_TEXTURE2D_LOD(
                        _HiTNeuralGITex,
                        sampler_HiTNeuralGITex,
                        ScreenToTexture2DUV(fallbackUV),
                        0
                    ).rgb;
                }

                float3 outIrr = currIrr;
                if (_HiTResolveParams.z > 0.5 && _HiTResolveParams.y < 0.999)
                {
                    bool validPrev;
                    float2 prevUV = ProjectWorldToScreenUV(worldPos, _HiTPrevFrameVP, validPrev);
                    if (validPrev)
                    {
                        float zPrevExpected = max(-mul(_HiTPrevFrameView, float4(worldPos, 1.0)).z, 1e-3);
                        float4 hist = SAMPLE_TEXTURE2D_LOD(_HiTGIHistoryTex, sampler_HiTGIHistoryTex, prevUV, 0);
                        if (hist.a > 1e-4 && abs(hist.a - zPrevExpected) / max(zPrevExpected, 0.1) < 0.08)
                        {
                            float3 clippedHist = hist.rgb;
                            if (varW > 1e-6)
                            {
                                float3 mu = m1 / varW;
                                float3 sigma = sqrt(max((m2 / varW) - (mu * mu), 0.0)) + 1e-4;
                                float3 boxMin = max(mu - 1.5 * sigma, 0.0);
                                float3 boxMax = mu + 1.5 * sigma;
                                clippedHist = clamp(hist.rgb, boxMin, boxMax);
                            }
                            outIrr = lerp(clippedHist, currIrr, saturate(_HiTResolveParams.y));
                        }
                    }
                }

                return half4(max(outIrr, 0.0), zC);
            }
            ENDHLSL
        }

        // Pass 1: Full-Res Depth Bilateral Upsample + Half-Res Albedo Re-Modulation + Full-Res URP SSAO
        Pass
        {
            Name "HiTNeuralGIFinalComposite"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragComposite
            #pragma multi_compile _ _SCREEN_SPACE_OCCLUSION

            TEXTURE2D(_HiTResolvedGITex);
            SAMPLER(sampler_HiTResolvedGITex);
            TEXTURE2D(_HiTHiAlbedoTex);
            SAMPLER(sampler_HiTHiAlbedoTex);

            float4 _HiTHalfRes;      // (halfW, halfH, 1/halfW, 1/halfH)
            float4 _HiTGIParams;     // x = intensity, y = enableAlbedoDetail, z = giValid, w = debugView
            float4 _HiTDetailParams; // x = ssaoStrength, y = splitPos

            float3 UpsampleResolvedGI(float2 uv, float zC)
            {
                float2 halfRes = max(_HiTHalfRes.xy, float2(1.0, 1.0));
                float2 invHalf = 1.0 / halfRes;
                float2 f = uv * halfRes - 0.5;
                float2 f0 = floor(f);
                float2 wFrac = saturate(f - f0);

                float3 sumIrr = 0.0;
                float  sumW   = 0.0;

                [unroll]
                for (int dy = 0; dy <= 1; ++dy)
                {
                    [unroll]
                    for (int dx = 0; dx <= 1; ++dx)
                    {
                        float2 tapUV = clamp((f0 + float2((float)dx, (float)dy) + 0.5) * invHalf, 0.5 * invHalf, 1.0 - 0.5 * invHalf);
                        float4 tap = SAMPLE_TEXTURE2D_LOD(_HiTResolvedGITex, sampler_HiTResolvedGITex, tapUV, 0);
                        if (tap.a <= 1e-4)
                        {
                            continue;
                        }
                        float wBil = ((dx == 0) ? (1.0 - wFrac.x) : wFrac.x) * ((dy == 0) ? (1.0 - wFrac.y) : wFrac.y);
                        float zRel = abs(zC - tap.a) / max(zC, 1e-3);
                        float wD = exp(-0.5 * (zRel * zRel) / (0.06 * 0.06));
                        float w = max(wBil, 1e-4) * wD;
                        sumIrr += w * tap.rgb;
                        sumW += w;
                    }
                }

                if (sumW > 1e-6)
                {
                    return sumIrr / sumW;
                }
                return SAMPLE_TEXTURE2D_LOD(_HiTResolvedGITex, sampler_HiTResolvedGITex, uv, 0).rgb;
            }

            half4 FragComposite(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                float2 uv = input.texcoord;

                float4 colorSample = SAMPLE_TEXTURE2D_X(_BlitTexture, sampler_LinearClamp, uv);
                float3 direct = max(colorSample.rgb, 0.0);

                if (_HiTGIParams.z < 0.5)
                {
                    return half4(direct, colorSample.a);
                }

                float rawDepth = SampleSceneDepth(uv);
            #if UNITY_REVERSED_Z
                bool isFG = (rawDepth > 1e-5);
            #else
                bool isFG = (rawDepth < 1.0 - 1e-5);
            #endif

                float3 indirect = 0.0;
                if (isFG)
                {
                    float zC = LinearEyeDepth(rawDepth, _ZBufferParams);
                    indirect = UpsampleResolvedGI(uv, zC);

                    if (_HiTGIParams.y > 0.5)
                    {
                        float3 alb = saturate(SAMPLE_TEXTURE2D_LOD(_HiTHiAlbedoTex, sampler_HiTHiAlbedoTex, uv, 0).rgb);
                        float maxA = max(alb.r, max(alb.g, alb.b));
                        if (maxA > 0.01)
                        {
                            indirect *= max(alb, 0.08);
                        }
                    }

                    float ssao = (float)GetScreenSpaceAmbientOcclusion(uv).indirectAmbientOcclusion;
                    indirect *= lerp(1.0, ssao, saturate(_HiTDetailParams.x));
                }

                indirect = max(indirect, 0.0) * _HiTGIParams.x;
                int mode = (int)(_HiTGIParams.w + 0.5);

                float3 outRGB = direct + indirect;
                if (mode == 1)
                {
                    outRGB = indirect;
                }
                else if (mode == 2)
                {
                    outRGB = direct;
                }
                else if (mode == 3)
                {
                    float splitLine = abs(uv.x - _HiTDetailParams.y);
                    if (splitLine < 0.0025)
                    {
                        outRGB = float3(1.0, 0.85, 0.25);
                    }
                    else
                    {
                        outRGB = (uv.x < _HiTDetailParams.y) ? direct : (direct + indirect);
                    }
                }

                return half4(max(outRGB, 0.0), colorSample.a);
            }
            ENDHLSL
        }
    }
}
