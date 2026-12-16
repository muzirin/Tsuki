// Native TensorRT 10.13.3.9 Runtime Plugin for Unity URP (HiT-NeuralGI v2)
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define HIT_GI_EXPORT __declspec(dllexport)
#else
#define HIT_GI_EXPORT
#endif

namespace {

class SilentTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR && msg) {
            std::fprintf(stderr, "[HiTNeuralGI TRT] %s\n", msg);
        }
    }
};

inline uint16_t FloatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = bits & 0x7FFFFFu;

    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x800000u) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    const uint32_t rounded = mant + 0x1000u;
    if ((rounded & 0x800000u) != 0u) {
        if (exp + 1 >= 31) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float HalfToFloat(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t       bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

class HiTNeuralGIRuntime {
public:
    static constexpr uint32_t WIDTH      = 256;
    static constexpr uint32_t HEIGHT     = 144;
    static constexpr uint32_t PREPARE_CH = 16;
    static constexpr uint32_t MODEL_CH   = 14;
    static constexpr uint32_t PLANE      = WIDTH * HEIGHT;

    explicit HiTNeuralGIRuntime(const std::filesystem::path& models_dir) {
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) {
            throw std::runtime_error("createInferRuntime failed");
        }

        LoadEngine(models_dir / "hit_v2_keyframe_144x256_fp16.plan", kf_engine, kf_context, true);
        LoadEngine(models_dir / "hit_v2_delta_144x256_fp16.plan", delta_pbr_engine, delta_pbr_context, false);
        LoadEngine(
            models_dir / "hit_v2_delta_144x256_fp16_cyber_neon.plan",
            delta_cyber_engine,
            delta_cyber_context,
            false
        );

        CheckCuda(cudaSetDevice(0), "cudaSetDevice");
        CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate");

        x_bytes         = TensorBytes(kf_engine.get(), "x");
        exp_k_bytes     = TensorBytes(kf_engine.get(), "log_exposure_k");
        ind_bytes       = TensorBytes(kf_engine.get(), "pred_indirect_log");
        u_grid_bytes    = TensorBytes(kf_engine.get(), "next_u_grid");
        age_map_bytes   = TensorBytes(kf_engine.get(), "next_age_map");
        slot_keys_bytes = TensorBytes(kf_engine.get(), "next_slot_keys");
        mv_bytes        = 2 * PLANE * sizeof(float);
        prev_nds_bytes  = 7 * PLANE * sizeof(uint16_t);

        if (x_bytes != MODEL_CH * PLANE * sizeof(uint16_t)) {
            throw std::runtime_error("Unexpected v2 x tensor byte size");
        }

        CheckCuda(cudaMalloc(&dev_x, x_bytes), "cudaMalloc x");
        CheckCuda(cudaMalloc(&dev_exp_k, exp_k_bytes), "cudaMalloc exp_k");
        CheckCuda(cudaMalloc(&dev_motion_uv, mv_bytes), "cudaMalloc motion_uv");
        CheckCuda(cudaMalloc(&dev_prev_nds, prev_nds_bytes), "cudaMalloc prev_nds");
        CheckCuda(cudaMemsetAsync(dev_x, 0, x_bytes, stream), "cudaMemset x");
        CheckCuda(cudaMemsetAsync(dev_exp_k, 0, exp_k_bytes, stream), "cudaMemset exp_k");
        CheckCuda(cudaMemsetAsync(dev_motion_uv, 0, mv_bytes, stream), "cudaMemset motion_uv");
        CheckCuda(cudaMemsetAsync(dev_prev_nds, 0, prev_nds_bytes, stream), "cudaMemset prev_nds");

        for (int i = 0; i < 2; ++i) {
            CheckCuda(cudaMalloc(&dev_u_grid[i], u_grid_bytes), "cudaMalloc u_grid");
            CheckCuda(cudaMalloc(&dev_indirect[i], ind_bytes), "cudaMalloc indirect");
            CheckCuda(cudaMalloc(&dev_age_map[i], age_map_bytes), "cudaMalloc age_map");
            CheckCuda(cudaMalloc(&dev_slot_keys[i], slot_keys_bytes), "cudaMalloc slot_keys");
            CheckCuda(cudaMemsetAsync(dev_u_grid[i], 0, u_grid_bytes, stream), "cudaMemset u_grid");
            CheckCuda(cudaMemsetAsync(dev_indirect[i], 0, ind_bytes, stream), "cudaMemset indirect");
            CheckCuda(cudaMemsetAsync(dev_age_map[i], 0, age_map_bytes, stream), "cudaMemset age_map");
            CheckCuda(cudaMemsetAsync(dev_slot_keys[i], 0, slot_keys_bytes, stream), "cudaMemset slot_keys");
        }

        host_x.resize(MODEL_CH * PLANE, FloatToHalf(0.0f));
        host_mv.resize(2 * PLANE, 0.0f);
        host_out_fp16.resize(3 * PLANE, 0);
        valid_depths.reserve(PLANE / 4 + 16);
        valid_luminances.reserve(PLANE / 4 + 16);

        BindKeyframeAddresses(0);
        if (!kf_context->enqueueV3(stream)) {
            throw std::runtime_error("Keyframe warmup enqueueV3 failed");
        }
        if (delta_pbr_context) {
            BindDeltaAddresses(delta_pbr_context.get(), 0, 1);
            if (!delta_pbr_context->enqueueV3(stream)) {
                throw std::runtime_error("Delta warmup enqueueV3 failed");
            }
        }
        if (delta_cyber_context) {
            BindDeltaAddresses(delta_cyber_context.get(), 0, 1);
            if (!delta_cyber_context->enqueueV3(stream)) {
                throw std::runtime_error("CyberNeon Delta warmup enqueueV3 failed");
            }
        }
        CheckCuda(cudaStreamSynchronize(stream), "warmup sync");
    }

    ~HiTNeuralGIRuntime() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        cudaFree(dev_x);
        cudaFree(dev_exp_k);
        cudaFree(dev_motion_uv);
        cudaFree(dev_prev_nds);
        for (int i = 0; i < 2; ++i) {
            cudaFree(dev_u_grid[i]);
            cudaFree(dev_indirect[i]);
            cudaFree(dev_age_map[i]);
            cudaFree(dev_slot_keys[i]);
        }
    }

    int Run(
        const float* raw_16ch_nchw,
        bool         use_delta,
        int          kf_interval,
        int          style_mode,
        int          output_flags,
        float*       out_rgba_f32,
        float*       out_stats_4f
    ) {
        std::lock_guard<std::mutex> lock(run_mutex);
        if (!raw_16ch_nchw || !out_rgba_f32) {
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();

        valid_depths.clear();
        valid_luminances.clear();

        for (uint32_t pixel = 0; pixel < PLANE; pixel += 4u) {
            const float depth = raw_16ch_nchw[6 * PLANE + pixel];
            if (depth > 0.0f) {
                valid_depths.push_back(depth);
                const float r = std::max(raw_16ch_nchw[7 * PLANE + pixel], 0.0f);
                const float g = std::max(raw_16ch_nchw[8 * PLANE + pixel], 0.0f);
                const float b = std::max(raw_16ch_nchw[9 * PLANE + pixel], 0.0f);
                valid_luminances.push_back(0.2126f * r + 0.7152f * g + 0.0722f * b);
            }
        }

        float median_depth = 1.0f;
        float depth_lo_raw = 0.5f;
        float depth_hi_raw = 2.0f;
        if (valid_depths.size() >= 8) {
            const size_t mid = valid_depths.size() / 2;
            std::nth_element(valid_depths.begin(), valid_depths.begin() + mid, valid_depths.end());
            median_depth = std::max(valid_depths[mid], 1e-6f);
            const size_t lo_i = static_cast<size_t>(0.01f * (valid_depths.size() - 1));
            const size_t hi_i = static_cast<size_t>(0.99f * (valid_depths.size() - 1));
            std::nth_element(valid_depths.begin(), valid_depths.begin() + lo_i, valid_depths.end());
            depth_lo_raw = std::max(valid_depths[lo_i], 1e-6f);
            std::nth_element(valid_depths.begin(), valid_depths.begin() + hi_i, valid_depths.end());
            depth_hi_raw = std::max(valid_depths[hi_i], depth_lo_raw + 1e-6f);
        } else {
            depth_lo_raw = std::max(0.5f * median_depth, 1e-6f);
            depth_hi_raw = std::max(2.0f * median_depth, depth_lo_raw + 1e-6f);
        }

        float k_raw = 1.0f;
        if (!valid_luminances.empty()) {
            const size_t p99_i = static_cast<size_t>(0.99f * (valid_luminances.size() - 1));
            std::nth_element(valid_luminances.begin(), valid_luminances.begin() + p99_i, valid_luminances.end());
            const float p99 = std::max(valid_luminances[p99_i], 0.0f);
            double sum_clipped = 0.0;
            for (float l : valid_luminances) {
                sum_clipped += static_cast<double>(std::min(l, p99));
            }
            const float l_ref = static_cast<float>(sum_clipped / static_cast<double>(valid_luminances.size()));
            k_raw = std::clamp(0.18f / (l_ref + 1e-3f), 0.1f, 10.0f);
        }

        nvinfer1::IExecutionContext* delta_ctx =
            (style_mode == 1 && delta_cyber_context) ? delta_cyber_context.get() : delta_pbr_context.get();

        const bool scene_cut =
            cache_valid && (std::abs(std::log(std::max(k_raw, 1e-4f) / std::max(smoothed_k, 1e-4f))) > 1.5f);
        const bool style_changed = (style_mode != last_style_mode);
        const int  interval      = std::max(1, kf_interval);
        const bool run_keyframe  = (!use_delta) || (delta_ctx == nullptr) || (!cache_valid) ||
                                   style_changed || scene_cut || (interval <= 1) ||
                                   (delta_streak >= (interval - 1));

        if (!cache_valid || scene_cut) {
            smoothed_k        = k_raw;
            smoothed_depth_lo = depth_lo_raw;
            smoothed_depth_hi = depth_hi_raw;
            depth_stats_valid = true;
        } else {
            smoothed_k = std::exp(
                0.90f * std::log(std::max(smoothed_k, 1e-4f)) +
                0.10f * std::log(std::max(k_raw, 1e-4f))
            );
            if (!depth_stats_valid) {
                smoothed_depth_lo = depth_lo_raw;
                smoothed_depth_hi = depth_hi_raw;
                depth_stats_valid = true;
            } else {
                smoothed_depth_lo = 0.85f * smoothed_depth_lo + 0.15f * depth_lo_raw;
                smoothed_depth_hi = std::max(0.85f * smoothed_depth_hi + 0.15f * depth_hi_raw, smoothed_depth_lo + 1e-6f);
            }
        }

        if (run_keyframe) {
            delta_streak = 0;
        } else {
            ++delta_streak;
        }
        last_style_mode    = style_mode;
        const float k_used   = smoothed_k;
        const float depth_lo = smoothed_depth_lo;
        const float depth_hi = smoothed_depth_hi;

        const float inv_lo    = 1.0f / depth_lo;
        const float inv_hi    = 1.0f / depth_hi;
        const float inv_range = std::max(inv_lo - inv_hi, 1e-6f);

        for (uint32_t pixel = 0; pixel < PLANE; ++pixel) {
            const float depth     = raw_16ch_nchw[6 * PLANE + pixel];
            float       disparity = 0.0f;
            if (depth > 0.0f) {
                const float clamped = std::clamp(depth, depth_lo, depth_hi);
                const float inv_z   = 1.0f / clamped;
                disparity           = std::clamp(((inv_z - inv_hi) / inv_range) * 2.0f - 1.0f, -1.0f, 1.0f);
            }

            for (uint32_t c = 0; c < 6; ++c) {
                host_x[c * PLANE + pixel] = FloatToHalf(raw_16ch_nchw[c * PLANE + pixel]);
            }
            host_x[6 * PLANE + pixel]  = FloatToHalf(disparity);
            host_x[7 * PLANE + pixel]  = FloatToHalf(std::log1p(k_used * std::max(raw_16ch_nchw[7 * PLANE + pixel], 0.0f)) / 4.0f);
            host_x[8 * PLANE + pixel]  = FloatToHalf(std::log1p(k_used * std::max(raw_16ch_nchw[8 * PLANE + pixel], 0.0f)) / 4.0f);
            host_x[9 * PLANE + pixel]  = FloatToHalf(std::log1p(k_used * std::max(raw_16ch_nchw[9 * PLANE + pixel], 0.0f)) / 4.0f);
            host_x[10 * PLANE + pixel] = FloatToHalf(std::clamp(raw_16ch_nchw[10 * PLANE + pixel], 0.0f, 1.0f));
            host_x[11 * PLANE + pixel] = FloatToHalf(std::log1p(k_used * std::max(raw_16ch_nchw[11 * PLANE + pixel], 0.0f)) / 4.0f);
            host_x[12 * PLANE + pixel] = FloatToHalf(std::log1p(k_used * std::max(raw_16ch_nchw[12 * PLANE + pixel], 0.0f)) / 4.0f);
            host_x[13 * PLANE + pixel] = FloatToHalf(std::log1p(k_used * std::max(raw_16ch_nchw[13 * PLANE + pixel], 0.0f)) / 4.0f);

            host_mv[pixel]         = raw_16ch_nchw[14 * PLANE + pixel];
            host_mv[PLANE + pixel] = raw_16ch_nchw[15 * PLANE + pixel];
        }

        const uint16_t log_k_h = FloatToHalf(std::log(std::max(k_used, 1e-3f)));
        CheckCuda(cudaMemcpyAsync(dev_x, host_x.data(), x_bytes, cudaMemcpyHostToDevice, stream), "H2D x");
        CheckCuda(cudaMemcpyAsync(dev_exp_k, &log_k_h, sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "H2D exp_k");

        const int prev_idx = cache_idx;
        const int curr_idx = run_keyframe ? prev_idx : (prev_idx ^ 1);

        if (run_keyframe) {
            BindKeyframeAddresses(curr_idx);
            if (!kf_context->enqueueV3(stream)) {
                return 0;
            }
        } else {
            CheckCuda(cudaMemcpyAsync(dev_motion_uv, host_mv.data(), mv_bytes, cudaMemcpyHostToDevice, stream), "H2D mv");
            BindDeltaAddresses(delta_ctx, prev_idx, curr_idx);
            if (!delta_ctx->enqueueV3(stream)) {
                return 0;
            }
        }

        const uint8_t* x_bytes_ptr = static_cast<const uint8_t*>(dev_x);
        CheckCuda(
            cudaMemcpyAsync(
                dev_prev_nds,
                x_bytes_ptr + 3 * PLANE * sizeof(uint16_t),
                prev_nds_bytes,
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "D2D prev_nds"
        );
        CheckCuda(
            cudaMemcpyAsync(host_out_fp16.data(), dev_indirect[curr_idx], ind_bytes, cudaMemcpyDeviceToHost, stream),
            "D2H indirect"
        );
        CheckCuda(cudaStreamSynchronize(stream), "run sync");

        cache_idx   = curr_idx;
        cache_valid = true;

        const bool flip_y_output     = (output_flags & 1) != 0;
        const bool demodulate_albedo = (output_flags & 2) != 0;

        uint32_t invalid_count = 0;
        for (uint32_t y = 0; y < HEIGHT; ++y) {
            const uint32_t dst_y = flip_y_output ? (HEIGHT - 1u - y) : y;
            for (uint32_t x_col = 0; x_col < WIDTH; ++x_col) {
                const uint32_t src_pix   = y * WIDTH + x_col;
                const uint32_t dst_pix   = dst_y * WIDTH + x_col;
                const float    src_depth = std::max(raw_16ch_nchw[6 * PLANE + src_pix], 0.0f);

                float albedo_rgb[3] = {1.0f, 1.0f, 1.0f};
                bool  apply_demod   = false;
                if (demodulate_albedo && src_depth > 0.0f) {
                    albedo_rgb[0] = std::clamp(raw_16ch_nchw[0 * PLANE + src_pix] * 0.5f + 0.5f, 0.0f, 1.0f);
                    albedo_rgb[1] = std::clamp(raw_16ch_nchw[1 * PLANE + src_pix] * 0.5f + 0.5f, 0.0f, 1.0f);
                    albedo_rgb[2] = std::clamp(raw_16ch_nchw[2 * PLANE + src_pix] * 0.5f + 0.5f, 0.0f, 1.0f);
                    const float max_a = std::max({albedo_rgb[0], albedo_rgb[1], albedo_rgb[2]});
                    apply_demod       = (max_a > 0.01f);
                }

                for (uint32_t c = 0; c < 3; ++c) {
                    const float log_v = HalfToFloat(host_out_fp16[c * PLANE + src_pix]);
                    float       val   = 0.0f;
                    if (!std::isfinite(log_v) || log_v < 0.0f) {
                        ++invalid_count;
                    } else if (log_v > 0.0f && src_depth > 0.0f) {
                        val = std::expm1(std::min(4.0f * log_v, 11.0f)) / k_used;
                        if (!std::isfinite(val)) {
                            val = 0.0f;
                            ++invalid_count;
                        } else if (apply_demod) {
                            val = std::clamp(val / std::max(albedo_rgb[c], 0.08f), 0.0f, 35.0f);
                        } else {
                            val = std::clamp(val, 0.0f, 25.0f);
                        }
                    }
                    out_rgba_f32[4 * dst_pix + c] = val;
                }
                out_rgba_f32[4 * dst_pix + 3] = src_depth;
            }
        }

        if (out_stats_4f) {
            const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out_stats_4f[0] = ms;
            out_stats_4f[1] = run_keyframe ? 0.0f : 1.0f;
            out_stats_4f[2] = k_used;
            out_stats_4f[3] = static_cast<float>(invalid_count);
        }
        return 1;
    }

private:
    static void CheckCuda(cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    static size_t DataTypeSize(nvinfer1::DataType dt) {
        switch (dt) {
            case nvinfer1::DataType::kHALF: return 2;
            case nvinfer1::DataType::kFLOAT: return 4;
            case nvinfer1::DataType::kINT32: return 4;
            case nvinfer1::DataType::kINT64: return 8;
            default: return 4;
        }
    }

    static size_t TensorBytes(const nvinfer1::ICudaEngine* eng, const char* name) {
        const auto dims  = eng->getTensorShape(name);
        size_t     elems = 1;
        for (int i = 0; i < dims.nbDims; ++i) {
            elems *= static_cast<size_t>(std::max<int64_t>(dims.d[i], 1));
        }
        return elems * DataTypeSize(eng->getTensorDataType(name));
    }

    void LoadEngine(
        const std::filesystem::path&                  path,
        std::unique_ptr<nvinfer1::ICudaEngine>&       out_eng,
        std::unique_ptr<nvinfer1::IExecutionContext>& out_ctx,
        bool                                          required
    ) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            if (required) {
                throw std::runtime_error("Plan not found: " + path.string());
            }
            return;
        }
        const auto sz = f.tellg();
        f.seekg(0, std::ios::beg);
        std::vector<char> buf(static_cast<size_t>(sz));
        if (!f.read(buf.data(), sz)) {
            throw std::runtime_error("Failed reading plan: " + path.string());
        }
        out_eng.reset(runtime->deserializeCudaEngine(buf.data(), buf.size()));
        if (!out_eng) {
            throw std::runtime_error("deserializeCudaEngine failed: " + path.string());
        }
        out_ctx.reset(out_eng->createExecutionContext());
        if (!out_ctx) {
            throw std::runtime_error("createExecutionContext failed: " + path.string());
        }
    }

    void BindKeyframeAddresses(int dst_idx) {
        kf_context->setTensorAddress("x", dev_x);
        kf_context->setTensorAddress("log_exposure_k", dev_exp_k);
        kf_context->setTensorAddress("pred_indirect_log", dev_indirect[dst_idx]);
        kf_context->setTensorAddress("next_u_grid", dev_u_grid[dst_idx]);
        kf_context->setTensorAddress("next_age_map", dev_age_map[dst_idx]);
        kf_context->setTensorAddress("next_slot_keys", dev_slot_keys[dst_idx]);
    }

    void BindDeltaAddresses(nvinfer1::IExecutionContext* ctx, int src_idx, int dst_idx) {
        auto* nds_bytes = static_cast<uint8_t*>(dev_prev_nds);
        ctx->setTensorAddress("x", dev_x);
        ctx->setTensorAddress("prev_u_grid", dev_u_grid[src_idx]);
        ctx->setTensorAddress("prev_indirect_log", dev_indirect[src_idx]);
        ctx->setTensorAddress("prev_normal", nds_bytes);
        ctx->setTensorAddress("prev_disp", nds_bytes + 3 * PLANE * sizeof(uint16_t));
        ctx->setTensorAddress("prev_direct", nds_bytes + 4 * PLANE * sizeof(uint16_t));
        ctx->setTensorAddress("prev_slot_keys", dev_slot_keys[src_idx]);
        ctx->setTensorAddress("age_map", dev_age_map[src_idx]);
        ctx->setTensorAddress("motion_uv", dev_motion_uv);
        ctx->setTensorAddress("log_exposure_k", dev_exp_k);
        ctx->setTensorAddress("pred_indirect_log", dev_indirect[dst_idx]);
        ctx->setTensorAddress("next_u_grid", dev_u_grid[dst_idx]);
        ctx->setTensorAddress("next_age_map", dev_age_map[dst_idx]);
        ctx->setTensorAddress("next_slot_keys", dev_slot_keys[dst_idx]);
    }

    SilentTrtLogger                              logger;
    std::mutex                                   run_mutex;
    std::unique_ptr<nvinfer1::IRuntime>          runtime;
    std::unique_ptr<nvinfer1::ICudaEngine>       kf_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> kf_context;
    std::unique_ptr<nvinfer1::ICudaEngine>       delta_pbr_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> delta_pbr_context;
    std::unique_ptr<nvinfer1::ICudaEngine>       delta_cyber_engine;
    std::unique_ptr<nvinfer1::IExecutionContext> delta_cyber_context;

    cudaStream_t stream{nullptr};
    void*        dev_x{nullptr};
    void*        dev_exp_k{nullptr};
    void*        dev_motion_uv{nullptr};
    void*        dev_prev_nds{nullptr};
    void*        dev_u_grid[2]{nullptr, nullptr};
    void*        dev_indirect[2]{nullptr, nullptr};
    void*        dev_age_map[2]{nullptr, nullptr};
    void*        dev_slot_keys[2]{nullptr, nullptr};

    size_t x_bytes{0};
    size_t exp_k_bytes{0};
    size_t ind_bytes{0};
    size_t u_grid_bytes{0};
    size_t age_map_bytes{0};
    size_t slot_keys_bytes{0};
    size_t mv_bytes{0};
    size_t prev_nds_bytes{0};

    std::vector<uint16_t> host_x;
    std::vector<float>    host_mv;
    std::vector<uint16_t> host_out_fp16;
    std::vector<float>    valid_depths;
    std::vector<float>    valid_luminances;

    int   cache_idx{0};
    bool  cache_valid{false};
    int   delta_streak{0};
    int   last_style_mode{0};
    float smoothed_k{1.0f};
    float smoothed_depth_lo{0.5f};
    float smoothed_depth_hi{2.0f};
    bool  depth_stats_valid{false};
};

} // namespace

extern "C" {

HIT_GI_EXPORT void* HitGI_Create(const char* models_dir_utf8, char* err_buf, int err_buf_len) {
    try {
        std::filesystem::path p = std::filesystem::u8path(models_dir_utf8 ? models_dir_utf8 : "");
        return new HiTNeuralGIRuntime(p);
    } catch (const std::exception& ex) {
        if (err_buf && err_buf_len > 0) {
            std::snprintf(err_buf, static_cast<size_t>(err_buf_len), "%s", ex.what());
        }
        return nullptr;
    } catch (...) {
        if (err_buf && err_buf_len > 0) {
            std::snprintf(err_buf, static_cast<size_t>(err_buf_len), "Unknown C++ exception");
        }
        return nullptr;
    }
}

HIT_GI_EXPORT void HitGI_Destroy(void* handle) {
    delete static_cast<HiTNeuralGIRuntime*>(handle);
}

HIT_GI_EXPORT int HitGI_Run(
    void*        handle,
    const float* raw_16ch_nchw,
    int          use_delta,
    int          kf_interval,
    int          style_mode,
    int          output_flags,
    float*       out_rgba_f32,
    float*       out_stats_4f
) {
    if (!handle) {
        return 0;
    }
    try {
        return static_cast<HiTNeuralGIRuntime*>(handle)->Run(
            raw_16ch_nchw,
            use_delta != 0,
            kf_interval,
            style_mode,
            output_flags,
            out_rgba_f32,
            out_stats_4f
        );
    } catch (...) {
        return 0;
    }
}

} // extern "C"
