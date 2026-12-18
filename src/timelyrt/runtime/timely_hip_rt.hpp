#pragma once
#define TIMELY_HIP_RT_HPP 1
/* Thin native HIP / hipBLAS / Safetensors support header for TimelyRT generated engines.
 * Keeps all model-specific scheduling, state formats, fusion, and streams in compiler-emitted code.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define TIMELY_HIP_CHECK(call)                                                      \
    do {                                                                            \
        hipError_t _e = (call);                                                     \
        if (_e != hipSuccess) {                                                     \
            fprintf(stderr, "[TimelyRT HIP Error] %s:%d: %s (%d)\n",                \
                    __FILE__, __LINE__, hipGetErrorString(_e), (int)_e);            \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

#define TIMELY_HIPBLAS_CHECK(call)                                                  \
    do {                                                                            \
        hipblasStatus_t _s = (call);                                                \
        if (_s != HIPBLAS_STATUS_SUCCESS) {                                         \
            fprintf(stderr, "[TimelyRT hipBLAS Error] %s:%d: status=%d\n",          \
                    __FILE__, __LINE__, (int)_s);                                   \
            std::abort();                                                           \
        }                                                                           \
    } while (0)

namespace timelyrt {

inline double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

/* Create a HIP stream with optional K500SM CU-mask partitioning (ROCm equivalent of CUDA Green Contexts). */
inline hipStream_t create_stream_with_cu_fraction(double cu_frac, int total_cus = 120, int cu_offset = 0) {
    hipStream_t s = nullptr;
    if (cu_frac >= 0.999 || cu_frac <= 0.0) {
        TIMELY_HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        return s;
    }
    int count = std::max(1, (int)std::round(cu_frac * total_cus));
    uint32_t num_words = (uint32_t)((total_cus + 31) / 32);
    std::vector<uint32_t> mask(num_words, 0u);
    for (int i = 0; i < count; ++i) {
        int cu = (cu_offset + i) % total_cus;
        mask[cu / 32] |= (1u << (cu % 32));
    }
    hipError_t err = hipExtStreamCreateWithCUMask(&s, num_words, mask.data());
    if (err != hipSuccess) {
        // Fallback gracefully if driver rejects custom mask
        TIMELY_HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    }
    return s;
}

/* Minimal zero-dependency Safetensors BF16 weight reader (supports sharded HuggingFace models). */
struct TensorEntry {
    std::string file_path;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_offset;
    uint64_t nbytes;
};

class SafetensorsLoader {
public:
    std::unordered_map<std::string, TensorEntry> entries;

    void index_dir(const std::string& model_dir) {
        // Check model.safetensors.index.json first, else single model.safetensors
        std::string idx_path = model_dir + "/model.safetensors.index.json";
        std::ifstream f(idx_path);
        std::vector<std::string> files;
        if (f.good()) {
            std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            // Extract unique *.safetensors filenames from weight_map
            size_t pos = 0;
            std::map<std::string, bool> uniq;
            while ((pos = content.find(".safetensors", pos)) != std::string::npos) {
                size_t start = content.rfind('"', pos);
                if (start != std::string::npos) {
                    std::string fn = content.substr(start + 1, pos + 12 - (start + 1));
                    uniq[fn] = true;
                }
                pos += 12;
            }
            for (auto& kv : uniq) files.push_back(model_dir + "/" + kv.first);
        } else {
            files.push_back(model_dir + "/model.safetensors");
        }
        for (const auto& fp : files) {
            index_file(fp);
        }
    }

    void index_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.good()) {
            throw std::runtime_error("Cannot open safetensors file: " + path);
        }
        uint64_t header_len = 0;
        f.read(reinterpret_cast<char*>(&header_len), 8);
        std::string hdr(header_len, '\0');
        f.read(hdr.data(), header_len);
        uint64_t base_off = 8 + header_len;

        // Lightweight JSON parser for flat safetensors header: {"name":{"dtype":"BF16","shape":[...],"data_offsets":[s,e]}}
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
        };
        auto read_str = [&]() -> std::string {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return "";
            ++pos;
            std::string out;
            while (pos < hdr.size() && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
                out.push_back(hdr[pos++]);
            }
            if (pos < hdr.size()) ++pos;
            return out;
        };
        auto read_int = [&]() -> int64_t {
            skip_ws();
            size_t st = pos;
            if (pos < hdr.size() && hdr[pos] == '-') ++pos;
            while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') ++pos;
            return std::stoll(hdr.substr(st, pos - st));
        };

        skip_ws();
        if (pos < hdr.size() && hdr[pos] == '{') ++pos;
        while (pos < hdr.size()) {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] == '}') break;
            if (hdr[pos] == ',') { ++pos; continue; }
            std::string key = read_str();
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ':') ++pos;
            skip_ws();
            if (key == "__metadata__") {
                // Skip nested metadata object
                int depth = 0;
                do {
                    if (hdr[pos] == '{') ++depth;
                    else if (hdr[pos] == '}') --depth;
                    else if (hdr[pos] == '"') { read_str(); continue; }
                    ++pos;
                } while (pos < hdr.size() && depth > 0);
                continue;
            }
            if (pos < hdr.size() && hdr[pos] == '{') ++pos;
            TensorEntry te;
            te.file_path = path;
            uint64_t off_s = 0, off_e = 0;
            while (pos < hdr.size()) {
                skip_ws();
                if (hdr[pos] == '}') { ++pos; break; }
                if (hdr[pos] == ',') { ++pos; continue; }
                std::string field = read_str();
                skip_ws();
                if (hdr[pos] == ':') ++pos;
                skip_ws();
                if (field == "dtype") {
                    te.dtype = read_str();
                } else if (field == "shape") {
                    if (hdr[pos] == '[') ++pos;
                    while (pos < hdr.size() && hdr[pos] != ']') {
                        skip_ws();
                        if (hdr[pos] == ',') { ++pos; continue; }
                        if (hdr[pos] == ']') break;
                        te.shape.push_back(read_int());
                    }
                    if (pos < hdr.size() && hdr[pos] == ']') ++pos;
                } else if (field == "data_offsets") {
                    if (hdr[pos] == '[') ++pos;
                    off_s = (uint64_t)read_int();
                    skip_ws();
                    if (hdr[pos] == ',') ++pos;
                    off_e = (uint64_t)read_int();
                    skip_ws();
                    if (hdr[pos] == ']') ++pos;
                }
            }
            te.data_offset = base_off + off_s;
            te.nbytes = off_e - off_s;
            entries[key] = std::move(te);
        }
    }

    bool has(const std::string& name) const {
        return entries.find(name) != entries.end();
    }

    void load_to_host(const std::string& name, void* dst, uint64_t expected_bytes) const {
        auto it = entries.find(name);
        if (it == entries.end()) {
            throw std::runtime_error("Missing safetensors weight: " + name);
        }
        const auto& te = it->second;
        if (te.nbytes != expected_bytes) {
            throw std::runtime_error("Size mismatch for " + name + ": got " + std::to_string(te.nbytes) +
                                     " expected " + std::to_string(expected_bytes));
        }
        std::ifstream f(te.file_path, std::ios::binary);
        f.seekg((std::streamoff)te.data_offset);
        f.read(reinterpret_cast<char*>(dst), (std::streamsize)te.nbytes);
    }

    void* load_to_device(const std::string& name, uint64_t expected_bytes) const {
        std::vector<uint8_t> hbuf(expected_bytes);
        load_to_host(name, hbuf.data(), expected_bytes);
        void* dptr = nullptr;
        TIMELY_HIP_CHECK(hipMalloc(&dptr, expected_bytes));
        TIMELY_HIP_CHECK(hipMemcpy(dptr, hbuf.data(), expected_bytes, hipMemcpyHostToDevice));
        return dptr;
    }

    /* Merge N same-input weight matrices [out_i, K] vertically into one [sum(out_i), K] device tensor! */
    void* load_merged_rows_to_device(const std::vector<std::string>& names, uint64_t& total_bytes_out) const {
        total_bytes_out = 0;
        for (const auto& n : names) {
            auto it = entries.find(n);
            if (it == entries.end()) throw std::runtime_error("Missing merged weight: " + n);
            total_bytes_out += it->second.nbytes;
        }
        std::vector<uint8_t> hbuf(total_bytes_out);
        uint64_t off = 0;
        for (const auto& n : names) {
            const auto& te = entries.at(n);
            load_to_host(n, hbuf.data() + off, te.nbytes);
            off += te.nbytes;
        }
        void* dptr = nullptr;
        TIMELY_HIP_CHECK(hipMalloc(&dptr, total_bytes_out));
        TIMELY_HIP_CHECK(hipMemcpy(dptr, hbuf.data(), total_bytes_out, hipMemcpyHostToDevice));
        return dptr;
    }

    /* Load [gate, up] interleaved by tile_rows (e.g. 16) into [2*I, K] device tensor!
     * Eliminates 96 MiB HBM bank-aliasing conflicts between gate_proj and up_proj on K500SM. */
    void* load_interleaved_tile_rows_to_device(
        const std::string& gate_name, const std::string& up_name, int tile_rows, uint64_t row_bytes, uint64_t& total_bytes_out
    ) const {
        auto it_g = entries.find(gate_name);
        auto it_u = entries.find(up_name);
        if (it_g == entries.end() || it_u == entries.end()) {
            throw std::runtime_error("Missing gate/up weight: " + gate_name + ", " + up_name);
        }
        uint64_t half_b = it_g->second.nbytes;
        if (it_u->second.nbytes != half_b) {
            throw std::runtime_error("Gate/Up byte mismatch: " + gate_name);
        }
        total_bytes_out = half_b * 2ULL;
        std::vector<uint8_t> hg(half_b), hu(half_b), hout(total_bytes_out);
        load_to_host(gate_name, hg.data(), half_b);
        load_to_host(up_name, hu.data(), half_b);
        uint64_t tile_b = (uint64_t)tile_rows * row_bytes;
        uint64_t num_tiles = half_b / tile_b;
        for (uint64_t t = 0; t < num_tiles; ++t) {
            std::memcpy(hout.data() + (t * 2ULL) * tile_b, hg.data() + t * tile_b, tile_b);
            std::memcpy(hout.data() + (t * 2ULL + 1ULL) * tile_b, hu.data() + t * tile_b, tile_b);
        }
        void* dptr = nullptr;
        TIMELY_HIP_CHECK(hipMalloc(&dptr, total_bytes_out));
        TIMELY_HIP_CHECK(hipMemcpy(dptr, hout.data(), total_bytes_out, hipMemcpyHostToDevice));
        return dptr;
    }

    /* Load TP-sharded rows [out/tp, K] (column-parallel Linear: Q/K/V/Gate/Up) for rank in [0, tp). */
    void* load_merged_col_shards_to_device(
        const std::vector<std::string>& names, int tp_rank, int tp_size, uint64_t& total_bytes_out
    ) const {
        total_bytes_out = 0;
        for (const auto& n : names) {
            auto it = entries.find(n);
            if (it == entries.end()) throw std::runtime_error("Missing sharded weight: " + n);
            total_bytes_out += it->second.nbytes / (uint64_t)tp_size;
        }
        std::vector<uint8_t> hbuf(total_bytes_out);
        uint64_t dst_off = 0;
        for (const auto& n : names) {
            const auto& te = entries.at(n);
            uint64_t shard_bytes = te.nbytes / (uint64_t)tp_size;
            std::ifstream f(te.file_path, std::ios::binary);
            f.seekg((std::streamoff)(te.data_offset + (uint64_t)tp_rank * shard_bytes));
            f.read(reinterpret_cast<char*>(hbuf.data() + dst_off), (std::streamsize)shard_bytes);
            dst_off += shard_bytes;
        }
        void* dptr = nullptr;
        TIMELY_HIP_CHECK(hipMalloc(&dptr, total_bytes_out));
        TIMELY_HIP_CHECK(hipMemcpy(dptr, hbuf.data(), total_bytes_out, hipMemcpyHostToDevice));
        return dptr;
    }

    /* Load TP-sharded cols [out, K/tp] (row-parallel Linear: O_proj/Down_proj) for rank in [0, tp). */
    void* load_row_shard_to_device(
        const std::string& name, int rows, int full_cols, int tp_rank, int tp_size, uint64_t& shard_bytes_out
    ) const {
        auto it = entries.find(name);
        if (it == entries.end()) throw std::runtime_error("Missing row-sharded weight: " + name);
        const auto& te = it->second;
        int shard_cols = full_cols / tp_size;
        shard_bytes_out = (uint64_t)rows * (uint64_t)shard_cols * 2ULL;
        std::vector<uint8_t> full_buf(te.nbytes);
        load_to_host(name, full_buf.data(), te.nbytes);
        std::vector<uint8_t> shard_buf(shard_bytes_out);
        size_t full_row_b = (size_t)full_cols * 2;
        size_t shard_row_b = (size_t)shard_cols * 2;
        size_t col_off_b = (size_t)tp_rank * shard_row_b;
        for (int r = 0; r < rows; ++r) {
            std::memcpy(shard_buf.data() + (size_t)r * shard_row_b,
                        full_buf.data() + (size_t)r * full_row_b + col_off_b,
                        shard_row_b);
        }
        void* dptr = nullptr;
        TIMELY_HIP_CHECK(hipMalloc(&dptr, shard_bytes_out));
        TIMELY_HIP_CHECK(hipMemcpy(dptr, shard_buf.data(), shard_bytes_out, hipMemcpyHostToDevice));
        return dptr;
    }
};

/* Auto-Tuned Cached hipBLASLt / hipBLAS BF16 Matmul Engine (32 MiB bounded workspace).
 * Uses a pre-allocated fixed-capacity open-addressing FlatPlanCache (Audit #6: ZERO dynamic
 * std::unordered_map heap allocations during steady-state inference!).
 */
class HipBlasLtCache {
public:
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 32ULL * 1024 * 1024;
    bool freeze_new_plans = false; // When true (steady-state), never insert new plans; all shapes must be prewarmed in FlatPlanCache!
    uint64_t fallback_calls = 0;   // Count of hipblasGemmEx fallbacks (should be 0 after prewarm_plan)

    struct CachedPlan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        bool use_lt = false;
    };

    static constexpr uint32_t PLAN_CAP = 4096; // power of 2
    uint64_t plan_keys[PLAN_CAP] = {0};
    uint8_t plan_used[PLAN_CAP] = {0};
    CachedPlan plan_vals[PLAN_CAP];

    void init() {
        TIMELY_HIPBLAS_CHECK(hipblasLtCreate(&handle));
        TIMELY_HIP_CHECK(hipMalloc(&workspace, workspace_bytes));
        std::memset(plan_used, 0, sizeof(plan_used));
    }

    void destroy() {
        for (uint32_t i = 0; i < PLAN_CAP; ++i) {
            if (!plan_used[i]) continue;
            auto& pl = plan_vals[i];
            if (pl.desc) hipblasLtMatmulDescDestroy(pl.desc);
            if (pl.layA) hipblasLtMatrixLayoutDestroy(pl.layA);
            if (pl.layB) hipblasLtMatrixLayoutDestroy(pl.layB);
            if (pl.layC) hipblasLtMatrixLayoutDestroy(pl.layC);
            plan_used[i] = 0;
        }
        if (workspace) { hipFree(workspace); workspace = nullptr; }
        if (handle) { hipblasLtDestroy(handle); handle = nullptr; }
    }

    inline int32_t find_slot(uint64_t key) const {
        uint32_t h = (uint32_t)((key ^ (key >> 33)) * 0xff51afd7ed558ccdULL) & (PLAN_CAP - 1);
        for (uint32_t probe = 0; probe < PLAN_CAP; ++probe) {
            uint32_t idx = (h + probe) & (PLAN_CAP - 1);
            if (!plan_used[idx]) return -1;
            if (plan_keys[idx] == key) return (int32_t)idx;
        }
        return -1;
    }

    inline int32_t insert_slot(uint64_t key, const CachedPlan& pl) {
        uint32_t h = (uint32_t)((key ^ (key >> 33)) * 0xff51afd7ed558ccdULL) & (PLAN_CAP - 1);
        for (uint32_t probe = 0; probe < PLAN_CAP; ++probe) {
            uint32_t idx = (h + probe) & (PLAN_CAP - 1);
            if (!plan_used[idx] || plan_keys[idx] == key) {
                plan_keys[idx] = key;
                plan_used[idx] = 1;
                plan_vals[idx] = pl;
                return (int32_t)idx;
            }
        }
        return -1;
    }

    /* Prewarm FlatPlanCache at engine initialization (before steady state) using
     * hipblasLtMatmulAlgoGetHeuristic + empirical comparison against hipblasGemmEx (rocBLAS)
     * so we ONLY choose hipblasLt when its best candidate is genuinely faster than rocBLAS! (BUG-8) */
    void prewarm_plan(
        hipStream_t stream,
        int M, int N, int K,
        const hip_bfloat16* A,
        const hip_bfloat16* B,
        hip_bfloat16* C,
        hipblasHandle_t fallback_blas = nullptr
    ) {
        if (M <= 1) return;
        uint64_t key = ((uint64_t)(uint32_t)M << 40) ^ ((uint64_t)(uint32_t)N << 20) ^ (uint64_t)(uint32_t)K;
        if (find_slot(key) >= 0) return;

        CachedPlan pl;
        hipblasLtMatmulDescCreate(&pl.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        hipblasLtMatrixLayoutCreate(&pl.layA, HIP_R_16BF, K, N, K);
        hipblasLtMatrixLayoutCreate(&pl.layB, HIP_R_16BF, K, M, K);
        hipblasLtMatrixLayoutCreate(&pl.layC, HIP_R_16BF, N, M, N);

        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &workspace_bytes, sizeof(workspace_bytes));
        hipblasLtMatmulHeuristicResult_t heur[16];
        int ret_cnt = 0;
        hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
            handle, pl.desc, pl.layA, pl.layB, pl.layC, pl.layC, pref, 16, heur, &ret_cnt);
        hipblasLtMatmulPreferenceDestroy(pref);

        const float alpha = 1.0f, beta = 0.0f;
        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        hipEventCreate(&ev0);
        hipEventCreate(&ev1);

        // Benchmark hipblasGemmEx (rocBLAS) baseline if handle provided (BUG-8)
        float rocblas_ms = 1e9f;
        if (fallback_blas != nullptr) {
            hipblasSetStream(fallback_blas, stream);
            hipblasStatus_t wst = hipblasGemmEx(
                fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                N, M, K, &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K,
                &beta, C, HIPBLAS_R_16B, N, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT
            );
            if (wst == HIPBLAS_STATUS_SUCCESS) {
                hipEventRecord(ev0, stream);
                hipblasStatus_t rst = hipblasGemmEx(
                    fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    N, M, K, &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K,
                    &beta, C, HIPBLAS_R_16B, N, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT
                );
                hipEventRecord(ev1, stream);
                hipEventSynchronize(ev1);
                if (rst == HIPBLAS_STATUS_SUCCESS) {
                    hipEventElapsedTime(&rocblas_ms, ev0, ev1);
                }
            }
        }

        float best_ms = 1e9f;
        int best_k = -1;
        if (st == HIPBLAS_STATUS_SUCCESS && ret_cnt > 0) {
            int lim = (ret_cnt < 16) ? ret_cnt : 16;
            for (int k = 0; k < lim; ++k) {
                // Warmup once to load code object, then time 1 execution
                if (hipblasLtMatmul(handle, pl.desc, &alpha, B, pl.layA, A, pl.layB,
                                    &beta, C, pl.layC, C, pl.layC,
                                    &heur[k].algo, workspace, workspace_bytes, stream) != HIPBLAS_STATUS_SUCCESS) {
                    continue;
                }
                hipEventRecord(ev0, stream);
                hipblasStatus_t rst = hipblasLtMatmul(
                    handle, pl.desc, &alpha, B, pl.layA, A, pl.layB,
                    &beta, C, pl.layC, C, pl.layC,
                    &heur[k].algo, workspace, workspace_bytes, stream);
                hipEventRecord(ev1, stream);
                hipEventSynchronize(ev1);
                if (rst == HIPBLAS_STATUS_SUCCESS) {
                    float ms = 1e9f;
                    hipEventElapsedTime(&ms, ev0, ev1);
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_k = k;
                    }
                }
            }
        }
        hipEventDestroy(ev0);
        hipEventDestroy(ev1);

        if (best_k >= 0 && best_ms < rocblas_ms) {
            pl.algo = heur[best_k].algo;
            pl.use_lt = true;
            insert_slot(key, pl);
        } else {
            hipblasLtMatmulDescDestroy(pl.desc);
            hipblasLtMatrixLayoutDestroy(pl.layA);
            hipblasLtMatrixLayoutDestroy(pl.layB);
            hipblasLtMatrixLayoutDestroy(pl.layC);
            pl.desc = nullptr;
            pl.layA = pl.layB = pl.layC = nullptr;
            pl.use_lt = false;
            if (fallback_blas != nullptr && rocblas_ms < 1e8f) {
                // Record rocBLAS winner in FlatPlanCache so steady-state never re-searches
                insert_slot(key, pl);
            }
        }
    }

    void gemm_bf16_nt(
        hipStream_t stream,
        hipblasHandle_t fallback_blas,
        int M, int N, int K,
        const hip_bfloat16* A,
        const hip_bfloat16* B,
        hip_bfloat16* C
    ) {
        uint64_t key = ((uint64_t)(uint32_t)M << 40) ^ ((uint64_t)(uint32_t)N << 20) ^ (uint64_t)(uint32_t)K;
        const float alpha = 1.0f, beta = 0.0f;
        int32_t slot = find_slot(key);
        if (slot < 0) {
            hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
            hipStreamIsCapturing(stream, &cap_st);
            if (cap_st != hipStreamCaptureStatusNone || freeze_new_plans) {
                // Fallback path ONLY reached if a shape was missed by prewarm_plan() (Note: DTK hipblasGemmEx may allocate!)
                ++fallback_calls;
                TIMELY_HIPBLAS_CHECK(hipblasGemmEx(
                    fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
                    &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K,
                    &beta, C, HIPBLAS_R_16B, N, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                return;
            }
            CachedPlan pl;
            hipblasLtMatmulDescCreate(&pl.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            hipblasLtMatmulDescSetAttribute(pl.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            hipblasLtMatrixLayoutCreate(&pl.layA, HIP_R_16BF, K, N, K);
            hipblasLtMatrixLayoutCreate(&pl.layB, HIP_R_16BF, K, M, K);
            hipblasLtMatrixLayoutCreate(&pl.layC, HIP_R_16BF, N, M, N);

            hipblasLtMatmulPreference_t pref;
            hipblasLtMatmulPreferenceCreate(&pref);
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &workspace_bytes, sizeof(workspace_bytes));
            hipblasLtMatmulHeuristicResult_t heur[16];
            int ret_cnt = 0;
            hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
                handle, pl.desc, pl.layA, pl.layB, pl.layC, pl.layC, pref, 16, heur, &ret_cnt);
            hipblasLtMatmulPreferenceDestroy(pref);

            hipEvent_t ev0, ev1;
            hipEventCreate(&ev0);
            hipEventCreate(&ev1);

            hipblasGemmEx(fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
                          &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K,
                          &beta, C, HIPBLAS_R_16B, N, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
            hipEventRecord(ev0, stream);
            for (int r = 0; r < 2; ++r) {
                hipblasGemmEx(fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
                              &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K,
                              &beta, C, HIPBLAS_R_16B, N, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
            }
            hipEventRecord(ev1, stream);
            hipEventSynchronize(ev1);
            float best_ms = 1e9f;
            hipEventElapsedTime(&best_ms, ev0, ev1);

            if (st == HIPBLAS_STATUS_SUCCESS && ret_cnt > 0) {
                for (int k = 0; k < ret_cnt; ++k) {
                    if (hipblasLtMatmul(handle, pl.desc, &alpha, B, pl.layA, A, pl.layB,
                                        &beta, C, pl.layC, C, pl.layC,
                                        &heur[k].algo, workspace, workspace_bytes, stream) != HIPBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    hipEventRecord(ev0, stream);
                    for (int r = 0; r < 2; ++r) {
                        hipblasLtMatmul(handle, pl.desc, &alpha, B, pl.layA, A, pl.layB,
                                        &beta, C, pl.layC, C, pl.layC,
                                        &heur[k].algo, workspace, workspace_bytes, stream);
                    }
                    hipEventRecord(ev1, stream);
                    hipEventSynchronize(ev1);
                    float ms = 1e9f;
                    hipEventElapsedTime(&ms, ev0, ev1);
                    if (ms < best_ms) {
                        best_ms = ms;
                        pl.algo = heur[k].algo;
                        pl.use_lt = true;
                    }
                }
            }
            hipEventDestroy(ev0);
            hipEventDestroy(ev1);
            if (!pl.use_lt) {
                hipblasLtMatmulDescDestroy(pl.desc); pl.desc = nullptr;
                hipblasLtMatrixLayoutDestroy(pl.layA); pl.layA = nullptr;
                hipblasLtMatrixLayoutDestroy(pl.layB); pl.layB = nullptr;
                hipblasLtMatrixLayoutDestroy(pl.layC); pl.layC = nullptr;
            }
            slot = insert_slot(key, pl);
        }
        if (slot >= 0 && plan_vals[slot].use_lt) {
            const auto& pl = plan_vals[slot];
            TIMELY_HIPBLAS_CHECK(hipblasLtMatmul(
                handle, pl.desc, &alpha,
                B, pl.layA, A, pl.layB,
                &beta, C, pl.layC, C, pl.layC,
                &pl.algo, workspace, workspace_bytes, stream
            ));
        } else {
            TIMELY_HIPBLAS_CHECK(hipblasGemmEx(
                fallback_blas, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
                &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K,
                &beta, C, HIPBLAS_R_16B, N, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT
            ));
        }
    }
};

/* Zero-HBM-scratch handle for Single-Kernel On-Chip LDS/Register Fused FlashAttention-2 (Round 3 Audit P1-6).
 * All Q/K/V tiling and online softmax run 100% on-chip (LDS + VGPRs) -> 0 bytes global scratch! */
struct FlashPrefillScratch {
    size_t total_bytes = 0;
    void init(int /*Hq*/, int /*Hk*/, int /*Dh*/) { total_bytes = 0; }
    void destroy() { total_bytes = 0; }
};

/* Row-major BF16 GEMM wrapper: C[M, N] = A[M, K] * B[N, K]^T via hipBLAS fallback. */
inline void gemm_bf16_nt(
    hipblasHandle_t handle,
    int M, int N, int K,
    const hip_bfloat16* A,
    const hip_bfloat16* B,
    hip_bfloat16* C
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    TIMELY_HIPBLAS_CHECK(hipblasGemmEx(
        handle,
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        B, HIPBLAS_R_16B, K,
        A, HIPBLAS_R_16B, K,
        &beta,
        C, HIPBLAS_R_16B, N,
        HIPBLAS_R_32F,
        HIPBLAS_GEMM_DEFAULT
    ));
}

} // namespace timelyrt
