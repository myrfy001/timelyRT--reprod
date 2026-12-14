#pragma once
/* Thin native HIP / hipBLAS / Safetensors support header for TimelyRT generated engines.
 * Keeps all model-specific scheduling, state formats, fusion, and streams in compiler-emitted code.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>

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
};

/* Row-major BF16 GEMM wrapper: C[M, N] = A[M, K] * B[N, K]^T via hipBLAS (col-major trick: C^T = B * A^T). */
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
