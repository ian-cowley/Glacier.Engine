#include "strix/gguf.h"
#include "strix/htq2_format.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDim = 5120;
constexpr uint32_t kInter = 2304;
constexpr uint32_t kTopK = 6;
constexpr float kSwigluLimit = 10.0f;
constexpr float kRoutedScale = 1.5f;

#pragma pack(push, 1)
struct BlockMxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(BlockMxfp4) == 17);

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void unpack_mxfp4_row(const BlockMxfp4* blocks, float* dst, uint32_t K) {
    const uint32_t nb = K / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        const float sc = ue8m0_to_f32(blocks[b].e);
        float* out = dst + b * 32u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint8_t byte = blocks[b].qs[j];
            out[j] = sc * kE2M1Lut[byte & 0x0Fu];
            out[j + 16u] = sc * kE2M1Lut[byte >> 4];
        }
    }
}

struct PcFwht {
    uint64_t data_addr;
    uint32_t block_size;
    uint32_t total_elems;
};
static_assert(sizeof(PcFwht) == 16);

struct PcHtq2Swiglu {
    uint64_t w_experts_addr;
    uint64_t x_rot_addr;
    uint64_t groups_addr;
    uint64_t out_addr;
    uint64_t expert_stride;
    uint32_t K;
    uint32_t N;
    uint32_t num_groups;
    uint32_t _pad0;
    float    swiglu_limit;
    uint32_t _pad1;
};
static_assert(sizeof(PcHtq2Swiglu) == 64);

struct PcHtq2Down {
    uint64_t w_experts_addr;
    uint64_t mid_rot_addr;
    uint64_t groups_addr;
    uint64_t out_partial_addr;
    uint64_t expert_stride;
    uint32_t K;
    uint32_t N;
    uint32_t num_groups;
    uint32_t _pad;
};
static_assert(sizeof(PcHtq2Down) == 56);

struct PcHtq2Combine {
    uint64_t partial_addr;
    uint64_t out_addr;
    uint32_t K;
    uint32_t B;
    uint32_t topk;
    uint32_t _pad;
};
static_assert(sizeof(PcHtq2Combine) == 32);

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

bool load_experts_from_gguf(const std::string& gguf_path,
                            uint32_t max_experts,
                            std::vector<uint8_t>& out_packed,
                            uint32_t& out_count) {
    strix::GgufArchive ar;
    std::string err;
    if (!ar.open(gguf_path, &err)) {
        std::fprintf(stderr, "[vk-bench] GGUF open failed: %s\n", err.c_str());
        return false;
    }

    const strix::GgufTensorInfo* t_gate = nullptr;
    const strix::GgufTensorInfo* t_up = nullptr;
    const strix::GgufTensorInfo* t_down = nullptr;
    for (const auto& t : ar.tensors()) {
        constexpr const char* kSuffix = ".ffn_gate_exps.weight";
        const size_t slen = std::strlen(kSuffix);
        if (t.name.size() > slen &&
            t.name.compare(t.name.size() - slen, slen, kSuffix) == 0 &&
            t.type == strix::GgmlType::MXFP4 &&
            t.ne[0] == kDim && t.ne[1] == kInter) {
            const std::string prefix = t.name.substr(0, t.name.size() - slen);
            t_up = ar.find_tensor(prefix + ".ffn_up_exps.weight");
            t_down = ar.find_tensor(prefix + ".ffn_down_exps.weight");
            if (t_up && t_down && t_up->type == strix::GgmlType::MXFP4 && t_down->type == strix::GgmlType::MXFP4) {
                t_gate = &t;
                break;
            }
        }
    }

    if (!t_gate || !t_gate->host_ptr || !t_up->host_ptr || !t_down->host_ptr) {
        std::fprintf(stderr, "[vk-bench] No matching MXFP4 [5120,2304,*] expert triplet found in %s\n", gguf_path.c_str());
        return false;
    }

    const uint32_t avail = static_cast<uint32_t>(t_gate->ne[2]);
    out_count = std::min(max_experts, avail);
    const size_t stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
    out_packed.resize(static_cast<size_t>(out_count) * stride);

    const size_t gate_q2_row = kDim / 4u;
    const size_t gate_sc_row = kDim / 64u;
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(kInter, kDim);
    const size_t gate_mat_bytes = strix::htq2_soa_mat_bytes(kInter, kDim);

    const size_t down_q2_row = kInter / 4u;
    const size_t down_sc_row = kInter / 64u;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(kDim, kInter);
    const size_t down_off = 2u * gate_mat_bytes;

    const size_t mx_gate_row_bytes = (kDim / 32u) * sizeof(BlockMxfp4);
    const size_t mx_down_row_bytes = (kInter / 32u) * sizeof(BlockMxfp4);

    std::vector<float> tmp_row(kDim);
    for (uint32_t e = 0; e < out_count; ++e) {
        uint8_t* exp_dst = out_packed.data() + static_cast<size_t>(e) * stride;
        uint8_t* g_q2 = exp_dst;
        auto* g_sc = reinterpret_cast<uint16_t*>(exp_dst + gate_q2_bytes);
        uint8_t* u_q2 = exp_dst + gate_mat_bytes;
        auto* u_sc = reinterpret_cast<uint16_t*>(exp_dst + gate_mat_bytes + gate_q2_bytes);
        uint8_t* d_q2 = exp_dst + down_off;
        auto* d_sc = reinterpret_cast<uint16_t*>(exp_dst + down_off + down_q2_bytes);

        const uint8_t* mx_g_base = t_gate->host_ptr + static_cast<size_t>(e) * kInter * mx_gate_row_bytes;
        const uint8_t* mx_u_base = t_up->host_ptr + static_cast<size_t>(e) * kInter * mx_gate_row_bytes;
        const uint8_t* mx_d_base = t_down->host_ptr + static_cast<size_t>(e) * kDim * mx_down_row_bytes;

        for (uint32_t n = 0; n < kInter; ++n) {
            unpack_mxfp4_row(reinterpret_cast<const BlockMxfp4*>(mx_g_base + n * mx_gate_row_bytes), tmp_row.data(), kDim);
            strix::encode_htq2_soa_row(tmp_row.data(), kDim, g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row);

            unpack_mxfp4_row(reinterpret_cast<const BlockMxfp4*>(mx_u_base + n * mx_gate_row_bytes), tmp_row.data(), kDim);
            strix::encode_htq2_soa_row(tmp_row.data(), kDim, u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row);
        }
        for (uint32_t k = 0; k < kDim; ++k) {
            unpack_mxfp4_row(reinterpret_cast<const BlockMxfp4*>(mx_d_base + k * mx_down_row_bytes), tmp_row.data(), kInter);
            strix::encode_htq2_soa_row(tmp_row.data(), kInter, d_q2 + k * down_q2_row, d_sc + k * down_sc_row);
        }
    }

    std::printf("[vk-bench] Encoded %u real MXFP4 experts from '%s' (%s) into STRIXE2 SoA HTQ2 (%.2f MB)\n",
                out_count, gguf_path.c_str(), t_gate->name.c_str(),
                static_cast<double>(out_packed.size()) / (1024.0 * 1024.0));
    return true;
}

bool load_experts_from_strixe(const std::string& path,
                              uint32_t max_experts,
                              std::vector<uint8_t>& out_packed,
                              uint32_t& out_count) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[vk-bench] Cannot open .strixe file '%s'\n", path.c_str());
        return false;
    }
    strix::StrixExpertFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "STRIXE2\0", 8) != 0 || hdr.version != 2u) {
        std::fprintf(stderr, "[vk-bench] Invalid STRIXE2 header in '%s' (version=%u)\n", path.c_str(), hdr.version);
        return false;
    }
    if (hdr.dim != kDim || hdr.inter_dim != kInter ||
        hdr.expert_stride_bytes != strix::htq2_soa_expert_stride_bytes(kDim, kInter)) {
        std::fprintf(stderr, "[vk-bench] Dimension/stride mismatch in '%s' (dim=%u inter=%u stride=%u)\n",
                     path.c_str(), hdr.dim, hdr.inter_dim, hdr.expert_stride_bytes);
        return false;
    }

    const uint32_t avail = hdr.n_hot_experts > 0 ? hdr.n_hot_experts : hdr.n_total_experts;
    out_count = std::min(max_experts, avail);
    const size_t total_bytes = static_cast<size_t>(out_count) * hdr.expert_stride_bytes;
    out_packed.resize(total_bytes);
    ifs.seekg(static_cast<std::streamoff>(hdr.hot_data_offset), std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out_packed.data()), static_cast<std::streamsize>(total_bytes));
    if (!ifs) {
        std::fprintf(stderr, "[vk-bench] Failed reading %zu payload bytes from '%s'\n", total_bytes, path.c_str());
        return false;
    }
    std::printf("[vk-bench] Loaded %u STRIXE2 HTQ2 experts from '%s' (layer=%u total=%u hot=%u cold=%u, %.2f MB)\n",
                out_count, path.c_str(), hdr.layer_id, hdr.n_total_experts, hdr.n_hot_experts, hdr.n_cold_experts,
                static_cast<double>(total_bytes) / (1024.0 * 1024.0));
    return true;
}

void generate_synthetic_experts(uint32_t n_experts, std::vector<uint8_t>& out_packed) {
    const size_t stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
    out_packed.resize(static_cast<size_t>(n_experts) * stride);
    std::vector<float> row_f(kDim);

    const size_t gate_q2_row = kDim / 4u;
    const size_t gate_sc_row = kDim / 64u;
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(kInter, kDim);
    const size_t gate_mat_bytes = strix::htq2_soa_mat_bytes(kInter, kDim);

    const size_t down_q2_row = kInter / 4u;
    const size_t down_sc_row = kInter / 64u;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(kDim, kInter);
    const size_t down_off = 2u * gate_mat_bytes;

    uint32_t rng = 0x1214CAFEu;
    for (uint32_t e = 0; e < n_experts; ++e) {
        uint8_t* exp_dst = out_packed.data() + static_cast<size_t>(e) * stride;
        uint8_t* g_q2 = exp_dst;
        auto* g_sc = reinterpret_cast<uint16_t*>(exp_dst + gate_q2_bytes);
        uint8_t* u_q2 = exp_dst + gate_mat_bytes;
        auto* u_sc = reinterpret_cast<uint16_t*>(exp_dst + gate_mat_bytes + gate_q2_bytes);
        uint8_t* d_q2 = exp_dst + down_off;
        auto* d_sc = reinterpret_cast<uint16_t*>(exp_dst + down_off + down_q2_bytes);

        for (uint32_t n = 0; n < kInter; ++n) {
            for (uint32_t i = 0; i < kDim; ++i) row_f[i] = rand_sym(rng) * 0.08f;
            row_f[(n * 17u + e) % kDim] = 0.37f;
            strix::encode_htq2_soa_row(row_f.data(), kDim, g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row);
            for (uint32_t i = 0; i < kDim; ++i) row_f[i] = rand_sym(rng) * 0.08f;
            strix::encode_htq2_soa_row(row_f.data(), kDim, u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row);
        }
        for (uint32_t k = 0; k < kDim; ++k) {
            for (uint32_t i = 0; i < kInter; ++i) row_f[i] = rand_sym(rng) * 0.08f;
            row_f[(k * 13u + e) % kInter] = 0.35f;
            strix::encode_htq2_soa_row(row_f.data(), kInter, d_q2 + k * down_q2_row, d_sc + k * down_sc_row);
        }
    }
    std::printf("[vk-bench] Generated %u synthetic 6.1-sigma STRIXE2 SoA experts (%.2f MB)\n",
                n_experts, static_cast<double>(out_packed.size()) / (1024.0 * 1024.0));
}

void cpu_moe_reference(const uint8_t* packed_experts,
                       size_t expert_stride,
                       const float* x_raw,
                       const uint32_t* exp_ids,
                       const float* exp_wts,
                       uint32_t B,
                       std::vector<float>& out_y) {
    out_y.assign(static_cast<size_t>(B) * kDim, 0.0f);
    std::vector<float> x_rot(kDim), mid(kInter), mid_rot(kInter);

    const size_t gate_q2_row = kDim / 4u;
    const size_t gate_sc_row = kDim / 64u;
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(kInter, kDim);
    const size_t gate_mat_bytes = strix::htq2_soa_mat_bytes(kInter, kDim);

    const size_t down_q2_row = kInter / 4u;
    const size_t down_sc_row = kInter / 64u;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(kDim, kInter);
    const size_t down_off = 2u * gate_mat_bytes;

    for (uint32_t b = 0; b < B; ++b) {
        strix::wht64_vector(x_raw + static_cast<size_t>(b) * kDim, x_rot.data(), kDim);
        float* y_tok = out_y.data() + static_cast<size_t>(b) * kDim;
        for (uint32_t e_slot = 0; e_slot < kTopK; ++e_slot) {
            const uint32_t pair = b * kTopK + e_slot;
            const uint32_t eid = exp_ids[pair];
            const float wt = exp_wts[pair] * kRoutedScale;
            const uint8_t* ep = packed_experts + static_cast<size_t>(eid) * expert_stride;
            const uint8_t* g_q2 = ep;
            const auto* g_sc = reinterpret_cast<const uint16_t*>(ep + gate_q2_bytes);
            const uint8_t* u_q2 = ep + gate_mat_bytes;
            const auto* u_sc = reinterpret_cast<const uint16_t*>(ep + gate_mat_bytes + gate_q2_bytes);
            const uint8_t* d_q2 = ep + down_off;
            const auto* d_sc = reinterpret_cast<const uint16_t*>(ep + down_off + down_q2_bytes);

            for (uint32_t n = 0; n < kInter; ++n) {
                const float g = strix::decode_htq2_soa_dot_f32(g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row, x_rot.data(), kDim);
                const float u = strix::decode_htq2_soa_dot_f32(u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row, x_rot.data(), kDim);
                mid[n] = strix::ds41_clamped_swiglu(g, u, kSwigluLimit);
            }
            strix::wht64_vector(mid.data(), mid_rot.data(), kInter);
            for (uint32_t k = 0; k < kDim; ++k) {
                const float d = strix::decode_htq2_soa_dot_f32(d_q2 + k * down_q2_row, d_sc + k * down_sc_row, mid_rot.data(), kInter);
                y_tok[k] += wt * d;
            }
        }
    }
}

void compute_parity(const std::vector<float>& ref, const std::vector<float>& got,
                    double& out_max_abs, double& out_cos) {
    out_max_abs = 0.0;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], g = got[i];
        out_max_abs = std::max(out_max_abs, std::fabs(r - g));
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    const double den = std::sqrt(nr) * std::sqrt(ng);
    out_cos = (den > 1e-18) ? (dot / den) : 0.0;
}

void print_usage(const char* prog) {
    std::printf("Usage: %s --shader-dir <dir> [--gguf <path> | --strixe <path>] [--experts N] [--layers L] [--iters I] [--device D] [--allow-dozen]\n", prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string shader_dir;
    std::string gguf_path;
    std::string strixe_path;
    uint32_t n_experts = 24;
    uint32_t n_layers = 14;
    uint32_t iters = 20;
    int device_ord = 0;
    bool allow_dozen = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) std::exit(2);
            return argv[++i];
        };
        if (a == "--shader-dir") shader_dir = next_val();
        else if (a == "--gguf") gguf_path = next_val();
        else if (a == "--strixe") strixe_path = next_val();
        else if (a == "--experts") n_experts = static_cast<uint32_t>(std::max(6, std::atoi(next_val().c_str())));
        else if (a == "--layers") n_layers = static_cast<uint32_t>(std::max(1, std::atoi(next_val().c_str())));
        else if (a == "--iters") iters = static_cast<uint32_t>(std::max(1, std::atoi(next_val().c_str())));
        else if (a == "--device") {
            const std::string val = next_val();
            char* end = nullptr;
            errno = 0;
            const long parsed = std::strtol(val.c_str(), &end, 10);
            if (val.empty() || end == val.c_str() || *end != '\0' || errno == ERANGE ||
                parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) {
                std::fprintf(stderr, "Invalid --device value: '%s'\n", val.c_str());
                return 2;
            }
            device_ord = static_cast<int>(parsed);
        }
        else if (a == "--allow-dozen") allow_dozen = true;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (shader_dir.empty()) {
#ifdef STRIX_DEFAULT_SHADER_DIR
        shader_dir = STRIX_DEFAULT_SHADER_DIR;
#else
        std::fprintf(stderr, "--shader-dir is required\n");
        return 2;
#endif
    }

    std::vector<uint8_t> packed_experts;
    uint32_t actual_experts = n_experts;
    if (!strixe_path.empty()) {
        if (!load_experts_from_strixe(strixe_path, n_experts, packed_experts, actual_experts)) return 1;
    } else if (!gguf_path.empty()) {
        if (!load_experts_from_gguf(gguf_path, n_experts, packed_experts, actual_experts)) return 1;
    } else {
        generate_synthetic_experts(actual_experts, packed_experts);
    }

    strix::VkRuntime vk;
    std::string vk_err;
    if (!vk.init(device_ord, &vk_err, allow_dozen)) {
        std::fprintf(stderr, "[vk-bench] Vulkan init failed: %s\n", vk_err.c_str());
        return 1;
    }
    const auto& caps = vk.caps();
    std::printf("[vk-bench] GPU='%s' driver='%s' layered_dozen=%d is_uma=%d large_rebar=%d sg_ctrl=%d sg=[%u..%u] default_sg=%u\n",
                caps.device_name.c_str(),
                caps.driver_name.c_str(),
                caps.is_layered_dozen ? 1 : 0,
                caps.is_unified_memory ? 1 : 0,
                caps.has_large_rebar_uma ? 1 : 0,
                caps.has_subgroup_size_ctrl ? 1 : 0,
                caps.min_subgroup_size, caps.max_subgroup_size, caps.subgroup_size);
    if (caps.is_layered_dozen) {
        std::fprintf(stderr,
                     "[vk-bench] WARNING: Selected layered Vulkan-on-D3D12 (Mesa Dozen) device '%s'; 64-bit bufferDeviceAddress suballocations may produce corrupted results.\n",
                     caps.device_name.c_str());
    }

    const uint32_t req_sg = (caps.has_subgroup_size_ctrl && caps.min_subgroup_size <= 32 && caps.max_subgroup_size >= 32) ? 32u : 0u;
    const uint32_t eff_sg = (req_sg == 32u) ? 32u : caps.subgroup_size;
    const uint32_t rows_per_wg = std::max(1u, 128u / eff_sg);

    auto load_pipe = [&](const char* fname, uint32_t pc_bytes, uint32_t sg) {
        const std::string p = (std::filesystem::path(shader_dir) / fname).string();
        std::string perr;
        auto pipe = vk.create_pipeline_from_file(p, pc_bytes, sg, {}, &perr);
        if (!pipe.valid()) {
            std::fprintf(stderr, "[vk-bench] Pipeline '%s' failed: %s\n", p.c_str(), perr.c_str());
            std::exit(1);
        }
        return pipe;
    };

    auto pipe_fwht    = load_pipe("fwht.spv", sizeof(PcFwht), req_sg);
    auto pipe_swiglu  = load_pipe("htq2_moe_swiglu.spv", sizeof(PcHtq2Swiglu), req_sg);
    auto pipe_down    = load_pipe("htq2_moe_down.spv", sizeof(PcHtq2Down), req_sg);
    auto pipe_combine = load_pipe("htq2_moe_combine.spv", sizeof(PcHtq2Combine), 0u);

    const size_t stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
    const uint32_t kMaxB = 5;
    const uint32_t kMaxPairs = kMaxB * kTopK;
    strix::VkMegaArena arena;
    arena.init(&vk, packed_experts.size() + 64ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/!caps.has_large_rebar_uma);

    const auto buf_w       = arena.alloc_copy(packed_experts.data(), packed_experts.size(), 4096);
    const auto buf_x       = arena.alloc_zeroed(kMaxB * kDim * sizeof(float));
    const auto buf_mid     = arena.alloc_zeroed(kMaxPairs * kInter * sizeof(float));
    const auto buf_partial = arena.alloc_zeroed(kMaxPairs * kDim * sizeof(float));
    const auto buf_out     = arena.alloc_zeroed(kMaxB * kDim * sizeof(float));
    const auto buf_groups  = arena.alloc_zeroed(kMaxPairs * sizeof(strix::StrixExpertGroup));
    const auto buf_read    = arena.alloc_host_zeroed(kMaxB * kDim * sizeof(float));

    std::vector<float> h_x(kMaxB * kDim);
    uint32_t rng = 0x99887766u;
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rand_sym(rng) * 0.5f;

    // Realistic speculative-verification overlap: B=5 hits 18/30 unique experts (each token sees 6 distinct experts)
    std::vector<uint32_t> h_ids(kMaxPairs);
    std::vector<float> h_wts(kMaxPairs);
    for (uint32_t b = 0; b < kMaxB; ++b) {
        float wsum = 0.0f;
        for (uint32_t e = 0; e < kTopK; ++e) {
            h_ids[b * kTopK + e] = (b * 3u + e) % actual_experts;
            h_wts[b * kTopK + e] = 1.0f / (1.0f + static_cast<float>(e) * 0.25f);
            wsum += h_wts[b * kTopK + e];
        }
        for (uint32_t e = 0; e < kTopK; ++e) h_wts[b * kTopK + e] /= wsum;
    }

    VkCommandBuffer cb = vk.alloc_command_buffer();
    VkFence fence = vk.create_fence(false);

    for (uint32_t B : {1u, 5u}) {
        std::vector<strix::StrixExpertGroup> h_groups(B * kTopK);
        const uint32_t num_groups = strix::build_expert_groups(
            h_ids.data(), h_wts.data(), B, kTopK, kRoutedScale, h_groups.data());

        vk.upload_to_buffer(buf_x, h_x.data(), B * kDim * sizeof(float));
        vk.upload_to_buffer(buf_groups, h_groups.data(), num_groups * sizeof(strix::StrixExpertGroup));

        auto run_once = [&](bool copy_readback) -> double {
            vk.begin_cmd(cb, true);
            PcFwht pf_in{buf_x.bda, 64u, B * kDim};
            vk.cmd_dispatch(cb, pipe_fwht, &pf_in, sizeof(pf_in), (B * kDim) / 64u);
            vk.cmd_barrier_compute(cb);

            PcHtq2Swiglu ps{
                buf_w.bda, buf_x.bda, buf_groups.bda, buf_mid.bda,
                static_cast<uint64_t>(stride), kDim, kInter, num_groups, 0u, kSwigluLimit, 0u
            };
            vk.cmd_dispatch(cb, pipe_swiglu, &ps, sizeof(ps),
                            (kInter + rows_per_wg - 1u) / rows_per_wg, num_groups, 1u);
            vk.cmd_barrier_compute(cb);

            PcFwht pf_mid{buf_mid.bda, 64u, B * kTopK * kInter};
            vk.cmd_dispatch(cb, pipe_fwht, &pf_mid, sizeof(pf_mid), (B * kTopK * kInter) / 64u);
            vk.cmd_barrier_compute(cb);

            PcHtq2Down pd{
                buf_w.bda, buf_mid.bda, buf_groups.bda, buf_partial.bda,
                static_cast<uint64_t>(stride), kDim, kInter, num_groups, 0u
            };
            vk.cmd_dispatch(cb, pipe_down, &pd, sizeof(pd),
                            (kDim + rows_per_wg - 1u) / rows_per_wg, num_groups, 1u);
            vk.cmd_barrier_compute(cb);

            PcHtq2Combine pc_comb{buf_partial.bda, buf_out.bda, kDim, B, kTopK, 0u};
            vk.cmd_dispatch(cb, pipe_combine, &pc_comb, sizeof(pc_comb),
                            (kDim + 255u) / 256u, B, 1u);

            if (copy_readback) {
                vk.cmd_barrier_compute(cb);
                VkBufferCopy region{buf_out.offset, buf_read.offset, static_cast<VkDeviceSize>(B) * kDim * sizeof(float)};
                vkCmdCopyBuffer(cb, buf_out.buffer, buf_read.buffer, 1, &region);
                vk.cmd_barrier_host_read(cb);
            } else {
                vk.cmd_barrier_host_read(cb);
            }
            vk.end_cmd(cb);
            return vk.submit_and_wait(cb, fence);
        };

        run_once(true);
        std::vector<float> got(B * kDim);
        std::memcpy(got.data(), buf_read.host_ptr, got.size() * sizeof(float));
        std::vector<float> ref;
        cpu_moe_reference(packed_experts.data(), stride, h_x.data(), h_ids.data(), h_wts.data(), B, ref);
        double max_abs = 0.0, cos_sim = 0.0;
        compute_parity(ref, got, max_abs, cos_sim);

        for (int w = 0; w < 3; ++w) run_once(false);
        std::vector<double> times_ms;
        times_ms.reserve(iters);
        for (uint32_t it = 0; it < iters; ++it) {
            vk.upload_to_buffer(buf_x, h_x.data(), B * kDim * sizeof(float));
            times_ms.push_back(run_once(false));
        }
        std::sort(times_ms.begin(), times_ms.end());
        const double mean_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
        const double p50_ms = times_ms[times_ms.size() / 2];
        const double unique_mb = static_cast<double>(num_groups) * (static_cast<double>(stride) / (1024.0 * 1024.0));
        const double eff_gbs = (unique_mb / 1024.0) / (p50_ms / 1000.0);
        const double stage_ms = p50_ms * n_layers;

        std::printf("[vk-bench] B=%u topk=%u unique=%u/%u layers=%u | max_abs=%.3e cos=%.7f | p50=%.3f ms/layer (mean=%.3f) | eff=%.2f GB/s | est_stage(%uL)=%.2f ms\n",
                    B, kTopK, num_groups, B * kTopK, n_layers, max_abs, cos_sim, p50_ms, mean_ms, eff_gbs, n_layers, stage_ms);
        if (cos_sim < 0.99999 || max_abs > 1e-2) {
            std::fprintf(stderr, "[vk-bench] PARITY FAILURE on B=%u!\n", B);
            return 1;
        }
    }

    vk.destroy_fence(fence);
    vk.free_command_buffer(cb);
    vk.destroy_pipeline(pipe_combine);
    vk.destroy_pipeline(pipe_down);
    vk.destroy_pipeline(pipe_swiglu);
    vk.destroy_pipeline(pipe_fwht);
    arena.destroy();
    vk.destroy();
    return 0;
}
