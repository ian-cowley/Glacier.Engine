#include "strix/nemochonk_runner.h"
#include "strix/eora_sidecar.h"
#include "engine_internal.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define STRIX_MOE_CPU_NS strix::avx512
#else
#include "../backends/apple/arm64_neon_kernels.h"
#define STRIX_MOE_CPU_NS strix::neon
#endif

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "shaders"
#endif

namespace strix {

namespace {

struct NemochonkCpuFallbackCtx {
    const float* bias_ptr      = nullptr;
    int32_t      d_latent      = 768;
    int32_t      moe_ffn       = 4096;
    int32_t      n_experts     = 512;
    uint32_t     expert_stride = 0u;
};

#pragma pack(push, 1)
struct PcNemochonkOps {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint32_t mode;
    uint32_t p0;
    uint32_t p1;
    float    eps;
    uint32_t pad;
};

struct PcNemochonkGdp {
    uint64_t qkvgba_addr;
    uint64_t conv_w_addr;
    uint64_t conv_st_addr;
    uint64_t conv_out_addr;
    uint64_t ba_addr;
    uint64_t state_addr;
    uint64_t y_addr;
    uint64_t aux_a_addr;
    uint64_t aux_b_addr;
    uint32_t mode;
    uint32_t batch;
    uint32_t flags;
    float    eps;
};

struct PcNemochonkMqa {
    uint64_t qkv_idxk_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t idx_k_cache_addr;
    uint64_t out_addr;
    uint64_t aux_addr;
    uint64_t ctrl_addr;
    uint32_t mode;
    uint32_t start_pos;
    uint32_t batch;
    uint32_t stride_or_topk;
    uint32_t flags;
    float    eps;
};

struct PcNemochonkMoe {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint32_t mode;
    uint32_t batch;
    uint32_t flags;
    float    routed_scale;
    float    relu_clamp;
    uint32_t pad;
};

struct PcNemochonkEora {
    uint64_t a_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint64_t ids_addr;
    uint64_t map_addr;
    uint32_t mode;
    uint32_t rank;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t n_items;
    uint32_t top_k;
    uint32_t flags;
    uint32_t n_experts;
};
#pragma pack(pop)

static_assert(sizeof(PcNemochonkOps) == 76, "PcNemochonkOps size mismatch");
static_assert(sizeof(PcNemochonkGdp) == 88, "PcNemochonkGdp size mismatch");
static_assert(sizeof(PcNemochonkMqa) == 80, "PcNemochonkMqa size mismatch");
static_assert(sizeof(PcNemochonkMoe) == 88, "PcNemochonkMoe size mismatch");
static_assert(sizeof(PcNemochonkEora) == 72, "PcNemochonkEora size mismatch");

inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

std::string resolve_strixm5_dir(const std::string& core_gguf_path) {
    if (const char* env_dir = std::getenv("STRIX_MISTRAL5_DIR")) {
        if (*env_dir) return std::string(env_dir);
    }
    std::filesystem::path p(core_gguf_path);
    return p.has_parent_path() ? p.parent_path().string() : std::string(".");
}

std::string strixm5_layer_file_path(const std::string& dir, int32_t layer_idx) {
    char name[96];
    std::snprintf(name, sizeof(name), "layer_%02d_htq3_htq2_2.75bpw.strixm5", layer_idx);
    std::filesystem::path full = std::filesystem::path(dir) / name;
    if (std::filesystem::exists(full)) return full.string();

    char name2[96];
    std::snprintf(name2, sizeof(name2), "layer_%02d_htq2_htq2_2.25bpw.strixm5", layer_idx);
    std::filesystem::path full2 = std::filesystem::path(dir) / name2;
    if (std::filesystem::exists(full2)) return full2.string();

    // Fallback: match layer_{layer_idx}_*.strixm5 prefix in directory
    std::error_code ec;
    char prefix[32];
    std::snprintf(prefix, sizeof(prefix), "layer_%02d_", layer_idx);
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const std::string fn = entry.path().filename().string();
        if (fn.rfind(prefix, 0) == 0 && fn.size() >= 8 &&
            fn.compare(fn.size() - 8, 8, ".strixm5") == 0) {
            return entry.path().string();
        }
    }
    return full.string();
}

bool load_tensor_to_arena(VkRuntime& rt,
                          VkMegaArena& arena,
                          const GgufArchive& gguf,
                          const std::string& name,
                          TensorRef& out_ref,
                          std::string* err,
                          bool required = true) {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || !ti->host_ptr) {
        if (!required) {
            out_ref = {};
            return true;
        }
        if (err) *err = "Missing Nemochonk GGUF tensor: " + name;
        return false;
    }
    VkBufferRef buf = arena.alloc_copy(ti->host_ptr, ti->byte_size, 256);
    if (!buf.valid()) {
        if (err) *err = "GPU arena alloc_copy failed for tensor: " + name;
        return false;
    }
    out_ref.bda      = buf.bda;
    out_ref.host_ptr = buf.host_ptr;
    out_ref.type     = ti->type;
    for (int d = 0; d < 4; ++d) out_ref.ne[d] = static_cast<uint32_t>(ti->ne[d]);
    out_ref.bytes    = ti->byte_size;
    (void)rt;
    return true;
}

bool load_f32_to_arena(VkMegaArena& arena,
                       const GgufArchive& gguf,
                       const std::string& name,
                       VkBufferRef& out_buf,
                       std::string* err,
                       std::vector<float>* host_copy_opt = nullptr) {
    const GgufTensorInfo* ti = gguf.find_tensor(name);
    if (!ti || !ti->host_ptr) {
        if (err) *err = "Missing Nemochonk F32 tensor: " + name;
        return false;
    }
    if (ti->type != GgmlType::F32) {
        if (err) *err = "Expected F32 type for tensor: " + name;
        return false;
    }
    out_buf = arena.alloc_copy(ti->host_ptr, ti->byte_size, 256);
    if (!out_buf.valid()) {
        if (err) *err = "GPU alloc_copy failed for F32 tensor: " + name;
        return false;
    }
    if (host_copy_opt) {
        host_copy_opt->resize(ti->byte_size / sizeof(float));
        std::memcpy(host_copy_opt->data(), ti->host_ptr, ti->byte_size);
    }
    return true;
}

bool load_grouped_projs(VkRuntime& rt,
                        VkMegaArena& arena,
                        const GgufArchive& gguf,
                        const std::vector<std::string>& names,
                        TensorRef& out_single,
                        std::vector<NemochonkSubProj>& out_subs,
                        std::string* err) {
    out_single = {};
    out_subs.clear();
    if (names.empty()) return false;

    std::vector<const GgufTensorInfo*> infos;
    infos.reserve(names.size());
    uint32_t k_dim = 0;

    for (size_t i = 0; i < names.size(); ++i) {
        const GgufTensorInfo* ti = gguf.find_tensor(names[i]);
        if (!ti || !ti->host_ptr) {
            if (err) *err = "Missing grouped proj tensor: " + names[i];
            return false;
        }
        if (i == 0) {
            k_dim = static_cast<uint32_t>(ti->ne[0]);
        } else if (static_cast<uint32_t>(ti->ne[0]) != k_dim) {
            if (err) *err = "Grouped proj in_dim mismatch for: " + names[i];
            return false;
        }
        infos.push_back(ti);
    }

    uint32_t col_off = 0;
    size_t i = 0;
    while (i < infos.size()) {
        const GgmlType run_type = infos[i]->type;
        size_t run_bytes = 0;
        uint32_t run_n = 0;
        size_t j = i;
        while (j < infos.size() && infos[j]->type == run_type) {
            run_n += static_cast<uint32_t>(infos[j]->ne[1]);
            run_bytes += infos[j]->byte_size;
            ++j;
        }

        VkBufferRef buf = arena.alloc(run_bytes, 256);
        if (!buf.valid()) {
            if (err) *err = "GPU arena alloc failed for grouped projection";
            return false;
        }
        size_t off = 0;
        for (size_t m = i; m < j; ++m) {
            if (!rt.upload_to_buffer(buf, infos[m]->host_ptr, infos[m]->byte_size, off)) {
                if (err) *err = "GPU upload_to_buffer failed for grouped projection";
                return false;
            }
            off += infos[m]->byte_size;
        }

        NemochonkSubProj sp{};
        sp.col_offset      = col_off;
        sp.out_dim         = run_n;
        sp.weight.bda      = buf.bda;
        sp.weight.host_ptr = buf.host_ptr;
        sp.weight.type     = run_type;
        sp.weight.ne[0]    = k_dim;
        sp.weight.ne[1]    = run_n;
        sp.weight.ne[2]    = 1;
        sp.weight.ne[3]    = 1;
        sp.weight.bytes    = run_bytes;
        out_subs.push_back(sp);

        col_off += run_n;
        i = j;
    }

    if (out_subs.size() == 1) {
        out_single = out_subs[0].weight;
        out_subs.clear();
    }
    return true;
}

bool stream_strixm5_layer(VkRuntime& rt,
                          VkMegaArena& arena,
                          const std::string& file_path,
                          int32_t layer_idx,
                          bool upload_experts_to_gpu,
                          NemochonkLayerWeights& lw,
                          std::string* err) {
    using namespace strix::nemochonk;
    StrixMistral5LayerHeader hdr{};

#if !defined(_WIN32)
    const int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Failed to open STRIXM5 file: " + file_path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || static_cast<uint64_t>(st.st_size) < kMistral5HeaderBytes) {
        ::close(fd);
        if (err) *err = "Invalid STRIXM5 file size: " + file_path;
        return false;
    }
    if (::pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr))) {
        ::close(fd);
        if (err) *err = "Failed to read STRIXM5 header: " + file_path;
        return false;
    }
#else
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open STRIXM5 file: " + file_path;
        return false;
    }
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) {
        if (err) *err = "Failed to read STRIXM5 header: " + file_path;
        return false;
    }
#endif

    const bool valid_stride =
        (hdr.up_bits == 3u && hdr.down_bits == 2u && hdr.expert_stride_bytes == kMistral5ExpertStrideBytes) ||
        (hdr.up_bits == 2u && hdr.down_bits == 2u && hdr.expert_stride_bytes == 1769472u);
    if (std::memcmp(hdr.magic, "STRIXM5\0", 8) != 0 || hdr.version != 1u ||
        hdr.latent_dim != kMistral5LatentDim || hdr.expert_inter_dim != kMistral5ExpertInterDim ||
        hdr.n_experts != kMistral5NumExperts || !valid_stride) {
#if !defined(_WIN32)
        ::close(fd);
#endif
        if (err) *err = "Invalid STRIXM5 header metadata in: " + file_path;
        return false;
    }
#if !defined(_WIN32)
    const uint64_t expected_total = hdr.data_offset + static_cast<uint64_t>(kMistral5NumExperts) * hdr.expert_stride_bytes;
    if (static_cast<uint64_t>(st.st_size) < expected_total) {
        ::close(fd);
        if (err) *err = "Truncated STRIXM5 file: " + file_path;
        return false;
    }
#endif
    lw.up_bits               = hdr.up_bits;
    lw.down_bits             = hdr.down_bits;
    lw.strixm5_data_offset   = hdr.data_offset;
    lw.strixm5_expert_stride = hdr.expert_stride_bytes;

    if ((hdr.flags & kMistral5FlagHasUpInvS) != 0u) {
        std::vector<float> inv_s(kMistral5LatentDim);
#if !defined(_WIN32)
        if (::pread(fd, inv_s.data(), inv_s.size() * sizeof(float), 64) !=
            static_cast<ssize_t>(inv_s.size() * sizeof(float))) {
            ::close(fd);
            if (err) *err = "Failed to read STRIXM5 up_inv_s in: " + file_path;
            return false;
        }
#else
        ifs.seekg(64);
        ifs.read(reinterpret_cast<char*>(inv_s.data()), static_cast<std::streamsize>(inv_s.size() * sizeof(float)));
#endif
        lw.strixm5_up_inv_s = arena.alloc_copy(inv_s.data(), inv_s.size() * sizeof(float), 256);
        if (!lw.strixm5_up_inv_s.valid()) {
#if !defined(_WIN32)
            ::close(fd);
#endif
            if (err) *err = "GPU alloc failed for STRIXM5 up_inv_s in layer " + std::to_string(layer_idx);
            return false;
        }
        lw.has_up_inv_s = true;
    }

    if (upload_experts_to_gpu) {
        const size_t payload_bytes = static_cast<size_t>(kMistral5NumExperts) * hdr.expert_stride_bytes;
        lw.strixm5_experts = arena.alloc(payload_bytes, 256);
        if (!lw.strixm5_experts.valid()) {
#if !defined(_WIN32)
            ::close(fd);
#endif
            if (err) *err = "GPU alloc failed for STRIXM5 experts in layer " + std::to_string(layer_idx);
            return false;
        }

#if !defined(_WIN32)
#if defined(POSIX_FADV_SEQUENTIAL)
        ::posix_fadvise(fd, static_cast<off_t>(hdr.data_offset), static_cast<off_t>(payload_bytes), POSIX_FADV_SEQUENTIAL);
#endif
        const size_t chunk_sz = 64ULL << 20;
        void* mapped = ::mmap(nullptr, static_cast<size_t>(hdr.data_offset) + payload_bytes, PROT_READ, MAP_SHARED, fd, 0);
        if (mapped != MAP_FAILED) {
            const uint8_t* src = static_cast<const uint8_t*>(mapped) + hdr.data_offset;
            for (size_t off = 0; off < payload_bytes; off += chunk_sz) {
                const size_t cur = std::min(chunk_sz, payload_bytes - off);
                if (!rt.upload_to_buffer(lw.strixm5_experts, src + off, cur, off)) {
                    ::munmap(mapped, static_cast<size_t>(hdr.data_offset) + payload_bytes);
                    ::close(fd);
                    if (err) *err = "GPU upload failed for STRIXM5 experts in layer " + std::to_string(layer_idx);
                    return false;
                }
            }
            ::munmap(mapped, static_cast<size_t>(hdr.data_offset) + payload_bytes);
        } else {
            std::vector<uint8_t> tmp(chunk_sz);
            for (size_t off = 0; off < payload_bytes; off += chunk_sz) {
                const size_t cur = std::min(chunk_sz, payload_bytes - off);
                size_t got = 0;
                while (got < cur) {
                    const ssize_t r = ::pread(fd, tmp.data() + got, cur - got,
                                              static_cast<off_t>(hdr.data_offset + off + got));
                    if (r <= 0) break;
                    got += static_cast<size_t>(r);
                }
                if (got != cur || !rt.upload_to_buffer(lw.strixm5_experts, tmp.data(), cur, off)) {
                    ::close(fd);
                    if (err) *err = "GPU upload failed for STRIXM5 experts in layer " + std::to_string(layer_idx);
                    return false;
                }
            }
        }
#if defined(POSIX_FADV_DONTNEED)
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
#else
        const size_t chunk_sz = 16ULL << 20;
        std::vector<uint8_t> tmp(chunk_sz);
        ifs.seekg(static_cast<std::streamoff>(hdr.data_offset));
        for (size_t off = 0; off < payload_bytes; off += chunk_sz) {
            const size_t cur = std::min(chunk_sz, payload_bytes - off);
            ifs.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(cur));
            if (!ifs || !rt.upload_to_buffer(lw.strixm5_experts, tmp.data(), cur, off)) {
                if (err) *err = "GPU upload failed for STRIXM5 experts in layer " + std::to_string(layer_idx);
                return false;
            }
        }
#endif
        lw.moe_on_gpu = true;
    } else {
#if !defined(_WIN32)
        ::close(fd);
#endif
        lw.moe_on_gpu = false;
    }
    return true;
}

} // namespace

// ============================================================================
// NemochonkVocabShortlist
// ============================================================================

bool NemochonkVocabShortlist::init(VkRuntime& rt,
                                   const TensorRef& full_output_w,
                                   uint32_t dim,
                                   uint32_t vocab_size,
                                   uint32_t static_count,
                                   uint32_t total_slots,
                                   std::string* err) {
    loaded_ = false;
    if (!full_output_w.valid() || !full_output_w.host_ptr) {
        return false;
    }
    const GgmlType t = full_output_w.type;
    if (t != GgmlType::Q8_0 && t != GgmlType::Q6_K && t != GgmlType::Q5_K &&
        t != GgmlType::Q4_K && t != GgmlType::Q3_K && t != GgmlType::Q2_K) {
        return false;
    }
    dim_ = dim;
    vocab_size_ = vocab_size;
    row_bytes_ = static_cast<uint32_t>(ggml_row_bytes(t, dim_));
    static_count_ = std::min(static_count, vocab_size_);
    total_slots_ = std::min(std::max(total_slots, static_count_), vocab_size_);

    const size_t bytes = static_cast<size_t>(total_slots_) * row_bytes_;
    gpu_weights_ = rt.alloc_buffer(bytes, /*host_cached=*/false, /*device_only=*/false);
    if (!gpu_weights_.valid() || !gpu_weights_.host_ptr) {
        if (err) *err = "Failed to alloc GPU buffer for NemochonkVocabShortlist";
        rt.free_buffer(gpu_weights_);
        return false;
    }

    token_ids_.resize(total_slots_, -1);
    tok_to_slot_.assign(vocab_size_, -1);

    const uint8_t* src = static_cast<const uint8_t*>(full_output_w.host_ptr);
    uint8_t* dst = static_cast<uint8_t*>(gpu_weights_.host_ptr);
    std::memcpy(dst, src, static_cast<size_t>(static_count_) * row_bytes_);
    for (uint32_t i = 0; i < static_count_; ++i) {
        token_ids_[i] = static_cast<int32_t>(i);
        tok_to_slot_[i] = static_cast<int32_t>(i);
    }
    active_count_ = static_count_;

    w_ref_.bda = gpu_weights_.bda;
    w_ref_.host_ptr = gpu_weights_.host_ptr;
    w_ref_.type = t;
    w_ref_.ne[0] = dim_;
    w_ref_.ne[1] = active_count_;
    w_ref_.ne[2] = 1;
    w_ref_.ne[3] = 1;
    w_ref_.bytes = static_cast<size_t>(active_count_) * row_bytes_;
    loaded_ = true;
    return true;
}

void NemochonkVocabShortlist::ensure_token(int32_t token_id, const TensorRef& full_output_w) {
    if (!loaded_ || !full_output_w.host_ptr) return;
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) return;
    if (tok_to_slot_[token_id] >= 0) return;
    if (active_count_ >= total_slots_) return;

    const uint32_t slot = active_count_++;
    const uint8_t* src = static_cast<const uint8_t*>(full_output_w.host_ptr) + static_cast<size_t>(token_id) * row_bytes_;
    uint8_t* dst = static_cast<uint8_t*>(gpu_weights_.host_ptr) + static_cast<size_t>(slot) * row_bytes_;
    std::memcpy(dst, src, row_bytes_);
    token_ids_[slot] = token_id;
    tok_to_slot_[token_id] = static_cast<int32_t>(slot);
    w_ref_.ne[1] = active_count_;
    w_ref_.bytes = static_cast<size_t>(active_count_) * row_bytes_;
}

void NemochonkVocabShortlist::ensure_tokens(const int32_t* token_ids, int32_t count, const TensorRef& full_output_w) {
    if (!loaded_ || !token_ids || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        ensure_token(token_ids[i], full_output_w);
    }
}

void NemochonkVocabShortlist::destroy(VkRuntime& rt) {
    if (gpu_weights_.valid()) {
        rt.free_buffer(gpu_weights_);
    }
    token_ids_.clear();
    tok_to_slot_.clear();
    w_ref_ = {};
    loaded_ = false;
}

// ============================================================================
// NemochonkRunner Lifecycle
// ============================================================================

NemochonkRunner::~NemochonkRunner() {
    destroy();
}

bool NemochonkRunner::init(const RuntimeOptions& opts,
                           const std::string& core_gguf_path,
                           const Qwen4Tokenizer& preloaded_tokenizer,
                           VkRuntime& shared_rt,
                           VkKernelDispatch& shared_vk,
                           Qwen4Scratch& mirror_scratch,
                           Qwen4Config& mirror_cfg,
                           std::string* err) {
    (void)preloaded_tokenizer;
    destroy();
    opts_ = opts;
    core_gguf_path_ = core_gguf_path;
    rt_ = &shared_rt;
    vk_ = &shared_vk;

#if !STRIX_HAS_VULKAN
    (void)core_gguf_path; (void)mirror_scratch; (void)mirror_cfg;
    if (err) *err = "Vulkan backend disabled (STRIX_HAS_VULKAN=0)";
    return false;
#else
    if (!gguf_.open(core_gguf_path, err)) {
        destroy();
        return false;
    }

    // Parse Nemochonk GGUF metadata
    cfg_.d_model         = gguf_.get_i32("nemochonk.embedding_length", 3072);
    cfg_.vocab_size      = gguf_.get_i32("nemochonk.vocab_size", static_cast<int32_t>(gguf_.find_tensor("token_embd.weight") ? gguf_.find_tensor("token_embd.weight")->ne[1] : 262144));
    const int32_t blk_cnt = gguf_.get_i32("nemochonk.block_count", 41);
    cfg_.nextn_predict_layers = gguf_.get_i32("nemochonk.nextn_predict_layers", 1);
    cfg_.n_layers        = blk_cnt - cfg_.nextn_predict_layers;
    cfg_.n_hc_streams    = gguf_.get_i32("nemochonk.hyper_connection.count", 3);
    cfg_.n_heads         = gguf_.get_i32("nemochonk.attention.head_count", 16);
    cfg_.n_head_dim      = gguf_.get_i32("nemochonk.attention.key_length", 256);
    cfg_.idx_heads       = gguf_.get_i32("nemochonk.attention.indexer.head_count", 4);
    cfg_.idx_dim         = gguf_.get_i32("nemochonk.attention.indexer.key_length", 128);
    cfg_.idx_topk        = gguf_.get_i32("nemochonk.attention.indexer.top_k", 2048);
    cfg_.gdp_heads       = gguf_.get_i32("nemochonk.ssm.group_count", 24);
    cfg_.gdp_d           = gguf_.get_i32("nemochonk.ssm.state_size", 128);
    cfg_.gdp_inner       = gguf_.get_i32("nemochonk.ssm.inner_size", 1536);
    cfg_.gdp_v           = cfg_.gdp_inner / std::max(1, cfg_.gdp_heads);
    cfg_.gdp_conv_kernel = gguf_.get_i32("nemochonk.ssm.conv_kernel", 4);
    cfg_.n_experts       = gguf_.get_i32("nemochonk.expert_count", 512);
    cfg_.n_experts_used  = gguf_.get_i32("nemochonk.expert_used_count", 10);
    cfg_.d_latent        = gguf_.get_i32("nemochonk.moe_latent_size", 768);
    cfg_.routed_scale    = gguf_.get_f32("nemochonk.expert_weights_scale", 3.1600000858306885f);
    cfg_.rms_eps         = gguf_.get_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    cfg_.ln_eps          = gguf_.get_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
    cfg_.mqa_scale       = 1.0f / std::sqrt(static_cast<float>(cfg_.n_head_dim));
    cfg_.idx_proj_scale  = 1.0f / std::sqrt(static_cast<float>(cfg_.idx_heads * cfg_.idx_dim));

    cfg_.max_seq_len  = std::max(512, opts_.max_seq_len);
    // Allow prefill chunks up to 256; prefill() slices chunks > 64 into <=10-layer submits (<0.5s/submit) to avoid TDR!
    cfg_.max_batch    = std::clamp(opts_.max_batch, 16, 256);
    snap_verify_k_    = (opts_.use_tree_mtp || !opts_.dflash2_gguf_path.empty()) ? 16 : 8;
    cfg_.max_verify_k = snap_verify_k_;

    const std::string sdir = opts_.shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : opts_.shader_dir;
    if (!init_pipelines(sdir, err)) {
        destroy();
        return false;
    }

    if (!load_weights_and_strixm5(core_gguf_path, err)) {
        destroy();
        return false;
    }

    if (!allocate_scratch(err)) {
        destroy();
        return false;
    }

    work_cb_ = rt_->alloc_command_buffer();
    single_cb_ = rt_->alloc_command_buffer();
    if (work_cb_ == VK_NULL_HANDLE || single_cb_ == VK_NULL_HANDLE) {
        if (err) *err = "Failed to allocate Vulkan command buffers for NemochonkRunner";
        destroy();
        return false;
    }

    // Initialize MTP shortlist (if requested and host_ptr valid)
    if (opts_.use_shortlist_lmhead) {
        shortlist_.init(*rt_, output_w_,
                        static_cast<uint32_t>(cfg_.d_model),
                        static_cast<uint32_t>(cfg_.vocab_size),
                        32768u, 36864u, nullptr);
    }

    // Populate caller mirror structs (Qwen4Config / Qwen4Scratch) for StrixEngineImpl + C API
    mirror_cfg = {};
    mirror_cfg.d_model              = cfg_.d_model;
    mirror_cfg.vocab_size           = cfg_.vocab_size;
    mirror_cfg.n_layers             = cfg_.n_layers;
    mirror_cfg.eos_token_id         = cfg_.eos_token_id;
    mirror_cfg.pad_token_id         = cfg_.pad_token_id;
    mirror_cfg.max_seq_len          = cfg_.max_seq_len;
    mirror_cfg.max_batch            = cfg_.max_batch;
    mirror_cfg.max_verify_k         = cfg_.max_verify_k;
    mirror_cfg.has_mtp              = true;
    mirror_cfg.moe_cpu_layers       = opts_.moe_cpu_layers;

    sync_mirror_scratch(mirror_scratch);

    if (!init_expert_memory(err)) {
        destroy();
        return false;
    }

    if (opts_.use_prerecorded_cb && !has_cpu_moe_ && !expert_mgr_.is_initialized() && !expert_mgr_lo_.is_initialized()) {
        if (!record_single_cb(err)) {
            destroy();
            return false;
        }
    }

    active_drafter_ = &lookup_drafter_;

    // Drop Core GGUF page cache and release staging buffer so UMA memory stays tight
    rt_->release_staging_buffer();
    gguf_.close();

    initialized_ = true;
    reset();
    return true;
#endif
}

void NemochonkRunner::destroy() {
    expert_mgr_.shutdown();
    expert_mgr_lo_.shutdown();
    active_drafter_ = nullptr;
    lookup_drafter_.reset();
    if (rt_ && rt_->device() != VK_NULL_HANDLE) {
        rt_->wait_idle();
    }
    if (cpu_m5_opened_) {
        strix_m5_close_all();
        cpu_m5_opened_ = false;
    }
    if (rt_) {
        shortlist_.destroy(*rt_);
        if (work_cb_ != VK_NULL_HANDLE)   { rt_->free_command_buffer(work_cb_);   work_cb_   = VK_NULL_HANDLE; }
        if (single_cb_ != VK_NULL_HANDLE) { rt_->free_command_buffer(single_cb_); single_cb_ = VK_NULL_HANDLE; }
        rt_->destroy_pipeline(pipe_ops_);
        rt_->destroy_pipeline(pipe_gdp_);
        rt_->destroy_pipeline(pipe_mqa_);
        rt_->destroy_pipeline(pipe_mqa_shared_);
        rt_->destroy_pipeline(pipe_moe_m0_);
        rt_->destroy_pipeline(pipe_moe_m1_);
        rt_->destroy_pipeline(pipe_moe_m2_b1_);
        rt_->destroy_pipeline(pipe_moe_m2_v2_);
        rt_->destroy_pipeline(pipe_moe_m2_grp8_);
        rt_->destroy_pipeline(pipe_moe_m2_b1_eora_);
        rt_->destroy_pipeline(pipe_moe_m2_v2_eora_);
        rt_->destroy_pipeline(pipe_moe_m2_grp8_eora_);
        rt_->destroy_pipeline(pipe_moe_m3_b1_);
        rt_->destroy_pipeline(pipe_moe_m3_v2_);
        rt_->destroy_pipeline(pipe_moe_m3_grp8_);
        rt_->destroy_pipeline(pipe_moe_m4_);
        rt_->destroy_pipeline(pipe_eora_proj_shared_);
        rt_->destroy_pipeline(pipe_eora_proj_sparse_);
        rt_->destroy_pipeline(pipe_eora_add_down_);
        rt_->free_buffer(host_cpu_moe_in_);
        rt_->free_buffer(host_cpu_moe_log_);
        rt_->free_buffer(host_cpu_moe_out_);
        rt_->free_buffer(prefix_stage_);
    }
    prefix_slots_.clear();
    state_arena_.destroy();
    weight_arena_.destroy();
    gguf_.close();
    core_gguf_path_.clear();
    tok_embd_host_.clear();
    tok_embd_host_.shrink_to_fit();
    layers_.clear();
    sc_ = {};
    single_cb_ready_ = false;
    has_cpu_moe_ = false;
    has_eora_ = false;
    eora_bytes_ = 0;
    eora_up_layers_ = 0;
    eora_dn_layers_ = 0;
    initialized_ = false;
    cur_pos_ = 0;
    mtp_kv_pos_ = 0;
    active_kv_tokens_.clear();
    rt_ = nullptr;
    vk_ = nullptr;
}

void NemochonkRunner::reset() {
    if (!initialized_) return;
    std::vector<VkBufferRef> zero_list;
    for (const auto& b : sc_.gdp_conv_state) zero_list.push_back(b);
    for (const auto& b : sc_.gdp_state)      zero_list.push_back(b);
    for (const auto& b : sc_.mqa_k_cache)    zero_list.push_back(b);
    for (const auto& b : sc_.mqa_v_cache)    zero_list.push_back(b);
    for (const auto& b : sc_.mqa_idx_k_cache) zero_list.push_back(b);
    zero_list.push_back(sc_.mtp_h_in);
    zero_list.push_back(sc_.mtp_last_h);
    rt_->zero_buffers(zero_list.data(), zero_list.size());
    lookup_drafter_.reset();
    if (active_drafter_) active_drafter_->reset();
    cur_pos_ = 0;
    mtp_kv_pos_ = 0;
    active_kv_tokens_.clear();
}

bool NemochonkRunner::init_pipelines(const std::string& shader_dir, std::string* err) {
    const uint32_t sg = 32u;
    const auto& caps = rt_->caps();
    const bool supports_wave32 = (caps.subgroup_size == sg) ||
        (caps.has_subgroup_size_ctrl && caps.min_subgroup_size <= sg && caps.max_subgroup_size >= sg);
    if (!supports_wave32) {
        if (err) {
            *err = "NemochonkRunner requires Wave32 (subgroup_size=32) support, but device reports subgroup_size=" +
                   std::to_string(caps.subgroup_size) + " (min=" + std::to_string(caps.min_subgroup_size) +
                   ", max=" + std::to_string(caps.max_subgroup_size) +
                   ", subgroup_size_ctrl=" + (caps.has_subgroup_size_ctrl ? "true" : "false") + ")";
        }
        return false;
    }
    pipe_ops_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_ops.spv", sizeof(PcNemochonkOps), sg, {}, err);
    if (!pipe_ops_.valid()) return false;

    pipe_gdp_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_gdp.spv", sizeof(PcNemochonkGdp), sg, {}, err);
    if (!pipe_gdp_.valid()) return false;

    pipe_mqa_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_mqa.spv", sizeof(PcNemochonkMqa), sg,
                                               {{0, 0u}, {1, 128u}}, err);
    if (!pipe_mqa_.valid()) return false;

    pipe_mqa_shared_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_mqa.spv", sizeof(PcNemochonkMqa), sg,
                                                      {{0, 1u}, {1, 256u}}, err);
    if (!pipe_mqa_shared_.valid()) return false;

    pipe_moe_m0_       = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 0u}, {1, 0u}}, err);
    if (!pipe_moe_m0_.valid()) return false;
    pipe_moe_m1_       = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 1u}, {1, 0u}}, err);
    if (!pipe_moe_m1_.valid()) return false;
    pipe_moe_m2_b1_    = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 2u}, {1, 1u}}, err);
    if (!pipe_moe_m2_b1_.valid()) return false;
    pipe_moe_m2_v2_    = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 2u}, {1, 2u}}, err);
    if (!pipe_moe_m2_v2_.valid()) return false;
    pipe_moe_m2_grp8_  = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 2u}, {1, 8u}}, err);
    if (!pipe_moe_m2_grp8_.valid()) return false;
    pipe_moe_m3_b1_    = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 3u}, {1, 1u}}, err);
    if (!pipe_moe_m3_b1_.valid()) return false;
    pipe_moe_m3_v2_    = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 3u}, {1, 2u}}, err);
    if (!pipe_moe_m3_v2_.valid()) return false;
    pipe_moe_m3_grp8_  = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 3u}, {1, 8u}}, err);
    if (!pipe_moe_m3_grp8_.valid()) return false;
    pipe_moe_m4_       = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 4u}, {1, 0u}}, err);
    if (!pipe_moe_m4_.valid()) return false;

    if (!opts_.eora_path.empty()) {
        pipe_eora_proj_shared_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_eora.spv", sizeof(PcNemochonkEora), sg, {{0, 0u}}, err);
        if (!pipe_eora_proj_shared_.valid()) return false;
        pipe_eora_proj_sparse_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_eora.spv", sizeof(PcNemochonkEora), sg, {{0, 1u}}, err);
        if (!pipe_eora_proj_sparse_.valid()) return false;
        pipe_eora_add_down_    = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_eora.spv", sizeof(PcNemochonkEora), sg, {{0, 2u}}, err);
        if (!pipe_eora_add_down_.valid()) return false;

        pipe_moe_m2_b1_eora_   = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 2u}, {1, 1u}, {2, 1u}}, err);
        if (!pipe_moe_m2_b1_eora_.valid()) return false;
        pipe_moe_m2_v2_eora_   = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 2u}, {1, 2u}, {2, 1u}}, err);
        if (!pipe_moe_m2_v2_eora_.valid()) return false;
        pipe_moe_m2_grp8_eora_ = rt_->create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcNemochonkMoe), sg, {{0, 2u}, {1, 8u}, {2, 1u}}, err);
        if (!pipe_moe_m2_grp8_eora_.valid()) return false;
    }

    return true;
}

bool NemochonkRunner::load_weights_and_strixm5(const std::string& core_gguf_path, std::string* err) {
    // 2.11 GiB slabs fit 2 STRIXM5 layers cleanly while staying well under RADV 4 GiB max alloc!
    const uint64_t max_alloc = std::max<uint64_t>(256ULL << 20, rt_->max_buffer_alloc_bytes());
    const size_t weight_slab = static_cast<size_t>(std::min<uint64_t>(2160ULL << 20, max_alloc));
    weight_arena_.init(rt_, weight_slab, /*host_cached=*/false, /*device_only=*/true);

    // 1. Copy token_embd.weight to host memory so GGUF can close completely after load
    const GgufTensorInfo* emb_ti = gguf_.find_tensor("token_embd.weight");
    if (!emb_ti || !emb_ti->host_ptr || emb_ti->type != GgmlType::Q8_0) {
        if (err) *err = "Missing or non-Q8_0 token_embd.weight in Core GGUF";
        return false;
    }
    tok_embd_host_.resize(emb_ti->byte_size);
    std::memcpy(tok_embd_host_.data(), emb_ti->host_ptr, emb_ti->byte_size);
    tok_embd_.host_ptr = tok_embd_host_.data();
    tok_embd_.type = emb_ti->type;
    for (int d = 0; d < 4; ++d) tok_embd_.ne[d] = static_cast<uint32_t>(emb_ti->ne[d]);
    tok_embd_.bytes = emb_ti->byte_size;

    // 2. Output head & trunk collapse weights (output.weight stays host_visible as well if shortlist enabled!)
    if (!load_f32_to_arena(weight_arena_, gguf_, "hc_head_read.weight", hc_head_read_, err)) return false;
    if (!load_f32_to_arena(weight_arena_, gguf_, "output_norm.weight", output_norm_w_, err)) return false;
    {
        const GgufTensorInfo* out_ti = gguf_.find_tensor("output.weight");
        if (!out_ti || !out_ti->host_ptr) {
            if (err) *err = "Missing output.weight in Core GGUF";
            return false;
        }
        // Keep output.weight in host-accessible GPU buffer when shortlist is enabled so dynamic rows copy cheaply
        VkBufferRef out_buf = opts_.use_shortlist_lmhead
            ? weight_arena_.alloc_host(out_ti->byte_size, 256)
            : weight_arena_.alloc(out_ti->byte_size, 256);
        if (!out_buf.valid() || !rt_->upload_to_buffer(out_buf, out_ti->host_ptr, out_ti->byte_size, 0)) {
            if (err) *err = "Failed to upload output.weight to GPU";
            return false;
        }
        output_w_.bda = out_buf.bda;
        output_w_.host_ptr = out_buf.host_ptr;
        output_w_.type = out_ti->type;
        for (int d = 0; d < 4; ++d) output_w_.ne[d] = static_cast<uint32_t>(out_ti->ne[d]);
        output_w_.bytes = out_ti->byte_size;
    }

    // Read layer layout arrays
    auto kv_heads_arr = gguf_.get_i32_arr("nemochonk.attention.head_count_kv");
    auto ff_arr       = gguf_.get_i32_arr("nemochonk.feed_forward_length");
    auto ff_exp_arr   = gguf_.get_i32_arr("nemochonk.expert_feed_forward_length");

    const int32_t total_layers = cfg_.n_layers + cfg_.nextn_predict_layers; // 41
    layers_.resize(static_cast<size_t>(total_layers));

    int32_t mqa_counter = 0;
    int32_t gdp_counter = 0;
    std::vector<int32_t> moe_layer_ids;

    // 3. Load dense / attention / GDP / router / shared-expert tensors first so they sit in fastest VRAM
    for (int32_t i = 0; i < total_layers; ++i) {
        NemochonkLayerWeights& lw = layers_[static_cast<size_t>(i)];
        lw.layer_idx = i;
        lw.is_mtp = (i >= cfg_.n_layers);

        const int32_t kv_h = (i < static_cast<int32_t>(kv_heads_arr.size())) ? kv_heads_arr[static_cast<size_t>(i)] : (lw.is_mtp ? 1 : 0);
        const int32_t ff_len = (i < static_cast<int32_t>(ff_arr.size())) ? ff_arr[static_cast<size_t>(i)] : 0;
        const int32_t ff_exp = (i < static_cast<int32_t>(ff_exp_arr.size())) ? ff_exp_arr[static_cast<size_t>(i)] : (lw.is_mtp ? cfg_.n_ff_exp : 0);

        lw.is_mqa = (kv_h > 0);
        lw.is_moe = (ff_exp > 0);
        lw.has_ffn = (ff_len > 0 || ff_exp > 0);

        const std::string pfx = "blk." + std::to_string(i) + ".";
        if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "attn_norm.weight", lw.attn_norm, err)) return false;

        if (lw.is_mtp) {
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "nextn.enorm.weight", lw.nextn_enorm, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "nextn.hnorm.weight", lw.nextn_hnorm, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "nextn.eh_proj.weight", lw.nextn_eh_proj, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "nextn.shared_head_norm.weight", lw.nextn_shared_head_norm, err)) return false;
        } else {
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_attn_read.weight", lw.hc_attn_read, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_attn_write.weight", lw.hc_attn_write, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_attn_mix.weight", lw.hc_attn_mix, err)) return false;
        }

        if (lw.is_mqa) {
            lw.mqa_slot = mqa_counter++;
            if (!load_grouped_projs(*rt_, weight_arena_, gguf_,
                                    {pfx + "attn_q.weight", pfx + "attn_k.weight",
                                     pfx + "attn_v.weight", pfx + "indexer.attn_k.weight"},
                                    lw.mqa_qkv_idxk, lw.mqa_sub_projs, err)) {
                return false;
            }
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "indexer.k_norm.weight", lw.idx_k_norm_w, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "indexer.k_norm.bias", lw.idx_k_norm_b, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "indexer.q_norm.weight", lw.idx_q_norm_w, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "indexer.q_norm.bias", lw.idx_q_norm_b, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "indexer.attn_q_b.weight", lw.idx_attn_q_b, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "indexer.proj.weight", lw.idx_proj, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "attn_output.weight", lw.attn_output, err)) return false;
        } else {
            lw.gdp_slot = gdp_counter++;
            if (!load_grouped_projs(*rt_, weight_arena_, gguf_,
                                    {pfx + "attn_q.weight", pfx + "attn_k.weight",
                                     pfx + "attn_v.weight", pfx + "attn_gate.weight",
                                     pfx + "ssm_beta.weight", pfx + "ssm_alpha.weight"},
                                    lw.gdp_qkvgba, lw.gdp_sub_projs, err)) {
                return false;
            }
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ssm_conv1d.weight", lw.ssm_conv1d, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ssm_a.weight", lw.ssm_a, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ssm_dt.bias", lw.ssm_dt, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ssm_norm.weight", lw.ssm_norm, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "attn_output.weight", lw.attn_output, err)) return false;
        }

        if (!lw.has_ffn) continue;

        if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ffn_norm.weight", lw.ffn_norm, err)) return false;
        if (!lw.is_mtp) {
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_ffn_read.weight", lw.hc_ffn_read, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_ffn_write.weight", lw.hc_ffn_write, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_ffn_mix.weight", lw.hc_ffn_mix, err)) return false;
        }

        if (!lw.is_moe) {
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_up.weight", lw.ffn_up, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_down.weight", lw.ffn_down, err)) return false;
        } else {
            if (!lw.is_mtp) {
                if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "hc_moe_read.weight", lw.hc_moe_read, err)) return false;
            }
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ffn_pre_exp_norm.weight", lw.ffn_pre_exp_norm, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_gate_inp.weight", lw.ffn_gate_inp, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_latent_down.weight", lw.ffn_latent_down, err)) return false;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "ffn_routed_norm.weight", lw.ffn_routed_norm, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_latent_up.weight", lw.ffn_latent_up, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_up_shexp.weight", lw.ffn_up_shexp, err)) return false;
            if (!load_tensor_to_arena(*rt_, weight_arena_, gguf_, pfx + "ffn_down_shexp.weight", lw.ffn_down_shexp, err)) return false;

            const bool keep_bias_host = (opts_.moe_cpu_layers > 0 ||
                                         opts_.arena_budget_mb > 0 ||
                                         opts_.vram_expert_budget_mb > 0 ||
                                         !opts_.gmoe_profile_path.empty());
            std::vector<float> exp_b_host;
            if (!load_f32_to_arena(weight_arena_, gguf_, pfx + "exp_probs_b.bias", lw.exp_probs_b, err,
                                   keep_bias_host ? &exp_b_host : nullptr)) {
                return false;
            }
            if (keep_bias_host) {
                lw.exp_probs_b_host = std::move(exp_b_host);
            }
            moe_layer_ids.push_back(i);
        }
    }

    // 4. Stream STRIXM5 layers after dense weights (CPU spill tail prioritizes keeping blk.40 on GPU)
    const std::string m5_dir = resolve_strixm5_dir(core_gguf_path);
    const int32_t total_moe = static_cast<int32_t>(moe_layer_ids.size());
    const int32_t cpu_cnt = std::max(0, std::min(opts_.moe_cpu_layers, total_moe));
    // First keep blk.40 on GPU unless all layers spilled to CPU
    int32_t trunk_moe_cnt = 0;
    for (int32_t id : moe_layer_ids) {
        if (id < cfg_.n_layers) ++trunk_moe_cnt;
    }

    int32_t trunk_seen = 0;
    bool opened_cpu_m5 = false;
    const bool enable_cpu_m5_fallback = (opts_.moe_cpu_layers > 0 ||
                                         opts_.arena_budget_mb > 0 ||
                                         opts_.vram_expert_budget_mb > 0 ||
                                         !opts_.gmoe_profile_path.empty());
    for (int32_t idx = 0; idx < total_moe; ++idx) {
        const int32_t il = moe_layer_ids[static_cast<size_t>(idx)];
        NemochonkLayerWeights& lw = layers_[static_cast<size_t>(il)];
        bool on_gpu = true;
        if (cpu_cnt > 0) {
            if (il < cfg_.n_layers) {
                on_gpu = (trunk_seen < (trunk_moe_cnt - cpu_cnt));
                ++trunk_seen;
            } else {
                on_gpu = (cpu_cnt < total_moe);
            }
        }
        const std::string path = strixm5_layer_file_path(m5_dir, il);
        if (!stream_strixm5_layer(*rt_, weight_arena_, path, il, on_gpu, lw, err)) {
            return false;
        }
        if (!on_gpu) {
            has_cpu_moe_ = true;
        }
        if ((!on_gpu || enable_cpu_m5_fallback) && !opened_cpu_m5) {
            char err_buf[512]{};
            if (strix_m5_open_dir(m5_dir.c_str(), err_buf, sizeof(err_buf)) > 0) {
                opened_cpu_m5 = true;
                cpu_m5_opened_ = true;
                (void)strix_m5_has_layer(il); // pin all 4 strix_m5_* symbols into libglacier_strix.so
            } else if (!on_gpu) {
                if (err) *err = std::string("strix_m5_open_dir failed: ") + err_buf;
                return false;
            }
        }
    }

    if (!opts_.eora_path.empty()) {
        strix::eora::EoraSidecarFile eora_file;
        if (!eora_file.load_from_file(opts_.eora_path, err)) {
            return false;
        }
        const auto& ehdr = eora_file.header();
        if (ehdr.d_latent != static_cast<uint32_t>(cfg_.d_latent) ||
            ehdr.h_expert != static_cast<uint32_t>(cfg_.n_ff_exp) ||
            ehdr.n_experts != static_cast<uint32_t>(cfg_.n_experts)) {
            if (err) {
                *err = "EoRA sidecar dims mismatch Nemochonk model (" +
                       std::to_string(ehdr.d_latent) + "x" + std::to_string(ehdr.h_expert) +
                       " E=" + std::to_string(ehdr.n_experts) + ")";
            }
            return false;
        }

        size_t uploaded_bytes = 0u;
        uint32_t n_up = 0u;
        uint32_t n_dn = 0u;
        auto upload_chunked = [&](VkBufferRef& dst, const uint8_t* src, uint64_t bytes) -> bool {
            dst = weight_arena_.alloc(static_cast<size_t>(bytes), 256);
            if (!dst.valid()) {
                if (err) *err = "Failed to allocate Vulkan buffer for EoRA sidecar payload";
                return false;
            }
            constexpr uint64_t kChunk = 32ULL << 20;
            for (uint64_t off = 0; off < bytes; off += kChunk) {
                const uint64_t cur = std::min(kChunk, bytes - off);
                if (!rt_->upload_to_buffer(dst, src + off, static_cast<size_t>(cur), static_cast<size_t>(off))) {
                    if (err) *err = "Failed to upload EoRA sidecar payload to GPU";
                    return false;
                }
            }
            uploaded_bytes += static_cast<size_t>(bytes);
            return true;
        };

        for (const auto& e : eora_file.entries()) {
            if (e.layer_id >= layers_.size() || !layers_[e.layer_id].is_moe) {
                if (err) *err = "EoRA sidecar references non-MoE layer " + std::to_string(e.layer_id);
                return false;
            }
            auto& lw = layers_[e.layer_id];
            uint64_t map_bytes = 0ull, a_bytes = 0ull, b_bytes = 0ull;
            if (!strix::eora::compute_entry_byte_sizes(e, ehdr.n_experts, &map_bytes, &a_bytes, &b_bytes)) {
                if (err) *err = "EoRA sidecar byte size overflow";
                return false;
            }
            const bool is_sparse = (e.layout_mode == static_cast<uint32_t>(strix::eora::LayoutMode::SparseExperts));
            const bool shared_a  = (e.entry_flags & strix::eora::kEntryFlagSharedAF32) != 0u;
            if (e.proj_kind == static_cast<uint32_t>(strix::eora::ProjKind::MoeUp)) {
                if (!upload_chunked(lw.eora_up_a, eora_file.ptr_at(e.a_offset), a_bytes)) return false;
                if (!upload_chunked(lw.eora_up_b, eora_file.ptr_at(e.b_offset), b_bytes)) return false;
                if (is_sparse && !upload_chunked(lw.eora_up_map, eora_file.ptr_at(e.map_offset), map_bytes)) return false;
                lw.eora_up_rank     = e.rank;
                lw.eora_up_shared_a = shared_a;
                ++n_up;
            } else {
                if (!upload_chunked(lw.eora_dn_a, eora_file.ptr_at(e.a_offset), a_bytes)) return false;
                if (!upload_chunked(lw.eora_dn_b, eora_file.ptr_at(e.b_offset), b_bytes)) return false;
                if (is_sparse && !upload_chunked(lw.eora_dn_map, eora_file.ptr_at(e.map_offset), map_bytes)) return false;
                lw.eora_dn_rank     = e.rank;
                lw.eora_dn_shared_a = shared_a;
                ++n_dn;
            }
        }

        has_eora_       = (n_up > 0u || n_dn > 0u);
        eora_bytes_     = uploaded_bytes;
        eora_up_layers_ = n_up;
        eora_dn_layers_ = n_dn;
        std::fprintf(stderr, "[nemochonk] EoRA-Eig sidecar loaded: %s (up_layers=%u down_layers=%u gpu=%.2f MiB)\n",
                     opts_.eora_path.c_str(), n_up, n_dn,
                     static_cast<double>(uploaded_bytes) / (1024.0 * 1024.0));
    }

    return true;
}

bool NemochonkRunner::allocate_scratch(std::string* err) {
    state_arena_.init(rt_, 128ULL << 20, /*host_cached=*/false, /*device_only=*/false);

    int32_t n_gdp = 0;
    int32_t n_mqa = 0;
    for (const auto& lw : layers_) {
        if (lw.is_mqa) ++n_mqa;
        else ++n_gdp;
    }

    const size_t max_b = static_cast<size_t>(cfg_.max_batch);
    const size_t vk_max = static_cast<size_t>(std::max<int32_t>(1, snap_verify_k_));
    const size_t seq_max = static_cast<size_t>(cfg_.max_seq_len);
    const size_t d_mod = static_cast<size_t>(cfg_.d_model);

    sc_.gdp_conv_state.resize(static_cast<size_t>(n_gdp));
    sc_.gdp_state.resize(static_cast<size_t>(n_gdp));
    sc_.gdp_conv_snap.resize(static_cast<size_t>(n_gdp));
    sc_.gdp_state_snap.resize(static_cast<size_t>(n_gdp));

    const size_t conv_st_bytes = 3ULL * static_cast<size_t>(cfg_.gdp_conv_ch) * sizeof(float);
    const size_t gdp_st_bytes  = static_cast<size_t>(cfg_.gdp_heads) * cfg_.gdp_v * cfg_.gdp_d * sizeof(float);
    for (int32_t g = 0; g < n_gdp; ++g) {
        sc_.gdp_conv_state[g] = state_arena_.alloc_zeroed(conv_st_bytes, 256);
        sc_.gdp_state[g]      = state_arena_.alloc_zeroed(gdp_st_bytes, 256);
        sc_.gdp_conv_snap[g]  = state_arena_.alloc_zeroed(vk_max * conv_st_bytes, 256);
        sc_.gdp_state_snap[g] = state_arena_.alloc_zeroed(vk_max * gdp_st_bytes, 256);
    }

    sc_.mqa_k_cache.resize(static_cast<size_t>(n_mqa));
    sc_.mqa_v_cache.resize(static_cast<size_t>(n_mqa));
    sc_.mqa_idx_k_cache.resize(static_cast<size_t>(n_mqa));
    const size_t kv_bytes  = seq_max * static_cast<size_t>(cfg_.n_head_dim) * sizeof(uint16_t);
    const size_t idx_bytes = seq_max * static_cast<size_t>(cfg_.idx_dim) * sizeof(uint16_t);
    for (int32_t m = 0; m < n_mqa; ++m) {
        sc_.mqa_k_cache[m]     = state_arena_.alloc_zeroed(kv_bytes, 256);
        sc_.mqa_v_cache[m]     = state_arena_.alloc_zeroed(kv_bytes, 256);
        sc_.mqa_idx_k_cache[m] = state_arena_.alloc_zeroed(idx_bytes, 256);
    }

    sc_.emb_in        = state_arena_.alloc_host(max_b * d_mod * sizeof(float), 256);
    sc_.streams       = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_hc_streams) * d_mod * sizeof(float), 256);
    sc_.cur_norm      = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);
    sc_.shortcut_norm = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);
    sc_.qkvgba        = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.gdp_qkvgba_dim) * sizeof(float), 256);
    sc_.conv_out      = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.gdp_conv_ch) * sizeof(float), 256);
    sc_.ba_buf        = state_arena_.alloc(max_b * 96ULL * sizeof(float), 256);
    sc_.attn_y        = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.mqa_q_dim) * sizeof(float), 256);
    sc_.proj_out      = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);

    sc_.idx_q_norm    = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);
    sc_.idx_q         = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.idx_heads * cfg_.idx_dim) * sizeof(float), 256);
    sc_.idx_w         = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.idx_heads) * sizeof(float), 256);
    sc_.idx_scores    = state_arena_.alloc(max_b * seq_max * sizeof(float), 256);
    sc_.idx_sel_cells = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.idx_topk) * sizeof(uint32_t), 256);
    sc_.idx_sel_count = state_arena_.alloc(max_b * sizeof(uint32_t), 256);

    sc_.ffn_mid       = state_arena_.alloc(max_b * static_cast<size_t>(std::max<int32_t>(cfg_.n_ff_dense, cfg_.gdp_qkvgba_dim)) * sizeof(float), 256);
    sc_.shexp_mid     = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_ff_shexp) * sizeof(float), 256);
    sc_.shexp_out     = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);
    sc_.moe_lat       = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.d_latent) * sizeof(float), 256);
    sc_.moe_x_rot     = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.d_latent) * sizeof(float), 256);
    sc_.moe_logits    = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_experts) * sizeof(float), 256);
    sc_.moe_topk_ids  = state_arena_.alloc_host(max_b * static_cast<size_t>(cfg_.n_experts_used) * sizeof(uint32_t), 256);
    sc_.moe_topk_wts  = state_arena_.alloc_host(max_b * static_cast<size_t>(cfg_.n_experts_used) * sizeof(float), 256);
    sc_.moe_groups       = state_arena_.alloc(4096ULL * 20ULL * sizeof(uint32_t), 256);
    sc_.moe_group_meta   = state_arena_.alloc(4ULL * sizeof(uint32_t), 256);
    sc_.moe_indirect     = state_arena_.alloc(8ULL * sizeof(uint32_t), 256);
    sc_.moe_act_rot      = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_experts_used) * static_cast<size_t>(cfg_.n_ff_exp) * sizeof(float), 256);
    sc_.moe_partials     = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_experts_used) * static_cast<size_t>(cfg_.d_latent) * sizeof(float), 256);
    if (has_eora_) {
        sc_.moe_eora_z   = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_experts_used) * static_cast<size_t>(strix::eora::kEoraMaxRank) * sizeof(float), 256);
    }
    sc_.moe_lat_out      = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.d_latent) * sizeof(float), 256);
    sc_.moe_post_out     = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);

    sc_.act_q8_q         = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_ff_dense), 256);
    sc_.act_q8_ds        = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_ff_dense / 32) * sizeof(float), 256);
    sc_.act_q8_b_q       = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_ff_dense), 256);
    sc_.act_q8_b_ds      = state_arena_.alloc(max_b * static_cast<size_t>(cfg_.n_ff_dense / 32) * sizeof(float), 256);

    sc_.mqa_split_out    = state_arena_.alloc(vk_max * 16ULL * 16ULL * 260ULL * sizeof(float), 256);
    sc_.verify_tree_meta = state_arena_.alloc_host_zeroed(48ULL * sizeof(uint32_t), 256);

    sc_.final_hidden     = state_arena_.alloc_host(max_b * d_mod * sizeof(float), 256);
    if (!prefix_stage_.valid()) {
        prefix_stage_ = rt_->alloc_buffer(32ULL << 20, /*host_cached=*/true, /*device_only=*/false);
    }
    sc_.mtp_h_in         = state_arena_.alloc(32ULL * d_mod * sizeof(float), 256);
    sc_.mtp_emb_cat      = state_arena_.alloc(max_b * 2ULL * d_mod * sizeof(float), 256);
    sc_.mtp_res          = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);
    sc_.mtp_out          = state_arena_.alloc(max_b * d_mod * sizeof(float), 256);
    sc_.mtp_last_h       = state_arena_.alloc(d_mod * sizeof(float), 256);

    sc_.logits           = state_arena_.alloc_host(vk_max * static_cast<size_t>(cfg_.vocab_size) * sizeof(float), 256);
    sc_.lm_extrema_vals  = state_arena_.alloc_host(vk_max * 4096ULL * sizeof(float), 256);
    sc_.lm_extrema_ids   = state_arena_.alloc_host(vk_max * 4096ULL * sizeof(uint32_t), 256);
    sc_.argmax_out    = state_arena_.alloc_host(vk_max * sizeof(uint32_t), 256);
    sc_.argmax_val    = state_arena_.alloc_host(vk_max * sizeof(float), 256);

    sc_.step_ctrl     = state_arena_.alloc_host_zeroed(16ULL * sizeof(uint32_t), 256);

    const bool alloc_cpu_moe_xfer = (has_cpu_moe_ ||
                                     opts_.arena_budget_mb > 0 ||
                                     opts_.vram_expert_budget_mb > 0 ||
                                     !opts_.gmoe_profile_path.empty());
    if (alloc_cpu_moe_xfer) {
        host_cpu_moe_in_  = rt_->alloc_buffer(max_b * static_cast<size_t>(cfg_.d_latent) * sizeof(float), true, false);
        host_cpu_moe_log_ = rt_->alloc_buffer(max_b * static_cast<size_t>(cfg_.n_experts) * sizeof(float), true, false);
        host_cpu_moe_out_ = rt_->alloc_buffer(max_b * static_cast<size_t>(cfg_.d_latent) * sizeof(float), true, false);
        if (!host_cpu_moe_in_.valid() || !host_cpu_moe_log_.valid() || !host_cpu_moe_out_.valid()) {
            if (err) *err = "Failed to alloc host buffers for CPU MoE fallback";
            return false;
        }
    }

    if (!sc_.emb_in.valid() || !sc_.logits.valid() || !sc_.step_ctrl.valid()) {
        if (err) *err = "Failed to allocate Nemochonk scratch state arena";
        return false;
    }
    return true;
}

void NemochonkRunner::sync_mirror_scratch(Qwen4Scratch& mirror_scratch) {
    mirror_scratch.emb_in          = sc_.emb_in;
    mirror_scratch.final_hidden    = sc_.final_hidden;
    mirror_scratch.q8_act_q        = sc_.act_q8_q;
    mirror_scratch.q8_act_ds       = sc_.act_q8_ds;
    mirror_scratch.mtp_h_in        = sc_.mtp_h_in;
    mirror_scratch.logits          = sc_.logits;
    mirror_scratch.lm_extrema_vals = sc_.lm_extrema_vals;
    mirror_scratch.lm_extrema_ids  = sc_.lm_extrema_ids;
    mirror_scratch.argmax_out      = sc_.argmax_out;
    mirror_scratch.argmax_val      = sc_.argmax_val;
}

// ============================================================================
// Low-level Nemochonk Shader Dispatchers
// ============================================================================

void NemochonkRunner::cmd_barrier(VkCommandBuffer cb, bool host_visible) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)host_visible;
#else
    if (vk_) vk_->invalidate_q8();
    if (host_visible) rt_->cmd_barrier_host_read(cb);
    else rt_->cmd_barrier_compute(cb);
#endif
}

void NemochonkRunner::cmd_ops_strided_copy(VkCommandBuffer cb, uint64_t src_bda, uint64_t dst_bda,
                                             uint32_t cols, uint32_t batch, uint32_t col_off, uint32_t dst_stride) {
    PcNemochonkOps pc{src_bda, dst_bda, static_cast<uint64_t>(col_off), static_cast<uint64_t>(dst_stride),
                      0, 0, 0, 8u, cols, batch, 0.0f, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), batch, 1u, 1u);
}

void NemochonkRunner::dispatch_grouped_linear(VkCommandBuffer cb,
                                              const TensorRef& single_ref,
                                              const std::vector<NemochonkSubProj>& sub_projs,
                                              uint32_t total_stride,
                                              uint64_t in_bda,
                                              uint32_t batch) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)single_ref; (void)sub_projs; (void)total_stride; (void)in_bda; (void)batch;
#else
    if (single_ref.valid()) {
        vk_->cmd_linear(cb, single_ref, in_bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.qkvgba.bda, batch, false);
        return;
    }
    for (const auto& sp : sub_projs) {
        if (batch == 1u) {
            vk_->cmd_linear(cb, sp.weight, in_bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda,
                            sc_.qkvgba.bda + static_cast<uint64_t>(sp.col_offset) * sizeof(float), 1u, false);
        } else {
            vk_->cmd_linear(cb, sp.weight, in_bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.ffn_mid.bda, batch, false);
            cmd_barrier(cb);
            cmd_ops_strided_copy(cb, sc_.ffn_mid.bda, sc_.qkvgba.bda, sp.out_dim, batch, sp.col_offset, total_stride);
            cmd_barrier(cb);
        }
    }
#endif
}

void NemochonkRunner::cmd_ops_hc_broadcast(VkCommandBuffer cb, uint64_t emb_bda, uint64_t streams_bda, uint32_t batch) {
    const uint32_t total = batch * static_cast<uint32_t>(cfg_.d_model);
    PcNemochonkOps pc{emb_bda, streams_bda, 0, 0, 0, 0, 0, 0u, static_cast<uint32_t>(cfg_.d_model), batch, 0.0f, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), (total + 127u) >> 7, 1u, 1u);
}

void NemochonkRunner::cmd_ops_hc_read_norm(VkCommandBuffer cb,
                                           uint64_t streams_bda,
                                           uint64_t hc_read_a_bda, uint64_t norm_a_bda, uint64_t out_a_bda,
                                           uint64_t hc_read_b_bda, uint64_t norm_b_bda, uint64_t out_b_bda,
                                           uint32_t batch) {
    PcNemochonkOps pc{streams_bda, hc_read_a_bda, norm_a_bda, out_a_bda,
                      hc_read_b_bda, norm_b_bda, out_b_bda,
                      1u, static_cast<uint32_t>(cfg_.d_model), batch, cfg_.rms_eps, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), batch, 1u, 1u);
}

void NemochonkRunner::cmd_ops_hc_write(VkCommandBuffer cb, uint64_t streams_bda, uint64_t mix_bda,
                                       uint64_t write_bda, uint64_t update_bda, uint32_t batch) {
    const uint32_t d4 = static_cast<uint32_t>(cfg_.d_model) >> 2u;
    PcNemochonkOps pc{streams_bda, mix_bda, write_bda, update_bda, 0, 0, 0,
                      2u, static_cast<uint32_t>(cfg_.d_model), batch, 0.0f, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), (batch * d4 + 127u) >> 7, 1u, 1u);
}

void NemochonkRunner::cmd_ops_clamped_relu2(VkCommandBuffer cb, uint64_t data_bda, uint32_t total_elems) {
    PcNemochonkOps pc{data_bda, 0, 0, 0, 0, 0, 0, 3u, total_elems, 0u, cfg_.relu_clamp, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), (total_elems + 127u) >> 7, 1u, 1u);
}

void NemochonkRunner::cmd_ops_add(VkCommandBuffer cb, uint64_t dst_or_a, uint64_t b, uint64_t c_or_zero,
                                  uint32_t total_elems, bool in_place, float scale) {
    PcNemochonkOps pc{dst_or_a, b, c_or_zero, 0, 0, 0, 0, 4u, total_elems, in_place ? 1u : 0u, scale, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), (total_elems + 127u) >> 7, 1u, 1u);
}

void NemochonkRunner::cmd_ops_add3_inplace(VkCommandBuffer cb, uint64_t dst_a, uint64_t b, uint64_t c, uint32_t total_elems) {
    PcNemochonkOps pc{dst_a, b, c, 0, 0, 0, 0, 4u, total_elems, 2u, 1.0f, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), (total_elems + 127u) >> 7, 1u, 1u);
}

void NemochonkRunner::cmd_ops_rmsnorm(VkCommandBuffer cb, uint64_t x_bda, uint64_t w_bda, uint64_t out_bda,
                                      uint32_t dim, uint32_t batch) {
    PcNemochonkOps pc{x_bda, w_bda, out_bda, 0, 0, 0, 0, 5u, dim, batch, cfg_.rms_eps, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), batch, 1u, 1u);
}

void NemochonkRunner::cmd_ops_mtp_eh_norm(VkCommandBuffer cb, uint64_t emb_bda, uint64_t h_bda,
                                          uint64_t enorm_bda, uint64_t hnorm_bda, uint64_t out_bda, uint32_t batch) {
    PcNemochonkOps pc{emb_bda, h_bda, enorm_bda, hnorm_bda, out_bda, 0, 0,
                      6u, static_cast<uint32_t>(cfg_.d_model), batch, cfg_.rms_eps, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), batch, 1u, 1u);
}

void NemochonkRunner::cmd_ops_layernorm(VkCommandBuffer cb, uint64_t x_bda, uint64_t w_bda, uint64_t b_bda,
                                        uint64_t out_bda, uint32_t dim, uint32_t batch) {
    PcNemochonkOps pc{x_bda, w_bda, b_bda, out_bda, 0, 0, 0, 7u, dim, batch, cfg_.ln_eps, 0u};
    rt_->cmd_dispatch(cb, pipe_ops_, &pc, sizeof(pc), batch, 1u, 1u);
}

// ============================================================================
// Layer & MTP Recording
// ============================================================================

void NemochonkRunner::record_layer_forward(VkCommandBuffer cb,
                                           int32_t layer_idx,
                                           int32_t batch,
                                           int32_t base_pos,
                                           bool commit_state,
                                           bool use_verify_snap,
                                           bool use_ctrl_block,
                                           bool is_tree_verify) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)layer_idx; (void)batch; (void)base_pos;
    (void)commit_state; (void)use_verify_snap; (void)use_ctrl_block; (void)is_tree_verify;
    return;
#else
    const NemochonkLayerWeights& lw = layers_[static_cast<size_t>(layer_idx)];
    const uint32_t ub = static_cast<uint32_t>(batch);
    const uint32_t d_mod = static_cast<uint32_t>(cfg_.d_model);

    // 1. Pre-attention HC read + optional shortcut HC read (BEFORE hc_attn_write!)
    if (lw.is_moe) {
        cmd_ops_hc_read_norm(cb, sc_.streams.bda,
                             lw.hc_attn_read.bda, lw.attn_norm.bda, sc_.cur_norm.bda,
                             lw.hc_moe_read.bda, lw.ffn_pre_exp_norm.bda, sc_.shortcut_norm.bda,
                             ub);
    } else {
        cmd_ops_hc_read_norm(cb, sc_.streams.bda,
                             lw.hc_attn_read.bda, lw.attn_norm.bda, sc_.cur_norm.bda,
                             0, 0, 0, ub);
    }
    cmd_barrier(cb);

    // 2. Attention / Householder-3 GDP
    if (!lw.is_mqa) {
        const int32_t g = lw.gdp_slot;
        const uint32_t tree_bit = is_tree_verify ? 2u : 0u;
        const uint64_t tree_bda = is_tree_verify ? sc_.verify_tree_meta.bda : 0ul;

        dispatch_grouped_linear(cb, lw.gdp_qkvgba, lw.gdp_sub_projs,
                                static_cast<uint32_t>(cfg_.gdp_qkvgba_dim), sc_.cur_norm.bda, ub);
        cmd_barrier(cb);

        if (ub == 1u && commit_state && !use_verify_snap) {
            // Fused B=1 conv + SiLU + state roll + L2 norm + beta/decay
            PcNemochonkGdp pc4{
                sc_.qkvgba.bda, lw.ssm_conv1d.bda, sc_.gdp_conv_state[g].bda, sc_.conv_out.bda,
                sc_.ba_buf.bda, sc_.gdp_state[g].bda, sc_.attn_y.bda,
                lw.ssm_a.bda, lw.ssm_dt.bda,
                4u, 1u, 1u, cfg_.ln_eps
            };
            rt_->cmd_dispatch(cb, pipe_gdp_, &pc4, sizeof(pc4), 34u, 1u, 1u);
            cmd_barrier(cb);
        } else {
            PcNemochonkGdp pc0{
                sc_.qkvgba.bda, lw.ssm_conv1d.bda, sc_.gdp_conv_state[g].bda, sc_.conv_out.bda,
                sc_.ba_buf.bda, sc_.gdp_state[g].bda, sc_.attn_y.bda,
                use_verify_snap ? sc_.gdp_conv_snap[g].bda : 0ul, tree_bda,
                0u, ub, (commit_state ? 1u : 0u) | tree_bit, cfg_.ln_eps
            };
            rt_->cmd_dispatch(cb, pipe_gdp_, &pc0, sizeof(pc0), 132u, 1u, 1u);
            cmd_barrier(cb);

            PcNemochonkGdp pc1{
                sc_.qkvgba.bda, lw.ssm_conv1d.bda, sc_.gdp_conv_state[g].bda, sc_.conv_out.bda,
                sc_.ba_buf.bda, sc_.gdp_state[g].bda, sc_.attn_y.bda,
                lw.ssm_a.bda, lw.ssm_dt.bda,
                1u, ub, 0u, cfg_.ln_eps
            };
            rt_->cmd_dispatch(cb, pipe_gdp_, &pc1, sizeof(pc1), (ub * 97u + 3u) >> 2, 1u, 1u);
            cmd_barrier(cb);
        }

        // Recurrence
        PcNemochonkGdp pc2{
            sc_.qkvgba.bda, lw.ssm_conv1d.bda, sc_.gdp_conv_state[g].bda, sc_.conv_out.bda,
            sc_.ba_buf.bda, sc_.gdp_state[g].bda, sc_.attn_y.bda,
            use_verify_snap ? sc_.gdp_state_snap[g].bda : 0ul, tree_bda,
            2u, ub, (use_verify_snap ? 1u : 0u) | tree_bit, 0.0f
        };
        rt_->cmd_dispatch(cb, pipe_gdp_, &pc2, sizeof(pc2), 384u, 1u, 1u);
        cmd_barrier(cb);

        // y *= SiLU(gate) -> per-head RMSNorm(1e-5) * ssm_norm
        PcNemochonkGdp pc3{
            sc_.qkvgba.bda, 0ul, 0ul, 0ul, 0ul, 0ul, sc_.attn_y.bda,
            lw.ssm_norm.bda, 0ul,
            3u, ub, 0u, cfg_.rms_eps
        };
        rt_->cmd_dispatch(cb, pipe_gdp_, &pc3, sizeof(pc3), (ub * 24u + 3u) >> 2, 1u, 1u);
        cmd_barrier(cb);

        vk_->cmd_linear(cb, lw.attn_output, sc_.attn_y.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.proj_out.bda, ub, false);
        cmd_barrier(cb);
    } else {
        // MQA layer + Indexer KV write
        const int32_t m = lw.mqa_slot;
        const uint32_t ubase = static_cast<uint32_t>(std::max(0, base_pos));
        const uint32_t mflags = (use_ctrl_block ? 1u : 0u) | (is_tree_verify ? 4u : 0u);
        const uint64_t ctrl_bda = use_ctrl_block ? sc_.step_ctrl.bda
                                                 : (is_tree_verify ? sc_.verify_tree_meta.bda : 0ul);

        dispatch_grouped_linear(cb, lw.mqa_qkv_idxk, lw.mqa_sub_projs, 4736u, sc_.cur_norm.bda, ub);
        cmd_barrier(cb);

        PcNemochonkMqa pm0{
            sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda, sc_.mqa_idx_k_cache[m].bda,
            lw.idx_k_norm_w.bda, lw.idx_k_norm_b.bda, ctrl_bda,
            0u, ubase, ub, 4736u, use_ctrl_block ? 1u : 0u, cfg_.ln_eps
        };
        rt_->cmd_dispatch(cb, pipe_mqa_, &pm0, sizeof(pm0), ub, 1u, 1u);

        const uint32_t max_kv_len = ubase + ub;
        bool sparse_active = false;
        if (!use_ctrl_block && max_kv_len > static_cast<uint32_t>(cfg_.idx_topk)) {
            sparse_active = true;
            cmd_ops_layernorm(cb, sc_.cur_norm.bda, lw.idx_q_norm_w.bda, lw.idx_q_norm_b.bda, sc_.idx_q_norm.bda, d_mod, ub);
            cmd_barrier(cb);
            vk_->cmd_linear(cb, lw.idx_attn_q_b, sc_.idx_q_norm.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.idx_q.bda, ub, false);
            vk_->cmd_linear(cb, lw.idx_proj, sc_.cur_norm.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.idx_w.bda, ub, false);
            cmd_barrier(cb);

            PcNemochonkMqa pm1{
                sc_.idx_q.bda, sc_.mqa_idx_k_cache[m].bda, 0ul, sc_.idx_w.bda,
                sc_.idx_scores.bda, 0ul, is_tree_verify ? sc_.verify_tree_meta.bda : 0ul,
                1u, ubase, ub, static_cast<uint32_t>(cfg_.max_seq_len), is_tree_verify ? 4u : 0u, cfg_.idx_proj_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm1, sizeof(pm1), (max_kv_len + 3u) >> 2, ub, 1u);
            cmd_barrier(cb);

            PcNemochonkMqa pm2{
                0ul, 0ul, sc_.idx_sel_count.bda, 0ul,
                sc_.idx_scores.bda, sc_.idx_sel_cells.bda, is_tree_verify ? sc_.verify_tree_meta.bda : 0ul,
                2u, ubase, ub, static_cast<uint32_t>(cfg_.max_seq_len), is_tree_verify ? 4u : 0u, 0.0f
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm2, sizeof(pm2), ub, 1u, 1u);
            cmd_barrier(cb);
        } else {
            cmd_barrier(cb);
        }

        if (ub >= 8u && !use_ctrl_block && !is_tree_verify) {
            PcNemochonkMqa pm3{
                sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda,
                sparse_active ? sc_.idx_sel_cells.bda : 0ul,
                sc_.attn_y.bda,
                sparse_active ? sc_.idx_sel_count.bda : 0ul,
                0ul,
                3u, ubase, ub, 4736u, 0u, cfg_.mqa_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_shared_, &pm3, sizeof(pm3), ub * 2u, 1u, 1u);
        } else if (!is_tree_verify && ub <= 4u) {
            // 16-Head Shared-KV Split-KV Decode (16x less KV DRAM reads, 16-CU saturation!)
            PcNemochonkMqa pm5{
                sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda,
                sparse_active ? sc_.idx_sel_cells.bda : 0ul,
                sc_.mqa_split_out.bda,
                sparse_active ? sc_.idx_sel_count.bda : 0ul,
                ctrl_bda,
                5u, ubase, ub, 4736u, use_ctrl_block ? 1u : 0u, cfg_.mqa_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm5, sizeof(pm5), 16u, ub, 1u);
            cmd_barrier(cb);

            PcNemochonkMqa pm6{
                0ul, 0ul, 0ul, 0ul,
                sc_.attn_y.bda, sc_.mqa_split_out.bda, 0ul,
                6u, ubase, ub, 4736u, 0u, 0.0f
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm6, sizeof(pm6), 16u, ub, 1u);
        } else {
            PcNemochonkMqa pm3{
                sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda,
                sparse_active ? sc_.idx_sel_cells.bda : 0ul,
                sc_.attn_y.bda,
                sparse_active ? sc_.idx_sel_count.bda : 0ul,
                ctrl_bda,
                3u, ubase, ub, 4736u, mflags, cfg_.mqa_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm3, sizeof(pm3), ub * 16u, 1u, 1u);
        }
        cmd_barrier(cb);

        vk_->cmd_linear(cb, lw.attn_output, sc_.attn_y.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.proj_out.bda, ub, false);
        cmd_barrier(cb);
    }

    // 3. HC Attn Write
    cmd_ops_hc_write(cb, sc_.streams.bda, lw.hc_attn_mix.bda, lw.hc_attn_write.bda, sc_.proj_out.bda, ub);
    cmd_barrier(cb);

    if (!lw.has_ffn) return;

    // 4. FFN / STRIXM5 MoE
    cmd_ops_hc_read_norm(cb, sc_.streams.bda, lw.hc_ffn_read.bda, lw.ffn_norm.bda, sc_.cur_norm.bda, 0, 0, 0, ub);
    cmd_barrier(cb);

    if (!lw.is_moe) {
        vk_->cmd_linear(cb, lw.ffn_up, sc_.cur_norm.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.ffn_mid.bda, ub, false);
        cmd_barrier(cb);
        cmd_ops_clamped_relu2(cb, sc_.ffn_mid.bda, ub * static_cast<uint32_t>(cfg_.n_ff_dense));
        cmd_barrier(cb);
        vk_->cmd_linear(cb, lw.ffn_down, sc_.ffn_mid.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.proj_out.bda, ub, false);
        cmd_barrier(cb);
    } else {
        // Independent Q8 scratch (act_q8_q vs act_q8_b_q) eliminates B>=2 DP4A race cleanly!
        vk_->cmd_linear(cb, lw.ffn_gate_inp, sc_.shortcut_norm.bda, 0ul, 0ul, sc_.moe_logits.bda, ub, false);
        vk_->cmd_linear(cb, lw.ffn_latent_down, sc_.shortcut_norm.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_lat.bda, ub, false);
        vk_->cmd_linear(cb, lw.ffn_up_shexp, sc_.cur_norm.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_mid.bda, ub, false);
        cmd_barrier(cb);

        cmd_ops_clamped_relu2(cb, sc_.shexp_mid.bda, ub * static_cast<uint32_t>(cfg_.n_ff_shexp));

        bool run_gpu_moe = lw.moe_on_gpu;
        bool cpu_split_ran = false;
        if (lw.moe_on_gpu && expert_mgr_for_layer(static_cast<uint32_t>(lw.layer_idx)).is_initialized() && host_cpu_moe_in_.valid()) {
            cmd_barrier(cb, /*host_visible=*/true);
            vk_->cmd_copy_f32(cb, sc_.moe_lat.bda, host_cpu_moe_in_.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            vk_->cmd_copy_f32(cb, sc_.moe_logits.bda, host_cpu_moe_log_.bda, ub * static_cast<uint32_t>(cfg_.n_experts));
            cmd_barrier(cb, true);
            rt_->end_cmd(cb);
            rt_->submit_and_wait(cb);

            cpu_split_ran = resolve_or_cpu_split_moe(layer_idx, batch);
            run_gpu_moe = !cpu_split_ran;

            if (vk_) vk_->invalidate_q8();
            rt_->begin_cmd(cb, true);
        }

        if (run_gpu_moe) {
            const bool adk_on = (opts_.adaptive_k_threshold > 0.0f && opts_.adaptive_k_threshold < 0.999f);
            const uint32_t min_k_flag = adk_on
                ? ((static_cast<uint32_t>(std::clamp(opts_.adaptive_k_min, 1, cfg_.n_experts_used)) & 0xFFu) << 16u)
                : 0u;
            const float m0_clamp = adk_on ? opts_.adaptive_k_threshold : cfg_.relu_clamp;
            const uint32_t up2_flag = (lw.up_bits == 2u) ? 4u : 0u;

            PcNemochonkMoe pm0{
                sc_.moe_lat.bda, lw.has_up_inv_s ? lw.strixm5_up_inv_s.bda : 0ul,
                sc_.moe_x_rot.bda, sc_.moe_logits.bda, lw.exp_probs_b.bda,
                sc_.moe_topk_ids.bda, sc_.moe_topk_wts.bda, 0ul,
                0u, ub, min_k_flag, cfg_.routed_scale, m0_clamp, 0u
            };
            rt_->cmd_dispatch(cb, pipe_moe_m0_, &pm0, sizeof(pm0), ub, 1u, 1u);
            cmd_barrier(cb);

            // Launch ffn_down_shexp (writes shexp_out) concurrently with STRIXM5 MoE kernels!
            vk_->cmd_linear(cb, lw.ffn_down_shexp, sc_.shexp_mid.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_out.bda, ub, false);

            const bool use_eora_up = (lw.eora_up_rank > 0u);
            const uint32_t eora_up_pad = use_eora_up
                ? (lw.eora_up_rank | (lw.eora_up_shared_a ? 0u : 0x10000u))
                : 0u;
            if (use_eora_up) {
                const uint32_t topk = static_cast<uint32_t>(cfg_.n_experts_used);
                const uint32_t n_items = lw.eora_up_shared_a ? ub : (ub * topk);
                PcNemochonkEora pe{
                    lw.eora_up_a.bda, sc_.moe_x_rot.bda, sc_.moe_eora_z.bda,
                    sc_.moe_topk_ids.bda, lw.eora_up_map.valid() ? lw.eora_up_map.bda : 0ul,
                    lw.eora_up_shared_a ? 0u : 1u, lw.eora_up_rank,
                    static_cast<uint32_t>(cfg_.d_latent), static_cast<uint32_t>(cfg_.n_ff_exp),
                    n_items, topk, 0u, static_cast<uint32_t>(cfg_.n_experts)
                };
                rt_->cmd_dispatch(cb, lw.eora_up_shared_a ? pipe_eora_proj_shared_ : pipe_eora_proj_sparse_,
                                  &pe, sizeof(pe), lw.eora_up_rank, n_items, 1u);
                cmd_barrier(cb);
            }

            if (ub == 1u) {
                PcNemochonkMoe pm2{
                    lw.strixm5_experts.bda, sc_.moe_x_rot.bda, sc_.moe_topk_ids.bda, sc_.moe_act_rot.bda,
                    use_eora_up ? lw.eora_up_b.bda : 0ul,
                    use_eora_up ? sc_.moe_eora_z.bda : 0ul,
                    (use_eora_up && lw.eora_up_map.valid()) ? lw.eora_up_map.bda : 0ul,
                    0ul,
                    2u, 1u, 1u | up2_flag, cfg_.routed_scale, cfg_.relu_clamp, eora_up_pad
                };
                rt_->cmd_dispatch(cb, use_eora_up ? pipe_moe_m2_b1_eora_ : pipe_moe_m2_b1_, &pm2, sizeof(pm2), 64u, 10u, 1u);
                cmd_barrier(cb);

                PcNemochonkMoe pm3{
                    lw.strixm5_experts.bda, sc_.moe_act_rot.bda, sc_.moe_topk_ids.bda, sc_.moe_partials.bda,
                    0ul, 0ul, 0ul, 0ul,
                    3u, 1u, 1u | up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u
                };
                rt_->cmd_dispatch(cb, pipe_moe_m3_b1_, &pm3, sizeof(pm3), 96u, 10u, 1u);
                cmd_barrier(cb);
            } else {
                const bool cap2 = (ub <= 2u);
                PcNemochonkMoe pm1{
                    sc_.moe_topk_ids.bda, sc_.moe_groups.bda, sc_.moe_group_meta.bda, sc_.moe_indirect.bda,
                    0ul, 0ul, 0ul, 0ul,
                    1u, ub, cap2 ? 2u : 0u, cfg_.routed_scale, cfg_.relu_clamp, 0u
                };
                rt_->cmd_dispatch(cb, pipe_moe_m1_, &pm1, sizeof(pm1), 1u, 1u, 1u);
                cmd_barrier(cb);

                const auto& p2 = use_eora_up
                    ? (cap2 ? pipe_moe_m2_v2_eora_ : pipe_moe_m2_grp8_eora_)
                    : (cap2 ? pipe_moe_m2_v2_ : pipe_moe_m2_grp8_);
                const auto& p3 = cap2 ? pipe_moe_m3_v2_ : pipe_moe_m3_grp8_;
                PcNemochonkMoe pm2{
                    lw.strixm5_experts.bda, sc_.moe_x_rot.bda, sc_.moe_groups.bda, sc_.moe_act_rot.bda,
                    use_eora_up ? lw.eora_up_b.bda : 0ul,
                    use_eora_up ? sc_.moe_eora_z.bda : 0ul,
                    (use_eora_up && lw.eora_up_map.valid()) ? lw.eora_up_map.bda : 0ul,
                    0ul,
                    2u, ub, up2_flag, cfg_.routed_scale, cfg_.relu_clamp, eora_up_pad
                };
                rt_->cmd_dispatch_indirect(cb, p2, &pm2, sizeof(pm2), sc_.moe_indirect.buffer, sc_.moe_indirect.offset);
                cmd_barrier(cb);

                PcNemochonkMoe pm3{
                    lw.strixm5_experts.bda, sc_.moe_act_rot.bda, sc_.moe_groups.bda, sc_.moe_partials.bda,
                    0ul, 0ul, 0ul, 0ul,
                    3u, ub, up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u
                };
                rt_->cmd_dispatch_indirect(cb, p3, &pm3, sizeof(pm3), sc_.moe_indirect.buffer, sc_.moe_indirect.offset + 16u);
                cmd_barrier(cb);
            }

            if (lw.eora_dn_rank > 0u) {
                const uint32_t topk = static_cast<uint32_t>(cfg_.n_experts_used);
                const uint32_t n_pairs = ub * topk;
                PcNemochonkEora pe_a{
                    lw.eora_dn_a.bda, sc_.moe_act_rot.bda, sc_.moe_eora_z.bda,
                    sc_.moe_topk_ids.bda, lw.eora_dn_map.valid() ? lw.eora_dn_map.bda : 0ul,
                    lw.eora_dn_shared_a ? 0u : 1u, lw.eora_dn_rank,
                    static_cast<uint32_t>(cfg_.n_ff_exp), static_cast<uint32_t>(cfg_.d_latent),
                    n_pairs, topk, 1u, static_cast<uint32_t>(cfg_.n_experts)
                };
                rt_->cmd_dispatch(cb, lw.eora_dn_shared_a ? pipe_eora_proj_shared_ : pipe_eora_proj_sparse_,
                                  &pe_a, sizeof(pe_a), lw.eora_dn_rank, n_pairs, 1u);
                cmd_barrier(cb);

                PcNemochonkEora pe_b{
                    lw.eora_dn_b.bda, sc_.moe_eora_z.bda, sc_.moe_partials.bda,
                    sc_.moe_topk_ids.bda, lw.eora_dn_map.valid() ? lw.eora_dn_map.bda : 0ul,
                    2u, lw.eora_dn_rank,
                    static_cast<uint32_t>(cfg_.n_ff_exp), static_cast<uint32_t>(cfg_.d_latent),
                    n_pairs, topk, 0u, static_cast<uint32_t>(cfg_.n_experts)
                };
                rt_->cmd_dispatch(cb, pipe_eora_add_down_, &pe_b, sizeof(pe_b),
                                  (static_cast<uint32_t>(cfg_.d_latent) + 3u) >> 2u, n_pairs, 1u);
                cmd_barrier(cb);
            }

            PcNemochonkMoe pm4{
                sc_.moe_partials.bda, sc_.moe_topk_wts.bda, sc_.moe_lat_out.bda, 0ul,
                0ul, 0ul, 0ul, 0ul,
                4u, ub, 0u, cfg_.routed_scale, cfg_.relu_clamp, 0u
            };
            rt_->cmd_dispatch(cb, pipe_moe_m4_, &pm4, sizeof(pm4), (ub * (static_cast<uint32_t>(cfg_.d_latent) >> 2u) + 127u) >> 7, 1u, 1u);
            cmd_barrier(cb);

            cmd_ops_rmsnorm(cb, sc_.moe_lat_out.bda, lw.ffn_routed_norm.bda, sc_.moe_lat.bda,
                            static_cast<uint32_t>(cfg_.d_latent), ub);
            cmd_barrier(cb);

            vk_->cmd_linear(cb, lw.ffn_latent_up, sc_.moe_lat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_post_out.bda, ub, false);
            cmd_barrier(cb);
        } else if (cpu_split_ran) {
            vk_->cmd_copy_f32(cb, host_cpu_moe_out_.bda, sc_.moe_lat_out.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            cmd_barrier(cb);

            cmd_ops_rmsnorm(cb, sc_.moe_lat_out.bda, lw.ffn_routed_norm.bda, sc_.moe_lat.bda,
                            static_cast<uint32_t>(cfg_.d_latent), ub);
            cmd_barrier(cb);

            vk_->cmd_linear(cb, lw.ffn_latent_up, sc_.moe_lat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_post_out.bda, ub, false);
            vk_->cmd_linear(cb, lw.ffn_down_shexp, sc_.shexp_mid.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_out.bda, ub, false);
            cmd_barrier(cb);
        } else {
            cmd_barrier(cb, /*host_visible=*/true);
            vk_->cmd_copy_f32(cb, sc_.moe_lat.bda, host_cpu_moe_in_.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            vk_->cmd_copy_f32(cb, sc_.moe_logits.bda, host_cpu_moe_log_.bda, ub * static_cast<uint32_t>(cfg_.n_experts));
            cmd_barrier(cb, true);
            rt_->end_cmd(cb);
            rt_->submit_and_wait(cb);

            run_cpu_moe_fallback(layer_idx, batch);

            rt_->begin_cmd(cb, true);
            vk_->cmd_copy_f32(cb, host_cpu_moe_out_.bda, sc_.moe_lat_out.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            cmd_barrier(cb);

            cmd_ops_rmsnorm(cb, sc_.moe_lat_out.bda, lw.ffn_routed_norm.bda, sc_.moe_lat.bda,
                            static_cast<uint32_t>(cfg_.d_latent), ub);
            cmd_barrier(cb);

            vk_->cmd_linear(cb, lw.ffn_latent_up, sc_.moe_lat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_post_out.bda, ub, false);
            vk_->cmd_linear(cb, lw.ffn_down_shexp, sc_.shexp_mid.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_out.bda, ub, false);
            cmd_barrier(cb);
        }

        cmd_ops_add(cb, sc_.shexp_out.bda, sc_.moe_post_out.bda, sc_.proj_out.bda, ub * d_mod, false, 1.0f);
        cmd_barrier(cb);
    }

    cmd_ops_hc_write(cb, sc_.streams.bda, lw.hc_ffn_mix.bda, lw.hc_ffn_write.bda, sc_.proj_out.bda, ub);
    cmd_barrier(cb);
#endif
}

void NemochonkRunner::record_mtp_forward(VkCommandBuffer cb,
                                         int32_t batch,
                                         int32_t mtp_pos,
                                         bool kv_only,
                                         bool use_ctrl_block,
                                         uint64_t h_in_bda,
                                         int32_t draft_topk) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)batch; (void)mtp_pos; (void)kv_only; (void)use_ctrl_block; (void)h_in_bda; (void)draft_topk;
    return;
#else
    const NemochonkLayerWeights& lw = layers_[static_cast<size_t>(cfg_.n_layers)];
    const uint32_t ub = static_cast<uint32_t>(batch);
    const uint32_t d_mod = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t slot0 = static_cast<uint32_t>(std::max(0, mtp_pos - 1));
    const int32_t m = lw.mqa_slot;
    const uint64_t effective_h_bda = (h_in_bda != 0) ? h_in_bda : sc_.mtp_h_in.bda;
    const uint32_t eff_k = (draft_topk > 0 && draft_topk < cfg_.n_experts_used)
        ? static_cast<uint32_t>(draft_topk)
        : static_cast<uint32_t>(cfg_.n_experts_used);
    const uint32_t k_flags = (eff_k << 8u);

    // 1. x = eh_proj @ concat(RMSNorm(emb, enorm), RMSNorm(h_in, hnorm))
    cmd_ops_mtp_eh_norm(cb, sc_.emb_in.bda, effective_h_bda,
                        lw.nextn_enorm.bda, lw.nextn_hnorm.bda, sc_.mtp_emb_cat.bda, ub);
    cmd_barrier(cb);
    vk_->cmd_linear(cb, lw.nextn_eh_proj, sc_.mtp_emb_cat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.mtp_res.bda, ub, false);
    cmd_barrier(cb);

    // 2. Attention QKV + Indexer K write
    cmd_ops_rmsnorm(cb, sc_.mtp_res.bda, lw.attn_norm.bda, sc_.cur_norm.bda, d_mod, ub);
    cmd_barrier(cb);
    dispatch_grouped_linear(cb, lw.mqa_qkv_idxk, lw.mqa_sub_projs, 4736u, sc_.cur_norm.bda, ub);
    cmd_barrier(cb);

    PcNemochonkMqa pm0{
        sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda, sc_.mqa_idx_k_cache[m].bda,
        lw.idx_k_norm_w.bda, lw.idx_k_norm_b.bda, use_ctrl_block ? sc_.step_ctrl.bda : 0ul,
        0u, slot0, ub, 4736u, use_ctrl_block ? 3u : 0u, cfg_.ln_eps
    };
    rt_->cmd_dispatch(cb, pipe_mqa_, &pm0, sizeof(pm0), ub, 1u, 1u);
    cmd_barrier(cb);

    if (kv_only) return;

    // 3. MQA Attention + Indexer (>2048)
    const uint32_t max_kv_len = slot0 + ub;
    bool sparse_active = false;
    if (!use_ctrl_block && max_kv_len > static_cast<uint32_t>(cfg_.idx_topk)) {
        sparse_active = true;
        cmd_ops_layernorm(cb, sc_.cur_norm.bda, lw.idx_q_norm_w.bda, lw.idx_q_norm_b.bda, sc_.idx_q_norm.bda, d_mod, ub);
        cmd_barrier(cb);
            vk_->cmd_linear(cb, lw.idx_attn_q_b, sc_.idx_q_norm.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.idx_q.bda, ub, false);
            vk_->cmd_linear(cb, lw.idx_proj, sc_.cur_norm.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.idx_w.bda, ub, false);
            cmd_barrier(cb);

            PcNemochonkMqa pm1{
                sc_.idx_q.bda, sc_.mqa_idx_k_cache[m].bda, 0ul, sc_.idx_w.bda,
                sc_.idx_scores.bda, 0ul, 0ul,
                1u, slot0, ub, static_cast<uint32_t>(cfg_.max_seq_len), 0u, cfg_.idx_proj_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm1, sizeof(pm1), (max_kv_len + 3u) >> 2, ub, 1u);
            cmd_barrier(cb);

            PcNemochonkMqa pm2{
                0ul, 0ul, sc_.idx_sel_count.bda, 0ul,
                sc_.idx_scores.bda, sc_.idx_sel_cells.bda, 0ul,
                2u, slot0, ub, static_cast<uint32_t>(cfg_.max_seq_len), 0u, 0.0f
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm2, sizeof(pm2), ub, 1u, 1u);
            cmd_barrier(cb);
        }

        if (ub == 1u && !use_ctrl_block && max_kv_len >= 64u) {
            PcNemochonkMqa pm5{
                sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda,
                sparse_active ? sc_.idx_sel_cells.bda : 0ul,
                sc_.mqa_split_out.bda,
                sparse_active ? sc_.idx_sel_count.bda : 0ul,
                0ul,
                5u, slot0, ub, 4736u, 0u, cfg_.mqa_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm5, sizeof(pm5), 16u, ub, 1u);
            cmd_barrier(cb);
            PcNemochonkMqa pm6{
                0ul, 0ul, 0ul, 0ul,
                sc_.attn_y.bda, sc_.mqa_split_out.bda, 0ul,
                6u, slot0, ub, 4736u, 0u, 0.0f
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm6, sizeof(pm6), 16u, ub, 1u);
        } else {
            PcNemochonkMqa pm3{
                sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda,
                sparse_active ? sc_.idx_sel_cells.bda : 0ul,
                sc_.attn_y.bda,
                sparse_active ? sc_.idx_sel_count.bda : 0ul,
                use_ctrl_block ? sc_.step_ctrl.bda : 0ul,
                3u, slot0, ub, 4736u, use_ctrl_block ? 3u : 0u, cfg_.mqa_scale
            };
            rt_->cmd_dispatch(cb, pipe_mqa_, &pm3, sizeof(pm3), ub * 16u, 1u, 1u);
        }
        cmd_barrier(cb);

        vk_->cmd_linear(cb, lw.attn_output, sc_.attn_y.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.proj_out.bda, ub, false);
        cmd_barrier(cb);

        // 4. residual = x + attn_out; routed = RMSNorm(x, ffn_pre_exp_norm); cur_norm = RMSNorm(residual, ffn_norm)
        cmd_ops_rmsnorm(cb, sc_.mtp_res.bda, lw.ffn_pre_exp_norm.bda, sc_.shortcut_norm.bda, d_mod, ub);
        cmd_ops_add(cb, sc_.mtp_res.bda, sc_.proj_out.bda, 0ul, ub * d_mod, true, 1.0f);
        cmd_barrier(cb);
        cmd_ops_rmsnorm(cb, sc_.mtp_res.bda, lw.ffn_norm.bda, sc_.cur_norm.bda, d_mod, ub);
        cmd_barrier(cb);

        // 5. STRIXM5 MoE + shared expert (independent Q8 buffers)
        vk_->cmd_linear(cb, lw.ffn_gate_inp, sc_.shortcut_norm.bda, 0ul, 0ul, sc_.moe_logits.bda, ub, false);
        vk_->cmd_linear(cb, lw.ffn_latent_down, sc_.shortcut_norm.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_lat.bda, ub, false);
        vk_->cmd_linear(cb, lw.ffn_up_shexp, sc_.cur_norm.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_mid.bda, ub, false);
        cmd_barrier(cb);

        cmd_ops_clamped_relu2(cb, sc_.shexp_mid.bda, ub * static_cast<uint32_t>(cfg_.n_ff_shexp));

        bool run_gpu_moe = lw.moe_on_gpu;
        bool cpu_split_ran = false;
        if (lw.moe_on_gpu && expert_mgr_for_layer(static_cast<uint32_t>(cfg_.n_layers)).is_initialized() && host_cpu_moe_in_.valid()) {
            cmd_barrier(cb, true);
            vk_->cmd_copy_f32(cb, sc_.moe_lat.bda, host_cpu_moe_in_.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            vk_->cmd_copy_f32(cb, sc_.moe_logits.bda, host_cpu_moe_log_.bda, ub * static_cast<uint32_t>(cfg_.n_experts));
            cmd_barrier(cb, true);
            rt_->end_cmd(cb);
            rt_->submit_and_wait(cb);

            cpu_split_ran = resolve_or_cpu_split_moe(cfg_.n_layers, batch);
            run_gpu_moe = !cpu_split_ran;

            if (vk_) vk_->invalidate_q8();
            rt_->begin_cmd(cb, true);
        }

        if (run_gpu_moe) {
            const bool adk_on = (opts_.adaptive_k_threshold > 0.0f && opts_.adaptive_k_threshold < 0.999f);
            const uint32_t min_k_flag = adk_on
                ? ((static_cast<uint32_t>(std::clamp(opts_.adaptive_k_min, 1, cfg_.n_experts_used)) & 0xFFu) << 16u)
                : 0u;
            const float m0_clamp = adk_on ? opts_.adaptive_k_threshold : cfg_.relu_clamp;
            const uint32_t up2_flag = (lw.up_bits == 2u) ? 4u : 0u;

            PcNemochonkMoe pm0{
                sc_.moe_lat.bda, lw.has_up_inv_s ? lw.strixm5_up_inv_s.bda : 0ul,
                sc_.moe_x_rot.bda, sc_.moe_logits.bda, lw.exp_probs_b.bda,
                sc_.moe_topk_ids.bda, sc_.moe_topk_wts.bda, 0ul,
                0u, ub, k_flags | min_k_flag, cfg_.routed_scale, m0_clamp, 0u
            };
            rt_->cmd_dispatch(cb, pipe_moe_m0_, &pm0, sizeof(pm0), ub, 1u, 1u);
            cmd_barrier(cb);

            vk_->cmd_linear(cb, lw.ffn_down_shexp, sc_.shexp_mid.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_out.bda, ub, false);

            const bool use_eora_up = (lw.eora_up_rank > 0u);
            const uint32_t eora_up_pad = use_eora_up
                ? (lw.eora_up_rank | (lw.eora_up_shared_a ? 0u : 0x10000u))
                : 0u;
            if (use_eora_up) {
                const uint32_t n_items = lw.eora_up_shared_a ? 1u : eff_k;
                PcNemochonkEora pe{
                    lw.eora_up_a.bda, sc_.moe_x_rot.bda, sc_.moe_eora_z.bda,
                    sc_.moe_topk_ids.bda, lw.eora_up_map.valid() ? lw.eora_up_map.bda : 0ul,
                    lw.eora_up_shared_a ? 0u : 1u, lw.eora_up_rank,
                    static_cast<uint32_t>(cfg_.d_latent), static_cast<uint32_t>(cfg_.n_ff_exp),
                    n_items, eff_k, 0u, static_cast<uint32_t>(cfg_.n_experts)
                };
                rt_->cmd_dispatch(cb, lw.eora_up_shared_a ? pipe_eora_proj_shared_ : pipe_eora_proj_sparse_,
                                  &pe, sizeof(pe), lw.eora_up_rank, n_items, 1u);
                cmd_barrier(cb);
            }

            PcNemochonkMoe pm2{
                lw.strixm5_experts.bda, sc_.moe_x_rot.bda, sc_.moe_topk_ids.bda, sc_.moe_act_rot.bda,
                use_eora_up ? lw.eora_up_b.bda : 0ul,
                use_eora_up ? sc_.moe_eora_z.bda : 0ul,
                (use_eora_up && lw.eora_up_map.valid()) ? lw.eora_up_map.bda : 0ul,
                0ul,
                2u, 1u, 1u | k_flags | up2_flag, cfg_.routed_scale, cfg_.relu_clamp, eora_up_pad
            };
            rt_->cmd_dispatch(cb, use_eora_up ? pipe_moe_m2_b1_eora_ : pipe_moe_m2_b1_, &pm2, sizeof(pm2), 64u, eff_k, 1u);
            cmd_barrier(cb);

            PcNemochonkMoe pm3{
                lw.strixm5_experts.bda, sc_.moe_act_rot.bda, sc_.moe_topk_ids.bda, sc_.moe_partials.bda,
                0ul, 0ul, 0ul, 0ul,
                3u, 1u, 1u | k_flags | up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u
            };
            rt_->cmd_dispatch(cb, pipe_moe_m3_b1_, &pm3, sizeof(pm3), 96u, eff_k, 1u);
            cmd_barrier(cb);

            if (lw.eora_dn_rank > 0u) {
                PcNemochonkEora pe_a{
                    lw.eora_dn_a.bda, sc_.moe_act_rot.bda, sc_.moe_eora_z.bda,
                    sc_.moe_topk_ids.bda, lw.eora_dn_map.valid() ? lw.eora_dn_map.bda : 0ul,
                    lw.eora_dn_shared_a ? 0u : 1u, lw.eora_dn_rank,
                    static_cast<uint32_t>(cfg_.n_ff_exp), static_cast<uint32_t>(cfg_.d_latent),
                    eff_k, eff_k, 1u, static_cast<uint32_t>(cfg_.n_experts)
                };
                rt_->cmd_dispatch(cb, lw.eora_dn_shared_a ? pipe_eora_proj_shared_ : pipe_eora_proj_sparse_,
                                  &pe_a, sizeof(pe_a), lw.eora_dn_rank, eff_k, 1u);
                cmd_barrier(cb);

                PcNemochonkEora pe_b{
                    lw.eora_dn_b.bda, sc_.moe_eora_z.bda, sc_.moe_partials.bda,
                    sc_.moe_topk_ids.bda, lw.eora_dn_map.valid() ? lw.eora_dn_map.bda : 0ul,
                    2u, lw.eora_dn_rank,
                    static_cast<uint32_t>(cfg_.n_ff_exp), static_cast<uint32_t>(cfg_.d_latent),
                    eff_k, eff_k, 0u, static_cast<uint32_t>(cfg_.n_experts)
                };
                rt_->cmd_dispatch(cb, pipe_eora_add_down_, &pe_b, sizeof(pe_b),
                                  (static_cast<uint32_t>(cfg_.d_latent) + 3u) >> 2u, eff_k, 1u);
                cmd_barrier(cb);
            }

            PcNemochonkMoe pm4{
                sc_.moe_partials.bda, sc_.moe_topk_wts.bda, sc_.moe_lat_out.bda, 0ul,
                0ul, 0ul, 0ul, 0ul,
                4u, ub, k_flags, cfg_.routed_scale, cfg_.relu_clamp, 0u
            };
            rt_->cmd_dispatch(cb, pipe_moe_m4_, &pm4, sizeof(pm4), (ub * (static_cast<uint32_t>(cfg_.d_latent) >> 2u) + 127u) >> 7, 1u, 1u);
            cmd_barrier(cb);

            cmd_ops_rmsnorm(cb, sc_.moe_lat_out.bda, lw.ffn_routed_norm.bda, sc_.moe_lat.bda,
                            static_cast<uint32_t>(cfg_.d_latent), ub);
            cmd_barrier(cb);
            vk_->cmd_linear(cb, lw.ffn_latent_up, sc_.moe_lat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_post_out.bda, ub, false);
            cmd_barrier(cb);
        } else if (cpu_split_ran) {
            vk_->cmd_copy_f32(cb, host_cpu_moe_out_.bda, sc_.moe_lat_out.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            cmd_barrier(cb);

            cmd_ops_rmsnorm(cb, sc_.moe_lat_out.bda, lw.ffn_routed_norm.bda, sc_.moe_lat.bda,
                            static_cast<uint32_t>(cfg_.d_latent), ub);
            cmd_barrier(cb);
            vk_->cmd_linear(cb, lw.ffn_latent_up, sc_.moe_lat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_post_out.bda, ub, false);
            vk_->cmd_linear(cb, lw.ffn_down_shexp, sc_.shexp_mid.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_out.bda, ub, false);
            cmd_barrier(cb);
        } else {
            cmd_barrier(cb, true);
            vk_->cmd_copy_f32(cb, sc_.moe_lat.bda, host_cpu_moe_in_.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            vk_->cmd_copy_f32(cb, sc_.moe_logits.bda, host_cpu_moe_log_.bda, ub * static_cast<uint32_t>(cfg_.n_experts));
            cmd_barrier(cb, true);
            rt_->end_cmd(cb);
            rt_->submit_and_wait(cb);
            run_cpu_moe_fallback(cfg_.n_layers, batch);
            rt_->begin_cmd(cb, true);
            vk_->cmd_copy_f32(cb, host_cpu_moe_out_.bda, sc_.moe_lat_out.bda, ub * static_cast<uint32_t>(cfg_.d_latent));
            cmd_barrier(cb);

            cmd_ops_rmsnorm(cb, sc_.moe_lat_out.bda, lw.ffn_routed_norm.bda, sc_.moe_lat.bda,
                            static_cast<uint32_t>(cfg_.d_latent), ub);
            cmd_barrier(cb);
            vk_->cmd_linear(cb, lw.ffn_latent_up, sc_.moe_lat.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda, sc_.moe_post_out.bda, ub, false);
            vk_->cmd_linear(cb, lw.ffn_down_shexp, sc_.shexp_mid.bda, sc_.act_q8_b_q.bda, sc_.act_q8_b_ds.bda, sc_.shexp_out.bda, ub, false);
            cmd_barrier(cb);
        }

        // 6. residual += shared + routed (fused 3-way add!); final_hidden = RMSNorm(residual, shared_head_norm)
        cmd_ops_add3_inplace(cb, sc_.mtp_res.bda, sc_.moe_post_out.bda, sc_.shexp_out.bda, ub * d_mod);
        cmd_barrier(cb);
        cmd_ops_rmsnorm(cb, sc_.mtp_res.bda, lw.nextn_shared_head_norm.bda, sc_.final_hidden.bda, d_mod, ub);
        cmd_barrier(cb);
#endif
}

bool NemochonkRunner::resolve_or_cpu_split_moe(int32_t layer_idx, int32_t batch) {
    const NemochonkLayerWeights& lw = layers_[static_cast<size_t>(layer_idx)];
    const float* in_ptr   = static_cast<const float*>(host_cpu_moe_in_.host_ptr);
    const float* log_ptr  = static_cast<const float*>(host_cpu_moe_log_.host_ptr);
    const float* bias_ptr = lw.exp_probs_b_host.empty() ? nullptr : lw.exp_probs_b_host.data();
    float* out_ptr        = static_cast<float*>(host_cpu_moe_out_.host_ptr);

    ExpertMemoryManager& mgr = expert_mgr_for_layer(static_cast<uint32_t>(layer_idx));
    if (!mgr.is_initialized() || layer_idx < 0) {
        if (!lw.moe_on_gpu) {
            strix_m5_forward_moe_task(layer_idx, in_ptr, log_ptr, bias_ptr, batch, out_ptr, 0, 1);
            return true;
        }
        return false;
    }

    const int32_t top_k = std::min<int32_t>(cfg_.n_experts_used, 16);
    const int32_t n_exp = cfg_.n_experts;
    std::vector<uint32_t> topk_ids(static_cast<size_t>(batch) * static_cast<size_t>(top_k), 0u);
    std::vector<uint32_t> unique_exps;
    unique_exps.reserve(std::min<size_t>(64, static_cast<size_t>(batch) * static_cast<size_t>(top_k)));

    for (int32_t b = 0; b < batch; ++b) {
        const float* row_log = log_ptr + static_cast<size_t>(b) * static_cast<size_t>(n_exp);
        std::array<std::pair<float, uint32_t>, 16> best{};
        for (int32_t k = 0; k < top_k; ++k) {
            best[static_cast<size_t>(k)] = {-1e30f, 0u};
        }
        for (int32_t e = 0; e < n_exp; ++e) {
            const float score = row_log[e] + (bias_ptr ? bias_ptr[e] : 0.0f);
            if (score > best[static_cast<size_t>(top_k - 1)].first) {
                int32_t pos = top_k - 1;
                while (pos > 0 && score > best[static_cast<size_t>(pos - 1)].first) {
                    best[static_cast<size_t>(pos)] = best[static_cast<size_t>(pos - 1)];
                    --pos;
                }
                best[static_cast<size_t>(pos)] = {score, static_cast<uint32_t>(e)};
            }
        }
        for (int32_t k = 0; k < top_k; ++k) {
            const uint32_t eid = best[static_cast<size_t>(k)].second;
            topk_ids[static_cast<size_t>(b) * static_cast<size_t>(top_k) + static_cast<size_t>(k)] = eid;
            if (std::find(unique_exps.begin(), unique_exps.end(), eid) == unique_exps.end()) {
                unique_exps.push_back(eid);
            }
        }
    }

    const uint32_t u_layer = static_cast<uint32_t>(layer_idx);
    const uint32_t uk = static_cast<uint32_t>(unique_exps.size());
    std::vector<uint32_t> resolved_slots(uk, UINT32_MAX);
    std::vector<uint32_t> miss_indices(uk, 0u);
    uint32_t miss_count = 0u;
    if (uk > 0u) {
        if (opts_.enable_async_prefetch) {
            mgr.prefetch_experts(u_layer, unique_exps.data(), uk);
        }
        mgr.wait_and_resolve(u_layer, unique_exps.data(), uk,
                             resolved_slots.data(), miss_indices.data(), &miss_count);
    }

    const bool forced_cpu = !lw.moe_on_gpu || mgr.is_layer_forced_cpu(u_layer);
    const bool hit_miss_split = ExpertMemoryManager::should_cpu_split(miss_count, uk);
    const bool cpu_split = forced_cpu || hit_miss_split;

    if (!cpu_split) {
        for (uint32_t mi = 0; mi < miss_count; ++mi) {
            mgr.promote_to_tier0(ExpertKey::make(u_layer, unique_exps[miss_indices[mi]]));
        }
        if (uk > 0u) {
            mgr.release_pins(u_layer, unique_exps.data(), uk);
        }
        return false;
    }

    if (hit_miss_split) {
        mgr.record_cpu_split();
    }

    NemochonkCpuFallbackCtx fb_ctx{bias_ptr, cfg_.d_latent, cfg_.n_ff_exp, n_exp, lw.strixm5_expert_stride};
    MoeCpuFallbackRequest req{};
    req.layer_idx      = u_layer;
    req.batch          = static_cast<uint32_t>(batch);
    req.top_k          = static_cast<uint32_t>(top_k);
    req.expert_ids     = topk_ids.data();
    req.miss_indices   = miss_indices.empty() ? nullptr : miss_indices.data();
    req.miss_count     = miss_count;
    req.x_in           = in_ptr;
    req.expert_weights = log_ptr;
    req.y_out          = out_ptr;
    req.user_ctx       = &fb_ctx;
    if (!mgr.invoke_cpu_fallback(req)) {
        strix_m5_forward_moe_task(layer_idx, in_ptr, log_ptr, bias_ptr, batch, out_ptr, 0, 1);
    }
    if (uk > 0u) {
        mgr.release_pins(u_layer, unique_exps.data(), uk);
    }
    return true;
}

void NemochonkRunner::run_cpu_moe_fallback(int32_t layer_idx, int32_t batch) {
    (void)resolve_or_cpu_split_moe(layer_idx, batch);
}

bool NemochonkRunner::record_single_cb(std::string* err) {
    (void)err;
#if !STRIX_HAS_VULKAN
    return false;
#else
    Qwen4Config mir{};
    mir.d_model = cfg_.d_model;
    mir.vocab_size = cfg_.vocab_size;
    mir.max_batch = cfg_.max_batch;
    Qwen4Scratch msc{};
    sync_mirror_scratch(msc);

    if (vk_) vk_->invalidate_q8();
    rt_->begin_cmd(single_cb_, /*one_time_submit=*/false);
    cmd_ops_hc_broadcast(single_cb_, sc_.emb_in.bda, sc_.streams.bda, 1u);
    cmd_barrier(single_cb_);
    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        record_layer_forward(single_cb_, il, 1, 0, /*commit_state=*/true, /*use_verify_snap=*/false, /*use_ctrl_block=*/true);
    }
    // Mirror final_hidden directly into mtp_h_in (e_addr=0, g_addr=mtp_h_in) to save copy dispatch!
    cmd_ops_hc_read_norm(single_cb_, sc_.streams.bda, hc_head_read_.bda, output_norm_w_.bda, sc_.final_hidden.bda,
                         0ul, 0ul, sc_.mtp_h_in.bda, 1u);
    cmd_barrier(single_cb_);
    vk_->cmd_lm_head_and_argmax(single_cb_, output_w_, msc, mir, 1u);
    cmd_barrier(single_cb_, true);
    rt_->end_cmd(single_cb_);
    single_cb_ready_ = true;
    return true;
#endif
}

// ============================================================================
// Execution Entrypoints (Prefill / Single / Verify / Commit / MTP Draft)
// ============================================================================

bool NemochonkRunner::prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                              float* out_logits, bool compute_logits) {
    if (!initialized_ || !tokens || n_tokens <= 0) return false;
#if !STRIX_HAS_VULKAN
    (void)start_pos; (void)out_logits; (void)compute_logits;
    return false;
#else
    if (start_pos == 0) reset();

    Qwen4Config mir{};
    mir.d_model = cfg_.d_model;
    mir.vocab_size = cfg_.vocab_size;
    mir.max_batch = cfg_.max_batch;
    Qwen4Scratch msc{};
    sync_mirror_scratch(msc);

    const uint32_t d_mod = static_cast<uint32_t>(cfg_.d_model);
    float* emb_host = static_cast<float*>(sc_.emb_in.host_ptr);

    for (int32_t off = 0; off < n_tokens;) {
        const int32_t chunk = std::min(n_tokens - off, cfg_.max_batch);
        const int32_t p0 = start_pos + off;
        const bool is_last_chunk = (off + chunk == n_tokens);

        for (int32_t b = 0; b < chunk; ++b) {
            STRIX_MOE_CPU_NS::extract_embedding_row(GgmlType::Q8_0, tok_embd_host_.data(),
                                                    tokens[off + b], cfg_.d_model,
                                                    emb_host + static_cast<size_t>(b) * cfg_.d_model);
            active_kv_tokens_.push_back(tokens[off + b]);
            if (shortlist_.valid()) shortlist_.ensure_token(tokens[off + b], output_w_);
        }

        const int32_t layers_per_submit = (chunk > 64) ? 8 : cfg_.n_layers;
        for (int32_t il0 = 0; il0 < cfg_.n_layers; il0 += layers_per_submit) {
            const int32_t il1 = std::min(il0 + layers_per_submit, cfg_.n_layers);
            if (vk_) vk_->invalidate_q8();
            rt_->begin_cmd(work_cb_, true);
            if (il0 == 0) {
                cmd_ops_hc_broadcast(work_cb_, sc_.emb_in.bda, sc_.streams.bda, static_cast<uint32_t>(chunk));
                cmd_barrier(work_cb_);
            }
            for (int32_t il = il0; il < il1; ++il) {
                record_layer_forward(work_cb_, il, chunk, p0, true, false, false);
            }
            if (il1 < cfg_.n_layers) {
                cmd_barrier(work_cb_);
                rt_->end_cmd(work_cb_);
                rt_->submit_and_wait(work_cb_);
            }
        }
        cmd_ops_hc_read_norm(work_cb_, sc_.streams.bda, hc_head_read_.bda, output_norm_w_.bda, sc_.final_hidden.bda,
                             0, 0, 0, static_cast<uint32_t>(chunk));
        cmd_barrier(work_cb_);

        // MTP blk.40 kv_only catchup: pos p >= 1 pairs emb_in[p] with final_hidden[p - 1]
        if (opts_.use_mtp) {
            if (p0 > 0) {
                vk_->cmd_copy_f32(work_cb_, sc_.mtp_last_h.bda, sc_.mtp_h_in.bda, d_mod);
                cmd_barrier(work_cb_);
                record_mtp_forward(work_cb_, 1, p0, /*kv_only=*/true, /*use_ctrl_block=*/false);
                cmd_barrier(work_cb_);
            }
            if (chunk > 1) {
                const uint32_t n_inner = static_cast<uint32_t>(chunk - 1);
                vk_->cmd_copy_f32(work_cb_, sc_.emb_in.bda + static_cast<uint64_t>(d_mod) * 4ULL, sc_.ffn_mid.bda, n_inner * d_mod);
                cmd_barrier(work_cb_);
                vk_->cmd_copy_f32(work_cb_, sc_.ffn_mid.bda, sc_.emb_in.bda, n_inner * d_mod);
                vk_->cmd_copy_f32(work_cb_, sc_.final_hidden.bda, sc_.mtp_h_in.bda, n_inner * d_mod);
                cmd_barrier(work_cb_);
                record_mtp_forward(work_cb_, static_cast<int32_t>(n_inner), p0 + 1, /*kv_only=*/true, /*use_ctrl_block=*/false);
                cmd_barrier(work_cb_);
            }
        }

        // Save final trunk hidden state for next chunk or immediate MTP draft
        const uint64_t last_h_bda = sc_.final_hidden.bda + static_cast<uint64_t>(chunk - 1) * d_mod * 4ULL;
        vk_->cmd_copy_f32(work_cb_, last_h_bda, sc_.mtp_last_h.bda, d_mod);
        vk_->cmd_copy_f32(work_cb_, last_h_bda, sc_.mtp_h_in.bda, d_mod);
        cmd_barrier(work_cb_);

        if (is_last_chunk && compute_logits) {
            if (chunk > 1) {
                vk_->cmd_copy_f32(work_cb_, last_h_bda, sc_.final_hidden.bda, d_mod);
                cmd_barrier(work_cb_);
            }
            vk_->cmd_lm_head_and_argmax(work_cb_, output_w_, msc, mir, 1u);
            cmd_barrier(work_cb_, true);
        } else {
            cmd_barrier(work_cb_, true);
        }

        rt_->end_cmd(work_cb_);
        rt_->submit_and_wait(work_cb_);

        cur_pos_ = p0 + chunk;
        if (opts_.use_mtp) {
            mtp_kv_pos_ = std::max(mtp_kv_pos_, cur_pos_);
        }
        off += chunk;
    }

    if (out_logits && compute_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

int32_t NemochonkRunner::forward_single(int32_t token_id, int32_t pos, float* out_logits, bool compute_full_lmhead) {
    if (!initialized_) return 0;
#if !STRIX_HAS_VULKAN
    (void)token_id; (void)pos; (void)out_logits; (void)compute_full_lmhead;
    return 0;
#else
    STRIX_MOE_CPU_NS::extract_embedding_row(GgmlType::Q8_0, tok_embd_host_.data(), token_id, cfg_.d_model,
                                            static_cast<float*>(sc_.emb_in.host_ptr));
    active_kv_tokens_.push_back(token_id);
    if (shortlist_.valid()) shortlist_.ensure_token(token_id, output_w_);

    const bool use_pre = single_cb_ready_ && compute_full_lmhead && (!opts_.use_mtp || mtp_kv_pos_ > pos) && (pos < cfg_.idx_topk);
    if (use_pre) {
        auto* ctrl = static_cast<uint32_t*>(sc_.step_ctrl.host_ptr);
        ctrl[0] = static_cast<uint32_t>(pos);
        rt_->submit_and_wait(single_cb_);
        if (opts_.use_mtp && pos >= 1) {
            mtp_kv_pos_ = std::max(mtp_kv_pos_, pos + 1);
        }
    } else {
        Qwen4Config mir{};
        mir.d_model = cfg_.d_model;
        mir.vocab_size = cfg_.vocab_size;
        mir.max_batch = cfg_.max_batch;
        Qwen4Scratch msc{};
        sync_mirror_scratch(msc);

        if (vk_) vk_->invalidate_q8();
        rt_->begin_cmd(work_cb_, true);
        if (opts_.use_mtp && pos >= 1 && mtp_kv_pos_ <= pos) {
            // Catch up blk.40 KV for (emb[pos], prev_trunk_h[pos - 1]) before overwriting mtp_h_in!
            record_mtp_forward(work_cb_, 1, pos, /*kv_only=*/true, /*use_ctrl_block=*/false, sc_.mtp_h_in.bda);
            cmd_barrier(work_cb_);
        }
        cmd_ops_hc_broadcast(work_cb_, sc_.emb_in.bda, sc_.streams.bda, 1u);
        cmd_barrier(work_cb_);
        for (int32_t il = 0; il < cfg_.n_layers; ++il) {
            record_layer_forward(work_cb_, il, 1, pos, true, false, false);
        }
        cmd_ops_hc_read_norm(work_cb_, sc_.streams.bda, hc_head_read_.bda, output_norm_w_.bda, sc_.final_hidden.bda,
                             0ul, 0ul, sc_.mtp_h_in.bda, 1u);
        cmd_barrier(work_cb_);
        if (compute_full_lmhead) {
            vk_->cmd_lm_head_and_argmax(work_cb_, output_w_, msc, mir, 1u);
            cmd_barrier(work_cb_, true);
        } else {
            cmd_barrier(work_cb_, true);
        }
        rt_->end_cmd(work_cb_);
        rt_->submit_and_wait(work_cb_);
        if (opts_.use_mtp && pos >= 1) {
            mtp_kv_pos_ = std::max(mtp_kv_pos_, pos + 1);
        }
    }

    cur_pos_ = pos + 1;
    if (!compute_full_lmhead) return 0;
    if (out_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return static_cast<int32_t>(*static_cast<const uint32_t*>(sc_.argmax_out.host_ptr));
#endif
}

bool NemochonkRunner::forward_verify_tree(const int32_t* tokens,
                                          const int32_t* parents,
                                          const int32_t* node_pos,
                                          int32_t n_nodes,
                                          int32_t start_pos,
                                          bool compute_full_lmhead) {
    if (!initialized_ || !tokens || n_nodes <= 0 || n_nodes > cfg_.max_verify_k) return false;
#if !STRIX_HAS_VULKAN
    (void)parents; (void)node_pos; (void)start_pos; (void)compute_full_lmhead;
    return false;
#else
    bool is_tree = false;
    auto* meta = static_cast<uint32_t*>(sc_.verify_tree_meta.host_ptr);
    if (meta) {
        std::memset(meta, 0, 48u * sizeof(uint32_t));
        for (int32_t i = 0; i < n_nodes; ++i) {
            const int32_t p = parents ? parents[i] : (i - 1);
            if (p != i - 1) is_tree = true;
            meta[i] = (p < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(p);
            uint32_t mask = (1u << static_cast<uint32_t>(i));
            if (p >= 0 && p < i) {
                mask |= meta[16 + p];
            }
            meta[16 + i] = mask;
            const int32_t np = node_pos ? node_pos[i] : (start_pos + i);
            if (np != start_pos + i) is_tree = true;
            meta[32 + i] = static_cast<uint32_t>(np);
        }
    }

    float* emb_host = static_cast<float*>(sc_.emb_in.host_ptr);
    for (int32_t i = 0; i < n_nodes; ++i) {
        STRIX_MOE_CPU_NS::extract_embedding_row(GgmlType::Q8_0, tok_embd_host_.data(),
                                                tokens[i], cfg_.d_model,
                                                emb_host + static_cast<size_t>(i) * cfg_.d_model);
    }

    Qwen4Config mir{};
    mir.d_model = cfg_.d_model;
    mir.vocab_size = cfg_.vocab_size;
    mir.max_batch = cfg_.max_batch;
    Qwen4Scratch msc{};
    sync_mirror_scratch(msc);

    const uint32_t uk = static_cast<uint32_t>(n_nodes);
    const uint32_t d_mod = static_cast<uint32_t>(cfg_.d_model);

    if (vk_) vk_->invalidate_q8();
    rt_->begin_cmd(work_cb_, true);
    // Preserve previous winning token's trunk hidden before overwriting mtp_h_in[0..uk-1]
    vk_->cmd_copy_f32(work_cb_, sc_.mtp_h_in.bda, sc_.mtp_last_h.bda, d_mod);
    cmd_ops_hc_broadcast(work_cb_, sc_.emb_in.bda, sc_.streams.bda, uk);
    cmd_barrier(work_cb_);

    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        record_layer_forward(work_cb_, il, n_nodes, start_pos, /*commit_state=*/false, /*use_verify_snap=*/true, false, is_tree);
    }
    cmd_ops_hc_read_norm(work_cb_, sc_.streams.bda, hc_head_read_.bda, output_norm_w_.bda, sc_.final_hidden.bda,
                         0, 0, 0, uk);
    cmd_barrier(work_cb_);

    vk_->cmd_copy_f32(work_cb_, sc_.final_hidden.bda, sc_.mtp_h_in.bda, uk * d_mod);
    if (compute_full_lmhead) {
        vk_->cmd_lm_head_and_argmax(work_cb_, output_w_, msc, mir, uk);
        cmd_barrier(work_cb_, true);
    } else {
        cmd_barrier(work_cb_, true);
    }
    rt_->end_cmd(work_cb_);
    rt_->submit_and_wait(work_cb_);
    return true;
#endif
}

bool NemochonkRunner::commit_verify_path(const int32_t* tokens,
                                         const int32_t* accept_nodes,
                                         int32_t n_accept,
                                         int32_t start_pos) {
    if (!initialized_ || !tokens || !accept_nodes || n_accept <= 0) return false;
#if !STRIX_HAS_VULKAN
    (void)start_pos;
    return false;
#else
    const int32_t win_last = accept_nodes[n_accept - 1];
    const uint32_t d_mod = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t conv_floats = 3u * static_cast<uint32_t>(cfg_.gdp_conv_ch);

    for (int32_t i = 0; i < n_accept; ++i) {
        const int32_t tok = tokens[accept_nodes[i]];
        active_kv_tokens_.push_back(tok);
        if (shortlist_.valid()) shortlist_.ensure_token(tok, output_w_);
    }

    bool need_mqa_compact = false;
    if (auto* meta = static_cast<uint32_t*>(sc_.verify_tree_meta.host_ptr)) {
        for (int32_t i = 0; i < n_accept && i < 16; ++i) {
            meta[i] = static_cast<uint32_t>(accept_nodes[i]);
            if (accept_nodes[i] != i) need_mqa_compact = true;
        }
    }

    if (vk_) vk_->invalidate_q8();
    rt_->begin_cmd(work_cb_, true);
    // 1. Restore committed GDP conv_state & state from win_last snapshot AND compact MQA KV slots if non-identity tree path!
    for (const auto& lw : layers_) {
        if (lw.layer_idx >= cfg_.n_layers) continue;
        if (lw.is_mqa) {
            if (need_mqa_compact) {
                const int32_t m = lw.mqa_slot;
                PcNemochonkMqa pm4{
                    0ul, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda, sc_.mqa_idx_k_cache[m].bda,
                    0ul, 0ul, sc_.verify_tree_meta.bda,
                    4u, static_cast<uint32_t>(start_pos), static_cast<uint32_t>(n_accept), 4736u, 0u, 0.0f
                };
                rt_->cmd_dispatch(work_cb_, pipe_mqa_, &pm4, sizeof(pm4), 1u, 1u, 1u);
            }
            continue;
        }
        const int32_t g = lw.gdp_slot;
        const uint64_t conv_snap_off = static_cast<uint64_t>(win_last) * conv_floats * sizeof(float);
        vk_->cmd_copy_f32(work_cb_, sc_.gdp_conv_snap[g].bda + conv_snap_off, sc_.gdp_conv_state[g].bda, conv_floats);

        PcNemochonkGdp pc5{
            0ul, 0ul, 0ul, 0ul, 0ul, sc_.gdp_state[g].bda, 0ul,
            sc_.gdp_state_snap[g].bda, 0ul,
            5u, 1u, static_cast<uint32_t>(win_last), 0.0f
        };
        rt_->cmd_dispatch(work_cb_, pipe_gdp_, &pc5, sizeof(pc5), 384u, 1u, 1u);
    }

    // 2. blk.40 MTP KV catchup for any newly accepted positions not yet in blk.40 KV cache
    // Before this verify batch, mtp_last_h holds trunk_h[start_pos - 1], and mtp_h_in[j] holds trunk_h[start_pos + j].
    // Save verify trunk hiddens mtp_h_in[0..15] -> mtp_h_in[16..31] and emb_in[0..k-1] -> ffn_mid before overwriting slot 0.
    const int32_t end_pos = start_pos + n_accept;
    const uint32_t copy_slots = static_cast<uint32_t>(std::min<int32_t>(16, std::max(n_accept, win_last + 1)));
    vk_->cmd_copy_f32(work_cb_, sc_.mtp_h_in.bda, sc_.mtp_h_in.bda + 16ULL * d_mod * 4ULL, copy_slots * d_mod);
    vk_->cmd_copy_f32(work_cb_, sc_.emb_in.bda, sc_.ffn_mid.bda, static_cast<uint32_t>(cfg_.max_verify_k) * d_mod);
    cmd_barrier(work_cb_);

    for (int32_t p = std::max(1, mtp_kv_pos_); p < end_pos; ++p) {
        const int32_t idx = p - start_pos;
        if (idx < 0 || idx >= n_accept) continue;
        const int32_t acc = accept_nodes[idx];
        vk_->cmd_copy_f32(work_cb_, sc_.ffn_mid.bda + static_cast<uint64_t>(acc) * d_mod * 4ULL, sc_.emb_in.bda, d_mod);
        if (p == start_pos) {
            vk_->cmd_copy_f32(work_cb_, sc_.mtp_last_h.bda, sc_.mtp_h_in.bda, d_mod);
        } else {
            const int32_t prev_acc = accept_nodes[idx - 1];
            vk_->cmd_copy_f32(work_cb_, sc_.mtp_h_in.bda + static_cast<uint64_t>(16 + prev_acc) * d_mod * 4ULL,
                              sc_.mtp_h_in.bda, d_mod);
        }
        cmd_barrier(work_cb_);
        record_mtp_forward(work_cb_, 1, p, /*kv_only=*/true, /*use_ctrl_block=*/false);
        cmd_barrier(work_cb_);
    }

    // Set mtp_h_in[0] and final_hidden[0] to win_last's trunk hidden for the next MTP step!
    const uint64_t win_h_bda = sc_.mtp_h_in.bda + static_cast<uint64_t>(16 + win_last) * d_mod * 4ULL;
    vk_->cmd_copy_f32(work_cb_, win_h_bda, sc_.mtp_h_in.bda, d_mod);
    vk_->cmd_copy_f32(work_cb_, win_h_bda, sc_.final_hidden.bda, d_mod);
    if (active_drafter_) {
        active_drafter_->commit_accepted(work_cb_, n_accept, accept_nodes);
    }
    cmd_barrier(work_cb_, true);

    rt_->end_cmd(work_cb_);
    rt_->submit_and_wait(work_cb_);

    cur_pos_ = end_pos;
    mtp_kv_pos_ = std::max(mtp_kv_pos_, end_pos);
    return true;
#endif
}

bool NemochonkRunner::mtp_draft_step(int32_t token_id,
                                     int32_t mtp_pos,
                                     int32_t h_in_slot,
                                     int32_t h_out_slot,
                                     int32_t* out_top1,
                                     int32_t* out_top2,
                                     float* out_top1_prob,
                                     float* out_top2_prob) {
    if (!initialized_ || !out_top1 || mtp_pos < 1) return false;
#if !STRIX_HAS_VULKAN
    (void)token_id; (void)h_in_slot; (void)h_out_slot;
    (void)out_top2; (void)out_top1_prob; (void)out_top2_prob;
    return false;
#else
    STRIX_MOE_CPU_NS::extract_embedding_row(GgmlType::Q8_0, tok_embd_host_.data(), token_id, cfg_.d_model,
                                            static_cast<float*>(sc_.emb_in.host_ptr));
    if (shortlist_.valid()) shortlist_.ensure_token(token_id, output_w_);

    const uint32_t d_mod = static_cast<uint32_t>(cfg_.d_model);
    const bool use_short = shortlist_.valid();
    const uint32_t active_vocab = use_short ? shortlist_.active_count() : static_cast<uint32_t>(cfg_.vocab_size);

    const uint64_t h_in_bda = sc_.mtp_h_in.bda + static_cast<uint64_t>(h_in_slot) * d_mod * 4ULL;
    if (vk_) vk_->invalidate_q8();
    rt_->begin_cmd(work_cb_, true);
    record_mtp_forward(work_cb_, 1, mtp_pos, /*kv_only=*/false, /*use_ctrl_block=*/false, h_in_bda, mtp_draft_topk_);

    vk_->cmd_copy_f32(work_cb_, sc_.final_hidden.bda,
                      sc_.mtp_h_in.bda + static_cast<uint64_t>(h_out_slot) * d_mod * 4ULL, d_mod);

    if (use_short && (!out_top1_prob && !out_top2 && !out_top2_prob)) {
        vk_->cmd_linear(work_cb_, shortlist_.tensor(), sc_.final_hidden.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda,
                        sc_.logits.bda, 1u, false);
        cmd_barrier(work_cb_);
        vk_->cmd_argmax(work_cb_, sc_.logits.bda, active_vocab, 1u, sc_.argmax_out.bda, sc_.argmax_val.bda);
        cmd_barrier(work_cb_, true);
    } else {
        Qwen4Config mir{};
        mir.d_model = cfg_.d_model;
        mir.vocab_size = static_cast<int32_t>(active_vocab);
        mir.max_batch = cfg_.max_batch;
        Qwen4Scratch msc{};
        sync_mirror_scratch(msc);

        if (use_short) {
            vk_->cmd_linear(work_cb_, shortlist_.tensor(), sc_.final_hidden.bda, sc_.act_q8_q.bda, sc_.act_q8_ds.bda,
                            sc_.logits.bda, 1u, false);
            cmd_barrier(work_cb_);
            vk_->cmd_argmax(work_cb_, sc_.logits.bda, active_vocab, 1u, sc_.argmax_out.bda, sc_.argmax_val.bda);
        } else {
            vk_->cmd_lm_head_and_argmax(work_cb_, output_w_, msc, mir, 1u);
        }
        cmd_barrier(work_cb_, true);
    }

    rt_->end_cmd(work_cb_);
    rt_->submit_and_wait(work_cb_);

    if (h_in_slot == 0) {
        mtp_kv_pos_ = std::max(mtp_kv_pos_, mtp_pos + 1);
    }

    const uint32_t raw_top1 = *static_cast<const uint32_t*>(sc_.argmax_out.host_ptr);
    *out_top1 = use_short ? shortlist_.map_slot_to_token(raw_top1) : static_cast<int32_t>(raw_top1);

    if (out_top1_prob || out_top2 || out_top2_prob) {
        const float* lg = static_cast<const float*>(sc_.logits.host_ptr);
        const float m1 = lg[raw_top1];
        float m2 = -1e30f;
        uint32_t idx2 = 0u;
        double sum_exp = 0.0;
        for (uint32_t i = 0; i < active_vocab; ++i) {
            const float v = lg[i];
            const float diff = v - m1;
            if (diff > -20.0f) {
                sum_exp += std::exp(static_cast<double>(diff));
            }
            if (i != raw_top1 && v > m2) {
                m2 = v;
                idx2 = i;
            }
        }
        const double inv_z = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
        if (out_top1_prob) *out_top1_prob = static_cast<float>(inv_z);
        if (out_top2)      *out_top2      = use_short ? shortlist_.map_slot_to_token(idx2) : static_cast<int32_t>(idx2);
        if (out_top2_prob) *out_top2_prob = static_cast<float>(std::exp(static_cast<double>(m2 - m1)) * inv_z);
    }

    return true;
#endif
}

bool NemochonkRunner::eval_lm_head_from_final_hidden(float* out_logits) {
    if (!initialized_) return false;
#if !STRIX_HAS_VULKAN
    (void)out_logits;
    return false;
#else
    Qwen4Config mir{};
    mir.d_model = cfg_.d_model;
    mir.vocab_size = cfg_.vocab_size;
    mir.max_batch = cfg_.max_batch;
    Qwen4Scratch msc{};
    sync_mirror_scratch(msc);

    rt_->begin_cmd(work_cb_, true);
    vk_->cmd_lm_head_and_argmax(work_cb_, output_w_, msc, mir, 1u);
    cmd_barrier(work_cb_, true);
    rt_->end_cmd(work_cb_);
    rt_->submit_and_wait(work_cb_);

    if (out_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

void NemochonkRunner::clear_prefix_cache() {
    prefix_slots_.clear();
}

void NemochonkRunner::save_prefix_checkpoint(bool is_boundary, bool has_end_state, int32_t steer_tag) {
    if (!prefix_cache_ready() || cur_pos_ <= 0 ||
        static_cast<int32_t>(active_kv_tokens_.size()) != cur_pos_) {
        return;
    }
#if !STRIX_HAS_VULKAN
    (void)is_boundary; (void)has_end_state; (void)steer_tag;
    return;
#else

    int32_t slot_idx = -1;
    for (size_t i = 0; i < prefix_slots_.size(); ++i) {
        const auto& s = prefix_slots_[i];
        if (s.valid && s.steer_tag == steer_tag && s.len == cur_pos_ && s.tokens == active_kv_tokens_) {
            slot_idx = static_cast<int32_t>(i);
            break;
        }
    }
    if (slot_idx < 0) {
        for (size_t i = 0; i < prefix_slots_.size(); ++i) {
            if (!prefix_slots_[i].valid) {
                slot_idx = static_cast<int32_t>(i);
                break;
            }
        }
    }
    if (slot_idx < 0 && prefix_slots_.size() < kMaxPrefixSlots) {
        prefix_slots_.emplace_back();
        slot_idx = static_cast<int32_t>(prefix_slots_.size() - 1);
    }
    if (slot_idx < 0) {
        uint64_t best_tick = UINT64_MAX;
        for (size_t i = 0; i < prefix_slots_.size(); ++i) {
            if (!prefix_slots_[i].is_boundary && prefix_slots_[i].lru_tick < best_tick) {
                best_tick = prefix_slots_[i].lru_tick;
                slot_idx = static_cast<int32_t>(i);
            }
        }
        if (slot_idx < 0) {
            for (size_t i = 0; i < prefix_slots_.size(); ++i) {
                if (prefix_slots_[i].lru_tick < best_tick) {
                    best_tick = prefix_slots_[i].lru_tick;
                    slot_idx = static_cast<int32_t>(i);
                }
            }
        }
    }
    if (slot_idx < 0) return;

    auto& slot = prefix_slots_[static_cast<size_t>(slot_idx)];
    const bool keep_boundary = (slot.valid && slot.tokens == active_kv_tokens_) ? (slot.is_boundary || is_boundary) : is_boundary;
    const bool keep_end = (slot.valid && slot.tokens == active_kv_tokens_) ? (slot.has_end_state || has_end_state) : has_end_state;

    slot.valid         = true;
    slot.is_boundary   = keep_boundary;
    slot.has_end_state = keep_end;
    slot.steer_tag     = steer_tag;
    slot.len           = cur_pos_;
    slot.mtp_len       = mtp_kv_pos_;
    slot.lru_tick      = ++prefix_lru_clock_;
    slot.tokens        = active_kv_tokens_;

    struct CopySlice { const VkBufferRef* buf; size_t bytes; };
    auto copy_from_gpu = [&](const std::vector<CopySlice>& slices, std::vector<uint8_t>& out_vec) {
        size_t total = 0;
        for (const auto& sl : slices) total += sl.bytes;
        out_vec.resize(total);
        const size_t cap = prefix_stage_.size;
        size_t dst_off = 0;
        size_t i = 0;
        size_t sub_off = 0;
        while (i < slices.size()) {
            rt_->begin_cmd(work_cb_, true);
            size_t stg_used = 0;
            while (i < slices.size() && stg_used < cap) {
                const size_t rem_slice = slices[i].bytes - sub_off;
                const size_t chunk = std::min(cap - stg_used, rem_slice);
                if (chunk > 0) {
                    VkBufferCopy reg{};
                    reg.srcOffset = slices[i].buf->offset + sub_off;
                    reg.dstOffset = prefix_stage_.offset + stg_used;
                    reg.size      = chunk;
                    vkCmdCopyBuffer(work_cb_, slices[i].buf->buffer, prefix_stage_.buffer, 1, &reg);
                    stg_used += chunk;
                    sub_off += chunk;
                }
                if (sub_off >= slices[i].bytes) {
                    ++i;
                    sub_off = 0;
                }
            }
            cmd_barrier(work_cb_, true);
            rt_->end_cmd(work_cb_);
            rt_->submit_and_wait(work_cb_);
            if (stg_used > 0) {
                std::memcpy(out_vec.data() + dst_off, prefix_stage_.host_ptr, stg_used);
                dst_off += stg_used;
            }
        }
    };

    std::vector<CopySlice> gdp_slices;
    gdp_slices.reserve(sc_.gdp_conv_state.size() + sc_.gdp_state.size());
    for (const auto& b : sc_.gdp_conv_state) gdp_slices.push_back({&b, b.size});
    for (const auto& b : sc_.gdp_state)      gdp_slices.push_back({&b, b.size});
    copy_from_gpu(gdp_slices, slot.gdp_bytes);

    std::vector<CopySlice> mqa_slices;
    const size_t n_mqa = sc_.mqa_k_cache.size();
    const size_t k_row = static_cast<size_t>(cfg_.mqa_kv_dim) * sizeof(uint16_t);
    const size_t idx_row = static_cast<size_t>(cfg_.idx_dim) * sizeof(uint16_t);
    for (size_t m = 0; m < n_mqa; ++m) {
        const size_t rows = (m + 1 == n_mqa) ? static_cast<size_t>(std::max(0, mtp_kv_pos_))
                                             : static_cast<size_t>(std::max(0, cur_pos_));
        if (rows == 0) continue;
        mqa_slices.push_back({&sc_.mqa_k_cache[m],     rows * k_row});
        mqa_slices.push_back({&sc_.mqa_v_cache[m],     rows * k_row});
        mqa_slices.push_back({&sc_.mqa_idx_k_cache[m], rows * idx_row});
    }
    copy_from_gpu(mqa_slices, slot.mqa_bytes);

    std::vector<CopySlice> mtp_slices = {
        {&sc_.mtp_h_in,   sc_.mtp_h_in.size},
        {&sc_.mtp_last_h, sc_.mtp_last_h.size},
    };
    copy_from_gpu(mtp_slices, slot.mtp_state_bytes);

    if (has_end_state && sc_.final_hidden.host_ptr && sc_.argmax_out.host_ptr) {
        slot.final_hidden.resize(static_cast<size_t>(cfg_.d_model));
        std::memcpy(slot.final_hidden.data(), sc_.final_hidden.host_ptr,
                    static_cast<size_t>(cfg_.d_model) * sizeof(float));
        slot.argmax_tok = *static_cast<const uint32_t*>(sc_.argmax_out.host_ptr);
    }
#endif
}

int32_t NemochonkRunner::estimate_cached_prefix_len(const int32_t* prompt_tokens,
                                                    int32_t n_prompt,
                                                    int32_t steer_tag) const {
    if (!prefix_cache_ready() || !prompt_tokens || n_prompt <= 1) return 0;
    int32_t best_len = 0;
    for (const auto& s : prefix_slots_) {
        if (!s.valid || s.steer_tag != steer_tag || s.len <= 0) continue;
        const bool len_ok = s.has_end_state ? (s.len <= n_prompt) : (s.len < n_prompt);
        if (!len_ok || s.len <= best_len) continue;
        if (std::memcmp(s.tokens.data(), prompt_tokens, static_cast<size_t>(s.len) * sizeof(int32_t)) == 0) {
            best_len = s.len;
        }
    }
    return best_len;
}

bool NemochonkRunner::align_to_live_frontier(const Qwen4Tokenizer& tok,
                                             std::vector<int32_t>& prompt_tokens,
                                             int32_t steer_tag) const {
    if (!prefix_cache_ready() || prompt_tokens.size() < 32) return false;
    std::vector<const std::vector<int32_t>*> cands;
    for (const auto& s : prefix_slots_) {
        if (!s.valid || s.steer_tag != steer_tag || s.tokens.size() < 32) continue;
        const size_t lim = std::min(s.tokens.size(), prompt_tokens.size());
        size_t common = 0;
        while (common < lim && s.tokens[common] == prompt_tokens[common]) ++common;
        if (common >= 16 && common < s.tokens.size() && common < prompt_tokens.size()) {
            cands.push_back(&s.tokens);
        }
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(),
              [](const std::vector<int32_t>* a, const std::vector<int32_t>* b) { return a->size() > b->size(); });
    for (const auto* cand : cands) {
        if (strix::align_tokens_to_candidate(tok, prompt_tokens, *cand, cfg_.max_seq_len - 8)) {
            return true;
        }
    }
    return false;
}

int32_t NemochonkRunner::try_restore_prefix(const int32_t* prompt_tokens,
                                            int32_t n_prompt,
                                            int32_t steer_tag) {
    if (!prefix_cache_ready() || !prompt_tokens || n_prompt <= 1) return 0;
#if !STRIX_HAS_VULKAN
    (void)steer_tag;
    return 0;
#else

    int32_t best_idx = -1;
    int32_t best_len = 0;
    for (size_t i = 0; i < prefix_slots_.size(); ++i) {
        const auto& s = prefix_slots_[i];
        if (!s.valid || s.steer_tag != steer_tag || s.len <= 0) continue;
        const bool len_ok = s.has_end_state ? (s.len <= n_prompt) : (s.len < n_prompt);
        if (!len_ok || s.len <= best_len) continue;
        if (std::memcmp(s.tokens.data(), prompt_tokens, static_cast<size_t>(s.len) * sizeof(int32_t)) == 0) {
            best_len = s.len;
            best_idx = static_cast<int32_t>(i);
        }
    }
    if (best_idx < 0) return 0;

    auto& slot = prefix_slots_[static_cast<size_t>(best_idx)];
    slot.lru_tick = ++prefix_lru_clock_;

    struct CopySlice { const VkBufferRef* buf; size_t bytes; };
    auto copy_to_gpu = [&](const std::vector<CopySlice>& slices, const std::vector<uint8_t>& in_vec) {
        const size_t cap = prefix_stage_.size;
        size_t src_off = 0;
        size_t i = 0;
        size_t sub_off = 0;
        while (i < slices.size()) {
            size_t stage_bytes = 0;
            size_t tmp_i = i;
            size_t tmp_sub = sub_off;
            while (tmp_i < slices.size() && stage_bytes < cap) {
                const size_t rem_slice = slices[tmp_i].bytes - tmp_sub;
                const size_t chunk = std::min(cap - stage_bytes, rem_slice);
                stage_bytes += chunk;
                tmp_sub += chunk;
                if (tmp_sub >= slices[tmp_i].bytes) {
                    ++tmp_i;
                    tmp_sub = 0;
                }
            }
            if (stage_bytes > 0) {
                std::memcpy(prefix_stage_.host_ptr, in_vec.data() + src_off, stage_bytes);
                src_off += stage_bytes;
            }
            rt_->begin_cmd(work_cb_, true);
            size_t stg_off = 0;
            while (i < slices.size() && stg_off < stage_bytes) {
                const size_t rem_slice = slices[i].bytes - sub_off;
                const size_t chunk = std::min(stage_bytes - stg_off, rem_slice);
                if (chunk > 0) {
                    VkBufferCopy reg{};
                    reg.srcOffset = prefix_stage_.offset + stg_off;
                    reg.dstOffset = slices[i].buf->offset + sub_off;
                    reg.size      = chunk;
                    vkCmdCopyBuffer(work_cb_, prefix_stage_.buffer, slices[i].buf->buffer, 1, &reg);
                    stg_off += chunk;
                    sub_off += chunk;
                }
                if (sub_off >= slices[i].bytes) {
                    ++i;
                    sub_off = 0;
                }
            }
            rt_->cmd_barrier_transfer_to_compute(work_cb_);
            rt_->end_cmd(work_cb_);
            rt_->submit_and_wait(work_cb_);
        }
    };

    std::vector<CopySlice> gdp_slices;
    gdp_slices.reserve(sc_.gdp_conv_state.size() + sc_.gdp_state.size());
    for (const auto& b : sc_.gdp_conv_state) gdp_slices.push_back({&b, b.size});
    for (const auto& b : sc_.gdp_state)      gdp_slices.push_back({&b, b.size});
    copy_to_gpu(gdp_slices, slot.gdp_bytes);

    std::vector<CopySlice> mqa_slices;
    const size_t n_mqa = sc_.mqa_k_cache.size();
    const size_t k_row = static_cast<size_t>(cfg_.mqa_kv_dim) * sizeof(uint16_t);
    const size_t idx_row = static_cast<size_t>(cfg_.idx_dim) * sizeof(uint16_t);
    for (size_t m = 0; m < n_mqa; ++m) {
        const size_t rows = (m + 1 == n_mqa) ? static_cast<size_t>(std::max(0, slot.mtp_len))
                                             : static_cast<size_t>(std::max(0, slot.len));
        if (rows == 0) continue;
        mqa_slices.push_back({&sc_.mqa_k_cache[m],     rows * k_row});
        mqa_slices.push_back({&sc_.mqa_v_cache[m],     rows * k_row});
        mqa_slices.push_back({&sc_.mqa_idx_k_cache[m], rows * idx_row});
    }
    copy_to_gpu(mqa_slices, slot.mqa_bytes);

    std::vector<CopySlice> mtp_slices = {
        {&sc_.mtp_h_in,   sc_.mtp_h_in.size},
        {&sc_.mtp_last_h, sc_.mtp_last_h.size},
    };
    copy_to_gpu(mtp_slices, slot.mtp_state_bytes);

    if (slot.has_end_state && slot.len == n_prompt &&
        slot.final_hidden.size() == static_cast<size_t>(cfg_.d_model) &&
        sc_.final_hidden.host_ptr && sc_.argmax_out.host_ptr) {
        std::memcpy(sc_.final_hidden.host_ptr, slot.final_hidden.data(),
                    static_cast<size_t>(cfg_.d_model) * sizeof(float));
        *static_cast<uint32_t*>(sc_.argmax_out.host_ptr) = slot.argmax_tok;
    }

    cur_pos_          = slot.len;
    mtp_kv_pos_       = slot.mtp_len;
    active_kv_tokens_ = slot.tokens;
    active_steer_tag_ = slot.steer_tag;
    return slot.len;
#endif
}

bool NemochonkRunner::profile_lab_stages(const int32_t* sample_tokens,
                                           int32_t n_sample,
                                           std::vector<NemochonkLabBatchProfile>& out_batch_profiles,
                                           std::vector<double>& out_router_top10_norm,
                                           double& out_single_cb_ms,
                                           double& out_mtp_draft_k10_ms,
                                           double& out_mqa_ctx256_ms,
                                           double& out_mqa_ctx1536_ms,
                                           double& out_mqa_ctx3072_ms) {
    if (!initialized_ || !sample_tokens || n_sample <= 0) return false;
#if !STRIX_HAS_VULKAN
    (void)out_batch_profiles; (void)out_router_top10_norm; (void)out_single_cb_ms;
    (void)out_mtp_draft_k10_ms; (void)out_mqa_ctx256_ms; (void)out_mqa_ctx1536_ms; (void)out_mqa_ctx3072_ms;
    return false;
#else
    out_batch_profiles.clear();
    out_router_top10_norm.assign(cfg_.n_experts_used, 0.0);

    auto now_ms = []() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    Qwen4Config mir{};
    mir.d_model = cfg_.d_model;
    mir.vocab_size = cfg_.vocab_size;
    mir.max_batch = cfg_.max_batch;
    Qwen4Scratch msc{};
    sync_mirror_scratch(msc);

    // 1. Real router weight distribution & real expert diversity sample across 256 tokens on layers {4, 14, 24, 34}
    reset();
    const int32_t probe_b = std::min<int32_t>(cfg_.max_batch, 256);
    float* emb_host = static_cast<float*>(sc_.emb_in.host_ptr);
    for (int32_t b = 0; b < probe_b; ++b) {
        STRIX_MOE_CPU_NS::extract_embedding_row(GgmlType::Q8_0, tok_embd_host_.data(),
                                                sample_tokens[b % n_sample], cfg_.d_model,
                                                emb_host + static_cast<size_t>(b) * cfg_.d_model);
    }

    std::vector<std::vector<uint32_t>> sampled_ids;
    std::array<double, 10> rank_sum{};
    int32_t rank_cnt = 0;

    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        rt_->begin_cmd(work_cb_, true);
        if (il == 0) {
            cmd_ops_hc_broadcast(work_cb_, sc_.emb_in.bda, sc_.streams.bda, static_cast<uint32_t>(probe_b));
            cmd_barrier(work_cb_);
        }
        record_layer_forward(work_cb_, il, probe_b, 0, true, false, false);
        cmd_barrier(work_cb_, true);
        rt_->end_cmd(work_cb_);
        rt_->submit_and_wait(work_cb_);

        const auto& lw = layers_[static_cast<size_t>(il)];
        if (lw.is_moe && (il == 4 || il == 14 || il == 24 || il == 34)) {
            const uint32_t* ids = static_cast<const uint32_t*>(sc_.moe_topk_ids.host_ptr);
            const float* wts = static_cast<const float*>(sc_.moe_topk_wts.host_ptr);
            std::vector<uint32_t> layer_ids(ids, ids + static_cast<size_t>(probe_b) * cfg_.n_experts_used);
            sampled_ids.push_back(std::move(layer_ids));

            for (int32_t t = 0; t < probe_b; ++t) {
                std::vector<float> sw(cfg_.n_experts_used);
                double wsum = 0.0;
                for (int32_t k = 0; k < cfg_.n_experts_used; ++k) {
                    float w = std::max(0.0f, wts[static_cast<size_t>(t) * cfg_.n_experts_used + k]);
                    sw[k] = w;
                    wsum += w;
                }
                std::sort(sw.begin(), sw.end(), std::greater<float>());
                if (wsum > 1e-8) {
                    for (int32_t k = 0; k < cfg_.n_experts_used; ++k) {
                        rank_sum[k] += static_cast<double>(sw[k]) / wsum;
                    }
                    ++rank_cnt;
                }
            }
        }
    }
    if (rank_cnt > 0) {
        for (int32_t k = 0; k < cfg_.n_experts_used; ++k) {
            out_router_top10_norm[k] = rank_sum[k] / rank_cnt;
        }
    }

    auto compute_moe_diversity = [&](int32_t B, double& avg_uniq, double& avg_max_dup) {
        avg_uniq = 0.0;
        avg_max_dup = 1.0;
        if (sampled_ids.empty() || B <= 0) return;
        const int32_t eff_b = std::min(B, probe_b);
        double u_sum = 0.0, d_sum = 0.0;
        std::vector<int32_t> counts(cfg_.n_experts, 0);
        for (const auto& lid : sampled_ids) {
            std::fill(counts.begin(), counts.end(), 0);
            int32_t uniq = 0, mdup = 0;
            for (int32_t t = 0; t < eff_b; ++t) {
                for (int32_t k = 0; k < cfg_.n_experts_used; ++k) {
                    const uint32_t e = lid[static_cast<size_t>(t) * cfg_.n_experts_used + k];
                    if (e < static_cast<uint32_t>(cfg_.n_experts)) {
                        if (counts[e]++ == 0) ++uniq;
                        if (counts[e] > mdup) mdup = counts[e];
                    }
                }
            }
            u_sum += uniq;
            d_sum += mdup;
        }
        avg_uniq = u_sum / sampled_ids.size();
        avg_max_dup = d_sum / sampled_ids.size();
    };

    std::vector<int32_t> gpu_moe_layers;
    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        if (layers_[static_cast<size_t>(il)].is_moe && layers_[static_cast<size_t>(il)].moe_on_gpu) {
            gpu_moe_layers.push_back(il);
        }
    }

    const int32_t batches[] = {1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 256};
    for (int32_t b : batches) {
        if (b > cfg_.max_batch) continue;
        NemochonkLabBatchProfile row{};
        row.batch = b;
        compute_moe_diversity(b, row.avg_unique_experts, row.avg_max_group_dup);

        const uint32_t ub = static_cast<uint32_t>(b);
        const int32_t reps = (b <= 8) ? 3 : ((b <= 64) ? 2 : 1);
        const int32_t slice_l = (b >= 64) ? 10 : cfg_.n_layers;

        double trunk_sum = 0.0;
        double worst_sub = 0.0;
        for (int32_t rep = 0; rep <= reps; ++rep) {
            reset();
            double sub_max = 0.0;
            const double t0 = now_ms();
            for (int32_t il0 = 0; il0 < cfg_.n_layers; il0 += slice_l) {
                const int32_t il1 = std::min(il0 + slice_l, cfg_.n_layers);
                const double s0 = now_ms();
                rt_->begin_cmd(work_cb_, true);
                if (il0 == 0) {
                    cmd_ops_hc_broadcast(work_cb_, sc_.emb_in.bda, sc_.streams.bda, ub);
                    cmd_barrier(work_cb_);
                }
                for (int32_t il = il0; il < il1; ++il) {
                    record_layer_forward(work_cb_, il, b, 0, true, false, false);
                }
                cmd_barrier(work_cb_, true);
                rt_->end_cmd(work_cb_);
                rt_->submit_and_wait(work_cb_);
                const double sdt = now_ms() - s0;
                if (sdt > sub_max) sub_max = sdt;
            }
            const double dt = now_ms() - t0;
            if (rep > 0) {
                trunk_sum += dt;
                if (sub_max > worst_sub) worst_sub = sub_max;
            }
        }
        row.trunk_total_ms = trunk_sum / reps;
        row.max_submit_ms_10l = worst_sub;

        if (!sampled_ids.empty()) {
            std::memcpy(sc_.moe_topk_ids.host_ptr, sampled_ids[0].data(),
                        static_cast<size_t>(b) * cfg_.n_experts_used * sizeof(uint32_t));
        }
        double moe_sum = 0.0;
        const int32_t moe_slice = (b >= 64) ? 10 : static_cast<int32_t>(gpu_moe_layers.size());
        for (int32_t rep = 0; rep <= reps; ++rep) {
            const double t0 = now_ms();
            for (int32_t mi0 = 0; mi0 < static_cast<int32_t>(gpu_moe_layers.size()); mi0 += moe_slice) {
                const int32_t mi1 = std::min<int32_t>(mi0 + moe_slice, static_cast<int32_t>(gpu_moe_layers.size()));
                rt_->begin_cmd(work_cb_, true);
                for (int32_t mi = mi0; mi < mi1; ++mi) {
                    const auto& lw = layers_[static_cast<size_t>(gpu_moe_layers[mi])];
                    const uint32_t up2_flag = (lw.up_bits == 2u) ? 4u : 0u;
                    PcNemochonkMoe pm0{
                        sc_.moe_lat.bda, lw.has_up_inv_s ? lw.strixm5_up_inv_s.bda : 0ul,
                        sc_.moe_x_rot.bda, sc_.moe_logits.bda, lw.exp_probs_b.bda,
                        sc_.moe_topk_ids.bda, sc_.moe_topk_wts.bda, 0ul,
                        0u, ub, 0u, cfg_.routed_scale, cfg_.relu_clamp, 0u
                    };
                    rt_->cmd_dispatch(work_cb_, pipe_moe_m0_, &pm0, sizeof(pm0), ub, 1u, 1u);
                    cmd_barrier(work_cb_);
                    if (ub == 1u) {
                        PcNemochonkMoe pm2{lw.strixm5_experts.bda, sc_.moe_x_rot.bda, sc_.moe_topk_ids.bda, sc_.moe_act_rot.bda, 0ul, 0ul, 0ul, 0ul, 2u, 1u, 1u | up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u};
                        rt_->cmd_dispatch(work_cb_, pipe_moe_m2_b1_, &pm2, sizeof(pm2), 64u, 10u, 1u);
                        cmd_barrier(work_cb_);
                        PcNemochonkMoe pm3{lw.strixm5_experts.bda, sc_.moe_act_rot.bda, sc_.moe_topk_ids.bda, sc_.moe_partials.bda, 0ul, 0ul, 0ul, 0ul, 3u, 1u, 1u | up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u};
                        rt_->cmd_dispatch(work_cb_, pipe_moe_m3_b1_, &pm3, sizeof(pm3), 96u, 10u, 1u);
                        cmd_barrier(work_cb_);
                    } else {
                        const bool cap2 = (ub <= 2u);
                        PcNemochonkMoe pm1{sc_.moe_topk_ids.bda, sc_.moe_groups.bda, sc_.moe_group_meta.bda, sc_.moe_indirect.bda, 0ul, 0ul, 0ul, 0ul, 1u, ub, cap2 ? 2u : 0u, cfg_.routed_scale, cfg_.relu_clamp, 0u};
                        rt_->cmd_dispatch(work_cb_, pipe_moe_m1_, &pm1, sizeof(pm1), 1u, 1u, 1u);
                        cmd_barrier(work_cb_);
                        PcNemochonkMoe pm2{lw.strixm5_experts.bda, sc_.moe_x_rot.bda, sc_.moe_groups.bda, sc_.moe_act_rot.bda, 0ul, 0ul, 0ul, 0ul, 2u, ub, up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u};
                        rt_->cmd_dispatch_indirect(work_cb_, cap2 ? pipe_moe_m2_v2_ : pipe_moe_m2_grp8_, &pm2, sizeof(pm2), sc_.moe_indirect.buffer, sc_.moe_indirect.offset);
                        cmd_barrier(work_cb_);
                        PcNemochonkMoe pm3{lw.strixm5_experts.bda, sc_.moe_act_rot.bda, sc_.moe_groups.bda, sc_.moe_partials.bda, 0ul, 0ul, 0ul, 0ul, 3u, ub, up2_flag, cfg_.routed_scale, cfg_.relu_clamp, 0u};
                        rt_->cmd_dispatch_indirect(work_cb_, cap2 ? pipe_moe_m3_v2_ : pipe_moe_m3_grp8_, &pm3, sizeof(pm3), sc_.moe_indirect.buffer, sc_.moe_indirect.offset + 16u);
                        cmd_barrier(work_cb_);
                    }
                    PcNemochonkMoe pm4{sc_.moe_partials.bda, sc_.moe_topk_wts.bda, sc_.moe_lat_out.bda, 0ul, 0ul, 0ul, 0ul, 0ul, 4u, ub, 0u, cfg_.routed_scale, cfg_.relu_clamp, 0u};
                    rt_->cmd_dispatch(work_cb_, pipe_moe_m4_, &pm4, sizeof(pm4), (ub * (static_cast<uint32_t>(cfg_.d_latent) >> 2u) + 127u) >> 7, 1u, 1u);
                    cmd_barrier(work_cb_);
                }
                cmd_barrier(work_cb_, true);
                rt_->end_cmd(work_cb_);
                rt_->submit_and_wait(work_cb_);
            }
            const double dt = now_ms() - t0;
            if (rep > 0) moe_sum += dt;
        }
        row.moe_only_ms = moe_sum / reps;
        row.non_moe_ms  = std::max(0.0, row.trunk_total_ms - row.moe_only_ms);

        if (b <= cfg_.max_verify_k) {
            double lm_sum = 0.0;
            for (int32_t rep = 0; rep <= 3; ++rep) {
                const double t0 = now_ms();
                rt_->begin_cmd(work_cb_, true);
                vk_->cmd_lm_head_and_argmax(work_cb_, output_w_, msc, mir, ub);
                cmd_barrier(work_cb_, true);
                rt_->end_cmd(work_cb_);
                rt_->submit_and_wait(work_cb_);
                const double dt = now_ms() - t0;
                if (rep > 0) lm_sum += dt;
            }
            row.lm_head_ms = lm_sum / 3.0;
        }

        out_batch_profiles.push_back(row);
    }

    reset();
    if (single_cb_ready_) {
        auto* ctrl = static_cast<uint32_t*>(sc_.step_ctrl.host_ptr);
        double sc_sum = 0.0;
        for (int32_t rep = 0; rep <= 4; ++rep) {
            ctrl[0] = static_cast<uint32_t>(128 + rep);
            const double t0 = now_ms();
            rt_->submit_and_wait(single_cb_);
            const double dt = now_ms() - t0;
            if (rep > 0) sc_sum += dt;
        }
        out_single_cb_ms = sc_sum / 4.0;
    }

    {
        double mtp_sum = 0.0;
        int32_t dummy_t1 = 0;
        for (int32_t rep = 0; rep <= 4; ++rep) {
            const double t0 = now_ms();
            mtp_draft_step(sample_tokens[0], 10 + rep, 0, 1, &dummy_t1);
            const double dt = now_ms() - t0;
            if (rep > 0) mtp_sum += dt;
        }
        out_mtp_draft_k10_ms = mtp_sum / 4.0;
    }

    auto measure_mqa_ctx = [&](int32_t kv_len) -> double {
        if (kv_len >= cfg_.max_seq_len) kv_len = cfg_.max_seq_len - 2;
        const int32_t eff_pos = std::max(1, kv_len - 1);
        double tot = 0.0;
        for (int32_t rep = 0; rep <= 3; ++rep) {
            const double t0 = now_ms();
            rt_->begin_cmd(work_cb_, true);
            for (const auto& lw : layers_) {
                if (lw.layer_idx >= cfg_.n_layers || !lw.is_mqa) continue;
                const int32_t m = lw.mqa_slot;
                bool sparse_active = false;
                if (kv_len > cfg_.idx_topk) {
                    sparse_active = true;
                    PcNemochonkMqa pm1{sc_.idx_q.bda, sc_.mqa_idx_k_cache[m].bda, 0ul, sc_.idx_w.bda, sc_.idx_scores.bda, 0ul, 0ul, 1u, static_cast<uint32_t>(eff_pos), 1u, static_cast<uint32_t>(cfg_.max_seq_len), 0u, cfg_.idx_proj_scale};
                    rt_->cmd_dispatch(work_cb_, pipe_mqa_, &pm1, sizeof(pm1), (static_cast<uint32_t>(kv_len) + 3u) >> 2, 1u, 1u);
                    cmd_barrier(work_cb_);
                    PcNemochonkMqa pm2{0ul, 0ul, sc_.idx_sel_count.bda, 0ul, sc_.idx_scores.bda, sc_.idx_sel_cells.bda, 0ul, 2u, static_cast<uint32_t>(eff_pos), 1u, static_cast<uint32_t>(cfg_.max_seq_len), 0u, 0.0f};
                    rt_->cmd_dispatch(work_cb_, pipe_mqa_, &pm2, sizeof(pm2), 1u, 1u, 1u);
                    cmd_barrier(work_cb_);
                }
                PcNemochonkMqa pm3{sc_.qkvgba.bda, sc_.mqa_k_cache[m].bda, sc_.mqa_v_cache[m].bda, sparse_active ? sc_.idx_sel_cells.bda : 0ul, sc_.attn_y.bda, sparse_active ? sc_.idx_sel_count.bda : 0ul, 0ul, 3u, static_cast<uint32_t>(eff_pos), 1u, 4736u, 0u, cfg_.mqa_scale};
                rt_->cmd_dispatch(work_cb_, pipe_mqa_, &pm3, sizeof(pm3), 16u, 1u, 1u);
                cmd_barrier(work_cb_);
            }
            cmd_barrier(work_cb_, true);
            rt_->end_cmd(work_cb_);
            rt_->submit_and_wait(work_cb_);
            const double dt = now_ms() - t0;
            if (rep > 0) tot += dt;
        }
        return tot / 3.0;
    };
    out_mqa_ctx256_ms  = measure_mqa_ctx(256);
    out_mqa_ctx1536_ms = measure_mqa_ctx(1536);
    out_mqa_ctx3072_ms = measure_mqa_ctx(3072);

    reset();
    return true;
#endif
}

NemochonkRunner::SlotPoolPlan NemochonkRunner::compute_slot_pool_plan(
    const std::vector<uint32_t>& layer_strides,
    uint32_t experts_per_layer) {
    return strix::nemochonk::compute_nemochonk_slot_pool_plan(layer_strides, experts_per_layer);
}

ExpertMemoryManager& NemochonkRunner::expert_mgr_for_layer(uint32_t layer_idx) {
    if (slot_pool_plan_.is_mixed() && expert_mgr_lo_.is_initialized() &&
        static_cast<size_t>(layer_idx) < slot_pool_plan_.layer_bucket.size() &&
        slot_pool_plan_.layer_bucket[static_cast<size_t>(layer_idx)] == 1u) {
        return expert_mgr_lo_;
    }
    return expert_mgr_;
}

bool NemochonkRunner::init_expert_memory(std::string* err) {
    const bool need_expert_mgr = (has_cpu_moe_ ||
                                  opts_.moe_cpu_layers > 0 ||
                                  opts_.arena_budget_mb > 0 ||
                                  opts_.vram_expert_budget_mb > 0 ||
                                  !opts_.gmoe_profile_path.empty());
    if (!need_expert_mgr) {
        return true;
    }

    const int32_t total_layers = cfg_.n_layers + cfg_.nextn_predict_layers;
    std::vector<uint32_t> layer_strides(static_cast<size_t>(std::max(0, total_layers)), 0u);
    size_t max_exp_bytes = 0;
    for (const auto& lw : layers_) {
        if (lw.is_moe) {
            const uint32_t st = lw.strixm5_expert_stride > 0u
                ? lw.strixm5_expert_stride
                : strix::nemochonk::kMistral5ExpertStrideBytes;
            if (lw.layer_idx >= 0 && static_cast<size_t>(lw.layer_idx) < layer_strides.size()) {
                layer_strides[static_cast<size_t>(lw.layer_idx)] = st;
            }
            max_exp_bytes = std::max(max_exp_bytes, static_cast<size_t>(st));
        }
    }
    if (max_exp_bytes == 0) {
        max_exp_bytes = strix::nemochonk::kMistral5ExpertStrideBytes;
    }

    slot_pool_plan_ = compute_slot_pool_plan(layer_strides, static_cast<uint32_t>(std::max(0, cfg_.n_experts)));

    auto make_cfg = [&](size_t slot_bytes, uint32_t arena_mb, uint32_t vram_mb) {
        ExpertMemoryConfig emc{};
        emc.arena_budget_mb           = arena_mb;
        emc.vram_expert_budget_mb     = vram_mb;
        emc.enable_async_prefetch     = opts_.enable_async_prefetch ? 1u : 0u;
        emc.gmoe_profile_path         = opts_.gmoe_profile_path;
        emc.moe_cpu_layers            = opts_.moe_cpu_layers;
        emc.total_layers              = total_layers;
        emc.experts_per_layer         = cfg_.n_experts;
        emc.slot_size_bytes           = (slot_bytes + 255ULL) & ~255ULL;
        emc.is_unified_memory         = rt_ ? rt_->caps().is_unified_memory : false;
        emc.uma_shared_alias          = rt_ ? rt_->caps().has_large_rebar_uma : false;
        emc.allow_host_tier0_fallback = true;
        emc.cpu_fallback = [](const MoeCpuFallbackRequest& req) {
            const auto* ctx = static_cast<const NemochonkCpuFallbackCtx*>(req.user_ctx);
            const float* bias_ptr = ctx ? ctx->bias_ptr : nullptr;
            if (strix_m5_has_layer(static_cast<int32_t>(req.layer_idx))) {
                strix_m5_forward_moe_task(static_cast<int32_t>(req.layer_idx),
                                          req.x_in,
                                          req.expert_weights,
                                          bias_ptr,
                                          static_cast<int32_t>(req.batch),
                                          req.y_out,
                                          0,
                                          1);
            } else if (ctx && req.x_in && req.y_out) {
                std::memset(req.y_out, 0, static_cast<size_t>(req.batch) * static_cast<size_t>(ctx->d_latent) * sizeof(float));
            }
        };
        return emc;
    };

    if (slot_pool_plan_.is_mixed() && slot_pool_plan_.two_bucket_pool_bytes > 0ULL) {
        const double hi_frac = static_cast<double>(slot_pool_plan_.hi_layers) *
                               static_cast<double>(slot_pool_plan_.hi_stride_bytes) *
                               static_cast<double>(slot_pool_plan_.experts_per_layer) /
                               static_cast<double>(slot_pool_plan_.two_bucket_pool_bytes);
        auto split_mb = [&](uint32_t total_mb, uint32_t& out_hi, uint32_t& out_lo) {
            if (total_mb == 0u) { out_hi = 0u; out_lo = 0u; return; }
            out_hi = std::max<uint32_t>(1u, static_cast<uint32_t>(std::llround(static_cast<double>(total_mb) * hi_frac)));
            if (out_hi >= total_mb && total_mb > 1u) out_hi = total_mb - 1u;
            out_lo = total_mb - out_hi;
        };
        uint32_t arena_hi = 0u, arena_lo = 0u, vram_hi = 0u, vram_lo = 0u;
        split_mb(opts_.arena_budget_mb, arena_hi, arena_lo);
        split_mb(opts_.vram_expert_budget_mb, vram_hi, vram_lo);
        if (!expert_mgr_.init(make_cfg(static_cast<size_t>(slot_pool_plan_.hi_stride_bytes), arena_hi, vram_hi), rt_, err)) {
            return false;
        }
        if (!expert_mgr_lo_.init(make_cfg(static_cast<size_t>(slot_pool_plan_.lo_stride_bytes), arena_lo, vram_lo), rt_, err)) {
            expert_mgr_.shutdown();
            return false;
        }
        std::fprintf(stderr,
                     "[NemochonkRunner] 2-bucket slot pool active: hi=%u layers (%llu B), lo=%u layers (%llu B), "
                     "reclaimed=%.2f MiB (%.2f%%), BDA meta=%.1f KiB\n",
                     slot_pool_plan_.hi_layers,
                     static_cast<unsigned long long>(slot_pool_plan_.hi_stride_bytes),
                     slot_pool_plan_.lo_layers,
                     static_cast<unsigned long long>(slot_pool_plan_.lo_stride_bytes),
                     static_cast<double>(slot_pool_plan_.reclaimed_bytes) / (1024.0 * 1024.0),
                     100.0 * static_cast<double>(slot_pool_plan_.reclaimed_bytes) /
                         static_cast<double>(slot_pool_plan_.uniform_pool_bytes),
                     static_cast<double>(slot_pool_plan_.bda_table_meta_bytes) / 1024.0);
    } else {
        if (!expert_mgr_.init(make_cfg(max_exp_bytes, opts_.arena_budget_mb, opts_.vram_expert_budget_mb), rt_, err)) {
            return false;
        }
    }

    // Register .strixm5 layer files as Tier 2 shard sources with real hdr.data_offset & hdr.expert_stride_bytes
    const std::string m5_dir = resolve_strixm5_dir(core_gguf_path_);
    for (const auto& lw : layers_) {
        if (!lw.is_moe) continue;
        ExpertMemoryManager& mgr = expert_mgr_for_layer(static_cast<uint32_t>(lw.layer_idx));
        const size_t exp_stride = lw.strixm5_expert_stride > 0u
            ? static_cast<size_t>(lw.strixm5_expert_stride)
            : max_exp_bytes;
        const std::string shard_path = strixm5_layer_file_path(m5_dir, lw.layer_idx);
        const int32_t shard_id = mgr.register_shard_file(shard_path);
        if (shard_id >= 0 && cfg_.n_experts > 0) {
            for (int32_t e = 0; e < cfg_.n_experts; ++e) {
                ExpertSliceSource src{};
                src.shard_id   = shard_id;
                src.abs_offset = lw.strixm5_data_offset + static_cast<uint64_t>(e) * static_cast<uint64_t>(exp_stride);
                src.byte_size  = exp_stride;
                (void)mgr.register_expert_slice(
                    ExpertKey::make(static_cast<uint32_t>(lw.layer_idx), static_cast<uint32_t>(e)), src);
            }
        }
    }
    return true;
}

SpeculativeTargetView NemochonkRunner::target_view(bool use_shortlist) const {
    SpeculativeTargetView view{};
    view.embed_bda             = 0;
    view.lm_head_bda           = output_w_.bda;
    view.logits_bda            = sc_.logits.bda;
    view.argmax_bda            = sc_.argmax_out.bda;
    view.tok_embd_host_ptr     = tok_embd_host_.empty() ? nullptr : tok_embd_host_.data();
    view.tok_embd_type         = static_cast<int32_t>(GgmlType::Q8_0);
    view.lm_head_type          = static_cast<int32_t>(output_w_.type);
    view.d_model               = cfg_.d_model;
    view.vocab_size            = cfg_.vocab_size;
    view.n_layers              = cfg_.n_layers;
    view.shortlist_lm_head     = (use_shortlist && shortlist_.valid()) ? 1 : 0;
    view.shortlist_lm_head_ptr = (use_shortlist && shortlist_.valid())
        ? const_cast<NemochonkVocabShortlist*>(&shortlist_)
        : nullptr;
    view.logits_bytes          = sc_.logits.size;
    return view;
}

bool NemochonkRunner::verify_draft_tree(const DraftTree& tree,
                                        int32_t start_pos,
                                        std::vector<int32_t>* out_node_argmax,
                                        bool compute_full_lmhead) {
    if (!initialized_ || !tree.is_valid()) return false;
    if (tree.num_nodes > cfg_.max_verify_k) return false;
    int32_t node_pos[DraftTree::kMaxNodes]{};
    tree.fill_node_positions(start_pos, node_pos);
    if (!forward_verify_tree(tree.token_ids, tree.parent_idx, node_pos, tree.num_nodes,
                             start_pos, compute_full_lmhead)) {
        return false;
    }
    if (out_node_argmax) {
        out_node_argmax->resize(static_cast<size_t>(tree.num_nodes));
        if (sc_.argmax_out.host_ptr) {
            const auto* am = static_cast<const uint32_t*>(sc_.argmax_out.host_ptr);
            for (int32_t i = 0; i < tree.num_nodes; ++i) {
                (*out_node_argmax)[static_cast<size_t>(i)] = static_cast<int32_t>(am[i]);
            }
        }
    }
    return true;
}

bool NemochonkRunner::commit_draft_tree_path(const DraftTree& tree,
                                             const TreeVerifyPathResult& path,
                                             int32_t start_pos) {
    if (!initialized_ || !tree.is_valid() || path.path_len <= 0 || path.path_len > tree.num_nodes) {
        return false;
    }
    return commit_verify_path(tree.token_ids, path.path_indices, path.path_len, start_pos);
}

void NemochonkRunner::rollback_to_pos(int32_t new_pos) {
    if (!initialized_) return;
    const int32_t clamped = std::clamp<int32_t>(new_pos, 0, cur_pos_);
    cur_pos_    = clamped;
    mtp_kv_pos_ = std::min(mtp_kv_pos_, clamped);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > clamped) {
        active_kv_tokens_.resize(static_cast<size_t>(clamped));
    }
    if (active_drafter_) {
        active_drafter_->rollback_state(static_cast<uint32_t>(clamped));
    }
    lookup_drafter_.rollback_state(static_cast<uint32_t>(clamped));
}

bool NemochonkRunner::dump_eora_covariances(const int32_t* tokens,
                                            int32_t n_tokens,
                                            const std::string& out_path,
                                            std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)tokens; (void)n_tokens; (void)out_path;
    if (err) *err = "dump_eora_covariances requires Vulkan build";
    return false;
#else
    if (!initialized_ || !tokens || n_tokens <= 0) {
        if (err) *err = "NemochonkRunner not initialized or empty token stream";
        return false;
    }
    reset();

    const uint32_t D = static_cast<uint32_t>(cfg_.d_latent);
    const uint32_t E = static_cast<uint32_t>(cfg_.n_experts);
    const uint32_t K = static_cast<uint32_t>(cfg_.n_experts_used);

    std::vector<int32_t> moe_layers;
    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        if (layers_[il].is_moe && layers_[il].moe_on_gpu) {
            moe_layers.push_back(il);
        }
    }
    const size_t n_moe = moe_layers.size();
    std::vector<std::vector<double>> covs(n_moe, std::vector<double>(static_cast<size_t>(D) * D, 0.0));
    std::vector<std::vector<uint64_t>> exp_counts(n_moe, std::vector<uint64_t>(E, 0ull));

    const int32_t max_chunk = std::min<int32_t>(cfg_.max_batch, 64);
    VkBufferRef host_xrot = rt_->alloc_buffer(static_cast<size_t>(max_chunk) * D * sizeof(float),
                                              /*host_cached=*/true, /*device_only=*/false);
    if (!host_xrot.valid() || !host_xrot.host_ptr || !sc_.moe_topk_ids.host_ptr) {
        if (host_xrot.valid()) rt_->free_buffer(host_xrot);
        if (err) *err = "Failed to allocate host_xrot staging buffer";
        return false;
    }

    auto* emb_host = static_cast<float*>(sc_.emb_in.host_ptr);
    const auto* xrot_host = static_cast<const float*>(host_xrot.host_ptr);
    const auto* ids_host  = static_cast<const uint32_t*>(sc_.moe_topk_ids.host_ptr);

    std::vector<int32_t> layer_to_slot(static_cast<size_t>(cfg_.n_layers), -1);
    for (size_t s = 0; s < n_moe; ++s) layer_to_slot[static_cast<size_t>(moe_layers[s])] = static_cast<int32_t>(s);

    uint64_t total_toks = 0ull;
    for (int32_t off = 0; off < n_tokens; off += max_chunk) {
        const int32_t chunk = std::min(max_chunk, n_tokens - off);
        for (int32_t b = 0; b < chunk; ++b) {
            STRIX_MOE_CPU_NS::extract_embedding_row(GgmlType::Q8_0, tok_embd_host_.data(),
                                                    tokens[off + b], cfg_.d_model,
                                                    emb_host + static_cast<size_t>(b) * cfg_.d_model);
        }

        if (vk_) vk_->invalidate_q8();
        rt_->begin_cmd(work_cb_, true);
        cmd_ops_hc_broadcast(work_cb_, sc_.emb_in.bda, sc_.streams.bda, static_cast<uint32_t>(chunk));
        cmd_barrier(work_cb_);
        rt_->end_cmd(work_cb_);
        rt_->submit_and_wait(work_cb_);

        for (int32_t il = 0; il < cfg_.n_layers; ++il) {
            const int32_t slot = layer_to_slot[static_cast<size_t>(il)];
            if (vk_) vk_->invalidate_q8();
            rt_->begin_cmd(work_cb_, true);
            record_layer_forward(work_cb_, il, chunk, off, /*commit_state=*/true, false, false);
            if (slot >= 0) {
                vk_->cmd_copy_f32(work_cb_, sc_.moe_x_rot.bda, host_xrot.bda, static_cast<uint32_t>(chunk) * D);
                cmd_barrier(work_cb_, /*host_visible=*/true);
            } else {
                cmd_barrier(work_cb_);
            }
            rt_->end_cmd(work_cb_);
            rt_->submit_and_wait(work_cb_);

            if (slot >= 0) {
                auto& C = covs[static_cast<size_t>(slot)];
                auto& ec = exp_counts[static_cast<size_t>(slot)];
                for (int32_t b = 0; b < chunk; ++b) {
                    const float* x = xrot_host + static_cast<size_t>(b) * D;
                    for (uint32_t i = 0; i < D; ++i) {
                        const double xi = static_cast<double>(x[i]);
                        double* crow = C.data() + static_cast<size_t>(i) * D;
                        for (uint32_t j = i; j < D; ++j) {
                            crow[j] += xi * static_cast<double>(x[j]);
                        }
                    }
                    const uint32_t* tids = ids_host + static_cast<size_t>(b) * K;
                    for (uint32_t k = 0; k < K; ++k) {
                        if (tids[k] < E) ec[tids[k]] += 1ull;
                    }
                }
            }
        }
        total_toks += static_cast<uint64_t>(chunk);
    }

    rt_->free_buffer(host_xrot);
    reset();

    // Symmetrize upper triangle to lower triangle and write compact binary covariance dump
    // Format: "EORACOV1" (8B) | n_moe(u32) | D(u32) | E(u32) | total_toks(u64) |
    //         for each moe layer: layer_id(u32) | exp_counts[E](u64) | C[D*D](f64)
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Failed to open output covariance file: " + out_path;
        return false;
    }
    const char magic[8] = {'E', 'O', 'R', 'A', 'C', 'O', 'V', '1'};
    const uint32_t n_moe_u32 = static_cast<uint32_t>(n_moe);
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&n_moe_u32), 4);
    ofs.write(reinterpret_cast<const char*>(&D), 4);
    ofs.write(reinterpret_cast<const char*>(&E), 4);
    ofs.write(reinterpret_cast<const char*>(&total_toks), 8);
    for (size_t s = 0; s < n_moe; ++s) {
        auto& C = covs[s];
        for (uint32_t i = 0; i < D; ++i) {
            for (uint32_t j = 0; j < i; ++j) {
                C[static_cast<size_t>(i) * D + j] = C[static_cast<size_t>(j) * D + i];
            }
        }
        const uint32_t lid = static_cast<uint32_t>(moe_layers[s]);
        ofs.write(reinterpret_cast<const char*>(&lid), 4);
        ofs.write(reinterpret_cast<const char*>(exp_counts[s].data()), static_cast<std::streamsize>(E * sizeof(uint64_t)));
        ofs.write(reinterpret_cast<const char*>(C.data()), static_cast<std::streamsize>(static_cast<size_t>(D) * D * sizeof(double)));
    }
    if (!ofs) {
        if (err) *err = "Failed while writing covariance file: " + out_path;
        return false;
    }
    return true;
#endif
}

} // namespace strix
