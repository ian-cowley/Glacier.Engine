#include "strix/ds41_gpu_moe.h"
#include "strix/ds41_ops.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strix::ds41 {

namespace {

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

class Ds41VulkanMoeBackend final : public Ds41MoeBackend {
public:
    Ds41VulkanMoeBackend() = default;
    ~Ds41VulkanMoeBackend() override { destroy(); }

    bool init(const std::string& shader_dir, int device_ord, uint32_t max_vram_mb, std::string* err) {
        if (!vk_.init(device_ord, err)) return false;

        std::string sdir = shader_dir;
        if (sdir.empty()) {
#ifdef STRIX_DEFAULT_SHADER_DIR
            sdir = STRIX_DEFAULT_SHADER_DIR;
#else
            sdir = "shaders";
#endif
        }
        const auto& caps = vk_.caps();
        const uint32_t req_sg = (caps.has_subgroup_size_ctrl && caps.min_subgroup_size <= 32u && caps.max_subgroup_size >= 32u) ? 32u : 0u;
        const uint32_t eff_sg = (req_sg == 32u) ? 32u : caps.subgroup_size;
        rows_per_wg_ = std::max(1u, 128u / eff_sg);

        auto load_p = [&](const char* fname, uint32_t pc_bytes, uint32_t sg, VkComputePipeline& out) -> bool {
            out = vk_.create_pipeline_from_file((std::filesystem::path(sdir) / fname).string(), pc_bytes, sg, {}, err);
            return out.valid();
        };
        if (!load_p("fwht.spv", sizeof(PcFwht), req_sg, pipe_fwht_) ||
            !load_p("htq2_moe_swiglu.spv", sizeof(PcHtq2Swiglu), req_sg, pipe_swiglu_) ||
            !load_p("htq2_moe_down.spv", sizeof(PcHtq2Down), req_sg, pipe_down_) ||
            !load_p("htq2_moe_combine.spv", sizeof(PcHtq2Combine), 0u, pipe_combine_)) {
            destroy();
            return false;
        }

        expert_stride_ = htq2_soa_expert_stride_bytes(kDim_, kInter_);
        const size_t max_bytes = static_cast<size_t>(max_vram_mb) * 1024ull * 1024ull;
        const size_t work_bytes = 128ull * 1024ull * 1024ull;
        const size_t pool_budget = (max_bytes > work_bytes + expert_stride_)
                                     ? (max_bytes - work_bytes)
                                     : (32u * expert_stride_);
        const uint32_t desired_slots = std::max<uint32_t>(32u, static_cast<uint32_t>(pool_budget / expert_stride_));
        const size_t max_buf = static_cast<size_t>(vk_.max_buffer_alloc_bytes());
        size_t slab_bytes = std::min<size_t>(1024ull * 1024ull * 1024ull, max_buf);
        if (slab_bytes < expert_stride_) {
            if (err) *err = "Vulkan max_buffer_alloc_bytes smaller than single expert";
            destroy();
            return false;
        }

        arena_.init(&vk_, slab_bytes, /*host_cached=*/false, /*device_only=*/!caps.has_large_rebar_uma);
        buf_x_ = arena_.alloc_zeroed(kMaxB_ * kDim_ * sizeof(float));
        buf_mid_ = arena_.alloc_zeroed(kMaxPairs_ * kInter_ * sizeof(float));
        buf_partial_ = arena_.alloc_zeroed(kMaxPairs_ * kDim_ * sizeof(float));
        buf_out_ = arena_.alloc_zeroed(kMaxB_ * kDim_ * sizeof(float));
        buf_groups_ = arena_.alloc_zeroed(kMaxPairs_ * sizeof(StrixExpertGroup));
        buf_read_ = arena_.alloc_host_zeroed(kMaxB_ * kDim_ * sizeof(float));
        if (!buf_x_.valid() || !buf_mid_.valid() || !buf_partial_.valid() ||
            !buf_out_.valid() || !buf_groups_.valid() || !buf_read_.valid()) {
            if (err) *err = "Vulkan MoE work buffer allocation failed";
            destroy();
            return false;
        }

        slot_refs_.reserve(desired_slots);
        for (uint32_t s = 0; s < desired_slots; ++s) {
            VkBufferRef ref = arena_.alloc(expert_stride_, 4096u);
            if (!ref.valid()) {
                break;
            }
            slot_refs_.push_back(ref);
        }
        pool_slots_ = static_cast<uint32_t>(slot_refs_.size());
        if (pool_slots_ < 16u) {
            if (err) *err = "Vulkan MoE expert pool allocation failed (<16 slots)";
            destroy();
            return false;
        }

        cb_ = vk_.alloc_command_buffer();
        fence_ = vk_.create_fence(false);
        slot_keys_.assign(pool_slots_, 0xFFFFFFFFu);
        slot_freq_.assign(pool_slots_, 0u);
        slot_stamp_.assign(pool_slots_, 0u);
        x_rot_scratch_.resize(static_cast<size_t>(kMaxB_) * kDim_);
        return true;
    }

    const char* name() const noexcept override { return "vulkan"; }

    bool run_moe(const Ds41ExpertLayer& layer,
                 const float* x_in,
                 const uint32_t* exp_ids,
                 const float* exp_wts,
                 uint32_t B,
                 uint32_t topk,
                 float swiglu_limit,
                 float routed_scale,
                 float* y_out) override {
        if (B == 0u || B > kMaxB_ || layer.dim() != kDim_ || layer.inter_dim() != kInter_) return false;
        std::lock_guard<std::mutex> lk(mu_);

        const uint32_t pairs = B * topk;
        if (pairs > kMaxPairs_) return false;
        std::vector<StrixExpertGroup> all_groups(pairs);
        const uint32_t ng = build_expert_groups(exp_ids, exp_wts, B, topk, routed_scale, all_groups.data(), 5u);

        ++batch_stamp_;
        if (batch_stamp_ == 0u) {
            std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0u);
            batch_stamp_ = 1u;
        }

        std::vector<uint8_t> is_hit(ng, 0u);
        std::vector<StrixExpertGroup> gpu_groups;
        std::vector<StrixExpertGroup> cpu_groups;
        gpu_groups.reserve(ng);
        cpu_groups.reserve(ng);

        // Pass 1: resolve existing VRAM cache hits first so Clock-LFU never evicts a same-batch hit.
        for (uint32_t g = 0; g < ng; ++g) {
            const uint32_t key = (layer.layer_id() << 16) | (all_groups[g].expert_id & 0xFFFFu);
            auto it = key_to_slot_.find(key);
            if (it != key_to_slot_.end()) {
                const uint32_t slot = it->second;
                is_hit[g] = 1u;
                slot_stamp_[slot] = batch_stamp_;
                if (slot_freq_[slot] < 15u) {
                    ++slot_freq_[slot];
                }
                StrixExpertGroup gg = all_groups[g];
                const uint64_t bda = slot_refs_[slot].bda;
                gg.expert_id = slot;
                gg._pad0 = static_cast<uint32_t>(bda & 0xFFFFFFFFull);
                gg._pad1 = static_cast<uint32_t>(bda >> 32);
                gpu_groups.push_back(gg);
            }
        }

        // Pass 2: 2-hit Clock-LFU promotion (capped per call); remaining misses run concurrently on CPU.
        const bool cold_fill = (key_to_slot_.size() < pool_slots_);
        const uint32_t max_promo = cold_fill ? (B >= 16u ? 16u : 4u) : (B >= 16u ? 8u : 2u);
        uint32_t promotions = 0u;
        std::vector<uint8_t> cold_scratch;

        for (uint32_t g = 0; g < ng; ++g) {
            if (is_hit[g]) continue;
            const uint32_t orig_eid = all_groups[g].expert_id;
            const uint32_t key = (layer.layer_id() << 16) | (orig_eid & 0xFFFFu);
            uint8_t& hits = seen_hits_[key];
            if (hits < 255u) {
                ++hits;
            }

            const bool eligible = (key_to_slot_.size() < pool_slots_) || (hits >= 2u);
            if (eligible && promotions < max_promo && pool_slots_ > 0u) {
                const uint8_t* ep = layer.get_expert_ptr(orig_eid, cold_scratch);
                if (!ep) return false;

                uint32_t victim = 0xFFFFFFFFu;
                for (uint32_t steps = 0; steps < pool_slots_ * 17u; ++steps) {
                    const uint32_t idx = clock_hand_;
                    clock_hand_ = (clock_hand_ + 1u) % pool_slots_;
                    if (slot_stamp_[idx] == batch_stamp_) continue;
                    if (slot_freq_[idx] == 0u) {
                        victim = idx;
                        break;
                    }
                    --slot_freq_[idx];
                }
                if (victim != 0xFFFFFFFFu) {
                    if (!vk_.upload_to_buffer(slot_refs_[victim], ep, expert_stride_, 0u)) {
                        return false;
                    }
                    if (slot_keys_[victim] != 0xFFFFFFFFu) {
                        key_to_slot_.erase(slot_keys_[victim]);
                    }
                    slot_keys_[victim] = key;
                    slot_freq_[victim] = 1u;
                    slot_stamp_[victim] = batch_stamp_;
                    key_to_slot_[key] = victim;
                    seen_hits_[key] = 0u;
                    ++promotions;

                    StrixExpertGroup gg = all_groups[g];
                    const uint64_t bda = slot_refs_[victim].bda;
                    gg.expert_id = victim;
                    gg._pad0 = static_cast<uint32_t>(bda & 0xFFFFFFFFull);
                    gg._pad1 = static_cast<uint32_t>(bda >> 32);
                    gpu_groups.push_back(gg);
                    continue;
                }
            }
            cpu_groups.push_back(all_groups[g]);
        }

        if (gpu_groups.empty()) {
            for (uint32_t b = 0; b < B; ++b) {
                wht64_vector(x_in + static_cast<size_t>(b) * kDim_,
                             x_rot_scratch_.data() + static_cast<size_t>(b) * kDim_,
                             kDim_);
            }
            ds41_htq2_soa_moe_groups_cpu(layer,
                                         x_rot_scratch_.data(),
                                         cpu_groups.data(),
                                         static_cast<uint32_t>(cpu_groups.size()),
                                         B,
                                         topk,
                                         swiglu_limit,
                                         y_out,
                                         /*zero_y_first=*/true);
            return true;
        }

        const uint32_t gpu_ng = static_cast<uint32_t>(gpu_groups.size());
        if (!vk_.upload_to_buffer(buf_x_, x_in, static_cast<size_t>(B) * kDim_ * sizeof(float)) ||
            !vk_.upload_to_buffer(buf_groups_, gpu_groups.data(), static_cast<size_t>(gpu_ng) * sizeof(StrixExpertGroup))) {
            return false;
        }

        vk_.begin_cmd(cb_, true);
        if (!cpu_groups.empty()) {
            vkCmdFillBuffer(cb_, buf_partial_.buffer, buf_partial_.offset,
                            static_cast<VkDeviceSize>(pairs) * kDim_ * sizeof(float), 0u);
            vk_.cmd_barrier_transfer_to_compute(cb_);
        }
        const PcFwht pf_in{buf_x_.bda, 64u, B * kDim_};
        vk_.cmd_dispatch(cb_, pipe_fwht_, &pf_in, sizeof(pf_in), (B * kDim_) / 64u);
        vk_.cmd_barrier_compute(cb_);

        const PcHtq2Swiglu ps{
            slot_refs_[0].bda, buf_x_.bda, buf_groups_.bda, buf_mid_.bda,
            static_cast<uint64_t>(expert_stride_), kDim_, kInter_, gpu_ng, 0u, swiglu_limit, 0u
        };
        vk_.cmd_dispatch(cb_, pipe_swiglu_, &ps, sizeof(ps),
                         (kInter_ + rows_per_wg_ - 1u) / rows_per_wg_, gpu_ng, 1u);
        vk_.cmd_barrier_compute(cb_);

        const PcFwht pf_mid{buf_mid_.bda, 64u, pairs * kInter_};
        vk_.cmd_dispatch(cb_, pipe_fwht_, &pf_mid, sizeof(pf_mid), (pairs * kInter_) / 64u);
        vk_.cmd_barrier_compute(cb_);

        const PcHtq2Down pd{
            slot_refs_[0].bda, buf_mid_.bda, buf_groups_.bda, buf_partial_.bda,
            static_cast<uint64_t>(expert_stride_), kDim_, kInter_, gpu_ng, 0u
        };
        vk_.cmd_dispatch(cb_, pipe_down_, &pd, sizeof(pd),
                         (kDim_ + rows_per_wg_ - 1u) / rows_per_wg_, gpu_ng, 1u);
        vk_.cmd_barrier_compute(cb_);

        const PcHtq2Combine pc_comb{buf_partial_.bda, buf_out_.bda, kDim_, B, topk, 0u};
        vk_.cmd_dispatch(cb_, pipe_combine_, &pc_comb, sizeof(pc_comb), (kDim_ + 255u) / 256u, B, 1u);
        vk_.cmd_barrier_compute(cb_);

        const VkBufferCopy region{buf_out_.offset, buf_read_.offset, static_cast<VkDeviceSize>(B) * kDim_ * sizeof(float)};
        vkCmdCopyBuffer(cb_, buf_out_.buffer, buf_read_.buffer, 1u, &region);
        vk_.cmd_barrier_host_read(cb_);
        vk_.end_cmd(cb_);
        vk_.submit_async(cb_, fence_);

        if (!cpu_groups.empty()) {
            for (uint32_t b = 0; b < B; ++b) {
                wht64_vector(x_in + static_cast<size_t>(b) * kDim_,
                             x_rot_scratch_.data() + static_cast<size_t>(b) * kDim_,
                             kDim_);
            }
            ds41_htq2_soa_moe_groups_cpu(layer,
                                         x_rot_scratch_.data(),
                                         cpu_groups.data(),
                                         static_cast<uint32_t>(cpu_groups.size()),
                                         B,
                                         topk,
                                         swiglu_limit,
                                         y_out,
                                         /*zero_y_first=*/true);
        }

        vk_.wait_fence(fence_, UINT64_MAX);
        if (cpu_groups.empty()) {
            std::memcpy(y_out, buf_read_.host_ptr, static_cast<size_t>(B) * kDim_ * sizeof(float));
        } else {
            ds41_axpy_f32(y_out, static_cast<const float*>(buf_read_.host_ptr), 1.0f, B * kDim_);
        }
        return true;
    }

private:
    void destroy() {
        if (fence_ != VK_NULL_HANDLE) {
            vk_.destroy_fence(fence_);
            fence_ = VK_NULL_HANDLE;
        }
        if (cb_ != VK_NULL_HANDLE) {
            vk_.free_command_buffer(cb_);
            cb_ = VK_NULL_HANDLE;
        }
        vk_.destroy_pipeline(pipe_combine_);
        vk_.destroy_pipeline(pipe_down_);
        vk_.destroy_pipeline(pipe_swiglu_);
        vk_.destroy_pipeline(pipe_fwht_);
        slot_refs_.clear();
        arena_.destroy();
        vk_.destroy();
    }

    static constexpr uint32_t kDim_ = 5120u;
    static constexpr uint32_t kInter_ = 2304u;
    static constexpr uint32_t kMaxB_ = 64u;
    static constexpr uint32_t kMaxPairs_ = 64u * 8u;

    VkRuntime vk_;
    VkMegaArena arena_;
    VkComputePipeline pipe_fwht_, pipe_swiglu_, pipe_down_, pipe_combine_;
    std::vector<VkBufferRef> slot_refs_;
    VkBufferRef buf_x_, buf_mid_, buf_partial_, buf_out_, buf_groups_, buf_read_;
    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    uint32_t rows_per_wg_ = 4u;
    size_t expert_stride_ = 0u;
    uint32_t pool_slots_ = 0u;
    uint32_t clock_hand_ = 0u;
    uint32_t batch_stamp_ = 0u;
    std::vector<uint32_t> slot_keys_;
    std::vector<uint8_t> slot_freq_;
    std::vector<uint32_t> slot_stamp_;
    std::unordered_map<uint32_t, uint32_t> key_to_slot_;
    std::unordered_map<uint32_t, uint8_t> seen_hits_;
    std::vector<float> x_rot_scratch_;
    std::mutex mu_;
};

} // namespace

std::unique_ptr<Ds41MoeBackend> create_ds41_vk_moe_backend(
    const std::string& shader_dir,
    int device_ord,
    uint32_t max_vram_mb,
    std::string* err) {
    auto b = std::make_unique<Ds41VulkanMoeBackend>();
    if (!b->init(shader_dir, device_ord, max_vram_mb, err)) {
        return nullptr;
    }
    return b;
}

} // namespace strix::ds41
