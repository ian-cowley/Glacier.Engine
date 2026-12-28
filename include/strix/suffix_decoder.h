#pragma once

#include "strix/speculative_drafter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace strix {

// ============================================================================
// MoE Safety Guard for SuffixDecoding (arXiv:2411.04975)
// Wide sparse MoE models (e.g., NemoChonk-95B E=512 k=10, Qwen4-35B-A3B E=256 k=8)
// suffer an expert-union memory cliff when verifying branching draft trees with
// N > 4 (0.54x decode speed at N=16 on NemoChonk-95B). Dense models (n_experts<=1)
// get the full N=16 branching tree (+62.6% Tok/V on cross-session repo code).
// ============================================================================
struct SuffixMoeGuardDecision {
    int32_t     effective_max_nodes = 0;
    bool        capped              = false;
    bool        disabled            = false;
    const char* reason              = "disabled";
};

inline SuffixMoeGuardDecision effective_suffix_max_nodes(int32_t requested_max_nodes,
                                                         int32_t n_experts,
                                                         int32_t top_k = 1,
                                                         bool    disable_on_wide_moe = false) noexcept {
    SuffixMoeGuardDecision d{};
    if (requested_max_nodes <= 1) {
        d.disabled = true;
        d.reason   = "disabled";
        return d;
    }

    const int32_t req = std::clamp<int32_t>(requested_max_nodes, 2, DraftTree::kMaxNodes);

    // Wide sparse MoE (e.g., Gemma4-26B E=128, Qwen4-35B E=256, NemoChonk-95B E=512):
    // Strictly cap N <= 4 (or disable if explicitly requested) to avoid the expert-union cliff.
    if (n_experts >= 128) {
        if (disable_on_wide_moe) {
            d.effective_max_nodes = 0;
            d.disabled            = true;
            d.capped              = true;
            d.reason              = "wide_sparse_moe_disabled";
            return d;
        }
        d.effective_max_nodes = std::min<int32_t>(req, 4);
        d.capped              = (req > 4);
        d.reason              = (n_experts >= 512 || (n_experts >= 256 && top_k >= 8))
                                    ? "wide_sparse_moe_cap_4"
                                    : "sparse_moe_cap_4";
        return d;
    }

    // Medium MoE (2..127 experts): cap conservatively at 8.
    if (n_experts > 1) {
        d.effective_max_nodes = std::min<int32_t>(req, 8);
        d.capped              = (req > 8);
        d.reason              = "medium_moe_cap_8";
        return d;
    }

    // Dense model (n_experts <= 1): full branching tree up to DraftTree::kMaxNodes (16).
    d.effective_max_nodes = req;
    d.capped              = false;
    d.reason              = "dense_full";
    return d;
}

// ============================================================================
// Bounded-Depth Online Suffix Trie (Glb + Loc) for SuffixDecoding
// Maintains exact empirical transition counts over sequences of token IDs.
// Negative token IDs act as hard document / turn boundaries (never bridged).
// ============================================================================
class SuffixTreeIndex {
public:
    struct Node {
        int32_t count    = 0;
        int32_t last_seq = -1;
        std::vector<std::pair<int32_t, int32_t>> children; // (token_id, child_node_id)
    };

    explicit SuffixTreeIndex(int32_t max_depth = 16, size_t max_nodes_budget = 2000000);

    void clear();
    void append_token(int32_t tok, int32_t seq_id = 0);
    void append_sequence(const int32_t* tokens, int32_t count, int32_t seq_id = 0);
    void append_boundary();

    // Find the longest matching suffix ending at `pattern[pat_len - 1]` (length in [min_match_len .. max_depth-1]).
    int32_t find_longest_match_node(const int32_t* pattern,
                                    int32_t pat_len,
                                    int32_t min_match_len,
                                    int32_t* out_match_len = nullptr) const;

    const Node& node(int32_t id) const noexcept { return nodes_[static_cast<size_t>(id)]; }
    int32_t     find_child(int32_t nid, int32_t tok) const noexcept;
    size_t      num_nodes() const noexcept { return nodes_.size(); }
    size_t      history_size() const noexcept { return history_.size(); }
    size_t      memory_bytes() const noexcept;
    int32_t     max_depth() const noexcept { return max_depth_; }
    bool        at_node_budget() const noexcept { return nodes_.size() >= max_nodes_budget_; }

private:
    int32_t              max_depth_        = 16;
    size_t               max_nodes_budget_ = 2000000;
    std::vector<Node>    nodes_;
    std::vector<int32_t> history_;
};

// ============================================================================
// SuffixDecoderDrafter (ISpeculativeDrafter implementation)
// Builds probabilistic multi-branch DraftTree (up to max_nodes_ <= kMaxNodes)
// combining an online local request suffix tree with an optional read-only
// cross-session global corpus suffix tree (arXiv:2411.04975 Algo 2).
// ============================================================================
class SuffixDecoderDrafter : public ISpeculativeDrafter {
public:
    explicit SuffixDecoderDrafter(const SuffixTreeIndex* global_corpus = nullptr,
                                  int32_t max_depth = 16,
                                  size_t local_node_budget = 262144);
    ~SuffixDecoderDrafter() override = default;

    const char* name() const noexcept override { return "suffix_decoding"; }
    bool supports_tree() const noexcept override { return true; }
    void reset() override;

    void set_config(int32_t max_nodes,
                    int32_t min_match_len = 2,
                    float   min_prob      = 0.03f,
                    int32_t max_tree_depth = 12);
    void set_global_corpus(const SuffixTreeIndex* global_corpus) noexcept { global_ = global_corpus; }
    void set_boundary_predicate(std::function<bool(int32_t)> is_boundary);

    void reset_context(const int32_t* tokens, int32_t count);
    void push_token(int32_t tok);
    void push_tokens(const int32_t* tokens, int32_t count);
    size_t context_size() const noexcept { return context_.size(); }
    int32_t max_nodes_cap() const noexcept { return max_nodes_; }
    int32_t min_match_len() const noexcept { return min_match_len_; }
    size_t local_memory_bytes() const noexcept { return local_.memory_bytes(); }

    // Last draft telemetry
    int32_t last_match_len() const noexcept { return last_match_len_; }
    bool    last_used_global() const noexcept { return last_used_global_; }

    void record_tap(void* /*cmd_buf*/, uint64_t /*hidden_bda*/, int32_t /*layer_idx*/, uint32_t /*batch*/) override {}
    void inject_context(void* /*cmd_buf*/, uint32_t /*start_pos*/, uint32_t /*n_tokens*/) override {}

    bool draft_tree(void* cmd_buf,
                    const SpeculativeTargetView& view,
                    int32_t anchor_tok,
                    int32_t start_pos,
                    int32_t max_nodes,
                    DraftTree* out_tree) override;

    void commit_accepted(void* cmd_buf, int32_t accepted_len, const int32_t* path_indices) override;
    void rollback_state(uint32_t new_pos) override;

private:
    bool is_boundary_token(int32_t tok) const;

    const SuffixTreeIndex*       global_        = nullptr;
    SuffixTreeIndex              local_;
    std::vector<int32_t>         context_;
    std::function<bool(int32_t)> is_boundary_;
    int32_t                      max_nodes_      = DraftTree::kMaxNodes;
    int32_t                      min_match_len_  = 2;
    float                        min_prob_       = 0.03f;
    int32_t                      max_tree_depth_ = 12;
    int32_t                      last_match_len_ = 0;
    bool                         last_used_global_ = false;
    DraftTree                    last_tree_{};
    bool                         has_last_tree_  = false;
};

} // namespace strix
