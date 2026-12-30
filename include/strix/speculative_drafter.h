#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace strix {

class Qwen4Runner;
class GrammarConstraint;

// ============================================================================
// Target-Agnostic View for Speculative Drafters (DFlash2, MTP, PromptLookup)
// Decouples drafters from model-specific weight/scratch structs (Qwen4,
// Nemochonk, Gemma4) while supporting both GPU BDA and host-mmap targets.
// ============================================================================
struct SpeculativeTargetView {
    uint64_t       embed_bda             = 0;        // GPU BDA of token embeddings (0 if host-only)
    uint64_t       lm_head_bda           = 0;        // GPU BDA of target lm_head / output weights
    uint64_t       logits_bda            = 0;        // GPU BDA of scratch logits buffer ([kMaxNodes, vocab_size])
    uint64_t       argmax_bda            = 0;        // GPU BDA of argmax scratch buffer
    const uint8_t* tok_embd_host_ptr     = nullptr;  // Host mmap ptr when embed_bda == 0 (or for CPU lookup)
    int32_t        tok_embd_type         = 0;        // GgmlType tensor type of tok_embd
    int32_t        lm_head_type          = 0;        // GgmlType tensor type of lm_head
    int32_t        d_model               = 0;
    int32_t        vocab_size            = 0;
    int32_t        n_layers              = 0;
    int32_t        shortlist_lm_head     = 0;        // 0 = full lm_head, 1 = 16K/shortlist
    int32_t        tap_layer_slots[8]    = {-1, -1, -1, -1, -1, -1, -1, -1}; // model-agnostic layer tap indices
    void*          shortlist_lm_head_ptr = nullptr;  // optional ShortlistLmHead* (or equivalent)
    size_t         logits_bytes          = 0;        // optional byte size of logits_bda buffer (0 = unchecked)

    bool has_host_embeddings() const noexcept { return tok_embd_host_ptr != nullptr && d_model > 0; }
    bool has_gpu_lm_head() const noexcept { return lm_head_bda != 0 && d_model > 0 && vocab_size > 0; }
};

// ============================================================================
// Unified Speculative Draft Tree (kMaxNodes = 16)
// Node 0 is always the anchor/root token (`parent_idx[0] == -1`).
// Topological order invariant: `0 <= parent_idx[i] < i` for all i in [1..num_nodes-1].
// `ancestor_mask[i]` has bit j == 1 iff node j is an ancestor of i (including j == i).
// ============================================================================
struct DraftTree {
    static constexpr int32_t kMaxNodes = 16;

    int32_t  num_nodes                = 0;
    int32_t  token_ids[kMaxNodes]     = {};
    int32_t  parent_idx[kMaxNodes]    = {};
    int32_t  depth[kMaxNodes]         = {};
    uint32_t ancestor_mask[kMaxNodes] = {};
    float    draft_probs[kMaxNodes]   = {};
    uint64_t grammar_states[kMaxNodes] = {
        UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX,
        UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX,
        UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX,
        UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX
    };
    bool     has_grammar_states       = false;

    inline uint64_t grammar_state_for_node(int32_t node_idx) const noexcept {
        if (!has_grammar_states || node_idx < 0 || node_idx >= num_nodes) return UINT64_MAX;
        return grammar_states[node_idx];
    }

    // Validates topological order (no cycles, no out-of-order parents, num_nodes in [1..kMaxNodes])
    // and computes depth[i] and ancestor_mask[i]. Returns false and clears masks on invalid topology.
    inline bool rebuild_masks() noexcept {
        if (num_nodes <= 0 || num_nodes > kMaxNodes || parent_idx[0] != -1) {
            for (int32_t i = 0; i < kMaxNodes; ++i) {
                depth[i]         = 0;
                ancestor_mask[i] = 0u;
            }
            return false;
        }
        depth[0]         = 0;
        ancestor_mask[0] = 1u;
        for (int32_t i = 1; i < num_nodes; ++i) {
            const int32_t p = parent_idx[i];
            if (p < 0 || p >= i) {
                for (int32_t k = 0; k < kMaxNodes; ++k) {
                    depth[k]         = 0;
                    ancestor_mask[k] = 0u;
                }
                return false;
            }
            depth[i]         = depth[p] + 1;
            ancestor_mask[i] = ancestor_mask[p] | (1u << static_cast<uint32_t>(i));
        }
        for (int32_t i = num_nodes; i < kMaxNodes; ++i) {
            depth[i]         = 0;
            ancestor_mask[i] = 0u;
        }
        return true;
    }

    inline bool is_valid() const noexcept {
        if (num_nodes <= 0 || num_nodes > kMaxNodes) return false;
        if (parent_idx[0] != -1 || depth[0] != 0 || ancestor_mask[0] != 1u) return false;
        for (int32_t i = 1; i < num_nodes; ++i) {
            const int32_t p = parent_idx[i];
            if (p < 0 || p >= i) return false;
            if (depth[i] != depth[p] + 1) return false;
            if (ancestor_mask[i] != (ancestor_mask[p] | (1u << static_cast<uint32_t>(i)))) return false;
        }
        return true;
    }

    inline void fill_node_positions(int32_t start_pos, int32_t* out_positions) const noexcept {
        if (!out_positions) return;
        const int32_t n = std::clamp<int32_t>(num_nodes, 0, kMaxNodes);
        for (int32_t i = 0; i < n; ++i) {
            out_positions[i] = start_pos + depth[i];
        }
    }
};

// ============================================================================
// Tree Verification Path Extraction Helpers
// ============================================================================
struct TreeVerifyPathResult {
    int32_t  path_indices[DraftTree::kMaxNodes]    = {};
    int32_t  path_len                              = 0;
    int32_t  emitted_tokens[DraftTree::kMaxNodes]  = {};
    int32_t  emitted_len                           = 0;
    int32_t  accepted_draft_count                  = 0;
    uint64_t accepted_grammar_state                = UINT64_MAX;
};

// Given a verified DraftTree and the target model's selected token for each node
// (`target_tokens_per_node[0..tree.num_nodes-1]`), walks from root node 0 along
// matching child branches to extract the longest accepted path and emitted tokens
// (including the mismatch or bonus leaf token).
inline TreeVerifyPathResult find_longest_accepted_path(
    const DraftTree& tree,
    const int32_t* target_tokens_per_node,
    int32_t max_emit = DraftTree::kMaxNodes,
    const std::function<bool(int32_t)>& is_stop = {}) {
    TreeVerifyPathResult res{};
    if (!target_tokens_per_node || max_emit <= 0 || !tree.is_valid()) {
        return res;
    }
    const int32_t emit_cap = std::min<int32_t>(max_emit, DraftTree::kMaxNodes);

    int32_t cur = 0;
    while (res.emitted_len < emit_cap) {
        const int32_t target_tok = target_tokens_per_node[cur];
        res.path_indices[res.path_len++]       = cur;
        res.emitted_tokens[res.emitted_len++]  = target_tok;

        if ((is_stop && is_stop(target_tok)) || res.emitted_len >= emit_cap) {
            break;
        }

        int32_t next_node = -1;
        for (int32_t c = cur + 1; c < tree.num_nodes; ++c) {
            if (tree.parent_idx[c] == cur && tree.token_ids[c] == target_tok) {
                next_node = c;
                break;
            }
        }
        if (next_node < 0) {
            break;
        }
        ++res.accepted_draft_count;
        cur = next_node;
    }
    if (tree.has_grammar_states && res.path_len > 0) {
        res.accepted_grammar_state = tree.grammar_states[res.path_indices[res.path_len - 1]];
    }
    return res;
}

inline int32_t extract_accepted_path(
    const DraftTree& tree,
    const int32_t* target_tokens_per_node,
    int32_t* out_path_indices,
    int32_t* out_emitted_tokens,
    int32_t max_emit = DraftTree::kMaxNodes,
    const std::function<bool(int32_t)>& is_stop = {}) {
    const TreeVerifyPathResult res = find_longest_accepted_path(
        tree, target_tokens_per_node, max_emit, is_stop);
    if (out_path_indices) {
        for (int32_t i = 0; i < res.path_len; ++i) {
            out_path_indices[i] = res.path_indices[i];
        }
    }
    if (out_emitted_tokens) {
        for (int32_t i = 0; i < res.emitted_len; ++i) {
            out_emitted_tokens[i] = res.emitted_tokens[i];
        }
    }
    return res.path_len;
}

// ============================================================================
// Cost-Aware Diffusion Draft Tree Budget Selection (CaDDTree, arXiv:2606.01813)
// Given a best-first heap DraftTree whose nodes [0..num_nodes-1] are ordered by
// non-increasing cumulative path probability `path_probs[i] = P(path to node i)`,
// selects the exact throughput-maximizing nested prefix size:
//   N* = argmax_{N in [min_nodes..max_nodes]} (1 + sum_{i=1..N-1} path_probs[i]^alpha) / round_cost_ms[N]
// ============================================================================
inline int32_t select_caddtree_budget(const float* path_probs,
                                      int32_t num_nodes,
                                      const double* round_cost_ms,
                                      int32_t min_nodes = 1,
                                      int32_t max_nodes = DraftTree::kMaxNodes,
                                      float alpha = 1.40f) noexcept {
    if (!path_probs || !round_cost_ms || num_nodes <= 1) return 1;
    const int32_t n_hi = std::clamp<int32_t>(std::min<int32_t>(num_nodes, max_nodes), 1, DraftTree::kMaxNodes);
    const int32_t n_lo = std::clamp<int32_t>(min_nodes, 1, n_hi);
    const double  a    = std::clamp<double>(static_cast<double>(alpha), 0.25, 4.0);

    double best_tps = -1.0;
    int32_t best_n  = n_lo;
    double cum_e    = 1.0;
    for (int32_t n = 1; n <= n_hi; ++n) {
        if (n >= 2) {
            const double p = std::clamp<double>(static_cast<double>(path_probs[n - 1]), 0.0, 1.0);
            cum_e += (a == 1.0) ? p : ((p > 1e-12) ? std::pow(p, a) : 0.0);
        }
        if (n >= n_lo && round_cost_ms[n] > 1e-6) {
            const double tps = cum_e / round_cost_ms[n];
            if (tps > best_tps) {
                best_tps = tps;
                best_n   = n;
            }
        }
    }
    return best_n;
}

// ============================================================================
// Abstract Model-Agnostic Speculative Drafter Interface (5 Core Hooks)
// ============================================================================
class ISpeculativeDrafter {
public:
    virtual ~ISpeculativeDrafter() = default;

    virtual const char* name() const noexcept = 0;
    virtual bool supports_tree() const noexcept = 0;
    virtual void reset() = 0;

    // 1. Record hidden-state tap from target layer `layer_idx` (no-op for CPU-only/stateless drafters).
    virtual void record_tap(void* cmd_buf, uint64_t hidden_bda, int32_t layer_idx, uint32_t batch) {}

    // 2. Inject target context tokens [start_pos .. start_pos + n_tokens - 1] into drafter state.
    virtual void inject_context(void* cmd_buf, uint32_t start_pos, uint32_t n_tokens) {}

    // 3. Produce a DraftTree (up to min(max_nodes, DraftTree::kMaxNodes) nodes) rooted at `anchor_tok`.
    virtual bool draft_tree(void* cmd_buf,
                            const SpeculativeTargetView& view,
                            int32_t anchor_tok,
                            int32_t start_pos,
                            int32_t max_nodes,
                            DraftTree* out_tree) = 0;

    // 4. Commit accepted branch indices [0..accepted_len-1] from the last draft_tree().
    virtual void commit_accepted(void* cmd_buf, int32_t accepted_len, const int32_t* path_indices) {}

    // 5. Roll back drafter state to sequence position `new_pos`.
    virtual void rollback_state(uint32_t new_pos) {}

    // Optional post-verify telemetry / adaptive-depth feedback hook.
    virtual void on_verify_result(const int32_t* accepted_path, int32_t accepted_len, int32_t drafted_depth) {}

    // Pillar 25: Optional speculative-safe CoW grammar constraint binding.
    virtual void set_grammar(GrammarConstraint* grammar, uint64_t state) noexcept {
        grammar_       = grammar;
        grammar_state_ = state;
    }
    virtual void commit_grammar_state(uint64_t new_state) noexcept {
        grammar_state_ = new_state;
    }
    GrammarConstraint* grammar() const noexcept { return grammar_; }
    uint64_t grammar_state() const noexcept { return grammar_state_; }

protected:
    GrammarConstraint* grammar_       = nullptr;
    uint64_t           grammar_state_ = UINT64_MAX;
};

// ============================================================================
// Prompt-Lookup N-Gram Drafter (CPU-only, supports linear & Top-K branch trees)
// ============================================================================
class PromptLookupDrafter : public ISpeculativeDrafter {
public:
    static constexpr uint32_t kHashBits = 16;
    static constexpr uint32_t kHashSize = 1u << kHashBits;
    static constexpr uint32_t kHashMask = kHashSize - 1u;
    static constexpr int32_t  kMaxChain = 32;

    PromptLookupDrafter();
    ~PromptLookupDrafter() override = default;

    const char* name() const noexcept override { return "prompt_lookup"; }
    bool supports_tree() const noexcept override { return true; }
    void reset() override;

    void set_config(int32_t min_draft,
                    int32_t max_draft,
                    bool allow_3gram = false,
                    int32_t max_branches = 3);
    void set_boundary_predicate(std::function<bool(int32_t)> is_boundary);

    void reset_context(const int32_t* tokens, int32_t count);
    void push_token(int32_t tok);
    void push_tokens(const int32_t* tokens, int32_t count);
    size_t context_size() const noexcept { return tokens_.size(); }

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
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        return static_cast<uint32_t>(h ^ (h >> 16));
    }

    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = hash3(a, b, c);
        h = (h * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0xD6E8FEB86659FD93ULL);
        h ^= h >> 27;
        return static_cast<uint32_t>(h ^ (h >> 16));
    }

    bool is_boundary_token(int32_t tok) const;
    void rebuild_hash_chains_from(size_t start_idx);

    std::vector<int32_t>         tokens_;
    std::vector<int32_t>         head4_;
    std::vector<int32_t>         prev4_;
    std::vector<int32_t>         head3_;
    std::vector<int32_t>         prev3_;
    int32_t                      min_draft_    = 2;
    int32_t                      max_draft_    = 15;
    bool                         allow_3gram_  = false;
    int32_t                      max_branches_ = 3;
    std::function<bool(int32_t)> is_boundary_;
    DraftTree                    last_tree_{};
    bool                         has_last_tree_ = false;
};

// ============================================================================
// MTP Speculator Adapter (ISpeculativeDrafter over runner->mtp_draft_step)
// Implemented in src/mtp_speculator.cpp
// ============================================================================
class MtpDrafterAdapter : public ISpeculativeDrafter {
public:
    explicit MtpDrafterAdapter(Qwen4Runner* runner = nullptr) : runner_(runner) {}
    ~MtpDrafterAdapter() override = default;

    void set_runner(Qwen4Runner* runner) noexcept { runner_ = runner; }
    Qwen4Runner* runner() const noexcept { return runner_; }

    void set_branch_width(int32_t width) noexcept { branch_width_ = std::clamp<int32_t>(width, 1, 2); }
    int32_t branch_width() const noexcept { return branch_width_; }

    const char* name() const noexcept override { return "mtp"; }
    bool supports_tree() const noexcept override { return true; }
    void reset() override;

    bool draft_tree(void* cmd_buf,
                    const SpeculativeTargetView& view,
                    int32_t anchor_tok,
                    int32_t start_pos,
                    int32_t max_nodes,
                    DraftTree* out_tree) override;

    void commit_accepted(void* cmd_buf, int32_t accepted_len, const int32_t* path_indices) override;
    void rollback_state(uint32_t new_pos) override;

private:
    Qwen4Runner* runner_       = nullptr;
    int32_t      branch_width_ = 2;
    int32_t      last_pos_     = 0;
};

} // namespace strix
