#include "strix/suffix_decoder.h"

#include <algorithm>
#include <queue>

namespace strix {

// ============================================================================
// SuffixTreeIndex
// ============================================================================

SuffixTreeIndex::SuffixTreeIndex(int32_t max_depth, size_t max_nodes_budget)
    : max_depth_(std::clamp<int32_t>(max_depth, 2, 32)),
      max_nodes_budget_(std::max<size_t>(64, max_nodes_budget)) {
    nodes_.reserve(std::min<size_t>(max_nodes_budget_, 16384));
    nodes_.emplace_back(); // root = 0
}

void SuffixTreeIndex::clear() {
    nodes_.clear();
    nodes_.emplace_back();
    history_.clear();
}

int32_t SuffixTreeIndex::find_child(int32_t nid, int32_t tok) const noexcept {
    const auto& ch = nodes_[static_cast<size_t>(nid)].children;
    for (const auto& kv : ch) {
        if (kv.first == tok) {
            return kv.second;
        }
    }
    return -1;
}

void SuffixTreeIndex::append_boundary() {
    history_.push_back(-1);
}

void SuffixTreeIndex::append_token(int32_t tok, int32_t seq_id) {
    if (tok < 0) {
        history_.push_back(-1);
        return;
    }
    history_.push_back(tok);
    const int32_t n         = static_cast<int32_t>(history_.size());
    const int32_t start_min = std::max<int32_t>(0, n - max_depth_);

    for (int32_t s = n - 1; s >= start_min; --s) {
        if (history_[static_cast<size_t>(s)] < 0) {
            break;
        }
        int32_t cur = 0;
        nodes_[0].count += 1;
        bool stopped_budget = false;
        for (int32_t i = s; i < n; ++i) {
            const int32_t t   = history_[static_cast<size_t>(i)];
            int32_t       nxt = find_child(cur, t);
            if (nxt < 0) {
                if (nodes_.size() >= max_nodes_budget_) {
                    stopped_budget = true;
                    break;
                }
                nxt = static_cast<int32_t>(nodes_.size());
                nodes_.emplace_back();
                nodes_[static_cast<size_t>(cur)].children.emplace_back(t, nxt);
            }
            cur = nxt;
        }
        if (!stopped_budget) {
            nodes_[static_cast<size_t>(cur)].count    += 1;
            nodes_[static_cast<size_t>(cur)].last_seq  = seq_id;
        }
    }
}

void SuffixTreeIndex::append_sequence(const int32_t* tokens, int32_t count, int32_t seq_id) {
    if (!tokens || count <= 0) return;
    history_.reserve(history_.size() + static_cast<size_t>(count));
    for (int32_t i = 0; i < count; ++i) {
        append_token(tokens[i], seq_id);
    }
}

int32_t SuffixTreeIndex::find_longest_match_node(const int32_t* pattern,
                                                 int32_t pat_len,
                                                 int32_t min_match_len,
                                                 int32_t* out_match_len) const {
    if (out_match_len) *out_match_len = 0;
    if (!pattern || pat_len < min_match_len || min_match_len < 1) {
        return -1;
    }

    const int32_t max_l = std::min<int32_t>(pat_len, max_depth_ - 1);
    for (int32_t L = max_l; L >= min_match_len; --L) {
        int32_t cur = 0;
        bool    ok  = true;
        for (int32_t i = pat_len - L; i < pat_len; ++i) {
            if (pattern[i] < 0) {
                ok = false;
                break;
            }
            const int32_t nxt = find_child(cur, pattern[i]);
            if (nxt < 0) {
                ok = false;
                break;
            }
            cur = nxt;
        }
        if (ok && !nodes_[static_cast<size_t>(cur)].children.empty() &&
            nodes_[static_cast<size_t>(cur)].count >= 1) {
            if (out_match_len) *out_match_len = L;
            return cur;
        }
    }
    return -1;
}

size_t SuffixTreeIndex::memory_bytes() const noexcept {
    size_t bytes = nodes_.capacity() * sizeof(Node);
    for (const auto& nd : nodes_) {
        bytes += nd.children.capacity() * sizeof(std::pair<int32_t, int32_t>);
    }
    bytes += history_.capacity() * sizeof(int32_t);
    return bytes;
}

// ============================================================================
// SuffixDecoderDrafter
// ============================================================================

SuffixDecoderDrafter::SuffixDecoderDrafter(const SuffixTreeIndex* global_corpus,
                                           int32_t max_depth,
                                           size_t local_node_budget)
    : global_(global_corpus), local_(max_depth, local_node_budget) {}

void SuffixDecoderDrafter::reset() {
    local_.clear();
    context_.clear();
    last_match_len_   = 0;
    last_used_global_ = false;
    last_tree_        = {};
    has_last_tree_    = false;
}

void SuffixDecoderDrafter::set_config(int32_t max_nodes,
                                      int32_t min_match_len,
                                      float   min_prob,
                                      int32_t max_tree_depth) {
    max_nodes_      = std::clamp<int32_t>(max_nodes, 2, DraftTree::kMaxNodes);
    min_match_len_  = std::clamp<int32_t>(min_match_len, 1, 8);
    min_prob_       = std::clamp(min_prob, 0.0f, 1.0f);
    max_tree_depth_ = std::clamp<int32_t>(max_tree_depth, 1, DraftTree::kMaxNodes - 1);
}

void SuffixDecoderDrafter::set_boundary_predicate(std::function<bool(int32_t)> is_boundary) {
    is_boundary_ = std::move(is_boundary);
}

bool SuffixDecoderDrafter::is_boundary_token(int32_t tok) const {
    if (tok < 0) return true;
    return is_boundary_ ? is_boundary_(tok) : false;
}

void SuffixDecoderDrafter::reset_context(const int32_t* tokens, int32_t count) {
    reset();
    if (!tokens || count <= 0) return;
    context_.reserve(static_cast<size_t>(count) + 2048);
    push_tokens(tokens, count);
}

void SuffixDecoderDrafter::push_token(int32_t tok) {
    context_.push_back(tok);
    if (is_boundary_token(tok)) {
        local_.append_boundary();
    } else {
        local_.append_token(tok, 1);
    }
}

void SuffixDecoderDrafter::push_tokens(const int32_t* tokens, int32_t count) {
    if (!tokens || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        push_token(tokens[i]);
    }
}

bool SuffixDecoderDrafter::draft_tree(void* /*cmd_buf*/,
                                      const SpeculativeTargetView& /*view*/,
                                      int32_t anchor_tok,
                                      int32_t /*start_pos*/,
                                      int32_t max_nodes,
                                      DraftTree* out_tree) {
    if (!out_tree) return false;

    const int32_t cap_nodes = std::clamp<int32_t>(
        std::min<int32_t>(max_nodes, max_nodes_), 1, DraftTree::kMaxNodes);

    out_tree->num_nodes      = 1;
    out_tree->token_ids[0]   = anchor_tok;
    out_tree->parent_idx[0]  = -1;
    out_tree->draft_probs[0] = 1.0f;
    out_tree->rebuild_masks();
    has_last_tree_    = false;
    last_match_len_   = 0;
    last_used_global_ = false;

    if (cap_nodes <= 1 || anchor_tok < 0 || is_boundary_token(anchor_tok)) {
        return false;
    }

    // Build contiguous suffix query ending with `anchor_tok` without mutating state.
    const bool anchor_is_tail = (!context_.empty() && context_.back() == anchor_tok);
    int32_t    pat_buf[16]{};
    int32_t    pat_len = 0;
    const int32_t max_pat = std::min<int32_t>(14, local_.max_depth() - 1);
    if (anchor_is_tail) {
        const int32_t take = std::min<int32_t>(max_pat, static_cast<int32_t>(context_.size()));
        const size_t  start = context_.size() - static_cast<size_t>(take);
        for (int32_t i = 0; i < take; ++i) {
            pat_buf[i] = context_[start + static_cast<size_t>(i)];
        }
        pat_len = take;
    } else {
        const int32_t take_ctx = std::min<int32_t>(max_pat - 1, static_cast<int32_t>(context_.size()));
        const size_t  start = context_.size() - static_cast<size_t>(take_ctx);
        for (int32_t i = 0; i < take_ctx; ++i) {
            pat_buf[i] = context_[start + static_cast<size_t>(i)];
        }
        pat_buf[take_ctx] = anchor_tok;
        pat_len = take_ctx + 1;
    }

    if (pat_len < min_match_len_) {
        return false;
    }

    int32_t loc_len  = 0;
    int32_t glb_len  = 0;
    int32_t loc_node = local_.find_longest_match_node(pat_buf, pat_len, min_match_len_, &loc_len);
    int32_t glb_node = global_ ? global_->find_longest_match_node(pat_buf, pat_len, min_match_len_, &glb_len) : -1;

    if (loc_node < 0 && glb_node < 0) {
        return false;
    }

    const bool             use_global = (glb_node >= 0 && glb_len > loc_len);
    const SuffixTreeIndex* primary    = use_global ? global_ : &local_;
    const int32_t          root_match = use_global ? glb_node : loc_node;
    const int32_t          match_len  = use_global ? glb_len : loc_len;

    last_match_len_   = match_len;
    last_used_global_ = use_global;

    struct Cand {
        float   score;
        int32_t parent_slot;
        int32_t tok;
        int32_t tree_node;
        bool    is_global;
        int32_t depth;

        bool operator<(const Cand& o) const noexcept {
            if (score != o.score) return score < o.score;
            if (depth != o.depth) return depth > o.depth; // prefer shallower on exact tie
            return tok > o.tok;                           // deterministic tie-break
        }
    };

    std::priority_queue<Cand> pq;
    auto enqueue_children = [&](const SuffixTreeIndex* tree,
                                int32_t tnode,
                                bool is_glb,
                                int32_t parent_slot,
                                float parent_prob,
                                int32_t depth) {
        if (!tree || depth >= max_tree_depth_) return;
        const auto& nd = tree->node(tnode);
        if (nd.children.empty()) return;

        float total = 0.0f;
        for (const auto& kv : nd.children) {
            if (kv.first < 0 || is_boundary_token(kv.first)) continue;
            total += static_cast<float>(tree->node(kv.second).count);
        }
        if (total <= 0.0f) return;

        int32_t valid_children = 0;
        for (const auto& kv : nd.children) {
            if (kv.first >= 0 && !is_boundary_token(kv.first)) ++valid_children;
        }

        for (const auto& kv : nd.children) {
            if (kv.first < 0 || is_boundary_token(kv.first)) continue;
            const int32_t c_cnt = tree->node(kv.second).count;
            const float   p     = parent_prob * (static_cast<float>(c_cnt) / total);
            if (p >= min_prob_ || valid_children == 1) {
                pq.push(Cand{p, parent_slot, kv.first, kv.second, is_glb, depth + 1});
            }
        }
    };

    enqueue_children(primary, root_match, use_global, 0, 1.0f, 0);
    // When both local and global match at similar lengths, seed secondary global branches for diversity.
    if (!use_global && glb_node >= 0 && glb_len >= std::max<int32_t>(min_match_len_, loc_len - 1)) {
        enqueue_children(global_, glb_node, true, 0, 0.85f, 0);
    }

    while (!pq.empty() && out_tree->num_nodes < cap_nodes) {
        const Cand c = pq.top();
        pq.pop();

        // Prevent duplicate (parent_slot, tok) edges in the output DraftTree.
        bool dup = false;
        for (int32_t i = 1; i < out_tree->num_nodes; ++i) {
            if (out_tree->parent_idx[i] == c.parent_slot && out_tree->token_ids[i] == c.tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const int32_t slot = out_tree->num_nodes++;
        out_tree->token_ids[slot]   = c.tok;
        out_tree->parent_idx[slot]  = c.parent_slot;
        out_tree->draft_probs[slot] = c.score;

        const SuffixTreeIndex* tr = c.is_global ? global_ : &local_;
        enqueue_children(tr, c.tree_node, c.is_global, slot, c.score, c.depth);
    }

    if (!out_tree->rebuild_masks()) {
        out_tree->num_nodes = 1;
        out_tree->rebuild_masks();
        return false;
    }

    last_tree_     = *out_tree;
    has_last_tree_ = (out_tree->num_nodes > 1);
    return has_last_tree_;
}

void SuffixDecoderDrafter::commit_accepted(void* /*cmd_buf*/,
                                           int32_t accepted_len,
                                           const int32_t* path_indices) {
    if (!has_last_tree_ || accepted_len <= 0 || !path_indices) {
        has_last_tree_ = false;
        return;
    }
    const int32_t n = std::min<int32_t>(accepted_len, last_tree_.num_nodes);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t node = path_indices[i];
        if (node < 0 || node >= last_tree_.num_nodes) continue;
        const int32_t tok = last_tree_.token_ids[node];
        if (i == 0 && !context_.empty() && context_.back() == tok) {
            continue;
        }
        push_token(tok);
    }
    has_last_tree_ = false;
}

void SuffixDecoderDrafter::rollback_state(uint32_t new_pos) {
    if (static_cast<size_t>(new_pos) < context_.size()) {
        const size_t keep = static_cast<size_t>(new_pos);
        std::vector<int32_t> saved(context_.begin(), context_.begin() + static_cast<ptrdiff_t>(keep));
        reset_context(saved.data(), static_cast<int32_t>(saved.size()));
    }
    has_last_tree_ = false;
}

} // namespace strix
