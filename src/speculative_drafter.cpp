#include "strix/speculative_drafter.h"
#include "strix/grammar.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace strix {

PromptLookupDrafter::PromptLookupDrafter()
    : head4_(kHashSize, -1), head3_(kHashSize, -1) {}

void PromptLookupDrafter::reset() {
    tokens_.clear();
    prev4_.clear();
    prev3_.clear();
    std::fill(head4_.begin(), head4_.end(), -1);
    std::fill(head3_.begin(), head3_.end(), -1);
    last_tree_     = {};
    has_last_tree_ = false;
}

void PromptLookupDrafter::set_config(int32_t min_draft,
                                     int32_t max_draft,
                                     bool allow_3gram,
                                     int32_t max_branches) {
    min_draft_    = std::max<int32_t>(1, min_draft);
    max_draft_    = std::clamp<int32_t>(max_draft, min_draft_, DraftTree::kMaxNodes - 1);
    allow_3gram_  = allow_3gram;
    max_branches_ = std::clamp<int32_t>(max_branches, 1, 8);
}

void PromptLookupDrafter::set_boundary_predicate(std::function<bool(int32_t)> is_boundary) {
    is_boundary_ = std::move(is_boundary);
}

bool PromptLookupDrafter::is_boundary_token(int32_t tok) const {
    if (tok < 0) return true;
    return is_boundary_ ? is_boundary_(tok) : false;
}

void PromptLookupDrafter::reset_context(const int32_t* tokens, int32_t count) {
    reset();
    if (!tokens || count <= 0) return;
    tokens_.reserve(static_cast<size_t>(count) + 512);
    prev4_.reserve(static_cast<size_t>(count) + 512);
    prev3_.reserve(static_cast<size_t>(count) + 512);
    push_tokens(tokens, count);
}

void PromptLookupDrafter::push_token(int32_t tok) {
    const int32_t idx = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);

    if (idx >= 2 && tokens_[idx - 2] >= 0 && tokens_[idx - 1] >= 0 && tok >= 0) {
        const uint32_t h3 = hash3(tokens_[idx - 2], tokens_[idx - 1], tok) & kHashMask;
        prev3_.push_back(head3_[h3]);
        head3_[h3] = idx;
    } else {
        prev3_.push_back(-1);
    }

    if (idx >= 3 && tokens_[idx - 3] >= 0 && tokens_[idx - 2] >= 0 && tokens_[idx - 1] >= 0 && tok >= 0) {
        const uint32_t h4 = hash4(tokens_[idx - 3], tokens_[idx - 2], tokens_[idx - 1], tok) & kHashMask;
        prev4_.push_back(head4_[h4]);
        head4_[h4] = idx;
    } else {
        prev4_.push_back(-1);
    }
}

void PromptLookupDrafter::push_tokens(const int32_t* tokens, int32_t count) {
    if (!tokens || count <= 0) return;
    for (int32_t i = 0; i < count; ++i) {
        push_token(tokens[i]);
    }
}

void PromptLookupDrafter::rebuild_hash_chains_from(size_t /*start_idx*/) {
    std::fill(head4_.begin(), head4_.end(), -1);
    std::fill(head3_.begin(), head3_.end(), -1);
    const int32_t n = static_cast<int32_t>(tokens_.size());
    prev4_.assign(static_cast<size_t>(n), -1);
    prev3_.assign(static_cast<size_t>(n), -1);
    for (int32_t idx = 0; idx < n; ++idx) {
        const int32_t tok = tokens_[idx];
        if (idx >= 2 && tokens_[idx - 2] >= 0 && tokens_[idx - 1] >= 0 && tok >= 0) {
            const uint32_t h3 = hash3(tokens_[idx - 2], tokens_[idx - 1], tok) & kHashMask;
            prev3_[idx] = head3_[h3];
            head3_[h3]  = idx;
        }
        if (idx >= 3 && tokens_[idx - 3] >= 0 && tokens_[idx - 2] >= 0 && tokens_[idx - 1] >= 0 && tok >= 0) {
            const uint32_t h4 = hash4(tokens_[idx - 3], tokens_[idx - 2], tokens_[idx - 1], tok) & kHashMask;
            prev4_[idx] = head4_[h4];
            head4_[h4]  = idx;
        }
    }
}

bool PromptLookupDrafter::draft_tree(void* /*cmd_buf*/,
                                     const SpeculativeTargetView& /*view*/,
                                     int32_t anchor_tok,
                                     int32_t /*start_pos*/,
                                     int32_t max_nodes,
                                     DraftTree* out_tree) {
    if (!out_tree) return false;

    const int32_t cap_nodes = std::clamp<int32_t>(max_nodes, 1, DraftTree::kMaxNodes);
    out_tree->num_nodes     = 1;
    out_tree->token_ids[0]  = anchor_tok;
    out_tree->parent_idx[0] = -1;
    out_tree->draft_probs[0]= 1.0f;
    const bool use_grammar  = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    out_tree->has_grammar_states = use_grammar;
    for (int32_t i = 0; i < DraftTree::kMaxNodes; ++i) {
        out_tree->grammar_states[i] = GrammarConstraint::kInvalidState;
    }
    if (use_grammar) {
        out_tree->grammar_states[0] = grammar_state_;
    }
    out_tree->rebuild_masks();
    has_last_tree_ = false;

    if (cap_nodes <= 1 || anchor_tok < 0 || is_boundary_token(anchor_tok)) {
        return false;
    }

    const int32_t N = static_cast<int32_t>(tokens_.size());
    const bool anchor_already_tail = (N > 0 && tokens_[N - 1] == anchor_tok);
    const int32_t tail_len = anchor_already_tail ? N : (N + 1);
    if (tail_len < 4) {
        return false;
    }

    auto tail_at = [&](int32_t offset_from_end) -> int32_t {
        if (anchor_already_tail) {
            const int32_t idx = N - 1 - offset_from_end;
            return (idx >= 0) ? tokens_[idx] : -1;
        }
        if (offset_from_end == 0) return anchor_tok;
        const int32_t idx = N - offset_from_end;
        return (idx >= 0) ? tokens_[idx] : -1;
    };

    const int32_t t0 = tail_at(0);
    const int32_t t1 = tail_at(1);
    const int32_t t2 = tail_at(2);
    const int32_t t3 = tail_at(3);
    if (t0 < 0 || t1 < 0 || t2 < 0) {
        return false;
    }

    const int32_t max_depth = std::min<int32_t>(max_draft_, cap_nodes - 1);
    if (max_depth < min_draft_) {
        return false;
    }

    struct MatchSpan {
        int32_t pos = -1;
        int32_t ext = 0;
        int32_t cnt = 0;
    };

    auto collect_matches = [&](const std::vector<int32_t>& head,
                               const std::vector<int32_t>& prev,
                               uint32_t h,
                               int32_t ngram) -> std::vector<MatchSpan> {
        std::vector<MatchSpan> spans;
        for (int32_t p = head[h], steps = 0; p >= ngram - 1 && steps < kMaxChain; p = prev[p], ++steps) {
            if (p >= N - 1) continue;
            if (anchor_already_tail && p == N - 1) continue;

            bool exact = true;
            for (int32_t j = 0; j < ngram; ++j) {
                const int32_t tv = tokens_[p - j];
                if (tv < 0 || tv != tail_at(j)) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            int32_t cnt = 0;
            while (cnt < max_depth && (p + 1 + cnt) < N) {
                const int32_t cand = tokens_[p + 1 + cnt];
                if (is_boundary_token(cand)) break;
                ++cnt;
            }
            if (cnt < min_draft_) continue;

            int32_t ext = ngram;
            while (ext < 16 && (p - ext) >= 0 && tail_at(ext) >= 0 && tokens_[p - ext] == tail_at(ext)) {
                ++ext;
            }
            spans.push_back(MatchSpan{p, ext, cnt});
        }
        std::stable_sort(spans.begin(), spans.end(), [](const MatchSpan& a, const MatchSpan& b) {
            if (a.ext != b.ext) return a.ext > b.ext;
            return a.pos > b.pos;
        });
        return spans;
    };

    std::vector<MatchSpan> matches;
    if (t3 >= 0) {
        const uint32_t h4 = hash4(t3, t2, t1, t0) & kHashMask;
        matches = collect_matches(head4_, prev4_, h4, 4);
    }
    if (matches.empty() && allow_3gram_) {
        const uint32_t h3 = hash3(t2, t1, t0) & kHashMask;
        matches = collect_matches(head3_, prev3_, h3, 3);
    }
    if (matches.empty()) {
        return false;
    }

    // Build a prefix-merged continuation trie up to cap_nodes (<= 16) and max_branches_ distinct paths.
    // Because we insert the highest-priority path first (index 1..cnt) and then add unique branch
    // continuations in priority order, every child is guaranteed to follow its parent (parent < child).
    const int32_t branch_budget = std::min<int32_t>(max_branches_, static_cast<int32_t>(matches.size()));

    // First emit the primary highest-priority path so greedy linear paths match 1:1.
    // When grammar is active, prune illegal continuation tokens before inserting into DraftTree.
    const MatchSpan& primary = matches[0];
    uint64_t primary_gstate = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
    for (int32_t k = 0; k < primary.cnt && out_tree->num_nodes < cap_nodes; ++k) {
        const int32_t cand_tok = tokens_[primary.pos + 1 + k];
        uint64_t next_gs = GrammarConstraint::kInvalidState;
        if (use_grammar) {
            next_gs = grammar_->advance(primary_gstate, cand_tok);
            if (next_gs == GrammarConstraint::kInvalidState) break;
        }
        const int32_t idx = out_tree->num_nodes++;
        out_tree->token_ids[idx]      = cand_tok;
        out_tree->parent_idx[idx]     = (k == 0) ? 0 : (idx - 1);
        out_tree->draft_probs[idx]    = 1.0f;
        out_tree->grammar_states[idx] = next_gs;
        primary_gstate = next_gs;
    }

    // Add up to (branch_budget - 1) distinct alternative continuation branches within cap_nodes.
    int32_t branches_added = (out_tree->num_nodes > 1) ? 1 : 0;
    for (size_t m = 1; m < matches.size() && out_tree->num_nodes < cap_nodes && branches_added < branch_budget; ++m) {
        const MatchSpan& sp = matches[m];
        int32_t cur_parent = 0;
        bool created_new_branch = false;
        for (int32_t k = 0; k < sp.cnt && out_tree->num_nodes < cap_nodes; ++k) {
            const int32_t tok = tokens_[sp.pos + 1 + k];
            int32_t existing_child = -1;
            for (int32_t c = cur_parent + 1; c < out_tree->num_nodes; ++c) {
                if (out_tree->parent_idx[c] == cur_parent && out_tree->token_ids[c] == tok) {
                    existing_child = c;
                    break;
                }
            }
            if (existing_child >= 0) {
                cur_parent = existing_child;
                continue;
            }
            uint64_t next_gs = GrammarConstraint::kInvalidState;
            if (use_grammar) {
                const uint64_t parent_gs = out_tree->grammar_states[cur_parent];
                next_gs = grammar_->advance(parent_gs, tok);
                if (next_gs == GrammarConstraint::kInvalidState) break;
            }
            const int32_t new_idx = out_tree->num_nodes++;
            out_tree->token_ids[new_idx]      = tok;
            out_tree->parent_idx[new_idx]     = cur_parent;
            out_tree->draft_probs[new_idx]    = 1.0f / static_cast<float>(branches_added + 1);
            out_tree->grammar_states[new_idx] = next_gs;
            cur_parent = new_idx;
            created_new_branch = true;
        }
        if (created_new_branch) {
            ++branches_added;
        }
    }

    // Normalize sibling draft_probs so every parent's outgoing children sum <= 1.0f.
    for (int32_t p = 0; p < out_tree->num_nodes; ++p) {
        float wsum = 0.0f;
        int32_t child_cnt = 0;
        for (int32_t c = p + 1; c < out_tree->num_nodes; ++c) {
            if (out_tree->parent_idx[c] == p) {
                wsum += out_tree->draft_probs[c];
                ++child_cnt;
            }
        }
        if (child_cnt > 1 && wsum > 0.0f) {
            for (int32_t c = p + 1; c < out_tree->num_nodes; ++c) {
                if (out_tree->parent_idx[c] == p) {
                    out_tree->draft_probs[c] /= wsum;
                }
            }
        } else if (child_cnt == 1) {
            for (int32_t c = p + 1; c < out_tree->num_nodes; ++c) {
                if (out_tree->parent_idx[c] == p) {
                    out_tree->draft_probs[c] = 1.0f;
                }
            }
        }
    }

    if (!out_tree->rebuild_masks()) {
        return false;
    }

    last_tree_     = *out_tree;
    has_last_tree_ = true;
    return out_tree->num_nodes > 1;
}

void PromptLookupDrafter::commit_accepted(void* /*cmd_buf*/,
                                          int32_t accepted_len,
                                          const int32_t* path_indices) {
    if (!has_last_tree_ || accepted_len <= 0 || !path_indices) {
        has_last_tree_ = false;
        return;
    }
    const int32_t n = std::min<int32_t>(accepted_len, last_tree_.num_nodes);
    int32_t last_valid_node = -1;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t node = path_indices[i];
        if (node < 0 || node >= last_tree_.num_nodes) continue;
        last_valid_node = node;
        const int32_t tok = last_tree_.token_ids[node];
        if (i == 0 && !tokens_.empty() && tokens_.back() == tok) {
            continue;
        }
        push_token(tok);
    }
    if (last_tree_.has_grammar_states && last_valid_node >= 0) {
        grammar_state_ = last_tree_.grammar_states[last_valid_node];
    }
    has_last_tree_ = false;
}

void PromptLookupDrafter::rollback_state(uint32_t new_pos) {
    if (static_cast<size_t>(new_pos) < tokens_.size()) {
        tokens_.resize(static_cast<size_t>(new_pos));
        rebuild_hash_chains_from(0);
    }
    has_last_tree_ = false;
}

} // namespace strix
