#include "engine_internal.h"
#include "strix/speculative_drafter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace strix {

namespace {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline double rand_uniform01(uint64_t* state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return static_cast<double>((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

inline int32_t sample_from_logits(const float* logits, int32_t vocab_size,
                                  const strix_gen_params_t& gen, uint64_t* rng_state) {
    if (gen.temperature <= 0.0f) {
        return avx512::sample_greedy(logits, vocab_size, nullptr);
    }
    return avx512::sample_top_k_top_p(logits, vocab_size, gen.temperature,
                                      gen.top_k > 0 ? gen.top_k : 20,
                                      gen.top_p > 0.0f ? gen.top_p : 0.95f,
                                      rng_state);
}

inline float token_prob_from_logits(const float* logits, int32_t vocab_size, int32_t tok, float temp) {
    float mx = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    const double inv_t = 1.0 / static_cast<double>(temp);
    double sum = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum += std::exp(static_cast<double>(logits[i] - mx) * inv_t);
    }
    return static_cast<float>(std::exp(static_cast<double>(logits[tok] - mx) * inv_t) / sum);
}

} // namespace

// ============================================================================
// PromptLookupIndex — O(1) Flat LZ77 Hash-Chain Suffix Matcher (< 1 us/query)
// ============================================================================
PromptLookupIndex::PromptLookupIndex()
    : head4_(kHashSize, -1), head3_(kHashSize, -1) {}

void PromptLookupIndex::reset(const int32_t* tokens, int32_t count) {
    tokens_.clear();
    prev4_.clear();
    prev3_.clear();
    std::fill(head4_.begin(), head4_.end(), -1);
    std::fill(head3_.begin(), head3_.end(), -1);
    if (!tokens || count <= 0) return;

    tokens_.reserve(static_cast<size_t>(count) + 1024);
    prev4_.reserve(static_cast<size_t>(count) + 1024);
    prev3_.reserve(static_cast<size_t>(count) + 1024);

    for (int32_t i = 0; i < count; ++i) {
        push_token(tokens[i]);
    }
}

void PromptLookupIndex::push_token(int32_t tok) {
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

int32_t PromptLookupIndex::lookup(const Qwen4Tokenizer& tok,
                                  int32_t min_draft,
                                  int32_t max_draft,
                                  bool allow_3gram,
                                  int32_t* out_draft,
                                  int32_t* out_match_ngram) const {
    const int32_t N = static_cast<int32_t>(tokens_.size());
    if (N < 5 || max_draft < min_draft || !out_draft) return 0;

    auto is_boundary = [&](int32_t id) -> bool {
        // Stop before turn sentinels (<0), EOS/stop tokens, or model-specific special control tokens
        return id < 0 || tok.is_stop_token(id) || tok.is_special_token(id);
    };

    auto scan_chain = [&](const std::vector<int32_t>& head,
                          const std::vector<int32_t>& prev,
                          uint32_t h,
                          int32_t ngram) -> int32_t {
        int32_t best_pos   = -1;
        int32_t best_ext   = 0;
        int32_t best_count = 0;

        for (int32_t p = head[h], steps = 0; p >= ngram - 1 && steps < kMaxChain; p = prev[p], ++steps) {
            if (p >= N - 1) continue; // ignore self-match at tail

            bool exact = true;
            for (int32_t j = 0; j < ngram; ++j) {
                const int32_t tv = tokens_[p - j];
                if (tv < 0 || tv != tokens_[N - 1 - j]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            int32_t cnt = 0;
            while (cnt < max_draft && (p + 1 + cnt) < N) {
                const int32_t cand = tokens_[p + 1 + cnt];
                if (is_boundary(cand)) break;
                ++cnt;
            }
            if (cnt < min_draft) continue;

            // Prefer longest extended suffix match (up to 12 tokens); ties stay with most recent `p`
            int32_t ext = ngram;
            while (ext < 12 && (p - ext) >= 0 && (N - 1 - ext) >= 0 &&
                   tokens_[p - ext] >= 0 &&
                   tokens_[p - ext] == tokens_[N - 1 - ext]) {
                ++ext;
            }
            if (ext > best_ext) {
                best_ext   = ext;
                best_pos   = p;
                best_count = cnt;
                if (best_ext >= 8) break;
            }
        }

        if (best_pos < 0) return 0;
        for (int32_t k = 0; k < best_count; ++k) {
            out_draft[k] = tokens_[best_pos + 1 + k];
        }
        if (out_match_ngram) *out_match_ngram = best_ext;
        return best_count;
    };

    if (tokens_[N - 1] < 0 || tokens_[N - 2] < 0 || tokens_[N - 3] < 0) {
        return 0;
    }

    // 1. Primary 4-gram suffix match
    if (tokens_[N - 4] >= 0) {
        const uint32_t h4 = hash4(tokens_[N - 4], tokens_[N - 3], tokens_[N - 2], tokens_[N - 1]) & kHashMask;
        int32_t n4 = scan_chain(head4_, prev4_, h4, 4);
        if (n4 >= min_draft) return n4;
    }

    // 2. Optional 3-gram fallback
    if (allow_3gram) {
        const uint32_t h3 = hash3(tokens_[N - 3], tokens_[N - 2], tokens_[N - 1]) & kHashMask;
        int32_t n3 = scan_chain(head3_, prev3_, h3, 3);
        if (n3 >= min_draft) return n3;
    }

    return 0;
}

int32_t MtpSpeculator::step(int32_t cur_token,
                            int32_t pos,
                            const strix_gen_params_t& gen,
                            uint64_t* rng_state,
                            int32_t* out_tokens,
                            int32_t max_out,
                            float* out_first_logits) {
    const auto& cfg  = runner_->config();
    const auto& opts = runner_->options();
    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    auto sample_masked = [&](float* row_logits, uint64_t gstate) -> int32_t {
        if (use_grammar && gstate != GrammarConstraint::kInvalidState) {
            grammar_->apply_mask_f32(gstate, row_logits, cfg.vocab_size);
        }
        return sample_from_logits(row_logits, cfg.vocab_size, gen, rng_state);
    };
    auto commit_grammar_after = [&](uint64_t base_gs, int32_t last_tok) {
        if (!use_grammar || base_gs == GrammarConstraint::kInvalidState) return;
        const uint64_t next_gs = grammar_->advance(base_gs, last_tok);
        if (next_gs != GrammarConstraint::kInvalidState) {
            grammar_state_ = next_gs;
        }
    };

    // 1. Hybrid Prompt-Lookup fast path (0.0 ms GPU draft cost, K=4..8 pre-recorded BDA verify CB!)
    //    Strict 4-gram minimum on cold probes eliminates noisy 3-gram false positives on creative prose;
    //    3-gram fallback unlocks only inside a confirmed copy streak (lookup_hit_streak_ >= 1).
    if (prompt_lookup_enabled_ && max_out > lookup_min_) {
        const int32_t seq_cap = std::max<int32_t>(0, cfg.max_seq_len - pos - 1);
        int32_t cap = std::min<int32_t>({lookup_max_, cfg.max_verify_k - 1, max_out - 1, seq_cap});
        if (lookup_miss_streak_ >= 2) {
            cap = std::min<int32_t>(cap, 4);
        }
        const bool allow_3gram = (lookup_hit_streak_ >= 1 && lookup_miss_streak_ == 0);
        if (cap >= lookup_min_) {
            int32_t draft_toks[DraftTree::kMaxNodes] = {};
            int32_t match_ngram                      = 0;
            const double tl0 = now_ms();
            int32_t n_draft = lookup_idx_.lookup(runner_->tokenizer(), lookup_min_, cap,
                                                 allow_3gram, draft_toks, &match_ngram);
            if (use_grammar && n_draft > 0) {
                uint64_t gs = grammar_state_;
                int32_t valid_n = 0;
                for (int32_t k = 0; k < n_draft; ++k) {
                    const uint64_t ngs = grammar_->advance(gs, draft_toks[k]);
                    if (ngs == GrammarConstraint::kInvalidState) break;
                    gs = ngs;
                    valid_n = k + 1;
                }
                n_draft = valid_n;
            }
            const double tl1 = now_ms();
            if (n_draft >= lookup_min_) {
                // Confidence-scaled draft length: cold 4-gram probes cap at 4 (K=5) until confirmed (>=5-gram or active hit streak)
                if (match_ngram < 5 && lookup_hit_streak_ == 0) {
                    n_draft = std::min<int32_t>(n_draft, 4);
                }
                float ones[DraftTree::kMaxNodes];
                std::fill_n(ones, DraftTree::kMaxNodes, 1.0f);
                return verify_chain(cur_token, pos, draft_toks, ones, n_draft,
                                    /*is_lookup=*/true, /*is_dflash2=*/false, tl1 - tl0, gen, rng_state,
                                    out_tokens, out_first_logits);
            }
        }
    }

    // 1b. Optional SuffixDecoding probabilistic multi-branch tree (arXiv:2411.04975)
    //     Caller enforces MoE safety guard via effective_suffix_max_nodes (N<=4 on wide MoE).
    if (suffix_drafter_ && max_out > 1 && !prompt_lookup_enabled_) {
        const int32_t seq_cap = std::max<int32_t>(1, cfg.max_seq_len - pos);
        const int32_t cap = std::min<int32_t>({suffix_drafter_->max_nodes_cap(),
                                               cfg.max_verify_k,
                                               max_out,
                                               seq_cap,
                                               DraftTree::kMaxNodes});
        if (cap >= 2) {
            DraftTree tree{};
            const SpeculativeTargetView target_view = runner_->target_view(false);
            suffix_drafter_->set_grammar(grammar_, grammar_state_);
            const double ts0 = now_ms();
            const bool drafted = suffix_drafter_->draft_tree(
                runner_->work_cb(), target_view, cur_token, pos, cap, &tree);
            const double ts1 = now_ms();
            if (drafted && tree.num_nodes > 1) {
                if (use_grammar && !tree.has_grammar_states) {
                    tree.has_grammar_states = true;
                    tree.grammar_states[0]  = grammar_state_;
                    for (int32_t ni = 1; ni < tree.num_nodes; ++ni) {
                        const uint64_t pgs = tree.grammar_states[tree.parent_idx[ni]];
                        tree.grammar_states[ni] = (pgs != GrammarConstraint::kInvalidState)
                            ? grammar_->advance(pgs, tree.token_ids[ni])
                            : GrammarConstraint::kInvalidState;
                    }
                }
                const double tv0 = now_ms();
                std::vector<int32_t> node_argmax;
                if (!runner_->verify_draft_tree(tree, pos, &node_argmax, /*compute_full_lmhead=*/true)) {
                    return -1;
                }
                const double tv1 = now_ms();
                float* all_logits = static_cast<float*>(runner_->scratch().logits.host_ptr);
                if (out_first_logits) {
                    std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
                }
                int32_t target_toks[DraftTree::kMaxNodes] = {};
                for (int32_t ni = 0; ni < tree.num_nodes; ++ni) {
                    if (use_grammar && tree.grammar_states[ni] != GrammarConstraint::kInvalidState) {
                        target_toks[ni] = sample_masked(
                            all_logits + static_cast<size_t>(ni) * cfg.vocab_size,
                            tree.grammar_states[ni]);
                    } else if (gen.temperature <= 0.0f) {
                        target_toks[ni] = node_argmax[static_cast<size_t>(ni)];
                    } else {
                        target_toks[ni] = sample_from_logits(
                            all_logits + static_cast<size_t>(ni) * cfg.vocab_size,
                            cfg.vocab_size, gen, rng_state);
                    }
                }
                const TreeVerifyPathResult path_res = find_longest_accepted_path(
                    tree, target_toks, max_out,
                    [&](int32_t tok) { return runner_->tokenizer().is_stop_token(tok); });
                if (!runner_->commit_draft_tree_path(tree, path_res, pos)) {
                    return -1;
                }
                const double tv2 = now_ms();
                runner_->set_mtp_kv_pos(pos + path_res.path_len);
                for (int32_t i = 0; i < path_res.emitted_len; ++i) {
                    out_tokens[i]           = path_res.emitted_tokens[i];
                    last_step_logit_rows_[i] = path_res.path_indices[i];
                }
                if (use_grammar && path_res.path_len > 0 && path_res.emitted_len > 0) {
                    commit_grammar_after(tree.grammar_states[path_res.path_indices[path_res.path_len - 1]],
                                         path_res.emitted_tokens[path_res.emitted_len - 1]);
                    suffix_drafter_->commit_grammar_state(grammar_state_);
                }
                stats_.rounds          += 1;
                stats_.drafted_tokens  += (tree.num_nodes - 1);
                stats_.accepted_tokens += path_res.accepted_draft_count;
                stats_.emitted_tokens  += path_res.emitted_len;
                stats_.lookup_rounds   += 1;
                stats_.lookup_drafted  += (tree.num_nodes - 1);
                stats_.lookup_accepted += path_res.accepted_draft_count;
                stats_.draft_ms        += (ts1 - ts0);
                stats_.verify_ms       += (tv1 - tv0);
                stats_.commit_ms       += (tv2 - tv1);
                return path_res.emitted_len;
            }
        }
    }

    // 2. Neural drafter AR cooldown bypass when rolling acceptance drops below breakeven (< 25%)
    const bool has_neural_drafter = runner_->dflash2().valid() || (opts.use_mtp && runner_->weights().has_mtp_layer);
    if (ar_cooldown_rem_ > 0 && has_neural_drafter && max_out > 1) {
        --ar_cooldown_rem_;
        if (ar_cooldown_rem_ == 0) {
            // Re-probe after cooldown
            ema_accept_    = 0.35f;
            ar_low_streak_ = 0;
        }
        const bool full_lm = use_grammar || force_full_lmhead_ || !(opts.use_csv_svd && runner_->csv_svd().valid() && gen.temperature <= 0.0f);
        const double ts0 = now_ms();
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, full_lm);
        const double ts1 = now_ms();
        if (runner_->dflash2().valid()) {
            runner_->dflash2().observe_single_ms(ts1 - ts0);
        }
        if (use_grammar && full_lm) {
            next_tok = sample_masked(static_cast<float*>(runner_->scratch().logits.host_ptr), grammar_state_);
            commit_grammar_after(grammar_state_, next_tok);
        } else if (gen.temperature > 0.0f && full_lm) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          runner_->config().vocab_size, gen, rng_state);
        }
        out_tokens[0]            = next_tok;
        last_step_logit_rows_[0] = 0;
        return 1;
    }

    // 3. DFlash2 parallel block-diffusion drafter (B=8 -> up to 7 parallel draft tokens in ONE pass!)
    //    When CaDDTree is enabled (default), drafts all 7 masked positions and dynamically picks
    //    throughput-optimal N* in {1..caddtree_max_nodes} via conditional best-first heap + online EWMA cost!
    //    When --hybrid-router is enabled:
    //      - pos >= drafter_long_ctx routes directly to blk.40 MTP
    //      - pos <  drafter_long_ctx monitors rolling EMA acceptance and switches DFlash2 <-> blk.40 MTP dynamically
    const bool can_mtp = (opts.use_mtp && runner_->weights().has_mtp_layer);
    const bool try_dflash2 = hybrid_router_.should_use_dflash2(pos, runner_->dflash2().valid(), can_mtp);
    if (try_dflash2 && max_out > 1) {
        const int32_t seq_cap = std::max<int32_t>(0, cfg.max_seq_len - pos - 1);
        const bool use_cadd   = runner_->dflash2().caddtree_enabled();
        const int32_t max_d   = std::min<int32_t>({runner_->dflash2().n_draft_tokens(),
                                                   use_cadd ? (runner_->dflash2().caddtree_max_nodes() - 1) : opts.dflash2_depth,
                                                   cfg.max_verify_k - 1,
                                                   max_out - 1,
                                                   seq_cap});
        int32_t depth = max_d;
        if (adaptive_depth_ && !use_cadd) {
            if (cur_dflash_depth_ <= 0) cur_dflash_depth_ = std::min<int32_t>(max_d, 3);
            if (hybrid_router_.enabled && hybrid_router_.state == HybridDrafterRouter::State::Probation) {
                // Keep probation at >= 3 draft tokens so adaptive dips cannot starve pass yield before locking.
                cur_dflash_depth_ = std::max<int32_t>(cur_dflash_depth_, std::min<int32_t>(3, max_d));
            }
            depth = std::clamp<int32_t>(cur_dflash_depth_, 2, std::max<int32_t>(2, max_d));
            depth = std::min<int32_t>(depth, max_d);
        }
        if (depth >= 1) {
            DraftTree tree{};
            ISpeculativeDrafter& drafter = runner_->dflash2();
            drafter.set_grammar(grammar_, grammar_state_);
            const SpeculativeTargetView target_view = runner_->target_view(
                !opts.dflash2_full_lmhead && opts.use_shortlist_lmhead);
            const int32_t req_nodes = use_cadd
                ? std::min<int32_t>({runner_->dflash2().caddtree_max_nodes(), cfg.max_verify_k, DraftTree::kMaxNodes, max_out, seq_cap + 1})
                : (depth + 1);
            const double t0 = now_ms();
            const bool ok = drafter.draft_tree(
                runner_->work_cb(),
                target_view,
                cur_token,
                pos,
                req_nodes,
                &tree);
            const double t1 = now_ms();
            if (ok && use_cadd && tree.num_nodes == 1) {
                // CaDDTree dynamic bailout (N* = 1) on high-entropy step: skip verify_draft_tree and run fast B=1!
                const bool full_lm = use_grammar || force_full_lmhead_ || !(opts.use_csv_svd && runner_->csv_svd().valid() && gen.temperature <= 0.0f);
                const double ts0 = now_ms();
                int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, full_lm);
                const double ts1 = now_ms();
                runner_->dflash2().observe_single_ms(ts1 - ts0);
                if (next_tok < 0) return -1;
                if (use_grammar && full_lm) {
                    next_tok = sample_masked(static_cast<float*>(runner_->scratch().logits.host_ptr), grammar_state_);
                    commit_grammar_after(grammar_state_, next_tok);
                    drafter.commit_grammar_state(grammar_state_);
                } else if (gen.temperature > 0.0f && full_lm) {
                    next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                                  cfg.vocab_size, gen, rng_state);
                }
                out_tokens[0]            = next_tok;
                last_step_logit_rows_[0] = 0;
                stats_.rounds          += 1;
                stats_.emitted_tokens  += 1;
                stats_.draft_ms        += (t1 - t0);
                stats_.verify_ms       += (ts1 - ts0);
                stats_.dflash_rounds   += 1;
                stats_.dflash_emitted  += 1;
                ema_accept_ = 0.85f * ema_accept_;
                if ((!can_mtp || !hybrid_router_.enabled) && ema_accept_ < 0.18f) {
                    if (++ar_low_streak_ >= 6) {
                        ar_cooldown_rem_ = 16;
                        ar_low_streak_   = 0;
                    }
                }
                return 1;
            }
            if (ok && tree.num_nodes > 1) {
                int32_t draft_toks[DraftTree::kMaxNodes] = {};
                const int32_t n_draft = tree.num_nodes - 1;
                bool is_linear = true;
                for (int32_t j = 0; j < n_draft; ++j) {
                    if (tree.parent_idx[j + 1] != j) {
                        is_linear = false;
                        break;
                    }
                    draft_toks[j] = tree.token_ids[j + 1];
                }
                if (is_linear) {
                    return verify_chain(cur_token, pos, draft_toks, /*draft_probs=*/nullptr, n_draft,
                                        /*is_lookup=*/false, /*is_dflash2=*/true, t1 - t0, gen, rng_state,
                                        out_tokens, out_first_logits);
                }

                // General branching DraftTree verification path
                const double tv0 = now_ms();
                std::vector<int32_t> node_argmax;
                if (!runner_->verify_draft_tree(tree, pos, &node_argmax, /*compute_full_lmhead=*/true)) {
                    return -1;
                }
                const double tv1 = now_ms();

                float* all_logits = static_cast<float*>(runner_->scratch().logits.host_ptr);
                if (out_first_logits) {
                    std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
                }

                int32_t target_toks[DraftTree::kMaxNodes] = {};
                for (int32_t ni = 0; ni < tree.num_nodes; ++ni) {
                    if (use_grammar && tree.has_grammar_states && tree.grammar_states[ni] != GrammarConstraint::kInvalidState) {
                        target_toks[ni] = sample_masked(
                            all_logits + static_cast<size_t>(ni) * cfg.vocab_size,
                            tree.grammar_states[ni]);
                    } else if (gen.temperature <= 0.0f) {
                        target_toks[ni] = node_argmax[static_cast<size_t>(ni)];
                    } else {
                        target_toks[ni] = sample_from_logits(
                            all_logits + static_cast<size_t>(ni) * cfg.vocab_size,
                            cfg.vocab_size, gen, rng_state);
                    }
                }

                const TreeVerifyPathResult path_res = find_longest_accepted_path(
                    tree, target_toks, max_out,
                    [&](int32_t tok) { return runner_->tokenizer().is_stop_token(tok); });
                if (!runner_->commit_draft_tree_path(tree, path_res, pos)) {
                    return -1;
                }
                const double tv2 = now_ms();
                runner_->dflash2().observe_verify_ms(tree.num_nodes, tv2 - tv0);

                runner_->set_mtp_kv_pos(pos + path_res.path_len);
                for (int32_t i = 0; i < path_res.emitted_len; ++i) {
                    out_tokens[i]            = path_res.emitted_tokens[i];
                    last_step_logit_rows_[i] = path_res.path_indices[i];
                }
                if (use_grammar && tree.has_grammar_states && path_res.path_len > 0 && path_res.emitted_len > 0) {
                    commit_grammar_after(tree.grammar_states[path_res.path_indices[path_res.path_len - 1]],
                                         path_res.emitted_tokens[path_res.emitted_len - 1]);
                    drafter.commit_grammar_state(grammar_state_);
                }

                const int32_t n_acc_draft = path_res.accepted_draft_count;
                const float round_acc = static_cast<float>(n_acc_draft) / static_cast<float>(std::max<int32_t>(1, n_draft));
                ema_accept_ = 0.75f * ema_accept_ + 0.25f * round_acc;
                stats_.rounds          += 1;
                stats_.drafted_tokens  += n_draft;
                stats_.accepted_tokens += n_acc_draft;
                stats_.emitted_tokens  += path_res.emitted_len;
                stats_.draft_ms        += (t1 - t0);
                stats_.verify_ms       += (tv1 - tv0);
                stats_.commit_ms       += (tv2 - tv1);
                stats_.mtp_rounds      += 1;
                stats_.mtp_drafted     += n_draft;
                stats_.mtp_accepted    += n_acc_draft;
                stats_.dflash_rounds   += 1;
                stats_.dflash_drafted  += n_draft;
                stats_.dflash_accepted += n_acc_draft;
                stats_.dflash_emitted  += path_res.emitted_len;
                hybrid_router_.record_dflash2_pass(path_res.emitted_len, can_mtp, n_acc_draft, n_draft);
                if (!can_mtp || !hybrid_router_.enabled) {
                    const float ar_thresh = use_cadd ? 0.18f : (runner_->is_gpu_direct_dual_prec() ? 0.36f : 0.25f);
                    const int32_t ar_lim  = use_cadd ? 6 : (runner_->is_gpu_direct_dual_prec() ? 4 : 8);
                    if (ema_accept_ < ar_thresh) {
                        if (++ar_low_streak_ >= ar_lim) {
                            ar_cooldown_rem_ = 16;
                            ar_low_streak_   = 0;
                        }
                    } else {
                        ar_low_streak_ = 0;
                    }
                }
                return path_res.emitted_len;
            }
        }
    }

    // 3. Plain single-token fallback when MTP is disabled
    if (!opts.use_mtp || !runner_->weights().has_mtp_layer || max_out <= 1) {
        const bool full_lm = use_grammar || force_full_lmhead_ || !(opts.use_csv_svd && runner_->csv_svd().valid() && gen.temperature <= 0.0f);
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, full_lm);
        if (use_grammar && full_lm) {
            next_tok = sample_masked(static_cast<float*>(runner_->scratch().logits.host_ptr), grammar_state_);
            commit_grammar_after(grammar_state_, next_tok);
        } else if (gen.temperature > 0.0f && full_lm) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          runner_->config().vocab_size, gen, rng_state);
        }
        out_tokens[0]            = next_tok;
        last_step_logit_rows_[0] = 0;
        return 1;
    }

    // 3. Embedded blk.40 MTP speculation (Tree-5, Confidence-Gated Nemochonk, or Adaptive Chain)
    if (opts.use_tree_mtp && max_out >= 3) {
        return step_tree5(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
    }
    if (runner_->is_nemochonk() && max_out >= 2) {
        return step_nemochonk_gated(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
    }
    return step_chain(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
}

int32_t MtpSpeculator::verify_chain(int32_t cur_token,
                                    int32_t pos,
                                    const int32_t* draft_tokens,
                                    const float* draft_probs,
                                    int32_t depth,
                                    bool is_lookup,
                                    bool is_dflash2,
                                    double draft_ms,
                                    const strix_gen_params_t& gen,
                                    uint64_t* rng_state,
                                    int32_t* out_tokens,
                                    float* out_first_logits) {
    const auto& cfg = runner_->config();
    const int32_t clamped_depth = std::clamp<int32_t>(depth, 1, DraftTree::kMaxNodes - 1);
    const int32_t k_verify = clamped_depth + 1;

    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    DraftTree tree{};
    tree.num_nodes          = k_verify;
    tree.token_ids[0]       = cur_token;
    tree.parent_idx[0]      = -1;
    tree.draft_probs[0]     = 1.0f;
    tree.has_grammar_states = use_grammar;
    tree.grammar_states[0]  = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
    for (int32_t j = 0; j < clamped_depth; ++j) {
        tree.token_ids[j + 1]   = draft_tokens[j];
        tree.parent_idx[j + 1]  = j;
        tree.draft_probs[j + 1] = draft_probs ? draft_probs[j] : 1.0f;
        if (use_grammar) {
            const uint64_t pgs = tree.grammar_states[j];
            tree.grammar_states[j + 1] = (pgs != GrammarConstraint::kInvalidState)
                ? grammar_->advance(pgs, draft_tokens[j])
                : GrammarConstraint::kInvalidState;
        }
    }
    tree.rebuild_masks();

    int32_t node_pos[DraftTree::kMaxNodes] = {};
    tree.fill_node_positions(pos, node_pos);

    // 1. Single K-token TreeWY verify pass (K=2..16 pre-recorded BDA CB!)
    const double t1 = now_ms();
    if (!runner_->forward_verify_tree(tree.token_ids, tree.parent_idx, node_pos, k_verify, pos, /*compute_full_lmhead=*/true)) {
        return -1;
    }
    const double t2 = now_ms();

    float* all_logits          = static_cast<float*>(runner_->scratch().logits.host_ptr);
    const uint32_t* gpu_argmax = static_cast<const uint32_t*>(runner_->scratch().argmax_out.host_ptr);
    if (out_first_logits) {
        std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }

    // 2. Strictly lossless verification (greedy bit-exact OR Leviathan stochastic acceptance!)
    int32_t accept_nodes[DraftTree::kMaxNodes] = {};
    int32_t n_emitted = 0;
    int32_t n_draft_accepted = 0;

    for (int32_t j = 0; j < clamped_depth; ++j) {
        accept_nodes[j] = j;
        float* row_logits = all_logits + static_cast<size_t>(j) * cfg.vocab_size;
        const bool node_masked = use_grammar && tree.grammar_states[j] != GrammarConstraint::kInvalidState &&
                                 !grammar_->is_dormant(tree.grammar_states[j]);
        if (node_masked) {
            grammar_->apply_mask_f32(tree.grammar_states[j], row_logits, cfg.vocab_size);
        }

        if (gen.temperature <= 0.0f) {
            const int32_t target_tok = node_masked
                ? avx512::sample_greedy(row_logits, cfg.vocab_size, nullptr)
                : static_cast<int32_t>(gpu_argmax[j]);
            last_step_logit_rows_[n_emitted] = j;
            out_tokens[n_emitted++] = target_tok;
            if (runner_->tokenizer().is_stop_token(target_tok)) {
                break;
            }
            if (target_tok == tree.token_ids[j + 1]) {
                ++n_draft_accepted;
            } else {
                break;
            }
        } else {
            const float p_t = token_prob_from_logits(row_logits, cfg.vocab_size, tree.token_ids[j + 1], gen.temperature);
            const float q_t = draft_probs ? std::max(draft_probs[j], 1e-6f) : 1.0f;
            const double u  = rand_uniform01(rng_state);
            if (u <= static_cast<double>(p_t / q_t)) {
                last_step_logit_rows_[n_emitted] = j;
                out_tokens[n_emitted++] = tree.token_ids[j + 1];
                if (runner_->tokenizer().is_stop_token(tree.token_ids[j + 1])) {
                    break;
                }
                ++n_draft_accepted;
            } else {
                int32_t corr = sample_from_logits(row_logits, cfg.vocab_size, gen, rng_state);
                if (is_lookup || !draft_probs) {
                    // Exact residual p(x | x != d) for one-hot deterministic proposer q(d) = 1
                    for (int tries = 0; tries < 8 && corr == tree.token_ids[j + 1]; ++tries) {
                        corr = sample_from_logits(row_logits, cfg.vocab_size, gen, rng_state);
                    }
                }
                last_step_logit_rows_[n_emitted] = j;
                out_tokens[n_emitted++] = corr;
                break;
            }
        }
    }

    // If all `clamped_depth` draft tokens were accepted, emit the bonus token from node `clamped_depth`!
    if (n_draft_accepted == clamped_depth) {
        accept_nodes[clamped_depth] = clamped_depth;
        float* last_logits = all_logits + static_cast<size_t>(clamped_depth) * cfg.vocab_size;
        const bool node_masked = use_grammar && tree.grammar_states[clamped_depth] != GrammarConstraint::kInvalidState &&
                                 !grammar_->is_dormant(tree.grammar_states[clamped_depth]);
        if (node_masked) {
            grammar_->apply_mask_f32(tree.grammar_states[clamped_depth], last_logits, cfg.vocab_size);
        }
        const int32_t bonus_tok = (gen.temperature <= 0.0f)
            ? (node_masked ? avx512::sample_greedy(last_logits, cfg.vocab_size, nullptr)
                           : static_cast<int32_t>(gpu_argmax[clamped_depth]))
            : sample_from_logits(last_logits, cfg.vocab_size, gen, rng_state);
        last_step_logit_rows_[n_emitted] = clamped_depth;
        out_tokens[n_emitted++] = bonus_tok;
    }

    // O(1) CoW grammar commit to accepted node + final emitted token
    if (use_grammar && n_emitted > 0) {
        const int32_t last_node = accept_nodes[n_emitted - 1];
        const uint64_t base_gs = tree.grammar_states[last_node];
        if (base_gs != GrammarConstraint::kInvalidState) {
            const uint64_t next_gs = grammar_->advance(base_gs, out_tokens[n_emitted - 1]);
            if (next_gs != GrammarConstraint::kInvalidState) {
                grammar_state_ = next_gs;
            }
        }
    }

    // 3. Commit ONLY the accepted prefix (n_commit = n_draft_accepted + 1 = n_emitted) into DeltaNet S_0 & caches!
    const int32_t n_commit = n_draft_accepted + 1;
    if (!runner_->commit_verify_path(tree.token_ids, accept_nodes, n_commit, pos)) {
        return -1;
    }
    const double t3 = now_ms();

    runner_->set_mtp_kv_pos(pos + n_commit);

    stats_.rounds          += 1;
    stats_.drafted_tokens  += depth;
    stats_.accepted_tokens += n_draft_accepted;
    stats_.emitted_tokens  += n_emitted;
    stats_.draft_ms        += draft_ms;
    stats_.verify_ms       += (t2 - t1);
    stats_.commit_ms       += (t3 - t2);

    if (is_lookup) {
        stats_.lookup_rounds   += 1;
        stats_.lookup_drafted  += depth;
        stats_.lookup_accepted += n_draft_accepted;
        if (n_draft_accepted >= 2) {
            lookup_hit_streak_  += 1;
            lookup_miss_streak_  = 0;
        } else if (n_draft_accepted == 0) {
            lookup_hit_streak_   = 0;
            lookup_miss_streak_ += 1;
        } else {
            lookup_hit_streak_   = 0;
        }
    } else {
        stats_.mtp_rounds   += 1;
        stats_.mtp_drafted  += depth;
        stats_.mtp_accepted += n_draft_accepted;

        const float round_acc = static_cast<float>(n_draft_accepted) / static_cast<float>(depth);
        ema_accept_ = 0.75f * ema_accept_ + 0.25f * round_acc;

        if (is_dflash2) {
            runner_->dflash2().observe_verify_ms(k_verify, t3 - t1);
            stats_.dflash_rounds   += 1;
            stats_.dflash_drafted  += depth;
            stats_.dflash_accepted += n_draft_accepted;
            stats_.dflash_emitted  += n_emitted;
            const bool can_mtp = (runner_->options().use_mtp && runner_->weights().has_mtp_layer);
            const auto prev_state = hybrid_router_.state;
            hybrid_router_.record_dflash2_pass(n_emitted, can_mtp, n_draft_accepted, depth);
            if (hybrid_router_.state != prev_state &&
                hybrid_router_.state == HybridDrafterRouter::State::SwitchedMtp) {
                ema_accept_    = 0.45f;
                ar_low_streak_ = 0;
            } else if (!can_mtp || !hybrid_router_.enabled) {
                // When CaDDTree is active, per-step N*=1 bailout handles medium-entropy tokens dynamically,
                // so only trigger 16-token AR cooldown on sustained low acceptance (<0.18).
                const bool use_cadd      = runner_->dflash2().caddtree_enabled();
                const bool discrete_pcie = runner_->is_gpu_direct_dual_prec();
                const float ar_thresh    = use_cadd ? 0.18f : (discrete_pcie ? 0.36f : 0.25f);
                const int32_t ar_streak_lim = use_cadd ? 6 : (discrete_pcie ? 4 : 8);
                if (ema_accept_ < ar_thresh) {
                    if (++ar_low_streak_ >= ar_streak_lim) {
                        ar_cooldown_rem_ = 16;
                        ar_low_streak_   = 0;
                    }
                } else {
                    ar_low_streak_ = 0;
                }
            }
        } else {
            stats_.blk40_rounds   += 1;
            stats_.blk40_drafted  += depth;
            stats_.blk40_accepted += n_draft_accepted;
            stats_.blk40_emitted  += n_emitted;
            hybrid_router_.record_mtp_pass(pos, n_emitted);
            if (ema_accept_ < 0.25f) {
                if (++ar_low_streak_ >= 8) {
                    ar_cooldown_rem_ = 16;
                    ar_low_streak_   = 0;
                }
            } else {
                ar_low_streak_ = 0;
            }
        }

        // Adaptive depth controller (DFlash2 2..dflash2_depth OR blk.40 MTP 1..max_depth_)
        if (adaptive_depth_) {
            if (is_dflash2) {
                const int32_t cap = std::clamp<int32_t>(runner_->options().dflash2_depth, 2, 7);
                if (n_draft_accepted == depth && ema_accept_ >= 0.72f) {
                    cur_dflash_depth_ = std::min<int32_t>(cap, cur_dflash_depth_ + 1);
                } else if (ema_accept_ >= 0.80f) {
                    cur_dflash_depth_ = std::min<int32_t>(cap, std::max<int32_t>(cur_dflash_depth_, 4));
                } else if (ema_accept_ < 0.42f) {
                    cur_dflash_depth_ = 2;
                } else if (ema_accept_ < 0.62f && cur_dflash_depth_ > 3) {
                    cur_dflash_depth_ = 3;
                } else if (ema_accept_ >= 0.55f && cur_dflash_depth_ < 3) {
                    cur_dflash_depth_ = 3;
                }
            } else {
                if (n_draft_accepted == depth && ema_accept_ >= 0.78f) {
                    cur_depth_ = std::min<int32_t>(max_depth_, cur_depth_ + 1);
                } else if (ema_accept_ >= 0.86f) {
                    cur_depth_ = std::min<int32_t>(max_depth_, 4);
                } else if (ema_accept_ >= 0.78f) {
                    cur_depth_ = std::min<int32_t>(max_depth_, std::max<int32_t>(cur_depth_, 3));
                } else if (ema_accept_ < 0.35f) {
                    cur_depth_ = 1;
                } else if (ema_accept_ < 0.60f && cur_depth_ > 2) {
                    cur_depth_ = 2;
                } else if (ema_accept_ >= 0.50f && cur_depth_ < 2) {
                    cur_depth_ = 2;
                }
            }
        }
    }

    return n_emitted;
}

int32_t MtpSpeculator::step_chain(int32_t cur_token,
                                  int32_t pos,
                                  const strix_gen_params_t& gen,
                                  uint64_t* rng_state,
                                  int32_t* out_tokens,
                                  int32_t max_out,
                                  float* out_first_logits) {
    const auto& cfg  = runner_->config();
    const auto& opts = runner_->options();
    if (cur_depth_ <= 0) {
        cur_depth_ = std::clamp<int32_t>(opts.mtp_depth, 1, max_depth_);
    }
    const int32_t req_depth = adaptive_depth_ ? std::clamp<int32_t>(cur_depth_, 1, max_depth_) : opts.mtp_depth;
    const int32_t depth = std::clamp<int32_t>(
        req_depth, 1, std::min<int32_t>({cfg.max_verify_k - 1, DraftTree::kMaxNodes - 1, max_out - 1}));

    int32_t draft_toks[DraftTree::kMaxNodes] = {};
    float   draft_p[DraftTree::kMaxNodes]    = {};

    // Draft `depth` tokens sequentially using embedded/override blk.40 + 16K shortlisted lm_head!
    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    uint64_t draft_gs = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
    const double t0 = now_ms();
    int32_t prev_tok = cur_token;
    int32_t actual_depth = 0;
    for (int32_t j = 0; j < depth; ++j) {
        int32_t d_tok  = 0;
        float   d_prob = 1.0f;
        if (!runner_->mtp_draft_step(prev_tok, pos + j,
                                     /*h_in_slot=*/0, /*h_out_slot=*/0,
                                     &d_tok, nullptr,
                                     gen.temperature > 0.0f ? &d_prob : nullptr,
                                     nullptr)) {
            break;
        }
        if (use_grammar) {
            const uint64_t ngs = grammar_->advance(draft_gs, d_tok);
            if (ngs == GrammarConstraint::kInvalidState) break;
            draft_gs = ngs;
        }
        draft_toks[j] = d_tok;
        draft_p[j]    = std::max(d_prob, 1e-6f);
        prev_tok      = d_tok;
        actual_depth  = j + 1;
    }
    const double t1 = now_ms();

    if (actual_depth <= 0) {
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, true);
        if (use_grammar) {
            float* lptr = static_cast<float*>(runner_->scratch().logits.host_ptr);
            if (!grammar_->is_dormant(grammar_state_)) {
                grammar_->apply_mask_f32(grammar_state_, lptr, cfg.vocab_size);
                next_tok = sample_from_logits(lptr, cfg.vocab_size, gen, rng_state);
            } else if (gen.temperature > 0.0f) {
                next_tok = sample_from_logits(lptr, cfg.vocab_size, gen, rng_state);
            }
            const uint64_t ngs = grammar_->advance(grammar_state_, next_tok);
            if (ngs != GrammarConstraint::kInvalidState) grammar_state_ = ngs;
        } else if (gen.temperature > 0.0f) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          cfg.vocab_size, gen, rng_state);
        }
        out_tokens[0]            = next_tok;
        last_step_logit_rows_[0] = 0;
        return 1;
    }

    return verify_chain(cur_token, pos, draft_toks, draft_p, actual_depth,
                        /*is_lookup=*/false, /*is_dflash2=*/false, t1 - t0, gen, rng_state,
                        out_tokens, out_first_logits);
}

int32_t MtpSpeculator::step_nemochonk_gated(int32_t cur_token,
                                            int32_t pos,
                                            const strix_gen_params_t& gen,
                                            uint64_t* rng_state,
                                            int32_t* out_tokens,
                                            int32_t max_out,
                                            float* out_first_logits) {
    const auto& cfg = runner_->config();

    int32_t d1a = 0, d1b = 0;
    float p1 = 0.0f, p2 = 0.0f;
    const double t0 = now_ms();
    const bool ok1 = runner_->mtp_draft_step(cur_token, pos, /*h_in=*/0, /*h_out=*/1, &d1a, &d1b, &p1, &p2);
    double t1 = now_ms();

    // 1. Confidence Bailout (Eigenswarm cand_r12_a30 TauSkipToSingleB1 ~0.185):
    //    Since blk.40 draft cost is already sunk, only bail out when confidence p1 < 0.20f.
    if (!ok1 || p1 < 0.20f) {
        const double tv0 = now_ms();
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, true);
        if (next_tok < 0) return -1;
        if (gen.temperature > 0.0f) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          cfg.vocab_size, gen, rng_state);
        }
        const double tv1 = now_ms();
        out_tokens[0]            = next_tok;
        last_step_logit_rows_[0] = 0;
        stats_.rounds += 1;
        stats_.emitted_tokens += 1;
        stats_.draft_ms += (t1 - t0);
        stats_.verify_ms += (tv1 - tv0);
        return 1;
    }

    // 2. Conditional Depth-2 Chain: draft step 2 when p1 >= 0.90, and only commit B=3 verify
    //    if joint confidence p1 * d2p1 >= 0.55; otherwise fall through to B=2 verify on d1a.
    if (runner_->options().mtp_depth >= 2 && p1 >= 0.90f && max_out >= 3 && (pos + 2) < cfg.max_seq_len) {
        int32_t d2a = 0;
        float d2p1 = 0.0f;
        const bool ok2 = runner_->mtp_draft_step(d1a, pos + 1, /*h_in=*/1, /*h_out=*/2, &d2a, nullptr, &d2p1, nullptr);
        t1 = now_ms();
        if (ok2 && (p1 * d2p1) >= 0.55f) {
            const int32_t drafts[2] = {d1a, d2a};
            const float probs[2]    = {std::max(p1, 1e-6f), std::max(d2p1, 1e-6f)};
            return verify_chain(cur_token, pos, drafts, probs, 2,
                                /*is_lookup=*/false, /*is_dflash2=*/false, t1 - t0, gen, rng_state,
                                out_tokens, out_first_logits);
        }
    }

    // 3. Genuine 2-Way Tie Width-2 Tree-3 [cur, d1a, d1b] for greedy decoding
    if (gen.temperature <= 0.0f && d1b != d1a && max_out >= 2 && p2 >= 0.32f) {
        const int32_t tokens[3]   = {cur_token, d1a, d1b};
        const int32_t parents[3]  = {-1, 0, 0};
        const int32_t node_pos[3] = {pos, pos + 1, pos + 1};

        const double tv0 = now_ms();
        if (!runner_->forward_verify_tree(tokens, parents, node_pos, 3, pos, true)) {
            return -1;
        }
        const double tv1 = now_ms();

        const float* all_logits    = static_cast<const float*>(runner_->scratch().logits.host_ptr);
        const uint32_t* gpu_argmax = static_cast<const uint32_t*>(runner_->scratch().argmax_out.host_ptr);
        if (out_first_logits) {
            std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }

        const int32_t t1_tok = static_cast<int32_t>(gpu_argmax[0]);
        int32_t accept_nodes[2] = {0, 0};
        int32_t n_commit = 1;
        int32_t n_emitted = 0;
        last_step_logit_rows_[n_emitted] = 0;
        out_tokens[n_emitted++] = t1_tok;

        if (!runner_->tokenizer().is_stop_token(t1_tok) && n_emitted < max_out) {
            if (t1_tok == d1a) {
                accept_nodes[n_commit++] = 1;
                last_step_logit_rows_[n_emitted] = 1;
                out_tokens[n_emitted++] = static_cast<int32_t>(gpu_argmax[1]);
            } else if (t1_tok == d1b) {
                accept_nodes[n_commit++] = 2;
                last_step_logit_rows_[n_emitted] = 2;
                out_tokens[n_emitted++] = static_cast<int32_t>(gpu_argmax[2]);
            }
        }

        if (!runner_->commit_verify_path(tokens, accept_nodes, n_commit, pos)) {
            return -1;
        }
        const double tv2 = now_ms();
        runner_->set_mtp_kv_pos(pos + n_commit);

        stats_.rounds          += 1;
        stats_.drafted_tokens  += 1;
        stats_.accepted_tokens += (n_commit - 1);
        stats_.emitted_tokens  += n_emitted;
        stats_.mtp_rounds      += 1;
        stats_.mtp_drafted     += 1;
        stats_.mtp_accepted    += (n_commit - 1);
        stats_.blk40_rounds    += 1;
        stats_.blk40_drafted   += 1;
        stats_.blk40_accepted  += (n_commit - 1);
        stats_.blk40_emitted   += n_emitted;
        stats_.draft_ms        += (t1 - t0);
        stats_.verify_ms       += (tv1 - tv0);
        stats_.commit_ms       += (tv2 - tv1);
        return n_emitted;
    }

    // 4. Default Depth-1 Verify (B=2)
    const int32_t drafts[1] = {d1a};
    const float probs[1]    = {std::max(p1, 1e-6f)};
    return verify_chain(cur_token, pos, drafts, probs, 1,
                        /*is_lookup=*/false, /*is_dflash2=*/false, t1 - t0, gen, rng_state,
                        out_tokens, out_first_logits);
}

int32_t MtpSpeculator::step_tree5(int32_t cur_token,
                                  int32_t pos,
                                  const strix_gen_params_t& gen,
                                  uint64_t* rng_state,
                                  int32_t* out_tokens,
                                  int32_t max_out,
                                  float* out_first_logits) {
    // 5-Node Width-2 Depth-3 Branching Tree (1 -> 2 -> 2):
    //   Node 0: cur_token (parent = -1, pos = pos)
    //   Node 1: d1a       (parent =  0, pos = pos + 1)  [top-1 of MTP step 1]
    //   Node 2: d1b       (parent =  0, pos = pos + 1)  [top-2 of MTP step 1]
    //   Node 3: d2a       (parent =  1, pos = pos + 2)  [top-1 continuation of d1a]
    //   Node 4: d2b       (parent =  2, pos = pos + 2)  [top-1 continuation of d1b]
    // Only 3 cheap shortlisted MTP steps -> 1 single K=5 TreeWY verify pass!
    const auto& cfg = runner_->config();

    int32_t d1a = 0, d1b = 0, d2a = 0, d2b = 0;
    const double t0 = now_ms();

    // Step 1: node 0 (h in slot 0) -> top-2 [d1a, d1b], saves updated h into slot 1
    if (!runner_->mtp_draft_step(cur_token, pos, /*h_in=*/0, /*h_out=*/1, &d1a, &d1b)) {
        return step_chain(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
    }
    // Step 2: branch A (d1a, h in slot 1) -> d2a (writes temp h to slot 2)
    runner_->mtp_draft_step(d1a, pos + 1, /*h_in=*/1, /*h_out=*/2, &d2a, nullptr);
    // Step 3: branch B (d1b, h in slot 1) -> d2b (writes temp h to slot 3)
    runner_->mtp_draft_step(d1b, pos + 1, /*h_in=*/1, /*h_out=*/3, &d2b, nullptr);

    const double t1 = now_ms();

    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    DraftTree tree{};
    tree.num_nodes          = 5;
    tree.token_ids[0]       = cur_token;
    tree.token_ids[1]       = d1a;
    tree.token_ids[2]       = d1b;
    tree.token_ids[3]       = d2a;
    tree.token_ids[4]       = d2b;
    tree.parent_idx[0]      = -1;
    tree.parent_idx[1]      = 0;
    tree.parent_idx[2]      = 0;
    tree.parent_idx[3]      = 1;
    tree.parent_idx[4]      = 2;
    std::fill_n(tree.draft_probs, 5, 1.0f);
    if (use_grammar) {
        tree.has_grammar_states = true;
        tree.grammar_states[0]  = grammar_state_;
        for (int32_t ni = 1; ni < tree.num_nodes; ++ni) {
            const uint64_t pgs = tree.grammar_states[tree.parent_idx[ni]];
            tree.grammar_states[ni] = (pgs != GrammarConstraint::kInvalidState)
                ? grammar_->advance(pgs, tree.token_ids[ni])
                : GrammarConstraint::kInvalidState;
        }
    }
    tree.rebuild_masks();

    int32_t node_pos[DraftTree::kMaxNodes] = {};
    tree.fill_node_positions(pos, node_pos);

    if (!runner_->forward_verify_tree(tree.token_ids, tree.parent_idx, node_pos, tree.num_nodes, pos, /*compute_full_lmhead=*/true)) {
        return -1;
    }
    const double t2 = now_ms();

    float* all_logits          = static_cast<float*>(runner_->scratch().logits.host_ptr);
    const uint32_t* gpu_argmax = static_cast<const uint32_t*>(runner_->scratch().argmax_out.host_ptr);
    if (out_first_logits) {
        std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }

    int32_t target_toks[DraftTree::kMaxNodes] = {};
    for (int32_t ni = 0; ni < tree.num_nodes; ++ni) {
        float* row_l = all_logits + static_cast<size_t>(ni) * cfg.vocab_size;
        const bool node_masked = use_grammar && tree.grammar_states[ni] != GrammarConstraint::kInvalidState &&
                                 !grammar_->is_dormant(tree.grammar_states[ni]);
        if (node_masked) {
            grammar_->apply_mask_f32(tree.grammar_states[ni], row_l, cfg.vocab_size);
        }
        if (gen.temperature <= 0.0f) {
            target_toks[ni] = node_masked
                ? avx512::sample_greedy(row_l, cfg.vocab_size, nullptr)
                : static_cast<int32_t>(gpu_argmax[ni]);
        } else {
            target_toks[ni] = sample_from_logits(row_l, cfg.vocab_size, gen, rng_state);
        }
    }

    const TreeVerifyPathResult path_res = find_longest_accepted_path(
        tree, target_toks, max_out,
        [&](int32_t tok) { return runner_->tokenizer().is_stop_token(tok); });
    const int32_t n_commit  = path_res.path_len;
    const int32_t n_emitted = path_res.emitted_len;
    for (int32_t i = 0; i < n_emitted; ++i) {
        out_tokens[i]            = path_res.emitted_tokens[i];
        last_step_logit_rows_[i] = path_res.path_indices[i];
    }
    if (use_grammar && n_commit > 0 && n_emitted > 0) {
        const uint64_t base_gs = tree.grammar_states[path_res.path_indices[n_commit - 1]];
        if (base_gs != GrammarConstraint::kInvalidState) {
            const uint64_t ngs = grammar_->advance(base_gs, path_res.emitted_tokens[n_emitted - 1]);
            if (ngs != GrammarConstraint::kInvalidState) grammar_state_ = ngs;
        }
    }

    if (!runner_->commit_verify_path(tree.token_ids, path_res.path_indices, n_commit, pos)) {
        return -1;
    }
    const double t3 = now_ms();

    runner_->set_mtp_kv_pos(pos + n_commit);

    stats_.rounds          += 1;
    stats_.drafted_tokens  += 2; // depth-2 effective tree path
    stats_.accepted_tokens += (n_commit - 1);
    stats_.emitted_tokens  += n_emitted;
    stats_.mtp_rounds      += 1;
    stats_.mtp_drafted     += 2;
    stats_.mtp_accepted    += (n_commit - 1);
    stats_.blk40_rounds    += 1;
    stats_.blk40_drafted   += 2;
    stats_.blk40_accepted  += (n_commit - 1);
    stats_.blk40_emitted   += n_emitted;
    stats_.draft_ms        += (t1 - t0);
    stats_.verify_ms       += (t2 - t1);
    stats_.commit_ms       += (t3 - t2);

    const float tree_acc = static_cast<float>(n_commit - 1) / 2.0f;
    ema_accept_ = 0.75f * ema_accept_ + 0.25f * tree_acc;
    hybrid_router_.record_mtp_pass(pos, n_emitted);
    if (ema_accept_ < 0.25f) {
        if (++ar_low_streak_ >= 8) {
            ar_cooldown_rem_ = 16;
            ar_low_streak_   = 0;
        }
    } else {
        ar_low_streak_ = 0;
    }

    return n_emitted;
}

// ============================================================================
// StrixEngineImpl::generate (shared by strix_c_api, strix-bench, strix-serve)
// ============================================================================
int32_t StrixEngineImpl::generate(const int32_t* prompt_tokens,
                                  int32_t n_prompt,
                                  const strix_gen_params_t& gen,
                                  strix_token_cb_t callback,
                                  void* user_data,
                                  strix_metrics_t* out_metrics,
                                  const LogprobConfig* lp_cfg,
                                  TokenLogprobCallback lp_cb,
                                  void* lp_ud) {
    if (!prompt_tokens || n_prompt <= 0) return -1;
    if (runner.is_device_lost()) return -2;

    const bool want_logprobs = (lp_cfg && lp_cfg->enabled && lp_cb != nullptr);
    const int32_t lp_top_k   = want_logprobs ? LogprobConfig::clamp_top_k(lp_cfg->top_logprobs) : 0;
    struct ForceFullLmGuard {
        MtpSpeculator& spec;
        Qwen4Runner&   qrunner;
        explicit ForceFullLmGuard(MtpSpeculator& s, Qwen4Runner& r, bool force_lm, bool suppress_eb)
            : spec(s), qrunner(r) {
            spec.set_force_full_lmhead(force_lm);
            qrunner.set_suppress_exact_bithead(suppress_eb);
        }
        ~ForceFullLmGuard() {
            spec.set_force_full_lmhead(false);
            qrunner.set_suppress_exact_bithead(false);
        }
    } lm_guard(speculator, runner, want_logprobs, want_logprobs || (gen.temperature > 0.0f));
    TokenLogprobRecord lp_rec{};

    speculator.reset_stats();
    rng_state = gen.seed != 0 ? gen.seed : 0x9E3779B97F4A7C15ULL;

    const double t_p0 = now_ms();
    const uint8_t active_steer_tag = runner.prefix_steer_tag();
    int32_t cached_n = 0;
    if (enable_prefix_cache) {
        cached_n = runner.try_restore_prefix(prompt_tokens, n_prompt, static_cast<int32_t>(active_steer_tag));
    }
    if (cached_n == 0) {
        runner.reset();
    }
    last_cache_n = cached_n;

    const int32_t eval_n = n_prompt - cached_n;
    if (eval_n == 0) {
        // Exact-length match (L == n_prompt): end-state already restored; recompute logits when
        // stochastic sampling OR logprobs are requested so prefill_logits are never stale.
        if (gen.temperature > 0.0f || want_logprobs) {
            if (!runner.eval_lm_head_from_final_hidden(nullptr)) {
                return -1;
            }
        }
    } else {
        // Near-tail / previous-message-boundary prefix checkpointing + PROMPT_CACHE_TAIL:
        // Save a boundary checkpoint right before the last user/tool turn (2nd-to-last <|im_start|>)
        // and an evictable tail checkpoint near prompt end (n_prompt - 128) on long prompts.
        int32_t prev_boundary = 0;
        if (enable_prefix_cache && n_prompt >= 48) {
            const int32_t im_start = runner.tokenizer().im_start_id();
            if (im_start >= 0) {
                int32_t gen_start = n_prompt;
                for (int32_t i = n_prompt - 1; i >= std::max<int32_t>(0, n_prompt - 16); --i) {
                    if (prompt_tokens[i] == im_start) {
                        gen_start = i;
                        break;
                    }
                }
                for (int32_t i = gen_start - 1; i >= 16; --i) {
                    if (prompt_tokens[i] == im_start) {
                        prev_boundary = i;
                        break;
                    }
                }
            } else if (runner.tokenizer().is_nemochonk()) {
                int32_t inst_id = -1;
                int32_t tool_id = -1;
                {
                    auto v = runner.tokenizer().encode("[INST]", true);
                    if (v.size() == 1) inst_id = v[0];
                    auto vt = runner.tokenizer().encode("[TOOL_RESULTS]", true);
                    if (vt.size() == 1) tool_id = vt[0];
                }
                for (int32_t i = n_prompt - 2; i >= 16; --i) {
                    if ((inst_id >= 0 && prompt_tokens[i] == inst_id) ||
                        (tool_id >= 0 && prompt_tokens[i] == tool_id)) {
                        prev_boundary = i;
                        break;
                    }
                }
            }
            if (prev_boundary == 0 && n_prompt >= 4096) {
                prev_boundary = n_prompt - 512;
            }
        }

        int32_t tail_boundary = 0;
        if (enable_prefix_cache && (n_prompt - std::max(cached_n, prev_boundary)) >= 512) {
            const int32_t cand_tail = n_prompt - 128;
            if (cand_tail > std::max(cached_n, prev_boundary) + 64) {
                tail_boundary = cand_tail;
            }
        }

        int32_t cursor = cached_n;
        if (prev_boundary > cursor && (n_prompt - prev_boundary) >= 16) {
            if (!runner.prefill(prompt_tokens + cursor, prev_boundary - cursor, cursor, nullptr, /*compute_logits=*/false, prefill_coord_hook)) {
                return -1;
            }
            runner.save_prefix_checkpoint(/*is_boundary=*/true, /*has_end_state=*/false, static_cast<int32_t>(active_steer_tag));
            if (prefill_coord_hook && prefill_coord_hook->on_chunk_progress) {
                prefill_coord_hook->on_chunk_progress(runner.current_pos(), /*saved_ckpt=*/true);
            }
            cursor = prev_boundary;
        }
        if (tail_boundary > cursor && (n_prompt - tail_boundary) >= 64) {
            if (!runner.prefill(prompt_tokens + cursor, tail_boundary - cursor, cursor, nullptr, /*compute_logits=*/false, prefill_coord_hook)) {
                return -1;
            }
            runner.save_prefix_checkpoint(/*is_boundary=*/false, /*has_end_state=*/false, static_cast<int32_t>(active_steer_tag));
            if (prefill_coord_hook && prefill_coord_hook->on_chunk_progress) {
                prefill_coord_hook->on_chunk_progress(runner.current_pos(), /*saved_ckpt=*/true);
            }
            cursor = tail_boundary;
        }
        if (!runner.prefill(prompt_tokens + cursor, n_prompt - cursor, cursor, nullptr, /*compute_logits=*/true, prefill_coord_hook)) {
            return -1;
        }
    }
    const double t_p1 = now_ms();

    // Save pre-assistant checkpoint (L_prompt) as boundary + end-state so Turn 2 w/ stripped <think> OR exact replay hits!
    if (enable_prefix_cache && n_prompt >= 32) {
        runner.save_prefix_checkpoint(/*is_boundary=*/true, /*has_end_state=*/true, static_cast<int32_t>(active_steer_tag));
    }
    if (prefill_coord_hook && prefill_coord_hook->on_chunk_progress) {
        prefill_coord_hook->on_chunk_progress(n_prompt, /*saved_ckpt=*/true);
    }

    // Populate O(1) Prompt-Lookup suffix index from the full prompt (0 GPU cost, < 0.1 ms on Zen 5!)
    speculator.reset_context(prompt_tokens, n_prompt);

    // Sample first generated token from prefill's final logits
    const auto& cfg = runner.config();
    float* prefill_logits = static_cast<float*>(runner.scratch().logits.host_ptr);
    const bool use_grammar = (grammar != nullptr);
    if (use_grammar) {
        grammar->reset_session_states();
        grammar_state = grammar->initial_state();
        if (!grammar->is_dormant(grammar_state)) {
            grammar->apply_mask_f32(grammar_state, prefill_logits, cfg.vocab_size);
        }
    } else {
        grammar_state = GrammarConstraint::kInvalidState;
    }
    int32_t cur_tok = (gen.temperature <= 0.0f)
        ? ((use_grammar && !grammar->is_dormant(grammar_state))
            ? avx512::sample_greedy(prefill_logits, cfg.vocab_size, nullptr)
            : static_cast<int32_t>(*static_cast<const uint32_t*>(runner.scratch().argmax_out.host_ptr)))
        : avx512::sample_top_k_top_p(prefill_logits, cfg.vocab_size, gen.temperature,
                                     gen.top_k > 0 ? gen.top_k : 20,
                                     gen.top_p > 0.0f ? gen.top_p : 0.95f,
                                     &rng_state);
    if (use_grammar) {
        const uint64_t next_gs = grammar->advance(grammar_state, cur_tok);
        if (next_gs != GrammarConstraint::kInvalidState) {
            grammar_state = next_gs;
        }
        speculator.set_grammar(grammar, grammar_state);
    } else {
        speculator.set_grammar(nullptr, GrammarConstraint::kInvalidState);
    }

    int32_t generated = 0;
    const int32_t max_tokens = gen.max_tokens > 0 ? gen.max_tokens : 128;

    auto resolve_think_budget = [](int32_t req_budget, int32_t max_tok) -> int32_t {
        if (req_budget == 0) return 0;
        if (req_budget < 0) {
            if (max_tok <= 1) return 0;
            const int32_t reserve = (max_tok > 256)
                ? std::min<int32_t>(256, max_tok / 4)
                : std::max<int32_t>(1, max_tok / 3);
            const int32_t share = std::max<int32_t>(1, static_cast<int32_t>(max_tok * 0.65));
            return std::max<int32_t>(1, std::min<int32_t>(share, max_tok - reserve));
        }
        return req_budget;
    };

    const int32_t resolved_think_budget = resolve_think_budget(gen.max_think_tokens, max_tokens);
    int32_t think_id     = runner.tokenizer().is_nemochonk()
                             ? runner.tokenizer().think_start_id()
                             : runner.tokenizer().piece_to_id("<think>");
    int32_t end_think_id = runner.tokenizer().is_nemochonk()
                             ? runner.tokenizer().think_end_id()
                             : runner.tokenizer().piece_to_id("</think>");
    const char* think_open_str  = runner.tokenizer().is_nemochonk() ? "[THINK]" : "<think>";
    const char* think_close_str = runner.tokenizer().is_nemochonk() ? "[/THINK]" : "</think>";
    if (think_id < 0) {
        const auto ids = runner.tokenizer().encode(think_open_str, true);
        if (ids.size() == 1) think_id = ids[0];
    }
    if (end_think_id < 0) {
        const auto ids = runner.tokenizer().encode(think_close_str, true);
        if (ids.size() == 1) end_think_id = ids[0];
    }

    bool in_think = false;
    if (think_id >= 0 && end_think_id >= 0) {
        for (int32_t i = 0; i < n_prompt; ++i) {
            if (prompt_tokens[i] == think_id) {
                in_think = true;
            } else if (prompt_tokens[i] == end_think_id) {
                in_think = false;
            }
        }
    } else if (resolved_think_budget > 0) {
        const std::string prompt_txt = runner.tokenizer().decode(prompt_tokens, static_cast<size_t>(n_prompt), false);
        const size_t last_open  = prompt_txt.rfind(think_open_str);
        const size_t last_close = prompt_txt.rfind(think_close_str);
        if (last_open != std::string::npos && (last_close == std::string::npos || last_open > last_close)) {
            in_think = true;
        }
    }
    int32_t think_toks         = 0;
    bool    forced_think_close = false;

    std::vector<int32_t> turn_emitted;
    turn_emitted.reserve(static_cast<size_t>(std::min<int32_t>(max_tokens, 4096)));

    auto emit_one = [&](int32_t tok) -> bool {
        if (runner.tokenizer().is_stop_token(tok)) {
            return false;
        }
        ++generated;
        turn_emitted.push_back(tok);
        if (!forced_think_close && resolved_think_budget > 0) {
            if (think_id >= 0 && tok == think_id) {
                in_think   = true;
                think_toks = 0;
            } else if (end_think_id >= 0 && tok == end_think_id) {
                in_think = false;
            } else if (in_think) {
                ++think_toks;
            }
        }
        if (callback) {
            std::string piece = runner.tokenizer().decode_token(tok, /*skip_special=*/false);
            if (callback(tok, piece.c_str(), user_data) != 0) {
                return false;
            }
        }
        return generated < max_tokens;
    };

    const double t_d0 = now_ms();
    if (want_logprobs && !runner.tokenizer().is_stop_token(cur_tok)) {
        if (compute_token_logprobs(prefill_logits, cfg.vocab_size, cur_tok, lp_top_k, &lp_rec)) {
            lp_cb(lp_rec, lp_ud);
        }
    }
    bool keep_going = emit_one(cur_tok);
    speculator.push_context_token(cur_tok);
    if (round_flush_cb) round_flush_cb(round_flush_ud);
    int32_t pos = n_prompt;
    int32_t emitted_buf[DraftTree::kMaxNodes] = {};

    auto maybe_force_close_think = [&]() {
        if (!keep_going || forced_think_close || !in_think || resolved_think_budget <= 0 ||
            think_toks < resolved_think_budget || pos >= cfg.max_seq_len - 8) {
            return;
        }
        forced_think_close = true;
        in_think           = false;

        std::vector<int32_t> close_ids;
        if (end_think_id >= 0) {
            if (runner.tokenizer().is_nemochonk()) {
                close_ids.push_back(end_think_id);
            } else {
                auto pfx = runner.tokenizer().encode("\n", false);
                auto sfx = runner.tokenizer().encode("\n\n", false);
                close_ids.reserve(pfx.size() + 1 + sfx.size());
                close_ids.insert(close_ids.end(), pfx.begin(), pfx.end());
                close_ids.push_back(end_think_id);
                close_ids.insert(close_ids.end(), sfx.begin(), sfx.end());
            }
        } else {
            close_ids = runner.tokenizer().encode(runner.tokenizer().is_nemochonk() ? "[/THINK]" : "\n</think>\n\n", true);
        }

        const bool close_empty = close_ids.empty();
        int32_t next_after = runner.forward_single(cur_tok, pos, nullptr, close_empty);
        ++pos;
        if (next_after < 0) {
            keep_going = false;
            return;
        }

        for (size_t c = 0; c < close_ids.size(); ++c) {
            if (!keep_going || pos >= cfg.max_seq_len - 8) {
                break;
            }
            const int32_t ctok = close_ids[c];
            keep_going = emit_one(ctok);
            speculator.push_context_token(ctok);
            const bool is_last_close = (c + 1 == close_ids.size());
            if (!keep_going) {
                break;
            }
            next_after = runner.forward_single(ctok, pos, nullptr, is_last_close);
            ++pos;
            if (next_after < 0) {
                keep_going = false;
                break;
            }
            if (is_last_close) {
                cur_tok = (gen.temperature <= 0.0f)
                    ? next_after
                    : avx512::sample_top_k_top_p(
                          static_cast<const float*>(runner.scratch().logits.host_ptr),
                          cfg.vocab_size,
                          gen.temperature,
                          gen.top_k > 0 ? gen.top_k : 20,
                          gen.top_p > 0.0f ? gen.top_p : 0.95f,
                          &rng_state);
                keep_going = emit_one(cur_tok);
                speculator.push_context_token(cur_tok);
            }
        }
        if (round_flush_cb) round_flush_cb(round_flush_ud);
    };

    maybe_force_close_think();

    while (keep_going && pos < cfg.max_seq_len - 8) {
        const int32_t rem = max_tokens - generated;
        int32_t step_max_out = std::min<int32_t>(DraftTree::kMaxNodes, rem + 1);
        if (in_think && !forced_think_close && resolved_think_budget > 0) {
            step_max_out = std::min<int32_t>(step_max_out, std::max<int32_t>(1, resolved_think_budget - think_toks));
        }
        const int32_t n_got = speculator.step(cur_tok, pos, gen, &rng_state,
                                              emitted_buf, step_max_out, nullptr);
        if (n_got <= 0) break;

        for (int32_t i = 0; i < n_got; ++i) {
            cur_tok = emitted_buf[i];
            if (want_logprobs && !runner.tokenizer().is_stop_token(cur_tok)) {
                const int32_t lrow = std::clamp<int32_t>(speculator.last_step_logit_rows()[i], 0, DraftTree::kMaxNodes - 1);
                const float* row_l = static_cast<const float*>(runner.scratch().logits.host_ptr)
                                   + static_cast<size_t>(lrow) * static_cast<size_t>(cfg.vocab_size);
                if (compute_token_logprobs(row_l, cfg.vocab_size, cur_tok, lp_top_k, &lp_rec)) {
                    lp_cb(lp_rec, lp_ud);
                }
            }
            keep_going = emit_one(cur_tok);
            speculator.push_context_token(cur_tok);
            if (!keep_going) break;
        }
        if (round_flush_cb) round_flush_cb(round_flush_ud);
        pos = runner.current_pos();
        maybe_force_close_think();
    }
    const double t_d1 = now_ms();
    if (runner.is_device_lost()) return -2;

    // Seed rolling cross-turn prompt-lookup pool with prompt tail (up to 2048 tokens) + this turn's generated tokens.
    if (speculator.prompt_lookup_enabled()) {
        if (prompt_tokens && n_prompt > 0) {
            const int32_t tail_n = std::min<int32_t>(n_prompt, 2048);
            speculator.append_cross_turn_tokens(prompt_tokens + (n_prompt - tail_n), tail_n);
        }
        if (!turn_emitted.empty()) {
            speculator.append_cross_turn_tokens(turn_emitted.data(), static_cast<int32_t>(turn_emitted.size()));
        }
    }

    // Save post-generation checkpoint (L_turn_end, non-boundary) so verbatim continuations cache Turn-1 output
    // without ever evicting the session's pre-thinking L_prompt boundary checkpoint!
    if (enable_prefix_cache && runner.current_pos() > n_prompt && runner.current_pos() >= 32) {
        runner.save_prefix_checkpoint(/*is_boundary=*/false, /*has_end_state=*/false, static_cast<int32_t>(active_steer_tag));
    }

    if (out_metrics) {
        out_metrics->prompt_tokens       = n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = t_p1 - t_p0;
        out_metrics->decode_ms           = t_d1 - t_d0;
        out_metrics->prefill_tok_per_sec = (t_p1 > t_p0) ? (1000.0 * eval_n / (t_p1 - t_p0)) : 0.0;
        out_metrics->decode_tok_per_sec  = (t_d1 > t_d0 && generated > 1)
                                             ? (1000.0 * (generated - 1) / (t_d1 - t_d0))
                                             : 0.0;
        out_metrics->mtp_accept_rate     = speculator.stats().accept_rate();
        out_metrics->mtp_mean_accept_len = speculator.stats().mean_accept_len();
        out_metrics->mtp_rounds          = speculator.stats().rounds;
        out_metrics->mtp_accepted_tokens = speculator.stats().accepted_tokens;
    }

    return generated;
}

// ============================================================================
// MtpDrafterAdapter — ISpeculativeDrafter over Qwen4Runner::mtp_draft_step
// Supports linear chains and branching DraftTrees up to DraftTree::kMaxNodes = 16.
// ============================================================================
void MtpDrafterAdapter::reset() {
    last_pos_ = runner_ ? runner_->current_pos() : 0;
}

bool MtpDrafterAdapter::draft_tree(void* /*cmd_buf*/,
                                   const SpeculativeTargetView& /*view*/,
                                   int32_t anchor_tok,
                                   int32_t start_pos,
                                   int32_t max_nodes,
                                   DraftTree* out_tree) {
    if (!out_tree) return false;
    const int32_t cap_nodes = std::clamp<int32_t>(max_nodes, 1, DraftTree::kMaxNodes);
    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    out_tree->num_nodes          = 1;
    out_tree->token_ids[0]       = anchor_tok;
    out_tree->parent_idx[0]      = -1;
    out_tree->draft_probs[0]     = 1.0f;
    out_tree->has_grammar_states = use_grammar;
    out_tree->grammar_states[0]  = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
    out_tree->rebuild_masks();
    last_pos_ = start_pos;

    if (cap_nodes == 1) return true;
    if (!runner_ || !runner_->weights().has_mtp_layer) return false;

    const int32_t h_slots = std::max<int32_t>(4, runner_->config().max_verify_k);
    if (branch_width_ <= 1 || cap_nodes == 2) {
        int32_t prev_tok = anchor_tok;
        uint64_t cur_gs  = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
        for (int32_t d = 0; d < cap_nodes - 1; ++d) {
            int32_t top1 = 0;
            float   p1   = 1.0f;
            if (!runner_->mtp_draft_step(prev_tok, start_pos + d,
                                         /*h_in_slot=*/0, /*h_out_slot=*/0,
                                         &top1, nullptr, &p1, nullptr)) {
                break;
            }
            uint64_t next_gs = GrammarConstraint::kInvalidState;
            if (use_grammar) {
                next_gs = grammar_->advance(cur_gs, top1);
                if (next_gs == GrammarConstraint::kInvalidState) break;
            }
            const int32_t idx = out_tree->num_nodes++;
            out_tree->token_ids[idx]      = top1;
            out_tree->parent_idx[idx]     = idx - 1;
            out_tree->draft_probs[idx]    = std::max(p1, 1e-6f);
            out_tree->grammar_states[idx] = next_gs;
            prev_tok = top1;
            cur_gs   = next_gs;
        }
        return out_tree->rebuild_masks() && out_tree->num_nodes > 1;
    }

    // BFS multi-branch tree expansion up to cap_nodes (<= 16)
    struct QueueNode {
        int32_t  node_idx;
        int32_t  depth;
        int32_t  h_slot;
        uint64_t gstate;
    };
    QueueNode queue[DraftTree::kMaxNodes]{};
    int32_t q_head = 0;
    int32_t q_tail = 0;
    queue[q_tail++] = {0, 0, 0, use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState};
    int32_t next_h_slot = 1;

    while (q_head < q_tail && out_tree->num_nodes < cap_nodes) {
        const QueueNode cur = queue[q_head++];
        const int32_t step_pos = start_pos + cur.depth;
        if (step_pos >= runner_->config().max_seq_len) continue;

        const int32_t rem_slots = cap_nodes - out_tree->num_nodes;
        const bool want_two = (branch_width_ >= 2) && (rem_slots >= 2) && (cur.depth <= 2);
        int32_t d1 = 0, d2 = 0;
        float   p1 = 1.0f, p2 = 0.0f;
        const int32_t out_slot = (next_h_slot < h_slots) ? next_h_slot : (h_slots - 1);
        if (!runner_->mtp_draft_step(out_tree->token_ids[cur.node_idx],
                                     step_pos,
                                     cur.h_slot,
                                     out_slot,
                                     &d1,
                                     want_two ? &d2 : nullptr,
                                     &p1,
                                     want_two ? &p2 : nullptr)) {
            continue;
        }
        if (next_h_slot < h_slots) ++next_h_slot;

        uint64_t gs1 = GrammarConstraint::kInvalidState;
        const bool d1_ok = !use_grammar || ((gs1 = grammar_->advance(cur.gstate, d1)) != GrammarConstraint::kInvalidState);
        if (d1_ok && out_tree->num_nodes < cap_nodes) {
            const int32_t idx1 = out_tree->num_nodes++;
            out_tree->token_ids[idx1]      = d1;
            out_tree->parent_idx[idx1]     = cur.node_idx;
            out_tree->draft_probs[idx1]    = std::max(p1, 1e-6f);
            out_tree->grammar_states[idx1] = gs1;
            if (out_tree->num_nodes < cap_nodes && out_slot != 0) {
                queue[q_tail++] = {idx1, cur.depth + 1, out_slot, gs1};
            }
        }

        if (want_two && d2 != d1 && p2 >= 0.15f && out_tree->num_nodes < cap_nodes) {
            uint64_t gs2 = GrammarConstraint::kInvalidState;
            const bool d2_ok = !use_grammar || ((gs2 = grammar_->advance(cur.gstate, d2)) != GrammarConstraint::kInvalidState);
            if (d2_ok) {
                const int32_t idx2 = out_tree->num_nodes++;
                out_tree->token_ids[idx2]      = d2;
                out_tree->parent_idx[idx2]     = cur.node_idx;
                out_tree->draft_probs[idx2]    = std::max(p2, 1e-6f);
                out_tree->grammar_states[idx2] = gs2;
                if (out_tree->num_nodes < cap_nodes && out_slot != 0) {
                    queue[q_tail++] = {idx2, cur.depth + 1, out_slot, gs2};
                }
            }
        }
    }

    return out_tree->rebuild_masks() && out_tree->num_nodes > 1;
}

void MtpDrafterAdapter::commit_accepted(void* /*cmd_buf*/, int32_t accepted_len, const int32_t* /*path_indices*/) {
    if (!runner_ || accepted_len <= 0) return;
    runner_->set_mtp_kv_pos(std::max(runner_->mtp_kv_pos(), last_pos_ + accepted_len));
}

void MtpDrafterAdapter::rollback_state(uint32_t new_pos) {
    last_pos_ = static_cast<int32_t>(new_pos);
    if (runner_) {
        runner_->set_mtp_kv_pos(static_cast<int32_t>(new_pos));
    }
}

} // namespace strix
