#pragma once

#include "strix/strix_api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

class Qwen4Tokenizer;

// ============================================================================
// Pillar 25: Speculative-Safe Zero-Overhead Grammar Decoding Engine
//
// Provides:
//  - Two interchangeable backends behind one ABI:
//      1) Optional dynamic `libllguidance` binding (LoadLibraryA / dlopen)
//      2) Clean-room zero-dependency byte-level BPE FSM/PDA engine
//  - Supported grammars: JSON Schema (strict), OpenAI/Anthropic Tool-Call
//    envelopes, Regex, Compact CFGs (including built-in FlashCUA RIL &
//    unified-diff headers).
//  - Precomputed/cached packed uint32_t[(vocab+31)/32] bitmasks inside a
//    (tokenizer_id, sha256(spec + opts)) LRU cache (default capacity 64).
//  - <think>...</think> and Gemma <|channel>thought...<channel|> dormancy gate.
//  - Persistent immutable / Copy-on-Write (CoW) state handles (`uint64_t`)
//    for O(1) DraftTree branching and O(1) commit/rollback.
// ============================================================================

struct GrammarCompileResult {
    int32_t     error_code = STRIX_GRAMMAR_OK;
    std::string error_message;
};

struct GrammarCompiledProgram;
struct CompiledTokenTrie;

class GrammarConstraint {
public:
    static constexpr uint64_t kInvalidState = STRIX_GRAMMAR_INVALID_STATE;

    GrammarConstraint() = default;
    ~GrammarConstraint();

    GrammarConstraint(const GrammarConstraint&) = delete;
    GrammarConstraint& operator=(const GrammarConstraint&) = delete;

    // Compile against an explicit byte-level token table.
    // `token_lengths` may be nullptr if all `token_pieces[i]` are NUL-terminated.
    static std::unique_ptr<GrammarConstraint> compile(
        const char* spec_utf8,
        size_t spec_len,
        const char* const* token_pieces,
        const uint32_t* token_lengths,
        int32_t vocab_size,
        const strix_grammar_options_t& opts,
        GrammarCompileResult* out_result = nullptr);

    // Compile against a loaded Qwen4Tokenizer's exact byte-level token table.
    static std::unique_ptr<GrammarConstraint> compile_for_tokenizer(
        const Qwen4Tokenizer& tokenizer,
        const char* spec_utf8,
        size_t spec_len,
        const strix_grammar_options_t& opts,
        GrammarCompileResult* out_result = nullptr);

    // Fast metadata accessors
    int32_t     vocab_size() const noexcept;
    int32_t     mask_words() const noexcept;
    const char* backend_name() const noexcept;

    // Persistent immutable / CoW state handles
    strix_grammar_state_t initial_state() const noexcept;
    bool                  is_dormant(strix_grammar_state_t state) const noexcept;
    bool                  is_accepting(strix_grammar_state_t state) const noexcept;

    // Write packed uint32_t[(vocab+31)/32] bitmask for `state` into `out_mask_words`.
    // Returns STRIX_GRAMMAR_OK (0) on success, negative strix_grammar_err_t on error.
    int32_t next_mask(strix_grammar_state_t state,
                      uint32_t* out_mask_words,
                      int32_t mask_word_count);

    // Returns direct read-only pointer to cached packed uint32_t[mask_words()] bitmask
    // (or nullptr on invalid state). Zero-copy fast path for internal callers.
    const uint32_t* next_mask_ptr(strix_grammar_state_t state);

    // Fast O(1) bit check against cached bitmask for `state`.
    bool is_token_allowed(strix_grammar_state_t state, int32_t token_id);

    // Advance immutable CoW handle by one token ID (returns kInvalidState if illegal).
    // Does NOT mutate `state`: branching K paths from `state` allocates only O(1) bytes/branch.
    strix_grammar_state_t advance(strix_grammar_state_t state, int32_t token_id);

    // Apply bitmask for `state` directly to FP32 logits[0..vocab_size-1] before sampling.
    int32_t apply_mask_f32(strix_grammar_state_t state, float* logits, int32_t vocab_size);

    // Static SIMD-friendly packed bitmask application helper.
    static int32_t apply_bitmask_f32(float* logits,
                                     int32_t vocab_size,
                                     const uint32_t* mask_words,
                                     int32_t mask_word_count) noexcept;

    // Reset per-session CoW state arena to initial state (preserves compiled program & mask cache).
    void reset_session_states();

    // Diagnostics: count of CoW state nodes allocated in this session.
    size_t state_node_count() const noexcept;

    // Global compiled-grammar LRU cache controls (default capacity = 64).
    static strix_grammar_cache_stats_t cache_stats();
    static void                        cache_set_capacity(uint32_t capacity);
    static void                        cache_clear();

    // Push constant layout matching shaders/grammar_bitmask.comp (40 bytes).
    #pragma pack(push, 1)
    struct VkBitmaskPushConstants {
        uint64_t logits_addr;
        uint64_t mask_addr;
        uint32_t vocab_size;
        uint32_t vocab_stride;
        uint32_t mask_words;
        uint32_t batch;
        uint32_t flags;
        uint32_t _pad;
    };
    #pragma pack(pop)
    static_assert(sizeof(VkBitmaskPushConstants) == 40, "VkBitmaskPushConstants must match grammar_bitmask.comp");

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Internal C-ABI handle bridge helpers (used by src/strix_c_api.cpp).
GrammarConstraint*       unwrap_grammar(strix_grammar_t* g) noexcept;
const GrammarConstraint* unwrap_grammar(const strix_grammar_t* g) noexcept;
strix_grammar_t*         wrap_grammar(std::unique_ptr<GrammarConstraint> g);

} // namespace strix
