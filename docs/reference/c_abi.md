# Glacier.Engine C ABI Reference (`strix_api.h`)

`libglacier_strix.so` (and `glacier_strix.dll` on Windows) exposes a pure C ABI defined in [`include/strix/strix_api.h`](../../include/strix/strix_api.h) for native host bindings such as [`Qwen4StrixNativeModel`](https://github.com/ian-cowley/Glacier.Inference/blob/main/src/Glacier.Inference/Gpu/Strix/Qwen4StrixNativeModel.cs) in `Glacier.Inference`.

- **Library Version:** `0.2.0` (`STRIX_VERSION_MAJOR=0`, `STRIX_VERSION_MINOR=2`, `STRIX_VERSION_PATCH=0`, `STRIX_VERSION_STRING="0.2.0"`)
- **ABI Version:** `STRIX_ABI_VERSION = 3` (checked via `strix_abi_version()`, `sizeof(strix_load_params_t) == 192` on 64-bit LP64/LLP64)
- **Opaque Engine Handle:** `typedef struct strix_engine_t strix_engine_t;`

---

## 1. Configuration & Telemetry Structs

### `strix_load_params_t`

Initialize with `strix_default_load_params(&params)` before mutating fields so `struct_size` equals `sizeof(strix_load_params_t)` and defaults match the active ABI.

| Field | Type | Default / Purpose |
| :--- | :--- | :--- |
| `struct_size` | `uint32_t` | Must equal `sizeof(strix_load_params_t)` (populated by `strix_default_load_params`). |
| `device_ordinal` | `int32_t` | Vulkan GPU ordinal (`0` = primary Radeon 890M). |
| `model_gguf_path` | `const char*` | Main trunk GGUF (`UD-Q4_K_XL`, `Strix-Q4K-Hadamard`, or Tier 2 repack). |
| `engram_gguf_path` | `const char*` | Optional PLE Engram GGUF (`NULL` disables). |
| `mtp_gguf_path` | `const char*` | Optional standalone MTP GGUF (`NULL` uses embedded `blk.40`). |
| `shortlist_path` | `const char*` | Optional `16K Q4_K` shortlist sidecar (`.bin`). |
| `csv_svd_path` | `const char*` | Optional `STXCSV64` CSV-SVD exact verify sidecar. |
| `shader_dir` | `const char*` | Optional SPIR-V directory (`NULL` uses compiled default). |
| `dflash2_gguf_path` | `const char*` | Optional `DFlash2` block-diffusion drafter GGUF (`NULL` disables). |
| `cache_disk_dir` | `const char*` | Optional NVMe prefix cache directory (`NULL` or empty disables). |
| `steer_path` | `const char*` | Optional rank-1 steering binary path (`NULL` disables). |
| `max_seq_len` / `max_batch` | `int32_t` | KV cache capacity (e.g. `8192`, `32768`, `131072`) and prefill chunk size (e.g. `512`). |
| `use_mtp` / `mtp_depth` | `int32_t` | `1` enables native MTP drafting; draft depth `2..4`. |
| `use_tree_mtp` / `use_csv_svd` / `use_cpu_shortlist` | `int32_t` | `1` enables 16-node DraftTree + TreeWY, CSV-SVD verify LM head, or Zen 5 L3 shortlist. |
| `adaptive_k_threshold` / `adaptive_k_min` / `moe_spec_budget` | `float` / `int32_t` | Tier 2 controls (`1.0f` / `8` / `0` keep lossless behavior; e.g. `0.88f` / `5` / `16`). |
| `use_int8_kv` | `int32_t` | `0` = FP16 KV (default); `1` = per-64 symmetric INT8 QSA+MTP KV cache. |
| `use_engram_direct` | `int32_t` | `-1` = honor `STRIX_ENGRAM_DIRECT` env, `0` = `mmap`, `1` = direct SSD streaming. |
| `use_hadamard` | `int32_t` | `0` = auto from GGUF metadata; `1` = force online FWHT. |
| `use_prompt_lookup` / `lookup_max` | `int32_t` | `-1` = auto (ON when `use_mtp != 0`), `0` = OFF, `1` = ON; max draft tokens (`3..7`, default `6`). |
| `dflash2_q8` / `dflash2_depth` | `int32_t` | DFlash2 quant (`0`=BF16, `1`=Q8_0, `2`=Q4_K+Q8_0 default) and max verify depth (`1..7`, default `5`). |
| `use_hybrid_router` / `drafter_long_ctx` | `int32_t` | `-1` = auto (ON when DFlash2+MTP loaded), `0` = OFF, `1` = ON; `pos >= drafter_long_ctx` routes to `blk.40` MTP (default `8192`). |
| `cache_disk_gb` | `int32_t` | NVMe disk cache budget in GiB (`0` = `min(free/2, 64 GiB)`, default `64`). |
| `steer_thinking_only` | `int32_t` | `0` = always active when `steer_path` loaded; `1` = active only when `enable_thinking != 0`. |
| `moe_cpu_layers` | `int32_t` | Tail trunk layers keeping routed MoE experts on CPU (`0` = all GPU, offset `164`). |
| `arena_budget_mb` | `uint32_t` | Tier 1/2 host arena budget in MiB (`0` = auto via `4096 MiB` OS headroom floor, offset `168`). |
| `vram_expert_budget_mb` | `uint32_t` | Tier 0 resident expert pool budget in MiB (`0` = auto, offset `172`). |
| `enable_async_prefetch` | `uint32_t` | `1` = async DMA prefetch active (default), `0` = synchronous/off (offset `176`). |
| `reserved_tier_flags` | `uint32_t` | Explicit alignment padding / reserved tier flags; must be `0` (offset `180`). |
| `gmoe_profile_path` | `const char*` | Optional `.gmoe.profile` (`GPRF` v1) hot-expert seed file path (`NULL` = none, offset `184`). |

### `strix_gen_params_t`

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `max_tokens` | `int32_t` | Maximum generated tokens. |
| `temperature` | `float` | `0.0f` selects greedy decoding. |
| `top_k` / `top_p` | `int32_t` / `float` | Nucleus/top-k defaults (`20` / `0.95f`). |
| `seed` | `uint64_t` | PRNG seed for stochastic sampling. |
| `enable_thinking` | `int32_t` | `0` disables reasoning (`--reasoning off`). |
| `max_think_tokens` | `int32_t` | Maximum thinking tokens at offset `28` (`0` = unlimited). |

### `strix_metrics_t`

Populated optionally by `strix_generate`: `prompt_tokens`, `generated_tokens`, `prefill_ms`, `decode_ms`, `prefill_tok_per_sec`, `decode_tok_per_sec`, `mtp_accept_rate`, `mtp_mean_accept_len`, `mtp_rounds`, and `mtp_accepted_tokens`.

---

## 2. Exported Functions

```c
typedef int (*strix_token_cb_t)(int32_t token_id, const char* utf8_piece, void* user_data);
```

Returning `0` from `strix_token_cb_t` continues streaming; returning non-zero stops generation early.

| Function | Behavior & Return Contract |
| :--- | :--- |
| `strix_default_load_params(params)` / `strix_default_gen_params(params)` | Populate safe struct defaults and `struct_size`. |
| `strix_load(params, err_buf, err_buf_len)` | Loads GGUF/Engram/drafters, allocates `VkMegaArena` buffers, and compiles SPIR-V shaders. Returns `NULL` on failure and writes a `'\0'`-ended diagnostic string to `err_buf`. |
| `strix_free(engine)` | Releases GPU arenas, Vulkan state, and `mmap` handles. |
| `strix_reset(engine)` | Clears KV cache, 30 DeltaNet recurrent states, PLE rolling history, and MTP state. |
| `strix_prefill(engine, tokens, n_tokens, start_pos, out_logits)` | Batched prompt prefill; writes final token logits if `out_logits != NULL` (`>= vocab_size`). Returns `0` on success, non-zero on error. |
| `strix_step(engine, token_id, pos, gen_params, out_tokens, max_out, out_logits)` | Single decode or speculative step writing emitted IDs into `out_tokens[0..max_out-1]`. Returns token count (`> 0`) on success or `< 0` on error. |
| `strix_generate(engine, prompt_tokens, n_prompt, gen_params, callback, user_data, out_metrics)` | Full prefill + speculative decode loop in C++, invoking `callback` per token. Returns generated token count (`>= 0`) or `< 0` on error. |
| `strix_vocab_size(engine)` / `strix_eos_token(engine)` | Query vocabulary size and EOS token ID. |
| `strix_encode(engine, utf8_text, parse_special, out_ids, max_ids)` | UTF-8 tokenization into caller buffer. |
| `strix_decode(engine, ids, n_ids, out_utf8, max_bytes)` | Detokenization of token IDs into UTF-8 buffer. |
| `strix_prefill_embeddings(engine, embeds, n_tokens, start_pos, out_logits)` | Prefills raw `[n_tokens, d_model]` multimodal soft-token embeddings (Vision/Audio towers) into the KV cache. Returns `0` on success. |
| `strix_encode_image_tokens(engine, image_embeds, n_tokens, start_pos)` | Encodes precomputed Vision tower soft-token embeddings into Gemma 4 KV state starting at `start_pos`. Returns `0` on success. |
| `strix_encode_audio_tokens(engine, audio_embeds, n_tokens, start_pos)` | Encodes precomputed Audio Conformer soft-token embeddings into Gemma 4 KV state starting at `start_pos`. Returns `0` on success. |
| `strix_version()` / `strix_abi_version()` | Returns `"0.2.0"` and `3` (`STRIX_ABI_VERSION`). |

---

## 3. `Glacier.Inference` `[LibraryImport]` Binding Notes

`Glacier.Inference.Gpu.Strix.Qwen4StrixNativeModel` binds `libglacier_strix` under Native AOT using source-generated `[LibraryImport]` declarations:

- **ABI Gate:** Before `strix_load`, `ValidateAbiVersion` verifies `strix_abi_version() == ExpectedAbiVersion` (`3`) and throws `InvalidOperationException` with the version string if mismatched.
- **Zero-Allocation Marshaling:** Strings (`ModelGgufPath`, `EngramGgufPath`, `ShortlistPath`, etc.) convert via `0x00`-ended UTF-8 byte arrays (`ToNullTerminatedUtf8`), and `strix_load` uses a caller-allocated error byte buffer (`errBuf`).
- **Unmanaged Callback Trampoline:** `Generate(...)` pins a `Func<int, string, bool>` delegate with `GCHandle.Alloc` and passes `&NativeTokenTrampoline` (`[UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]`) as `strix_token_cb_t`, flipping `bool` (`true` = continue -> `0`, `false` = stop -> `1`) and freeing the `GCHandle` in `finally`.
- **KV Precision Mapping:** `ResolveKvPrecision` maps `useInt8Kv: true` to `KvCachePrecision.Q8_0` and `false` to `KvCachePrecision.Fp16`.
