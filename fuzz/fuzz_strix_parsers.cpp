#include "strix/gguf.h"
#include "strix/nemochonk_moe.h"
#include "strix/strix_link.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data || size < 2u) return 0;

    const uint8_t selector = data[0];
    const uint8_t* payload = data + 1u;
    const size_t payload_size = size - 1u;

    const uint32_t branch = static_cast<uint32_t>(selector) % 3u;
    if (branch == 0u) {
        strix::GgufArchive ar;
        std::string err;
        if (ar.open_buffer(payload, payload_size, &err)) {
            (void)ar.get_str("general.architecture");
            (void)ar.get_u32("general.alignment", 32u);
            (void)ar.get_u32_arr("tokenizer.ggml.token_type");
            (void)ar.get_str_arr("tokenizer.ggml.tokens");
            for (const auto& t : ar.tensors()) {
                (void)ar.find_tensor(t.name);
            }
        }
    } else if (branch == 1u) {
        strix::nemochonk::StrixMistral5LayerHeader hdr{};
        char err[128] = {};
        (void)strix::nemochonk::validate_layer_buffer(payload, payload_size, &hdr, err, sizeof(err));
    } else {
        std::vector<uint8_t> decomp;
        const bool ok = strix::link::decompress_fast(
            payload, payload_size, decomp, strix::link::kMaxFrameBodyBytes);
        if (ok && decomp.size() > strix::link::kMaxFrameBodyBytes) {
            __builtin_trap();
        }
        (void)ok;
    }

    return 0;
}
