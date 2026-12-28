#include "strix/eora_sidecar.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

namespace strix::eora {
namespace {

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0ull && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

bool add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) return false;
    *out = a + b;
    return true;
}

bool range_in_bounds(uint64_t off, uint64_t len, uint64_t data_off, uint64_t total) noexcept {
    uint64_t end = 0ull;
    if (!add_u64_checked(off, len, &end)) return false;
    return off >= data_off && end <= total;
}

} // namespace

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 128) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0x0000u));
    }
    if (exp > 15) {
        // Clamp overflow to max finite FP16 (65504.0)
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t full_m = mant | 0x00800000u;
        const uint32_t shift  = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t rounded = (full_m + (1u << (shift - 1u))) >> shift;
        return static_cast<uint16_t>(sign | (rounded & 0x03FFu));
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    const uint32_t half_lsb = (mant >> 13u) & 1u;
    const uint32_t rounded_m = mant + 0x00000FFFu + half_lsb;
    if (rounded_m & 0x00800000u) {
        if (h_exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10u));
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | (rounded_m >> 13u));
}

bool compute_entry_byte_sizes(const StrixEoraEntry& e,
                              uint32_t n_experts,
                              uint64_t* out_map_bytes,
                              uint64_t* out_a_bytes,
                              uint64_t* out_b_bytes) noexcept {
    const bool is_sparse = (e.layout_mode == static_cast<uint32_t>(LayoutMode::SparseExperts));
    const bool shared_a  = (e.entry_flags & kEntryFlagSharedAF32) != 0u;

    uint64_t map_bytes = 0ull;
    if (is_sparse) {
        if (!mul_u64_checked(static_cast<uint64_t>(n_experts), sizeof(int32_t), &map_bytes)) return false;
    }

    uint64_t a_elems = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(e.rank), static_cast<uint64_t>(e.in_dim), &a_elems)) return false;
    uint64_t a_bytes = 0ull;
    if (shared_a) {
        if (!mul_u64_checked(a_elems, sizeof(float), &a_bytes)) return false;
    } else {
        uint64_t a_total = 0ull;
        if (!mul_u64_checked(a_elems, static_cast<uint64_t>(e.n_stored_experts), &a_total)) return false;
        if (!mul_u64_checked(a_total, sizeof(uint16_t), &a_bytes)) return false;
    }

    uint64_t b_per_exp = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(e.out_dim), static_cast<uint64_t>(e.rank), &b_per_exp)) return false;
    uint64_t b_total = 0ull;
    if (!mul_u64_checked(b_per_exp, static_cast<uint64_t>(e.n_stored_experts), &b_total)) return false;
    uint64_t b_bytes = 0ull;
    if (!mul_u64_checked(b_total, sizeof(uint16_t), &b_bytes)) return false;

    if (out_map_bytes) *out_map_bytes = map_bytes;
    if (out_a_bytes)   *out_a_bytes   = a_bytes;
    if (out_b_bytes)   *out_b_bytes   = b_bytes;
    return true;
}

bool validate_eora_buffer(const uint8_t* data,
                          size_t size,
                          StrixEoraHeader* out_hdr,
                          std::vector<StrixEoraEntry>* out_entries,
                          std::string* err) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    if (!data || size < sizeof(StrixEoraHeader)) {
        return fail("EoRA buffer is null or smaller than 64-byte header");
    }

    StrixEoraHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, kEoraMagic, sizeof(kEoraMagic)) != 0) {
        return fail("EoRA magic mismatch (expected 'STRXEORA')");
    }
    if (hdr.version != kEoraVersion) {
        return fail("Unsupported EoRA version: " + std::to_string(hdr.version));
    }
    if (hdr.flags != 0u) {
        return fail("Unsupported non-zero EoRA header flags: " + std::to_string(hdr.flags));
    }
    for (uint8_t b : hdr.reserved) {
        if (b != 0u) return fail("Non-zero reserved header byte in EoRA file");
    }
    if (hdr.n_entries == 0u || hdr.n_entries > kEoraMaxEntries) {
        return fail("Invalid EoRA n_entries: " + std::to_string(hdr.n_entries));
    }
    if (hdr.d_latent == 0u || (hdr.d_latent % 64u) != 0u ||
        hdr.h_expert == 0u || (hdr.h_expert % 64u) != 0u ||
        hdr.n_experts == 0u || hdr.n_experts > 65536u) {
        return fail("Invalid EoRA model dimensions in header");
    }
    if (hdr.total_file_bytes != static_cast<uint64_t>(size)) {
        return fail("EoRA file size mismatch: header expects " + std::to_string(hdr.total_file_bytes) +
                    " bytes, actual " + std::to_string(size));
    }

    uint64_t table_bytes = 0ull;
    uint64_t min_data_off = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(hdr.n_entries), sizeof(StrixEoraEntry), &table_bytes) ||
        !add_u64_checked(sizeof(StrixEoraHeader), table_bytes, &min_data_off)) {
        return fail("EoRA entry table size overflow");
    }
    if (hdr.data_offset < min_data_off || hdr.data_offset > hdr.total_file_bytes ||
        (hdr.data_offset % kEoraAlignBytes) != 0ull) {
        return fail("Invalid EoRA data_offset alignment or bounds");
    }

    std::vector<StrixEoraEntry> entries(hdr.n_entries);
    std::memcpy(entries.data(), data + sizeof(StrixEoraHeader), static_cast<size_t>(table_bytes));

    std::set<std::pair<uint32_t, uint32_t>> seen_keys;
    for (uint32_t i = 0; i < hdr.n_entries; ++i) {
        const StrixEoraEntry& e = entries[i];
        if (e.reserved_u64 != 0ull) {
            return fail("EoRA entry " + std::to_string(i) + " has non-zero reserved field");
        }
        if (e.layer_id >= kEoraMaxLayerId) {
            return fail("EoRA entry " + std::to_string(i) + " has out-of-range layer_id " + std::to_string(e.layer_id));
        }
        if (e.proj_kind > static_cast<uint32_t>(ProjKind::MoeDown)) {
            return fail("EoRA entry " + std::to_string(i) + " has unsupported proj_kind " + std::to_string(e.proj_kind));
        }
        if (!seen_keys.emplace(e.layer_id, e.proj_kind).second) {
            return fail("Duplicate EoRA entry for (layer=" + std::to_string(e.layer_id) +
                        ", proj_kind=" + std::to_string(e.proj_kind) + ")");
        }
        if (e.layout_mode > static_cast<uint32_t>(LayoutMode::SparseExperts)) {
            return fail("EoRA entry " + std::to_string(i) + " has unsupported layout_mode");
        }
        if ((e.entry_flags & ~kEntryFlagSharedAF32) != 0u) {
            return fail("EoRA entry " + std::to_string(i) + " has unknown entry_flags");
        }
        if (e.rank == 0u || e.rank > kEoraMaxRank || (e.rank % 4u) != 0u) {
            return fail("EoRA entry " + std::to_string(i) + " has invalid rank " + std::to_string(e.rank) +
                        " (must be 4..128 and divisible by 4)");
        }

        const uint32_t expected_in  = (e.proj_kind == static_cast<uint32_t>(ProjKind::MoeUp)) ? hdr.d_latent : hdr.h_expert;
        const uint32_t expected_out = (e.proj_kind == static_cast<uint32_t>(ProjKind::MoeUp)) ? hdr.h_expert : hdr.d_latent;
        if (e.in_dim != expected_in || e.out_dim != expected_out) {
            return fail("EoRA entry " + std::to_string(i) + " dims mismatch header");
        }

        const bool is_sparse = (e.layout_mode == static_cast<uint32_t>(LayoutMode::SparseExperts));
        const bool shared_a  = (e.entry_flags & kEntryFlagSharedAF32) != 0u;
        if (!is_sparse) {
            if (!shared_a) {
                return fail("EoRA SharedADenseB entry " + std::to_string(i) + " must set kEntryFlagSharedAF32");
            }
            if (e.n_stored_experts != hdr.n_experts) {
                return fail("EoRA SharedADenseB entry " + std::to_string(i) + " must store all n_experts");
            }
            if (e.map_offset != 0ull) {
                return fail("EoRA SharedADenseB entry " + std::to_string(i) + " must have map_offset == 0");
            }
        } else {
            if (e.n_stored_experts == 0u || e.n_stored_experts > hdr.n_experts) {
                return fail("EoRA SparseExperts entry " + std::to_string(i) + " has invalid n_stored_experts");
            }
            if ((e.map_offset % 4ull) != 0ull) {
                return fail("EoRA SparseExperts entry " + std::to_string(i) + " has misaligned map_offset");
            }
        }

        if ((e.a_offset % kEoraAlignBytes) != 0ull || (e.b_offset % kEoraAlignBytes) != 0ull) {
            return fail("EoRA entry " + std::to_string(i) + " has misaligned a_offset or b_offset");
        }

        uint64_t map_bytes = 0ull, a_bytes = 0ull, b_bytes = 0ull;
        if (!compute_entry_byte_sizes(e, hdr.n_experts, &map_bytes, &a_bytes, &b_bytes)) {
            return fail("EoRA entry " + std::to_string(i) + " payload size overflow");
        }
        if (is_sparse && !range_in_bounds(e.map_offset, map_bytes, hdr.data_offset, hdr.total_file_bytes)) {
            return fail("EoRA entry " + std::to_string(i) + " expert_map out of bounds");
        }
        if (!range_in_bounds(e.a_offset, a_bytes, hdr.data_offset, hdr.total_file_bytes)) {
            return fail("EoRA entry " + std::to_string(i) + " A payload out of bounds");
        }
        if (!range_in_bounds(e.b_offset, b_bytes, hdr.data_offset, hdr.total_file_bytes)) {
            return fail("EoRA entry " + std::to_string(i) + " B payload out of bounds");
        }

        // Validate sparse expert_map indices
        if (is_sparse) {
            const uint8_t* mp = data + e.map_offset;
            for (uint32_t ex = 0; ex < hdr.n_experts; ++ex) {
                int32_t slot = -1;
                std::memcpy(&slot, mp + static_cast<size_t>(ex) * sizeof(int32_t), sizeof(int32_t));
                if (slot < -1 || slot >= static_cast<int32_t>(e.n_stored_experts)) {
                    return fail("EoRA entry " + std::to_string(i) + " expert_map[" + std::to_string(ex) +
                                "] out of range: " + std::to_string(slot));
                }
            }
        }

        // Fail-closed finiteness check on A and B
        if (shared_a) {
            const size_t n_f32 = static_cast<size_t>(a_bytes / sizeof(float));
            const uint8_t* ap = data + e.a_offset;
            for (size_t k = 0; k < n_f32; ++k) {
                float v = 0.0f;
                std::memcpy(&v, ap + k * sizeof(float), sizeof(float));
                if (!std::isfinite(v)) {
                    return fail("EoRA entry " + std::to_string(i) + " contains non-finite value in F32 A");
                }
            }
        } else {
            const size_t n_f16 = static_cast<size_t>(a_bytes / sizeof(uint16_t));
            const uint8_t* ap = data + e.a_offset;
            for (size_t k = 0; k < n_f16; ++k) {
                uint16_t h = 0u;
                std::memcpy(&h, ap + k * sizeof(uint16_t), sizeof(uint16_t));
                if (!fp16_is_finite(h)) {
                    return fail("EoRA entry " + std::to_string(i) + " contains non-finite value in FP16 A");
                }
            }
        }
        {
            const size_t n_f16 = static_cast<size_t>(b_bytes / sizeof(uint16_t));
            const uint8_t* bp = data + e.b_offset;
            for (size_t k = 0; k < n_f16; ++k) {
                uint16_t h = 0u;
                std::memcpy(&h, bp + k * sizeof(uint16_t), sizeof(uint16_t));
                if (!fp16_is_finite(h)) {
                    return fail("EoRA entry " + std::to_string(i) + " contains non-finite value in FP16 B");
                }
            }
        }
    }

    if (out_hdr)     *out_hdr     = hdr;
    if (out_entries) *out_entries = std::move(entries);
    return true;
}

bool EoraSidecarFile::load_from_buffer(std::vector<uint8_t> bytes, std::string* err) {
    valid_ = false;
    entries_.clear();
    bytes_.clear();

    StrixEoraHeader hdr{};
    std::vector<StrixEoraEntry> entries;
    if (!validate_eora_buffer(bytes.data(), bytes.size(), &hdr, &entries, err)) {
        return false;
    }
    hdr_     = hdr;
    entries_ = std::move(entries);
    bytes_   = std::move(bytes);
    valid_   = true;
    return true;
}

bool EoraSidecarFile::load_from_file(const std::string& path, std::string* err) {
    valid_ = false;
    entries_.clear();
    bytes_.clear();

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open EoRA sidecar file: " + path;
        return false;
    }
    const std::streamoff fsize = ifs.tellg();
    if (fsize < static_cast<std::streamoff>(sizeof(StrixEoraHeader))) {
        if (err) *err = "EoRA sidecar file too small: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsize)) {
        if (err) *err = "Failed to read EoRA sidecar file: " + path;
        return false;
    }
    return load_from_buffer(std::move(buf), err);
}

const StrixEoraEntry* EoraSidecarFile::find_entry(uint32_t layer_id, ProjKind kind) const noexcept {
    if (!valid_) return nullptr;
    const uint32_t pk = static_cast<uint32_t>(kind);
    for (const auto& e : entries_) {
        if (e.layer_id == layer_id && e.proj_kind == pk) return &e;
    }
    return nullptr;
}

bool apply_entry_reference_f64(const EoraSidecarFile& file,
                               const StrixEoraEntry& entry,
                               uint32_t expert_id,
                               const float* x_in,
                               double* y_accum_out,
                               std::string* err) {
    if (!file.valid() || !x_in || !y_accum_out) {
        if (err) *err = "Invalid arguments to apply_entry_reference_f64";
        return false;
    }
    if (expert_id >= file.header().n_experts) {
        if (err) *err = "expert_id out of range";
        return false;
    }

    int32_t slot = static_cast<int32_t>(expert_id);
    if (entry.layout_mode == static_cast<uint32_t>(LayoutMode::SparseExperts)) {
        const uint8_t* mp = file.ptr_at(entry.map_offset);
        std::memcpy(&slot, mp + static_cast<size_t>(expert_id) * sizeof(int32_t), sizeof(int32_t));
        if (slot < 0) return true; // unmapped expert -> zero residual
    }

    const uint32_t R = entry.rank;
    const uint32_t K = entry.in_dim;
    const uint32_t M = entry.out_dim;
    std::vector<double> z(R, 0.0);

    const bool shared_a = (entry.entry_flags & kEntryFlagSharedAF32) != 0u;
    const uint8_t* a_ptr = file.ptr_at(entry.a_offset);
    if (shared_a) {
        for (uint32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            const uint8_t* row = a_ptr + static_cast<size_t>(r) * K * sizeof(float);
            for (uint32_t k = 0; k < K; ++k) {
                float a_val = 0.0f;
                std::memcpy(&a_val, row + static_cast<size_t>(k) * sizeof(float), sizeof(float));
                acc += static_cast<double>(a_val) * static_cast<double>(x_in[k]);
            }
            z[r] = acc;
        }
    } else {
        const size_t exp_stride = static_cast<size_t>(R) * K * sizeof(uint16_t);
        const uint8_t* a_exp = a_ptr + static_cast<size_t>(slot) * exp_stride;
        for (uint32_t r = 0; r < R; ++r) {
            double acc = 0.0;
            const uint8_t* row = a_exp + static_cast<size_t>(r) * K * sizeof(uint16_t);
            for (uint32_t k = 0; k < K; ++k) {
                uint16_t h = 0u;
                std::memcpy(&h, row + static_cast<size_t>(k) * sizeof(uint16_t), sizeof(uint16_t));
                acc += static_cast<double>(fp16_to_f32(h)) * static_cast<double>(x_in[k]);
            }
            z[r] = acc;
        }
    }

    const uint8_t* b_ptr = file.ptr_at(entry.b_offset);
    const size_t b_exp_stride = static_cast<size_t>(M) * R * sizeof(uint16_t);
    const uint8_t* b_exp = b_ptr + static_cast<size_t>(slot) * b_exp_stride;
    for (uint32_t m = 0; m < M; ++m) {
        double acc = 0.0;
        const uint8_t* row = b_exp + static_cast<size_t>(m) * R * sizeof(uint16_t);
        for (uint32_t r = 0; r < R; ++r) {
            uint16_t h = 0u;
            std::memcpy(&h, row + static_cast<size_t>(r) * sizeof(uint16_t), sizeof(uint16_t));
            acc += static_cast<double>(fp16_to_f32(h)) * z[r];
        }
        y_accum_out[m] += acc;
    }
    return true;
}

} // namespace strix::eora
