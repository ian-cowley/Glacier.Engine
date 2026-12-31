#include "strix/gguf.h"
#include "strix/qwen4_model.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string_view>

namespace strix {

// ============================================================================
// GGML Type Geometry
// ============================================================================
uint32_t ggml_type_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::I8:
        case GgmlType::I16:
        case GgmlType::I32:
        case GgmlType::I64:
        case GgmlType::F64:     return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q8_1:
        case GgmlType::IQ4_NL:
        case GgmlType::MXFP4:   return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ1_S:
        case GgmlType::IQ1_M:
        case GgmlType::IQ4_XS:
        case GgmlType::TRL2:
        case GgmlType::TRL3:    return 256;
        default:                return 1;
    }
}

uint32_t ggml_type_byte_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:     return 2;
        case GgmlType::BF16:    return 2;
        case GgmlType::I8:      return 1;
        case GgmlType::I16:     return 2;
        case GgmlType::I32:     return 4;
        case GgmlType::I64:     return 8;
        case GgmlType::F64:     return 8;
        case GgmlType::Q4_0:    return 18;   // fp16 d + 16B qs
        case GgmlType::Q4_1:    return 20;   // fp16 d + fp16 m + 16B qs
        case GgmlType::Q5_0:    return 22;   // fp16 d + 4B qh + 16B qs
        case GgmlType::Q5_1:    return 24;   // fp16 d + fp16 m + 4B qh + 16B qs
        case GgmlType::Q8_0:    return 34;   // fp16 d + 32B qs
        case GgmlType::Q8_1:    return 36;   // fp16 d + fp16 s + 32B qs
        case GgmlType::Q2_K:    return 84;
        case GgmlType::Q3_K:    return 110;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::Q8_K:    return 292;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ3_S:   return 110;
        case GgmlType::IQ1_S:   return 50;
        case GgmlType::IQ1_M:   return 56;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::IQ4_XS:  return 136;
        case GgmlType::MXFP4:   return 17;
        case GgmlType::TRL2:    return 64;
        case GgmlType::TRL3:    return 96;
        default:                return 0;
    }
}

const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return "F32";
        case GgmlType::F16:     return "F16";
        case GgmlType::BF16:    return "BF16";
        case GgmlType::Q4_0:    return "Q4_0";
        case GgmlType::Q4_1:    return "Q4_1";
        case GgmlType::Q5_0:    return "Q5_0";
        case GgmlType::Q5_1:    return "Q5_1";
        case GgmlType::Q8_0:    return "Q8_0";
        case GgmlType::Q8_1:    return "Q8_1";
        case GgmlType::Q2_K:    return "Q2_K";
        case GgmlType::Q3_K:    return "Q3_K";
        case GgmlType::Q4_K:    return "Q4_K";
        case GgmlType::Q5_K:    return "Q5_K";
        case GgmlType::Q6_K:    return "Q6_K";
        case GgmlType::Q8_K:    return "Q8_K";
        case GgmlType::IQ4_NL:  return "IQ4_NL";
        case GgmlType::IQ4_XS:  return "IQ4_XS";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS:  return "IQ2_XS";
        case GgmlType::IQ2_S:   return "IQ2_S";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ3_S:   return "IQ3_S";
        case GgmlType::MXFP4:   return "MXFP4";
        case GgmlType::TRL2:    return "TRL2";
        case GgmlType::TRL3:    return "TRL3";
        default:                return "UNKNOWN";
    }
}

bool ggml_tensor_bytes_checked(GgmlType t,
                               uint64_t ne0,
                               uint64_t ne1,
                               uint64_t ne2,
                               uint64_t ne3,
                               size_t* out_bytes) {
    if (!out_bytes) return false;
    *out_bytes = 0;
    const uint64_t bs = ggml_type_block_size(t);
    const uint64_t ts = ggml_type_byte_size(t);
    if (bs == 0) return false;
    if (ne0 > UINT64_MAX - (bs - 1)) return false;
    const uint64_t nblocks = (ne0 + bs - 1) / bs;
    if (ts > 0 && nblocks > SIZE_MAX / ts) return false;
    size_t total = static_cast<size_t>(nblocks * ts);
    const uint64_t dims[3] = {ne1, ne2, ne3};
    for (uint64_t d : dims) {
        if (d == 0) {
            total = 0;
            continue;
        }
        if (total > 0 && d > SIZE_MAX / total) return false;
        total *= static_cast<size_t>(d);
    }
    *out_bytes = total;
    return true;
}

size_t ggml_row_bytes(GgmlType t, uint64_t ne0) {
    size_t bytes = 0;
    return ggml_tensor_bytes_checked(t, ne0, 1, 1, 1, &bytes) ? bytes : 0;
}

size_t ggml_tensor_bytes(GgmlType t, uint64_t ne0, uint64_t ne1, uint64_t ne2, uint64_t ne3) {
    size_t bytes = 0;
    return ggml_tensor_bytes_checked(t, ne0, ne1, ne2, ne3, &bytes) ? bytes : 0;
}

std::string resolve_split_gguf_second_shard(const std::string& trunk_gguf_path) {
    static constexpr std::string_view kFirstSuffix  = "-00001-of-00002.gguf";
    static constexpr std::string_view kSecondSuffix = "-00002-of-00002.gguf";
    if (trunk_gguf_path.size() < kFirstSuffix.size()) {
        return {};
    }
    if (trunk_gguf_path.compare(trunk_gguf_path.size() - kFirstSuffix.size(),
                                kFirstSuffix.size(), kFirstSuffix) != 0) {
        return {};
    }
    std::string sibling = trunk_gguf_path.substr(0, trunk_gguf_path.size() - kFirstSuffix.size());
    sibling.append(kSecondSuffix);
    return sibling;
}

// ============================================================================
// GgufArchive (mmap GGUF v3 parser)
// ============================================================================
namespace {

class ByteReader {
public:
    ByteReader(const uint8_t* base, size_t len) : base_(base), len_(len) {}

    size_t pos() const { return pos_; }
    size_t remaining() const { return (ok_ && pos_ <= len_) ? (len_ - pos_) : 0; }
    bool ok() const { return ok_; }

    template <typename T>
    T read() {
        T val{};
        if (!ok_ || sizeof(T) > remaining()) {
            ok_ = false;
            return val;
        }
        std::memcpy(&val, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    std::string read_string() {
        uint64_t n = read<uint64_t>();
        if (!ok_ || n > (64ULL * 1024ULL * 1024ULL) || n > remaining()) {
            ok_ = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return s;
    }

    void skip(size_t n) {
        if (!ok_ || n > remaining()) {
            ok_ = false;
            return;
        }
        pos_ += n;
    }

private:
    const uint8_t* base_;
    size_t         len_;
    size_t         pos_ = 0;
    bool           ok_  = true;
};

void skip_gguf_val(ByteReader& r, uint32_t vtype, int depth = 0) {
    // Also handle poison value safely in read_gguf_kv / skip_gguf_val
    // (skip(SIZE_MAX) already fails cleanly since n > remaining())
    if (depth > 16) {
        r.skip(SIZE_MAX); // poison reader
        return;
    }
    switch (vtype) {
        case 0: case 1: case 7: r.skip(1); break;
        case 2: case 3:         r.skip(2); break;
        case 4: case 5: case 6: r.skip(4); break;
        case 10: case 11: case 12: r.skip(8); break;
        case 8: (void)r.read_string(); break;
        case 9: {
            uint32_t et = r.read<uint32_t>();
            uint64_t cnt = r.read<uint64_t>();
            if (!r.ok()) return;
            if (et == 8 || et == 9) {
                for (uint64_t i = 0; i < cnt && r.ok(); ++i) skip_gguf_val(r, et, depth + 1);
            } else {
                size_t esz = (et == 0 || et == 1 || et == 7) ? 1 :
                             (et == 2 || et == 3) ? 2 :
                             (et == 4 || et == 5 || et == 6) ? 4 :
                             (et == 10 || et == 11 || et == 12) ? 8 : 0;
                if (esz == 0 || cnt > r.remaining() / esz) {
                    r.skip(r.remaining() + 1);
                    return;
                }
                r.skip(static_cast<size_t>(cnt) * esz);
            }
            break;
        }
        default:
            r.skip(r.remaining() + 1);
            break;
    }
}

bool read_gguf_kv(ByteReader& r, uint32_t vtype, GgufKvValue& out) {
    switch (vtype) {
        case 0:  out = static_cast<uint64_t>(r.read<uint8_t>());  return r.ok();
        case 1:  out = static_cast<int64_t>(r.read<int8_t>());    return r.ok();
        case 2:  out = static_cast<uint64_t>(r.read<uint16_t>()); return r.ok();
        case 3:  out = static_cast<int64_t>(r.read<int16_t>());   return r.ok();
        case 4:  out = static_cast<uint64_t>(r.read<uint32_t>()); return r.ok();
        case 5:  out = static_cast<int64_t>(r.read<int32_t>());   return r.ok();
        case 6:  out = static_cast<double>(r.read<float>());      return r.ok();
        case 7:  out = (r.read<uint8_t>() != 0);                  return r.ok();
        case 8:  out = r.read_string();                           return r.ok();
        case 10: out = r.read<uint64_t>();                        return r.ok();
        case 11: out = r.read<int64_t>();                         return r.ok();
        case 12: out = r.read<double>();                          return r.ok();
        case 9: {
            uint32_t et = r.read<uint32_t>();
            uint64_t cnt = r.read<uint64_t>();
            if (!r.ok()) return false;
            constexpr uint64_t kMaxArrayElems = (1ULL << 26);
            if (cnt > kMaxArrayElems) return false;
            switch (et) {
                case 4: {
                    if (cnt > r.remaining() / sizeof(uint32_t)) return false;
                    std::vector<uint32_t> v(static_cast<size_t>(cnt));
                    for (uint64_t i = 0; i < cnt; ++i) v[i] = r.read<uint32_t>();
                    out = std::move(v);
                    return r.ok();
                }
                case 10: {
                    if (cnt > r.remaining() / sizeof(uint64_t)) return false;
                    std::vector<uint64_t> v(static_cast<size_t>(cnt));
                    for (uint64_t i = 0; i < cnt; ++i) v[i] = r.read<uint64_t>();
                    out = std::move(v);
                    return r.ok();
                }
                case 5: {
                    if (cnt > r.remaining() / sizeof(int32_t)) return false;
                    std::vector<int32_t> v(static_cast<size_t>(cnt));
                    for (uint64_t i = 0; i < cnt; ++i) v[i] = r.read<int32_t>();
                    out = std::move(v);
                    return r.ok();
                }
                case 6: {
                    if (cnt > r.remaining() / sizeof(float)) return false;
                    std::vector<float> v(static_cast<size_t>(cnt));
                    for (uint64_t i = 0; i < cnt; ++i) v[i] = r.read<float>();
                    out = std::move(v);
                    return r.ok();
                }
                case 7: {
                    if (cnt > r.remaining()) return false;
                    std::vector<bool> v(static_cast<size_t>(cnt));
                    for (uint64_t i = 0; i < cnt; ++i) v[i] = (r.read<uint8_t>() != 0);
                    out = std::move(v);
                    return r.ok();
                }
                case 8: {
                    if (cnt > r.remaining() / sizeof(uint64_t)) return false;
                    std::vector<std::string> v;
                    v.reserve(static_cast<size_t>(cnt));
                    for (uint64_t i = 0; i < cnt && r.ok(); ++i) v.push_back(r.read_string());
                    out = std::move(v);
                    return r.ok();
                }
                default: {
                    // Fallback: skip unknown array safely
                    for (uint64_t i = 0; i < cnt && r.ok(); ++i) skip_gguf_val(r, et, 1);
                    out = uint64_t{0};
                    return r.ok();
                }
            }
        }
        default:
            return false;
    }
}

void unmap_file_view(void* base, size_t size, int fd, void* win_handle = nullptr) {
#ifdef _WIN32
    (void)size;
    (void)fd;
    if (base) {
        ::UnmapViewOfFile(base);
    }
    if (win_handle && win_handle != INVALID_HANDLE_VALUE) {
        ::CloseHandle(static_cast<HANDLE>(win_handle));
    }
#else
    if (base && base != MAP_FAILED && size > 0) {
        munmap(base, size);
    }
    if (fd >= 0) {
        ::close(fd);
    }
#endif
}

#ifdef _WIN32
bool read_prefix_win32(HANDLE hFile, size_t want_bytes, std::vector<uint8_t>& out) {
    out.resize(want_bytes);
    HANDLE ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return false;
    size_t done = 0;
    while (done < want_bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(want_bytes - done, 16ULL << 20));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(done & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(done) >> 32);
        ov.hEvent     = ev;
        ::ResetEvent(ev);
        DWORD got = 0;
        BOOL ok = ::ReadFile(hFile, out.data() + done, chunk, &got, &ov);
        if (!ok) {
            if (::GetLastError() == ERROR_IO_PENDING) {
                if (!::GetOverlappedResult(hFile, &ov, &got, TRUE)) {
                    ::CloseHandle(ev);
                    return false;
                }
            } else {
                ::CloseHandle(ev);
                return false;
            }
        }
        if (got == 0) break;
        done += static_cast<size_t>(got);
    }
    ::CloseHandle(ev);
    out.resize(done);
    return done == want_bytes;
}
#else
bool read_prefix_posix(int fd, size_t want_bytes, std::vector<uint8_t>& out) {
    out.resize(want_bytes);
    size_t done = 0;
    while (done < want_bytes) {
        const ssize_t r = ::pread(fd, out.data() + done, want_bytes - done, static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    out.resize(done);
    return done == want_bytes;
}
#endif

} // namespace

GgufArchive::~GgufArchive() {
    close();
}

GgufArchive::GgufArchive(GgufArchive&& other) noexcept
    : files_(std::move(other.files_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)),
      kv_(std::move(other.kv_)) {}

GgufArchive& GgufArchive::operator=(GgufArchive&& other) noexcept {
    if (this != &other) {
        close();
        files_        = std::move(other.files_);
        tensors_      = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        kv_           = std::move(other.kv_);
    }
    return *this;
}

void GgufArchive::close() {
    for (auto& f : files_) {
        if (!f.borrowed) {
            unmap_file_view(f.mmap_base, f.file_size, f.fd, f.win_handle);
        }
        f.mmap_base  = nullptr;
        f.fd         = -1;
        f.win_handle = nullptr;
        f.borrowed   = false;
    }
    files_.clear();
    tensors_.clear();
    tensor_index_.clear();
    kv_.clear();
}

bool GgufArchive::open(const std::string& path, std::string* err) {
    close();
    return parse_file(path, /*load_metadata=*/true, /*overwrite_tensors=*/true, /*random_access=*/false, /*no_mmap=*/false, err);
}

bool GgufArchive::open_buffer(const uint8_t* data, size_t size, std::string* err) {
    close();
    if (!data || size < 24) {
        if (err) *err = "Invalid GGUF buffer size";
        return false;
    }
    const std::string label = "<memory>";
    GgufMappedFile mf{};
    mf.path      = label;
    mf.borrowed  = true;
    mf.mmap_base = const_cast<uint8_t*>(data);
    mf.file_size = size;

    ByteReader r(data, size);
    const uint32_t magic = r.read<uint32_t>();
    if (!r.ok() || magic != 0x46554747u) {
        if (err) *err = "Invalid GGUF magic in: " + label;
        return false;
    }
    mf.version = r.read<uint32_t>();
    if (!r.ok() || (mf.version != 2u && mf.version != 3u)) {
        if (err) *err = "Unsupported GGUF version in: " + label;
        return false;
    }
    mf.tensor_count = r.read<uint64_t>();
    mf.kv_count     = r.read<uint64_t>();
    mf.alignment    = 32;

    std::unordered_map<std::string, GgufKvValue> local_kv;
    std::vector<GgufTensorInfo> file_tensors;
    bool kv_fail = false;
    for (uint64_t i = 0; i < mf.kv_count && r.ok(); ++i) {
        std::string key = r.read_string();
        uint32_t vtype  = r.read<uint32_t>();
        if (!r.ok()) break;
        if (key == "general.alignment") {
            GgufKvValue av;
            if (read_gguf_kv(r, vtype, av)) {
                if (auto* u = std::get_if<uint64_t>(&av)) {
                    if (*u > (1ULL << 20)) {
                        kv_fail = true;
                        break;
                    }
                    mf.alignment = static_cast<uint32_t>(*u);
                }
                local_kv[key] = std::move(av);
            } else {
                kv_fail = true;
                break;
            }
        } else {
            GgufKvValue val;
            if (!read_gguf_kv(r, vtype, val)) {
                kv_fail = true;
                break;
            }
            local_kv[std::move(key)] = std::move(val);
        }
    }
    if (r.ok() && !kv_fail) {
        if (mf.tensor_count <= (1ULL << 22)) {
            file_tensors.reserve(static_cast<size_t>(mf.tensor_count));
        }
        for (uint64_t i = 0; i < mf.tensor_count && r.ok(); ++i) {
            GgufTensorInfo ti{};
            ti.name   = r.read_string();
            ti.n_dims = r.read<uint32_t>();
            if (!r.ok() || ti.n_dims > 4u) {
                kv_fail = true;
                break;
            }
            for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
                ti.ne[d] = r.read<uint64_t>();
            }
            ti.type     = static_cast<GgmlType>(r.read<uint32_t>());
            ti.offset   = r.read<uint64_t>();
            ti.file_idx = 0;
            if (!r.ok() || !ggml_tensor_bytes_checked(ti.type, ti.ne[0], ti.ne[1], ti.ne[2], ti.ne[3], &ti.byte_size)) {
                kv_fail = true;
                break;
            }
            file_tensors.push_back(std::move(ti));
        }
    }
    if (!r.ok() || kv_fail) {
        if (err) *err = kv_fail ? ("Failed reading GGUF KV in: " + label)
                                : ("Truncated or malformed GGUF header in: " + label);
        return false;
    }

    const size_t hdr_end_pos = r.pos();
    const uint64_t align = std::max<uint32_t>(mf.alignment, 1);
    if (align > (1ULL << 20) || (align & (align - 1ULL)) != 0ULL) {
        if (err) *err = "Invalid GGUF alignment in: " + label;
        return false;
    }
    if (hdr_end_pos > UINT64_MAX - (align - 1ULL)) {
        if (err) *err = "Header offset overflow in: " + label;
        return false;
    }
    mf.data_offset = (hdr_end_pos + align - 1) & ~(align - 1);

    for (auto& ti : file_tensors) {
        if (ti.offset > mf.file_size || mf.data_offset > mf.file_size - ti.offset ||
            ti.byte_size > mf.file_size - ti.offset - mf.data_offset) {
            if (err) *err = "Tensor out of file bounds: " + ti.name;
            return false;
        }
        const uint64_t abs_off = mf.data_offset + ti.offset;
        ti.host_ptr = mf.mmap_base + abs_off;
        auto it = tensor_index_.find(ti.name);
        if (it != tensor_index_.end()) {
            tensors_[it->second] = std::move(ti);
        } else {
            const size_t idx = tensors_.size();
            tensor_index_[ti.name] = idx;
            tensors_.push_back(std::move(ti));
        }
    }
    for (auto& kvp : local_kv) {
        kv_[std::move(kvp.first)] = std::move(kvp.second);
    }
    files_.push_back(std::move(mf));
    return true;
}

bool GgufArchive::attach_shard(const std::string& path,
                               bool overwrite_tensors,
                               bool random_access,
                               std::string* err,
                               bool no_mmap) {
    return parse_file(path, /*load_metadata=*/false, overwrite_tensors, random_access, no_mmap, err);
}

bool GgufArchive::parse_file(const std::string& path,
                             bool load_metadata,
                             bool overwrite_tensors,
                             bool random_access,
                             bool no_mmap,
                             std::string* err) {
    void*  base       = nullptr;
    int    fd         = -1;
    void*  win_handle = nullptr;
    size_t fsize      = 0;

#ifdef _WIN32
    const DWORD access_hint = random_access ? FILE_FLAG_RANDOM_ACCESS : FILE_FLAG_SEQUENTIAL_SCAN;
    const DWORD open_flags  = FILE_ATTRIBUTE_NORMAL | access_hint | (no_mmap ? FILE_FLAG_OVERLAPPED : 0u);
    HANDLE hFile = ::CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, open_flags, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        if (err) *err = "Failed to open GGUF file: " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(hFile, &li) || li.QuadPart < 24) {
        ::CloseHandle(hFile);
        if (err) *err = "Invalid GGUF file size: " + path;
        return false;
    }
    fsize = static_cast<size_t>(li.QuadPart);
    if (no_mmap) {
        win_handle = static_cast<void*>(hFile);
    } else {
        HANDLE hMap = ::CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        ::CloseHandle(hFile); // Mapping object retains kernel reference to underlying file
        if (!hMap) {
            if (err) *err = "CreateFileMappingA failed for GGUF file: " + path;
            return false;
        }
        base = ::MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
        ::CloseHandle(hMap); // Mapped view retains kernel reference until UnmapViewOfFile
        if (!base) {
            if (err) *err = "MapViewOfFile failed for GGUF file: " + path;
            return false;
        }
    }
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Failed to open GGUF file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        ::close(fd);
        if (err) *err = "Invalid GGUF file size: " + path;
        return false;
    }

    fsize = static_cast<size_t>(st.st_size);
    if (no_mmap) {
#if defined(POSIX_FADV_RANDOM) && defined(POSIX_FADV_SEQUENTIAL)
        (void)::posix_fadvise(fd, 0, 0, random_access ? POSIX_FADV_RANDOM : POSIX_FADV_SEQUENTIAL);
#endif
    } else {
        base = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            ::close(fd);
            if (err) *err = "mmap failed for GGUF file: " + path;
            return false;
        }
        madvise(base, fsize, random_access ? MADV_RANDOM : MADV_SEQUENTIAL);
    }
#endif

    GgufMappedFile mf{};
    mf.path       = path;
    mf.fd         = fd;
    mf.win_handle = win_handle;
    mf.no_mmap    = no_mmap;
    mf.mmap_base  = static_cast<uint8_t*>(base);
    mf.file_size  = fsize;

    std::vector<uint8_t> hdr_buf;
    std::vector<GgufTensorInfo> file_tensors;
    const int file_idx = static_cast<int>(files_.size());
    std::unordered_map<std::string, GgufKvValue> local_kv;
    size_t hdr_end_pos = 0;

    size_t probe_bytes = no_mmap ? std::min<size_t>(fsize, 256ULL * 1024ULL) : fsize;
    const size_t max_probe = std::min<size_t>(fsize, 64ULL * 1024ULL * 1024ULL);

    while (true) {
        const uint8_t* parse_base = mf.mmap_base;
        size_t parse_len = mf.file_size;
        if (no_mmap) {
#ifdef _WIN32
            if (!read_prefix_win32(static_cast<HANDLE>(win_handle), probe_bytes, hdr_buf)) {
#else
            if (!read_prefix_posix(fd, probe_bytes, hdr_buf)) {
#endif
                unmap_file_view(base, fsize, fd, win_handle);
                if (err) *err = "Failed reading GGUF header in: " + path;
                return false;
            }
            parse_base = hdr_buf.data();
            parse_len  = hdr_buf.size();
        }

        ByteReader r(parse_base, parse_len);
        uint32_t magic = r.read<uint32_t>();
        if (!r.ok() || magic != 0x46554747u) { // "GGUF"
            unmap_file_view(base, fsize, fd, win_handle);
            if (err) *err = "Invalid GGUF magic in: " + path;
            return false;
        }

        mf.version      = r.read<uint32_t>();
        if (!r.ok() || (mf.version != 2u && mf.version != 3u)) {
            unmap_file_view(base, fsize, fd, win_handle);
            if (err) *err = "Unsupported GGUF version in: " + path;
            return false;
        }
        mf.tensor_count = r.read<uint64_t>();
        mf.kv_count     = r.read<uint64_t>();
        mf.alignment    = 32;
        local_kv.clear();
        file_tensors.clear();

        bool kv_fail = false;
        for (uint64_t i = 0; i < mf.kv_count && r.ok(); ++i) {
            std::string key = r.read_string();
            uint32_t vtype  = r.read<uint32_t>();
            if (!r.ok()) break;
            if (key == "general.alignment") {
                GgufKvValue av;
                if (read_gguf_kv(r, vtype, av)) {
                    if (auto* u = std::get_if<uint64_t>(&av)) {
                        if (*u > (1ULL << 20)) {
                            kv_fail = true;
                            break;
                        }
                        mf.alignment = static_cast<uint32_t>(*u);
                    }
                    if (load_metadata) local_kv[key] = std::move(av);
                } else {
                    kv_fail = true;
                    break;
                }
            } else if (load_metadata) {
                GgufKvValue val;
                if (!read_gguf_kv(r, vtype, val)) {
                    kv_fail = true;
                    break;
                }
                local_kv[std::move(key)] = std::move(val);
            } else {
                skip_gguf_val(r, vtype);
            }
        }

        if (r.ok() && !kv_fail) {
            if (mf.tensor_count <= (1ULL << 22)) {
                file_tensors.reserve(static_cast<size_t>(mf.tensor_count));
            }
            for (uint64_t i = 0; i < mf.tensor_count && r.ok(); ++i) {
                GgufTensorInfo ti{};
                ti.name   = r.read_string();
                ti.n_dims = r.read<uint32_t>();
                if (!r.ok() || ti.n_dims > 4u) {
                    kv_fail = true;
                    break;
                }
                for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
                    ti.ne[d] = r.read<uint64_t>();
                }
                ti.type      = static_cast<GgmlType>(r.read<uint32_t>());
                ti.offset    = r.read<uint64_t>();
                ti.file_idx  = file_idx;
                if (!r.ok() || !ggml_tensor_bytes_checked(ti.type, ti.ne[0], ti.ne[1], ti.ne[2], ti.ne[3], &ti.byte_size)) {
                    kv_fail = true;
                    break;
                }
                file_tensors.push_back(std::move(ti));
            }
        }

        if (r.ok() && !kv_fail) {
            hdr_end_pos = r.pos();
            break;
        }
        if (no_mmap && probe_bytes < max_probe) {
            probe_bytes = std::min<size_t>(max_probe, probe_bytes * 2ULL);
            continue;
        }
        unmap_file_view(base, fsize, fd, win_handle);
        if (err) *err = kv_fail ? ("Failed reading GGUF KV in: " + path)
                                : ("Truncated or malformed GGUF header in: " + path);
        return false;
    }

    if (load_metadata) {
        for (auto& kvp : local_kv) {
            kv_[std::move(kvp.first)] = std::move(kvp.second);
        }
    }

    const uint64_t align = std::max<uint32_t>(mf.alignment, 1);
    if (align > (1ULL << 20) || (align & (align - 1ULL)) != 0ULL) {
        unmap_file_view(base, fsize, fd, win_handle);
        if (err) *err = "Invalid GGUF alignment in: " + path;
        return false;
    }
    if (hdr_end_pos > UINT64_MAX - (align - 1ULL)) {
        unmap_file_view(base, fsize, fd, win_handle);
        if (err) *err = "Header offset overflow in: " + path;
        return false;
    }
    mf.data_offset = (hdr_end_pos + align - 1) & ~(align - 1);

    for (auto& ti : file_tensors) {
        if (ti.offset > mf.file_size || mf.data_offset > mf.file_size - ti.offset ||
            ti.byte_size > mf.file_size - ti.offset - mf.data_offset) {
            unmap_file_view(base, fsize, fd, win_handle);
            if (err) *err = "Tensor out of file bounds: " + ti.name;
            return false;
        }
        const uint64_t abs_off = mf.data_offset + ti.offset;
        ti.host_ptr = no_mmap ? nullptr : (mf.mmap_base + abs_off);

        auto it = tensor_index_.find(ti.name);
        if (it != tensor_index_.end()) {
            if (overwrite_tensors) {
                tensors_[it->second] = std::move(ti);
            }
        } else {
            size_t idx = tensors_.size();
            tensor_index_[ti.name] = idx;
            tensors_.push_back(std::move(ti));
        }
    }

#ifndef _WIN32
    if (no_mmap && fd >= 0) {
#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
#endif

    files_.push_back(std::move(mf));
    return true;
}

const GgufTensorInfo* GgufArchive::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

bool GgufArchive::has_kv(const std::string& key) const {
    return kv_.find(key) != kv_.end();
}

uint32_t GgufArchive::get_u32(const std::string& key, uint32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* u = std::get_if<uint64_t>(&it->second)) return static_cast<uint32_t>(*u);
    if (auto* i = std::get_if<int64_t>(&it->second))  return static_cast<uint32_t>(*i);
    return def;
}

int32_t GgufArchive::get_i32(const std::string& key, int32_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* i = std::get_if<int64_t>(&it->second))  return static_cast<int32_t>(*i);
    if (auto* u = std::get_if<uint64_t>(&it->second)) return static_cast<int32_t>(*u);
    return def;
}

uint64_t GgufArchive::get_u64(const std::string& key, uint64_t def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* u = std::get_if<uint64_t>(&it->second)) return *u;
    if (auto* i = std::get_if<int64_t>(&it->second))  return static_cast<uint64_t>(*i);
    return def;
}

float GgufArchive::get_f32(const std::string& key, float def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* d = std::get_if<double>(&it->second)) return static_cast<float>(*d);
    return def;
}

bool GgufArchive::get_bool(const std::string& key, bool def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* b = std::get_if<bool>(&it->second)) return *b;
    return def;
}

std::string GgufArchive::get_str(const std::string& key, const std::string& def) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return def;
    if (auto* s = std::get_if<std::string>(&it->second)) return *s;
    return def;
}

std::vector<uint32_t> GgufArchive::get_u32_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* v = std::get_if<std::vector<uint32_t>>(&it->second)) return *v;
    if (auto* v = std::get_if<std::vector<uint64_t>>(&it->second)) {
        std::vector<uint32_t> out(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = static_cast<uint32_t>((*v)[i]);
        return out;
    }
    if (auto* v = std::get_if<std::vector<int32_t>>(&it->second)) {
        std::vector<uint32_t> out(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = static_cast<uint32_t>((*v)[i]);
        return out;
    }
    return {};
}

std::vector<uint64_t> GgufArchive::get_u64_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* v = std::get_if<std::vector<uint64_t>>(&it->second)) return *v;
    if (auto* v = std::get_if<std::vector<uint32_t>>(&it->second)) {
        std::vector<uint64_t> out(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = (*v)[i];
        return out;
    }
    return {};
}

std::vector<int32_t> GgufArchive::get_i32_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* v = std::get_if<std::vector<int32_t>>(&it->second)) return *v;
    if (auto* v = std::get_if<std::vector<uint32_t>>(&it->second)) {
        std::vector<int32_t> out(v->size());
        for (size_t i = 0; i < v->size(); ++i) out[i] = static_cast<int32_t>((*v)[i]);
        return out;
    }
    return {};
}

std::vector<float> GgufArchive::get_f32_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* v = std::get_if<std::vector<float>>(&it->second)) return *v;
    return {};
}

std::vector<bool> GgufArchive::get_bool_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* v = std::get_if<std::vector<bool>>(&it->second)) return *v;
    return {};
}

std::vector<std::string> GgufArchive::get_str_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return {};
    if (auto* v = std::get_if<std::vector<std::string>>(&it->second)) return *v;
    return {};
}

// ============================================================================
// Qwen4-35B-A3B Weight Loader & Scratch Allocator
// ============================================================================
namespace {

TensorRef upload_tensor(VkMegaArena& arena, const GgufArchive& arch, const std::string& name, bool required, std::string* err) {
    const GgufTensorInfo* ti = arch.find_tensor(name);
    if (!ti) {
        if (required && err) *err = "Missing required GGUF tensor: " + name;
        return {};
    }
    if (!ti->host_ptr) {
        if (err) *err = "Missing host mmap pointer for GGUF tensor: " + name;
        return {};
    }
    VkBufferRef buf = arena.alloc_copy(ti->host_ptr, ti->byte_size, 256);
    if (!buf.valid()) {
        if (err) *err = "GPU allocation failed for tensor: " + name;
        return {};
    }
    TensorRef tr{};
    tr.bda      = buf.bda;
    tr.host_ptr = buf.host_ptr ? buf.host_ptr : const_cast<uint8_t*>(ti->host_ptr);
    tr.type     = ti->type;
    for (int d = 0; d < 4; ++d) tr.ne[d] = static_cast<uint32_t>(ti->ne[d]);
    tr.bytes    = ti->byte_size;
    return tr;
}

TensorRef bind_host_tensor(const GgufArchive& arch, const std::string& name, bool required, std::string* err) {
    const GgufTensorInfo* ti = arch.find_tensor(name);
    if (!ti) {
        if (required && err) *err = "Missing required GGUF tensor: " + name;
        return {};
    }
    if (!ti->host_ptr) {
        if (err) *err = "Host mmap pointer unavailable for CPU-resident tensor: " + name;
        return {};
    }
    TensorRef tr{};
    tr.bda      = 0;
    tr.host_ptr = const_cast<uint8_t*>(ti->host_ptr);
    tr.type     = ti->type;
    for (int d = 0; d < 4; ++d) tr.ne[d] = static_cast<uint32_t>(ti->ne[d]);
    tr.bytes    = ti->byte_size;
    return tr;
}

size_t estimate_gpu_runtime_overhead_bytes(const Qwen4Config& cfg, const RuntimeOptions& opts) {
    const size_t max_seq   = static_cast<size_t>(cfg.max_seq_len);
    const size_t max_blks  = static_cast<size_t>(cfg.qsa_max_blocks());
    const size_t n_qsa_all = 11ULL;
    const size_t qsa_kv    = n_qsa_all * (2ULL * max_seq * cfg.qsa_kv_stride_bytes() +
                                          max_seq * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t) +
                                          max_blks * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t));
    const size_t n_gdn     = 30ULL;
    const size_t gdn_elem  = opts.use_bf16_deltanet_state ? 2ULL : 4ULL;
    const size_t gdn_st    = n_gdn * (static_cast<size_t>(cfg.ssm_conv_kernel - 1) * cfg.gdn_conv_channels() * sizeof(float) +
                                      static_cast<size_t>(cfg.ssm_dt_rank) * cfg.ssm_state_size * cfg.ssm_state_size * gdn_elem);
    const size_t act_misc  = 256ULL * 1024ULL * 1024ULL; // activations, TreeWY, logits, staging
    const size_t pfx_pool  = 384ULL * 1024ULL * 1024ULL; // hot prefix slots + alignment slabs
    const size_t dflash_est = opts.dflash2_gguf_path.empty() ? 0ULL : (1600ULL * 1024ULL * 1024ULL);
    const size_t sl_est     = opts.shortlist_path.empty() ? 0ULL : (32ULL * 1024ULL * 1024ULL);
    const size_t headroom   = 512ULL * 1024ULL * 1024ULL; // 1 GiB arena slab alignment & runtime slack
    return qsa_kv + gdn_st + act_misc + pfx_pool + dflash_est + sl_est + headroom;
}

int32_t compute_auto_moe_cpu_layers(const GgufArchive& arch,
                                    const Qwen4Config& cfg,
                                    const RuntimeOptions& opts) {
    if (opts.vram_budget_gb <= 0.0f || cfg.n_layers <= 0) return 0;

    size_t non_routed_bytes = 0;
    auto add_tensor_bytes = [&](const std::string& name) {
        if (const auto* ti = arch.find_tensor(name)) {
            non_routed_bytes += ti->byte_size;
        }
    };
    add_tensor_bytes("output_hc_norm.weight");
    add_tensor_bytes("output_hc_down.weight");
    add_tensor_bytes("output_hc_up.weight");
    add_tensor_bytes(arch.find_tensor("output.weight") ? "output.weight" : "token_embd.weight");

    std::vector<size_t> routed_bytes(static_cast<size_t>(cfg.n_layers), 0);
    for (const auto& ti : arch.tensors()) {
        if (ti.name.rfind("blk.", 0) != 0) continue;
        const size_t dot1 = ti.name.find('.', 4);
        if (dot1 == std::string::npos) continue;
        const int32_t il = std::atoi(ti.name.substr(4, dot1 - 4).c_str());
        const std::string suf = ti.name.substr(dot1 + 1);
        if (il >= 0 && il < cfg.n_layers &&
            (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_down_exps.weight")) {
            routed_bytes[static_cast<size_t>(il)] += ti.byte_size;
        } else if (il >= 0 && il <= cfg.n_layers) {
            non_routed_bytes += ti.byte_size;
        }
    }

    size_t total_routed_bytes = 0;
    for (size_t b : routed_bytes) total_routed_bytes += b;

    const size_t overhead_bytes = estimate_gpu_runtime_overhead_bytes(cfg, opts);
    const size_t total_gpu_est  = non_routed_bytes + total_routed_bytes + overhead_bytes;
    const size_t budget_bytes   = static_cast<size_t>(
        std::max(0.0, static_cast<double>(opts.vram_budget_gb) * 1024.0 * 1024.0 * 1024.0));

    if (total_gpu_est <= budget_bytes) {
        return 0;
    }

    size_t offloaded = 0;
    int32_t cpu_layers = 0;
    for (int32_t il = cfg.n_layers - 1; il >= 0; --il) {
        offloaded += routed_bytes[static_cast<size_t>(il)];
        ++cpu_layers;
        if (total_gpu_est - offloaded <= budget_bytes) {
            break;
        }
    }

    std::fprintf(stderr,
                 "[strix] --vram-budget-gb %.2f: GPU est %.2f GiB -> offloading %d/%d tail MoE layers to CPU (saving %.2f GiB VRAM)\n",
                 opts.vram_budget_gb,
                 static_cast<double>(total_gpu_est) / (1024.0 * 1024.0 * 1024.0),
                 cpu_layers, cfg.n_layers,
                 static_cast<double>(offloaded) / (1024.0 * 1024.0 * 1024.0));
    return cpu_layers;
}

bool load_layer_weights(VkMegaArena& arena,
                        const GgufArchive& arch,
                        const Qwen4Config& cfg,
                        int il,
                        int gdn_slot,
                        int qsa_slot,
                        bool is_mtp,
                        bool cpu_routed_moe,
                        bool dynamic_slab_moe,
                        Qwen4LayerWeights& lw,
                        std::string* err) {
    const std::string pfx = "blk." + std::to_string(il) + ".";
    if (il < 0) {
        if (err) *err = "Negative layer index";
        return false;
    }
    lw.layer_idx               = il;
    lw.is_recurrent            = (!is_mtp && il < static_cast<int>(cfg.is_recurrent.size())) ? cfg.is_recurrent[il] : false;
    lw.has_ple                 = (!is_mtp && il == cfg.ple.ple_layer && arch.find_tensor(pfx + "ple_key.weight") != nullptr);
    lw.routed_moe_on_cpu       = (!is_mtp && cpu_routed_moe);
    lw.routed_moe_dynamic_slab = (!is_mtp && !cpu_routed_moe && dynamic_slab_moe);
    lw.gdn_slot                = lw.is_recurrent ? gdn_slot : -1;
    lw.qsa_slot                = lw.is_recurrent ? -1 : qsa_slot;

    // Hyper-Connections (pre-attn + pre-ffn)
    lw.hc_attn_norm        = upload_tensor(arena, arch, pfx + "hc_attn_norm.weight", true, err);
    if (!lw.hc_attn_norm.valid()) return false;
    lw.hc_attn_down_inject = upload_tensor(arena, arch, pfx + "hc_attn_down_inject.weight", false, err);
    if (!lw.hc_attn_down_inject.valid()) {
        lw.hc_attn_down   = upload_tensor(arena, arch, pfx + "hc_attn_down.weight", true, err);
        lw.hc_attn_inject = upload_tensor(arena, arch, pfx + "hc_attn_inject.weight", true, err);
        if (!lw.hc_attn_down.valid() || !lw.hc_attn_inject.valid()) return false;
    }
    lw.hc_attn_up = upload_tensor(arena, arch, pfx + "hc_attn_up.weight", true, err);
    if (!lw.hc_attn_up.valid()) return false;

    lw.hc_ffn_norm        = upload_tensor(arena, arch, pfx + "hc_ffn_norm.weight", true, err);
    if (!lw.hc_ffn_norm.valid()) return false;
    lw.hc_ffn_down_inject = upload_tensor(arena, arch, pfx + "hc_ffn_down_inject.weight", false, err);
    if (!lw.hc_ffn_down_inject.valid()) {
        lw.hc_ffn_down   = upload_tensor(arena, arch, pfx + "hc_ffn_down.weight", true, err);
        lw.hc_ffn_inject = upload_tensor(arena, arch, pfx + "hc_ffn_inject.weight", true, err);
        if (!lw.hc_ffn_down.valid() || !lw.hc_ffn_inject.valid()) return false;
    }
    lw.hc_ffn_up = upload_tensor(arena, arch, pfx + "hc_ffn_up.weight", true, err);
    if (!lw.hc_ffn_up.valid()) return false;

    // PLE projections (blk.1)
    if (lw.has_ple) {
        lw.ple_key        = upload_tensor(arena, arch, pfx + "ple_key.weight", true, err);
        lw.ple_value      = upload_tensor(arena, arch, pfx + "ple_value.weight", true, err);
        lw.ple_norm_key   = upload_tensor(arena, arch, pfx + "ple_norm_key.weight", true, err);
        lw.ple_norm_query = upload_tensor(arena, arch, pfx + "ple_norm_query.weight", true, err);
        lw.ple_norm_conv  = upload_tensor(arena, arch, pfx + "ple_norm_conv.weight", true, err);
        lw.ple_conv1d     = upload_tensor(arena, arch, pfx + "ple_conv1d.weight", true, err);
        if (!lw.ple_key.valid() || !lw.ple_value.valid() || !lw.ple_norm_key.valid() ||
            !lw.ple_norm_query.valid() || !lw.ple_norm_conv.valid() || !lw.ple_conv1d.valid()) return false;
    }

    // Token mixer: Gated DeltaNet vs QSA
    if (lw.is_recurrent) {
        lw.attn_qkv_gate = upload_tensor(arena, arch, pfx + "attn_qkv_gate.weight", false, err);
        if (!lw.attn_qkv_gate.valid()) {
            lw.attn_qkv  = upload_tensor(arena, arch, pfx + "attn_qkv.weight", true, err);
            lw.attn_gate = upload_tensor(arena, arch, pfx + "attn_gate.weight", true, err);
            if (!lw.attn_qkv.valid() || !lw.attn_gate.valid()) return false;
        }
        lw.ssm_beta_alpha = upload_tensor(arena, arch, pfx + "ssm_beta_alpha.weight", false, err);
        if (!lw.ssm_beta_alpha.valid()) {
            lw.ssm_beta  = upload_tensor(arena, arch, pfx + "ssm_beta.weight", true, err);
            lw.ssm_alpha = upload_tensor(arena, arch, pfx + "ssm_alpha.weight", true, err);
            if (!lw.ssm_beta.valid() || !lw.ssm_alpha.valid()) return false;
        }
        lw.ssm_conv1d  = upload_tensor(arena, arch, pfx + "ssm_conv1d.weight", true, err);
        lw.ssm_dt_bias = upload_tensor(arena, arch, pfx + "ssm_dt.bias", true, err);
        lw.ssm_a       = upload_tensor(arena, arch, pfx + "ssm_a", true, err);
        lw.ssm_norm    = upload_tensor(arena, arch, pfx + "ssm_norm.weight", true, err);
        lw.ssm_out     = upload_tensor(arena, arch, pfx + "ssm_out.weight", true, err);
        if (!lw.ssm_conv1d.valid() || !lw.ssm_dt_bias.valid() || !lw.ssm_a.valid() ||
            !lw.ssm_norm.valid() || !lw.ssm_out.valid()) return false;
    } else {
        lw.attn_q      = upload_tensor(arena, arch, pfx + "attn_q.weight", true, err);
        lw.attn_k      = upload_tensor(arena, arch, pfx + "attn_k.weight", true, err);
        lw.attn_v      = upload_tensor(arena, arch, pfx + "attn_v.weight", true, err);
        lw.attn_output = upload_tensor(arena, arch, pfx + "attn_output.weight", true, err);
        lw.attn_q_norm = upload_tensor(arena, arch, pfx + "attn_q_norm.weight", true, err);
        lw.attn_k_norm = upload_tensor(arena, arch, pfx + "attn_k_norm.weight", true, err);
        lw.idx_q_proj  = upload_tensor(arena, arch, pfx + "indexer.q_proj.weight", true, err);
        lw.idx_k_proj  = upload_tensor(arena, arch, pfx + "indexer.k_proj.weight", true, err);
        lw.idx_q_norm  = upload_tensor(arena, arch, pfx + "indexer.q_norm.weight", true, err);
        lw.idx_k_norm  = upload_tensor(arena, arch, pfx + "indexer.k_norm.weight", true, err);
        if (!lw.attn_q.valid() || !lw.attn_k.valid() || !lw.attn_v.valid() ||
            !lw.attn_output.valid() || !lw.attn_q_norm.valid() || !lw.attn_k_norm.valid() ||
            !lw.idx_q_proj.valid() || !lw.idx_k_proj.valid() ||
            !lw.idx_q_norm.valid() || !lw.idx_k_norm.valid()) return false;
    }

    // MoE FFN + Shared Expert (keep ffn_*_exps host-resident when CPU-MoE or dynamic VRAM slab cache is active!)
    lw.ffn_gate_inp       = upload_tensor(arena, arch, pfx + "ffn_gate_inp.weight", true, err);
    const bool host_routed_moe = lw.routed_moe_on_cpu || lw.routed_moe_dynamic_slab;
    if (host_routed_moe) {
        lw.ffn_gate_exps  = bind_host_tensor(arch, pfx + "ffn_gate_exps.weight", true, err);
        lw.ffn_up_exps    = bind_host_tensor(arch, pfx + "ffn_up_exps.weight", true, err);
        lw.ffn_down_exps  = bind_host_tensor(arch, pfx + "ffn_down_exps.weight", true, err);
    } else {
        lw.ffn_gate_exps  = upload_tensor(arena, arch, pfx + "ffn_gate_exps.weight", true, err);
        lw.ffn_up_exps    = upload_tensor(arena, arch, pfx + "ffn_up_exps.weight", true, err);
        lw.ffn_down_exps  = upload_tensor(arena, arch, pfx + "ffn_down_exps.weight", true, err);
    }
    lw.ffn_gate_inp_shexp = upload_tensor(arena, arch, pfx + "ffn_gate_inp_shexp.weight", true, err);
    lw.ffn_gate_shexp     = upload_tensor(arena, arch, pfx + "ffn_gate_shexp.weight", true, err);
    lw.ffn_up_shexp       = upload_tensor(arena, arch, pfx + "ffn_up_shexp.weight", true, err);
    lw.ffn_down_shexp     = upload_tensor(arena, arch, pfx + "ffn_down_shexp.weight", true, err);
    const bool routed_ok = host_routed_moe
        ? (lw.ffn_gate_exps.host_ptr != nullptr && lw.ffn_up_exps.host_ptr != nullptr && lw.ffn_down_exps.host_ptr != nullptr)
        : (lw.ffn_gate_exps.valid() && lw.ffn_up_exps.valid() && lw.ffn_down_exps.valid());
    if (!lw.ffn_gate_inp.valid() || !routed_ok || !lw.ffn_gate_inp_shexp.valid() ||
        !lw.ffn_gate_shexp.valid() || !lw.ffn_up_shexp.valid() || !lw.ffn_down_shexp.valid()) return false;

    if (cfg.moe_ffn <= 0 || cfg.d_model <= 0 || cfg.n_experts <= 0) {
        if (err) *err = "Invalid MoE dimensions in layer " + std::to_string(il);
        return false;
    }
    const uint64_t g_row = ggml_row_bytes(lw.ffn_gate_exps.type, cfg.d_model);
    const uint64_t u_row = ggml_row_bytes(lw.ffn_up_exps.type, cfg.d_model);
    const uint64_t d_row = ggml_row_bytes(lw.ffn_down_exps.type, cfg.moe_ffn);
    if (g_row == 0 || u_row == 0 || d_row == 0 ||
        static_cast<uint64_t>(cfg.moe_ffn) > UINT64_MAX / g_row ||
        static_cast<uint64_t>(cfg.moe_ffn) > UINT64_MAX / u_row ||
        static_cast<uint64_t>(cfg.d_model) > UINT64_MAX / d_row) {
        if (err) *err = "Expert stride overflow in layer " + std::to_string(il);
        return false;
    }
    lw.gate_exp_stride = static_cast<uint64_t>(cfg.moe_ffn) * g_row;
    lw.up_exp_stride   = static_cast<uint64_t>(cfg.moe_ffn) * u_row;
    lw.down_exp_stride = static_cast<uint64_t>(cfg.d_model) * d_row;
    const uint64_t nexp = static_cast<uint64_t>(cfg.n_experts);
    if (nexp > lw.ffn_gate_exps.bytes / lw.gate_exp_stride ||
        nexp > lw.ffn_up_exps.bytes / lw.up_exp_stride ||
        nexp > lw.ffn_down_exps.bytes / lw.down_exp_stride) {
        if (err) *err = "Routed expert tensor smaller than n_experts * stride in layer " + std::to_string(il);
        return false;
    }

    // MTP nextn projections on blk.40
    if (is_mtp) {
        lw.nextn_eh_proj      = upload_tensor(arena, arch, pfx + "nextn.eh_proj.weight", true, err);
        lw.nextn_enorm        = upload_tensor(arena, arch, pfx + "nextn.enorm.weight", true, err);
        lw.nextn_hnorm        = upload_tensor(arena, arch, pfx + "nextn.hnorm.weight", true, err);
        lw.nextn_hc_head_norm = upload_tensor(arena, arch, pfx + "nextn.hc_head_norm.weight", true, err);
        lw.nextn_hc_head_down = upload_tensor(arena, arch, pfx + "nextn.hc_head_down.weight", true, err);
        lw.nextn_hc_head_up   = upload_tensor(arena, arch, pfx + "nextn.hc_head_up.weight", true, err);
        if (!lw.nextn_eh_proj.valid() || !lw.nextn_enorm.valid() || !lw.nextn_hnorm.valid() ||
            !lw.nextn_hc_head_norm.valid() || !lw.nextn_hc_head_down.valid() || !lw.nextn_hc_head_up.valid()) {
            return false;
        }
    }
    return true;
}

} // namespace

bool load_qwen4_weights(VkRuntime& rt,
                        const std::string& trunk_gguf_path,
                        const RuntimeOptions& opts,
                        Qwen4Weights& out_weights,
                        std::string* err) {
    if (!out_weights.archive.open(trunk_gguf_path, err)) {
        return false;
    }

    bool use_engram_direct = false;
    if (opts.engram_direct >= 0) {
        use_engram_direct = (opts.engram_direct != 0);
    } else if (const char* e = std::getenv("STRIX_ENGRAM_DIRECT")) {
        use_engram_direct = (std::atoi(e) != 0);
    }

    if (!opts.engram_gguf_path.empty()) {
        if (!out_weights.archive.attach_shard(opts.engram_gguf_path, /*overwrite=*/false, /*random_access=*/true, err, /*no_mmap=*/use_engram_direct)) {
            return false;
        }
    } else {
        const std::string shard2_path = resolve_split_gguf_second_shard(trunk_gguf_path);
        if (!shard2_path.empty()) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(std::filesystem::path(shard2_path), ec) && !ec) {
                std::fprintf(stderr,
                             "[strix] Auto-attaching split shard 2/2: %s (engram_direct=%d)\n",
                             shard2_path.c_str(), use_engram_direct ? 1 : 0);
                if (!out_weights.archive.attach_shard(shard2_path, /*overwrite=*/false, /*random_access=*/true, err, /*no_mmap=*/use_engram_direct)) {
                    return false;
                }
            }
        }
    }

    if (!opts.mtp_gguf_path.empty()) {
        // Standalone MTP GGUF: attach without overwriting trunk output.weight / token_embd.weight,
        // or overwrite blk.40.* only — note we only need embedded blk.40 unless caller explicitly asks.
        if (!out_weights.archive.attach_shard(opts.mtp_gguf_path, /*overwrite=*/false, /*random_access=*/false, err)) {
            return false;
        }
    }

    const GgufArchive& a = out_weights.archive;
    const std::string arch = a.get_str("general.architecture", "qwen4exp");
    const std::string k = arch + ".";

    Qwen4Config& c = out_weights.cfg;
    c.n_layer_all     = static_cast<int32_t>(a.get_u32(k + "block_count", 41));
    int32_t nextn_cnt = static_cast<int32_t>(a.get_u32(k + "nextn_predict_layers", 1));
    c.n_layers        = std::max(1, c.n_layer_all - nextn_cnt);
    c.d_model         = static_cast<int32_t>(a.get_u32(k + "embedding_length", 2048));
    c.context_length  = static_cast<int32_t>(a.get_u32(k + "context_length", 1048576));
    c.rms_eps         = a.get_f32(k + "attention.layer_norm_rms_epsilon", 1e-6f);
    c.n_heads         = static_cast<int32_t>(a.get_u32(k + "attention.head_count", 16));
    c.n_kv_heads      = static_cast<int32_t>(a.get_u32(k + "attention.head_count_kv", 2));
    c.head_dim        = static_cast<int32_t>(a.get_u32(k + "attention.key_length", 256));
    c.rope_dim        = static_cast<int32_t>(a.get_u32(k + "rope.dimension_count", 64));
    c.rope_freq_base  = a.get_f32(k + "rope.freq_base", 10000000.0f);

    auto rsec = a.get_i32_arr(k + "rope.dimension_sections");
    for (size_t i = 0; i < 4 && i < rsec.size(); ++i) c.rope_sections[i] = rsec[i];

    c.idx_n_heads     = static_cast<int32_t>(a.get_u32(k + "attention.indexer.head_count", 4));
    c.idx_head_dim    = static_cast<int32_t>(a.get_u32(k + "attention.indexer.key_length", 128));
    c.idx_top_k       = static_cast<int32_t>(a.get_u32(k + "attention.indexer.top_k", 2048));

    c.ssm_conv_kernel = static_cast<int32_t>(a.get_u32(k + "ssm.conv_kernel", 4));
    c.ssm_state_size  = static_cast<int32_t>(a.get_u32(k + "ssm.state_size", 128));
    c.ssm_n_group     = static_cast<int32_t>(a.get_u32(k + "ssm.group_count", 16));
    c.ssm_dt_rank     = static_cast<int32_t>(a.get_u32(k + "ssm.time_step_rank", 32));
    c.ssm_inner_size  = static_cast<int32_t>(a.get_u32(k + "ssm.inner_size", 4096));

    c.hc_count        = static_cast<int32_t>(a.get_u32(k + "hyper_connection.count", 4));
    c.hc_low_rank     = static_cast<int32_t>(a.get_u32(k + "hyper_connection.low_rank", 256));

    c.n_experts       = static_cast<int32_t>(a.get_u32(k + "expert_count", 256));
    c.top_k           = static_cast<int32_t>(a.get_u32(k + "expert_used_count", 8));
    c.moe_ffn         = static_cast<int32_t>(a.get_u32(k + "expert_feed_forward_length", 512));
    c.shared_ffn      = static_cast<int32_t>(a.get_u32(k + "expert_shared_feed_forward_length", 512));

    c.eos_token_id    = a.get_i32("tokenizer.ggml.eos_token_id", 248046);
    c.pad_token_id    = a.get_i32("tokenizer.ggml.padding_token_id", 248044);

    // PLE metadata
    auto ple_layers = a.get_u32_arr(k + "ple.layers");
    if (!ple_layers.empty()) c.ple.ple_layer = static_cast<int32_t>(ple_layers[0]);
    c.ple.ngram_size      = static_cast<int32_t>(a.get_u32(k + "ple.ngram_size", 3));
    c.ple.heads_per_ngram = static_cast<int32_t>(a.get_u32(k + "ple.heads_per_ngram", 8));
    c.ple.head_dim        = static_cast<int32_t>(a.get_u32(k + "embedding_length_per_layer_input", 128));
    c.ple.conv_kernel     = static_cast<int32_t>(a.get_u32(k + "ple.conv_kernel", 4));
    c.ple.eos_token_id    = a.get_i32(k + "ple.eos_token_id", 248044);
    c.ple.image_token_id  = a.get_i32(k + "ple.image_token_id", 248056);

    auto mults = a.get_u64_arr(k + "ple.layer_multipliers");
    for (size_t i = 0; i < 3 && i < mults.size(); ++i) c.ple.multipliers[i] = mults[i];
    auto h_offs = a.get_u64_arr(k + "ple.head_offsets");
    for (size_t i = 0; i < 16 && i < h_offs.size(); ++i) c.ple.head_offsets[i] = h_offs[i];
    auto h_voc = a.get_u64_arr(k + "ple.head_vocab_sizes");
    for (size_t i = 0; i < 16 && i < h_voc.size(); ++i) c.ple.head_vocab_sizes[i] = h_voc[i];

    c.is_recurrent = a.get_bool_arr(k + "attention.recurrent_layers");
    if (static_cast<int32_t>(c.is_recurrent.size()) < c.n_layer_all) {
        c.is_recurrent.resize(c.n_layer_all, false);
        int32_t interval = static_cast<int32_t>(a.get_u32(k + "full_attention_interval", 4));
        if (interval <= 0) {
            if (err) *err = "Invalid full_attention_interval (must be > 0)";
            return false;
        }
        for (int i = 0; i < c.n_layers; ++i) {
            c.is_recurrent[i] = ((i + 1) % interval != 0);
        }
    }
    c.compress_ratios = a.get_u32_arr(k + "attention.compress_ratios");
    for (uint32_t r : c.compress_ratios) {
        if (r > 0) { c.idx_kpool = static_cast<int32_t>(r); break; }
    }

    // Tier 2 GGUF metadata auto-detection (strix.hadamard*, strix.tier2)
    c.strix_hadamard          = a.get_bool("strix.hadamard", false);
    c.strix_hadamard_attn     = a.get_bool("strix.hadamard_attn", c.strix_hadamard);
    c.strix_hadamard_moe_in   = a.get_bool("strix.hadamard_moe_in", c.strix_hadamard);
    c.strix_hadamard_moe_down = a.get_bool("strix.hadamard_moe_down", false);
    c.strix_tier2_mode        = a.get_str("strix.tier2", "");

    c.max_seq_len = std::min(opts.max_seq_len, c.context_length);
    c.max_batch   = std::max(8, opts.max_batch);
    c.kv_int8     = opts.use_int8_kv;

    if (opts.moe_cpu_layers > 0) {
        c.moe_cpu_layers = std::clamp(opts.moe_cpu_layers, 0, c.n_layers);
    } else if (opts.vram_budget_gb > 0.0f) {
        c.moe_cpu_layers = compute_auto_moe_cpu_layers(a, c, opts);
    } else {
        c.moe_cpu_layers = 0;
    }

    // Vocab size from output.weight or token_embd.weight
    const GgufTensorInfo* out_ti = a.find_tensor("output.weight");
    const GgufTensorInfo* emb_ti = a.find_tensor("token_embd.weight");
    if (!emb_ti) {
        if (err) *err = "Missing token_embd.weight in GGUF";
        return false;
    }
    if (c.n_layer_all <= 0 || c.n_layer_all > 512 || c.d_model <= 0 || c.d_model > 65536 ||
        c.context_length <= 0 || c.n_heads <= 0 || c.n_kv_heads <= 0 || c.head_dim <= 0 ||
        c.ssm_conv_kernel <= 0 || !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f ||
        !std::isfinite(c.rope_freq_base) || c.rope_freq_base <= 0.0f) {
        if (err) *err = "Invalid or non-finite GGUF model hyperparameters";
        return false;
    }

    c.vocab_size = static_cast<int32_t>(emb_ti->ne[1]);
    if (c.vocab_size <= 0 || c.vocab_size > 2'000'000) {
        if (err) *err = "Invalid vocab_size in GGUF";
        return false;
    }
    out_weights.tok_embd_host_ptr = emb_ti->host_ptr;
    out_weights.tok_embd_type     = emb_ti->type;

    // Initialize 2 MiB-aligned Vulkan weight arena:
    // Use 128 MiB slabs on discrete <=16 GiB GPUs (avoids up to ~800 MiB of 1 GiB tail waste),
    // keeping 1 GiB slabs on large UMA / high-VRAM GPUs.
    const bool compact_vram = (!rt.caps().is_unified_memory &&
                               rt.caps().device_local_bytes > 0ULL &&
                               rt.caps().device_local_bytes <= (16ULL << 30));
    // On discrete <=16 GiB GPUs, cap default prefill batch to 256 unless caller passed --batch,
    // amortizing Tier-1 PCIe cold-expert reads across 256 tokens (~4x faster prefill for ~100 MiB scratch).
    if (compact_vram && !opts.max_batch_explicit && c.max_batch > 256) {
        c.max_batch = 256;
    }
    const size_t weight_slab_bytes = compact_vram ? (128ULL * 1024ULL * 1024ULL) : (1024ULL * 1024ULL * 1024ULL);
    out_weights.weight_arena.init(&rt, weight_slab_bytes, /*host_cached=*/false, /*device_only=*/true);

    // Upload final HC mixer + output head first (hot every token)
    out_weights.output_hc_norm = upload_tensor(out_weights.weight_arena, a, "output_hc_norm.weight", true, err);
    out_weights.output_hc_down = upload_tensor(out_weights.weight_arena, a, "output_hc_down.weight", true, err);
    out_weights.output_hc_up   = upload_tensor(out_weights.weight_arena, a, "output_hc_up.weight", true, err);
    out_weights.output         = upload_tensor(out_weights.weight_arena, a, out_ti ? "output.weight" : "token_embd.weight", true, err);
    if (!out_weights.output_hc_norm.valid() || !out_weights.output_hc_down.valid() ||
        !out_weights.output_hc_up.valid() || !out_weights.output.valid()) {
        return false;
    }

    // Upload all 40 trunk layers:
    // - tail moe_cpu_layers keep routed experts on host CPU
    // - when --expert-vram-mb / --vram-expert-mb > 0, OR on discrete GPUs whose VRAM cannot fit all
    //   static experts + trunk + WDDM reserve, ALL trunk layers keep routed experts on host mmap
    //   and stream hot experts into the unified ExpertMemoryManager dynamic VRAM slab pool!
    out_weights.layers.resize(c.n_layers);
    int gdn_slot = 0;
    int qsa_slot = 0;
    const int32_t first_cpu_layer = c.n_layers - c.moe_cpu_layers;
    bool auto_slab = false;
    if (opts.vram_expert_budget_mb == 0u && c.moe_cpu_layers == 0 && opts.vram_budget_gb <= 0.0f &&
        opts.strixe2_cold_dir.empty() && !rt.caps().is_unified_memory && rt.caps().device_local_bytes > 0ULL) {
        uint64_t est_exps_bytes = 0ULL;
        for (int il = 0; il < c.n_layers; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            for (const char* suf : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                if (const GgufTensorInfo* ti = a.find_tensor(pfx + suf)) {
                    est_exps_bytes += ti->byte_size;
                }
            }
        }
#ifdef _WIN32
        constexpr uint64_t kAutoReserve = 4ULL << 30; // ~2.5 GiB trunk+KV+scratch + 1.5 GiB WDDM floor
#else
        constexpr uint64_t kAutoReserve = 3ULL << 30;
#endif
        if (est_exps_bytes > 0ULL && (est_exps_bytes + kAutoReserve) > rt.caps().device_local_bytes) {
            auto_slab = true;
        }
    }
    out_weights.auto_dynamic_slab = auto_slab;
    const bool dynamic_slab_all = (opts.vram_expert_budget_mb > 0u || !opts.strixe2_cold_dir.empty() || auto_slab);
    for (int il = 0; il < c.n_layers; ++il) {
        bool is_recr  = c.is_recurrent[il];
        bool cpu_moe  = (c.moe_cpu_layers > 0 && il >= first_cpu_layer);
        bool slab_moe = dynamic_slab_all && !cpu_moe;
        if (!load_layer_weights(out_weights.weight_arena, a, c, il,
                                is_recr ? gdn_slot : -1,
                                is_recr ? -1 : qsa_slot,
                                /*is_mtp=*/false,
                                cpu_moe,
                                slab_moe,
                                out_weights.layers[il], err)) {
            return false;
        }
        if (is_recr) gdn_slot++; else qsa_slot++;
    }
    out_weights.n_gdn_layers = gdn_slot;
    out_weights.n_qsa_layers = qsa_slot;

    // Upload embedded MTP blk.40 if present and enabled.
    // Skip uploading blk.40 (566 MiB of static Q5_K experts + 42 MiB 11th QSA KV) when --mtp 0,
    // OR on discrete <=16 GiB GPUs when --dflash2 is active (unless caller explicitly forced --mtp 1).
    const bool want_embedded_mtp = opts.use_mtp && !(compact_vram && !opts.dflash2_gguf_path.empty() && !opts.mtp_explicit);
    const std::string mtp_pfx = "blk." + std::to_string(c.n_layers) + ".";
    if (want_embedded_mtp && a.find_tensor(mtp_pfx + "nextn.eh_proj.weight") != nullptr) {
        if (!load_layer_weights(out_weights.weight_arena, a, c, c.n_layers,
                                -1, qsa_slot, /*is_mtp=*/true,
                                /*cpu_routed_moe=*/false,
                                /*dynamic_slab_moe=*/false,
                                out_weights.mtp_layer, err)) {
            return false;
        }
        out_weights.has_mtp_layer = true;
        c.has_mtp = true;
    } else {
        out_weights.has_mtp_layer = false;
        c.has_mtp = false;
    }

    return true;
}

bool alloc_qwen4_scratch(VkRuntime& rt,
                         const Qwen4Config& cfg,
                         const RuntimeOptions& opts,
                         Qwen4Scratch& sc,
                         std::string* err) {
    const bool compact_vram = (!rt.caps().is_unified_memory &&
                               rt.caps().device_local_bytes > 0ULL &&
                               rt.caps().device_local_bytes <= (16ULL << 30));
    sc.state_arena.init(&rt, compact_vram ? (64ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL),
                        /*host_cached=*/false, /*device_only=*/true);

    bool alloc_ok = true;
    auto alloc_z = [&](size_t bytes) -> VkBufferRef {
        auto r = sc.state_arena.alloc_zeroed(bytes, 256);
        if (bytes > 0 && !r.valid()) alloc_ok = false;
        return r;
    };
    auto alloc_hz = [&](size_t bytes) -> VkBufferRef {
        auto r = sc.state_arena.alloc_host_zeroed(bytes, 256);
        if (bytes > 0 && !r.valid()) alloc_ok = false;
        return r;
    };

    const size_t B    = static_cast<size_t>(cfg.max_batch);
    const size_t Kver = static_cast<size_t>(cfg.max_verify_k);
    const size_t D    = static_cast<size_t>(cfg.d_model);
    const size_t HC   = static_cast<size_t>(cfg.hc_count);
    const size_t HCD  = static_cast<size_t>(cfg.hc_dim());
    const size_t nGDN = 30;
    const size_t nQSA = cfg.has_mtp ? 11 : 10; // 10 trunk (+ 1 MTP blk.40 only when loaded)

    sc.step_ctrl = alloc_hz(sizeof(StepControlBlock));
    sc.tok_ids   = alloc_hz(B * sizeof(int32_t));
    sc.emb_in    = alloc_hz(B * D * sizeof(float));
    sc.res_hc    = alloc_z(B * HCD * sizeof(float));
    sc.hc_xn     = alloc_z(B * HCD * sizeof(float));
    sc.hc_lo_inj = alloc_z(B * (cfg.hc_low_rank + HC) * sizeof(float));
    sc.hc_up     = alloc_z(B * HCD * sizeof(float));
    sc.mixed     = alloc_z(B * D * sizeof(float));
    sc.proj_out  = alloc_z(B * D * sizeof(float));

    const size_t max_q8_cols = 12288;
    sc.q8_act_q  = alloc_z(B * max_q8_cols);
    sc.q8_act_ds = alloc_z(B * (max_q8_cols / 32) * 2 * sizeof(float));

    // PLE scratch & history (blk.1)
    const size_t ple_hist_slots = static_cast<size_t>(cfg.ple.conv_history_slots());
    sc.ple_emb       = alloc_hz(B * cfg.ple.emb_dim() * sizeof(float));
    sc.ple_key       = alloc_z(B * HCD * sizeof(float));
    sc.ple_val       = alloc_z(B * D * sizeof(float));
    sc.ple_gated     = alloc_z(B * HCD * sizeof(float));
    sc.ple_normed    = alloc_z(B * HCD * sizeof(float));
    sc.ple_conv_hist = alloc_z(ple_hist_slots * HCD * sizeof(float));
    sc.ple_conv_snap = alloc_z(Kver * ple_hist_slots * HCD * sizeof(float));

    // Gated DeltaNet scratch + persistent states + TreeWY verify state
    const size_t conv_ch = static_cast<size_t>(cfg.gdn_conv_channels()); // 8192
    const size_t inner   = static_cast<size_t>(cfg.ssm_inner_size);      // 4096
    const size_t state_elem_bytes = opts.use_bf16_deltanet_state ? 2u : 4u;

    sc.gdn_qkvz      = alloc_z(B * (conv_ch + inner) * sizeof(float));
    sc.gdn_ba        = alloc_z(B * 2 * cfg.ssm_dt_rank * sizeof(float));
    sc.gdn_conv_out  = alloc_z(B * conv_ch * sizeof(float));
    sc.gdn_y         = alloc_z(B * inner * sizeof(float));
    sc.gdn_out_q8_q  = alloc_z(B * inner);
    sc.gdn_out_q8_ds = alloc_z(B * (inner / 32) * 2 * sizeof(float));

    sc.gdn_conv_state.resize(nGDN);
    sc.gdn_rec_state.resize(nGDN);
    for (size_t i = 0; i < nGDN; ++i) {
        sc.gdn_conv_state[i] = alloc_z((cfg.ssm_conv_kernel - 1) * conv_ch * sizeof(float));
        sc.gdn_rec_state[i]  = alloc_z(static_cast<size_t>(cfg.ssm_dt_rank) * cfg.ssm_state_size * cfg.ssm_state_size * state_elem_bytes);
    }

    sc.tree_u           = alloc_z(nGDN * Kver * cfg.ssm_dt_rank * cfg.ssm_state_size * sizeof(float));
    sc.tree_k           = alloc_z(nGDN * Kver * cfg.ssm_n_group * cfg.ssm_state_size * sizeof(float));
    sc.tree_gamma       = alloc_z(nGDN * Kver * cfg.ssm_dt_rank * sizeof(float));
    sc.tree_parents     = alloc_hz(Kver * sizeof(int32_t));
    sc.tree_accept_path = alloc_hz(Kver * sizeof(int32_t));
    sc.gdn_conv_snap    = alloc_z(nGDN * Kver * (cfg.ssm_conv_kernel - 1) * conv_ch * sizeof(float));

    // QSA + Lightning Indexer scratch & KV caches (10 trunk + 1 MTP)
    const size_t q_dim     = static_cast<size_t>(cfg.n_heads) * cfg.head_dim;       // 4096
    const size_t kv_dim    = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;    // 512
    const size_t max_seq   = static_cast<size_t>(cfg.max_seq_len);
    const size_t max_blks  = static_cast<size_t>(cfg.qsa_max_blocks());
    const size_t max_sel   = static_cast<size_t>(cfg.qsa_max_sel());                // 2051

    sc.q_full        = alloc_z(B * 2 * q_dim * sizeof(float));
    sc.q             = alloc_z(B * q_dim * sizeof(float));
    sc.q_gate        = alloc_z(B * q_dim * sizeof(float));
    sc.k_cur         = alloc_z(B * kv_dim * sizeof(float));
    sc.v_cur         = alloc_z(B * kv_dim * sizeof(float));
    sc.attn_out      = alloc_z(B * q_dim * sizeof(float));
    sc.idx_q         = alloc_z(B * cfg.idx_n_heads * cfg.idx_head_dim * sizeof(float));
    sc.idx_k_raw     = alloc_z(B * cfg.idx_head_dim * sizeof(float));
    sc.idx_scores    = alloc_z(B * max_blks * sizeof(float));
    sc.idx_sel_cells = alloc_z(B * max_sel * sizeof(uint32_t));
    sc.idx_sel_count = alloc_z(B * sizeof(uint32_t));

    sc.k_cache.resize(nQSA);
    sc.v_cache.resize(nQSA);
    sc.idx_k_raw_cache.resize(nQSA);
    sc.idx_k_pool_cache.resize(nQSA);
    const size_t kv_stride_bytes = cfg.qsa_kv_stride_bytes();
    for (size_t i = 0; i < nQSA; ++i) {
        sc.k_cache[i]          = alloc_z(max_seq * kv_stride_bytes);
        sc.v_cache[i]          = alloc_z(max_seq * kv_stride_bytes);
        sc.idx_k_raw_cache[i]  = alloc_z(max_seq * cfg.idx_head_dim * sizeof(uint16_t));
        sc.idx_k_pool_cache[i] = alloc_z(max_blks * cfg.idx_head_dim * sizeof(uint16_t));
    }

    // MoE scratch + token-grouped indirect dispatch buffers
    const size_t topk = static_cast<size_t>(cfg.top_k);
    const size_t mffn = static_cast<size_t>(cfg.moe_ffn);
    const size_t sffn = static_cast<size_t>(cfg.shared_ffn);

    sc.router_logits    = alloc_z(B * cfg.n_experts * sizeof(float));
    sc.topk_ids         = alloc_z(B * topk * sizeof(uint32_t));
    sc.topk_weights     = alloc_z(B * topk * sizeof(float));
    sc.topk_active_k    = alloc_z(B * sizeof(uint32_t));
    sc.shared_gate      = alloc_z(B * sizeof(float));
    sc.moe_act_f32      = alloc_z(B * topk * mffn * sizeof(float));
    sc.moe_act_q8_q     = alloc_z(B * topk * mffn);
    sc.moe_act_q8_ds    = alloc_z(B * topk * (mffn / 32) * 2 * sizeof(float));
    sc.moe_down         = alloc_z(B * topk * D * sizeof(float));
    sc.sh_act_f32       = alloc_z(B * sffn * sizeof(float));
    sc.sh_act_q8_q      = alloc_z(B * sffn);
    sc.sh_act_q8_ds     = alloc_z(B * (sffn / 32) * 2 * sizeof(float));
    sc.sh_down          = alloc_z(B * D * sizeof(float));

    sc.moe_sorted_pairs = alloc_z(B * topk * sizeof(uint32_t));
    sc.moe_sorted_toks  = alloc_z(B * topk * sizeof(uint32_t));
    sc.moe_group_expert = alloc_z(cfg.n_experts * sizeof(uint32_t));
    sc.moe_group_start  = alloc_z(cfg.n_experts * sizeof(uint32_t));
    sc.moe_group_count  = alloc_z(cfg.n_experts * sizeof(uint32_t));
    sc.moe_group_meta   = alloc_z(4 * sizeof(uint32_t));
    sc.moe_indirect_cmd = alloc_z(8 * sizeof(uint32_t));

    // MTP + LM Head + Shortlist + CSV-SVD buffers
    sc.mtp_h_in         = alloc_z(Kver * HCD * sizeof(float));
    sc.mtp_res_hc       = alloc_z(Kver * HCD * sizeof(float));
    sc.mtp_e_norm       = alloc_z(Kver * D * sizeof(float));
    sc.mtp_h_norm       = alloc_z(Kver * HCD * sizeof(float));
    sc.mtp_eh_concat    = alloc_z(Kver * HC * (2 * D) * sizeof(float));
    sc.final_hidden     = alloc_hz(Kver * D * sizeof(float));
    sc.logits           = alloc_hz(Kver * cfg.vocab_size * sizeof(float));
    sc.shortlist_logits = alloc_hz(16384 * sizeof(float));
    sc.csv_cand_ids     = alloc_hz(Kver * 4096 * sizeof(uint32_t));
    sc.csv_cand_logits  = alloc_hz(Kver * 4096 * sizeof(float));
    sc.argmax_out       = alloc_hz(Kver * sizeof(uint32_t));
    sc.argmax_val       = alloc_hz(Kver * sizeof(float));
    sc.lm_extrema_ids   = alloc_z(Kver * 4096 * sizeof(uint32_t));
    sc.lm_extrema_vals  = alloc_z(Kver * 4096 * sizeof(float));

    if (cfg.moe_cpu_layers > 0) {
        auto align64 = [](size_t n) -> size_t { return (n + 63ULL) & ~63ULL; };
        auto& lay = sc.moe_cpu_layout;
        size_t off = 0;
        lay.mixed_off        = off; off += align64(B * D * sizeof(float));
        lay.topk_ids_off     = off; off += align64(B * topk * sizeof(uint32_t));
        lay.topk_weights_off = off; off += align64(B * topk * sizeof(float));
        lay.topk_act_k_off   = off; off += align64(B * sizeof(uint32_t));
        lay.shared_gate_off  = off; off += align64(B * sizeof(float));
        lay.sh_down_off      = off; off += align64(B * D * sizeof(float));
        lay.proj_out_off     = off; off += align64(B * D * sizeof(float));
        lay.total_bytes      = off;
        sc.moe_cpu_xfer      = rt.alloc_buffer(lay.total_bytes, /*host_cached=*/true, /*device_only=*/false);
        if (!sc.moe_cpu_xfer.valid() || !sc.moe_cpu_xfer.host_ptr) {
            if (err) *err = "Failed to allocate host-cached Tiered CPU-MoE transfer buffer";
            return false;
        }
    }

    if (!alloc_ok || !sc.step_ctrl.valid() || !sc.logits.valid() || sc.k_cache.empty() || !sc.k_cache.back().valid()) {
        if (err) *err = "Failed to allocate Qwen4 scratch/state buffers";
        return false;
    }

    reset_qwen4_state(rt, sc);
    return true;
}

void reset_qwen4_state(VkRuntime& rt, Qwen4Scratch& sc) {
    if (sc.step_ctrl.host_ptr) {
        *static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr) = StepControlBlock{};
    }
    std::vector<VkBufferRef> to_zero;
    to_zero.reserve(1 + sc.gdn_conv_state.size() + sc.gdn_rec_state.size()
                      + sc.idx_k_raw_cache.size() + sc.idx_k_pool_cache.size());
    if (sc.ple_conv_hist.valid()) to_zero.push_back(sc.ple_conv_hist);
    for (const auto& b : sc.gdn_conv_state)   if (b.valid()) to_zero.push_back(b);
    for (const auto& b : sc.gdn_rec_state)    if (b.valid()) to_zero.push_back(b);
    for (const auto& b : sc.idx_k_raw_cache)  if (b.valid()) to_zero.push_back(b);
    for (const auto& b : sc.idx_k_pool_cache) if (b.valid()) to_zero.push_back(b);
    if (!to_zero.empty()) {
        rt.zero_buffers(to_zero.data(), to_zero.size());
    }
}

} // namespace strix
