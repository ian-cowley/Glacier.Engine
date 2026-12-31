#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace strix {

// Standard GGML / GGUF v3 tensor quantization types.
enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    MXFP4   = 39,
    // Tier 2 Glacier NariQ / Trellis extensions (optional)
    TRL2    = 102,
    TRL3    = 103,
};

// Number of scalar elements per quantization block.
uint32_t ggml_type_block_size(GgmlType t);

// Byte size of one quantization block.
uint32_t ggml_type_byte_size(GgmlType t);

// Human-readable name (e.g. "Q4_K", "Q8_0", "BF16").
const char* ggml_type_name(GgmlType t);

// Exact byte size of one row of ne0 elements.
size_t ggml_row_bytes(GgmlType t, uint64_t ne0);

// Exact byte size of a tensor with GGUF dimensions ne[0..3].
size_t ggml_tensor_bytes(GgmlType t, uint64_t ne0, uint64_t ne1 = 1, uint64_t ne2 = 1, uint64_t ne3 = 1);

// Overflow-checked variant returning false on integer overflow.
bool ggml_tensor_bytes_checked(GgmlType t,
                               uint64_t ne0,
                               uint64_t ne1,
                               uint64_t ne2,
                               uint64_t ne3,
                               size_t* out_bytes);

// If trunk_gguf_path ends with "-00001-of-00002.gguf", returns the sibling
// "-00002-of-00002.gguf" path; otherwise returns an empty string.
std::string resolve_split_gguf_second_shard(const std::string& trunk_gguf_path);

struct GgufTensorInfo {
    std::string    name;
    uint32_t       n_dims = 0;
    uint64_t       ne[4]  = {1, 1, 1, 1}; // GGUF column-major order: ne[0] = inner/in_features, ne[1] = out_features
    GgmlType       type   = GgmlType::F32;
    uint64_t       offset = 0;            // byte offset from file tensor_data_offset
    size_t         byte_size = 0;
    const uint8_t* host_ptr  = nullptr;   // zero-copy mmap pointer
    int            file_idx  = 0;         // 0 = trunk, 1+ = extra shard (engram / mtp)
};

using GgufKvValue = std::variant<
    uint64_t,
    int64_t,
    double,
    bool,
    std::string,
    std::vector<uint32_t>,
    std::vector<uint64_t>,
    std::vector<int32_t>,
    std::vector<float>,
    std::vector<bool>,
    std::vector<std::string>
>;

struct GgufMappedFile {
    std::string path;
    int         fd           = -1;
    void*       win_handle   = nullptr; // Win32 HANDLE kept open in direct (no_mmap) mode
    bool        no_mmap      = false;
    bool        borrowed     = false; // true when mmap_base is caller-owned (open_buffer)
    uint8_t*    mmap_base    = nullptr;
    size_t      file_size    = 0;
    uint64_t    data_offset  = 0;
    uint32_t    alignment    = 32;
    uint32_t    version      = 0;
    uint64_t    tensor_count = 0;
    uint64_t    kv_count     = 0;
};

// Zero-copy mmap GGUF v3 reader supporting trunk + optional Engram PLE + optional MTP shards.
class GgufArchive {
public:
    GgufArchive() = default;
    ~GgufArchive();

    GgufArchive(const GgufArchive&) = delete;
    GgufArchive& operator=(const GgufArchive&) = delete;
    GgufArchive(GgufArchive&& other) noexcept;
    GgufArchive& operator=(GgufArchive&& other) noexcept;

    // Open primary GGUF file (sets metadata + tensors).
    bool open(const std::string& path, std::string* err = nullptr);

    // Parse an in-memory GGUF buffer without taking ownership (caller must keep buffer alive).
    bool open_buffer(const uint8_t* data, size_t size, std::string* err = nullptr);

    // Attach an auxiliary GGUF file (e.g. engram PLE table or standalone MTP).
    // When overwrite_tensors is true (e.g. standalone Q8_0 MTP), matching tensor names replace trunk entries.
    // When random_access is true (e.g. 21.76 GB Engram), issues MADV_RANDOM on mmap.
    // When no_mmap is true, parses only the header and keeps fd/handle open for bounded-RAM direct I/O.
    bool attach_shard(const std::string& path,
                      bool overwrite_tensors = false,
                      bool random_access = false,
                      std::string* err = nullptr,
                      bool no_mmap = false);

    void close();

    const GgufTensorInfo* find_tensor(const std::string& name) const;
    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const std::vector<GgufMappedFile>& files() const { return files_; }

    bool has_kv(const std::string& key) const;
    uint32_t get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t  get_i32(const std::string& key, int32_t def = 0) const;
    uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
    float    get_f32(const std::string& key, float def = 0.0f) const;
    bool     get_bool(const std::string& key, bool def = false) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;

    std::vector<uint32_t>    get_u32_arr(const std::string& key) const;
    std::vector<uint64_t>    get_u64_arr(const std::string& key) const;
    std::vector<int32_t>     get_i32_arr(const std::string& key) const;
    std::vector<float>       get_f32_arr(const std::string& key) const;
    std::vector<bool>        get_bool_arr(const std::string& key) const;
    std::vector<std::string> get_str_arr(const std::string& key) const;

private:
    bool parse_file(const std::string& path,
                    bool load_metadata,
                    bool overwrite_tensors,
                    bool random_access,
                    bool no_mmap,
                    std::string* err);

    std::vector<GgufMappedFile>             files_;
    std::vector<GgufTensorInfo>             tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::unordered_map<std::string, GgufKvValue> kv_;
};

} // namespace strix
