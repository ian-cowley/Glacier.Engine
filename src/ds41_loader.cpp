#include "strix/ds41_model.h"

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

#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace strix::ds41 {

namespace {

struct RawMmap {
#ifdef _WIN32
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map  = nullptr;
#else
    int fd = -1;
#endif
    const uint8_t* data = nullptr;
    size_t size = 0;

    ~RawMmap() { reset(); }

    bool map_readonly(const std::string& path, std::string* err) {
        reset();
#ifdef _WIN32
        h_file = ::CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFileA failed for " + path;
            return false;
        }
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(h_file, &li) || li.QuadPart <= 0) {
            if (err) *err = "GetFileSizeEx failed or empty file: " + path;
            reset();
            return false;
        }
        size = static_cast<size_t>(li.QuadPart);
        h_map = ::CreateFileMappingA(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            if (err) *err = "CreateFileMappingA failed for " + path;
            reset();
            return false;
        }
        void* view = ::MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            if (err) *err = "MapViewOfFile failed for " + path;
            reset();
            return false;
        }
        data = static_cast<const uint8_t*>(view);
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open() failed for " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            if (err) *err = "fstat() failed or empty file: " + path;
            reset();
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* view = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (view == MAP_FAILED) {
            if (err) *err = "mmap() failed for " + path;
            reset();
            return false;
        }
        data = static_cast<const uint8_t*>(view);
        return true;
#endif
    }

    void reset() noexcept {
#ifdef _WIN32
        if (data) {
            ::UnmapViewOfFile(data);
            data = nullptr;
        }
        if (h_map) {
            ::CloseHandle(h_map);
            h_map = nullptr;
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            ::CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
        }
#else
        if (data) {
            ::munmap(const_cast<uint8_t*>(data), size);
            data = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0;
    }

    void advise(bool prefault) const noexcept {
        if (!data || size == 0) return;
#ifdef _WIN32
        if (prefault) {
            using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE k32 = ::GetModuleHandleA("kernel32.dll");
            if (k32) {
                auto fn = reinterpret_cast<PrefetchFn>(::GetProcAddress(k32, "PrefetchVirtualMemory"));
                if (fn) {
                    WIN32_MEMORY_RANGE_ENTRY rng{};
                    rng.VirtualAddress = const_cast<uint8_t*>(data);
                    rng.NumberOfBytes = size;
                    fn(::GetCurrentProcess(), 1, &rng, 0);
                }
            }
        }
#else
        if (prefault) {
#if defined(POSIX_FADV_WILLNEED)
            (void)::posix_fadvise(fd, 0, static_cast<off_t>(size), POSIX_FADV_WILLNEED);
#endif
            (void)::madvise(const_cast<uint8_t*>(data), size, MADV_WILLNEED);
        } else {
            (void)::madvise(const_cast<uint8_t*>(data), size, MADV_DONTNEED);
#if defined(POSIX_FADV_DONTNEED)
            (void)::posix_fadvise(fd, 0, static_cast<off_t>(size), POSIX_FADV_DONTNEED);
#endif
        }
#endif
        if (prefault) {
            const size_t n_pages = (size + 4095u) / 4096u;
            uint64_t acc = data[size - 1u];
#pragma omp parallel for schedule(static) reduction(+:acc) if(n_pages >= 1024)
            for (int64_t p = 0; p < static_cast<int64_t>(n_pages); ++p) {
                acc += static_cast<uint64_t>(data[static_cast<size_t>(p) * 4096u]);
            }
            static volatile uint64_t g_prefault_sink = 0;
            g_prefault_sink = g_prefault_sink + acc;
        }
    }
};

class JsonCursor {
public:
    JsonCursor(const char* p, const char* end) noexcept : p_(p), end_(end) {}

    void skip_ws() noexcept {
        while (p_ < end_ && std::isspace(static_cast<unsigned char>(*p_))) ++p_;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == ch) {
            ++p_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\' && p_ < end_) {
                out.push_back(*p_++);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int64(int64_t& val) {
        skip_ws();
        if (p_ >= end_) return false;
        auto [ptr, ec] = std::from_chars(p_, end_, val);
        if (ec != std::errc{} || ptr == p_) return false;
        p_ = ptr;
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (p_ >= end_) return false;
        const char c = *p_;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{' || c == '[') {
            const char open_ch = c;
            const char close_ch = (c == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (p_ < end_) {
                const char cur = *p_++;
                if (in_str) {
                    if (cur == '\\' && p_ < end_) ++p_;
                    else if (cur == '"') in_str = false;
                } else {
                    if (cur == '"') in_str = true;
                    else if (cur == open_ch) ++depth;
                    else if (cur == close_ch) {
                        if (--depth == 0) return true;
                    }
                }
            }
            return false;
        }
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' && !std::isspace(static_cast<unsigned char>(*p_))) {
            ++p_;
        }
        return true;
    }

private:
    const char* p_;
    const char* end_;
};

bool parse_int_array(JsonCursor& cur, std::vector<int64_t>& out) {
    out.clear();
    if (!cur.consume('[')) return false;
    if (cur.consume(']')) return true;
    while (true) {
        int64_t v = 0;
        if (!cur.parse_int64(v)) return false;
        out.push_back(v);
        if (cur.consume(']')) return true;
        if (!cur.consume(',')) return false;
    }
}

} // namespace

struct Ds41SafetensorsFile::MappedRegion : RawMmap {};

Ds41SafetensorsFile::Ds41SafetensorsFile() = default;

Ds41SafetensorsFile::~Ds41SafetensorsFile() {
    close();
}

Ds41SafetensorsFile::Ds41SafetensorsFile(Ds41SafetensorsFile&& other) noexcept = default;
Ds41SafetensorsFile& Ds41SafetensorsFile::operator=(Ds41SafetensorsFile&& other) noexcept = default;

bool Ds41SafetensorsFile::open(const std::string& path, std::string* err) {
    close();
    auto map = std::make_unique<MappedRegion>();
    if (!map->map_readonly(path, err)) return false;
    if (map->size < 8u) {
        if (err) *err = "Safetensors file too small: " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, map->data, sizeof(hdr_len));
    if (hdr_len == 0 || hdr_len > map->size - 8u) {
        if (err) *err = "Invalid safetensors header length in " + path;
        return false;
    }
    data_start_ = static_cast<size_t>(8ull + hdr_len);
    const char* j0 = reinterpret_cast<const char*>(map->data + 8u);
    const char* j1 = j0 + hdr_len;

    JsonCursor cur(j0, j1);
    if (!cur.consume('{')) {
        if (err) *err = "Expected '{' in safetensors JSON header: " + path;
        return false;
    }
    if (!cur.consume('}')) {
        while (true) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) {
                if (err) *err = "Malformed safetensors key in " + path;
                return false;
            }
            if (key == "__metadata__") {
                if (!cur.skip_value()) return false;
            } else {
                if (!cur.consume('{')) return false;
                Ds41TensorView tv;
                size_t off0 = 0, off1 = 0;
                bool has_offs = false;
                if (!cur.consume('}')) {
                    while (true) {
                        std::string fk;
                        if (!cur.parse_string(fk) || !cur.consume(':')) return false;
                        if (fk == "dtype") {
                            if (!cur.parse_string(tv.dtype)) return false;
                        } else if (fk == "shape") {
                            if (!parse_int_array(cur, tv.shape)) return false;
                        } else if (fk == "data_offsets") {
                            std::vector<int64_t> offs;
                            if (!parse_int_array(cur, offs) || offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
                                return false;
                            }
                            off0 = static_cast<size_t>(offs[0]);
                            off1 = static_cast<size_t>(offs[1]);
                            has_offs = true;
                        } else {
                            if (!cur.skip_value()) return false;
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
                if (!has_offs || off1 > map->size - data_start_) {
                    if (err) *err = "Out-of-bounds tensor offsets for " + key;
                    return false;
                }
                tv.ptr = map->data + data_start_ + off0;
                tv.nbytes = off1 - off0;
                tensors_.emplace(std::move(key), std::move(tv));
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }
    }

    mapped_size_ = map->size;
    mapping_ = std::move(map);
    return true;
}

void Ds41SafetensorsFile::close() {
    tensors_.clear();
    data_start_ = 0;
    mapped_size_ = 0;
    mapping_.reset();
}

const Ds41TensorView* Ds41SafetensorsFile::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

void Ds41SafetensorsFile::advise_prefault() const {
    if (mapping_) mapping_->advise(true);
}

void Ds41SafetensorsFile::advise_release() const {
    if (mapping_) mapping_->advise(false);
}

// ============================================================================
// Ds41ExpertLayer
// ============================================================================
struct Ds41ExpertLayer::Impl {
    RawMmap hot_map;
    RawMmap cold_map;
    uint64_t cold_data_off = 0;
    uint32_t cold_count = 0;
    size_t cold_stride = 0;
    bool cold_is_htq1 = false;

    // Pillar 2.20: Optional HorizonNvmePagePool(kColdDomainMoeExpert) cold slab streaming state
    horizon::HorizonNvmePagePool* horizon_pool = nullptr;
    uint32_t horizon_layer_key = 0u;
    std::string cold_file_path;
    uint64_t cold_file_size = 0ull;
    std::vector<uint64_t> cold_head_pads;
    mutable std::atomic<uint64_t> cold_hits{0ull};
    mutable std::atomic<uint64_t> cold_misses{0ull};
    mutable std::atomic<uint64_t> cold_bytes_read{0ull};
    mutable std::atomic<uint64_t> cold_disk_ns{0ull};
};

Ds41ExpertLayer::Ds41ExpertLayer() = default;

Ds41ExpertLayer::~Ds41ExpertLayer() {
    close();
}

bool Ds41ExpertLayer::open(const std::string& hot_path,
                           const std::string& cold_path,
                           std::string* err) {
    close();
    auto impl = std::make_unique<Impl>();
    if (!impl->hot_map.map_readonly(hot_path, err)) return false;
    if (impl->hot_map.size < sizeof(StrixExpertFileHeader)) {
        if (err) *err = "Hot STRIXE2 file truncated: " + hot_path;
        return false;
    }

    StrixExpertFileHeader hdr{};
    std::memcpy(&hdr, impl->hot_map.data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "STRIXE2\0", 8) != 0 || hdr.version != 2u) {
        if (err) *err = "Expected STRIXE2 v2 header in " + hot_path;
        return false;
    }
    const size_t expected_stride = htq2_soa_expert_stride_bytes(hdr.dim, hdr.inter_dim);
    if (hdr.expert_stride_bytes != expected_stride) {
        if (err) *err = "Expert stride mismatch in " + hot_path;
        return false;
    }
    constexpr uint32_t kMaxDs41Experts = 65536u;
    if (hdr.n_total_experts > kMaxDs41Experts || hdr.n_hot_experts > kMaxDs41Experts) {
        if (err) *err = "Excessive expert count in " + hot_path;
        return false;
    }
    if (hdr.hot_data_offset < sizeof(StrixExpertFileHeader) ||
        hdr.hot_data_offset > impl->hot_map.size ||
        hdr.expert_stride_bytes == 0u ||
        static_cast<uint64_t>(hdr.n_hot_experts) > (impl->hot_map.size - hdr.hot_data_offset) / hdr.expert_stride_bytes) {
        if (err) *err = "Hot payload exceeds file size in " + hot_path;
        return false;
    }

    gate_bias_.assign(hdr.n_total_experts, 0.0f);
    const uint64_t bias_bytes = static_cast<uint64_t>(hdr.n_total_experts) * sizeof(float);
    const uint64_t hdr_avail = hdr.hot_data_offset - 64u;
    if (bias_bytes <= hdr_avail) {
        std::memcpy(gate_bias_.data(), impl->hot_map.data + 64u, static_cast<size_t>(bias_bytes));
    }

    key_namespace_ = 0u;
    logical_to_hot_.assign(hdr.n_total_experts, -1);
    hot_to_logical_.clear();
    const uint64_t hot_id_bytes = static_cast<uint64_t>(hdr.n_hot_experts) * sizeof(uint16_t);
    if (bias_bytes <= hdr_avail && hot_id_bytes <= hdr_avail - bias_bytes) {
        const size_t ids_off = static_cast<size_t>(64u + bias_bytes);
        std::vector<uint16_t> ids(hdr.n_hot_experts);
        if (hot_id_bytes > 0u) {
            std::memcpy(ids.data(), impl->hot_map.data + ids_off, static_cast<size_t>(hot_id_bytes));
        }
        hot_to_logical_.resize(hdr.n_hot_experts, 0u);
        for (uint32_t slot = 0; slot < hdr.n_hot_experts; ++slot) {
            hot_to_logical_[slot] = ids[slot];
            if (ids[slot] < logical_to_hot_.size()) {
                logical_to_hot_[ids[slot]] = static_cast<int32_t>(slot);
            }
        }
    }

    logical_to_cold_.assign(hdr.n_total_experts, -1);
    cold_to_logical_.clear();
    if (!cold_path.empty()) {
        std::string cold_err;
        if (!impl->cold_map.map_readonly(cold_path, &cold_err)) {
            if (err) *err = cold_err;
            return false;
        }
        if (impl->cold_map.size < sizeof(StrixExpertFileHeader)) {
            if (err) *err = "Cold STRIXE file truncated: " + cold_path;
            return false;
        }
        StrixExpertFileHeader chdr{};
        std::memcpy(&chdr, impl->cold_map.data, sizeof(chdr));
        const size_t expected_htq1_stride = htq1_soa_expert_stride_bytes(hdr.dim, hdr.inter_dim);
        const bool is_e2 = (std::memcmp(chdr.magic, "STRIXE2\0", 8) == 0 && chdr.version == 2u &&
                            chdr.expert_stride_bytes == expected_stride);
        const bool is_e3 = (std::memcmp(chdr.magic, "STRIXE3\0", 8) == 0 && chdr.version == 3u &&
                            chdr.expert_stride_bytes == expected_htq1_stride);
        if (!is_e2 && !is_e3) {
            if (err) *err = "Expected STRIXE2 or STRIXE3 header with valid stride in " + cold_path;
            return false;
        }
        if (chdr.dim != hdr.dim || chdr.inter_dim != hdr.inter_dim ||
            chdr.n_total_experts != hdr.n_total_experts ||
            chdr.n_hot_experts > kMaxDs41Experts ||
            chdr.hot_data_offset < sizeof(StrixExpertFileHeader) ||
            chdr.hot_data_offset > impl->cold_map.size ||
            chdr.expert_stride_bytes == 0u ||
            static_cast<uint64_t>(chdr.n_hot_experts) > (impl->cold_map.size - chdr.hot_data_offset) / chdr.expert_stride_bytes) {
            if (err) *err = "Cold payload/dimension mismatch in " + cold_path;
            return false;
        }
        impl->cold_data_off = chdr.hot_data_offset;
        impl->cold_count = chdr.n_hot_experts;
        impl->cold_stride = chdr.expert_stride_bytes;
        impl->cold_is_htq1 = is_e3;
        const uint64_t c_bias_bytes = static_cast<uint64_t>(chdr.n_total_experts) * sizeof(float);
        const uint64_t c_hdr_avail = chdr.hot_data_offset - 64u;
        const uint64_t c_id_bytes = static_cast<uint64_t>(impl->cold_count) * sizeof(uint16_t);
        if (c_bias_bytes <= c_hdr_avail && c_id_bytes <= c_hdr_avail - c_bias_bytes) {
            const size_t c_ids_off = static_cast<size_t>(64u + c_bias_bytes);
            std::vector<uint16_t> cids(impl->cold_count);
            if (c_id_bytes > 0u) {
                std::memcpy(cids.data(), impl->cold_map.data + c_ids_off, static_cast<size_t>(c_id_bytes));
            }
            cold_to_logical_.assign(impl->cold_count, UINT32_MAX);
            for (uint32_t slot = 0; slot < impl->cold_count; ++slot) {
                cold_to_logical_[slot] = cids[slot];
                if (cids[slot] < logical_to_cold_.size()) {
                    logical_to_cold_[cids[slot]] = static_cast<int32_t>(slot);
                }
            }
        }
    }

    hdr_ = hdr;
    impl_ = std::move(impl);
    return true;
}

void Ds41ExpertLayer::close() {
    impl_.reset();
    key_namespace_ = 0u;
    gate_bias_.clear();
    logical_to_hot_.clear();
    hot_to_logical_.clear();
    logical_to_cold_.clear();
    cold_to_logical_.clear();
    hdr_ = {};
}

bool Ds41ExpertLayer::is_htq1_expert(uint32_t eid) const noexcept {
    return impl_ && impl_->cold_is_htq1 && hot_slot(eid) < 0 && cold_slot(eid) >= 0;
}

const uint8_t* Ds41ExpertLayer::get_expert_ptr(uint32_t eid) const noexcept {
    if (!impl_) return nullptr;
    const int32_t hs = hot_slot(eid);
    if (hs >= 0) {
        return impl_->hot_map.data + hdr_.hot_data_offset +
               static_cast<size_t>(hs) * hdr_.expert_stride_bytes;
    }
    const int32_t cs = cold_slot(eid);
    if (cs >= 0 && impl_->cold_map.data != nullptr) {
        return impl_->cold_map.data + impl_->cold_data_off +
               static_cast<size_t>(cs) * impl_->cold_stride;
    }
    return nullptr;
}

const uint8_t* Ds41ExpertLayer::get_expert_ptr(uint32_t eid, std::vector<uint8_t>& cold_scratch) const {
    if (!impl_) return nullptr;
    const int32_t hs = hot_slot(eid);
    if (hs >= 0) {
        return impl_->hot_map.data + hdr_.hot_data_offset +
               static_cast<size_t>(hs) * hdr_.expert_stride_bytes;
    }
    const int32_t cs = cold_slot(eid);
    if (cs < 0) return nullptr;

    // Pillar 2.20: Stream cold STRIXE2/STRIXE3 slab through HorizonNvmePagePool when attached & gated ON.
    if (impl_->horizon_pool != nullptr && impl_->horizon_pool->paging_enabled() &&
        static_cast<size_t>(cs) < impl_->cold_head_pads.size()) {
        horizon::ColdPageRequest req{};
        req.key = horizon::ColdPageKey{horizon::kColdDomainMoeExpert, impl_->horizon_layer_key, eid};
        const auto t0 = std::chrono::steady_clock::now();
        horizon::CachedColdPage page = impl_->horizon_pool->read_page(req);
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t head_pad = impl_->cold_head_pads[static_cast<size_t>(cs)];
        if (page.status == horizon::Glckv2Status::Ok && page.buffer &&
            head_pad + impl_->cold_stride <= page.buffer->size()) {
            cold_scratch.resize(impl_->cold_stride);
            std::memcpy(cold_scratch.data(), page.buffer->data() + head_pad, impl_->cold_stride);
            if (page.from_ram_cache) {
                impl_->cold_hits.fetch_add(1ull, std::memory_order_relaxed);
            } else {
                impl_->cold_misses.fetch_add(1ull, std::memory_order_relaxed);
                impl_->cold_bytes_read.fetch_add(static_cast<uint64_t>(page.buffer->size()), std::memory_order_relaxed);
                const uint64_t dt_ns = static_cast<uint64_t>(
                    std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
                impl_->cold_disk_ns.fetch_add(dt_ns, std::memory_order_relaxed);
            }
            return cold_scratch.data();
        }
        return nullptr;
    }

    // Backwards-compatible fallback to cold mmap when unattached or auto-gated off.
    if (impl_->cold_map.data != nullptr) {
        return impl_->cold_map.data + impl_->cold_data_off +
               static_cast<size_t>(cs) * impl_->cold_stride;
    }
    return nullptr;
}

bool Ds41ExpertLayer::attach_horizon_cold_pool(horizon::HorizonNvmePagePool* pool,
                                               const std::string& cold_path,
                                               bool unmap_cold_mmap,
                                               std::string* err) {
    if (!impl_) {
        if (err) *err = "Ds41ExpertLayer is not open";
        return false;
    }
    if (!pool) {
        if (err) *err = "Null HorizonNvmePagePool";
        return false;
    }
    if (cold_path.empty()) {
        if (err) *err = "Empty cold STRIXE path";
        return false;
    }

    std::error_code fsec;
    const uint64_t file_size = static_cast<uint64_t>(std::filesystem::file_size(cold_path, fsec));
    if (fsec || file_size < sizeof(StrixExpertFileHeader)) {
        if (err) *err = "Cold STRIXE file missing or truncated: " + cold_path;
        return false;
    }

    // Read only the header page(s) to index cold expert IDs without mmapping the entire cold file.
    std::ifstream ifs(cold_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open cold STRIXE file: " + cold_path;
        return false;
    }
    StrixExpertFileHeader chdr{};
    ifs.read(reinterpret_cast<char*>(&chdr), static_cast<std::streamsize>(sizeof(chdr)));
    if (ifs.gcount() < static_cast<std::streamsize>(sizeof(chdr))) {
        if (err) *err = "Truncated cold STRIXE header: " + cold_path;
        return false;
    }

    const size_t expected_htq2_stride = htq2_soa_expert_stride_bytes(hdr_.dim, hdr_.inter_dim);
    const size_t expected_htq1_stride = htq1_soa_expert_stride_bytes(hdr_.dim, hdr_.inter_dim);
    const bool is_e2 = (std::memcmp(chdr.magic, "STRIXE2\0", 8) == 0 && chdr.version == 2u &&
                        chdr.expert_stride_bytes == expected_htq2_stride);
    const bool is_e3 = (std::memcmp(chdr.magic, "STRIXE3\0", 8) == 0 && chdr.version == 3u &&
                        chdr.expert_stride_bytes == expected_htq1_stride);
    if (!is_e2 && !is_e3) {
        if (err) *err = "Expected STRIXE2 or STRIXE3 header with valid stride in " + cold_path;
        return false;
    }
    constexpr uint32_t kMaxDs41Experts = 65536u;
    if (chdr.dim != hdr_.dim || chdr.inter_dim != hdr_.inter_dim ||
        chdr.n_total_experts != hdr_.n_total_experts ||
        chdr.n_hot_experts > kMaxDs41Experts ||
        chdr.hot_data_offset < sizeof(StrixExpertFileHeader) ||
        chdr.hot_data_offset > file_size ||
        chdr.expert_stride_bytes == 0u ||
        static_cast<uint64_t>(chdr.n_hot_experts) > (file_size - chdr.hot_data_offset) / chdr.expert_stride_bytes) {
        if (err) *err = "Cold payload/dimension mismatch in " + cold_path;
        return false;
    }

    const uint64_t c_bias_bytes = static_cast<uint64_t>(chdr.n_total_experts) * sizeof(float);
    const uint64_t c_hdr_avail  = chdr.hot_data_offset - 64u;
    const uint64_t c_id_bytes   = static_cast<uint64_t>(chdr.n_hot_experts) * sizeof(uint16_t);
    if (c_bias_bytes > c_hdr_avail || c_id_bytes > c_hdr_avail - c_bias_bytes) {
        if (err) *err = "Cold STRIXE expert ID table exceeds header region: " + cold_path;
        return false;
    }

    std::vector<uint16_t> cids(chdr.n_hot_experts);
    if (c_id_bytes > 0u) {
        ifs.seekg(static_cast<std::streamoff>(64u + c_bias_bytes), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(cids.data()), static_cast<std::streamsize>(c_id_bytes));
        if (ifs.gcount() < static_cast<std::streamsize>(c_id_bytes)) {
            if (err) *err = "Truncated cold STRIXE expert ID table: " + cold_path;
            return false;
        }
    }

    impl_->cold_data_off     = chdr.hot_data_offset;
    impl_->cold_count        = chdr.n_hot_experts;
    impl_->cold_stride       = chdr.expert_stride_bytes;
    impl_->cold_is_htq1      = is_e3;
    impl_->cold_file_path    = cold_path;
    impl_->cold_file_size    = file_size;
    impl_->horizon_pool      = pool;
    impl_->horizon_layer_key = cache_key_id();
    impl_->cold_head_pads.assign(impl_->cold_count, 0ull);
    impl_->cold_hits.store(0ull, std::memory_order_relaxed);
    impl_->cold_misses.store(0ull, std::memory_order_relaxed);
    impl_->cold_bytes_read.store(0ull, std::memory_order_relaxed);
    impl_->cold_disk_ns.store(0ull, std::memory_order_relaxed);

    logical_to_cold_.assign(hdr_.n_total_experts, -1);
    cold_to_logical_.assign(impl_->cold_count, UINT32_MAX);

    for (uint32_t slot = 0u; slot < impl_->cold_count; ++slot) {
        const uint32_t eid = cids[slot];
        cold_to_logical_[slot] = eid;
        if (eid < logical_to_cold_.size()) {
            logical_to_cold_[eid] = static_cast<int32_t>(slot);
        }
        const uint64_t raw_off     = impl_->cold_data_off + static_cast<uint64_t>(slot) * impl_->cold_stride;
        const uint64_t aligned_off = (raw_off / horizon::kGlckv2AlignBytes) * horizon::kGlckv2AlignBytes;
        const uint64_t head_pad    = raw_off - aligned_off;
        const uint64_t raw_end     = raw_off + impl_->cold_stride;
        uint64_t aligned_end       = ((raw_end + horizon::kGlckv2AlignBytes - 1ull) / horizon::kGlckv2AlignBytes) * horizon::kGlckv2AlignBytes;
        if (aligned_end > file_size) aligned_end = file_size;
        const uint64_t read_len    = aligned_end - aligned_off;

        impl_->cold_head_pads[slot] = head_pad;
        pool->register_cold_blob(
            horizon::ColdPageKey{horizon::kColdDomainMoeExpert, impl_->horizon_layer_key, eid},
            cold_path,
            aligned_off,
            read_len);
    }

    if (unmap_cold_mmap && impl_->cold_map.data != nullptr) {
        impl_->cold_map.reset();
    }
    return true;
}

void Ds41ExpertLayer::detach_horizon_cold_pool() noexcept {
    if (!impl_) return;
    impl_->horizon_pool = nullptr;
    impl_->cold_head_pads.clear();
}

bool Ds41ExpertLayer::has_horizon_cold_pool() const noexcept {
    return impl_ && impl_->horizon_pool != nullptr;
}

bool Ds41ExpertLayer::has_cold_mmap() const noexcept {
    return impl_ && impl_->cold_map.data != nullptr;
}

bool Ds41ExpertLayer::prefetch_cold_experts_async(uint32_t slot_id,
                                                  const uint32_t* expert_ids,
                                                  uint32_t count) const {
    if (!impl_ || !impl_->horizon_pool || !impl_->horizon_pool->paging_enabled() ||
        !expert_ids || count == 0u) {
        return false;
    }
    std::vector<horizon::ColdPageRequest> reqs;
    reqs.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t eid = expert_ids[i];
        if (hot_slot(eid) >= 0) continue;
        if (cold_slot(eid) < 0) continue;
        horizon::ColdPageRequest r{};
        r.key = horizon::ColdPageKey{horizon::kColdDomainMoeExpert, impl_->horizon_layer_key, eid};
        reqs.push_back(std::move(r));
    }
    if (reqs.empty()) return false;
    return impl_->horizon_pool->submit_prefetch(slot_id & 1u, std::move(reqs));
}

size_t Ds41ExpertLayer::wait_cold_experts_async(uint32_t slot_id) const {
    if (!impl_ || !impl_->horizon_pool) return 0u;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<horizon::CachedColdPage> loaded = impl_->horizon_pool->wait_prefetch(slot_id & 1u);
    const auto t1 = std::chrono::steady_clock::now();
    size_t ok_count = 0u;
    uint64_t disk_bytes = 0ull;
    for (const auto& p : loaded) {
        if (p.status == horizon::Glckv2Status::Ok && p.buffer) {
            ++ok_count;
            if (!p.from_ram_cache) {
                disk_bytes += static_cast<uint64_t>(p.buffer->size());
            }
        }
    }
    if (disk_bytes > 0ull) {
        impl_->cold_bytes_read.fetch_add(disk_bytes, std::memory_order_relaxed);
        const uint64_t dt_ns = static_cast<uint64_t>(
            std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
        impl_->cold_disk_ns.fetch_add(dt_ns, std::memory_order_relaxed);
    }
    return ok_count;
}

Ds41ExpertLayer::ColdStreamStats Ds41ExpertLayer::cold_stream_stats() const noexcept {
    ColdStreamStats s{};
    if (!impl_ || !impl_->horizon_pool) return s;
    s.cold_moe_hits       = impl_->cold_hits.load(std::memory_order_relaxed);
    s.cold_moe_misses     = impl_->cold_misses.load(std::memory_order_relaxed);
    s.cold_moe_bytes_read = impl_->cold_bytes_read.load(std::memory_order_relaxed);
    s.auto_gate_enabled   = impl_->horizon_pool->paging_enabled();
    const uint64_t dns    = impl_->cold_disk_ns.load(std::memory_order_relaxed);
    if (s.cold_moe_bytes_read > 0ull && dns > 0ull) {
        s.cold_moe_nvme_mb_s = (static_cast<double>(s.cold_moe_bytes_read) / (1024.0 * 1024.0)) /
                               (static_cast<double>(dns) * 1e-9);
    }
    return s;
}

void Ds41ExpertLayer::advise_prefault_hot() const {
    if (impl_) {
        impl_->hot_map.advise(true);
    }
}

void Ds41ExpertLayer::advise_prefault_cold() const {
    if (impl_ && impl_->cold_map.data) {
        impl_->cold_map.advise(true);
    }
}

void Ds41ExpertLayer::advise_prefault() const {
    advise_prefault_hot();
    advise_prefault_cold();
}

void Ds41ExpertLayer::advise_release() const {
    if (impl_) {
        impl_->hot_map.advise(false);
        if (impl_->cold_map.data) impl_->cold_map.advise(false);
    }
}

} // namespace strix::ds41
