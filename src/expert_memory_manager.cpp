#include "strix/expert_memory_manager.h"
#include "strix/htq2_format.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace strix {

namespace {

inline uint32_t read_le_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t read_le_i32(const uint8_t* p) noexcept {
    const uint32_t u = read_le_u32(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline int64_t read_le_i64(const uint8_t* p) noexcept {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) {
        u |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    int64_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline double read_le_f64(const uint8_t* p) noexcept {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) {
        u |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    double v = 0.0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline void write_le_u32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_le_i32(uint8_t* p, int32_t v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    write_le_u32(p, u);
}

inline void write_le_i64(uint8_t* p, int64_t v) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
    }
}

inline void write_le_f64(uint8_t* p, double v) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
    }
}

inline size_t align_up_size(size_t v, size_t align) noexcept {
    return (align <= 1) ? v : ((v + align - 1) / align) * align;
}

uint8_t* alloc_aligned_bytes(size_t size, size_t align) noexcept {
    if (size == 0) return nullptr;
    const size_t a = std::max<size_t>(align, sizeof(void*));
#ifdef _WIN32
    return static_cast<uint8_t*>(::_aligned_malloc(size, a));
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, a, size) != 0) {
        return nullptr;
    }
    return static_cast<uint8_t*>(ptr);
#endif
}

void free_aligned_bytes(uint8_t* p) noexcept {
    if (!p) return;
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), out.data(), n);
    return out;
}
#endif

uint32_t parse_env_u32(const char* name) noexcept {
#ifdef _WIN32
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || !raw || raw[0] == '\0') {
        if (raw) std::free(raw);
        return 0u;
    }
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(raw, &end, 10);
    const bool empty = (end == raw);
    std::free(raw);
    if (empty || parsed == 0ULL) return 0u;
    if (parsed > static_cast<unsigned long long>(UINT32_MAX)) {
        return UINT32_MAX;
    }
    return static_cast<uint32_t>(parsed);
#else
    const char* val = std::getenv(name);
    if (!val || val[0] == '\0') return 0u;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(val, &end, 10);
    if (end == val || parsed == 0ULL) return 0u;
    if (parsed > static_cast<unsigned long long>(UINT32_MAX)) {
        return UINT32_MAX;
    }
    return static_cast<uint32_t>(parsed);
#endif
}

} // namespace

// ============================================================================
// AlignedDeleter
// ============================================================================

void ExpertMemoryManager::AlignedDeleter::operator()(uint8_t* p) const noexcept {
    free_aligned_bytes(p);
}

// ============================================================================
// .gmoe.profile (GPRF v1)
// ============================================================================

std::vector<GmoeProfileEntry> GmoeProfile::top_pairs(size_t max_count, bool include_zero_scores) const {
    std::vector<GmoeProfileEntry> out;
    if (!valid() || max_count == 0) return out;

    const size_t total = scores.size();
    std::vector<size_t> candidates;
    candidates.reserve(total);
    for (size_t i = 0; i < total; ++i) {
        if (include_zero_scores || scores[i] > 0.0 || total_activations[i] > 0) {
            candidates.push_back(i);
        }
    }
    if (candidates.empty()) return out;

    const size_t take = std::min(max_count, candidates.size());
    auto cmp = [&](size_t a, size_t b) {
        const double sa = scores[a];
        const double sb = scores[b];
        if (std::fabs(sa - sb) > 1e-12) {
            return sa > sb;
        }
        if (total_activations[a] != total_activations[b]) {
            return total_activations[a] > total_activations[b];
        }
        return a < b;
    };

    if (take < candidates.size()) {
        std::partial_sort(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(take), candidates.end(), cmp);
    } else {
        std::sort(candidates.begin(), candidates.end(), cmp);
    }

    out.reserve(take);
    const size_t ne = static_cast<size_t>(num_experts);
    for (size_t i = 0; i < take; ++i) {
        const size_t flat = candidates[i];
        GmoeProfileEntry entry{};
        entry.layer_idx         = static_cast<uint32_t>(flat / ne);
        entry.expert_idx        = static_cast<uint32_t>(flat % ne);
        entry.score             = scores[flat];
        entry.total_activations = total_activations[flat];
        out.push_back(entry);
    }
    return out;
}

bool is_q4us_profile_file(const std::string& path) noexcept {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint8_t m[4]{};
    if (!ifs.read(reinterpret_cast<char*>(m), 4)) return false;
    return read_le_u32(m) == kQ4usProfileMagic;
}

bool load_gmoe_profile(const std::string& path, GmoeProfile& out_profile, std::string* err) {
    out_profile = {};
    if (path.empty()) {
        if (err) *err = "Empty .gmoe.profile path";
        return false;
    }

    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open .gmoe.profile: " + path;
        std::fprintf(stderr, "[strix] WARNING: failed to open .gmoe.profile '%s'; falling back to cold-start LRU/LFU\n",
                     path.c_str());
        return false;
    }

    const std::streamoff raw_len = ifs.tellg();
    if (raw_len < static_cast<std::streamoff>(kQ4usProfileHeaderSize)) {
        if (err) *err = "Truncated profile header (<24 bytes)";
        std::fprintf(stderr, "[strix] WARNING: profile '%s' is smaller than 24-byte header; ignoring\n",
                     path.c_str());
        return false;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(raw_len);
    ifs.seekg(0, std::ios::beg);

    uint8_t magic_raw[4]{};
    if (!ifs.read(reinterpret_cast<char*>(magic_raw), 4)) {
        if (err) *err = "Failed reading profile magic";
        return false;
    }
    const uint32_t magic = read_le_u32(magic_raw);
    ifs.seekg(0, std::ios::beg);

    // Strata Q4US v1 format: 24-byte header (magic="Q4US", version=1, num_entries=N, meta[12B]) + N * float32 scores.
    if (magic == kQ4usProfileMagic) {
        uint8_t qhdr[kQ4usProfileHeaderSize]{};
        if (!ifs.read(reinterpret_cast<char*>(qhdr), static_cast<std::streamsize>(kQ4usProfileHeaderSize))) {
            if (err) *err = "Failed reading Q4US profile header";
            return false;
        }
        const uint32_t version     = read_le_u32(qhdr + 4);
        const uint32_t num_entries = read_le_u32(qhdr + 8);
        uint32_t tok_bits          = read_le_u32(qhdr + 20);
        float hdr_tokens           = 0.0f;
        std::memcpy(&hdr_tokens, &tok_bits, sizeof(float));

        if (version != kQ4usProfileVersion) {
            if (err) *err = "Unsupported Q4US profile version";
            std::fprintf(stderr, "[strix] WARNING: unsupported Q4US version %u in '%s'; ignoring\n",
                         version, path.c_str());
            return false;
        }
        constexpr uint64_t kMaxProfileEntries = (1ULL << 25);
        if (num_entries == 0u || static_cast<uint64_t>(num_entries) > kMaxProfileEntries) {
            if (err) *err = "Invalid Q4US entry count";
            std::fprintf(stderr, "[strix] WARNING: invalid Q4US entry count %u in '%s'; ignoring\n",
                         num_entries, path.c_str());
            return false;
        }
        const uint64_t expected_bytes = kQ4usProfileHeaderSize + static_cast<uint64_t>(num_entries) * sizeof(float);
        if (file_bytes != expected_bytes) {
            if (err) *err = "Truncated or size-mismatched Q4US profile";
            std::fprintf(stderr, "[strix] WARNING: Q4US '%s' length %llu != expected %llu; ignoring\n",
                         path.c_str(),
                         static_cast<unsigned long long>(file_bytes),
                         static_cast<unsigned long long>(expected_bytes));
            return false;
        }

        const size_t n = static_cast<size_t>(num_entries);
        std::vector<uint8_t> body(n * sizeof(float));
        if (!ifs.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size()))) {
            if (err) *err = "Truncated Q4US profile body read";
            return false;
        }

        GmoeProfile prof;
        prof.num_layers   = 1;
        prof.num_experts  = static_cast<int32_t>(num_entries);
        prof.decay_factor = 0.995;
        prof.step_count   = (std::isfinite(hdr_tokens) && hdr_tokens >= 1.0f && hdr_tokens < 1e15f)
            ? static_cast<int64_t>(hdr_tokens) : 1;
        prof.scores.resize(n);
        prof.total_activations.resize(n);

        for (size_t i = 0; i < n; ++i) {
            const uint32_t raw_u32 = read_le_u32(body.data() + i * sizeof(float));
            float fv = 0.0f;
            std::memcpy(&fv, &raw_u32, sizeof(float));
            if (!std::isfinite(fv) || fv < 0.0f) {
                if (err) *err = "Non-finite or negative score in Q4US profile";
                std::fprintf(stderr, "[strix] WARNING: invalid Q4US score at index %zu in '%s'; ignoring\n",
                             i, path.c_str());
                return false;
            }
            prof.scores[i] = static_cast<double>(fv);
            prof.total_activations[i] = (fv > 0.0f && fv < 1e15f) ? static_cast<int64_t>(std::llround(fv)) : 0;
        }
        out_profile = std::move(prof);
        return true;
    }

    if (raw_len < static_cast<std::streamoff>(kGmoeProfileHeaderSize)) {
        if (err) *err = "Truncated .gmoe.profile header (<32 bytes)";
        std::fprintf(stderr, "[strix] WARNING: .gmoe.profile '%s' is smaller than 32-byte header; ignoring\n",
                     path.c_str());
        return false;
    }

    uint8_t hdr[kGmoeProfileHeaderSize]{};
    if (!ifs.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(kGmoeProfileHeaderSize))) {
        if (err) *err = "Failed reading .gmoe.profile header";
        std::fprintf(stderr, "[strix] WARNING: failed reading header of '%s'; ignoring\n", path.c_str());
        return false;
    }

    const uint32_t version     = read_le_u32(hdr + 4);
    const int32_t  num_layers  = read_le_i32(hdr + 8);
    const int32_t  num_experts = read_le_i32(hdr + 12);
    const double   decay       = read_le_f64(hdr + 16);
    const int64_t  step_count  = read_le_i64(hdr + 24);

    if (magic != kGmoeProfileMagic) {
        if (err) *err = "Invalid .gmoe.profile magic";
        std::fprintf(stderr, "[strix] WARNING: invalid .gmoe.profile magic 0x%08X in '%s'; ignoring\n",
                     magic, path.c_str());
        return false;
    }
    if (version != kGmoeProfileVersion) {
        if (err) *err = "Unsupported .gmoe.profile version";
        std::fprintf(stderr, "[strix] WARNING: unsupported .gmoe.profile version %u in '%s'; ignoring\n",
                     version, path.c_str());
        return false;
    }
    if (num_layers <= 0 || num_experts <= 0) {
        if (err) *err = "Non-positive dimensions in .gmoe.profile";
        std::fprintf(stderr, "[strix] WARNING: invalid dimensions (%d x %d) in '%s'; ignoring\n",
                     num_layers, num_experts, path.c_str());
        return false;
    }
    if (!std::isfinite(decay) || decay <= 0.0 || decay > 1.0) {
        if (err) *err = "Non-finite or out-of-range decay_factor in .gmoe.profile";
        std::fprintf(stderr, "[strix] WARNING: invalid decay_factor in '%s'; ignoring\n", path.c_str());
        return false;
    }

    const uint64_t total_entries = static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_experts);
    constexpr uint64_t kMaxProfileEntries = (1ULL << 25); // 33.5M entries (~536 MiB) safety cap
    if (total_entries > kMaxProfileEntries) {
        if (err) *err = "Excessive entry count in .gmoe.profile";
        std::fprintf(stderr, "[strix] WARNING: excessive entry count in '%s'; ignoring\n", path.c_str());
        return false;
    }
    const uint64_t expected_bytes = kGmoeProfileHeaderSize + total_entries * (sizeof(double) + sizeof(int64_t));
    if (file_bytes != expected_bytes) {
        if (err) *err = "Truncated or size-mismatched .gmoe.profile";
        std::fprintf(stderr, "[strix] WARNING: .gmoe.profile '%s' length %llu != expected %llu; ignoring\n",
                     path.c_str(),
                     static_cast<unsigned long long>(file_bytes),
                     static_cast<unsigned long long>(expected_bytes));
        return false;
    }

    const size_t n = static_cast<size_t>(total_entries);
    std::vector<uint8_t> body(n * (sizeof(double) + sizeof(int64_t)));
    if (!ifs.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(body.size()))) {
        if (err) *err = "Truncated .gmoe.profile body read";
        std::fprintf(stderr, "[strix] WARNING: failed reading body of '%s'; ignoring\n", path.c_str());
        return false;
    }

    GmoeProfile prof;
    prof.num_layers   = num_layers;
    prof.num_experts  = num_experts;
    prof.decay_factor = decay;
    prof.step_count   = std::max<int64_t>(0, step_count);
    prof.scores.resize(n);
    prof.total_activations.resize(n);

    const uint8_t* scores_raw = body.data();
    const uint8_t* acts_raw   = body.data() + n * sizeof(double);
    for (size_t i = 0; i < n; ++i) {
        const double sc = read_le_f64(scores_raw + i * sizeof(double));
        if (!std::isfinite(sc)) {
            if (err) *err = "Non-finite (NaN/Inf) score in .gmoe.profile";
            std::fprintf(stderr, "[strix] WARNING: non-finite score at index %zu in '%s'; ignoring\n",
                         i, path.c_str());
            return false;
        }
        prof.scores[i] = (sc < 0.0) ? 0.0 : sc;
        const int64_t act = read_le_i64(acts_raw + i * sizeof(int64_t));
        prof.total_activations[i] = (act < 0) ? 0 : act;
    }

    out_profile = std::move(prof);
    return true;
}

bool save_gmoe_profile(const std::string& path, const GmoeProfile& profile, std::string* err) {
    if (path.empty()) {
        if (err) *err = "Empty .gmoe.profile output path";
        return false;
    }
    if (!profile.valid()) {
        if (err) *err = "Invalid GmoeProfile state";
        return false;
    }
    const size_t n = static_cast<size_t>(profile.num_layers) * static_cast<size_t>(profile.num_experts);
    const size_t total_bytes = kGmoeProfileHeaderSize + n * (sizeof(double) + sizeof(int64_t));
    std::vector<uint8_t> buf(total_bytes, 0u);

    write_le_u32(buf.data() + 0, kGmoeProfileMagic);
    write_le_u32(buf.data() + 4, kGmoeProfileVersion);
    write_le_i32(buf.data() + 8, profile.num_layers);
    write_le_i32(buf.data() + 12, profile.num_experts);
    write_le_f64(buf.data() + 16, profile.decay_factor);
    write_le_i64(buf.data() + 24, profile.step_count);

    uint8_t* scores_dst = buf.data() + kGmoeProfileHeaderSize;
    uint8_t* acts_dst   = scores_dst + n * sizeof(double);
    for (size_t i = 0; i < n; ++i) {
        const double sc = std::isfinite(profile.scores[i]) ? std::max(0.0, profile.scores[i]) : 0.0;
        const int64_t act = std::max<int64_t>(0, profile.total_activations[i]);
        write_le_f64(scores_dst + i * sizeof(double), sc);
        write_le_i64(acts_dst + i * sizeof(int64_t), act);
    }

    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "Failed to open temp .gmoe.profile for writing: " + tmp_path;
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!ofs) {
            if (err) *err = "Failed writing temp .gmoe.profile: " + tmp_path;
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        ec.clear();
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            if (err) *err = "Failed renaming temp .gmoe.profile into place: " + path;
            return false;
        }
    }
    return true;
}

// ============================================================================
// OS Available RAM & Budget Computation
// ============================================================================

uint64_t query_os_available_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 0ULL;
#elif defined(__APPLE__)
    uint64_t page_size = 16384ULL;
    size_t len = sizeof(page_size);
    uint32_t hw_pg = 0;
    size_t hw_len = sizeof(hw_pg);
    if (::sysctlbyname("hw.pagesize", &hw_pg, &hw_len, nullptr, 0) == 0 && hw_pg > 0) {
        page_size = static_cast<uint64_t>(hw_pg);
    }
    uint64_t free_pages = 0;
    len = sizeof(free_pages);
    if (::sysctlbyname("vm.page_free_count", &free_pages, &len, nullptr, 0) == 0) {
        return free_pages * page_size;
    }
    uint32_t free_pages32 = 0;
    len = sizeof(free_pages32);
    if (::sysctlbyname("vm.page_free_count", &free_pages32, &len, nullptr, 0) == 0) {
        return static_cast<uint64_t>(free_pages32) * page_size;
    }
    return 0ULL;
#else
    // Prefer Linux /proc/meminfo MemAvailable (includes reclaimable page cache) over raw _SC_AVPHYS_PAGES.
    {
        std::ifstream meminfo("/proc/meminfo");
        if (meminfo) {
            std::string line;
            while (std::getline(meminfo, line)) {
                if (line.rfind("MemAvailable:", 0) == 0) {
                    const char* p = line.c_str() + 13;
                    char* end = nullptr;
                    unsigned long long kb = std::strtoull(p, &end, 10);
                    if (end != p) {
                        return static_cast<uint64_t>(kb) * 1024ULL;
                    }
                }
            }
        }
    }
    const long pages = ::sysconf(_SC_AVPHYS_PAGES);
    const long psize = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    }
    return 0ULL;
#endif
}

size_t release_mmap_interior_pages(const void* ptr, size_t byte_size, bool is_file_mmap) noexcept {
    if (!is_file_mmap || ptr == nullptr || byte_size == 0) {
        return 0;
    }
#if defined(__linux__)
    const long raw_pg = ::sysconf(_SC_PAGESIZE);
    const size_t page_size = (raw_pg > 0) ? static_cast<size_t>(raw_pg) : 4096ULL;
    if (page_size == 0 || (page_size & (page_size - 1ULL)) != 0ULL) {
        return 0;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr > std::numeric_limits<uintptr_t>::max() - byte_size) {
        return 0;
    }
    const uintptr_t end_addr = addr + byte_size;
    if (addr > std::numeric_limits<uintptr_t>::max() - (page_size - 1ULL)) {
        return 0;
    }
    const uintptr_t aligned_start = (addr + (page_size - 1ULL)) & ~(page_size - 1ULL);
    const uintptr_t aligned_end   = end_addr & ~(page_size - 1ULL);
    if (aligned_end <= aligned_start) {
        return 0;
    }
    const size_t len = static_cast<size_t>(aligned_end - aligned_start);
    if (::madvise(reinterpret_cast<void*>(aligned_start), len, MADV_DONTNEED) == 0) {
        return len;
    }
#endif
    return 0;
}

ExpertMemoryBudgets compute_expert_memory_budgets(const ExpertMemoryConfig& cfg,
                                                  bool has_large_rebar_uma,
                                                  uint64_t device_local_bytes) noexcept {
    ExpertMemoryBudgets b{};
    b.os_headroom_bytes = ExpertMemoryManager::kOsHeadroomFloorBytes;
    b.avail_ram_bytes = (cfg.avail_ram_override_bytes > 0)
        ? cfg.avail_ram_override_bytes
        : query_os_available_ram_bytes();
    b.ram_ceiling_bytes = (b.avail_ram_bytes > b.os_headroom_bytes)
        ? (b.avail_ram_bytes - b.os_headroom_bytes)
        : 0ULL;

    const uint32_t env_arena_mb = parse_env_u32("STRIX_ARENA_BUDGET_MB");
    b.effective_arena_mb = (cfg.arena_budget_mb > 0) ? cfg.arena_budget_mb : env_arena_mb;

    const uint64_t explicit_tier1_cap = static_cast<uint64_t>(b.effective_arena_mb) * 1024ULL * 1024ULL;
    const uint64_t explicit_tier0_cap = static_cast<uint64_t>(cfg.vram_expert_budget_mb) * 1024ULL * 1024ULL;
    const size_t   slot_bytes         = align_up_size(cfg.slot_size_bytes, ExpertMemoryManager::kSlotAlignmentBytes);

    if (cfg.is_unified_memory) {
        const uint64_t non_expert = cfg.trunk_resident_bytes + cfg.kv_cache_bytes;
        b.uma_combined_cap_bytes = (b.ram_ceiling_bytes > non_expert) ? (b.ram_ceiling_bytes - non_expert) : 0ULL;

        const uint64_t requested_tier0 = (cfg.vram_expert_budget_mb > 0)
            ? explicit_tier0_cap
            : ((device_local_bytes > non_expert) ? (device_local_bytes - non_expert) : b.uma_combined_cap_bytes);
        b.tier0_budget_bytes = std::min(requested_tier0, b.uma_combined_cap_bytes);

        if (cfg.uma_shared_alias || has_large_rebar_uma) {
            // Zero-copy UMA alias mode: Tier 0 and Tier 1 share physical DRAM pages.
            b.uma_alias_active = true;
            b.tier1_budget_bytes = 0ULL;
        } else {
            b.uma_alias_active = false;
            const uint64_t remaining = (b.uma_combined_cap_bytes > b.tier0_budget_bytes)
                ? (b.uma_combined_cap_bytes - b.tier0_budget_bytes)
                : 0ULL;
            const uint64_t requested_tier1 = (b.effective_arena_mb > 0) ? explicit_tier1_cap : remaining;
            b.tier1_budget_bytes = std::min(requested_tier1, remaining);
        }
    } else {
        b.uma_alias_active = false;
        b.uma_combined_cap_bytes = b.ram_ceiling_bytes;

        if (cfg.vram_expert_budget_mb > 0) {
            b.tier0_budget_bytes = explicit_tier0_cap;
        } else if (device_local_bytes > 0) {
#ifdef _WIN32
            const uint64_t default_floor = kDefaultWindowsWddmReserveBytes;
#else
            const uint64_t default_floor = kDefaultDiscreteReserveBytes;
#endif
            const uint64_t vram_floor = (cfg.discrete_vram_reserve_bytes > 0ULL)
                ? cfg.discrete_vram_reserve_bytes : default_floor;
            const uint64_t reserve = cfg.trunk_resident_bytes + cfg.kv_cache_bytes + vram_floor;
            b.tier0_budget_bytes = (device_local_bytes > reserve) ? (device_local_bytes - reserve) : 0ULL;
        } else {
            b.tier0_budget_bytes = 0ULL;
        }

        if (b.effective_arena_mb > 0) {
            b.tier1_budget_bytes = std::min(explicit_tier1_cap, b.ram_ceiling_bytes);
        } else {
            b.tier1_budget_bytes = b.ram_ceiling_bytes;
        }
    }

    if (slot_bytes > 0) {
        uint64_t t0 = b.tier0_budget_bytes / slot_bytes;
        uint64_t t1 = b.tier1_budget_bytes / slot_bytes;
        if (cfg.total_layers > 0 && cfg.experts_per_layer > 0) {
            const uint64_t total_exps = static_cast<uint64_t>(cfg.total_layers) * static_cast<uint64_t>(cfg.experts_per_layer);
            t0 = std::min(t0, total_exps);
            t1 = std::min(t1, total_exps);
        }
        b.tier0_slots = static_cast<uint32_t>(std::min<uint64_t>(t0, UINT32_MAX));
        b.tier1_slots = static_cast<uint32_t>(std::min<uint64_t>(t1, UINT32_MAX));
    }
    return b;
}

// ============================================================================
// ExpertMemoryManager Lifecycle
// ============================================================================

ExpertMemoryManager::~ExpertMemoryManager() {
    shutdown();
}

bool ExpertMemoryManager::init(const ExpertMemoryConfig& cfg, VkRuntime* vk, std::string* err) {
    shutdown();

    if (cfg.slot_size_bytes == 0 && cfg.size_classes.empty()) {
        if (err) *err = "ExpertMemoryConfig::slot_size_bytes must be > 0";
        return false;
    }

    cfg_ = cfg;
    vk_ = vk;
    size_t max_cls_bytes = align_up_size(cfg.slot_size_bytes, kSlotAlignmentBytes);
    for (const auto& sc : cfg.size_classes) {
        if (sc.slot_size_bytes > 0) {
            max_cls_bytes = std::max(max_cls_bytes, align_up_size(sc.slot_size_bytes, kSlotAlignmentBytes));
        }
    }
    if (max_cls_bytes == 0) {
        if (err) *err = "ExpertMemoryConfig requires at least one size class > 0 bytes";
        return false;
    }
    slot_size_bytes_ = max_cls_bytes;
    cfg_.slot_size_bytes = slot_size_bytes_;

    telemetry_.tier0_hits.store(0, std::memory_order_relaxed);
    telemetry_.tier0_misses.store(0, std::memory_order_relaxed);
    telemetry_.tier1_hits.store(0, std::memory_order_relaxed);
    telemetry_.tier2_reads.store(0, std::memory_order_relaxed);
    telemetry_.cpu_split_events.store(0, std::memory_order_relaxed);
    telemetry_.evictions.store(0, std::memory_order_relaxed);
    telemetry_.dma_promotions.store(0, std::memory_order_relaxed);
    telemetry_.profile_seeded.store(0, std::memory_order_relaxed);
    telemetry_.host_bytes_released.store(0, std::memory_order_relaxed);

    bool has_rebar = false;
    uint64_t dev_local = 0;
#if STRIX_HAS_VULKAN
    if (vk_ && vk_->device() != VK_NULL_HANDLE) {
        has_rebar = vk_->caps().has_large_rebar_uma;
        dev_local = vk_->caps().device_local_bytes;
        if (!cfg_.is_unified_memory && vk_->caps().is_unified_memory) {
            cfg_.is_unified_memory = true;
        }
    }
#endif

    budgets_ = compute_expert_memory_budgets(cfg_, has_rebar, dev_local);

    // 1. Allocate Tier 0 device / host-fallback slots (single uniform class OR tight multi-size-class pools).
    const bool use_vk = (
#if STRIX_HAS_VULKAN
        vk_ != nullptr && vk_->device() != VK_NULL_HANDLE
#else
        false
#endif
    );

    // Build sorted, deduplicated size-class allocation plan.
    struct ClassPlan {
        size_t   slot_bytes   = 0;
        uint32_t max_experts  = 0;
        uint64_t req_budget   = 0;
        uint32_t target_slots = 0;
    };
    std::vector<ClassPlan> plans;
    if (!cfg_.size_classes.empty()) {
        for (const auto& sc : cfg_.size_classes) {
            if (sc.slot_size_bytes == 0) continue;
            const size_t aligned = align_up_size(sc.slot_size_bytes, kSlotAlignmentBytes);
            bool merged = false;
            for (auto& p : plans) {
                if (p.slot_bytes == aligned) {
                    p.max_experts += sc.max_experts;
                    p.req_budget  += sc.budget_bytes;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                plans.push_back(ClassPlan{aligned, sc.max_experts, sc.budget_bytes, 0u});
            }
        }
        std::sort(plans.begin(), plans.end(), [](const ClassPlan& a, const ClassPlan& b) {
            return a.slot_bytes < b.slot_bytes;
        });
    }
    if (plans.empty()) {
        plans.push_back(ClassPlan{slot_size_bytes_, budgets_.tier0_slots, 0ULL, budgets_.tier0_slots});
    } else if (budgets_.tier0_budget_bytes > 0ULL) {
        uint64_t rem_budget = budgets_.tier0_budget_bytes;
        // Pass A: satisfy classes with explicit budget_bytes first.
        for (auto& p : plans) {
            if (p.req_budget == 0ULL) continue;
            uint64_t cap_b = std::min(p.req_budget, rem_budget);
            if (p.max_experts > 0u) {
                cap_b = std::min(cap_b, static_cast<uint64_t>(p.max_experts) * p.slot_bytes);
            }
            const uint32_t slots = static_cast<uint32_t>(std::min<uint64_t>(cap_b / p.slot_bytes, UINT32_MAX));
            p.target_slots = slots;
            const uint64_t used_b = static_cast<uint64_t>(slots) * p.slot_bytes;
            rem_budget = (rem_budget > used_b) ? (rem_budget - used_b) : 0ULL;
        }
        // Pass B: distribute remaining Tier 0 budget proportionally by class byte demand (iterative cap-redistribution).
        for (int iter = 0; iter < 4 && rem_budget > 0ULL; ++iter) {
            uint64_t total_demand = 0ULL;
            for (const auto& p : plans) {
                if (p.req_budget > 0ULL) continue;
                const uint32_t rem_exps = (p.max_experts > 0u)
                    ? ((p.max_experts > p.target_slots) ? (p.max_experts - p.target_slots) : 0u)
                    : 1u;
                if (rem_exps > 0u) {
                    total_demand += static_cast<uint64_t>(rem_exps) * p.slot_bytes;
                }
            }
            if (total_demand == 0ULL) break;
            uint64_t spent_this_round = 0ULL;
            for (auto& p : plans) {
                if (p.req_budget > 0ULL) continue;
                const uint32_t rem_exps = (p.max_experts > 0u)
                    ? ((p.max_experts > p.target_slots) ? (p.max_experts - p.target_slots) : 0u)
                    : UINT32_MAX;
                if (rem_exps == 0u) continue;
                const uint64_t weight = (p.max_experts > 0u)
                    ? (static_cast<uint64_t>(rem_exps) * p.slot_bytes)
                    : p.slot_bytes;
                const uint64_t share_b = static_cast<uint64_t>(
                    (static_cast<double>(rem_budget) * static_cast<double>(weight)) / static_cast<double>(total_demand));
                const uint32_t add = static_cast<uint32_t>(std::min<uint64_t>(share_b / p.slot_bytes, rem_exps));
                if (add > 0u) {
                    p.target_slots += add;
                    spent_this_round += static_cast<uint64_t>(add) * p.slot_bytes;
                }
            }
            if (spent_this_round == 0ULL) {
                // Greedy leftover fill: assign remaining budget to smallest unsaturated class that fits.
                bool any_added = false;
                for (auto& p : plans) {
                    if (p.req_budget > 0ULL) continue;
                    if (p.max_experts > 0u && p.target_slots >= p.max_experts) continue;
                    if (rem_budget >= p.slot_bytes) {
                        ++p.target_slots;
                        rem_budget -= p.slot_bytes;
                        any_added = true;
                    }
                }
                if (!any_added) break;
            } else {
                rem_budget = (rem_budget > spent_this_round) ? (rem_budget - spent_this_round) : 0ULL;
            }
        }
    }

    tier0_classes_.clear();
    tier0_slots_.clear();
    uint32_t total_allocated_slots = 0u;
    if (budgets_.tier0_budget_bytes > 0ULL) {
        const uint64_t max_buf_raw = use_vk ? vk_->max_buffer_alloc_bytes() : 0ULL;
        for (size_t ci = 0; ci < plans.size(); ++ci) {
            const size_t cls_bytes = plans[ci].slot_bytes;
            const uint32_t want_slots = plans[ci].target_slots;
            Tier0SizeClass tcls{};
            tcls.slot_size_bytes = cls_bytes;
            tcls.slot_begin = static_cast<uint32_t>(tier0_slots_.size());
            tcls.slot_end   = tcls.slot_begin;
            tcls.resident_count = 0u;

            if (want_slots > 0u) {
                if (use_vk) {
                    const size_t max_slab = (max_buf_raw >= cls_bytes)
                        ? static_cast<size_t>((max_buf_raw / cls_bytes) * cls_bytes)
                        : cls_bytes;
                    const size_t preferred_slab = std::min<size_t>(max_slab, align_up_size(256ULL * 1024ULL * 1024ULL, cls_bytes));
                    const size_t slab_cap = std::max(cls_bytes, preferred_slab);

                    uint32_t remaining = want_slots;
                    while (remaining > 0u) {
                        const uint32_t slots_in_slab = std::min<uint32_t>(
                            remaining,
                            static_cast<uint32_t>(std::max<size_t>(1, slab_cap / cls_bytes)));
                        const size_t bytes = static_cast<size_t>(slots_in_slab) * cls_bytes;
                        VkBufferRef slab = (budgets_.uma_alias_active)
                            ? vk_->alloc_buffer(bytes, /*host_cached=*/false, /*device_only=*/false)
                            : vk_->create_device_buffer(bytes);
                        if (!slab.valid()) {
                            break;
                        }
                        const uint32_t slab_idx = static_cast<uint32_t>(tier0_slabs_.size());
                        tier0_slabs_.push_back(slab);
                        for (uint32_t i = 0; i < slots_in_slab; ++i) {
                            Tier0Slot s{};
                            s.slab_idx = slab_idx;
                            s.offset_in_slab = static_cast<size_t>(i) * cls_bytes;
                            s.slot_capacity_bytes = cls_bytes;
                            s.size_class = static_cast<uint16_t>(ci);
                            s.bda = slab.bda + s.offset_in_slab;
                            s.host_ptr = slab.host_ptr ? (static_cast<uint8_t*>(slab.host_ptr) + s.offset_in_slab) : nullptr;
                            tier0_slots_.push_back(s);
                        }
                        total_allocated_slots += slots_in_slab;
                        remaining -= slots_in_slab;
                    }
                } else if (cfg_.allow_host_tier0_fallback) {
                    const uint32_t cap = std::min<uint32_t>(want_slots, 65536u);
                    const size_t bytes = static_cast<size_t>(cap) * cls_bytes;
                    std::unique_ptr<uint8_t, AlignedDeleter> slab(alloc_aligned_bytes(bytes, kSectorAlignBytes));
                    if (slab) {
                        std::memset(slab.get(), 0, bytes);
                        uint8_t* base = slab.get();
                        const uint32_t host_slab_idx = static_cast<uint32_t>(tier0_host_slabs_.size());
                        tier0_host_slabs_.push_back(std::move(slab));
                        for (uint32_t i = 0; i < cap; ++i) {
                            Tier0Slot s{};
                            s.slab_idx = host_slab_idx;
                            s.offset_in_slab = static_cast<size_t>(i) * cls_bytes;
                            s.slot_capacity_bytes = cls_bytes;
                            s.size_class = static_cast<uint16_t>(ci);
                            s.bda = 0;
                            s.host_ptr = base + s.offset_in_slab;
                            tier0_slots_.push_back(s);
                        }
                        total_allocated_slots += cap;
                    }
                }
            }
            tcls.slot_end = static_cast<uint32_t>(tier0_slots_.size());
            tier0_classes_.push_back(tcls);
        }
    }
    budgets_.tier0_slots = total_allocated_slots;

    // 2. Allocate Tier 1 pinned host arena (multi-slab Vulkan pinned BDA for zero-copy PCIe cold misses).
    // When multi-size-class Dual-Precision cold slabs are active (smallest class <= 0.5x max class,
    // e.g. 0.84 MiB STRIXE2 HTQ2 vs 2.20 MiB native Q6_K), size Tier 1 slots to the compact cold class
    // and allocate up to 6 GiB across <=1 GiB Vulkan pinned buffers so 100% of non-Tier-0 cold experts
    // stay permanently resident in GPU-BDA-addressable host RAM (zero ReadFile / zero Tier-1 eviction!).
    tier1_vk_slabs_.clear();
    tier1_slots_.clear();
    tier1_base_ptr_ = nullptr;
    tier1_free_cursor_ = 0;
    tier1_evict_cursor_ = 0;
    const bool compact_cold_tier1 = (use_vk && tier0_classes_.size() >= 2u &&
                                     tier0_classes_.front().slot_size_bytes > 0u &&
                                     tier0_classes_.front().slot_size_bytes * 2u <= slot_size_bytes_);
    tier1_slot_size_bytes_ = compact_cold_tier1 ? tier0_classes_.front().slot_size_bytes : slot_size_bytes_;
    if (!budgets_.uma_alias_active && budgets_.tier1_budget_bytes >= tier1_slot_size_bytes_) {
        const uint64_t default_vk_cap = compact_cold_tier1
            ? (6144ULL * 1024ULL * 1024ULL)
            : (2048ULL * 1024ULL * 1024ULL);
        uint64_t cap_bytes = budgets_.tier1_budget_bytes;
        if (use_vk) {
            cap_bytes = (budgets_.effective_arena_mb > 0)
                ? std::min<uint64_t>(budgets_.tier1_budget_bytes, compact_cold_tier1 ? (8192ULL << 20) : budgets_.tier1_budget_bytes)
                : std::min<uint64_t>(budgets_.tier1_budget_bytes, default_vk_cap);
        } else if (cfg_.total_layers <= 0 || cfg_.experts_per_layer <= 0) {
            cap_bytes = (budgets_.effective_arena_mb > 0)
                ? budgets_.tier1_budget_bytes
                : std::min<uint64_t>(budgets_.tier1_budget_bytes, 512ULL * 1024ULL * 1024ULL);
        }
        uint32_t max_possible_exps = UINT32_MAX;
        if (cfg_.total_layers > 0 && cfg_.experts_per_layer > 0) {
            const uint64_t tot = static_cast<uint64_t>(cfg_.total_layers) * static_cast<uint64_t>(cfg_.experts_per_layer);
            const uint64_t non_t0 = (tot > budgets_.tier0_slots) ? (tot - budgets_.tier0_slots + 256ULL) : 256ULL;
            max_possible_exps = static_cast<uint32_t>(std::min<uint64_t>(non_t0, UINT32_MAX));
        }
        uint32_t alloc_slots = static_cast<uint32_t>(std::min<uint64_t>(
            cap_bytes / tier1_slot_size_bytes_,
            compact_cold_tier1 ? static_cast<uint64_t>(max_possible_exps) : static_cast<uint64_t>(budgets_.tier1_slots)));
        if (alloc_slots > 0) {
            if (use_vk) {
                const uint64_t max_vk_buf = vk_->max_buffer_alloc_bytes();
                const uint64_t slab_limit = (max_vk_buf >= tier1_slot_size_bytes_)
                    ? std::min<uint64_t>(max_vk_buf, 1024ULL * 1024ULL * 1024ULL)
                    : (512ULL * 1024ULL * 1024ULL);
                const uint32_t slots_per_slab = static_cast<uint32_t>(std::max<uint64_t>(1ULL, slab_limit / tier1_slot_size_bytes_));
                uint32_t rem = alloc_slots;
                tier1_slots_.reserve(alloc_slots);
                while (rem > 0u) {
                    const uint32_t take = std::min(rem, slots_per_slab);
                    const size_t sbytes = static_cast<size_t>(take) * tier1_slot_size_bytes_;
                    VkBufferRef sb = vk_->create_pinned_host_buffer(sbytes, /*host_cached=*/true);
                    if (!sb.valid() || sb.host_ptr == nullptr) {
                        if (sb.valid()) vk_->free_buffer(sb);
                        break;
                    }
                    auto* sptr = static_cast<uint8_t*>(sb.host_ptr);
                    if (!tier1_base_ptr_) tier1_base_ptr_ = sptr;
                    tier1_vk_slabs_.push_back(sb);
                    for (uint32_t i = 0; i < take; ++i) {
                        Tier1Entry e{};
                        e.offset_bytes = static_cast<size_t>(i) * tier1_slot_size_bytes_;
                        e.host_ptr     = sptr + e.offset_bytes;
                        e.bda          = sb.bda + e.offset_bytes;
                        tier1_slots_.push_back(e);
                    }
                    rem -= take;
                }
            }
            if (tier1_slots_.empty()) {
                const size_t t1_bytes = static_cast<size_t>(alloc_slots) * tier1_slot_size_bytes_;
                tier1_host_arena_.reset(alloc_aligned_bytes(t1_bytes, kSectorAlignBytes));
                if (tier1_host_arena_) {
                    std::memset(tier1_host_arena_.get(), 0, t1_bytes);
                    tier1_base_ptr_ = tier1_host_arena_.get();
                    tier1_slots_.resize(alloc_slots);
                    for (uint32_t i = 0; i < alloc_slots; ++i) {
                        tier1_slots_[i].offset_bytes = static_cast<size_t>(i) * tier1_slot_size_bytes_;
                        tier1_slots_[i].host_ptr     = tier1_base_ptr_ + tier1_slots_[i].offset_bytes;
                        tier1_slots_[i].bda          = 0ULL;
                    }
                }
            }
            budgets_.tier1_slots = static_cast<uint32_t>(tier1_slots_.size());
        } else {
            budgets_.tier1_slots = 0;
        }
    }

    // 3. Allocate multi-buffered DMA staging ring when Vulkan is active and async prefetch is enabled.
    if (use_vk && cfg_.enable_async_prefetch != 0 && budgets_.tier0_slots > 0) {
        const uint32_t ring_n = std::clamp<uint32_t>(cfg_.staging_ring_size, 2u, 4u);
        const uint32_t max_per = std::max<uint32_t>(1u, cfg_.max_experts_per_staging);
        const size_t staging_bytes = static_cast<size_t>(max_per) * slot_size_bytes_;
        staging_ring_.resize(ring_n);
        for (uint32_t r = 0; r < ring_n; ++r) {
            staging_ring_[r].xfer = vk_->create_transfer_staging_buffer(
                staging_bytes, /*host_cached=*/false, /*with_semaphore=*/true);
            if (!staging_ring_[r].xfer.valid()) {
                // Retry with single-expert staging slot if huge allocation failed.
                staging_ring_[r].xfer = vk_->create_transfer_staging_buffer(
                    slot_size_bytes_, /*host_cached=*/false, /*with_semaphore=*/true);
            }
        }
        // Remove invalid slots; if <1 valid slot, async DMA gracefully falls back to synchronous upload.
        staging_ring_.erase(
            std::remove_if(staging_ring_.begin(), staging_ring_.end(),
                           [](const StagingRingSlot& s) { return !s.xfer.valid(); }),
            staging_ring_.end());
    }

    // 4. Pre-allocate bounded 4 KiB-aligned Tier 2 bounce buffer pool.
    const uint32_t bounce_n = std::max<uint32_t>(1u, cfg_.bounce_cache_slots);
    const size_t init_bounce_cap = align_up_size(slot_size_bytes_ + kSectorAlignBytes, kSectorAlignBytes);
    bounce_pool_.resize(bounce_n);
    for (uint32_t i = 0; i < bounce_n; ++i) {
        bounce_pool_[i].ptr = alloc_aligned_bytes(init_bounce_cap, kSectorAlignBytes);
        bounce_pool_[i].capacity = bounce_pool_[i].ptr ? init_bounce_cap : 0;
    }

    // 5. Optional .gmoe.profile tracking & seeding (up to 0.75 * tier0_capacity).
    profile_decay_ = 0.995;
    profile_step_count_ = 0;
    profile_scores_.clear();
    profile_activations_.clear();
    if (cfg_.total_layers > 0 && cfg_.experts_per_layer > 0) {
        const size_t n_entries = static_cast<size_t>(cfg_.total_layers) * static_cast<size_t>(cfg_.experts_per_layer);
        if (n_entries <= (1ULL << 22)) {
            profile_scores_.assign(n_entries, 0.0);
            profile_activations_.assign(n_entries, 0);
        }
    }

    if (!cfg_.gmoe_profile_path.empty()) {
        GmoeProfile prof;
        std::string prof_err;
        if (load_gmoe_profile(cfg_.gmoe_profile_path, prof, &prof_err)) {
            // Reshape flat Q4US v1 profile (num_layers == 1, num_experts == L * E) to (L, E)
            if (prof.num_layers == 1 && cfg_.total_layers > 0 && cfg_.experts_per_layer > 0) {
                const uint64_t flat_n = static_cast<uint64_t>(prof.num_experts);
                const uint64_t full_n = static_cast<uint64_t>(cfg_.total_layers) * static_cast<uint64_t>(cfg_.experts_per_layer);
                if (flat_n == full_n) {
                    prof.num_layers  = cfg_.total_layers;
                    prof.num_experts = cfg_.experts_per_layer;
                } else if ((cfg_.experts_per_layer % 2) == 0 &&
                           flat_n == static_cast<uint64_t>(cfg_.total_layers) * static_cast<uint64_t>(cfg_.experts_per_layer / 2)) {
                    // Expand per-expert profile to paired (gate_up + down) slice layout (e.g. Gemma 4)
                    const int32_t ne = cfg_.experts_per_layer / 2;
                    std::vector<double> exp_scores(static_cast<size_t>(full_n), 0.0);
                    std::vector<int64_t> exp_acts(static_cast<size_t>(full_n), 0);
                    for (int32_t l = 0; l < cfg_.total_layers; ++l) {
                        for (int32_t e = 0; e < ne; ++e) {
                            const size_t src_i = static_cast<size_t>(l) * static_cast<size_t>(ne) + static_cast<size_t>(e);
                            const size_t dst0  = static_cast<size_t>(l) * static_cast<size_t>(cfg_.experts_per_layer) + static_cast<size_t>(e);
                            const size_t dst1  = dst0 + static_cast<size_t>(ne);
                            exp_scores[dst0] = prof.scores[src_i];
                            exp_scores[dst1] = prof.scores[src_i];
                            exp_acts[dst0]   = prof.total_activations[src_i];
                            exp_acts[dst1]   = prof.total_activations[src_i];
                        }
                    }
                    prof.num_layers        = cfg_.total_layers;
                    prof.num_experts       = cfg_.experts_per_layer;
                    prof.scores            = std::move(exp_scores);
                    prof.total_activations = std::move(exp_acts);
                }
            }
            if (!profile_scores_.empty() &&
                prof.num_layers == cfg_.total_layers &&
                prof.num_experts == cfg_.experts_per_layer) {
                profile_decay_       = prof.decay_factor;
                profile_step_count_  = prof.step_count;
                profile_scores_      = prof.scores;
                profile_activations_ = prof.total_activations;
            }
            if (budgets_.tier0_slots > 0 && !tier0_classes_.empty()) {
                std::vector<uint32_t> class_caps(tier0_classes_.size(), 0u);
                std::vector<uint32_t> class_seeded(tier0_classes_.size(), 0u);
                uint32_t total_seed_cap = 0u;
                for (size_t ci = 0; ci < tier0_classes_.size(); ++ci) {
                    const uint32_t cap_ci = tier0_classes_[ci].capacity();
                    // If an explicit multi-size-class pool's budget covers 100% of its experts (e.g. pinned
                    // hot native class), pre-seed 100% at startup to eliminate runtime cold-fill stalls!
                    const bool full_dedicated = (!cfg_.size_classes.empty() &&
                                                 ci < plans.size() &&
                                                 plans[ci].req_budget > 0ULL &&
                                                 plans[ci].max_experts > 0u &&
                                                 cap_ci >= plans[ci].max_experts);
                    const double frac = full_dedicated ? 1.0 : (compact_cold_tier1 ? 0.95 : kProfileSeedCapFraction);
                    class_caps[ci] = full_dedicated
                        ? cap_ci
                        : static_cast<uint32_t>(std::floor(static_cast<double>(cap_ci) * frac));
                    total_seed_cap += class_caps[ci];
                }
                const auto hot = prof.top_pairs(static_cast<size_t>(prof.num_layers) * prof.num_experts, false);
                const double max_seed_score = (!hot.empty() && hot.front().score > 0.0) ? hot.front().score : 1.0;
                uint32_t seeded = 0;
                for (const auto& entry : hot) {
                    if (seeded >= total_seed_cap) break;
                    if (cfg_.total_layers > 0 && entry.layer_idx >= static_cast<uint32_t>(cfg_.total_layers)) continue;
                    if (cfg_.experts_per_layer > 0 && entry.expert_idx >= static_cast<uint32_t>(cfg_.experts_per_layer)) continue;
                    if (is_layer_forced_cpu(entry.layer_idx)) continue;

                    const ExpertKey key = ExpertKey::make(entry.layer_idx, entry.expert_idx);
                    if (key_to_tier0_.find(key) != key_to_tier0_.end()) continue;

                    const uint16_t cls = size_class_for_key_locked(key);
                    if (cls >= tier0_classes_.size() || class_seeded[cls] >= class_caps[cls]) continue;

                    // Normalize initial LFU into [1.0, 4.0] so raw-count profiles (e.g. Strata Q4US
                    // scores up to 10,000+) warm-start the cache without permanently freezing eviction
                    // against live prompt-local hot experts.
                    const double init_lfu = 1.0 + 3.0 * std::clamp(entry.score / max_seed_score, 0.0, 1.0);
                    const uint32_t slot_idx = allocate_or_evict_tier0_locked(key, init_lfu, cls);
                    if (slot_idx == UINT32_MAX) continue;
                    tier0_slots_[slot_idx].seeded_pending_load = true;
                    tier0_slots_[slot_idx].tier = ExpertResidencyTier::Tier0Device;
                    ++class_seeded[cls];
                    ++seeded;
                }
                telemetry_.profile_seeded.store(seeded, std::memory_order_relaxed);
            }
        }
    }

    if (cfg_.enable_horizon_cold_moe) {
        horizon::HorizonPoolConfig hcfg{};
        hcfg.ram_cache_bytes = cfg_.horizon_ram_cache_bytes;
        hcfg.use_direct_io   = cfg_.horizon_use_direct_io;
        hcfg.pin_ram_cache   = cfg_.horizon_pin_ram_cache;
        hcfg.io_threads      = 2u;
        hcfg.validate_glckv2 = false;
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        owned_horizon_pool_ = std::make_unique<horizon::HorizonNvmePagePool>(hcfg);
        horizon_pool_       = owned_horizon_pool_.get();
        horizon_cold_meta_.clear();
        horizon_disk_bytes_.store(0ULL, std::memory_order_relaxed);
        horizon_disk_ns_.store(0ULL, std::memory_order_relaxed);
        horizon_probe_result_ = {};
    }

    if (cfg_.enable_horizon_cold_moe && cfg_.horizon_auto_gate &&
        (!cfg_.horizon_cold_dir.empty() ||
         cfg_.horizon_probe_cfg.simulated_seq_mb_s > 0.0 ||
         cfg_.horizon_probe_cfg.simulated_rand_mb_s > 0.0)) {
        (void)probe_horizon_storage(cfg_.horizon_cold_dir, cfg_.horizon_probe_cfg);
    }

    initialized_ = true;
    return true;
}

void ExpertMemoryManager::shutdown() {
    {
        std::unique_lock<std::mutex> lk(mu_);
        initialized_ = false;
        staging_cv_.notify_all();
        for (uint32_t r = 0; r < static_cast<uint32_t>(staging_ring_.size()); ++r) {
            while (staging_ring_[r].state != StagingState::Free || staging_ring_[r].waiters > 0) {
                if (staging_ring_[r].state == StagingState::Submitted && !staging_ring_[r].wait_in_progress) {
                    wait_staging_slot_locked(r, lk);
                } else {
                    staging_cv_.wait(lk);
                }
            }
        }
#if STRIX_HAS_VULKAN
        if (vk_ && vk_->device() != VK_NULL_HANDLE) {
            for (auto& rs : staging_ring_) {
                if (rs.xfer.valid()) {
                    vk_->wait_transfer_fence(rs.xfer, UINT64_MAX);
                    vk_->destroy_transfer_staging_buffer(rs.xfer);
                }
            }
            for (auto& t1s : tier1_vk_slabs_) {
                if (t1s.valid()) {
                    vk_->free_buffer(t1s);
                }
            }
            for (auto& slab : tier0_slabs_) {
                if (slab.valid()) {
                    vk_->free_buffer(slab);
                }
            }
        }
#endif
        staging_ring_.clear();
        tier0_slabs_.clear();
        tier0_host_slabs_.clear();
        tier0_classes_.clear();
        tier0_slots_.clear();
        key_to_tier0_.clear();
        miss_tracker_.clear();

        tier1_vk_slabs_.clear();
        tier1_host_arena_.reset();
        tier1_base_ptr_ = nullptr;
        tier1_slot_size_bytes_ = 0;
        tier1_free_cursor_ = 0;
        tier1_evict_cursor_ = 0;
        tier1_slots_.clear();
        key_to_tier1_.clear();

        sources_.clear();
        current_step_ = 1;
        next_submission_seq_ = 1;
        next_timeline_val_.store(1, std::memory_order_relaxed);
        telemetry_.mixed_bit_htq2_slabs.store(0, std::memory_order_relaxed);
        telemetry_.strixe2_cold_registered.store(0, std::memory_order_relaxed);
    }

    {
        std::lock_guard<std::mutex> blk(bounce_mu_);
        for (auto& b : bounce_pool_) {
            free_aligned_bytes(b.ptr);
            b.ptr = nullptr;
            b.capacity = 0;
        }
        bounce_pool_.clear();
    }

    {
        std::lock_guard<std::mutex> slk(shard_mu_);
        shards_.clear();
    }

    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        horizon_cold_meta_.clear();
        horizon_pool_ = nullptr;
        owned_horizon_pool_.reset();
        horizon_probe_result_ = {};
        horizon_disk_bytes_.store(0ULL, std::memory_order_relaxed);
        horizon_disk_ns_.store(0ULL, std::memory_order_relaxed);
    }

    vk_ = nullptr;
    slot_size_bytes_ = 0;
    budgets_ = {};
}

ExpertMemoryManager::ShardHandle::~ShardHandle() {
#ifdef _WIN32
    if (win_handle && win_handle != INVALID_HANDLE_VALUE) {
        ::CloseHandle(static_cast<HANDLE>(win_handle));
        win_handle = nullptr;
    }
#else
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
#endif
}

uint32_t ExpertMemoryManager::tier0_resident_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint32_t>(key_to_tier0_.size());
}

uint32_t ExpertMemoryManager::tier1_resident_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint32_t>(key_to_tier1_.size());
}

// ============================================================================
// Tier 2 Isolated File Descriptors & 4 KiB Sector-Aligned Bounce Reads
// ============================================================================

int32_t ExpertMemoryManager::register_shard_file(const std::string& path, std::string* err) {
    if (path.empty()) {
        if (err) *err = "Empty shard file path";
        return -1;
    }

    auto sh = std::make_shared<ShardHandle>();
    sh->path = path;

#ifdef _WIN32
    const std::wstring wpath = utf8_to_wide(path);
    if (wpath.empty()) {
        if (err) *err = "Invalid UTF-8 shard path: " + path;
        return -1;
    }
    // Use Windows OS page cache for <=512 MiB per-layer shards (e.g. STRIXE2 cold files) so
    // repeated reads hit host RAM at ~10 GB/s instead of unbuffered physical NVMe I/O. Keep
    // FILE_FLAG_NO_BUFFERING only for huge >512 MiB NVMe-streaming shards.
    std::error_code sz_ec;
    const uint64_t fsz_hint = std::filesystem::file_size(std::filesystem::path(wpath), sz_ec);
    const bool want_no_buf = (!sz_ec && fsz_hint > (512ULL << 20));
    HANDLE h = ::CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | (want_no_buf ? FILE_FLAG_NO_BUFFERING : 0u),
        nullptr);
    bool no_buf = want_no_buf;
    if (h == INVALID_HANDLE_VALUE) {
        // Fallback without FILE_FLAG_NO_BUFFERING only if filesystem driver rejects unbuffered I/O
        h = ::CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        no_buf = false;
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (err) *err = "CreateFileW failed for shard: " + path;
        return -1;
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
        ::CloseHandle(h);
        if (err) *err = "GetFileSizeEx failed for shard: " + path;
        return -1;
    }
    sh->win_handle = static_cast<void*>(h);
    sh->file_size = static_cast<uint64_t>(li.QuadPart);
    sh->no_buffering = no_buf;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "open() failed for shard: " + path;
        return -1;
    }
#ifdef F_NOCACHE
    (void)::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef POSIX_FADV_RANDOM
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        if (err) *err = "fstat() failed for shard: " + path;
        return -1;
    }
    sh->fd = fd;
    sh->file_size = static_cast<uint64_t>(st.st_size);
#endif

    std::lock_guard<std::mutex> slk(shard_mu_);
    const int32_t id = static_cast<int32_t>(shards_.size());
    shards_.push_back(std::move(sh));
    return id;
}

bool ExpertMemoryManager::read_shard_aligned(int32_t shard_id,
                                             uint64_t abs_offset,
                                             size_t byte_size,
                                             void* dst,
                                             std::string* err) {
    if (byte_size == 0) return true;
    if (!dst) {
        if (err) *err = "Null destination buffer";
        return false;
    }

    std::shared_ptr<ShardHandle> sh;
    {
        std::lock_guard<std::mutex> slk(shard_mu_);
        if (shard_id < 0 || static_cast<size_t>(shard_id) >= shards_.size() || !shards_[shard_id]) {
            if (err) *err = "Invalid shard_id";
            return false;
        }
        sh = shards_[shard_id];
    }

    if (abs_offset > sh->file_size || byte_size > sh->file_size - abs_offset) {
        if (err) *err = "Shard read out of file bounds";
        return false;
    }

    // Round [abs_offset, abs_offset + byte_size) to enclosing 4 KiB sector span.
    const uint64_t aligned_off = abs_offset & ~(static_cast<uint64_t>(kSectorAlignBytes) - 1ULL);
    const size_t   inner_off   = static_cast<size_t>(abs_offset - aligned_off);
    const uint64_t end_off     = abs_offset + static_cast<uint64_t>(byte_size);
    const uint64_t aligned_end = (end_off + static_cast<uint64_t>(kSectorAlignBytes) - 1ULL) &
                                 ~(static_cast<uint64_t>(kSectorAlignBytes) - 1ULL);
    const size_t   aligned_len = static_cast<size_t>(aligned_end - aligned_off);

    // Acquire a 4 KiB-aligned bounce buffer (cache hit or LRU victim).
    int32_t acquired_idx = -1;
    uint8_t* bounce_ptr = nullptr;
    bool cache_hit = false;
    std::unique_ptr<uint8_t, AlignedDeleter> temp_bounce;

    {
        std::lock_guard<std::mutex> blk(bounce_mu_);
        for (size_t i = 0; i < bounce_pool_.size(); ++i) {
            auto& b = bounce_pool_[i];
            if (!b.in_use && b.shard_id == shard_id &&
                b.aligned_off == aligned_off && b.aligned_len == aligned_len &&
                b.valid_bytes >= inner_off + byte_size) {
                b.in_use = true;
                b.lru_stamp = ++bounce_lru_clock_;
                acquired_idx = static_cast<int32_t>(i);
                bounce_ptr = b.ptr;
                cache_hit = true;
                break;
            }
        }
        if (!cache_hit) {
            uint64_t best_lru = UINT64_MAX;
            for (size_t i = 0; i < bounce_pool_.size(); ++i) {
                auto& b = bounce_pool_[i];
                if (!b.in_use && b.lru_stamp < best_lru) {
                    best_lru = b.lru_stamp;
                    acquired_idx = static_cast<int32_t>(i);
                }
            }
            if (acquired_idx >= 0) {
                auto& b = bounce_pool_[static_cast<size_t>(acquired_idx)];
                if (b.capacity < aligned_len) {
                    uint8_t* grown = alloc_aligned_bytes(aligned_len, kSectorAlignBytes);
                    if (!grown) {
                        if (err) *err = "Failed to allocate 4 KiB-aligned bounce buffer";
                        return false;
                    }
                    free_aligned_bytes(b.ptr);
                    b.ptr = grown;
                    b.capacity = aligned_len;
                }
                b.in_use = true;
                b.shard_id = -1;
                b.valid_bytes = 0;
                bounce_ptr = b.ptr;
            }
        }
    }

    if (!bounce_ptr) {
        temp_bounce.reset(alloc_aligned_bytes(aligned_len, kSectorAlignBytes));
        if (!temp_bounce) {
            if (err) *err = "Failed to allocate temporary 4 KiB-aligned bounce buffer";
            return false;
        }
        bounce_ptr = temp_bounce.get();
    }

    if (cache_hit) {
        std::memcpy(dst, bounce_ptr + inner_off, byte_size);
        std::lock_guard<std::mutex> blk(bounce_mu_);
        bounce_pool_[static_cast<size_t>(acquired_idx)].in_use = false;
        return true;
    }

    // Perform isolated unbuffered/overlapped sector-aligned read.
    size_t total_got = 0;
    bool read_ok = true;

#ifdef _WIN32
    HANDLE h = static_cast<HANDLE>(sh->win_handle);
    HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) {
        read_ok = false;
    } else {
        while (total_got < aligned_len) {
            const uint64_t cur_off = aligned_off + static_cast<uint64_t>(total_got);
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(aligned_len - total_got, 16ULL << 20));
            OVERLAPPED ov{};
            ov.Offset     = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
            ov.hEvent     = ev;
            ::ResetEvent(ev);
            DWORD got = 0;
            BOOL ok = ::ReadFile(h, bounce_ptr + total_got, chunk, &got, &ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    if (!::GetOverlappedResult(h, &ov, &got, TRUE)) {
                        if (::GetLastError() == ERROR_HANDLE_EOF) {
                            break;
                        }
                        read_ok = false;
                        break;
                    }
                } else if (gle == ERROR_HANDLE_EOF) {
                    break;
                } else {
                    read_ok = false;
                    break;
                }
            }
            if (got == 0) break;
            total_got += static_cast<size_t>(got);
            if (aligned_off + total_got >= sh->file_size) break;
        }
        ::CloseHandle(ev);
    }
#else
    while (total_got < aligned_len) {
        const uint64_t cur_off = aligned_off + static_cast<uint64_t>(total_got);
        const ssize_t r = ::pread(sh->fd,
                                  bounce_ptr + total_got,
                                  aligned_len - total_got,
                                  static_cast<off_t>(cur_off));
        if (r < 0) {
            if (errno == EINTR) continue;
            read_ok = false;
            break;
        }
        if (r == 0) break;
        total_got += static_cast<size_t>(r);
    }
#endif

    const bool enough = read_ok && (total_got >= inner_off + byte_size);
    if (enough) {
        std::memcpy(dst, bounce_ptr + inner_off, byte_size);
        telemetry_.tier2_reads.fetch_add(1, std::memory_order_relaxed);
    } else if (err) {
        *err = "Sector-aligned Tier 2 shard read failed or returned fewer bytes than requested";
    }

    if (acquired_idx >= 0) {
        std::lock_guard<std::mutex> blk(bounce_mu_);
        auto& b = bounce_pool_[static_cast<size_t>(acquired_idx)];
        if (enough) {
            b.shard_id = shard_id;
            b.aligned_off = aligned_off;
            b.aligned_len = aligned_len;
            b.valid_bytes = total_got;
            b.lru_stamp = ++bounce_lru_clock_;
        } else {
            b.shard_id = -1;
            b.valid_bytes = 0;
        }
        b.in_use = false;
    }

    return enough;
}

// ============================================================================
// Registration & Seeding
// ============================================================================

bool ExpertMemoryManager::register_expert_slice(ExpertKey key, const ExpertSliceSource& src, std::string* err) {
    if (!initialized_) {
        if (err) *err = "ExpertMemoryManager is not initialized";
        return false;
    }
    if (!src.valid()) {
        if (err) *err = "Invalid ExpertSliceSource";
        return false;
    }
    if (src.byte_size > slot_size_bytes_) {
        if (err) *err = "Expert slice byte_size exceeds configured slot_size_bytes";
        return false;
    }

    bool need_seed_upload = false;
    uint32_t seed_slot_idx = UINT32_MAX;
    {
        std::lock_guard<std::mutex> lk(mu_);
        sources_[key] = src;
        const uint16_t want_cls = find_size_class_for_bytes_locked(src.byte_size);
        auto it = key_to_tier0_.find(key);
        if (it != key_to_tier0_.end()) {
            const uint32_t old_idx = it->second;
            Tier0Slot& old_slot = tier0_slots_[old_idx];
            if (want_cls != UINT16_MAX && old_slot.size_class != want_cls && old_slot.pin_count == 0 &&
                old_slot.tier != ExpertResidencyTier::InFlightDma) {
                const bool was_pending = old_slot.seeded_pending_load;
                const double old_freq = old_slot.freq;
                release_tier0_slot_locked(old_idx);
                if (was_pending) {
                    const uint32_t moved = allocate_or_evict_tier0_locked(key, old_freq, want_cls);
                    if (moved != UINT32_MAX) {
                        tier0_slots_[moved].seeded_pending_load = true;
                        tier0_slots_[moved].tier = ExpertResidencyTier::Tier0Device;
                        need_seed_upload = true;
                        seed_slot_idx = moved;
                    }
                }
            } else if (old_slot.seeded_pending_load) {
                if (src.byte_size <= old_slot.slot_capacity_bytes) {
                    need_seed_upload = true;
                    seed_slot_idx = old_idx;
                } else {
                    release_tier0_slot_locked(old_idx);
                }
            } else if (src.byte_size > old_slot.slot_capacity_bytes && old_slot.pin_count == 0 &&
                       old_slot.tier != ExpertResidencyTier::InFlightDma) {
                release_tier0_slot_locked(old_idx);
            }
        }
        if (src.shard_id >= 0 && src.host_ptr == nullptr && src.part_count == 0u) {
            std::shared_ptr<ShardHandle> sh;
            {
                std::lock_guard<std::mutex> slk(shard_mu_);
                if (static_cast<size_t>(src.shard_id) < shards_.size()) {
                    sh = shards_[static_cast<size_t>(src.shard_id)];
                }
            }
            if (sh) {
                register_horizon_cold_slice_unlocked(key, sh->path, src.abs_offset, src.byte_size, sh->file_size);
            }
        }
    }

    if (need_seed_upload) {
        std::vector<uint8_t> tmp;
        const uint8_t* ptr = (src.part_count == 0u) ? src.host_ptr : nullptr;
        size_t sz = src.byte_size;
        if (!ptr && src.part_count == 0u) {
            tmp.resize(sz);
            if (!load_source_bytes_unlocked(key, src, tmp.data(), sz, &sz)) {
                if (err) *err = "Failed reading seeded Tier 2 expert slice";
                return false;
            }
            ptr = tmp.data();
        }
        bool uploaded = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = key_to_tier0_.find(key);
            if (it != key_to_tier0_.end() && it->second == seed_slot_idx) {
                Tier0Slot& slot = tier0_slots_[seed_slot_idx];
                if (slot.seeded_pending_load) {
                    if (!upload_tier0_source_sync(slot, src, ptr, sz)) {
                        if (err) *err = "Failed uploading seeded expert to Tier 0";
                        return false;
                    }
                    slot.seeded_pending_load = false;
                    slot.tier = ExpertResidencyTier::Tier0Device;
                    slot.aux_tag = src.aux_tag;
                    refresh_mixed_bit_slab_gauge_locked();
                    uploaded = true;
                }
            }
        }
        if (uploaded) {
            maybe_release_source_host_pages(src);
        }
    }
    return true;
}

bool ExpertMemoryManager::register_strixe2_cold_layer(const std::string& strixe2_path,
                                                      uint32_t layer_override,
                                                      uint32_t* out_registered_count,
                                                      bool* out_flatquant_absorbed,
                                                      std::string* err) {
    if (out_registered_count) *out_registered_count = 0u;
    if (out_flatquant_absorbed) *out_flatquant_absorbed = false;
    if (!initialized_) {
        if (err) *err = "ExpertMemoryManager is not initialized";
        return false;
    }
    if (strixe2_path.empty()) {
        if (err) *err = "Empty STRIXE2 cold-expert path";
        return false;
    }

    uint8_t header_page[kStrixeHeaderPageBytes]{};
    {
        std::ifstream ifs(strixe2_path, std::ios::binary);
        if (!ifs) {
            if (err) *err = "Failed to open STRIXE2 file: " + strixe2_path;
            return false;
        }
        ifs.read(reinterpret_cast<char*>(header_page), static_cast<std::streamsize>(sizeof(header_page)));
        const std::streamsize got = ifs.gcount();
        if (got < static_cast<std::streamsize>(sizeof(StrixExpertFileHeader))) {
            if (err) *err = "Truncated STRIXE2 header (<64 bytes): " + strixe2_path;
            return false;
        }
        Strixe2HeaderInfo probe{};
        if (!parse_strixe2_header(header_page, static_cast<size_t>(got), probe, err)) {
            return false;
        }
        if (!probe.is_v2_soa) {
            if (err) *err = "Expected STRIXE2 v2 SoA file for cold-expert slab registration";
            return false;
        }
        if (probe.header.expert_stride_bytes > slot_size_bytes_) {
            if (err) *err = "STRIXE2 cold expert_stride_bytes exceeds configured Tier 0 slot_size_bytes";
            return false;
        }
        std::error_code fsec;
        const uint64_t fsize = static_cast<uint64_t>(std::filesystem::file_size(strixe2_path, fsec));
        const uint64_t cold_base = probe.cold_payload_offset;
        const uint64_t stride = probe.header.expert_stride_bytes;
        const uint64_t cold_span = static_cast<uint64_t>(probe.header.n_cold_experts) * stride;
        if (fsec || cold_base > fsize || cold_span > fsize - cold_base) {
            if (err) *err = "STRIXE2 file truncated before end of cold expert payload: " + strixe2_path;
            return false;
        }
        const int32_t shard_id = register_shard_file(strixe2_path, err);
        if (shard_id < 0) {
            return false;
        }
        const uint32_t layer_id = (layer_override != UINT32_MAX) ? layer_override : probe.header.layer_id;
        uint32_t registered = 0u;
        for (uint32_t i = 0u; i < probe.header.n_cold_experts; ++i) {
            const uint32_t eid = probe.cold_expert_ids[i];
            ExpertSliceSource src{};
            src.shard_id   = shard_id;
            src.abs_offset = cold_base + static_cast<uint64_t>(i) * stride;
            src.byte_size  = static_cast<size_t>(stride);
            src.aux_tag    = static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2);
            if (!register_expert_slice(ExpertKey::make(layer_id, eid), src, err)) {
                return false;
            }
            ++registered;
        }
        telemetry_.strixe2_cold_registered.fetch_add(registered, std::memory_order_relaxed);
        if (out_registered_count) *out_registered_count = registered;
        if (out_flatquant_absorbed) *out_flatquant_absorbed = probe.flatquant_absorbed;
    }
    return true;
}

bool ExpertMemoryManager::prewarm_expert(ExpertKey key, const void* host_ptr, size_t byte_size, std::string* err) {
    if (!host_ptr || byte_size == 0) {
        if (err) *err = "Null or empty prewarm buffer";
        return false;
    }
    ExpertSliceSource src{};
    src.host_ptr = static_cast<const uint8_t*>(host_ptr);
    src.byte_size = byte_size;
    if (!register_expert_slice(key, src, err)) {
        return false;
    }
    if (is_layer_forced_cpu(key.layer())) {
        return true;
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto it = key_to_tier0_.find(key);
    if (it != key_to_tier0_.end()) {
        Tier0Slot& s = tier0_slots_[it->second];
        if (!s.seeded_pending_load) {
            return true;
        }
        const bool ok = upload_tier0_slot_sync(s, host_ptr, byte_size);
        if (ok) {
            s.seeded_pending_load = false;
            s.tier = ExpertResidencyTier::Tier0Device;
        }
        return ok;
    }

    if (tier0_slots_.empty()) {
        return false;
    }
    const uint16_t cls = find_size_class_for_bytes_locked(byte_size);
    if (cls == UINT16_MAX) {
        return false;
    }
    const uint32_t slot_idx = allocate_or_evict_tier0_locked(key, 2.0, cls);
    if (slot_idx == UINT32_MAX) {
        return false;
    }
    Tier0Slot& slot = tier0_slots_[slot_idx];
    if (!upload_tier0_slot_sync(slot, host_ptr, byte_size)) {
        release_tier0_slot_locked(slot_idx);
        return false;
    }
    slot.tier = ExpertResidencyTier::Tier0Device;
    slot.seeded_pending_load = false;
    return true;
}

// ============================================================================
// Tier 0 Eviction & Allocation (LFU + Recency-Decay LRU, Pin/DMA-Safe)
// ============================================================================

double ExpertMemoryManager::compute_eviction_score(const Tier0Slot& slot) const noexcept {
    const uint64_t dt = (current_step_ >= slot.last_step) ? (current_step_ - slot.last_step) : 0ULL;
    const double tau = std::max(1.0, cfg_.lfu_decay_tau);
    const double decay = std::exp2(-static_cast<double>(dt) / tau);
    const double recency_bonus = 1.0 / (1.0 + static_cast<double>(dt));
    double score = slot.freq * decay + recency_bonus;
    if (cfg_.shallow_retention_bias > 0.0 && cfg_.total_layers > 1) {
        const double depth_frac = std::clamp(
            static_cast<double>(slot.key.layer()) / static_cast<double>(cfg_.total_layers - 1),
            0.0, 1.0);
        score *= (1.0 + cfg_.shallow_retention_bias * (1.0 - depth_frac));
    }
    return score;
}

uint16_t ExpertMemoryManager::find_size_class_for_bytes_locked(size_t byte_size) const noexcept {
    if (byte_size == 0 || tier0_classes_.empty()) return UINT16_MAX;
    for (size_t ci = 0; ci < tier0_classes_.size(); ++ci) {
        if (tier0_classes_[ci].slot_size_bytes >= byte_size && tier0_classes_[ci].capacity() > 0u) {
            return static_cast<uint16_t>(ci);
        }
    }
    return UINT16_MAX;
}

uint16_t ExpertMemoryManager::size_class_for_key_locked(ExpertKey key, size_t hint_bytes) const noexcept {
    size_t need = hint_bytes;
    if (need == 0) {
        auto sit = sources_.find(key);
        if (sit != sources_.end() && sit->second.byte_size > 0) {
            need = sit->second.byte_size;
        }
    }
    if (need == 0 && cfg_.expert_size_lookup) {
        need = cfg_.expert_size_lookup(key.layer(), key.expert());
    }
    if (need == 0) {
        need = slot_size_bytes_;
    }
    return find_size_class_for_bytes_locked(need);
}

uint32_t ExpertMemoryManager::class_resident_count_locked(uint16_t size_class) const noexcept {
    if (size_class >= tier0_classes_.size()) return 0u;
    return tier0_classes_[size_class].resident_count;
}

bool ExpertMemoryManager::is_class_full_locked(uint16_t size_class) const noexcept {
    if (size_class >= tier0_classes_.size()) return true;
    const auto& sc = tier0_classes_[size_class];
    return sc.resident_count >= sc.capacity();
}

void ExpertMemoryManager::release_tier0_slot_locked(uint32_t slot_idx) noexcept {
    if (slot_idx >= tier0_slots_.size()) return;
    Tier0Slot& s = tier0_slots_[slot_idx];
    if (s.occupied) {
        key_to_tier0_.erase(s.key);
        if (s.size_class < tier0_classes_.size() && tier0_classes_[s.size_class].resident_count > 0u) {
            --tier0_classes_[s.size_class].resident_count;
        }
    }
    s.occupied = false;
    s.key = {};
    s.pin_count = 0;
    s.inflight_ring_idx = UINT32_MAX;
    s.inflight_seq = 0;
    s.aux_tag = 0ULL;
    s.seeded_pending_load = false;
    s.tier = ExpertResidencyTier::Tier2Disk;
}

uint32_t ExpertMemoryManager::select_tier0_victim_locked(uint16_t size_class) const noexcept {
    if (size_class >= tier0_classes_.size()) {
        return UINT32_MAX;
    }
    const auto& sc = tier0_classes_[size_class];
    for (uint32_t i = sc.slot_begin; i < sc.slot_end; ++i) {
        if (!tier0_slots_[i].occupied) {
            return i;
        }
    }

    uint32_t best_idx = UINT32_MAX;
    double best_score = std::numeric_limits<double>::infinity();
    uint64_t best_step = UINT64_MAX;

    for (uint32_t i = sc.slot_begin; i < sc.slot_end; ++i) {
        const Tier0Slot& s = tier0_slots_[i];
        if (s.pin_count > 0 || s.tier == ExpertResidencyTier::InFlightDma) {
            continue;
        }
        const double ev_sc = compute_eviction_score(s);
        if (ev_sc < best_score - 1e-12 ||
            (std::fabs(ev_sc - best_score) <= 1e-12 && s.last_step < best_step)) {
            best_score = ev_sc;
            best_step = s.last_step;
            best_idx = i;
        }
    }
    return best_idx;
}

uint32_t ExpertMemoryManager::allocate_or_evict_tier0_locked(ExpertKey key, double init_freq, uint16_t size_class, bool* out_was_eviction) {
    if (out_was_eviction) *out_was_eviction = false;
    if (size_class >= tier0_classes_.size() || tier0_classes_[size_class].capacity() == 0u) {
        return UINT32_MAX;
    }
    auto existing = key_to_tier0_.find(key);
    if (existing != key_to_tier0_.end()) {
        const uint32_t eidx = existing->second;
        if (tier0_slots_[eidx].size_class == size_class) {
            return eidx;
        }
        if (tier0_slots_[eidx].pin_count > 0 || tier0_slots_[eidx].tier == ExpertResidencyTier::InFlightDma) {
            return UINT32_MAX;
        }
        release_tier0_slot_locked(eidx);
    }

    const uint32_t victim = select_tier0_victim_locked(size_class);
    if (victim == UINT32_MAX) {
        return UINT32_MAX;
    }

    Tier0Slot& slot = tier0_slots_[victim];
    if (slot.occupied) {
        key_to_tier0_.erase(slot.key);
        telemetry_.evictions.fetch_add(1, std::memory_order_relaxed);
        if (out_was_eviction) *out_was_eviction = true;
    } else {
        ++tier0_classes_[size_class].resident_count;
    }

    slot.key = key;
    slot.occupied = true;
    slot.pin_count = 0;
    slot.inflight_ring_idx = UINT32_MAX;
    slot.inflight_seq = 0;
    slot.freq = init_freq;
    slot.last_step = current_step_;
    slot.seeded_pending_load = false;
    auto sit = sources_.find(key);
    slot.aux_tag = (sit != sources_.end()) ? sit->second.aux_tag : 0ULL;
    key_to_tier0_[key] = victim;
    refresh_mixed_bit_slab_gauge_locked();
    return victim;
}

void ExpertMemoryManager::register_horizon_cold_slice_unlocked(ExpertKey key,
                                                               const std::string& path,
                                                               uint64_t abs_offset,
                                                               size_t byte_size,
                                                               uint64_t file_size) {
    if (path.empty() || byte_size == 0u) return;
    horizon::HorizonNvmePagePool* pool = nullptr;
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
        if (!pool) return;
        const uint64_t aligned_off = (abs_offset / kSectorAlignBytes) * kSectorAlignBytes;
        const uint64_t head_pad    = abs_offset - aligned_off;
        const uint64_t req_end     = abs_offset + static_cast<uint64_t>(byte_size);
        uint64_t aligned_end = ((req_end + kSectorAlignBytes - 1ULL) / kSectorAlignBytes) * kSectorAlignBytes;
        if (file_size > 0ULL && aligned_end > file_size) {
            aligned_end = file_size;
        }
        const uint64_t read_len = (aligned_end > aligned_off) ? (aligned_end - aligned_off) : static_cast<uint64_t>(byte_size);
        pool->register_cold_blob(
            horizon::ColdPageKey{horizon::kColdDomainMoeExpert, key.layer(), key.expert()},
            path,
            aligned_off,
            read_len);
        horizon_cold_meta_[key] = HorizonColdSliceMeta{head_pad, byte_size};
    }
}

bool ExpertMemoryManager::read_horizon_cold_bytes_unlocked(ExpertKey key,
                                                           void* dst,
                                                           size_t max_bytes,
                                                           size_t* out_bytes) {
    horizon::HorizonNvmePagePool* pool = nullptr;
    HorizonColdSliceMeta meta{};
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
        if (!pool || !pool->paging_enabled()) return false;
        auto it = horizon_cold_meta_.find(key);
        if (it == horizon_cold_meta_.end()) return false;
        meta = it->second;
    }
    if (!dst || max_bytes < meta.exact_bytes || meta.exact_bytes == 0u) return false;

    horizon::ColdPageRequest req{};
    req.key = horizon::ColdPageKey{horizon::kColdDomainMoeExpert, key.layer(), key.expert()};
    const auto t0 = std::chrono::steady_clock::now();
    horizon::CachedColdPage page = pool->read_page(req);
    const auto t1 = std::chrono::steady_clock::now();
    if (page.status != horizon::Glckv2Status::Ok || !page.buffer) {
        return false;
    }
    if (meta.head_pad + meta.exact_bytes > page.buffer->size()) {
        return false;
    }
    if (!page.from_ram_cache) {
        const uint64_t dt_ns = static_cast<uint64_t>(
            std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
        horizon_disk_bytes_.fetch_add(static_cast<uint64_t>(page.buffer->size()), std::memory_order_relaxed);
        horizon_disk_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
        telemetry_.tier2_reads.fetch_add(1, std::memory_order_relaxed);
    }
    std::memcpy(dst, page.buffer->data() + meta.head_pad, meta.exact_bytes);
    if (out_bytes) *out_bytes = meta.exact_bytes;
    return true;
}

bool ExpertMemoryManager::load_source_bytes_unlocked(ExpertKey key,
                                                     const ExpertSliceSource& src,
                                                     void* dst,
                                                     size_t max_bytes,
                                                     size_t* out_bytes) {
    if (!src.valid() || !dst || max_bytes < src.byte_size) return false;
    if (src.part_count > 0u) {
        auto* dst_u8 = static_cast<uint8_t*>(dst);
        for (uint32_t i = 0; i < src.part_count; ++i) {
            std::memcpy(dst_u8 + src.parts[i].dst_offset, src.parts[i].host_ptr, src.parts[i].byte_size);
        }
        if (out_bytes) *out_bytes = src.byte_size;
        return true;
    }
    if (src.host_ptr != nullptr) {
        std::memcpy(dst, src.host_ptr, src.byte_size);
        if (out_bytes) *out_bytes = src.byte_size;
        return true;
    }
    if (read_horizon_cold_bytes_unlocked(key, dst, max_bytes, out_bytes)) {
        return true;
    }
    if (src.shard_id < 0) {
        return false;
    }
    if (!read_shard_aligned(src.shard_id, src.abs_offset, src.byte_size, dst, nullptr)) {
        return false;
    }
    if (out_bytes) *out_bytes = src.byte_size;
    return true;
}

bool ExpertMemoryManager::load_source_bytes_unlocked(const ExpertSliceSource& src,
                                                     void* dst,
                                                     size_t max_bytes,
                                                     size_t* out_bytes) {
    return load_source_bytes_unlocked(ExpertKey{}, src, dst, max_bytes, out_bytes);
}

bool ExpertMemoryManager::upload_tier0_slot_sync(Tier0Slot& slot, const void* src_bytes, size_t bytes) {
    const size_t cap = (slot.slot_capacity_bytes > 0) ? slot.slot_capacity_bytes : slot_size_bytes_;
    if (!src_bytes || bytes == 0 || bytes > cap) return false;
#if STRIX_HAS_VULKAN
    if (vk_ && vk_->device() != VK_NULL_HANDLE && slot.slab_idx < tier0_slabs_.size()) {
        std::lock_guard<std::mutex> xlk(vk_transfer_mu_);
        return vk_->upload_to_buffer(tier0_slabs_[slot.slab_idx], src_bytes, bytes, slot.offset_in_slab);
    }
#endif
    if (slot.host_ptr != nullptr) {
        std::memcpy(slot.host_ptr, src_bytes, bytes);
        return true;
    }
    return false;
}

bool ExpertMemoryManager::upload_tier0_source_sync(Tier0Slot& slot,
                                                   const ExpertSliceSource& src,
                                                   const void* materialized_bytes,
                                                   size_t bytes) {
    const size_t cap = (slot.slot_capacity_bytes > 0) ? slot.slot_capacity_bytes : slot_size_bytes_;
    if (src.part_count > 0u) {
        if (src.byte_size == 0 || src.byte_size > cap) return false;
        // Fast path: copy each packed sub-tensor directly into slab offset (zero intermediate copy!)
        if (slot.host_ptr != nullptr) {
            auto* dst = static_cast<uint8_t*>(slot.host_ptr);
            for (uint32_t i = 0; i < src.part_count; ++i) {
                std::memcpy(dst + src.parts[i].dst_offset, src.parts[i].host_ptr, src.parts[i].byte_size);
            }
            return true;
        }
#if STRIX_HAS_VULKAN
        if (vk_ && vk_->device() != VK_NULL_HANDLE && slot.slab_idx < tier0_slabs_.size()) {
            std::lock_guard<std::mutex> xlk(vk_transfer_mu_);
            for (uint32_t i = 0; i < src.part_count; ++i) {
                if (!vk_->upload_to_buffer(tier0_slabs_[slot.slab_idx],
                                           src.parts[i].host_ptr,
                                           src.parts[i].byte_size,
                                           slot.offset_in_slab + src.parts[i].dst_offset)) {
                    return false;
                }
            }
            return true;
        }
#endif
        return false;
    }
    return upload_tier0_slot_sync(slot, materialized_bytes, bytes);
}

void ExpertMemoryManager::maybe_release_source_host_pages(const ExpertSliceSource& src) noexcept {
    if (!cfg_.release_host_pages_on_upload || !src.is_file_mmap) {
        return;
    }
    size_t released = 0;
    if (src.part_count > 0u) {
        for (uint32_t i = 0; i < src.part_count; ++i) {
            released += release_mmap_interior_pages(src.parts[i].host_ptr, src.parts[i].byte_size, true);
        }
    } else if (src.host_ptr != nullptr) {
        released += release_mmap_interior_pages(src.host_ptr, src.byte_size, true);
    }
    if (released > 0) {
        telemetry_.host_bytes_released.fetch_add(static_cast<uint64_t>(released), std::memory_order_relaxed);
    }
}

void ExpertMemoryManager::refresh_mixed_bit_slab_gauge_locked() noexcept {
    uint64_t count = 0ULL;
    for (const auto& s : tier0_slots_) {
        if (s.occupied && !s.seeded_pending_load && s.tier == ExpertResidencyTier::Tier0Device &&
            (s.aux_tag == static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2) ||
             s.aux_tag == static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq1))) {
            ++count;
        }
    }
    telemetry_.mixed_bit_htq2_slabs.store(count, std::memory_order_relaxed);
}

void ExpertMemoryManager::retire_completed_staging_locked() {
#if STRIX_HAS_VULKAN
    if (!vk_ || vk_->device() == VK_NULL_HANDLE) return;
    bool retired_any = false;
    for (uint32_t ridx = 0; ridx < static_cast<uint32_t>(staging_ring_.size()); ++ridx) {
        auto& rs = staging_ring_[ridx];
        // Never poll or retire while Preparing (not yet submitted to GPU) or while a waiter owns wait_transfer_fence.
        if (rs.state != StagingState::Submitted || rs.wait_in_progress || rs.waiters > 0) continue;
        if (vk_->poll_transfer_fence(rs.xfer)) {
            const uint64_t seq = rs.submission_seq;
            for (const auto& [lay, slot_idx] : rs.pending_slots) {
                (void)lay;
                if (slot_idx < tier0_slots_.size()) {
                    Tier0Slot& s = tier0_slots_[slot_idx];
                    if (s.tier == ExpertResidencyTier::InFlightDma &&
                        s.inflight_ring_idx == ridx &&
                        s.inflight_seq == seq) {
                        s.tier = ExpertResidencyTier::Tier0Device;
                        s.seeded_pending_load = false;
                        s.inflight_ring_idx = UINT32_MAX;
                        s.inflight_seq = 0;
                        telemetry_.dma_promotions.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            rs.pending_slots.clear();
            rs.state = StagingState::Free;
            retired_any = true;
        }
    }
    if (retired_any) {
        refresh_mixed_bit_slab_gauge_locked();
        staging_cv_.notify_all();
    }
#endif
}

bool ExpertMemoryManager::wait_staging_slot_locked(uint32_t ring_idx, std::unique_lock<std::mutex>& lk) {
    if (ring_idx >= staging_ring_.size()) return false;
#if STRIX_HAS_VULKAN
    auto& initial = staging_ring_[ring_idx];
    if (initial.state == StagingState::Free) return true;
    if (!vk_ || vk_->device() == VK_NULL_HANDLE) return true;

    const uint64_t target_seq = initial.submission_seq;
    for (;;) {
        auto& rs = staging_ring_[ring_idx];
        if (rs.state == StagingState::Free || rs.submission_seq != target_seq) {
            return true;
        }
        if (rs.state == StagingState::Preparing || rs.wait_in_progress) {
            ++rs.waiters;
            staging_cv_.wait(lk);
            auto& rs_after = staging_ring_[ring_idx];
            if (rs_after.waiters > 0) {
                --rs_after.waiters;
            }
            if (rs_after.waiters == 0) {
                staging_cv_.notify_all();
            }
            continue;
        }

        // Sole waiter allowed to invoke vk_->wait_transfer_fence on rs.xfer for target_seq.
        rs.wait_in_progress = true;
        ++rs.waiters;
        TransferStagingBuffer* xfer_ptr = &rs.xfer;
        lk.unlock();
        const bool ok = vk_->wait_transfer_fence(*xfer_ptr, UINT64_MAX);
        lk.lock();

        auto& rs_now = staging_ring_[ring_idx];
        if (rs_now.waiters > 0) {
            --rs_now.waiters;
        }
        rs_now.wait_in_progress = false;

        if (rs_now.submission_seq == target_seq && rs_now.state == StagingState::Submitted) {
            for (const auto& [lay, slot_idx] : rs_now.pending_slots) {
                (void)lay;
                if (slot_idx < tier0_slots_.size()) {
                    Tier0Slot& s = tier0_slots_[slot_idx];
                    if (s.tier == ExpertResidencyTier::InFlightDma &&
                        s.inflight_ring_idx == ring_idx &&
                        s.inflight_seq == target_seq) {
                        s.inflight_ring_idx = UINT32_MAX;
                        s.inflight_seq = 0;
                        if (ok) {
                            s.tier = ExpertResidencyTier::Tier0Device;
                            s.seeded_pending_load = false;
                            telemetry_.dma_promotions.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            release_tier0_slot_locked(slot_idx);
                        }
                    }
                }
            }
            rs_now.pending_slots.clear();
            rs_now.state = StagingState::Free;
            refresh_mixed_bit_slab_gauge_locked();
        }
        staging_cv_.notify_all();
        return ok;
    }
#else
    (void)lk;
    return true;
#endif
}

uint8_t* ExpertMemoryManager::ensure_tier1_cached_locked(ExpertKey key, const ExpertSliceSource& src, size_t* out_bytes) {
    if (out_bytes) *out_bytes = src.byte_size;
    if (budgets_.uma_alias_active) {
        // In UMA zero-copy alias mode, Tier 0 host_ptr IS the physical shared allocation.
        auto it0 = key_to_tier0_.find(key);
        if (it0 != key_to_tier0_.end() && tier0_slots_[it0->second].host_ptr != nullptr &&
            !tier0_slots_[it0->second].seeded_pending_load) {
            return static_cast<uint8_t*>(tier0_slots_[it0->second].host_ptr);
        }
        return nullptr;
    }
    if (tier1_slots_.empty()) {
        return nullptr;
    }
    auto it1 = key_to_tier1_.find(key);
    if (it1 != key_to_tier1_.end()) {
        Tier1Entry& e = tier1_slots_[it1->second];
        e.last_step = current_step_;
        e.freq += 1.0;
        if (out_bytes) *out_bytes = e.byte_size;
        return e.host_ptr;
    }
    return nullptr;
}

// ============================================================================
// Prefetch / Wait-and-Resolve / Pin Release / CPU Fallback
// ============================================================================

void ExpertMemoryManager::record_profile_activations(uint32_t layer, const uint32_t* expert_ids, uint32_t k) {
    if (!initialized_ || !expert_ids || k == 0) return;
    std::lock_guard<std::mutex> plk(mu_);
    if (!profile_scores_.empty() &&
        layer < static_cast<uint32_t>(cfg_.total_layers) &&
        cfg_.experts_per_layer > 0) {
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.experts_per_layer);
        for (int32_t e = 0; e < cfg_.experts_per_layer; ++e) {
            profile_scores_[base + static_cast<size_t>(e)] *= profile_decay_;
        }
        for (uint32_t i = 0; i < k; ++i) {
            const uint32_t eid = expert_ids[i];
            if (eid < static_cast<uint32_t>(cfg_.experts_per_layer)) {
                const size_t idx = base + static_cast<size_t>(eid);
                profile_scores_[idx] += 1.0;
                profile_activations_[idx] += 1;
            }
        }
        ++profile_step_count_;
    }
}

int64_t ExpertMemoryManager::profile_step_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return profile_step_count_;
}

void ExpertMemoryManager::prefetch_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t k) {
    if (!initialized_ || !expert_ids || k == 0) return;
    record_profile_activations(layer, expert_ids, k);

    if (tier0_slots_.empty()) return;
    if (is_layer_forced_cpu(layer)) return;

    struct PendingCopy {
        ExpertKey         key;
        uint32_t          slot_idx;
        ExpertSliceSource src;
    };
    std::vector<PendingCopy> to_copy;

    std::unique_lock<std::mutex> lk(mu_);
    retire_completed_staging_locked();

    to_copy.reserve(k);
    for (uint32_t i = 0; i < k; ++i) {
        const ExpertKey key = ExpertKey::make(layer, expert_ids[i]);
        auto it = key_to_tier0_.find(key);
        if (it != key_to_tier0_.end()) {
            Tier0Slot& s = tier0_slots_[it->second];
            if (!s.seeded_pending_load) {
                s.last_step = current_step_;
                continue;
            }
            auto sit = sources_.find(key);
            if (sit != sources_.end()) {
                to_copy.push_back({key, it->second, sit->second});
            }
            continue;
        }
        auto sit = sources_.find(key);
        if (sit == sources_.end()) continue;

        bool duplicate = false;
        for (const auto& pc : to_copy) {
            if (pc.key == key) { duplicate = true; break; }
        }
        if (duplicate) continue;

        const uint16_t cls = find_size_class_for_bytes_locked(sit->second.byte_size);
        if (cls == UINT16_MAX) continue;
        const uint32_t slot_idx = allocate_or_evict_tier0_locked(key, 1.0, cls);
        if (slot_idx == UINT32_MAX) continue;

        tier0_slots_[slot_idx].tier = ExpertResidencyTier::InFlightDma;
        to_copy.push_back({key, slot_idx, sit->second});
    }

    if (to_copy.empty()) return;

#if STRIX_HAS_VULKAN
    // On host-visible UMA slabs (slot.host_ptr != nullptr), a single direct memcpy avoids
    // double-copying through WC staging_ring_ and eliminates extra vkQueueSubmit/fence overhead.
    bool all_host_visible = true;
    for (const auto& pc : to_copy) {
        if (tier0_slots_[pc.slot_idx].host_ptr == nullptr) {
            all_host_visible = false;
            break;
        }
    }
    const bool use_async = (!all_host_visible && vk_ && vk_->device() != VK_NULL_HANDLE &&
                            cfg_.enable_async_prefetch != 0 && !staging_ring_.empty());
    if (use_async) {
        uint32_t ring_idx = UINT32_MAX;
        for (uint32_t r = 0; r < static_cast<uint32_t>(staging_ring_.size()); ++r) {
            if (staging_ring_[r].state == StagingState::Free && staging_ring_[r].waiters == 0) {
                ring_idx = r;
                break;
            }
        }
        if (ring_idx != UINT32_MAX) {
            StagingRingSlot& rs = staging_ring_[ring_idx];
            const size_t ring_cap = rs.xfer.capacity_bytes();
            const uint32_t max_in_ring = static_cast<uint32_t>(ring_cap / slot_size_bytes_);
            const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(to_copy.size()), max_in_ring);

            if (count > 0) {
                uint8_t* stage_ptr = static_cast<uint8_t*>(rs.xfer.mapped_ptr());
                TransferStagingBuffer* xfer_ptr = &rs.xfer;
                std::vector<PendingCopy> batch(to_copy.begin(), to_copy.begin() + count);
                // Release any surplus slots we didn't fit in this ring slot.
                for (size_t j = count; j < to_copy.size(); ++j) {
                    Tier0Slot& s = tier0_slots_[to_copy[j].slot_idx];
                    if (s.tier == ExpertResidencyTier::InFlightDma) {
                        release_tier0_slot_locked(to_copy[j].slot_idx);
                    }
                }

                const uint64_t my_seq = next_submission_seq_++;
                const uint64_t tl = next_timeline_val_.fetch_add(1, std::memory_order_relaxed);
                rs.state = StagingState::Preparing;
                rs.submission_seq = my_seq;
                rs.timeline_val = tl;
                rs.wait_in_progress = false;
                rs.pending_slots.clear();

                // Capture all Tier 0 slot + slab metadata under mu_ so nothing is read unlocked.
                const uint32_t first_slab = tier0_slots_[batch[0].slot_idx].slab_idx;
                const VkBufferRef first_slab_ref = tier0_slabs_[first_slab];
                std::vector<size_t> src_offs, dst_offs, sizes;
                struct SecondaryCopy {
                    VkBufferRef slab_ref;
                    size_t      stage_off;
                    size_t      dst_off;
                    size_t      bytes;
                };
                std::vector<SecondaryCopy> secondary_copies;

                for (uint32_t j = 0; j < count; ++j) {
                    Tier0Slot& ts = tier0_slots_[batch[j].slot_idx];
                    ts.inflight_ring_idx = ring_idx;
                    ts.inflight_seq = my_seq;
                    rs.pending_slots.push_back({layer, batch[j].slot_idx});
                    const size_t st_off = static_cast<size_t>(j) * slot_size_bytes_;
                    if (ts.slab_idx == first_slab) {
                        src_offs.push_back(st_off);
                        dst_offs.push_back(ts.offset_in_slab);
                        sizes.push_back(batch[j].src.byte_size);
                    } else {
                        secondary_copies.push_back(
                            {tier0_slabs_[ts.slab_idx], st_off, ts.offset_in_slab, batch[j].src.byte_size});
                    }
                }
                lk.unlock();

                bool all_loaded = true;
                for (uint32_t j = 0; j < count; ++j) {
                    size_t got = 0;
                    if (!load_source_bytes_unlocked(batch[j].key,
                                                    batch[j].src,
                                                    stage_ptr + static_cast<size_t>(j) * slot_size_bytes_,
                                                    slot_size_bytes_,
                                                    &got)) {
                        all_loaded = false;
                        break;
                    }
                }

                bool submitted = false;
                if (all_loaded) {
                    std::lock_guard<std::mutex> xlk(vk_transfer_mu_);
                    submitted = vk_->submit_async_copy_regions(
                        *xfer_ptr,
                        first_slab_ref,
                        src_offs.data(),
                        dst_offs.data(),
                        sizes.data(),
                        static_cast<uint32_t>(sizes.size()),
                        tl);
                    if (submitted) {
                        for (const auto& sc : secondary_copies) {
                            if (!vk_->upload_to_buffer(sc.slab_ref,
                                                       stage_ptr + sc.stage_off,
                                                       sc.bytes,
                                                       sc.dst_off)) {
                                // Ensure primary async copy also completes before surfacing error or leave primary OK.
                            }
                        }
                    }
                }

                lk.lock();
                auto& rs_now = staging_ring_[ring_idx];
                if (submitted && rs_now.submission_seq == my_seq && rs_now.state == StagingState::Preparing) {
                    rs_now.state = StagingState::Submitted;
                } else {
                    if (rs_now.submission_seq == my_seq && rs_now.state == StagingState::Preparing) {
                        rs_now.state = StagingState::Free;
                        rs_now.pending_slots.clear();
                    }
                    for (const auto& pc : batch) {
                        Tier0Slot& s = tier0_slots_[pc.slot_idx];
                        if (s.tier == ExpertResidencyTier::InFlightDma &&
                            s.inflight_ring_idx == ring_idx &&
                            s.inflight_seq == my_seq) {
                            release_tier0_slot_locked(pc.slot_idx);
                        }
                    }
                }
                staging_cv_.notify_all();
                return;
            }
        }
    }
#endif

    // Synchronous / CPU fallback upload path.
    lk.unlock();
    std::vector<uint8_t> tmp(slot_size_bytes_);
    for (const auto& pc : to_copy) {
        size_t got = 0;
        const bool loaded = load_source_bytes_unlocked(pc.key, pc.src, tmp.data(), slot_size_bytes_, &got);
        bool uploaded = false;
        {
            std::lock_guard<std::mutex> relock(mu_);
            auto it = key_to_tier0_.find(pc.key);
            if (it != key_to_tier0_.end() && it->second == pc.slot_idx) {
                Tier0Slot& s = tier0_slots_[pc.slot_idx];
                if (loaded && upload_tier0_slot_sync(s, tmp.data(), got)) {
                    s.tier = ExpertResidencyTier::Tier0Device;
                    s.seeded_pending_load = false;
                    s.inflight_ring_idx = UINT32_MAX;
                    s.aux_tag = pc.src.aux_tag;
                    refresh_mixed_bit_slab_gauge_locked();
                    telemetry_.dma_promotions.fetch_add(1, std::memory_order_relaxed);
                    uploaded = true;
                } else {
                    release_tier0_slot_locked(pc.slot_idx);
                    refresh_mixed_bit_slab_gauge_locked();
                }
            }
        }
        if (uploaded) {
            maybe_release_source_host_pages(pc.src);
        }
    }
}

uint32_t ExpertMemoryManager::prefetch_experts_speculative(uint32_t layer,
                                                           const uint32_t* expert_ids,
                                                           uint32_t k,
                                                           bool respect_admission) {
    if (!initialized_ || !expert_ids || k == 0 || tier0_slots_.empty() || is_layer_forced_cpu(layer)) {
        return 0u;
    }

    struct PendingCopy {
        ExpertKey         key;
        uint32_t          slot_idx;
        ExpertSliceSource src;
    };
    std::vector<PendingCopy> to_copy;

    std::unique_lock<std::mutex> lk(mu_);
    retire_completed_staging_locked();

    to_copy.reserve(k);
    for (uint32_t i = 0; i < k; ++i) {
        const ExpertKey key = ExpertKey::make(layer, expert_ids[i]);
        auto it = key_to_tier0_.find(key);
        if (it != key_to_tier0_.end()) {
            // Already resident or in-flight — no extra DMA and no profile distortion
            continue;
        }
        auto sit = sources_.find(key);
        if (sit == sources_.end()) continue;

        bool duplicate = false;
        for (const auto& pc : to_copy) {
            if (pc.key == key) { duplicate = true; break; }
        }
        if (duplicate) continue;

        const uint16_t cls = find_size_class_for_bytes_locked(sit->second.byte_size);
        if (cls == UINT16_MAX) continue;

        double init_freq = 1.0;
        const bool pool_full = is_class_full_locked(cls);
        if (pool_full && respect_admission) {
            // Thrash-proof Fate admission: once this Tier 0 size class is full, only allow speculative eviction
            // for decisively hotter experts (decayed heat >= admission_min_hits and shallow-weighted
            // score >= 2.0x the coldest unpinned victim in the same size class), capped at 2 evictions per call.
            if (to_copy.size() >= 2u) {
                break;
            }
            double cand_score = 1.0;
            if (cfg_.admission_min_hits > 1u) {
                auto mit = miss_tracker_.find(key);
                if (mit == miss_tracker_.end()) {
                    continue;
                }
                const double tau = std::max(1.0, cfg_.lfu_decay_tau);
                const uint64_t dt = (current_step_ >= mit->second.last_step)
                    ? (current_step_ - mit->second.last_step) : 0ULL;
                const double decayed = mit->second.count * std::exp2(-static_cast<double>(dt) / tau);
                if (decayed + 1.0 + 1e-9 < static_cast<double>(cfg_.admission_min_hits)) {
                    continue;
                }
                cand_score = decayed + 1.0;
            }
            const uint32_t candidate_victim = select_tier0_victim_locked(cls);
            if (candidate_victim == UINT32_MAX) continue;
            if (tier0_slots_[candidate_victim].occupied) {
                const double victim_score = compute_eviction_score(tier0_slots_[candidate_victim]);
                double cand_weighted = cand_score;
                if (cfg_.shallow_retention_bias > 0.0 && cfg_.total_layers > 1) {
                    const double depth_frac = std::clamp(
                        static_cast<double>(layer) / static_cast<double>(cfg_.total_layers - 1),
                        0.0, 1.0);
                    cand_weighted *= (1.0 + cfg_.shallow_retention_bias * (1.0 - depth_frac));
                }
                if (cand_weighted + 1e-9 < victim_score * 2.0) {
                    continue;
                }
            }
            init_freq = cand_score;
            miss_tracker_.erase(key);
        }

        const uint32_t slot_idx = allocate_or_evict_tier0_locked(key, init_freq, cls);
        if (slot_idx == UINT32_MAX) continue;

        tier0_slots_[slot_idx].tier = ExpertResidencyTier::InFlightDma;
        to_copy.push_back({key, slot_idx, sit->second});
    }

    if (to_copy.empty()) return 0u;

#if STRIX_HAS_VULKAN
    // On host-visible UMA slabs (slot.host_ptr != nullptr), a single direct memcpy avoids
    // double-copying through WC staging_ring_ and eliminates extra vkQueueSubmit/fence overhead.
    bool all_host_visible = true;
    for (const auto& pc : to_copy) {
        if (tier0_slots_[pc.slot_idx].host_ptr == nullptr) {
            all_host_visible = false;
            break;
        }
    }
    const bool use_async = (!all_host_visible && vk_ && vk_->device() != VK_NULL_HANDLE &&
                            cfg_.enable_async_prefetch != 0 && !staging_ring_.empty());
    if (use_async) {
        uint32_t ring_idx = UINT32_MAX;
        for (uint32_t r = 0; r < static_cast<uint32_t>(staging_ring_.size()); ++r) {
            if (staging_ring_[r].state == StagingState::Free && staging_ring_[r].waiters == 0) {
                ring_idx = r;
                break;
            }
        }
        if (ring_idx != UINT32_MAX) {
            StagingRingSlot& rs = staging_ring_[ring_idx];
            const size_t ring_cap = rs.xfer.capacity_bytes();
            const uint32_t max_in_ring = static_cast<uint32_t>(ring_cap / slot_size_bytes_);
            const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(to_copy.size()), max_in_ring);
            if (count > 0) {
                uint8_t* stage_ptr = static_cast<uint8_t*>(rs.xfer.mapped_ptr());
                TransferStagingBuffer* xfer_ptr = &rs.xfer;
                std::vector<PendingCopy> batch(to_copy.begin(), to_copy.begin() + count);
                for (size_t j = count; j < to_copy.size(); ++j) {
                    Tier0Slot& s = tier0_slots_[to_copy[j].slot_idx];
                    if (s.tier == ExpertResidencyTier::InFlightDma) {
                        release_tier0_slot_locked(to_copy[j].slot_idx);
                    }
                }

                const uint64_t my_seq = next_submission_seq_++;
                const uint64_t tl = next_timeline_val_.fetch_add(1, std::memory_order_relaxed);
                rs.state = StagingState::Preparing;
                rs.submission_seq = my_seq;
                rs.timeline_val = tl;
                rs.wait_in_progress = false;
                rs.pending_slots.clear();

                const uint32_t first_slab = tier0_slots_[batch[0].slot_idx].slab_idx;
                const VkBufferRef first_slab_ref = tier0_slabs_[first_slab];
                std::vector<size_t> src_offs, dst_offs, sizes;
                struct SecondaryCopy {
                    VkBufferRef slab_ref;
                    size_t      stage_off;
                    size_t      dst_off;
                    size_t      bytes;
                };
                std::vector<SecondaryCopy> secondary_copies;

                for (uint32_t j = 0; j < count; ++j) {
                    Tier0Slot& ts = tier0_slots_[batch[j].slot_idx];
                    ts.inflight_ring_idx = ring_idx;
                    ts.inflight_seq = my_seq;
                    rs.pending_slots.push_back({layer, batch[j].slot_idx});
                    const size_t st_off = static_cast<size_t>(j) * slot_size_bytes_;
                    if (ts.slab_idx == first_slab) {
                        src_offs.push_back(st_off);
                        dst_offs.push_back(ts.offset_in_slab);
                        sizes.push_back(batch[j].src.byte_size);
                    } else {
                        secondary_copies.push_back(
                            {tier0_slabs_[ts.slab_idx], st_off, ts.offset_in_slab, batch[j].src.byte_size});
                    }
                }
                lk.unlock();

                bool all_loaded = true;
                for (uint32_t j = 0; j < count; ++j) {
                    size_t got = 0;
                    if (!load_source_bytes_unlocked(batch[j].key,
                                                    batch[j].src,
                                                    stage_ptr + static_cast<size_t>(j) * slot_size_bytes_,
                                                    slot_size_bytes_,
                                                    &got)) {
                        all_loaded = false;
                        break;
                    }
                }

                bool submitted = false;
                if (all_loaded) {
                    std::lock_guard<std::mutex> xlk(vk_transfer_mu_);
                    submitted = vk_->submit_async_copy_regions(
                        *xfer_ptr,
                        first_slab_ref,
                        src_offs.data(),
                        dst_offs.data(),
                        sizes.data(),
                        static_cast<uint32_t>(sizes.size()),
                        tl);
                    if (submitted) {
                        for (const auto& sc : secondary_copies) {
                            (void)vk_->upload_to_buffer(sc.slab_ref,
                                                        stage_ptr + sc.stage_off,
                                                        sc.bytes,
                                                        sc.dst_off);
                        }
                    }
                }

                lk.lock();
                auto& rs_now = staging_ring_[ring_idx];
                if (submitted && rs_now.submission_seq == my_seq && rs_now.state == StagingState::Preparing) {
                    rs_now.state = StagingState::Submitted;
                    telemetry_.fate_prefetches_issued.fetch_add(count, std::memory_order_relaxed);
                    lk.unlock();
                    for (const auto& pc : batch) {
                        maybe_release_source_host_pages(pc.src);
                    }
                    staging_cv_.notify_all();
                    return count;
                }
                if (rs_now.submission_seq == my_seq && rs_now.state == StagingState::Preparing) {
                    rs_now.state = StagingState::Free;
                    rs_now.pending_slots.clear();
                }
                for (const auto& pc : batch) {
                    Tier0Slot& s = tier0_slots_[pc.slot_idx];
                    if (s.tier == ExpertResidencyTier::InFlightDma &&
                        s.inflight_ring_idx == ring_idx &&
                        s.inflight_seq == my_seq) {
                        key_to_tier0_.erase(s.key);
                        s.occupied = false;
                        s.key = {};
                        s.inflight_ring_idx = UINT32_MAX;
                        s.inflight_seq = 0;
                        s.tier = ExpertResidencyTier::Tier2Disk;
                    }
                }
                staging_cv_.notify_all();
                return 0u;
            }
        }
    }
#endif

    // Synchronous / UMA direct-memcpy fallback path
    lk.unlock();
    uint32_t scheduled = 0u;
    std::vector<uint8_t> tmp;
    for (const auto& pc : to_copy) {
        const uint8_t* ptr = (pc.src.part_count == 0u) ? pc.src.host_ptr : nullptr;
        size_t got = pc.src.byte_size;
        bool loaded = true;
        if (!ptr && pc.src.part_count == 0u) {
            tmp.resize(slot_size_bytes_);
            loaded = load_source_bytes_unlocked(pc.key, pc.src, tmp.data(), slot_size_bytes_, &got);
            ptr = tmp.data();
        }
        bool uploaded = false;
        {
            std::lock_guard<std::mutex> relock(mu_);
            auto it = key_to_tier0_.find(pc.key);
            if (it != key_to_tier0_.end() && it->second == pc.slot_idx) {
                Tier0Slot& s = tier0_slots_[pc.slot_idx];
                if (loaded && upload_tier0_source_sync(s, pc.src, ptr, got)) {
                    s.tier = ExpertResidencyTier::Tier0Device;
                    s.seeded_pending_load = false;
                    s.inflight_ring_idx = UINT32_MAX;
                    s.inflight_seq = 0;
                    s.aux_tag = pc.src.aux_tag;
                    refresh_mixed_bit_slab_gauge_locked();
                    telemetry_.dma_promotions.fetch_add(1, std::memory_order_relaxed);
                    telemetry_.fate_prefetches_issued.fetch_add(1, std::memory_order_relaxed);
                    ++scheduled;
                    uploaded = true;
                } else {
                    release_tier0_slot_locked(pc.slot_idx);
                    refresh_mixed_bit_slab_gauge_locked();
                }
            }
        }
        if (uploaded) {
            maybe_release_source_host_pages(pc.src);
        }
    }
    return scheduled;
}

void ExpertMemoryManager::record_fate_prediction_accuracy(uint32_t matched_count, uint32_t actual_count) noexcept {
    if (matched_count > 0u) {
        telemetry_.fate_router_hits.fetch_add(matched_count, std::memory_order_relaxed);
    }
    if (actual_count > 0u) {
        telemetry_.fate_router_evals.fetch_add(actual_count, std::memory_order_relaxed);
    }
}

void ExpertMemoryManager::record_fate_prefetch_hit(uint32_t count) noexcept {
    if (count > 0u) {
        telemetry_.fate_prefetch_hits.fetch_add(count, std::memory_order_relaxed);
    }
}

void ExpertMemoryManager::wait_and_resolve(uint32_t layer,
                                           const uint32_t* expert_ids,
                                           uint32_t k,
                                           uint32_t* out_resolved_slots,
                                           uint32_t* out_miss_indices,
                                           uint32_t* out_miss_count,
                                           uint64_t* out_slot_bdas) {
    if (out_miss_count) *out_miss_count = 0;
    if (!expert_ids || k == 0) return;

    const bool forced_cpu = is_layer_forced_cpu(layer);
    std::unique_lock<std::mutex> lk(mu_);
    ++current_step_;

    if (!forced_cpu) {
        retire_completed_staging_locked();

        // Wait ONLY for InFlightDma staging slots belonging to `layer`.
        for (uint32_t i = 0; i < k; ++i) {
            const ExpertKey key = ExpertKey::make(layer, expert_ids[i]);
            auto it = key_to_tier0_.find(key);
            if (it != key_to_tier0_.end()) {
                const Tier0Slot& s = tier0_slots_[it->second];
                if (s.tier == ExpertResidencyTier::InFlightDma && s.inflight_ring_idx != UINT32_MAX) {
                    const uint32_t ridx = s.inflight_ring_idx;
                    wait_staging_slot_locked(ridx, lk);
                }
            }
        }
    }

    uint32_t misses = 0;
    for (uint32_t i = 0; i < k; ++i) {
        const ExpertKey key = ExpertKey::make(layer, expert_ids[i]);
        if (!forced_cpu) {
            auto it = key_to_tier0_.find(key);
            if (it != key_to_tier0_.end()) {
                Tier0Slot& s = tier0_slots_[it->second];
                if (s.tier == ExpertResidencyTier::Tier0Device && !s.seeded_pending_load) {
                    ++s.pin_count;
                    s.freq += 1.0;
                    s.last_step = current_step_;
                    if (out_resolved_slots) out_resolved_slots[i] = it->second;
                    if (out_slot_bdas) out_slot_bdas[i] = s.bda;
                    telemetry_.tier0_hits.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
            }
        }

        if (out_resolved_slots) out_resolved_slots[i] = UINT32_MAX;
        if (out_slot_bdas) out_slot_bdas[i] = 0;
        if (out_miss_indices) out_miss_indices[misses] = i;
        ++misses;
        telemetry_.tier0_misses.fetch_add(1, std::memory_order_relaxed);

        if (key_to_tier1_.find(key) != key_to_tier1_.end()) {
            telemetry_.tier1_hits.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (out_miss_count) *out_miss_count = misses;
}

uint32_t ExpertMemoryManager::promote_to_tier0(ExpertKey key, uint64_t* out_bda) {
    if (out_bda) *out_bda = 0;
    if (!initialized_ || tier0_slots_.empty() || is_layer_forced_cpu(key.layer())) {
        return UINT32_MAX;
    }

    ExpertSliceSource src{};
    {
        std::unique_lock<std::mutex> lk(mu_);
        auto it0 = key_to_tier0_.find(key);
        if (it0 != key_to_tier0_.end()) {
            Tier0Slot& s = tier0_slots_[it0->second];
            if (s.tier == ExpertResidencyTier::InFlightDma && s.inflight_ring_idx != UINT32_MAX) {
                const uint32_t ridx = s.inflight_ring_idx;
                wait_staging_slot_locked(ridx, lk);
                it0 = key_to_tier0_.find(key);
            }
            if (it0 != key_to_tier0_.end()) {
                Tier0Slot& s2 = tier0_slots_[it0->second];
                if (s2.tier == ExpertResidencyTier::Tier0Device && !s2.seeded_pending_load) {
                    if (out_bda) *out_bda = s2.bda;
                    return it0->second;
                }
            }
        }
        auto sit = sources_.find(key);
        if (sit == sources_.end()) return UINT32_MAX;
        src = sit->second;
    }

    std::vector<uint8_t> tmp;
    const uint8_t* ptr = (src.part_count == 0u) ? src.host_ptr : nullptr;
    size_t sz = src.byte_size;
    if (!ptr && src.part_count == 0u) {
        // Check Tier 1 pinned host cache first (avoids redundant disk/shard read!)
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it1 = key_to_tier1_.find(key);
            if (it1 != key_to_tier1_.end() && tier1_slots_[it1->second].host_ptr != nullptr &&
                tier1_slots_[it1->second].byte_size == sz) {
                tmp.resize(sz);
                std::memcpy(tmp.data(), tier1_slots_[it1->second].host_ptr, sz);
                ptr = tmp.data();
                telemetry_.tier1_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!ptr) {
            tmp.resize(sz);
            if (!load_source_bytes_unlocked(key, src, tmp.data(), sz, &sz)) {
                return UINT32_MAX;
            }
            ptr = tmp.data();
        }
    }

    uint32_t final_slot = UINT32_MAX;
    bool did_upload = false;
    {
        std::unique_lock<std::mutex> lk(mu_);
        // Re-check if another thread promoted or started DMA for `key` while we loaded bytes.
        auto it_re = key_to_tier0_.find(key);
        if (it_re != key_to_tier0_.end()) {
            Tier0Slot& sr = tier0_slots_[it_re->second];
            if (sr.tier == ExpertResidencyTier::InFlightDma && sr.inflight_ring_idx != UINT32_MAX) {
                const uint32_t ridx = sr.inflight_ring_idx;
                wait_staging_slot_locked(ridx, lk);
                it_re = key_to_tier0_.find(key);
            }
            if (it_re != key_to_tier0_.end()) {
                Tier0Slot& sr2 = tier0_slots_[it_re->second];
                if (sr2.tier == ExpertResidencyTier::Tier0Device && !sr2.seeded_pending_load) {
                    if (out_bda) *out_bda = sr2.bda;
                    return it_re->second;
                }
            }
        }
        const uint16_t cls = find_size_class_for_bytes_locked(src.byte_size);
        if (cls == UINT16_MAX) {
            return UINT32_MAX;
        }
        const uint32_t slot_idx = allocate_or_evict_tier0_locked(key, 1.0, cls);
        if (slot_idx == UINT32_MAX) {
            return UINT32_MAX;
        }
        Tier0Slot& s = tier0_slots_[slot_idx];
        if (!upload_tier0_source_sync(s, src, ptr, sz)) {
            release_tier0_slot_locked(slot_idx);
            return UINT32_MAX;
        }
        s.tier = ExpertResidencyTier::Tier0Device;
        s.seeded_pending_load = false;
        s.inflight_ring_idx = UINT32_MAX;
        s.inflight_seq = 0;
        s.last_step = current_step_;
        s.aux_tag = src.aux_tag;
        refresh_mixed_bit_slab_gauge_locked();
        if (out_bda) *out_bda = s.bda;
        telemetry_.dma_promotions.fetch_add(1, std::memory_order_relaxed);
        final_slot = slot_idx;
        did_upload = true;
    }
    if (did_upload) {
        maybe_release_source_host_pages(src);
    }
    return final_slot;
}

uint32_t ExpertMemoryManager::admit_and_promote_to_tier0(ExpertKey key, uint64_t* out_bda, bool pin_on_success) {
    if (out_bda) *out_bda = 0;
    if (!initialized_ || tier0_slots_.empty() || is_layer_forced_cpu(key.layer())) {
        return UINT32_MAX;
    }

    ExpertSliceSource src{};
    double init_freq = 1.0;
    {
        std::unique_lock<std::mutex> lk(mu_);
        auto it0 = key_to_tier0_.find(key);
        if (it0 != key_to_tier0_.end()) {
            Tier0Slot& s = tier0_slots_[it0->second];
            if (s.tier == ExpertResidencyTier::InFlightDma && s.inflight_ring_idx != UINT32_MAX) {
                const uint32_t ridx = s.inflight_ring_idx;
                wait_staging_slot_locked(ridx, lk);
                it0 = key_to_tier0_.find(key);
            }
            if (it0 != key_to_tier0_.end()) {
                Tier0Slot& s2 = tier0_slots_[it0->second];
                if (s2.tier == ExpertResidencyTier::Tier0Device && !s2.seeded_pending_load) {
                    if (pin_on_success) ++s2.pin_count;
                    s2.freq += 1.0;
                    s2.last_step = current_step_;
                    if (out_bda) *out_bda = s2.bda;
                    return it0->second;
                }
            }
        }

        auto sit = sources_.find(key);
        if (sit == sources_.end()) return UINT32_MAX;

        // Strata N-hit admission filter: during cold fill (size class not yet full), admit immediately.
        // Once this Tier 0 size class is full, require `admission_min_hits` decayed misses before evicting a hot slab.
        const uint16_t cls = find_size_class_for_bytes_locked(sit->second.byte_size);
        if (cls == UINT16_MAX) return UINT32_MAX;
        const bool pool_full = is_class_full_locked(cls);
        if (pool_full && cfg_.admission_min_hits > 1u) {
            if (miss_tracker_.size() >= 65536u && miss_tracker_.find(key) == miss_tracker_.end()) {
                const double tau = std::max(1.0, cfg_.lfu_decay_tau);
                for (auto mit = miss_tracker_.begin(); mit != miss_tracker_.end(); ) {
                    const uint64_t dt = (current_step_ >= mit->second.last_step)
                        ? (current_step_ - mit->second.last_step) : 0ULL;
                    const double dec = mit->second.count * std::exp2(-static_cast<double>(dt) / tau);
                    if (dec < 0.25) {
                        mit = miss_tracker_.erase(mit);
                    } else {
                        ++mit;
                    }
                }
            }
            MissEntry& me = miss_tracker_[key];
            const double tau = std::max(1.0, cfg_.lfu_decay_tau);
            if (me.last_step > 0 && current_step_ >= me.last_step) {
                const uint64_t dt = current_step_ - me.last_step;
                me.count = me.count * std::exp2(-static_cast<double>(dt) / tau) + 1.0;
            } else {
                me.count += 1.0;
            }
            me.last_step = current_step_;
            if (me.count + 1e-9 < static_cast<double>(cfg_.admission_min_hits)) {
                return UINT32_MAX;
            }
            // W-TinyLFU / Strata frequency-gated eviction: never evict a resident slab whose
            // recency-decayed score is strictly higher than the candidate's decayed miss frequency!
            const uint32_t candidate_victim = select_tier0_victim_locked(cls);
            if (candidate_victim == UINT32_MAX) {
                return UINT32_MAX;
            }
            if (tier0_slots_[candidate_victim].occupied) {
                const double victim_score = compute_eviction_score(tier0_slots_[candidate_victim]);
                if (me.count + 1e-9 < victim_score) {
                    return UINT32_MAX;
                }
            }
            init_freq = me.count;
            miss_tracker_.erase(key);
        }
        src = sit->second;
    }

    std::vector<uint8_t> tmp;
    const uint8_t* ptr = (src.part_count == 0u) ? src.host_ptr : nullptr;
    size_t sz = src.byte_size;
    if (!ptr && src.part_count == 0u) {
        // Check Tier 1 pinned host cache first (avoids redundant disk/shard read!)
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it1 = key_to_tier1_.find(key);
            if (it1 != key_to_tier1_.end() && tier1_slots_[it1->second].host_ptr != nullptr &&
                tier1_slots_[it1->second].byte_size == sz) {
                tmp.resize(sz);
                std::memcpy(tmp.data(), tier1_slots_[it1->second].host_ptr, sz);
                ptr = tmp.data();
                telemetry_.tier1_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (!ptr) {
            tmp.resize(sz);
            if (!load_source_bytes_unlocked(key, src, tmp.data(), sz, &sz)) {
                return UINT32_MAX;
            }
            ptr = tmp.data();
        }
    }

    uint32_t final_slot = UINT32_MAX;
    bool did_upload = false;
    {
        std::unique_lock<std::mutex> lk(mu_);
        auto it_re = key_to_tier0_.find(key);
        if (it_re != key_to_tier0_.end()) {
            Tier0Slot& sr = tier0_slots_[it_re->second];
            if (sr.tier == ExpertResidencyTier::InFlightDma && sr.inflight_ring_idx != UINT32_MAX) {
                const uint32_t ridx = sr.inflight_ring_idx;
                wait_staging_slot_locked(ridx, lk);
                it_re = key_to_tier0_.find(key);
            }
            if (it_re != key_to_tier0_.end()) {
                Tier0Slot& sr2 = tier0_slots_[it_re->second];
                if (sr2.tier == ExpertResidencyTier::Tier0Device && !sr2.seeded_pending_load) {
                    if (pin_on_success) ++sr2.pin_count;
                    if (out_bda) *out_bda = sr2.bda;
                    return it_re->second;
                }
            }
        }
        const uint16_t cls = find_size_class_for_bytes_locked(src.byte_size);
        if (cls == UINT16_MAX) {
            return UINT32_MAX;
        }
        const uint32_t slot_idx = allocate_or_evict_tier0_locked(key, init_freq, cls);
        if (slot_idx == UINT32_MAX) {
            return UINT32_MAX;
        }
        Tier0Slot& s = tier0_slots_[slot_idx];
        if (!upload_tier0_source_sync(s, src, ptr, sz)) {
            release_tier0_slot_locked(slot_idx);
            return UINT32_MAX;
        }
        s.tier = ExpertResidencyTier::Tier0Device;
        s.seeded_pending_load = false;
        s.inflight_ring_idx = UINT32_MAX;
        s.inflight_seq = 0;
        s.last_step = current_step_;
        s.aux_tag = src.aux_tag;
        if (pin_on_success) {
            ++s.pin_count;
        }
        refresh_mixed_bit_slab_gauge_locked();
        if (out_bda) *out_bda = s.bda;
        telemetry_.dma_promotions.fetch_add(1, std::memory_order_relaxed);
        final_slot = slot_idx;
        did_upload = true;
    }
    if (did_upload) {
        maybe_release_source_host_pages(src);
    }
    return final_slot;
}

void ExpertMemoryManager::release_pins(uint32_t layer, const uint32_t* expert_ids, uint32_t k) {
    if (!initialized_ || !expert_ids || k == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0; i < k; ++i) {
        const ExpertKey key = ExpertKey::make(layer, expert_ids[i]);
        auto it = key_to_tier0_.find(key);
        if (it != key_to_tier0_.end()) {
            Tier0Slot& s = tier0_slots_[it->second];
            if (s.pin_count > 0) {
                --s.pin_count;
            }
        }
    }
}

bool ExpertMemoryManager::read_expert_bytes(ExpertKey key, void* out_ptr, size_t max_bytes, size_t* out_bytes) {
    if (!initialized_ || !out_ptr) return false;

    ExpertSliceSource src{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        // 1. UMA zero-copy Tier 0 host alias
        auto it0 = key_to_tier0_.find(key);
        if (it0 != key_to_tier0_.end()) {
            const Tier0Slot& s = tier0_slots_[it0->second];
            if (s.host_ptr != nullptr && !s.seeded_pending_load && s.tier == ExpertResidencyTier::Tier0Device) {
                auto sit = sources_.find(key);
                const size_t sz = (sit != sources_.end()) ? sit->second.byte_size : slot_size_bytes_;
                if (sz <= max_bytes) {
                    std::memcpy(out_ptr, s.host_ptr, sz);
                    if (out_bytes) *out_bytes = sz;
                    return true;
                }
            }
        }

        // 2. Tier 1 pinned host arena
        auto it1 = key_to_tier1_.find(key);
        if (it1 != key_to_tier1_.end() && tier1_slots_[it1->second].host_ptr != nullptr) {
            Tier1Entry& e = tier1_slots_[it1->second];
            if (e.byte_size <= max_bytes) {
                e.last_step = current_step_;
                e.freq += 1.0;
                std::memcpy(out_ptr, e.host_ptr, e.byte_size);
                if (out_bytes) *out_bytes = e.byte_size;
                telemetry_.tier1_hits.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }

        auto sit = sources_.find(key);
        if (sit == sources_.end()) return false;
        src = sit->second;
    }

    if (max_bytes < src.byte_size) return false;
    if (!load_source_bytes_unlocked(key, src, out_ptr, max_bytes, out_bytes)) {
        return false;
    }

    // Populate Tier 1 pinned host cache for future hits if Tier 1 capacity permits.
    if (!budgets_.uma_alias_active && !tier1_slots_.empty() && src.byte_size <= tier1_slot_size_bytes_) {
        std::lock_guard<std::mutex> lk(mu_);
        if (key_to_tier1_.find(key) == key_to_tier1_.end()) {
            uint32_t victim = UINT32_MAX;
            if (tier1_free_cursor_ < static_cast<uint32_t>(tier1_slots_.size())) {
                victim = tier1_free_cursor_++;
            } else {
                const uint32_t n = static_cast<uint32_t>(tier1_slots_.size());
                const uint32_t sample = std::min<uint32_t>(n, 64u);
                double best_sc = std::numeric_limits<double>::infinity();
                for (uint32_t k = 0; k < sample; ++k) {
                    const uint32_t i = (tier1_evict_cursor_ + k) % n;
                    const uint64_t dt = (current_step_ >= tier1_slots_[i].last_step)
                        ? (current_step_ - tier1_slots_[i].last_step) : 0ULL;
                    const double sc = tier1_slots_[i].freq * std::exp2(-static_cast<double>(dt) / std::max(1.0, cfg_.lfu_decay_tau));
                    if (sc < best_sc) {
                        best_sc = sc;
                        victim = i;
                    }
                }
                tier1_evict_cursor_ = (tier1_evict_cursor_ + sample) % n;
            }
            if (victim != UINT32_MAX && tier1_slots_[victim].host_ptr != nullptr) {
                Tier1Entry& e = tier1_slots_[victim];
                if (e.occupied) {
                    key_to_tier1_.erase(e.key);
                }
                e.key = key;
                e.byte_size = src.byte_size;
                e.last_step = current_step_;
                e.freq = 1.0;
                e.occupied = true;
                std::memcpy(e.host_ptr, out_ptr, src.byte_size);
                key_to_tier1_[key] = victim;
            }
        }
    }
    return true;
}

const uint8_t* ExpertMemoryManager::acquire_host_slice(ExpertKey key,
                                                         std::vector<uint8_t>& scratch,
                                                         size_t* out_bytes) {
    if (!initialized_) return nullptr;
    ExpertSliceSource src{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it1 = key_to_tier1_.find(key);
        if (it1 != key_to_tier1_.end() && tier1_slots_[it1->second].host_ptr != nullptr) {
            Tier1Entry& e = tier1_slots_[it1->second];
            e.last_step = current_step_;
            e.freq += 1.0;
            if (out_bytes) *out_bytes = e.byte_size;
            telemetry_.tier1_hits.fetch_add(1, std::memory_order_relaxed);
            return e.host_ptr;
        }
        auto sit = sources_.find(key);
        if (sit == sources_.end()) return nullptr;
        src = sit->second;
        if (src.host_ptr != nullptr) {
            if (out_bytes) *out_bytes = src.byte_size;
            return src.host_ptr;
        }
    }

    scratch.resize(src.byte_size);
    size_t got = 0;
    if (!read_expert_bytes(key, scratch.data(), scratch.size(), &got)) {
        return nullptr;
    }
    if (out_bytes) *out_bytes = got;
    return scratch.data();
}

uint64_t ExpertMemoryManager::acquire_tier1_gpu_bda(ExpertKey key) {
    // Require >= 256 Tier-1 slots so a single layer's unique cold misses (<=256 experts)
    // can never evict an in-flight Tier-1 slot before the layer's command buffer completes.
    if (!initialized_ || tier1_vk_slabs_.empty() || tier1_slots_.size() < 256u) {
        return 0ULL;
    }

    ExpertSliceSource src{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it1 = key_to_tier1_.find(key);
        if (it1 != key_to_tier1_.end()) {
            Tier1Entry& e = tier1_slots_[it1->second];
            e.last_step = current_step_;
            e.freq += 1.0;
            telemetry_.tier1_hits.fetch_add(1, std::memory_order_relaxed);
            return e.bda;
        }
        auto sit = sources_.find(key);
        if (sit == sources_.end() || sit->second.byte_size == 0 || sit->second.byte_size > tier1_slot_size_bytes_) {
            return 0ULL;
        }
        src = sit->second;
    }

    // Reserve a destination Tier-1 slot in O(1) (free cursor or bounded 64-sample LRU) and read
    // directly into its pinned host buffer outside mu_ (zero heap allocation / zero extra memcpy!).
    uint32_t t1_idx = UINT32_MAX;
    uint8_t* dst_ptr = nullptr;
    uint64_t dst_bda = 0ULL;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it_re = key_to_tier1_.find(key);
        if (it_re != key_to_tier1_.end()) {
            Tier1Entry& e = tier1_slots_[it_re->second];
            e.last_step = current_step_;
            e.freq += 1.0;
            return e.bda;
        }
        if (tier1_free_cursor_ < static_cast<uint32_t>(tier1_slots_.size())) {
            t1_idx = tier1_free_cursor_++;
        } else {
            const uint32_t n = static_cast<uint32_t>(tier1_slots_.size());
            const uint32_t sample = std::min<uint32_t>(n, 64u);
            uint64_t oldest = UINT64_MAX;
            for (uint32_t k = 0; k < sample; ++k) {
                const uint32_t i = (tier1_evict_cursor_ + k) % n;
                if (tier1_slots_[i].last_step < oldest) {
                    oldest = tier1_slots_[i].last_step;
                    t1_idx = i;
                }
            }
            tier1_evict_cursor_ = (tier1_evict_cursor_ + sample) % n;
        }
        if (t1_idx == UINT32_MAX || tier1_slots_[t1_idx].host_ptr == nullptr || tier1_slots_[t1_idx].bda == 0ULL) {
            return 0ULL;
        }
        Tier1Entry& dst_e = tier1_slots_[t1_idx];
        if (dst_e.occupied) {
            key_to_tier1_.erase(dst_e.key);
            dst_e.occupied = false;
        }
        dst_ptr = dst_e.host_ptr;
        dst_bda = dst_e.bda;
    }

    size_t got = 0;
    if (!load_source_bytes_unlocked(key, src, dst_ptr, tier1_slot_size_bytes_, &got) || got == 0 || got > tier1_slot_size_bytes_) {
        return 0ULL;
    }

    std::lock_guard<std::mutex> lk(mu_);
    Tier1Entry& dst_e = tier1_slots_[t1_idx];
    dst_e.key       = key;
    dst_e.byte_size = got;
    dst_e.last_step = current_step_;
    dst_e.freq      = 1.0;
    dst_e.occupied  = true;
    key_to_tier1_[key] = t1_idx;
    return dst_bda;
}

bool ExpertMemoryManager::build_gpu_direct_bda_table(uint32_t n_layers, uint32_t n_experts,
                                                     std::vector<uint64_t>& out_table,
                                                     uint32_t* out_tier0_count,
                                                     uint32_t* out_tier1_count) {
    out_table.clear();
    if (out_tier0_count) *out_tier0_count = 0u;
    if (out_tier1_count) *out_tier1_count = 0u;
    if (!initialized_ || !vk_ || n_layers == 0u || n_experts == 0u) return false;

    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    const uint64_t kHtq2Tag = static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2);

    // 1. Fill any remaining unseeded Tier-0 VRAM slots using highest-scored remaining experts
    //    (brings Tier-0 residency from 95% -> 100.0% of VRAM slab capacity!).
    std::vector<ExpertKey> fill_order;
    fill_order.reserve(total);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (profile_scores_.size() == total) {
            std::vector<size_t> idx(total);
            for (size_t i = 0; i < total; ++i) idx[i] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                return profile_scores_[a] > profile_scores_[b];
            });
            for (size_t i : idx) {
                const uint32_t l = static_cast<uint32_t>(i / n_experts);
                const uint32_t e = static_cast<uint32_t>(i % n_experts);
                const ExpertKey key = ExpertKey::make(l, e);
                if (key_to_tier0_.find(key) == key_to_tier0_.end() && sources_.find(key) != sources_.end()) {
                    fill_order.push_back(key);
                }
            }
        } else {
            for (uint32_t l = 0; l < n_layers; ++l) {
                for (uint32_t e = 0; e < n_experts; ++e) {
                    const ExpertKey key = ExpertKey::make(l, e);
                    if (key_to_tier0_.find(key) == key_to_tier0_.end() && sources_.find(key) != sources_.end()) {
                        fill_order.push_back(key);
                    }
                }
            }
        }
    }
    for (const ExpertKey key : fill_order) {
        bool class_has_room = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto sit = sources_.find(key);
            if (sit != sources_.end()) {
                const uint16_t cls = find_size_class_for_bytes_locked(sit->second.byte_size);
                if (cls != UINT16_MAX && !is_class_full_locked(cls)) {
                    class_has_room = true;
                }
            }
        }
        if (class_has_room) {
            uint64_t bda = 0ULL;
            (void)promote_to_tier0(key, &bda);
        }
    }

    // 2. Verify all non-Tier-0 experts fit inside our pinned Tier-1 Vulkan BDA slabs
    std::vector<ExpertKey> t1_needed;
    out_table.assign(total, 0ULL);
    uint32_t t0_cnt = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t l = 0; l < n_layers; ++l) {
            for (uint32_t e = 0; e < n_experts; ++e) {
                const ExpertKey key = ExpertKey::make(l, e);
                const size_t flat = static_cast<size_t>(l) * n_experts + e;
                auto it0 = key_to_tier0_.find(key);
                if (it0 != key_to_tier0_.end()) {
                    const Tier0Slot& s = tier0_slots_[it0->second];
                    if (s.tier == ExpertResidencyTier::Tier0Device && !s.seeded_pending_load && s.bda != 0ULL) {
                        out_table[flat] = s.bda | ((s.aux_tag == kHtq2Tag) ? 1ULL : 0ULL);
                        ++t0_cnt;
                        continue;
                    }
                }
                auto sit = sources_.find(key);
                if (sit == sources_.end() || sit->second.byte_size == 0 ||
                    sit->second.byte_size > tier1_slot_size_bytes_) {
                    out_table.clear();
                    return false;
                }
                t1_needed.push_back(key);
            }
        }
        if (!t1_needed.empty() && (t1_needed.size() > tier1_slots_.size() || tier1_vk_slabs_.empty())) {
            out_table.clear();
            return false;
        }
    }

    // 3. Preload every non-Tier-0 tail expert into pinned Tier-1 Vulkan BDA slabs once at startup
    uint32_t t1_cnt = 0u;
    for (const ExpertKey key : t1_needed) {
        const uint64_t bda = acquire_tier1_gpu_bda(key);
        if (bda == 0ULL) {
            out_table.clear();
            return false;
        }
        const uint64_t tag = get_expert_aux_tag(key);
        const size_t flat = static_cast<size_t>(key.layer()) * n_experts + key.expert();
        out_table[flat] = bda | ((tag == kHtq2Tag) ? 1ULL : 0ULL);
        ++t1_cnt;
    }

    if (out_tier0_count) *out_tier0_count = t0_cnt;
    if (out_tier1_count) *out_tier1_count = t1_cnt;
    if ((t0_cnt + t1_cnt) == total) {
        std::lock_guard<std::mutex> lk(mu_);
        direct_ema_hits_.assign(total, 0.0f);
        for (size_t flat = 0; flat < total; ++flat) {
            const uint32_t l = static_cast<uint32_t>(flat / n_experts);
            const uint32_t e = static_cast<uint32_t>(flat % n_experts);
            const ExpertKey key = ExpertKey::make(l, e);
            // Give pre-seeded Tier-0 experts a gentle initial heat prior so transient noise does not thrash them
            direct_ema_hits_[flat] = (key_to_tier0_.find(key) != key_to_tier0_.end()) ? 4.0f : 0.0f;
        }
        return true;
    }
    return false;
}

uint32_t ExpertMemoryManager::hotswap_gpu_direct_experts(uint32_t n_layers, uint32_t n_experts,
                                                         uint32_t* hit_counts_host,
                                                         uint64_t* bda_table_host,
                                                         uint32_t max_swaps) {
    if (!initialized_ || !vk_ || !hit_counts_host || !bda_table_host ||
        n_layers == 0u || n_experts == 0u || max_swaps == 0u) {
        return 0u;
    }
    const size_t total = static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    const uint64_t kHtq2Tag = static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2);

    struct SwapCand {
        ExpertKey key;
        size_t    flat;
        uint32_t  slot_idx;
        float     ema;
    };
    std::vector<SwapCand> hot_t1;
    std::vector<SwapCand> cold_t0;
    uint64_t total_delta = 0ULL;

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (direct_ema_hits_.size() != total) {
            direct_ema_hits_.assign(total, 0.0f);
        }
        for (size_t flat = 0; flat < total; ++flat) {
            const uint32_t delta = hit_counts_host[flat];
            hit_counts_host[flat] = 0u;
            total_delta += delta;
            direct_ema_hits_[flat] = direct_ema_hits_[flat] * 0.85f + static_cast<float>(delta);
        }
        if (total_delta == 0ULL) {
            return 0u;
        }
        hot_t1.reserve(512);
        cold_t0.reserve(512);
        for (size_t flat = 0; flat < total; ++flat) {
            const uint32_t l = static_cast<uint32_t>(flat / n_experts);
            const uint32_t e = static_cast<uint32_t>(flat % n_experts);
            const ExpertKey key = ExpertKey::make(l, e);
            const float ema = direct_ema_hits_[flat];

            auto it0 = key_to_tier0_.find(key);
            if (it0 != key_to_tier0_.end()) {
                const Tier0Slot& s = tier0_slots_[it0->second];
                // Strictly swap ONLY cold HTQ2 slabs (size class 0, identical byte size) — NEVER evict hot Q4/5/6K!
                if (s.occupied && s.tier == ExpertResidencyTier::Tier0Device &&
                    !s.seeded_pending_load && s.aux_tag == kHtq2Tag && s.pin_count == 0u && s.bda != 0ULL) {
                    cold_t0.push_back({key, flat, it0->second, ema});
                }
                continue;
            }
            if (ema < 6.0f) continue;
            auto it1 = key_to_tier1_.find(key);
            if (it1 != key_to_tier1_.end()) {
                const Tier1Entry& e1 = tier1_slots_[it1->second];
                auto sit = sources_.find(key);
                if (e1.occupied && e1.host_ptr != nullptr && e1.bda != 0ULL &&
                    sit != sources_.end() && sit->second.aux_tag == kHtq2Tag) {
                    hot_t1.push_back({key, flat, it1->second, ema});
                }
            }
        }
    }

    if (hot_t1.empty() || cold_t0.empty()) return 0u;
    const size_t k = std::min<size_t>({max_swaps, hot_t1.size(), cold_t0.size()});
    std::partial_sort(hot_t1.begin(), hot_t1.begin() + static_cast<ptrdiff_t>(k), hot_t1.end(),
                      [](const SwapCand& a, const SwapCand& b) { return a.ema > b.ema; });
    std::partial_sort(cold_t0.begin(), cold_t0.begin() + static_cast<ptrdiff_t>(k), cold_t0.end(),
                      [](const SwapCand& a, const SwapCand& b) { return a.ema < b.ema; });

    std::vector<uint8_t> cold_tmp(tier1_slot_size_bytes_);
    uint32_t swapped = 0u;
    for (size_t i = 0; i < k; ++i) {
        const SwapCand& h = hot_t1[i];
        const SwapCand& c = cold_t0[i];
        if (h.ema <= std::max(c.ema * 1.5f, 6.0f)) break;

        Tier0Slot t0_copy{};
        ExpertSliceSource cold_src{};
        uint8_t* t1_ptr = nullptr;
        uint64_t t1_bda = 0ULL;
        size_t   hot_bytes = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it0 = key_to_tier0_.find(c.key);
            auto it1 = key_to_tier1_.find(h.key);
            auto sc  = sources_.find(c.key);
            if (it0 == key_to_tier0_.end() || it1 == key_to_tier1_.end() || sc == sources_.end()) continue;
            const Tier0Slot& s0 = tier0_slots_[it0->second];
            const Tier1Entry& s1 = tier1_slots_[it1->second];
            if (!s0.occupied || !s1.occupied || !s1.host_ptr || s1.byte_size == 0 ||
                s1.byte_size > s0.slot_capacity_bytes || sc->second.byte_size > tier1_slot_size_bytes_) {
                continue;
            }
            t0_copy   = s0;
            cold_src  = sc->second;
            t1_ptr    = s1.host_ptr;
            t1_bda    = s1.bda;
            hot_bytes = s1.byte_size;
        }

        // 1. Read evicted cold Tier-0 expert FIRST into staging buffer (fail-closed before modifying VRAM/Tier-1!)
        size_t cold_bytes = 0u;
        if (!load_source_bytes_unlocked(c.key, cold_src, cold_tmp.data(), cold_tmp.size(), &cold_bytes) || cold_bytes == 0u) {
            continue;
        }
        // 2. DMA hot Tier-1 expert from pinned t1_ptr -> Tier-0 VRAM slot
        if (!upload_tier0_slot_sync(t0_copy, t1_ptr, hot_bytes)) {
            continue;
        }
        // 3. Infallible copy of evicted cold expert into the freed pinned t1_ptr (0-alloc reuse!)
        std::memcpy(t1_ptr, cold_tmp.data(), cold_bytes);

        // 3. Commit slot map & 2-entry GPU BDA table swap atomically
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it0 = key_to_tier0_.find(c.key);
            auto it1 = key_to_tier1_.find(h.key);
            if (it0 == key_to_tier0_.end() || it1 == key_to_tier1_.end()) continue;
            const uint32_t t0_idx = it0->second;
            const uint32_t t1_idx = it1->second;
            key_to_tier0_.erase(it0);
            key_to_tier1_.erase(it1);
            tier0_slots_[t0_idx].key      = h.key;
            tier0_slots_[t0_idx].aux_tag  = kHtq2Tag;
            tier1_slots_[t1_idx].key      = c.key;
            tier1_slots_[t1_idx].byte_size = cold_bytes;
            key_to_tier0_[h.key]          = t0_idx;
            key_to_tier1_[c.key]          = t1_idx;
            bda_table_host[h.flat]        = t0_copy.bda | 1ULL;
            bda_table_host[c.flat]        = t1_bda | 1ULL;
            ++telemetry_.dma_promotions;
            ++telemetry_.evictions;
            ++swapped;
        }
    }
    return swapped;
}

bool ExpertMemoryManager::is_layer_forced_cpu(uint32_t layer) const noexcept {
    if (cfg_.moe_cpu_layers <= 0 || cfg_.total_layers <= 0) return false;
    const int32_t first_cpu = std::max<int32_t>(0, cfg_.total_layers - cfg_.moe_cpu_layers);
    return layer >= static_cast<uint32_t>(first_cpu);
}

bool ExpertMemoryManager::invoke_cpu_fallback(const MoeCpuFallbackRequest& req) {
    if (!cfg_.cpu_fallback) return false;
    telemetry_.cpu_split_events.fetch_add(1, std::memory_order_relaxed);
    cfg_.cpu_fallback(req);
    return true;
}

void ExpertMemoryManager::record_cpu_split() noexcept {
    telemetry_.cpu_split_events.fetch_add(1, std::memory_order_relaxed);
}

ExpertResidencyTier ExpertMemoryManager::query_tier(ExpertKey key) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it0 = key_to_tier0_.find(key);
    if (it0 != key_to_tier0_.end()) {
        const Tier0Slot& s = tier0_slots_[it0->second];
        if (!s.seeded_pending_load) {
            return s.tier;
        }
    }
    if (key_to_tier1_.find(key) != key_to_tier1_.end()) {
        return ExpertResidencyTier::Tier1PinnedHost;
    }
    auto sit = sources_.find(key);
    if (sit != sources_.end() && sit->second.host_ptr != nullptr) {
        return ExpertResidencyTier::Tier1PinnedHost;
    }
    return ExpertResidencyTier::Tier2Disk;
}

uint64_t ExpertMemoryManager::get_expert_aux_tag(ExpertKey key) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = sources_.find(key);
    return (sit != sources_.end()) ? sit->second.aux_tag : 0ULL;
}

uint64_t ExpertMemoryManager::slot_aux_tag(uint32_t slot_idx) const noexcept {
    if (slot_idx >= tier0_slots_.size()) return 0ULL;
    return tier0_slots_[slot_idx].aux_tag;
}

uint64_t ExpertMemoryManager::slot_bda(uint32_t slot_idx) const noexcept {
    if (slot_idx >= tier0_slots_.size()) return 0;
    return tier0_slots_[slot_idx].bda;
}

void* ExpertMemoryManager::slot_host_ptr(uint32_t slot_idx) const noexcept {
    if (slot_idx >= tier0_slots_.size()) return nullptr;
    return tier0_slots_[slot_idx].host_ptr;
}

uint16_t ExpertMemoryManager::size_class_count() const noexcept {
    return static_cast<uint16_t>(tier0_classes_.size());
}

ExpertSizeClassInfo ExpertMemoryManager::size_class_info(uint16_t class_idx) const {
    std::lock_guard<std::mutex> lk(mu_);
    ExpertSizeClassInfo out{};
    if (class_idx < tier0_classes_.size()) {
        out.slot_size_bytes = tier0_classes_[class_idx].slot_size_bytes;
        out.slot_begin      = tier0_classes_[class_idx].slot_begin;
        out.slot_end        = tier0_classes_[class_idx].slot_end;
        out.resident_count  = tier0_classes_[class_idx].resident_count;
    }
    return out;
}

ExpertMemoryTelemetry ExpertMemoryManager::telemetry() const noexcept {
    ExpertMemoryTelemetry t{};
    t.tier0_hits          = telemetry_.tier0_hits.load(std::memory_order_relaxed);
    t.tier0_misses        = telemetry_.tier0_misses.load(std::memory_order_relaxed);
    t.tier1_hits          = telemetry_.tier1_hits.load(std::memory_order_relaxed);
    t.tier2_reads         = telemetry_.tier2_reads.load(std::memory_order_relaxed);
    t.cpu_split_events    = telemetry_.cpu_split_events.load(std::memory_order_relaxed);
    t.evictions           = telemetry_.evictions.load(std::memory_order_relaxed);
    t.dma_promotions      = telemetry_.dma_promotions.load(std::memory_order_relaxed);
    t.profile_seeded         = telemetry_.profile_seeded.load(std::memory_order_relaxed);
    t.host_bytes_released    = telemetry_.host_bytes_released.load(std::memory_order_relaxed);
    t.fate_prefetches_issued = telemetry_.fate_prefetches_issued.load(std::memory_order_relaxed);
    t.fate_prefetch_hits     = telemetry_.fate_prefetch_hits.load(std::memory_order_relaxed);
    t.fate_router_evals       = telemetry_.fate_router_evals.load(std::memory_order_relaxed);
    t.fate_router_hits        = telemetry_.fate_router_hits.load(std::memory_order_relaxed);
    t.mixed_bit_htq2_slabs    = telemetry_.mixed_bit_htq2_slabs.load(std::memory_order_relaxed);
    t.strixe2_cold_registered = telemetry_.strixe2_cold_registered.load(std::memory_order_relaxed);
    const ColdMoePoolStats cm = cold_moe_stats();
    t.cold_moe_hits           = cm.cold_moe_hits;
    t.cold_moe_misses         = cm.cold_moe_misses;
    t.cold_moe_nvme_mb_s      = cm.cold_moe_nvme_mb_s;
    t.auto_gate_enabled       = cm.auto_gate_enabled;
    return t;
}

void ExpertMemoryManager::attach_horizon_pool(horizon::HorizonNvmePagePool* external_pool,
                                              const horizon::StorageProbeResult* probe_result) {
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        owned_horizon_pool_.reset();
        horizon_pool_ = external_pool;
        horizon_cold_meta_.clear();
        horizon_disk_bytes_.store(0ULL, std::memory_order_relaxed);
        horizon_disk_ns_.store(0ULL, std::memory_order_relaxed);
        if (probe_result) {
            horizon_probe_result_ = *probe_result;
        } else {
            horizon_probe_result_ = {};
        }
    }
    if (!external_pool) return;

    // Back-register any already-registered Tier 2 shard slices into the attached HorizonNvmePagePool.
    std::vector<std::pair<ExpertKey, ExpertSliceSource>> shard_sources;
    {
        std::lock_guard<std::mutex> lk(mu_);
        shard_sources.reserve(sources_.size());
        for (const auto& kv : sources_) {
            if (kv.second.shard_id >= 0 && kv.second.host_ptr == nullptr && kv.second.part_count == 0u) {
                shard_sources.push_back(kv);
            }
        }
    }
    for (const auto& [k, src] : shard_sources) {
        std::shared_ptr<ShardHandle> sh;
        {
            std::lock_guard<std::mutex> slk(shard_mu_);
            if (static_cast<size_t>(src.shard_id) < shards_.size()) {
                sh = shards_[static_cast<size_t>(src.shard_id)];
            }
        }
        if (sh) {
            register_horizon_cold_slice_unlocked(k, sh->path, src.abs_offset, src.byte_size, sh->file_size);
        }
    }
}

horizon::HorizonNvmePagePool* ExpertMemoryManager::horizon_pool() const noexcept {
    std::lock_guard<std::mutex> hlk(horizon_mu_);
    return horizon_pool_;
}

bool ExpertMemoryManager::horizon_cold_moe_active() const noexcept {
    std::lock_guard<std::mutex> hlk(horizon_mu_);
    return horizon_pool_ != nullptr && horizon_pool_->paging_enabled();
}

horizon::StorageProbeResult ExpertMemoryManager::probe_horizon_storage(const std::string& dir,
                                                                       const horizon::StorageProbeConfig& probe_cfg) {
    horizon::HorizonNvmePagePool* pool = nullptr;
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
    }
    if (!pool) {
        horizon::StorageProbeResult empty{};
        empty.reason = "No HorizonNvmePagePool attached";
        return empty;
    }
    const std::string target_dir = !dir.empty() ? dir : cfg_.horizon_cold_dir;
    horizon::StorageProbeResult res = pool->probe_and_gate(target_dir, probe_cfg);
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        horizon_probe_result_ = res;
    }
    return res;
}

bool ExpertMemoryManager::spill_cold_expert_slab(ExpertKey key,
                                                 const void* data,
                                                 size_t byte_size,
                                                 uint64_t aux_tag,
                                                 std::string* err) {
    if (!initialized_) {
        if (err) *err = "ExpertMemoryManager is not initialized";
        return false;
    }
    if (!data || byte_size == 0u) {
        if (err) *err = "Null or empty cold expert slab buffer";
        return false;
    }
    if (byte_size > slot_size_bytes_) {
        if (err) *err = "Cold expert slab byte_size exceeds configured slot_size_bytes";
        return false;
    }
    if (cfg_.horizon_cold_dir.empty()) {
        if (err) *err = "horizon_cold_dir is empty; configure ExpertMemoryConfig::horizon_cold_dir before spilling";
        return false;
    }

    horizon::HorizonNvmePagePool* pool = nullptr;
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
    }
    if (!pool) {
        if (err) *err = "No HorizonNvmePagePool attached or enabled";
        return false;
    }
    if (!pool->paging_enabled()) {
        if (err) *err = "HorizonNvmePagePool cold MoE streaming is disabled by storage throughput auto-gate";
        return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg_.horizon_cold_dir, ec);
    if (ec) {
        if (err) *err = "Failed creating horizon_cold_dir: " + cfg_.horizon_cold_dir;
        return false;
    }

    const size_t padded_bytes = align_up_size(byte_size, kSectorAlignBytes);
    horizon::AlignedBuffer aligned_buf(padded_bytes, kSectorAlignBytes);
    if (aligned_buf.empty()) {
        if (err) *err = "Failed allocating 4 KiB-aligned spill buffer";
        return false;
    }
    std::memcpy(aligned_buf.data(), data, byte_size);
    if (padded_bytes > byte_size) {
        std::memset(aligned_buf.data() + byte_size, 0, padded_bytes - byte_size);
    }

    char fname[64];
    std::snprintf(fname, sizeof(fname), "moe_l%04u_e%05u.hmoe", key.layer(), key.expert());
    const std::string slab_path = (std::filesystem::path(cfg_.horizon_cold_dir) / fname).string();
    if (!horizon::Glckv2PageStore::write_file_aligned(slab_path, aligned_buf.data(), padded_bytes, cfg_.horizon_use_direct_io, err)) {
        return false;
    }

    register_horizon_cold_slice_unlocked(key, slab_path, 0ULL, byte_size, padded_bytes);

    ExpertSliceSource src{};
    src.byte_size       = byte_size;
    src.aux_tag         = aux_tag;
    src.is_horizon_cold = true;
    return register_expert_slice(key, src, err);
}

bool ExpertMemoryManager::prefetch_cold_experts_lookahead(uint32_t next_layer,
                                                          const uint32_t* expert_ids,
                                                          uint32_t k) {
    if (!initialized_ || !expert_ids || k == 0u) return false;
    horizon::HorizonNvmePagePool* pool = nullptr;
    std::vector<horizon::ColdPageRequest> reqs;
    reqs.reserve(k);
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
        if (!pool || !pool->paging_enabled()) return false;
        for (uint32_t i = 0u; i < k; ++i) {
            const ExpertKey ek = ExpertKey::make(next_layer, expert_ids[i]);
            if (horizon_cold_meta_.find(ek) != horizon_cold_meta_.end()) {
                horizon::ColdPageRequest r{};
                r.key = horizon::ColdPageKey{horizon::kColdDomainMoeExpert, next_layer, expert_ids[i]};
                reqs.push_back(std::move(r));
            }
        }
    }
    if (reqs.empty()) return false;
    return pool->submit_prefetch(next_layer & 1u, std::move(reqs));
}

size_t ExpertMemoryManager::wait_cold_experts_lookahead(uint32_t layer) {
    horizon::HorizonNvmePagePool* pool = nullptr;
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
    }
    if (!pool) return 0u;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<horizon::CachedColdPage> loaded = pool->wait_prefetch(layer & 1u);
    const auto t1 = std::chrono::steady_clock::now();
    size_t ok_count = 0u;
    uint64_t disk_bytes = 0ULL;
    for (const auto& p : loaded) {
        if (p.status == horizon::Glckv2Status::Ok && p.buffer) {
            ++ok_count;
            if (!p.from_ram_cache) {
                disk_bytes += static_cast<uint64_t>(p.buffer->size());
            }
        }
    }
    if (disk_bytes > 0ULL) {
        const uint64_t dt_ns = static_cast<uint64_t>(
            std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
        horizon_disk_bytes_.fetch_add(disk_bytes, std::memory_order_relaxed);
        horizon_disk_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
    }
    return ok_count;
}

void ExpertMemoryManager::clear_horizon_ram_cache() {
    horizon::HorizonNvmePagePool* pool = nullptr;
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
    }
    if (pool) {
        pool->clear_ram_cache();
    }
    // Also evict any Tier 1 cached copies of Horizon-backed cold experts so cold-reload benchmarks hit NVMe cleanly.
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : tier1_slots_) {
        if (!e.occupied) continue;
        auto sit = sources_.find(e.key);
        if (sit != sources_.end() && (sit->second.is_horizon_cold || sit->second.shard_id >= 0)) {
            key_to_tier1_.erase(e.key);
            e.occupied = false;
            e.key = {};
            e.byte_size = 0u;
        }
    }
}

ColdMoePoolStats ExpertMemoryManager::cold_moe_stats() const noexcept {
    ColdMoePoolStats out{};
    horizon::HorizonNvmePagePool* pool = nullptr;
    double probe_mb_s = 0.0;
    {
        std::lock_guard<std::mutex> hlk(horizon_mu_);
        pool = horizon_pool_;
        probe_mb_s = horizon_probe_result_.seq_read_mb_s;
    }
    if (!pool) return out;
    const horizon::HorizonPoolStats ps = pool->stats();
    out.cold_moe_hits             = ps.cache_hits;
    out.cold_moe_misses           = ps.cache_misses;
    out.auto_gate_enabled         = ps.paging_enabled;
    out.cold_moe_bytes_read       = ps.disk_bytes_read;
    out.cold_moe_evictions        = ps.cache_evictions;
    out.cold_moe_prefetch_batches = ps.prefetch_batches;
    const uint64_t dbytes = horizon_disk_bytes_.load(std::memory_order_relaxed);
    const uint64_t dns    = horizon_disk_ns_.load(std::memory_order_relaxed);
    if (dbytes > 0ULL && dns > 0ULL) {
        const double sec = static_cast<double>(dns) * 1e-9;
        out.cold_moe_nvme_mb_s = (static_cast<double>(dbytes) / (1024.0 * 1024.0)) / sec;
    } else {
        out.cold_moe_nvme_mb_s = probe_mb_s;
    }
    return out;
}

void ExpertMemoryManager::reset_telemetry() noexcept {
    telemetry_.tier0_hits.store(0, std::memory_order_relaxed);
    telemetry_.tier0_misses.store(0, std::memory_order_relaxed);
    telemetry_.tier1_hits.store(0, std::memory_order_relaxed);
    telemetry_.tier2_reads.store(0, std::memory_order_relaxed);
    telemetry_.cpu_split_events.store(0, std::memory_order_relaxed);
    telemetry_.evictions.store(0, std::memory_order_relaxed);
    telemetry_.dma_promotions.store(0, std::memory_order_relaxed);
    telemetry_.profile_seeded.store(0, std::memory_order_relaxed);
    telemetry_.host_bytes_released.store(0, std::memory_order_relaxed);
    telemetry_.fate_prefetches_issued.store(0, std::memory_order_relaxed);
    telemetry_.fate_prefetch_hits.store(0, std::memory_order_relaxed);
    telemetry_.fate_router_evals.store(0, std::memory_order_relaxed);
    telemetry_.fate_router_hits.store(0, std::memory_order_relaxed);
}

bool ExpertMemoryManager::save_profile(const std::string& path, std::string* err) const {
    if (!initialized_) {
        if (err) *err = "ExpertMemoryManager is not initialized";
        return false;
    }
    GmoeProfile prof;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (profile_scores_.empty() || cfg_.total_layers <= 0 || cfg_.experts_per_layer <= 0) {
            if (err) *err = "No expert routing profile dimensions configured";
            return false;
        }
        prof.num_layers        = cfg_.total_layers;
        prof.num_experts       = cfg_.experts_per_layer;
        prof.decay_factor      = profile_decay_;
        prof.step_count        = profile_step_count_;
        prof.scores            = profile_scores_;
        prof.total_activations = profile_activations_;
    }
    return save_gmoe_profile(path, prof, err);
}

} // namespace strix
