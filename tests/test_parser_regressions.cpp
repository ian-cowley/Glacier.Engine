#include "strix/gguf.h"
#include "strix/nemochonk_moe.h"
#include "strix/vk_runtime.h"

#if !STRIX_HAS_VULKAN
static constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_OTHER        = 0u;
static constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2u;
static constexpr uint32_t VK_PHYSICAL_DEVICE_TYPE_CPU          = 4u;
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

template <typename T>
void append_pod(std::vector<uint8_t>& out, const T& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

void append_str(std::vector<uint8_t>& out, const std::string& s) {
    const uint64_t n = static_cast<uint64_t>(s.size());
    append_pod(out, n);
    out.insert(out.end(), s.begin(), s.end());
}

std::vector<uint8_t> make_strixm5_header(uint64_t data_offset,
                                         uint32_t layer_id = 5u,
                                         uint32_t version = 1u,
                                         float routed_scale = strix::nemochonk::kMistral5RoutedScale,
                                         float relu_clamp = strix::nemochonk::kMistral5ReluClamp) {
    using namespace strix::nemochonk;
    std::vector<uint8_t> buf(kMistral5HeaderBytes, 0u);
    StrixMistral5LayerHeader hdr{};
    std::memcpy(hdr.magic, "STRIXM5\0", 8);
    hdr.version = version;
    hdr.layer_id = layer_id;
    hdr.latent_dim = kMistral5LatentDim;
    hdr.expert_inter_dim = kMistral5ExpertInterDim;
    hdr.n_experts = kMistral5NumExperts;
    hdr.top_k = kMistral5TopK;
    hdr.up_bits = 3u;
    hdr.down_bits = 2u;
    hdr.expert_stride_bytes = kMistral5ExpertStrideBytes;
    hdr.routed_scale = routed_scale;
    hdr.relu_clamp = relu_clamp;
    hdr.data_offset = data_offset;
    hdr.flags = kMistral5FlagHasUpInvS;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    return buf;
}

void write_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void test_strixm5_regressions(const fs::path& tmp_dir) {
    using namespace strix::nemochonk;
    char err[256] = {};
    StrixMistral5LayerHeader hdr{};

    // Truncated buffers
    EXPECT_TRUE(validate_layer_buffer(nullptr, 0, &hdr, err, sizeof(err)) < 0, "null STRIXM5 rejected");
    std::vector<uint8_t> short_buf(100, 0u);
    EXPECT_TRUE(validate_layer_buffer(short_buf.data(), short_buf.size(), &hdr, err, sizeof(err)) == -4,
                "short STRIXM5 header rejected");

    // data_offset uint64_t wraparound cases
    const uint64_t wrap_offsets[] = {
        std::numeric_limits<uint64_t>::max(),
        std::numeric_limits<uint64_t>::max() - 15u,
        std::numeric_limits<uint64_t>::max() - 4095u,
        std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(kMistral5ExpertStrideBytes),
        kMistral5HeaderBytes + 1u, // unaligned
        0u,                        // below min header offset
        3120u,                     // below sizeof(hdr) + 768*4
    };
    for (uint64_t off : wrap_offsets) {
        auto buf = make_strixm5_header(off);
        const int rc = validate_layer_buffer(buf.data(), buf.size(), &hdr, err, sizeof(err));
        EXPECT_TRUE(rc == -7, "STRIXM5 wraparound/misaligned/small data_offset rejected with -7");
    }

    // Bad magic / version
    {
        auto buf = make_strixm5_header(kMistral5HeaderBytes);
        buf[0] = 'X';
        EXPECT_TRUE(validate_layer_buffer(buf.data(), buf.size(), &hdr, err, sizeof(err)) == -5,
                    "bad STRIXM5 magic rejected");
        auto bad_ver = make_strixm5_header(kMistral5HeaderBytes, 5u, 99u);
        EXPECT_TRUE(validate_layer_buffer(bad_ver.data(), bad_ver.size(), &hdr, err, sizeof(err)) == -5,
                    "bad STRIXM5 version rejected");
    }

    // Invalid float / layer_id guards
    {
        auto bad_clamp = make_strixm5_header(kMistral5HeaderBytes, 5u, 1u, kMistral5RoutedScale, 0.0f);
        EXPECT_TRUE(validate_layer_buffer(bad_clamp.data(), bad_clamp.size(), &hdr, err, sizeof(err)) == -6,
                    "zero relu_clamp rejected");
        auto bad_scale = make_strixm5_header(kMistral5HeaderBytes, 5u, 1u,
                                             std::numeric_limits<float>::quiet_NaN(), kMistral5ReluClamp);
        EXPECT_TRUE(validate_layer_buffer(bad_scale.data(), bad_scale.size(), &hdr, err, sizeof(err)) == -6,
                    "NaN routed_scale rejected");
        auto bad_lid = make_strixm5_header(kMistral5HeaderBytes,
                                           static_cast<uint32_t>(std::numeric_limits<int>::max()) + 1u);
        EXPECT_TRUE(validate_layer_buffer(bad_lid.data(), bad_lid.size(), &hdr, err, sizeof(err)) == -6,
                    "layer_id > INT32_MAX rejected");
    }

    // Valid header size check without payload still fails -7 (truncated payload)
    {
        auto hdr_only = make_strixm5_header(kMistral5HeaderBytes);
        EXPECT_TRUE(validate_layer_buffer(hdr_only.data(), hdr_only.size(), &hdr, err, sizeof(err)) == -7,
                    "header-only STRIXM5 rejected as truncated");
    }

    // End-to-end strix_m5_open_dir on a 4 KiB wrapped data_offset file (no 1.1 GiB allocation)
    {
        const fs::path bad_dir = tmp_dir / "strixm5_wrap";
        std::error_code ec;
        fs::remove_all(bad_dir, ec);
        fs::create_directories(bad_dir, ec);
        write_bytes(bad_dir / "layer_05_wrap.strixm5",
                    make_strixm5_header(std::numeric_limits<uint64_t>::max()));
        std::memset(err, 0, sizeof(err));
        const int rc = strix_m5_open_dir(bad_dir.string().c_str(), err, sizeof(err));
        EXPECT_TRUE(rc == -7, "strix_m5_open_dir rejects uint64_t::max data_offset with -7");
        EXPECT_TRUE(strix_m5_has_layer(5) == 0, "rejected layer not registered");
    }
}

void test_gguf_regressions(const fs::path& tmp_dir) {
    strix::GgufArchive ar;
    std::string err;

    // 1. Checked tensor byte arithmetic overflow tests
    {
        size_t out = 0;
        EXPECT_TRUE(!strix::ggml_tensor_bytes_checked(strix::GgmlType::F32, UINT64_MAX, 1, 1, 1, &out),
                    "ne0=UINT64_MAX overflows");
        EXPECT_TRUE(!strix::ggml_tensor_bytes_checked(strix::GgmlType::Q4_K, UINT64_MAX - 10, 1, 1, 1, &out),
                    "Q4_K ne0 near UINT64_MAX overflows");
        EXPECT_TRUE(!strix::ggml_tensor_bytes_checked(strix::GgmlType::F32, 1ULL << 32, 1ULL << 32, 1, 1, &out),
                    "2^32 x 2^32 F32 overflows");
        EXPECT_TRUE(strix::ggml_tensor_bytes_checked(strix::GgmlType::F32, 16, 4, 1, 1, &out) && out == 256,
                    "valid F32 16x4 tensor == 256 bytes");
    }

    // 2. Truncated / bad magic / bad version
    {
        EXPECT_TRUE(!ar.open_buffer(nullptr, 0, &err), "null buffer rejected");
        std::vector<uint8_t> tiny = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
        EXPECT_TRUE(!ar.open_buffer(tiny.data(), tiny.size(), &err), "truncated GGUF rejected");

        std::vector<uint8_t> bad_magic(32, 0u);
        EXPECT_TRUE(!ar.open_buffer(bad_magic.data(), bad_magic.size(), &err), "bad magic rejected");

        std::vector<uint8_t> bad_ver;
        append_pod<uint32_t>(bad_ver, 0x46554747u);
        append_pod<uint32_t>(bad_ver, 99u);
        append_pod<uint64_t>(bad_ver, 0u);
        append_pod<uint64_t>(bad_ver, 0u);
        EXPECT_TRUE(!ar.open_buffer(bad_ver.data(), bad_ver.size(), &err), "unsupported version rejected");
    }

    // 3. Wild kv_count / tensor_count / string length
    {
        std::vector<uint8_t> wild_kv;
        append_pod<uint32_t>(wild_kv, 0x46554747u);
        append_pod<uint32_t>(wild_kv, 3u);
        append_pod<uint64_t>(wild_kv, 0u);
        append_pod<uint64_t>(wild_kv, UINT64_MAX);
        EXPECT_TRUE(!ar.open_buffer(wild_kv.data(), wild_kv.size(), &err), "kv_count=UINT64_MAX rejected");

        std::vector<uint8_t> wild_t;
        append_pod<uint32_t>(wild_t, 0x46554747u);
        append_pod<uint32_t>(wild_t, 3u);
        append_pod<uint64_t>(wild_t, UINT64_MAX);
        append_pod<uint64_t>(wild_t, 0u);
        EXPECT_TRUE(!ar.open_buffer(wild_t.data(), wild_t.size(), &err), "tensor_count=UINT64_MAX rejected");
    }

    // 4. general.alignment = 0x100000000ULL (4 GiB truncation trap) & non-power-of-two
    for (uint64_t bad_align : {0x100000000ULL, 3ULL, (1ULL << 25)}) {
        std::vector<uint8_t> g;
        append_pod<uint32_t>(g, 0x46554747u);
        append_pod<uint32_t>(g, 3u);
        append_pod<uint64_t>(g, 0u);
        append_pod<uint64_t>(g, 1u);
        append_str(g, "general.alignment");
        append_pod<uint32_t>(g, 10u); // uint64
        append_pod<uint64_t>(g, bad_align);
        EXPECT_TRUE(!ar.open_buffer(g.data(), g.size(), &err), "invalid general.alignment rejected");
    }

    // 5. Tensor n_dims > 4, dims overflow, and offset wraparound
    {
        std::vector<uint8_t> g_dims;
        append_pod<uint32_t>(g_dims, 0x46554747u);
        append_pod<uint32_t>(g_dims, 3u);
        append_pod<uint64_t>(g_dims, 1u);
        append_pod<uint64_t>(g_dims, 0u);
        append_str(g_dims, "bad_dims");
        append_pod<uint32_t>(g_dims, 5u); // > 4
        EXPECT_TRUE(!ar.open_buffer(g_dims.data(), g_dims.size(), &err), "n_dims > 4 rejected");

        std::vector<uint8_t> g_ovf;
        append_pod<uint32_t>(g_ovf, 0x46554747u);
        append_pod<uint32_t>(g_ovf, 3u);
        append_pod<uint64_t>(g_ovf, 1u);
        append_pod<uint64_t>(g_ovf, 0u);
        append_str(g_ovf, "ovf_tensor");
        append_pod<uint32_t>(g_ovf, 2u);
        append_pod<uint64_t>(g_ovf, 1ULL << 32);
        append_pod<uint64_t>(g_ovf, 1ULL << 32);
        append_pod<uint32_t>(g_ovf, 0u); // F32
        append_pod<uint64_t>(g_ovf, 0u);
        g_ovf.resize(128, 0u);
        EXPECT_TRUE(!ar.open_buffer(g_ovf.data(), g_ovf.size(), &err), "tensor byte_size overflow rejected");

        std::vector<uint8_t> g_wrap;
        append_pod<uint32_t>(g_wrap, 0x46554747u);
        append_pod<uint32_t>(g_wrap, 3u);
        append_pod<uint64_t>(g_wrap, 1u);
        append_pod<uint64_t>(g_wrap, 0u);
        append_str(g_wrap, "wrap_tensor");
        append_pod<uint32_t>(g_wrap, 1u);
        append_pod<uint64_t>(g_wrap, 4u);
        append_pod<uint32_t>(g_wrap, 0u); // F32
        append_pod<uint64_t>(g_wrap, UINT64_MAX - 8ULL);
        g_wrap.resize(128, 0u);
        EXPECT_TRUE(!ar.open_buffer(g_wrap.data(), g_wrap.size(), &err), "tensor offset wraparound rejected");
    }

    // 6. Valid minimal GGUF v3 round-trip (both open_buffer and open file)
    {
        std::vector<uint8_t> valid;
        append_pod<uint32_t>(valid, 0x46554747u);
        append_pod<uint32_t>(valid, 3u);
        append_pod<uint64_t>(valid, 1u); // 1 tensor
        append_pod<uint64_t>(valid, 1u); // 1 kv
        append_str(valid, "general.architecture");
        append_pod<uint32_t>(valid, 8u); // string
        append_str(valid, "test");
        append_str(valid, "t0");
        append_pod<uint32_t>(valid, 1u);
        append_pod<uint64_t>(valid, 4u);
        append_pod<uint32_t>(valid, 0u); // F32
        append_pod<uint64_t>(valid, 0u);
        const size_t pad = (32u - (valid.size() % 32u)) % 32u;
        valid.resize(valid.size() + pad + 16u, 0u);

        EXPECT_TRUE(ar.open_buffer(valid.data(), valid.size(), &err), "valid GGUF open_buffer succeeds");
        EXPECT_TRUE(ar.get_str("general.architecture") == "test", "valid GGUF KV string matches");
        const auto* t = ar.find_tensor("t0");
        EXPECT_TRUE(t != nullptr && t->byte_size == 16u, "valid GGUF tensor matches");
        ar.close();

        const fs::path p = tmp_dir / "valid_min.gguf";
        write_bytes(p, valid);
        EXPECT_TRUE(ar.open(p.string(), &err), "valid GGUF open(file) succeeds");
        EXPECT_TRUE(ar.find_tensor("t0") != nullptr, "file GGUF tensor found");
        ar.close();

        // Also confirm general.alignment truncation trap fails via file path too
        std::vector<uint8_t> g_file;
        append_pod<uint32_t>(g_file, 0x46554747u);
        append_pod<uint32_t>(g_file, 3u);
        append_pod<uint64_t>(g_file, 0u);
        append_pod<uint64_t>(g_file, 1u);
        append_str(g_file, "general.alignment");
        append_pod<uint32_t>(g_file, 10u);
        append_pod<uint64_t>(g_file, 0x100000000ULL);
        const fs::path bad_p = tmp_dir / "bad_align.gguf";
        write_bytes(bad_p, g_file);
        EXPECT_TRUE(!ar.open(bad_p.string(), &err), "bad general.alignment rejected via open(file)");
    }
}

void test_vk_device_filtering() {
    EXPECT_TRUE(strix::is_software_vulkan_device(static_cast<uint32_t>(VK_PHYSICAL_DEVICE_TYPE_CPU), "CPU"),
                "CPU deviceType classified as software");
    EXPECT_TRUE(strix::is_software_vulkan_device(static_cast<uint32_t>(VK_PHYSICAL_DEVICE_TYPE_OTHER), "llvmpipe (LLVM 19)"),
                "llvmpipe classified as software");
    EXPECT_TRUE(strix::is_software_vulkan_device(static_cast<uint32_t>(VK_PHYSICAL_DEVICE_TYPE_OTHER), "Microsoft Basic Render Driver"),
                "Microsoft Basic Render Driver classified as software");
    EXPECT_TRUE(!strix::is_software_vulkan_device(static_cast<uint32_t>(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU), "NVIDIA GeForce RTX 4060 Laptop GPU"),
                "RTX 4060 not software");

    EXPECT_TRUE(strix::is_layered_d3d12_device(23u, "Generic Adapter", "mesa"),
                "VK_DRIVER_ID_MESA_DOZEN (23) classified as layered Dozen");
    EXPECT_TRUE(strix::is_layered_d3d12_device(0u, "Microsoft Direct3D12 (NVIDIA GeForce RTX 4060 Laptop GPU)", ""),
                "Microsoft Direct3D12 name classified as layered Dozen");
    EXPECT_TRUE(strix::is_layered_d3d12_device(0u, "Adapter", "Dozen Vulkan-on-D3D12"),
                "Dozen driver name classified as layered Dozen");
    EXPECT_TRUE(!strix::is_layered_d3d12_device(1u, "AMD Radeon(TM) 890M Graphics", "AMD proprietary driver"),
                "Native Radeon 890M not layered Dozen");
    EXPECT_TRUE(!strix::is_layered_d3d12_device(4u, "NVIDIA GeForce RTX 4060 Laptop GPU", "NVIDIA"),
                "Native RTX 4060 not layered Dozen");
    EXPECT_TRUE(!strix::is_layered_d3d12_device(3u, "AMD Radeon 890M Graphics (RADV STRIX1)", "radv"),
                "Native RADV not layered Dozen");
    EXPECT_TRUE(!strix::is_software_vulkan_device(0u, nullptr), "null device_name safe for software check");
    EXPECT_TRUE(!strix::is_layered_d3d12_device(0u, nullptr, nullptr), "null names safe for Dozen check");

    // Deterministic device-selection matrix (runs identically on headless CI runners without GPUs).
    {
        std::string sel_err;
        // Mixed host: [0=Dozen, 1=Native, 2=Software, 3=Dozen]
        std::vector<bool> sw = {false, false, true, false};
        std::vector<bool> dz = {true, false, false, true};
        EXPECT_TRUE(strix::select_vulkan_physical_device(sw, dz, 0, false, &sel_err) == 1,
                    "Mixed host selects native GPU ahead of Dozen");
        EXPECT_TRUE(strix::select_vulkan_physical_device(sw, dz, 1, false, &sel_err) == -1 &&
                        sel_err.find("1 selectable GPU(s) [0..0]: 1 native, 2 layered D3D12/Dozen filtered") != std::string::npos,
                    "Filtered Dozen host rejects ordinal 1 with clear message");
        EXPECT_TRUE(strix::select_vulkan_physical_device(sw, dz, -1, false, &sel_err) == -1 &&
                        sel_err.find("ordinal -1 out of range") != std::string::npos,
                    "Negative ordinal rejected explicitly");
        EXPECT_TRUE(strix::select_vulkan_physical_device(sw, dz, 1, true, &sel_err) == 0 &&
                        strix::select_vulkan_physical_device(sw, dz, 2, true, &sel_err) == 3,
                    "allow_dozen=true appends Dozen GPUs after native GPUs");
        EXPECT_TRUE(strix::select_vulkan_physical_device(sw, dz, 5, true, &sel_err) == -1 &&
                        sel_err.find("3 selectable GPU(s) [0..2]: 1 native, 2 layered D3D12/Dozen enabled") != std::string::npos,
                    "Out-of-range message with allow_dozen=true reports accurate selectable range");

        // Dozen-only host
        EXPECT_TRUE(strix::select_vulkan_physical_device({false}, {true}, 0, false, &sel_err) == -1 &&
                        sel_err.find("STRIX_ALLOW_DOZEN=1") != std::string::npos,
                    "Dozen-only host rejects by default with override hint");
        EXPECT_TRUE(strix::select_vulkan_physical_device({false}, {true}, 0, true, &sel_err) == 0,
                    "Dozen-only host succeeds with allow_dozen=true");

        // Software-only host
        EXPECT_TRUE(strix::select_vulkan_physical_device({true}, {false}, 0, true, &sel_err) == -1 &&
                        sel_err.find("No hardware Vulkan GPU") != std::string::npos,
                    "Software-only host rejected");
    }

#if STRIX_HAS_VULKAN
    // Out-of-range & negative ordinals must fail cleanly with a diagnostic message.
    strix::VkRuntime vk;
    std::string err;
    EXPECT_TRUE(!vk.init(99, &err) && !err.empty(), "VkRuntime::init(99) fails cleanly with diagnostic");
    err.clear();
    EXPECT_TRUE(!vk.init(-1, &err) && !err.empty(), "VkRuntime::init(-1) fails cleanly with diagnostic");
#endif
}

} // namespace

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / "strix_parser_regressions";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    test_strixm5_regressions(tmp_dir);
    test_gguf_regressions(tmp_dir);
    test_vk_device_filtering();

    fs::remove_all(tmp_dir, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_parser_regressions (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_parser_regressions\n");
    return 0;
}
