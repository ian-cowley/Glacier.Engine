#include "strix/ds41_model.h"
#include "strix/htq2_format.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool atomic_replace(const fs::path& src_part, const fs::path& dst, std::string* err) {
#ifdef _WIN32
    if (::MoveFileExA(src_part.string().c_str(), dst.string().c_str(),
                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    if (err) *err = "MoveFileExA failed for " + dst.string();
    return false;
#else
    std::error_code ec;
    fs::rename(src_part, dst, ec);
    if (ec) {
        if (err) *err = "rename failed for " + dst.string() + ": " + ec.message();
        return false;
    }
    return true;
#endif
}

bool link_or_copy(const fs::path& src, const fs::path& dst, std::string* err) {
    std::error_code ec;
    const auto src_sz = fs::file_size(src, ec);
    if (ec) {
        if (err) *err = "Missing source file: " + src.string();
        return false;
    }
    if (fs::exists(dst, ec)) {
        const auto dst_sz = fs::file_size(dst, ec);
        if (!ec && dst_sz == src_sz) return true;
        fs::remove(dst, ec);
    }
    fs::create_hard_link(src, dst, ec);
    if (!ec) return true;
    const fs::path part = dst.string() + ".part";
    fs::copy_file(src, part, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        if (err) *err = "copy_file failed for " + dst.string() + ": " + ec.message();
        return false;
    }
    return atomic_replace(part, dst, err);
}

bool write_strixe_file(const fs::path& out_path,
                       const char magic[8],
                       uint32_t version,
                       uint32_t layer_id,
                       uint32_t dim,
                       uint32_t inter_dim,
                       uint32_t n_total,
                       const float* gate_bias,
                       const std::vector<uint16_t>& ids,
                       size_t stride_bytes,
                       const uint8_t* payload_or_null,
                       const std::vector<const uint8_t*>* ptrs_or_null,
                       std::string* err) {
    strix::StrixExpertFileHeader hdr{};
    std::memcpy(hdr.magic, magic, 8);
    hdr.version = version;
    hdr.layer_id = layer_id;
    hdr.dim = dim;
    hdr.inter_dim = inter_dim;
    hdr.n_total_experts = n_total;
    hdr.n_hot_experts = static_cast<uint32_t>(ids.size());
    hdr.n_cold_experts = 0u;
    hdr.expert_stride_bytes = static_cast<uint32_t>(stride_bytes);
    hdr.hot_data_offset = 4096ull;
    hdr.cold_data_offset = 0ull;
    hdr.reserved = 0ull;

    std::vector<uint8_t> hdr_blk(4096u, 0u);
    std::memcpy(hdr_blk.data(), &hdr, sizeof(hdr));
    if (gate_bias) {
        std::memcpy(hdr_blk.data() + 64u, gate_bias, static_cast<size_t>(n_total) * sizeof(float));
    }
    if (!ids.empty()) {
        std::memcpy(hdr_blk.data() + 64u + static_cast<size_t>(n_total) * sizeof(float),
                    ids.data(), ids.size() * sizeof(uint16_t));
    }

    const fs::path part = out_path.string() + ".part";
    {
        std::ofstream ofs(part, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "Cannot open for write: " + part.string();
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(hdr_blk.data()), static_cast<std::streamsize>(hdr_blk.size()));
        if (payload_or_null) {
            const size_t tot = ids.size() * stride_bytes;
            size_t off = 0u;
            while (off < tot) {
                const size_t chunk = std::min<size_t>(tot - off, 64ULL * 1024ULL * 1024ULL);
                ofs.write(reinterpret_cast<const char*>(payload_or_null + off), static_cast<std::streamsize>(chunk));
                off += chunk;
            }
        } else if (ptrs_or_null) {
            for (const uint8_t* p : *ptrs_or_null) {
                ofs.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(stride_bytes));
            }
        }
        ofs.flush();
        if (!ofs) {
            if (err) *err = "Write failed: " + part.string();
            return false;
        }
    }
    return atomic_replace(part, out_path, err);
}

bool load_order_file(const fs::path& path,
                     std::vector<std::vector<uint16_t>>& out_orders,
                     std::string* err) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "Cannot open order file: " + path.string();
        return false;
    }
    out_orders.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        uint32_t lid = 0u;
        if (!(iss >> lid)) continue;
        if (lid >= out_orders.size()) out_orders.resize(lid + 1u);
        std::vector<uint16_t> ord;
        uint32_t eid = 0u;
        while (iss >> eid) {
            ord.push_back(static_cast<uint16_t>(eid));
        }
        if (ord.empty()) {
            if (err) *err = "Empty expert list for layer " + std::to_string(lid);
            return false;
        }
        out_orders[lid] = std::move(ord);
    }
    if (out_orders.empty()) {
        if (err) *err = "No layers found in order file: " + path.string();
        return false;
    }
    return true;
}

int run_backbone(const fs::path& code_dir,
                 const fs::path& out_dir,
                 uint32_t lo,
                 uint32_t hi,
                 uint32_t n_hot,
                 const fs::path& order_file) {
    std::string err;
    std::vector<std::vector<uint16_t>> orders;
    if (!load_order_file(order_file, orders, &err)) {
        std::fprintf(stderr, "[repack] %s\n", err.c_str());
        return 1;
    }
    std::error_code ec;
    fs::create_directories(out_dir, ec);

    for (uint32_t lid = lo; lid <= hi; ++lid) {
        const auto t0 = std::chrono::steady_clock::now();
        if (lid >= orders.size() || orders[lid].size() < n_hot) {
            std::fprintf(stderr, "[repack] Missing order for layer %02u\n", lid);
            return 1;
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "layer_%02u_dense_fp8.safetensors", lid);
        if (!link_or_copy(code_dir / buf, out_dir / buf, &err)) {
            std::fprintf(stderr, "[repack] L%02u dense: %s\n", lid, err.c_str());
            return 1;
        }

        std::snprintf(buf, sizeof(buf), "layer_%02u_hot.strixe", lid);
        const fs::path hot_in = code_dir / buf;
        const fs::path hot_out = out_dir / buf;
        std::snprintf(buf, sizeof(buf), "layer_%02u_cold.strixe", lid);
        const fs::path cold_in = code_dir / buf;
        const fs::path cold_out = out_dir / buf;
        std::snprintf(buf, sizeof(buf), "layer_%02u.done", lid);
        const fs::path done_out = out_dir / buf;

        strix::ds41::Ds41ExpertLayer src_layer;
        if (!src_layer.open(hot_in.string(), cold_in.string(), &err)) {
            std::fprintf(stderr, "[repack] L%02u open failed: %s\n", lid, err.c_str());
            return 1;
        }
        const uint32_t dim = src_layer.dim();
        const uint32_t inter = src_layer.inter_dim();
        const uint32_t n_tot = src_layer.n_total_experts();
        if (orders[lid].size() != n_tot || n_hot >= n_tot) {
            std::fprintf(stderr, "[repack] L%02u invalid counts n_tot=%u n_hot=%u order=%zu\n",
                         lid, n_tot, n_hot, orders[lid].size());
            return 1;
        }
        const size_t htq2_stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
        const size_t htq1_stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
        const uint32_t n_cold = n_tot - n_hot;

        const bool already_done =
            fs::exists(done_out, ec) &&
            fs::exists(hot_out, ec) && fs::file_size(hot_out, ec) == 4096ull + static_cast<uint64_t>(n_hot) * htq2_stride &&
            fs::exists(cold_out, ec) && fs::file_size(cold_out, ec) == 4096ull + static_cast<uint64_t>(n_cold) * htq1_stride;
        if (already_done) {
            std::printf("[repack] L%02u SKIP already complete\n", lid);
            std::fflush(stdout);
            continue;
        }

        std::vector<uint16_t> hot_ids(orders[lid].begin(), orders[lid].begin() + n_hot);
        std::vector<uint16_t> cold_ids(orders[lid].begin() + n_hot, orders[lid].end());

        std::vector<const uint8_t*> hot_ptrs(n_hot);
        for (uint32_t i = 0u; i < n_hot; ++i) {
            hot_ptrs[i] = src_layer.get_expert_ptr(hot_ids[i]);
            if (!hot_ptrs[i]) {
                std::fprintf(stderr, "[repack] L%02u missing hot expert %u\n", lid, hot_ids[i]);
                return 1;
            }
        }
        if (!write_strixe_file(hot_out, "STRIXE2\0", 2u, lid, dim, inter, n_tot,
                               src_layer.gate_bias(), hot_ids, htq2_stride, nullptr, &hot_ptrs, &err)) {
            std::fprintf(stderr, "[repack] L%02u hot write: %s\n", lid, err.c_str());
            return 1;
        }

        std::vector<const uint8_t*> cold_src_ptrs(n_cold);
        for (uint32_t i = 0u; i < n_cold; ++i) {
            cold_src_ptrs[i] = src_layer.get_expert_ptr(cold_ids[i]);
            if (!cold_src_ptrs[i]) {
                std::fprintf(stderr, "[repack] L%02u missing cold expert %u\n", lid, cold_ids[i]);
                return 1;
            }
        }
        std::vector<uint8_t> cold_payload(static_cast<size_t>(n_cold) * htq1_stride);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < static_cast<int64_t>(n_cold); ++i) {
            strix::convert_htq2_soa_expert_to_htq1_soa(
                cold_src_ptrs[static_cast<size_t>(i)],
                cold_payload.data() + static_cast<size_t>(i) * htq1_stride,
                dim, inter);
        }

        if (!write_strixe_file(cold_out, "STRIXE3\0", 3u, lid, dim, inter, n_tot,
                               src_layer.gate_bias(), cold_ids, htq1_stride, cold_payload.data(), nullptr, &err)) {
            std::fprintf(stderr, "[repack] L%02u cold write: %s\n", lid, err.c_str());
            return 1;
        }

        {
            std::ofstream dof(done_out, std::ios::trunc);
            dof << "{\"layer\":" << lid << ",\"n_hot\":" << n_hot << ",\"n_cold\":" << n_cold
                << ",\"cold_format\":\"STRIXE3\"}\n";
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[repack] L%02u DONE (hot=%u HTQ2, cold=%u HTQ1) %.2fs\n", lid, n_hot, n_cold, dt);
        std::fflush(stdout);
    }
    std::printf("ALL_REPACK_DONE\n");
    return 0;
}

int run_dspark(const fs::path& ds_in, const fs::path& ds_out) {
    std::string err;
    std::error_code ec;
    fs::create_directories(ds_out, ec);
    if (!link_or_copy(ds_in / "dspark_heads.safetensors", ds_out / "dspark_heads.safetensors", &err)) {
        std::fprintf(stderr, "[repack-dspark] %s\n", err.c_str());
        return 1;
    }
    for (uint32_t lid = 0u; lid < 3u; ++lid) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "layer_%02u_dense_fp8.safetensors", lid);
        if (!link_or_copy(ds_in / buf, ds_out / buf, &err)) {
            std::fprintf(stderr, "[repack-dspark] %s\n", err.c_str());
            return 1;
        }
        std::snprintf(buf, sizeof(buf), "layer_%02u_hot.strixe", lid);
        if (!link_or_copy(ds_in / buf, ds_out / buf, &err)) {
            std::fprintf(stderr, "[repack-dspark] %s\n", err.c_str());
            return 1;
        }

        std::snprintf(buf, sizeof(buf), "layer_%02u_cold.strixe", lid);
        const fs::path cold_in = ds_in / buf;
        const fs::path cold_out = ds_out / buf;
        strix::ds41::Ds41ExpertLayer cold_src;
        if (!cold_src.open(cold_in.string(), "", &err)) {
            std::fprintf(stderr, "[repack-dspark] L%02u cold open: %s\n", lid, err.c_str());
            return 1;
        }
        const uint32_t dim = cold_src.dim();
        const uint32_t inter = cold_src.inter_dim();
        const uint32_t n_tot = cold_src.n_total_experts();
        const uint32_t n_cold = cold_src.n_hot_experts();
        const size_t htq1_stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
        if (fs::exists(cold_out, ec) && fs::file_size(cold_out, ec) == 4096ull + static_cast<uint64_t>(n_cold) * htq1_stride) {
            std::printf("[repack-dspark] L%02u SKIP\n", lid);
            continue;
        }
        std::vector<uint16_t> cids(n_cold);
        std::vector<const uint8_t*> cptrs(n_cold);
        for (uint32_t s = 0u; s < n_cold; ++s) {
            const int32_t eid = cold_src.hot_expert_id(s);
            if (eid < 0) {
                std::fprintf(stderr, "[repack-dspark] L%02u invalid slot %u\n", lid, s);
                return 1;
            }
            cids[s] = static_cast<uint16_t>(eid);
            cptrs[s] = cold_src.get_expert_ptr(static_cast<uint32_t>(eid));
        }
        std::vector<uint8_t> payload(static_cast<size_t>(n_cold) * htq1_stride);
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t s = 0; s < static_cast<int64_t>(n_cold); ++s) {
            strix::convert_htq2_soa_expert_to_htq1_soa(
                cptrs[static_cast<size_t>(s)],
                payload.data() + static_cast<size_t>(s) * htq1_stride,
                dim, inter);
        }
        if (!write_strixe_file(cold_out, "STRIXE3\0", 3u, lid, dim, inter, n_tot,
                               cold_src.gate_bias(), cids, htq1_stride, payload.data(), nullptr, &err)) {
            std::fprintf(stderr, "[repack-dspark] L%02u write: %s\n", lid, err.c_str());
            return 1;
        }
        std::printf("[repack-dspark] L%02u DONE (cold=%u HTQ1)\n", lid, n_cold);
    }
    std::printf("ALL_DSPARK_REPACK_DONE\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    fs::path code_dir, out_dir, order_file, ds_in, ds_out;
    uint32_t lo = 0u, hi = 0u, n_hot = 96u;
    bool has_layers = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--code-dir") == 0 && i + 1 < argc) code_dir = argv[++i];
        else if (std::strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (std::strcmp(argv[i], "--order-file") == 0 && i + 1 < argc) order_file = argv[++i];
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 2 < argc) {
            lo = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            hi = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            has_layers = true;
        } else if (std::strcmp(argv[i], "--n-hot") == 0 && i + 1 < argc) {
            n_hot = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--dspark-in") == 0 && i + 1 < argc) ds_in = argv[++i];
        else if (std::strcmp(argv[i], "--dspark-out") == 0 && i + 1 < argc) ds_out = argv[++i];
    }
    if (!code_dir.empty() && !out_dir.empty() && has_layers && !order_file.empty()) {
        const int rc = run_backbone(code_dir, out_dir, lo, hi, n_hot, order_file);
        if (rc != 0) return rc;
    }
    if (!ds_in.empty() && !ds_out.empty()) {
        const int rc = run_dspark(ds_in, ds_out);
        if (rc != 0) return rc;
    }
    if ((code_dir.empty() || !has_layers) && (ds_in.empty() || ds_out.empty())) {
        std::fprintf(stderr, "Usage:\n  strix-ds41-repack --code-dir DIR --out-dir DIR --layers LO HI --n-hot N --order-file TXT\n  strix-ds41-repack --dspark-in DIR --dspark-out DIR\n");
        return 2;
    }
    return 0;
}
