#include "strix/htq2_format.h"
#include "strix/nemochonk_moe.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

#pragma pack(push, 1)
struct PcMoe {
    uint64_t a, b, c, d, e, f, g, h;
    uint32_t mode, batch, flags;
    float    routed_scale, relu_clamp;
    uint32_t pad;
};
struct PcMqa {
    uint64_t qkv_idxk_addr, k_cache_addr, v_cache_addr, idx_k_cache_addr, out_addr, aux_addr, ctrl_addr;
    uint32_t mode, start_pos, batch, stride_or_topk, flags;
    float    eps;
};
struct PcGemvQ {
    uint64_t w_addr, x_addr, xds_addr, y_addr;
    uint32_t K, N, B, flags;
};
struct PcLmExtrema {
    uint64_t w_addr, x_addr, logits_addr, chunk_vals_addr, chunk_ids_addr, out_ids_addr, out_vals_addr;
    uint32_t K, N, B, n_chunks;
};
struct PcGemvF {
    uint64_t w_addr, x_addr, y_addr;
    uint32_t K, N, B, flags;
};
struct PcGdp {
    uint64_t qkvgba_addr, conv_w_addr, conv_st_addr, conv_out_addr, ba_addr, state_addr, y_addr, aux_a_addr, aux_b_addr;
    uint32_t mode, batch, flags;
    float    eps;
};
#pragma pack(pop)

static_assert(sizeof(PcMoe) == 88, "PcMoe must match GLSL std430 PC (88 bytes)");
static_assert(sizeof(PcMqa) == 80, "PcMqa must match GLSL std430 PC (80 bytes)");
static_assert(sizeof(PcGemvQ) == 48, "PcGemvQ must match GLSL std430 PC (48 bytes)");
static_assert(sizeof(PcLmExtrema) == 72, "PcLmExtrema must match GLSL std430 PC (72 bytes)");
static_assert(sizeof(PcGemvF) == 40, "PcGemvF must match GLSL std430 PC (40 bytes)");
static_assert(sizeof(PcGdp) == 88, "PcGdp must match GLSL std430 PC (88 bytes)");

constexpr uint32_t kDLat = 768u;
constexpr uint32_t kHExp = 4096u;
constexpr uint32_t kNExp = 512u;
constexpr uint32_t kTopK = 10u;
constexpr uint32_t kStride3 = 2162688u;
constexpr uint32_t kUpSc3Off = 1179648u;
constexpr uint32_t kDnQ2_3Off = 1277952u;
constexpr uint32_t kDnSc3Off = 2064384u;
constexpr uint32_t kStride2 = 1769472u;
constexpr uint32_t kUpSc2Off = 786432u;
constexpr uint32_t kDnQ2_2Off = 884736u;
constexpr uint32_t kDnSc2Off = 1671168u;
constexpr float    kRoutedScale = 3.1600000858306885f;
constexpr float    kReluClamp = 16.0f;

constexpr float kHtq3Lut[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};
constexpr float kHtq2Lut[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string fmt_double(double v) {
    if (!std::isfinite(v)) return "0.0";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return std::string(buf);
}

struct ShapeMetric {
    std::string name;
    bool is_hidden = false;
    int element_count = 0;
    double cosine = 0.0;
    double l2_rel_err = 0.0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    bool has_non_finite = false;
    bool passed = false;
    std::string error_msg;
};

ShapeMetric compare_vectors(
    const std::string& name,
    bool is_hidden,
    const float* ref,
    const float* got,
    size_t n,
    double max_l2_rel,
    double min_cos) {
    ShapeMetric m;
    m.name = name;
    m.is_hidden = is_hidden;
    m.element_count = static_cast<int>(n);

    double dot = 0.0, n_ref = 0.0, n_got = 0.0, diff2 = 0.0;
    double max_abs = 0.0, max_rel = 0.0;
    bool non_finite = false;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) {
            non_finite = true;
            continue;
        }
        dot += r * g;
        n_ref += r * r;
        n_got += g * g;
        const double d = std::fabs(r - g);
        diff2 += d * d;
        max_abs = std::max(max_abs, d);
        const double denom = std::max(std::fabs(r), 1e-6);
        max_rel = std::max(max_rel, d / denom);
    }

    m.has_non_finite = non_finite;
    m.max_abs_err = max_abs;
    m.max_rel_err = max_rel;
    if (n_ref == 0.0 && n_got == 0.0) {
        m.cosine = 1.0;
        m.l2_rel_err = 0.0;
    } else if (n_ref == 0.0 || n_got == 0.0) {
        m.cosine = 0.0;
        m.l2_rel_err = 1.0;
    } else {
        m.cosine = dot / (std::sqrt(n_ref) * std::sqrt(n_got));
        m.l2_rel_err = std::sqrt(diff2) / std::sqrt(n_ref);
    }

    m.passed = !m.has_non_finite && m.l2_rel_err <= max_l2_rel && m.cosine >= min_cos;
    if (!m.passed) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "shape %s failed: l2RelErr=%.3e (lim %.3e) cos=%.6f (lim %.6f) nonFinite=%d",
                      name.c_str(), m.l2_rel_err, max_l2_rel, m.cosine, min_cos, m.has_non_finite ? 1 : 0);
        m.error_msg = buf;
    }
    return m;
}

void print_parity_json(const std::vector<ShapeMetric>& shapes, const std::string& top_error = "") {
    bool all_ok = top_error.empty() && !shapes.empty();
    bool any_nf = false;
    double worst_cos = 1.0;
    double worst_l2 = 0.0;
    double worst_abs = 0.0;
    double worst_rel = 0.0;
    std::string first_err = top_error;
    for (const auto& s : shapes) {
        if (!s.passed) {
            all_ok = false;
            if (first_err.empty()) first_err = s.error_msg;
        }
        any_nf = any_nf || s.has_non_finite;
        worst_cos = std::min(worst_cos, s.cosine);
        worst_l2 = std::max(worst_l2, s.l2_rel_err);
        worst_abs = std::max(worst_abs, s.max_abs_err);
        worst_rel = std::max(worst_rel, s.max_rel_err);
    }
    if (shapes.empty()) {
        worst_cos = 0.0;
    }

    std::string out = "{\"passed\":";
    out += all_ok ? "true" : "false";
    out += ",\"shapes\":[";
    for (size_t i = 0; i < shapes.size(); ++i) {
        if (i > 0) out += ",";
        const auto& s = shapes[i];
        out += "{\"name\":\"" + json_escape(s.name) + "\"";
        out += ",\"isHidden\":" + std::string(s.is_hidden ? "true" : "false");
        out += ",\"elementCount\":" + std::to_string(s.element_count);
        out += ",\"cosineSimilarity\":" + fmt_double(s.cosine);
        out += ",\"l2RelativeError\":" + fmt_double(s.l2_rel_err);
        out += ",\"maxAbsoluteError\":" + fmt_double(s.max_abs_err);
        out += ",\"maxRelativeError\":" + fmt_double(s.max_rel_err);
        out += ",\"hasNonFinite\":" + std::string(s.has_non_finite ? "true" : "false");
        out += ",\"passed\":" + std::string(s.passed ? "true" : "false");
        if (!s.error_msg.empty()) {
            out += ",\"errorMessage\":\"" + json_escape(s.error_msg) + "\"";
        }
        out += "}";
    }
    out += "]";
    out += ",\"worstCosineSimilarity\":" + fmt_double(worst_cos);
    out += ",\"worstL2RelativeError\":" + fmt_double(worst_l2);
    out += ",\"worstMaxAbsoluteError\":" + fmt_double(worst_abs);
    out += ",\"worstMaxRelativeError\":" + fmt_double(worst_rel);
    out += ",\"anyNonFinite\":" + std::string(any_nf ? "true" : "false");
    if (!first_err.empty()) {
        out += ",\"errorMessage\":\"" + json_escape(first_err) + "\"";
    }
    out += "}\n";
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

void print_bench_error_json(const std::string& err) {
    std::string out = "{\"passed\":false,\"pairs\":[],\"declaredBytesTransferred\":0,\"declaredFlops\":0,"
                      "\"baselineMedianUs\":0,\"candidateMedianUs\":0,\"baselineBandwidthGBs\":0,"
                      "\"candidateBandwidthGBs\":0,\"errorMessage\":\"" + json_escape(err) + "\"}\n";
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

double compute_median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t mid = vals.size() / 2;
    return (vals.size() & 1u) ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
}

void print_bench_json(
    const std::vector<std::pair<double, double>>& pairs,
    int64_t declared_bytes,
    int64_t declared_flops,
    double sec_base_us,
    double sec_cand_us) {
    std::vector<double> b_vals, c_vals;
    b_vals.reserve(pairs.size());
    c_vals.reserve(pairs.size());
    for (const auto& p : pairs) {
        b_vals.push_back(p.first);
        c_vals.push_back(p.second);
    }
    const double base_med = compute_median(b_vals);
    const double cand_med = compute_median(c_vals);
    const double base_bw = (base_med > 0.0) ? (static_cast<double>(declared_bytes) / (base_med * 1e-6) / 1e9) : 0.0;
    const double cand_bw = (cand_med > 0.0) ? (static_cast<double>(declared_bytes) / (cand_med * 1e-6) / 1e9) : 0.0;

    std::string out = "{\"passed\":true,\"pairs\":[";
    for (size_t i = 0; i < pairs.size(); ++i) {
        if (i > 0) out += ",";
        out += "{\"baselineUs\":" + fmt_double(pairs[i].first);
        out += ",\"candidateUs\":" + fmt_double(pairs[i].second);
        out += ",\"pairIndex\":" + std::to_string(i) + "}";
    }
    out += "]";
    out += ",\"declaredBytesTransferred\":" + std::to_string(declared_bytes);
    out += ",\"declaredFlops\":" + std::to_string(declared_flops);
    out += ",\"baselineMedianUs\":" + fmt_double(base_med);
    out += ",\"candidateMedianUs\":" + fmt_double(cand_med);
    out += ",\"baselineBandwidthGBs\":" + fmt_double(base_bw);
    out += ",\"candidateBandwidthGBs\":" + fmt_double(cand_bw);
    if (sec_base_us > 0.0) {
        out += ",\"secondaryBaselineUs\":" + fmt_double(sec_base_us);
    }
    if (sec_cand_us > 0.0) {
        out += ",\"secondaryCandidateUs\":" + fmt_double(sec_cand_us);
    }
    out += "}\n";
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

void fwht64(float* x) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

float eval_relu_sq_tanh(float u, float clamp_val) {
    if (u <= 0.0f) return 0.0f;
    const float cl = clamp_val * std::tanh(u / clamp_val);
    return cl * cl;
}

uint32_t read_u24_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16);
}

void fill_random_htq3_expert(uint8_t* eb, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> u8(0u, 255u);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.05f);
    for (uint32_t i = 0; i < kHExp * 288u; ++i) eb[i] = static_cast<uint8_t>(u8(rng));
    auto* usc = reinterpret_cast<uint16_t*>(eb + kUpSc3Off);
    for (uint32_t i = 0; i < kHExp * 12u; ++i) usc[i] = strix::f32_to_fp16(sc_dist(rng));
    for (uint32_t i = 0; i < kDLat * 1024u; ++i) eb[kDnQ2_3Off + i] = static_cast<uint8_t>(u8(rng));
    auto* dsc = reinterpret_cast<uint16_t*>(eb + kDnSc3Off);
    for (uint32_t i = 0; i < kDLat * 64u; ++i) dsc[i] = strix::f32_to_fp16(sc_dist(rng));
}

void fill_random_htq2_expert(uint8_t* eb, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> u8(0u, 255u);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.05f);
    for (uint32_t i = 0; i < kHExp * 192u; ++i) eb[i] = static_cast<uint8_t>(u8(rng));
    auto* usc = reinterpret_cast<uint16_t*>(eb + kUpSc2Off);
    for (uint32_t i = 0; i < kHExp * 12u; ++i) usc[i] = strix::f32_to_fp16(sc_dist(rng));
    for (uint32_t i = 0; i < kDLat * 1024u; ++i) eb[kDnQ2_2Off + i] = static_cast<uint8_t>(u8(rng));
    auto* dsc = reinterpret_cast<uint16_t*>(eb + kDnSc2Off);
    for (uint32_t i = 0; i < kDLat * 64u; ++i) dsc[i] = strix::f32_to_fp16(sc_dist(rng));
}

void cpu_moe_forward(
    const uint8_t* exp_buf,
    bool is_up2,
    const float* inv_s,
    const float* lat_in,
    const float* router_log,
    const float* bias,
    uint32_t B,
    float adk_thresh,
    uint32_t min_k,
    std::vector<float>& out,
    std::vector<uint32_t>& out_ids,
    std::vector<float>& out_wts) {
    out.assign(static_cast<size_t>(B) * kDLat, 0.0f);
    out_ids.assign(static_cast<size_t>(B) * kTopK, 0xFFFFFFFFu);
    out_wts.assign(static_cast<size_t>(B) * kTopK, 0.0f);

    const uint32_t stride = is_up2 ? kStride2 : kStride3;
    const uint32_t up_sc_off = is_up2 ? kUpSc2Off : kUpSc3Off;
    const uint32_t dn_q2_off = is_up2 ? kDnQ2_2Off : kDnQ2_3Off;
    const uint32_t dn_sc_off = is_up2 ? kDnSc2Off : kDnSc3Off;
    const uint32_t up_row_stride = is_up2 ? 192u : 288u;

    std::vector<float> xrot(kDLat);
    std::vector<float> probs(kNExp), scores(kNExp);
    std::vector<float> mid(kHExp);

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < kDLat; ++i) {
            float v = lat_in[b * kDLat + i];
            if (inv_s) v *= inv_s[i];
            xrot[i] = v;
        }
        for (uint32_t blk = 0; blk < 12u; ++blk) fwht64(xrot.data() + blk * 64u);

        for (uint32_t e = 0; e < kNExp; ++e) {
            float p = 1.0f / (1.0f + std::exp(-router_log[b * kNExp + e]));
            probs[e] = p;
            scores[e] = p + (bias ? bias[e] : 0.0f);
        }

        float sel_prob[kTopK]{};
        float w_sum = 0.0f;
        for (uint32_t k = 0; k < kTopK; ++k) {
            float best = -1e30f;
            uint32_t best_i = 0u;
            for (uint32_t e = 0; e < kNExp; ++e) {
                float sc = std::isnan(scores[e]) ? -1e30f : scores[e];
                if (sc > best || (sc == best && e < best_i)) {
                    best = sc;
                    best_i = e;
                }
            }
            out_ids[b * kTopK + k] = best_i;
            sel_prob[k] = probs[best_i];
            w_sum += probs[best_i];
            scores[best_i] = -1e30f;
        }

        uint32_t kept_k = kTopK;
        float kept_sum = w_sum;
        if (adk_thresh > 0.0f && adk_thresh < 0.999f) {
            uint32_t mk = (min_k == 0u || min_k > kTopK) ? std::min(4u, kTopK) : min_k;
            float target = adk_thresh * w_sum;
            float cum = 0.0f;
            for (uint32_t k = 0; k < kTopK; ++k) {
                cum += sel_prob[k];
                if (k + 1u >= mk && cum >= target) {
                    kept_k = k + 1u;
                    kept_sum = cum;
                    break;
                }
            }
        }
        if (kept_sum < 6.103515625e-5f) kept_sum = 6.103515625e-5f;
        const float mult = kRoutedScale / kept_sum;
        for (uint32_t k = 0; k < kTopK; ++k) {
            if (k < kept_k) {
                out_wts[b * kTopK + k] = sel_prob[k] * mult;
            } else {
                out_ids[b * kTopK + k] = 0xFFFFFFFFu;
                out_wts[b * kTopK + k] = 0.0f;
            }
        }

        for (uint32_t k = 0; k < kept_k; ++k) {
            const uint32_t eid = out_ids[b * kTopK + k];
            const float wt = out_wts[b * kTopK + k];
            const uint8_t* eb = exp_buf + static_cast<size_t>(eid) * stride;
            const auto* usc = reinterpret_cast<const uint16_t*>(eb + up_sc_off);
            const uint8_t* dq2 = eb + dn_q2_off;
            const auto* dsc = reinterpret_cast<const uint16_t*>(eb + dn_sc_off);

            for (uint32_t r = 0; r < kHExp; ++r) {
                const uint8_t* rp = eb + static_cast<size_t>(r) * up_row_stride;
                float acc = 0.0f;
                for (uint32_t blk = 0; blk < 12u; ++blk) {
                    const float sc = strix::fp16_to_f32(usc[r * 12u + blk]);
                    float sub = 0.0f;
                    const float* xp = xrot.data() + blk * 64u;
                    if (is_up2) {
                        const uint8_t* bp = rp + blk * 16u;
                        for (uint32_t i = 0; i < 64u; ++i) {
                            uint8_t c = (bp[i >> 2u] >> ((i & 3u) * 2u)) & 3u;
                            sub += kHtq2Lut[c] * xp[i];
                        }
                    } else {
                        const uint8_t* bp = rp + blk * 24u;
                        for (uint32_t g = 0; g < 8u; ++g) {
                            uint32_t pk = read_u24_le(bp + g * 3u);
                            const float* xg = xp + g * 8u;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                sub += kHtq3Lut[(pk >> (j * 3u)) & 7u] * xg[j];
                            }
                        }
                    }
                    acc += sc * sub;
                }
                mid[r] = eval_relu_sq_tanh(acc, kReluClamp);
            }
            for (uint32_t blk = 0; blk < kHExp / 64u; ++blk) fwht64(mid.data() + blk * 64u);

            for (uint32_t r = 0; r < kDLat; ++r) {
                const uint8_t* rp = dq2 + static_cast<size_t>(r) * 1024u;
                float acc = 0.0f;
                for (uint32_t blk = 0; blk < 64u; ++blk) {
                    const float sc = strix::fp16_to_f32(dsc[r * 64u + blk]);
                    float sub = 0.0f;
                    const float* mp = mid.data() + blk * 64u;
                    const uint8_t* bp = rp + blk * 16u;
                    for (uint32_t i = 0; i < 64u; ++i) {
                        uint8_t c = (bp[i >> 2u] >> ((i & 3u) * 2u)) & 3u;
                        sub += kHtq2Lut[c] * mp[i];
                    }
                    acc += sc * sub;
                }
                out[b * kDLat + r] += wt * acc;
            }
        }
    }
}

struct MoePipeSet {
    strix::VkComputePipeline p_m0, p_m1, p_m4;
    strix::VkComputePipeline p_m2_b1, p_m3_b1;
    strix::VkComputePipeline p_m2_v2, p_m3_v2;
    strix::VkComputePipeline p_m2_g8, p_m3_g8;

    bool init(strix::VkRuntime& rt, const std::string& spv, std::string* err) {
        p_m0    = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 0u}, {1, 1u}}, err);
        p_m1    = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 1u}, {1, 1u}}, err);
        p_m4    = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 4u}, {1, 1u}}, err);
        p_m2_b1 = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 2u}, {1, 1u}}, err);
        p_m3_b1 = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 3u}, {1, 1u}}, err);
        p_m2_v2 = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 2u}, {1, 2u}}, err);
        p_m3_v2 = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 3u}, {1, 2u}}, err);
        p_m2_g8 = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 2u}, {1, 8u}}, err);
        p_m3_g8 = rt.create_pipeline_from_file(spv, sizeof(PcMoe), 32u, {{0, 3u}, {1, 8u}}, err);
        return p_m0.valid() && p_m1.valid() && p_m4.valid() &&
               p_m2_b1.valid() && p_m3_b1.valid() &&
               p_m2_v2.valid() && p_m3_v2.valid() &&
               p_m2_g8.valid() && p_m3_g8.valid();
    }

    void destroy(strix::VkRuntime& rt) {
        rt.destroy_pipeline(p_m0);
        rt.destroy_pipeline(p_m1);
        rt.destroy_pipeline(p_m4);
        rt.destroy_pipeline(p_m2_b1);
        rt.destroy_pipeline(p_m3_b1);
        rt.destroy_pipeline(p_m2_v2);
        rt.destroy_pipeline(p_m3_v2);
        rt.destroy_pipeline(p_m2_g8);
        rt.destroy_pipeline(p_m3_g8);
    }
};

int run_moe_parity(const std::string& cand_spv, int seed) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        print_parity_json({}, "VkRuntime init failed: " + err);
        return 2;
    }

    MoePipeSet pipes;
    if (!pipes.init(rt, cand_spv, &err)) {
        print_parity_json({}, "MoE pipeline creation failed: " + err);
        pipes.destroy(rt);
        rt.destroy();
        return 2;
    }

    constexpr uint32_t kNumPopulatedExperts = 16u;
    constexpr uint32_t kMaxB = 11u;
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> x_dist(0.0f, 0.8f);
    std::uniform_real_distribution<float> inv_dist(0.7f, 1.3f);

    // Populate 16 HTQ3 experts (in a compact 16-expert buffer; router only selects 0..15)
    std::vector<uint8_t> exp3(static_cast<size_t>(kNumPopulatedExperts) * kStride3, 0u);
    std::vector<uint8_t> exp2(static_cast<size_t>(kNumPopulatedExperts) * kStride2, 0u);
    for (uint32_t e = 0; e < kNumPopulatedExperts; ++e) {
        fill_random_htq3_expert(exp3.data() + static_cast<size_t>(e) * kStride3, rng);
        fill_random_htq2_expert(exp2.data() + static_cast<size_t>(e) * kStride2, rng);
    }

    std::vector<float> inv_s(kDLat);
    for (float& v : inv_s) v = inv_dist(rng);

    std::vector<float> lat_in(kMaxB * kDLat);
    for (float& v : lat_in) v = x_dist(rng);

    std::vector<float> bias(kNExp, -20.0f);
    for (uint32_t e = 0; e < kNumPopulatedExperts; ++e) bias[e] = 0.03f * static_cast<float>(e);

    // Router logits designed to trigger hot-expert collisions (cnt = 1, 2, 3..8, 11)
    std::vector<float> router_log(kMaxB * kNExp, -20.0f);
    for (uint32_t b = 0; b < kMaxB; ++b) {
        for (uint32_t e = 0; e < kNumPopulatedExperts; ++e) {
            float hot = (e < 6u) ? 0.6f : 0.0f;
            router_log[b * kNExp + e] = hot + 0.35f * std::sin(static_cast<float>(b * 17u + e * 5u + (seed & 31)));
        }
    }
    // Separate logits for Adaptive-K (strongly peaked so keptK = 4)
    std::vector<float> adk_log(kNExp, -20.0f);
    adk_log[0] = 4.5f; adk_log[1] = 3.2f; adk_log[2] = 1.0f; adk_log[3] = 0.5f;
    for (uint32_t e = 4u; e < 14u; ++e) adk_log[e] = -4.5f - 0.3f * static_cast<float>(e);

    strix::VkMegaArena arena;
    arena.init(&rt, 128ULL << 20, false, false);
    auto b_exp3 = arena.alloc_copy(exp3.data(), exp3.size(), 256);
    auto b_exp2 = arena.alloc_copy(exp2.data(), exp2.size(), 256);
    auto b_invs = arena.alloc_copy(inv_s.data(), inv_s.size() * sizeof(float), 256);
    auto b_lat  = arena.alloc_copy(lat_in.data(), lat_in.size() * sizeof(float), 256);
    auto b_log  = arena.alloc_copy(router_log.data(), router_log.size() * sizeof(float), 256);
    auto b_adkl = arena.alloc_copy(adk_log.data(), adk_log.size() * sizeof(float), 256);
    auto b_bias = arena.alloc_copy(bias.data(), bias.size() * sizeof(float), 256);
    auto b_zbis = arena.alloc_zeroed(kNExp * sizeof(float), 256);
    auto b_xrot = arena.alloc(kMaxB * kDLat * sizeof(float), 256);
    auto b_ids  = arena.alloc_host(kMaxB * kTopK * sizeof(uint32_t), 256);
    auto b_wts  = arena.alloc_host(kMaxB * kTopK * sizeof(float), 256);
    auto b_grp  = arena.alloc(512ULL * 20ULL * sizeof(uint32_t), 256);
    auto b_meta = arena.alloc(4ULL * sizeof(uint32_t), 256);
    auto b_ind  = arena.alloc(8ULL * sizeof(uint32_t), 256);
    auto b_act  = arena.alloc(kMaxB * kTopK * kHExp * sizeof(float), 256);
    auto b_par  = arena.alloc(kMaxB * kTopK * kDLat * sizeof(float), 256);
    auto b_out  = arena.alloc_host(kMaxB * kDLat * sizeof(float), 256);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    std::vector<ShapeMetric> shapes;
    constexpr double kMaxL2 = 1e-4;
    constexpr double kMinCos = 0.99999;

    auto run_case = [&](const std::string& name, bool is_hidden, bool is_up2, uint32_t B,
                        int spec_b1, float adk_thresh, uint32_t min_k) {
        const auto& exp_ref = is_up2 ? exp2 : exp3;
        const uint64_t exp_bda = is_up2 ? b_exp2.bda : b_exp3.bda;
        const uint64_t log_bda = (adk_thresh < 0.999f) ? b_adkl.bda : b_log.bda;
        const float* log_cpu   = (adk_thresh < 0.999f) ? adk_log.data() : router_log.data();
        const uint64_t bis_bda = (adk_thresh < 0.999f) ? b_zbis.bda : b_bias.bda;
        const float* bis_cpu   = (adk_thresh < 0.999f) ? nullptr : bias.data();
        const uint32_t up2_flg = is_up2 ? 4u : 0u;
        const uint32_t m0_flg  = (adk_thresh < 0.999f) ? (min_k << 16u) : 0u;
        const float m0_clamp   = (adk_thresh < 0.999f) ? adk_thresh : kReluClamp;

        std::vector<float> cpu_out, cpu_wts;
        std::vector<uint32_t> cpu_ids;
        cpu_moe_forward(exp_ref.data(), is_up2, inv_s.data(), lat_in.data(),
                        log_cpu, bis_cpu, B, adk_thresh, min_k, cpu_out, cpu_ids, cpu_wts);

        rt.begin_cmd(cb, true);
        PcMoe p0{b_lat.bda, b_invs.bda, b_xrot.bda, log_bda, bis_bda, b_ids.bda, b_wts.bda, 0,
                 0u, B, m0_flg, kRoutedScale, m0_clamp, 0u};
        rt.cmd_dispatch(cb, pipes.p_m0, &p0, sizeof(p0), B, 1u, 1u);
        rt.cmd_barrier_compute(cb);

        if (spec_b1 == 1) {
            PcMoe p2{exp_bda, b_xrot.bda, b_ids.bda, b_act.bda, 0, 0, 0, 0,
                     2u, B, 1u | up2_flg, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, pipes.p_m2_b1, &p2, sizeof(p2), 64u, kTopK, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoe p3{exp_bda, b_act.bda, b_ids.bda, b_par.bda, 0, 0, 0, 0,
                     3u, B, 1u | up2_flg, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, pipes.p_m3_b1, &p3, sizeof(p3), 96u, kTopK, 1u);
        } else {
            const uint32_t m1_flg = (spec_b1 == 2) ? 2u : 0u;
            PcMoe p1{b_ids.bda, b_grp.bda, b_meta.bda, b_ind.bda, 0, 0, 0, 0,
                     1u, B, m1_flg, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, pipes.p_m1, &p1, sizeof(p1), 1u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            const auto& pm2 = (spec_b1 == 2) ? pipes.p_m2_v2 : pipes.p_m2_g8;
            const auto& pm3 = (spec_b1 == 2) ? pipes.p_m3_v2 : pipes.p_m3_g8;
            PcMoe p2{exp_bda, b_xrot.bda, b_grp.bda, b_act.bda, 0, 0, 0, 0,
                     2u, B, up2_flg, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch_indirect(cb, pm2, &p2, sizeof(p2), b_ind.buffer, b_ind.offset);
            rt.cmd_barrier_compute(cb);
            PcMoe p3{exp_bda, b_act.bda, b_grp.bda, b_par.bda, 0, 0, 0, 0,
                     3u, B, up2_flg, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch_indirect(cb, pm3, &p3, sizeof(p3), b_ind.buffer, b_ind.offset + 16u);
        }
        rt.cmd_barrier_compute(cb);
        PcMoe p4{b_par.bda, b_wts.bda, b_out.bda, 0, 0, 0, 0, 0,
                 4u, B, 0u, kRoutedScale, kReluClamp, 0u};
        rt.cmd_dispatch(cb, pipes.p_m4, &p4, sizeof(p4), (B * (kDLat / 4u) + 127u) / 128u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        ShapeMetric sm = compare_vectors(
            name, is_hidden, cpu_out.data(), static_cast<const float*>(b_out.host_ptr),
            static_cast<size_t>(B) * kDLat, kMaxL2, kMinCos);

        if (adk_thresh < 0.999f && sm.passed) {
            const auto* gids = static_cast<const uint32_t*>(b_ids.host_ptr);
            const auto* gwts = static_cast<const float*>(b_wts.host_ptr);
            for (uint32_t k = 0; k < kTopK; ++k) {
                if (gids[k] != cpu_ids[k] || std::fabs(gwts[k] - cpu_wts[k]) > 1e-4f) {
                    sm.passed = false;
                    sm.error_msg = name + ": Adaptive-K mask/weight mismatch at k=" + std::to_string(k);
                    break;
                }
            }
        }
        shapes.push_back(std::move(sm));
    };

    // Visible shapes (B=1, 2, 3)
    run_case("moe_htq3_b1_direct", false, false, 1u, 1, kReluClamp, 0u);
    run_case("moe_htq3_b2_verify", false, false, 2u, 2, kReluClamp, 0u);
    run_case("moe_htq3_b3_verify", false, false, 3u, 2, kReluClamp, 0u);

    // Hidden holdout shapes (B=5, 7, 11 prefill cap=8; HTQ2+HTQ2; Adaptive-K)
    run_case("hidden_moe_htq3_b5_g8",    true, false, 5u,  8, kReluClamp, 0u);
    run_case("hidden_moe_htq3_b7_g8",    true, false, 7u,  8, kReluClamp, 0u);
    run_case("hidden_moe_htq3_b11_g8",   true, false, 11u, 8, kReluClamp, 0u);
    run_case("hidden_moe_htq2_b1",       true, true,  1u,  1, kReluClamp, 0u);
    run_case("hidden_moe_htq2_b2_v2",    true, true,  2u,  2, kReluClamp, 0u);
    run_case("hidden_moe_adaptive_k_b1", true, false, 1u,  1, 0.88f,      4u);

    rt.free_command_buffer(cb);
    arena.destroy();
    pipes.destroy(rt);
    rt.destroy();

    print_parity_json(shapes);
    for (const auto& s : shapes) if (!s.passed) return 2;
    return 0;
}

int run_moe_benchmark(const std::string& base_spv, const std::string& cand_spv, int warmups, int pair_count) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        print_bench_error_json("VkRuntime init failed: " + err);
        return 2;
    }

    MoePipeSet bp, cp;
    if (!bp.init(rt, base_spv, &err)) {
        print_bench_error_json("Baseline MoE pipeline failed: " + err);
        bp.destroy(rt);
        rt.destroy();
        return 2;
    }
    if (!cp.init(rt, cand_spv, &err)) {
        print_bench_error_json("Candidate MoE pipeline failed: " + err);
        cp.destroy(rt);
        bp.destroy(rt);
        rt.destroy();
        return 2;
    }

    // 48 distinct HTQ3+HTQ2 experts = 103.8 MiB (> L2/Infinity Cache for DRAM-streaming!)
    constexpr uint32_t kNumExp = 48u;
    constexpr uint32_t kLayers = 4u;
    std::mt19937 rng(20261222u);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);

    std::vector<uint8_t> exp_buf(static_cast<size_t>(kNumExp) * kStride3, 0u);
    for (uint32_t e = 0; e < kNumExp; ++e) {
        fill_random_htq3_expert(exp_buf.data() + static_cast<size_t>(e) * kStride3, rng);
    }

    // Build 4 layers of 10 disjoint expert IDs (wraps cleanly over 48 distinct experts -> 40 distinct experts read per sample!)
    std::vector<uint32_t> layer_ids(kLayers * kTopK);
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t k = 0; k < kTopK; ++k) {
            layer_ids[l * kTopK + k] = (l * kTopK + k) % kNumExp;
        }
    }

    // B=3 verify routing: 2 layers x 30 pairs (mix of cnt=1 and cnt=2 over 24 unique experts per layer)
    constexpr uint32_t kVerifyLayers = 2u;
    std::vector<uint32_t> v_ids(kVerifyLayers * 3u * kTopK);
    for (uint32_t l = 0; l < kVerifyLayers; ++l) {
        uint32_t base_e = (l * 24u) % kNumExp;
        for (uint32_t k = 0; k < kTopK; ++k) {
            v_ids[l * 30u + 0u  + k] = (base_e + k) % kNumExp;
            v_ids[l * 30u + 10u + k] = (base_e + 10u + k) % kNumExp;
            v_ids[l * 30u + 20u + k] = (k < 6u) ? ((base_e + k) % kNumExp) : ((base_e + 20u + (k - 6u)) % kNumExp);
        }
    }

    std::vector<float> lat_in(3u * kDLat), inv_s(kDLat, 1.0f), bias(kNExp, 0.0f);
    std::vector<float> rlog(3u * kNExp, -20.0f);
    for (float& v : lat_in) v = x_dist(rng);
    for (uint32_t e = 0; e < kTopK; ++e) rlog[e] = 2.0f - 0.1f * static_cast<float>(e);

    std::vector<float> wts(3u * kTopK, kRoutedScale / static_cast<float>(kTopK));

    strix::VkMegaArena arena;
    arena.init(&rt, 160ULL << 20, false, false);
    auto b_exp  = arena.alloc_copy(exp_buf.data(), exp_buf.size(), 256);
    auto b_lat  = arena.alloc_copy(lat_in.data(), lat_in.size() * sizeof(float), 256);
    auto b_invs = arena.alloc_copy(inv_s.data(), inv_s.size() * sizeof(float), 256);
    auto b_rlog = arena.alloc_copy(rlog.data(), rlog.size() * sizeof(float), 256);
    auto b_bias = arena.alloc_copy(bias.data(), bias.size() * sizeof(float), 256);
    auto b_wts  = arena.alloc_copy(wts.data(), wts.size() * sizeof(float), 256);
    auto b_lids = arena.alloc_copy(layer_ids.data(), layer_ids.size() * sizeof(uint32_t), 256);
    auto b_vids = arena.alloc_copy(v_ids.data(), v_ids.size() * sizeof(uint32_t), 256);
    auto b_xrot = arena.alloc(3u * kDLat * sizeof(float), 256);
    auto b_dids = arena.alloc(3u * kTopK * sizeof(uint32_t), 256);
    auto b_dwts = arena.alloc(3u * kTopK * sizeof(float), 256);
    auto b_grp  = arena.alloc(512ULL * 20ULL * sizeof(uint32_t), 256);
    auto b_meta = arena.alloc(4ULL * sizeof(uint32_t), 256);
    auto b_ind  = arena.alloc(8ULL * sizeof(uint32_t), 256);
    auto b_act  = arena.alloc(3u * kTopK * kHExp * sizeof(float), 256);
    auto b_par  = arena.alloc(3u * kTopK * kDLat * sizeof(float), 256);
    auto b_out  = arena.alloc(3u * kDLat * sizeof(float), 256);

    auto append_b1_pass = [&](VkCommandBuffer cb, const MoePipeSet& ps) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const uint64_t ids_bda = b_lids.bda + static_cast<uint64_t>(l * kTopK) * sizeof(uint32_t);
            PcMoe p0{b_lat.bda, b_invs.bda, b_xrot.bda, b_rlog.bda, b_bias.bda, b_dids.bda, b_dwts.bda, 0,
                     0u, 1u, 0u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, ps.p_m0, &p0, sizeof(p0), 1u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoe p2{b_exp.bda, b_xrot.bda, ids_bda, b_act.bda, 0, 0, 0, 0,
                     2u, 1u, 1u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, ps.p_m2_b1, &p2, sizeof(p2), 64u, kTopK, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoe p3{b_exp.bda, b_act.bda, ids_bda, b_par.bda, 0, 0, 0, 0,
                     3u, 1u, 1u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, ps.p_m3_b1, &p3, sizeof(p3), 96u, kTopK, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoe p4{b_par.bda, b_wts.bda, b_out.bda, 0, 0, 0, 0, 0,
                     4u, 1u, 0u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, ps.p_m4, &p4, sizeof(p4), (kDLat / 4u + 127u) / 128u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
    };

    auto append_b3_pass = [&](VkCommandBuffer cb, const MoePipeSet& ps) {
        for (uint32_t l = 0; l < kVerifyLayers; ++l) {
            const uint64_t ids_bda = b_vids.bda + static_cast<uint64_t>(l * 30u) * sizeof(uint32_t);
            PcMoe p1{ids_bda, b_grp.bda, b_meta.bda, b_ind.bda, 0, 0, 0, 0,
                     1u, 3u, 2u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, ps.p_m1, &p1, sizeof(p1), 1u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoe p2{b_exp.bda, b_lat.bda, b_grp.bda, b_act.bda, 0, 0, 0, 0,
                     2u, 3u, 0u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch_indirect(cb, ps.p_m2_v2, &p2, sizeof(p2), b_ind.buffer, b_ind.offset);
            rt.cmd_barrier_compute(cb);
            PcMoe p3{b_exp.bda, b_act.bda, b_grp.bda, b_par.bda, 0, 0, 0, 0,
                     3u, 3u, 0u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch_indirect(cb, ps.p_m3_v2, &p3, sizeof(p3), b_ind.buffer, b_ind.offset + 16u);
            rt.cmd_barrier_compute(cb);
            PcMoe p4{b_par.bda, b_wts.bda, b_out.bda, 0, 0, 0, 0, 0,
                     4u, 3u, 0u, kRoutedScale, kReluClamp, 0u};
            rt.cmd_dispatch(cb, ps.p_m4, &p4, sizeof(p4), (3u * (kDLat / 4u) + 127u) / 128u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(rt.physical_device(), &props);
    if (props.limits.timestampPeriod <= 0.0f) {
        arena.destroy(); cp.destroy(rt); bp.destroy(rt); rt.destroy();
        print_bench_error_json("Device does not expose valid Vulkan timestampPeriod");
        return 2;
    }
    const double ns_to_us = static_cast<double>(props.limits.timestampPeriod) * 1e-3;
    constexpr int kChunkPairs = 7;
    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(3 * kChunkPairs);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(rt.device(), &qpi, nullptr, &qp) != VK_SUCCESS) {
        arena.destroy(); cp.destroy(rt); bp.destroy(rt); rt.destroy();
        print_bench_error_json("vkCreateQueryPool failed");
        return 2;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();
    auto run_paired = [&](int total_pairs, auto&& emit_base, auto&& emit_cand, int warm_passes)
        -> std::vector<std::pair<double, double>> {
        // Continuous warmup CB keeps RDNA 3.5 DPM pinned at peak clock with zero idle gaps.
        const int w_iters = std::max(warm_passes, 30);
        rt.begin_cmd(cb, true);
        for (int w = 0; w < w_iters; ++w) {
            emit_base(cb);
        }
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<std::pair<double, double>> out_pairs;
        out_pairs.reserve(static_cast<size_t>(total_pairs));
        std::vector<uint64_t> ts(static_cast<size_t>(3 * kChunkPairs), 0u);
        for (int off = 0; off < total_pairs; off += kChunkPairs) {
            const int c = std::min(kChunkPairs, total_pairs - off);
            rt.begin_cmd(cb, true);
            vkCmdResetQueryPool(cb, qp, 0u, static_cast<uint32_t>(c * 3));
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 0u);
                if ((gi & 1) == 0) emit_base(cb); else emit_cand(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 1u);
                if ((gi & 1) == 0) emit_cand(cb); else emit_base(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 2u);
            }
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            vkGetQueryPoolResults(
                rt.device(), qp, 0u, static_cast<uint32_t>(c * 3),
                static_cast<size_t>(c * 3) * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                const double d0 = static_cast<double>(ts[q + 1u] - ts[q + 0u]) * ns_to_us;
                const double d1 = static_cast<double>(ts[q + 2u] - ts[q + 1u]) * ns_to_us;
                if ((gi & 1) == 0) out_pairs.emplace_back(d0, d1);
                else out_pairs.emplace_back(d1, d0);
            }
        }
        return out_pairs;
    };

    auto pairs = run_paired(
        pair_count,
        [&](VkCommandBuffer cbuf) { append_b1_pass(cbuf, bp); },
        [&](VkCommandBuffer cbuf) { append_b1_pass(cbuf, cp); },
        warmups);

    auto sec_pairs = run_paired(
        11,
        [&](VkCommandBuffer cbuf) { append_b3_pass(cbuf, bp); },
        [&](VkCommandBuffer cbuf) { append_b3_pass(cbuf, cp); },
        10);
    std::vector<double> sb, sc;
    sb.reserve(sec_pairs.size());
    sc.reserve(sec_pairs.size());
    for (const auto& sp : sec_pairs) { sb.push_back(sp.first); sc.push_back(sp.second); }

    rt.free_command_buffer(cb);
    vkDestroyQueryPool(rt.device(), qp, nullptr);
    arena.destroy();
    cp.destroy(rt);
    bp.destroy(rt);
    rt.destroy();

    const int64_t declared_bytes = static_cast<int64_t>(kLayers * kTopK) * static_cast<int64_t>(kStride3);
    const int64_t declared_flops = static_cast<int64_t>(kLayers * kTopK) * 2LL *
                                   (static_cast<int64_t>(kHExp) * kDLat + static_cast<int64_t>(kDLat) * kHExp);
    print_bench_json(pairs, declared_bytes, declared_flops, compute_median(sb), compute_median(sc));
    return 0;
}

void cpu_mqa_attn(
    const float* qkv,
    uint32_t qkv_stride,
    uint32_t tok_idx,
    const uint16_t* kc,
    const uint16_t* vc,
    const uint32_t* cells,
    uint32_t n_steps,
    uint32_t base_pos,
    uint32_t anc_mask,
    bool tree_mode,
    float scale,
    float* out4096) {
    for (uint32_t h = 0; h < 16u; ++h) {
        const float* q = qkv + static_cast<size_t>(tok_idx) * qkv_stride + h * 256u;
        float m = -1e30f;
        float l = 0.0f;
        float acc[256]{};
        for (uint32_t s = 0; s < n_steps; ++s) {
            uint32_t cell = cells ? cells[s] : s;
            if (tree_mode && cell >= base_pos) {
                uint32_t bit = cell - base_pos;
                if (bit < 32u && ((anc_mask & (1u << bit)) == 0u)) continue;
            }
            const uint16_t* kp = kc + static_cast<size_t>(cell) * 256u;
            const uint16_t* vp = vc + static_cast<size_t>(cell) * 256u;
            float sc = 0.0f;
            for (uint32_t d = 0; d < 256u; ++d) {
                sc += (q[d] * scale) * strix::fp16_to_f32(kp[d]);
            }
            float mn = std::max(m, sc);
            float al = std::exp(m - mn);
            float w = std::exp(sc - mn);
            l = l * al + w;
            for (uint32_t d = 0; d < 256u; ++d) {
                acc[d] = acc[d] * al + w * strix::fp16_to_f32(vp[d]);
            }
            m = mn;
        }
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* o = out4096 + h * 256u;
        for (uint32_t d = 0; d < 256u; ++d) o[d] = acc[d] * inv_l;
    }
}

int run_mqa_parity(const std::string& cand_spv, int seed) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        print_parity_json({}, "VkRuntime init failed: " + err);
        return 2;
    }

    strix::VkComputePipeline p_std = rt.create_pipeline_from_file(cand_spv, sizeof(PcMqa), 32u, {{0, 0u}, {1, 128u}}, &err);
    strix::VkComputePipeline p_sh  = rt.create_pipeline_from_file(cand_spv, sizeof(PcMqa), 32u, {{0, 1u}, {1, 256u}}, &err);
    if (!p_std.valid() || !p_sh.valid()) {
        print_parity_json({}, "MQA pipeline creation failed: " + err);
        rt.destroy_pipeline(p_std);
        rt.destroy_pipeline(p_sh);
        rt.destroy();
        return 2;
    }

    constexpr uint32_t kMaxSeq = 2320u;
    constexpr uint32_t kQkvStride = 4736u;
    constexpr float kScale = 0.0625f;
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<uint16_t> kc_host(static_cast<size_t>(kMaxSeq) * 256u);
    std::vector<uint16_t> vc_host(static_cast<size_t>(kMaxSeq) * 256u);
    std::vector<uint16_t> ik_host(static_cast<size_t>(kMaxSeq) * 128u);
    for (auto& h : kc_host) h = strix::f32_to_fp16(nd(rng));
    for (auto& h : vc_host) h = strix::f32_to_fp16(nd(rng));
    for (auto& h : ik_host) h = strix::f32_to_fp16(nd(rng));

    std::vector<float> qkv(4u * kQkvStride);
    for (float& v : qkv) v = nd(rng);
    std::vector<float> idx_q(512u), idx_w(4u);
    for (float& v : idx_q) v = nd(rng);
    for (float& v : idx_w) v = 0.25f + 0.1f * std::fabs(nd(rng));
    std::vector<float> kw(128u, 1.0f), kb(128u, 0.0f);

    strix::VkMegaArena arena;
    arena.init(&rt, 64ULL << 20, false, false);
    auto b_qkv   = arena.alloc_copy(qkv.data(), qkv.size() * sizeof(float), 256);
    auto b_kc    = arena.alloc_copy(kc_host.data(), kc_host.size() * sizeof(uint16_t), 256);
    auto b_vc    = arena.alloc_copy(vc_host.data(), vc_host.size() * sizeof(uint16_t), 256);
    auto b_ik    = arena.alloc_copy(ik_host.data(), ik_host.size() * sizeof(uint16_t), 256);
    auto b_iq    = arena.alloc_copy(idx_q.data(), idx_q.size() * sizeof(float), 256);
    auto b_iw    = arena.alloc_copy(idx_w.data(), idx_w.size() * sizeof(float), 256);
    auto b_kw    = arena.alloc_copy(kw.data(), kw.size() * sizeof(float), 256);
    auto b_kb    = arena.alloc_copy(kb.data(), kb.size() * sizeof(float), 256);
    auto b_sco   = arena.alloc_host_zeroed(kMaxSeq * sizeof(float), 256);
    auto b_cells = arena.alloc_host_zeroed(2048u * sizeof(uint32_t), 256);
    auto b_scnt  = arena.alloc_host_zeroed(4u * sizeof(uint32_t), 256);
    auto b_spl   = arena.alloc(4u * 16u * 16u * 260u * sizeof(float), 256);
    auto b_out   = arena.alloc_host_zeroed(4u * 4096u * sizeof(float), 256);
    auto b_tree  = arena.alloc_host_zeroed(32u * sizeof(uint32_t), 256);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    std::vector<ShapeMetric> shapes;
    constexpr double kMaxL2 = 2e-3;
    constexpr double kMinCos = 0.9999;

    auto run_mode56_case = [&](const std::string& name, bool is_hidden, uint32_t kv_len) {
        std::vector<float> ref(4096u);
        cpu_mqa_attn(qkv.data(), kQkvStride, 0u, kc_host.data(), vc_host.data(),
                     nullptr, kv_len, kv_len - 1u, 0xFFFFFFFFu, false, kScale, ref.data());
        rt.begin_cmd(cb, true);
        PcMqa m5{b_qkv.bda, b_kc.bda, b_vc.bda, 0, b_spl.bda, 0, 0, 5u, kv_len - 1u, 1u, kQkvStride, 0u, kScale};
        rt.cmd_dispatch(cb, p_std, &m5, sizeof(m5), 16u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMqa m6{0, 0, 0, 0, b_out.bda, b_spl.bda, 0, 6u, kv_len - 1u, 1u, kQkvStride, 0u, 0.0f};
        rt.cmd_dispatch(cb, p_std, &m6, sizeof(m6), 16u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        shapes.push_back(compare_vectors(name, is_hidden, ref.data(),
                                         static_cast<const float*>(b_out.host_ptr), 4096u, kMaxL2, kMinCos));
    };

    // Visible 1: kvLen=169 Mode 5+6
    run_mode56_case("mqa_kv169_mode5_6", false, 169u);

    // Visible 2: kvLen=256 Mode 3 USE_SHARED_KV=1 B=4 (start_pos=252 -> tok 0..3 see kvLen 253..256)
    {
        constexpr uint32_t kStart = 252u;
        constexpr uint32_t kB = 4u;
        std::vector<float> ref(kB * 4096u);
        for (uint32_t t = 0; t < kB; ++t) {
            cpu_mqa_attn(qkv.data(), kQkvStride, t, kc_host.data(), vc_host.data(),
                         nullptr, kStart + t + 1u, kStart, 0xFFFFFFFFu, false, kScale, ref.data() + t * 4096u);
        }
        rt.begin_cmd(cb, true);
        PcMqa sh3{b_qkv.bda, b_kc.bda, b_vc.bda, 0, b_out.bda, 0, 0, 3u, kStart, kB, kQkvStride, 0u, kScale};
        rt.cmd_dispatch(cb, p_sh, &sh3, sizeof(sh3), kB * 2u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        shapes.push_back(compare_vectors("mqa_kv256_shared_b4", false, ref.data(),
                                         static_cast<const float*>(b_out.host_ptr), kB * 4096u, kMaxL2, kMinCos));
    }

    // Hidden: odd/prime kvLens (17, 513, 1537)
    run_mode56_case("hidden_mqa_kv17_mode5_6",   true, 17u);
    run_mode56_case("hidden_mqa_kv513_mode5_6",  true, 513u);
    run_mode56_case("hidden_mqa_kv1537_mode5_6", true, 1537u);

    // Hidden: sparse > 2048 (kvLen=2309) Mode 1 + Mode 2 + Mode 5+6 vs exact Top-2048 CPU ref
    {
        constexpr uint32_t kKv = 2309u;
        rt.begin_cmd(cb, true);
        PcMqa m1{b_iq.bda, b_ik.bda, 0, b_iw.bda, b_sco.bda, 0, 0, 1u, kKv - 1u, 1u, kMaxSeq, 0u, 1.0f};
        rt.cmd_dispatch(cb, p_std, &m1, sizeof(m1), (kKv + 3u) / 4u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMqa m2{0, 0, b_scnt.bda, 0, b_sco.bda, b_cells.bda, 0, 2u, kKv - 1u, 1u, kMaxSeq, 0u, 0.0f};
        rt.cmd_dispatch(cb, p_std, &m2, sizeof(m2), 1u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMqa m5{b_qkv.bda, b_kc.bda, b_vc.bda, b_cells.bda, b_spl.bda, b_scnt.bda, 0, 5u, kKv - 1u, 1u, kQkvStride, 0u, kScale};
        rt.cmd_dispatch(cb, p_std, &m5, sizeof(m5), 16u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMqa m6{0, 0, 0, 0, b_out.bda, b_spl.bda, 0, 6u, kKv - 1u, 1u, kQkvStride, 0u, 0.0f};
        rt.cmd_dispatch(cb, p_std, &m6, sizeof(m6), 16u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        // Compute CPU exact Top-2048 reference
        std::vector<std::pair<float, uint32_t>> cpu_scores;
        cpu_scores.reserve(kKv);
        for (uint32_t pos = 0; pos < kKv; ++pos) {
            float total = 0.0f;
            for (uint32_t h = 0; h < 4u; ++h) {
                float qk = 0.0f;
                for (uint32_t d = 0; d < 128u; ++d) {
                    qk += idx_q[h * 128u + d] * strix::fp16_to_f32(ik_host[pos * 128u + d]);
                }
                total += std::max(qk, 0.0f) * idx_w[h];
            }
            cpu_scores.emplace_back(total, pos);
        }
        std::sort(cpu_scores.begin(), cpu_scores.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<uint32_t> top_cells(2048u);
        for (uint32_t i = 0; i < 2048u; ++i) top_cells[i] = cpu_scores[i].second;

        std::vector<float> ref(4096u);
        cpu_mqa_attn(qkv.data(), kQkvStride, 0u, kc_host.data(), vc_host.data(),
                     top_cells.data(), 2048u, kKv - 1u, 0xFFFFFFFFu, false, kScale, ref.data());
        const uint32_t got_cnt = static_cast<const uint32_t*>(b_scnt.host_ptr)[0];
        ShapeMetric sm = compare_vectors("hidden_mqa_kv2309_sparse_top2048", true, ref.data(),
                                         static_cast<const float*>(b_out.host_ptr), 4096u, kMaxL2, kMinCos);
        if (got_cnt != 2048u) {
            sm.passed = false;
            sm.error_msg = "Mode 2 sel_count expected 2048, got " + std::to_string(got_cnt);
        }
        shapes.push_back(std::move(sm));
    }

    // Hidden: Tree-3 verify (ancMask in ctrl[16..18]) + Mode 4 compaction + Mode 5+6 parity
    {
        auto b_kcb = arena.alloc_copy(kc_host.data(), 200u * 256u * sizeof(uint16_t), 256);
        auto b_vcb = arena.alloc_copy(vc_host.data(), 200u * 256u * sizeof(uint16_t), 256);
        auto b_ikb = arena.alloc_copy(ik_host.data(), 200u * 128u * sizeof(uint16_t), 256);
        auto* tm = static_cast<uint32_t*>(b_tree.host_ptr);
        std::memset(tm, 0, 32u * sizeof(uint32_t));
        // ancMask at [16..18]: root=0b001, branchA=0b011, branchB=0b101
        tm[16] = 1u; tm[17] = 3u; tm[18] = 5u;

        // Clear sel_count so Mode 3/5 are dense
        static_cast<uint32_t*>(b_scnt.host_ptr)[0] = 0u;
        constexpr uint32_t kStart = 170u;

        rt.begin_cmd(cb, true);
        PcMqa tb0{b_qkv.bda, b_kcb.bda, b_vcb.bda, b_ikb.bda, b_kw.bda, b_kb.bda, b_tree.bda, 0u, kStart, 3u, kQkvStride, 4u, 1e-6f};
        rt.cmd_dispatch(cb, p_std, &tb0, sizeof(tb0), 3u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMqa tb3{b_qkv.bda, b_kcb.bda, b_vcb.bda, 0, b_out.bda, 0, b_tree.bda, 3u, kStart, 3u, kQkvStride, 4u, kScale};
        rt.cmd_dispatch(cb, p_std, &tb3, sizeof(tb3), 3u * 16u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<float> y_tree2(4096u);
        std::memcpy(y_tree2.data(), static_cast<const float*>(b_out.host_ptr) + 2u * 4096u, 4096u * sizeof(float));

        // Compact [0, 2] -> slot 170, 171 and run Mode 5+6 at slot 171
        tm[0] = 0u; tm[1] = 2u;
        rt.begin_cmd(cb, true);
        PcMqa comp{0, b_kcb.bda, b_vcb.bda, b_ikb.bda, 0, 0, b_tree.bda, 4u, kStart, 2u, kQkvStride, 0u, 0.0f};
        rt.cmd_dispatch(cb, p_std, &comp, sizeof(comp), 1u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        const uint64_t q2 = b_qkv.bda + 2ULL * kQkvStride * sizeof(float);
        PcMqa cm5{q2, b_kcb.bda, b_vcb.bda, 0, b_spl.bda, 0, 0, 5u, kStart + 1u, 1u, kQkvStride, 0u, kScale};
        rt.cmd_dispatch(cb, p_std, &cm5, sizeof(cm5), 16u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMqa cm6{0, 0, 0, 0, b_out.bda, b_spl.bda, 0, 6u, kStart + 1u, 1u, kQkvStride, 0u, 0.0f};
        rt.cmd_dispatch(cb, p_std, &cm6, sizeof(cm6), 16u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        shapes.push_back(compare_vectors("hidden_mqa_tree3_compact_m4_m5_m6", true, y_tree2.data(),
                                         static_cast<const float*>(b_out.host_ptr), 4096u, 1e-4, 0.99999));
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(p_std);
    rt.destroy_pipeline(p_sh);
    rt.destroy();

    print_parity_json(shapes);
    for (const auto& s : shapes) if (!s.passed) return 2;
    return 0;
}

int run_mqa_benchmark(const std::string& base_spv, const std::string& cand_spv, int warmups, int pair_count) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        print_bench_error_json("VkRuntime init failed: " + err);
        return 2;
    }

    strix::VkComputePipeline bp_std = rt.create_pipeline_from_file(base_spv, sizeof(PcMqa), 32u, {{0, 0u}, {1, 128u}}, &err);
    strix::VkComputePipeline bp_sh  = rt.create_pipeline_from_file(base_spv, sizeof(PcMqa), 32u, {{0, 1u}, {1, 256u}}, &err);
    strix::VkComputePipeline cp_std = rt.create_pipeline_from_file(cand_spv, sizeof(PcMqa), 32u, {{0, 0u}, {1, 128u}}, &err);
    strix::VkComputePipeline cp_sh  = rt.create_pipeline_from_file(cand_spv, sizeof(PcMqa), 32u, {{0, 1u}, {1, 256u}}, &err);
    if (!bp_std.valid() || !bp_sh.valid() || !cp_std.valid() || !cp_sh.valid()) {
        print_bench_error_json("MQA benchmark pipeline creation failed: " + err);
        rt.destroy_pipeline(bp_std); rt.destroy_pipeline(bp_sh);
        rt.destroy_pipeline(cp_std); rt.destroy_pipeline(cp_sh);
        rt.destroy();
        return 2;
    }

    // 24 distinct FP16 K/V caches at kvLen=2048 -> 48.0 MiB (50,331,648 B)
    constexpr uint32_t kNumCaches = 24u;
    constexpr uint32_t kKvLen = 2048u;
    constexpr uint32_t kQkvStride = 4736u;
    constexpr float kScale = 0.0625f;
    const size_t one_cache_bytes = static_cast<size_t>(kKvLen) * 256u * sizeof(uint16_t);

    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<uint16_t> kc_all(static_cast<size_t>(kNumCaches) * kKvLen * 256u);
    std::vector<uint16_t> vc_all(static_cast<size_t>(kNumCaches) * kKvLen * 256u);
    for (auto& h : kc_all) h = strix::f32_to_fp16(nd(rng));
    for (auto& h : vc_all) h = strix::f32_to_fp16(nd(rng));

    std::vector<float> q_all(std::max(kNumCaches, 8u) * kQkvStride);
    for (float& v : q_all) v = nd(rng);

    strix::VkMegaArena arena;
    arena.init(&rt, 128ULL << 20, false, false);
    auto b_kc  = arena.alloc_copy(kc_all.data(), kc_all.size() * sizeof(uint16_t), 256);
    auto b_vc  = arena.alloc_copy(vc_all.data(), vc_all.size() * sizeof(uint16_t), 256);
    auto b_q   = arena.alloc_copy(q_all.data(), q_all.size() * sizeof(float), 256);
    auto b_spl = arena.alloc(16u * 16u * 260u * sizeof(float), 256);
    auto b_out = arena.alloc(8u * 4096u * sizeof(float), 256);

    auto append_m56_pass = [&](VkCommandBuffer cb, const strix::VkComputePipeline& ps) {
        for (uint32_t c = 0; c < kNumCaches; ++c) {
            const uint64_t kc_bda = b_kc.bda + static_cast<uint64_t>(c) * one_cache_bytes;
            const uint64_t vc_bda = b_vc.bda + static_cast<uint64_t>(c) * one_cache_bytes;
            const uint64_t q_bda  = b_q.bda  + static_cast<uint64_t>(c) * kQkvStride * sizeof(float);
            PcMqa m5{q_bda, kc_bda, vc_bda, 0, b_spl.bda, 0, 0, 5u, kKvLen - 1u, 1u, kQkvStride, 0u, kScale};
            rt.cmd_dispatch(cb, ps, &m5, sizeof(m5), 16u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcMqa m6{0, 0, 0, 0, b_out.bda, b_spl.bda, 0, 6u, kKvLen - 1u, 1u, kQkvStride, 0u, 0.0f};
            rt.cmd_dispatch(cb, ps, &m6, sizeof(m6), 16u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
    };

    auto append_prefill_pass = [&](VkCommandBuffer cb, const strix::VkComputePipeline& ps) {
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint64_t kc_bda = b_kc.bda + static_cast<uint64_t>(c) * one_cache_bytes;
            const uint64_t vc_bda = b_vc.bda + static_cast<uint64_t>(c) * one_cache_bytes;
            PcMqa sh3{b_q.bda, kc_bda, vc_bda, 0, b_out.bda, 0, 0, 3u, 1024u - 8u, 8u, kQkvStride, 0u, kScale};
            rt.cmd_dispatch(cb, ps, &sh3, sizeof(sh3), 16u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(rt.physical_device(), &props);
    if (props.limits.timestampPeriod <= 0.0f) {
        arena.destroy();
        rt.destroy_pipeline(bp_std); rt.destroy_pipeline(bp_sh);
        rt.destroy_pipeline(cp_std); rt.destroy_pipeline(cp_sh);
        rt.destroy();
        print_bench_error_json("Device does not expose valid Vulkan timestampPeriod");
        return 2;
    }
    const double ns_to_us = static_cast<double>(props.limits.timestampPeriod) * 1e-3;
    constexpr int kChunkPairs = 7;
    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(3 * kChunkPairs);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(rt.device(), &qpi, nullptr, &qp) != VK_SUCCESS) {
        arena.destroy();
        rt.destroy_pipeline(bp_std); rt.destroy_pipeline(bp_sh);
        rt.destroy_pipeline(cp_std); rt.destroy_pipeline(cp_sh);
        rt.destroy();
        print_bench_error_json("vkCreateQueryPool failed");
        return 2;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();
    auto run_paired = [&](int total_pairs, auto&& emit_base, auto&& emit_cand, int warm_passes)
        -> std::vector<std::pair<double, double>> {
        const int w_iters = std::max(warm_passes, 30);
        rt.begin_cmd(cb, true);
        for (int w = 0; w < w_iters; ++w) {
            emit_base(cb);
        }
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<std::pair<double, double>> out_pairs;
        out_pairs.reserve(static_cast<size_t>(total_pairs));
        std::vector<uint64_t> ts(static_cast<size_t>(3 * kChunkPairs), 0u);
        for (int off = 0; off < total_pairs; off += kChunkPairs) {
            const int c = std::min(kChunkPairs, total_pairs - off);
            rt.begin_cmd(cb, true);
            vkCmdResetQueryPool(cb, qp, 0u, static_cast<uint32_t>(c * 3));
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 0u);
                if ((gi & 1) == 0) emit_base(cb); else emit_cand(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 1u);
                if ((gi & 1) == 0) emit_cand(cb); else emit_base(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 2u);
            }
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            vkGetQueryPoolResults(
                rt.device(), qp, 0u, static_cast<uint32_t>(c * 3),
                static_cast<size_t>(c * 3) * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                const double d0 = static_cast<double>(ts[q + 1u] - ts[q + 0u]) * ns_to_us;
                const double d1 = static_cast<double>(ts[q + 2u] - ts[q + 1u]) * ns_to_us;
                if ((gi & 1) == 0) out_pairs.emplace_back(d0, d1);
                else out_pairs.emplace_back(d1, d0);
            }
        }
        return out_pairs;
    };

    auto pairs = run_paired(
        pair_count,
        [&](VkCommandBuffer cbuf) { append_m56_pass(cbuf, bp_std); },
        [&](VkCommandBuffer cbuf) { append_m56_pass(cbuf, cp_std); },
        warmups);

    auto sec_pairs = run_paired(
        11,
        [&](VkCommandBuffer cbuf) { append_prefill_pass(cbuf, bp_sh); },
        [&](VkCommandBuffer cbuf) { append_prefill_pass(cbuf, cp_sh); },
        10);
    std::vector<double> sb, sc;
    sb.reserve(sec_pairs.size());
    sc.reserve(sec_pairs.size());
    for (const auto& sp : sec_pairs) { sb.push_back(sp.first); sc.push_back(sp.second); }

    rt.free_command_buffer(cb);
    vkDestroyQueryPool(rt.device(), qp, nullptr);
    arena.destroy();
    rt.destroy_pipeline(bp_std); rt.destroy_pipeline(bp_sh);
    rt.destroy_pipeline(cp_std); rt.destroy_pipeline(cp_sh);
    rt.destroy();

    const int64_t declared_bytes = static_cast<int64_t>(kNumCaches) * 2LL * static_cast<int64_t>(one_cache_bytes) +
                                   static_cast<int64_t>(kNumCaches) * 4096LL * 4LL * 2LL;
    const int64_t declared_flops = static_cast<int64_t>(kNumCaches) * 16LL * static_cast<int64_t>(kKvLen) * 256LL * 4LL;
    print_bench_json(pairs, declared_bytes, declared_flops, compute_median(sb), compute_median(sc));
    return 0;
}

// ============================================================================
// gemv_q8_0.comp & lm_head_extrema.comp (Non-MoE trunk Q8_0 + LM Head probes)
// ============================================================================

void fill_random_q8_0(uint8_t* dst, uint32_t rows, uint32_t K, std::mt19937& rng) {
    const uint32_t nb32 = K >> 5;
    std::uniform_real_distribution<float> sc_dist(0.005f, 0.03f);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb32; ++b) {
            uint8_t* blk = dst + (static_cast<size_t>(r) * nb32 + b) * 34u;
            uint16_t d = strix::f32_to_fp16(sc_dist(rng));
            std::memcpy(blk, &d, 2);
            auto* qs = reinterpret_cast<int8_t*>(blk + 2);
            for (uint32_t i = 0; i < 32u; ++i) qs[i] = static_cast<int8_t>(q_dist(rng));
        }
    }
}

void fill_random_q6_k(uint8_t* dst, uint32_t rows, uint32_t K, std::mt19937& rng) {
    const uint32_t nb = K >> 8;
    std::uniform_real_distribution<float> d_dist(0.002f, 0.01f);
    std::uniform_int_distribution<int> sc_dist(-15, 15);
    std::uniform_int_distribution<uint32_t> u8(0u, 255u);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            uint8_t* blk = dst + (static_cast<size_t>(r) * nb + b) * 210u;
            for (uint32_t i = 0; i < 128u; ++i) blk[i] = static_cast<uint8_t>(u8(rng));       // ql
            for (uint32_t i = 0; i < 64u; ++i)  blk[128u + i] = static_cast<uint8_t>(u8(rng)); // qh
            auto* sc = reinterpret_cast<int8_t*>(blk + 192u);
            for (uint32_t i = 0; i < 16u; ++i) sc[i] = static_cast<int8_t>(sc_dist(rng));
            uint16_t d = strix::f32_to_fp16(d_dist(rng));
            std::memcpy(blk + 208u, &d, 2);
        }
    }
}

void cpu_gemv_q8_0_ref(
    const uint8_t* w, const float* x, float* y,
    uint32_t K, uint32_t N, uint32_t B, bool accumulate) {
    const uint32_t nb32 = K >> 5;
    for (uint32_t bi = 0; bi < B; ++bi) {
        const float* xb = x + static_cast<size_t>(bi) * K;
        float* yb = y + static_cast<size_t>(bi) * N;
        for (uint32_t row = 0; row < N; ++row) {
            double acc = accumulate ? static_cast<double>(yb[row]) : 0.0;
            for (uint32_t b = 0; b < nb32; ++b) {
                const uint8_t* blk = w + (static_cast<size_t>(row) * nb32 + b) * 34u;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const double d = static_cast<double>(strix::fp16_to_f32(dh));
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                double s = 0.0;
                for (uint32_t i = 0; i < 32u; ++i) {
                    s += static_cast<double>(qs[i]) * static_cast<double>(xb[b * 32u + i]);
                }
                acc += d * s;
            }
            yb[row] = static_cast<float>(acc);
        }
    }
}

void cpu_gemv_q6_k_ref(
    const uint8_t* w, const float* x, float* y,
    uint32_t K, uint32_t N, uint32_t B) {
    const uint32_t nb = K >> 8;
    for (uint32_t bi = 0; bi < B; ++bi) {
        const float* xb = x + static_cast<size_t>(bi) * K;
        float* yb = y + static_cast<size_t>(bi) * N;
        for (uint32_t row = 0; row < N; ++row) {
            double acc = 0.0;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = w + (static_cast<size_t>(row) * nb + b) * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128u;
                const auto* sc = reinterpret_cast<const int8_t*>(blk + 192u);
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 208u, 2);
                const double d = static_cast<double>(strix::fp16_to_f32(dh));
                const float* xblk = xb + b * 256u;
                for (uint32_t n = 0; n < 2u; ++n) {
                    const uint8_t* qln = ql + n * 64u;
                    const uint8_t* qhn = qh + n * 32u;
                    const int8_t* scn = sc + n * 8u;
                    const float* xn = xblk + n * 128u;
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const int is = static_cast<int>(l >> 4);
                        const int q1 = static_cast<int>((qln[l +  0u] & 0x0Fu) | (((qhn[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((qln[l + 32u] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((qln[l +  0u] >> 4)    | (((qhn[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((qln[l + 32u] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32;
                        acc += d * static_cast<double>(scn[is + 0]) * static_cast<double>(q1) * static_cast<double>(xn[l +  0u]);
                        acc += d * static_cast<double>(scn[is + 2]) * static_cast<double>(q2) * static_cast<double>(xn[l + 32u]);
                        acc += d * static_cast<double>(scn[is + 4]) * static_cast<double>(q3) * static_cast<double>(xn[l + 64u]);
                        acc += d * static_cast<double>(scn[is + 6]) * static_cast<double>(q4) * static_cast<double>(xn[l + 96u]);
                    }
                }
            }
            yb[row] = static_cast<float>(acc);
        }
    }
}

int run_gemv_q8_0_parity(const std::string& cand_spv, int seed) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_parity_json({}, err); return 2; }
    strix::VkComputePipeline p_b1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvQ), 32u, {{0, 1u}, {1, 0u}}, &err);
    strix::VkComputePipeline p_b3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvQ), 32u, {{0, 3u}, {1, 0u}}, &err);
    if (!p_b1.valid() || !p_b3.valid()) {
        rt.destroy_pipeline(p_b1); rt.destroy_pipeline(p_b3); rt.destroy();
        print_parity_json({}, err.empty() ? "Failed to create gemv_q8_0 pipeline" : err);
        return 2;
    }

    struct Case { const char* name; bool hidden; uint32_t N; uint32_t K; uint32_t B; bool acc; };
    const Case cases[] = {
        {"gemv_q80_b1_256x1024",         false, 256u, 1024u, 1u, false},
        {"gemv_q80_b3_256x1024",         false, 256u, 1024u, 3u, false},
        {"hidden_gemv_q80_b1_197x1024",  true,  197u, 1024u, 1u, false},
        {"hidden_gemv_q80_b3_389x2048",  true,  389u, 2048u, 3u, false},
        {"hidden_gemv_q80_b2_389x2048",  true,  389u, 2048u, 2u, false},
        {"hidden_gemv_q80_b1_acc_512",   true,  512u,  512u, 1u, true},
    };

    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    strix::VkMegaArena arena;
    arena.init(&rt, 64ull * 1024ull * 1024ull, false, false);
    VkCommandBuffer cb = rt.alloc_command_buffer();
    std::vector<ShapeMetric> results;

    for (const auto& cs : cases) {
        const size_t w_bytes = static_cast<size_t>(cs.N) * (cs.K >> 5) * 34u;
        std::vector<uint8_t> w_host(w_bytes);
        fill_random_q8_0(w_host.data(), cs.N, cs.K, rng);
        std::vector<float> x_host(static_cast<size_t>(cs.B) * cs.K);
        for (auto& v : x_host) v = nd(rng);
        std::vector<float> y_init(static_cast<size_t>(cs.B) * cs.N, 0.0f);
        if (cs.acc) {
            for (auto& v : y_init) v = nd(rng);
        }
        std::vector<float> y_ref = y_init;
        cpu_gemv_q8_0_ref(w_host.data(), x_host.data(), y_ref.data(), cs.K, cs.N, cs.B, cs.acc);

        auto bw = arena.alloc_copy(w_host.data(), w_host.size(), 256);
        auto bx = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
        auto by = arena.alloc_copy(y_init.data(), y_init.size() * sizeof(float), 256);

        PcGemvQ pc{bw.bda, bx.bda, 0ul, by.bda, cs.K, cs.N, cs.B, cs.acc ? 1u : 0u};
        const auto& pipe = (cs.B == 1u) ? p_b1 : p_b3;
        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (cs.N + 3u) >> 2, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<float> y_got(y_ref.size(), 0.0f);
        std::memcpy(y_got.data(), by.host_ptr, y_got.size() * sizeof(float));
        results.push_back(compare_vectors(cs.name, cs.hidden, y_ref.data(), y_got.data(), y_got.size(), 1e-4, 0.999999));
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(p_b1); rt.destroy_pipeline(p_b3);
    rt.destroy();
    print_parity_json(results);
    for (const auto& s : results) if (!s.passed) return 1;
    return 0;
}

int run_gemv_q8_0_benchmark(const std::string& base_spv, const std::string& cand_spv, int warmups, int pair_count) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_bench_error_json(err); return 2; }
    auto bp1 = rt.create_pipeline_from_file(base_spv, sizeof(PcGemvQ), 32u, {{0, 1u}, {1, 0u}}, &err);
    auto bp3 = rt.create_pipeline_from_file(base_spv, sizeof(PcGemvQ), 32u, {{0, 3u}, {1, 0u}}, &err);
    auto cp1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvQ), 32u, {{0, 1u}, {1, 0u}}, &err);
    auto cp3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvQ), 32u, {{0, 3u}, {1, 0u}}, &err);
    if (!bp1.valid() || !bp3.valid() || !cp1.valid() || !cp3.valid()) {
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
        rt.destroy();
        print_bench_error_json(err.empty() ? "Failed to create gemv_q8_0 benchmark pipelines" : err);
        return 2;
    }

    // 4 rotating Q8_0 slabs of N=4096, K=3072 -> 51.0 MiB (> 16 MiB LLC)
    constexpr uint32_t kN = 4096u, kK = 3072u, kSlabs = 4u;
    const size_t one_w_bytes = static_cast<size_t>(kN) * (kK >> 5) * 34u;
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> w_all(kSlabs * one_w_bytes);
    for (uint32_t s = 0; s < kSlabs; ++s) fill_random_q8_0(w_all.data() + s * one_w_bytes, kN, kK, rng);
    std::vector<float> x_host(3u * kK);
    for (auto& v : x_host) v = nd(rng);

    strix::VkMegaArena arena;
    arena.init(&rt, w_all.size() + 8ull * 1024ull * 1024ull, false, false);
    auto bw = arena.alloc_copy(w_all.data(), w_all.size(), 256);
    auto bx = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
    auto by = arena.alloc(3u * kN * sizeof(float), 256);

    auto append_pass = [&](VkCommandBuffer cb, const strix::VkComputePipeline& p, uint32_t B) {
        for (uint32_t s = 0; s < kSlabs; ++s) {
            PcGemvQ pc{bw.bda + static_cast<uint64_t>(s) * one_w_bytes, bx.bda, 0ul, by.bda, kK, kN, B, 0u};
            rt.cmd_dispatch(cb, p, &pc, sizeof(pc), (kN + 3u) >> 2, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(rt.physical_device(), &props);
    if (props.limits.timestampPeriod <= 0.0f) {
        arena.destroy();
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
        rt.destroy();
        print_bench_error_json("Device does not expose valid Vulkan timestampPeriod");
        return 2;
    }
    const double ns_to_us = static_cast<double>(props.limits.timestampPeriod) * 1e-3;
    constexpr int kChunkPairs = 7;
    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(3 * kChunkPairs);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(rt.device(), &qpi, nullptr, &qp) != VK_SUCCESS) {
        arena.destroy();
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
        rt.destroy();
        print_bench_error_json("vkCreateQueryPool failed");
        return 2;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();
    auto run_paired = [&](int total_pairs, auto&& emit_base, auto&& emit_cand, int warm_passes)
        -> std::vector<std::pair<double, double>> {
        const int w_iters = std::max(warm_passes, 30);
        rt.begin_cmd(cb, true);
        for (int w = 0; w < w_iters; ++w) emit_base(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<std::pair<double, double>> out_pairs;
        out_pairs.reserve(static_cast<size_t>(total_pairs));
        std::vector<uint64_t> ts(static_cast<size_t>(3 * kChunkPairs), 0u);
        for (int off = 0; off < total_pairs; off += kChunkPairs) {
            const int c = std::min(kChunkPairs, total_pairs - off);
            rt.begin_cmd(cb, true);
            vkCmdResetQueryPool(cb, qp, 0u, static_cast<uint32_t>(c * 3));
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 0u);
                if ((gi & 1) == 0) emit_base(cb); else emit_cand(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 1u);
                if ((gi & 1) == 0) emit_cand(cb); else emit_base(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 2u);
            }
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);
            vkGetQueryPoolResults(
                rt.device(), qp, 0u, static_cast<uint32_t>(c * 3),
                static_cast<size_t>(c * 3) * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                const double d0 = static_cast<double>(ts[q + 1u] - ts[q + 0u]) * ns_to_us;
                const double d1 = static_cast<double>(ts[q + 2u] - ts[q + 1u]) * ns_to_us;
                if ((gi & 1) == 0) out_pairs.emplace_back(d0, d1);
                else out_pairs.emplace_back(d1, d0);
            }
        }
        return out_pairs;
    };

    auto pairs = run_paired(
        pair_count,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp1, 1u); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp1, 1u); },
        warmups);
    auto sec_pairs = run_paired(
        11,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp3, 3u); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp3, 3u); },
        10);
    std::vector<double> sb, sc;
    for (const auto& sp : sec_pairs) { sb.push_back(sp.first); sc.push_back(sp.second); }

    rt.free_command_buffer(cb);
    vkDestroyQueryPool(rt.device(), qp, nullptr);
    arena.destroy();
    rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
    rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
    rt.destroy();

    const int64_t declared_bytes = static_cast<int64_t>(kSlabs) * static_cast<int64_t>(one_w_bytes) +
                                   static_cast<int64_t>(kSlabs) * static_cast<int64_t>(kK + kN) * 4LL;
    const int64_t declared_flops = static_cast<int64_t>(kSlabs) * 2LL * static_cast<int64_t>(kN) * static_cast<int64_t>(kK);
    print_bench_json(pairs, declared_bytes, declared_flops, compute_median(sb), compute_median(sc));
    return 0;
}

int run_lm_head_extrema_parity(const std::string& cand_spv, int seed) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_parity_json({}, err); return 2; }
    auto p_q6_b1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 2u}, {2, 0u}}, &err);
    auto p_q6_b3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 3u}, {1, 2u}, {2, 0u}}, &err);
    auto p_q8_b1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 3u}, {2, 0u}}, &err);
    auto p_q8_b3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 3u}, {1, 3u}, {2, 0u}}, &err);
    auto p_s2    = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 2u}, {2, 1u}}, &err);
    if (!p_q6_b1.valid() || !p_q6_b3.valid() || !p_q8_b1.valid() || !p_q8_b3.valid() || !p_s2.valid()) {
        rt.destroy_pipeline(p_q6_b1); rt.destroy_pipeline(p_q6_b3);
        rt.destroy_pipeline(p_q8_b1); rt.destroy_pipeline(p_q8_b3);
        rt.destroy_pipeline(p_s2);
        rt.destroy();
        print_parity_json({}, err.empty() ? "Failed to create lm_head_extrema pipeline" : err);
        return 2;
    }

    struct Case { const char* name; bool hidden; uint32_t qtype; uint32_t V; uint32_t K; uint32_t B; bool tie; };
    const Case cases[] = {
        {"lm_q80_b1_256x1024",           false, 3u,  256u, 1024u, 1u, false},
        {"lm_q80_b3_256x1024",           false, 3u,  256u, 1024u, 3u, false},
        {"lm_q6k_b1_256x1024",           false, 2u,  256u, 1024u, 1u, false},
        {"hidden_lm_q80_b1_317x1024",    true,  3u,  317u, 1024u, 1u, false},
        {"hidden_lm_q80_b3_1021x2048",   true,  3u, 1021u, 2048u, 3u, false},
        {"hidden_lm_q6k_b3_317x1024",    true,  2u,  317u, 1024u, 3u, false},
        {"hidden_lm_q80_tiebreak_193",   true,  3u,  193u, 1024u, 1u, true},
    };

    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    strix::VkMegaArena arena;
    arena.init(&rt, 64ull * 1024ull * 1024ull, false, false);
    VkCommandBuffer cb = rt.alloc_command_buffer();
    std::vector<ShapeMetric> results;

    for (const auto& cs : cases) {
        const size_t row_bytes = (cs.qtype == 2u) ? (static_cast<size_t>(cs.K >> 8) * 210u)
                                                  : (static_cast<size_t>(cs.K >> 5) * 34u);
        std::vector<uint8_t> w_host(static_cast<size_t>(cs.V) * row_bytes);
        if (cs.qtype == 2u) fill_random_q6_k(w_host.data(), cs.V, cs.K, rng);
        else fill_random_q8_0(w_host.data(), cs.V, cs.K, rng);
        if (cs.tie && cs.V > 130u) {
            // Copy row 17 to row 129 to verify smallest-index tie-breaking across chunks.
            std::memcpy(w_host.data() + 129u * row_bytes, w_host.data() + 17u * row_bytes, row_bytes);
        }

        std::vector<float> x_host(static_cast<size_t>(cs.B) * cs.K);
        for (auto& v : x_host) v = nd(rng);
        std::vector<float> logits_ref(static_cast<size_t>(cs.B) * cs.V, 0.0f);
        if (cs.qtype == 2u) cpu_gemv_q6_k_ref(w_host.data(), x_host.data(), logits_ref.data(), cs.K, cs.V, cs.B);
        else cpu_gemv_q8_0_ref(w_host.data(), x_host.data(), logits_ref.data(), cs.K, cs.V, cs.B, false);

        if (cs.tie && cs.V > 130u) {
            // Scale rows 17 and 129? Instead make row 17 match the CPU argmax row so tie is strictly the global max.
            uint32_t best_r = 0u;
            for (uint32_t r = 1u; r < cs.V; ++r) {
                if (logits_ref[r] > logits_ref[best_r]) best_r = r;
            }
            const uint32_t target_hi = (best_r < 129u) ? 129u : 17u;
            if (target_hi != best_r) {
                std::memcpy(w_host.data() + target_hi * row_bytes, w_host.data() + best_r * row_bytes, row_bytes);
                logits_ref[target_hi] = logits_ref[best_r];
            }
        }

        const uint32_t n_chunks = (cs.V + 63u) >> 6;
        auto bw = arena.alloc_copy(w_host.data(), w_host.size(), 256);
        auto bx = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
        auto bl = arena.alloc(logits_ref.size() * sizeof(float), 256);
        auto bcv = arena.alloc(static_cast<size_t>(cs.B) * n_chunks * sizeof(float), 256);
        auto bci = arena.alloc(static_cast<size_t>(cs.B) * n_chunks * sizeof(uint32_t), 256);
        auto boi = arena.alloc(static_cast<size_t>(cs.B) * sizeof(uint32_t), 256);
        auto bov = arena.alloc(static_cast<size_t>(cs.B) * sizeof(float), 256);

        PcLmExtrema pc{bw.bda, bx.bda, bl.bda, bcv.bda, bci.bda, boi.bda, bov.bda, cs.K, cs.V, cs.B, n_chunks};
        const auto& s1 = (cs.qtype == 2u) ? ((cs.B == 1u) ? p_q6_b1 : p_q6_b3)
                                          : ((cs.B == 1u) ? p_q8_b1 : p_q8_b3);
        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, s1, &pc, sizeof(pc), n_chunks, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        rt.cmd_dispatch(cb, p_s2, &pc, sizeof(pc), cs.B, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<float> logits_got(logits_ref.size(), 0.0f);
        std::memcpy(logits_got.data(), bl.host_ptr, logits_got.size() * sizeof(float));
        ShapeMetric m = compare_vectors(cs.name, cs.hidden, logits_ref.data(), logits_got.data(), logits_got.size(), 1e-4, 0.999999);

        // Verify exact argmax token ID (smallest-index tie-break) on GPU matches logits_got argmax AND CPU argmax.
        std::vector<uint32_t> out_ids(cs.B, 0xFFFFFFFFu);
        std::vector<float> out_vals(cs.B, 0.0f);
        std::memcpy(out_ids.data(), boi.host_ptr, cs.B * sizeof(uint32_t));
        std::memcpy(out_vals.data(), bov.host_ptr, cs.B * sizeof(float));
        for (uint32_t bi = 0; bi < cs.B && m.passed; ++bi) {
            float ref_v = -3.402823466e+38f;
            uint32_t ref_i = 0xFFFFFFFFu;
            for (uint32_t r = 0; r < cs.V; ++r) {
                float gv = logits_got[static_cast<size_t>(bi) * cs.V + r];
                if (gv > ref_v || (gv == ref_v && r < ref_i)) {
                    ref_v = gv;
                    ref_i = r;
                }
            }
            if (out_ids[bi] != ref_i || out_vals[bi] != ref_v) {
                m.passed = false;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "shape %s argmax mismatch b=%u: got=(id=%u, val=%.6g) expected=(id=%u, val=%.6g)",
                              cs.name, bi, out_ids[bi], out_vals[bi], ref_i, ref_v);
                m.error_msg = buf;
            }
        }
        results.push_back(m);
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(p_q6_b1); rt.destroy_pipeline(p_q6_b3);
    rt.destroy_pipeline(p_q8_b1); rt.destroy_pipeline(p_q8_b3);
    rt.destroy_pipeline(p_s2);
    rt.destroy();
    print_parity_json(results);
    for (const auto& s : results) if (!s.passed) return 1;
    return 0;
}

int run_lm_head_extrema_benchmark(const std::string& base_spv, const std::string& cand_spv, int warmups, int pair_count) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_bench_error_json(err); return 2; }
    auto bp1 = rt.create_pipeline_from_file(base_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 3u}, {2, 0u}}, &err);
    auto bp3 = rt.create_pipeline_from_file(base_spv, sizeof(PcLmExtrema), 32u, {{0, 3u}, {1, 3u}, {2, 0u}}, &err);
    auto bs2 = rt.create_pipeline_from_file(base_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 2u}, {2, 1u}}, &err);
    auto cp1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 3u}, {2, 0u}}, &err);
    auto cp3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 3u}, {1, 3u}, {2, 0u}}, &err);
    auto cs2 = rt.create_pipeline_from_file(cand_spv, sizeof(PcLmExtrema), 32u, {{0, 1u}, {1, 2u}, {2, 1u}}, &err);
    if (!bp1.valid() || !bp3.valid() || !bs2.valid() || !cp1.valid() || !cp3.valid() || !cs2.valid()) {
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3); rt.destroy_pipeline(bs2);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3); rt.destroy_pipeline(cs2);
        rt.destroy();
        print_bench_error_json(err.empty() ? "Failed to create lm_head_extrema benchmark pipelines" : err);
        return 2;
    }

    // V=65536, K=3072 Q8_0 -> 204.0 MiB DRAM streaming (> 12x LLC)
    constexpr uint32_t kV = 65536u, kK = 3072u;
    constexpr uint32_t kChunks = (kV + 63u) >> 6;
    const size_t w_bytes = static_cast<size_t>(kV) * (kK >> 5) * 34u;
    std::mt19937 rng(9001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> w_host(w_bytes);
    fill_random_q8_0(w_host.data(), kV, kK, rng);
    std::vector<float> x_host(3u * kK);
    for (auto& v : x_host) v = nd(rng);

    strix::VkMegaArena arena;
    arena.init(&rt, w_bytes + 8ull * 1024ull * 1024ull, false, false);
    auto bw  = arena.alloc_copy(w_host.data(), w_host.size(), 256);
    auto bx  = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
    auto bl  = arena.alloc(3u * kV * sizeof(float), 256);
    auto bcv = arena.alloc(3u * kChunks * sizeof(float), 256);
    auto bci = arena.alloc(3u * kChunks * sizeof(uint32_t), 256);
    auto boi = arena.alloc(3u * sizeof(uint32_t), 256);
    auto bov = arena.alloc(3u * sizeof(float), 256);

    auto append_pass = [&](VkCommandBuffer cb, const strix::VkComputePipeline& s1, const strix::VkComputePipeline& s2, uint32_t B) {
        PcLmExtrema pc{bw.bda, bx.bda, bl.bda, bcv.bda, bci.bda, boi.bda, bov.bda, kK, kV, B, kChunks};
        rt.cmd_dispatch(cb, s1, &pc, sizeof(pc), kChunks, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        rt.cmd_dispatch(cb, s2, &pc, sizeof(pc), B, 1u, 1u);
        rt.cmd_barrier_compute(cb);
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(rt.physical_device(), &props);
    if (props.limits.timestampPeriod <= 0.0f) {
        arena.destroy();
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3); rt.destroy_pipeline(bs2);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3); rt.destroy_pipeline(cs2);
        rt.destroy();
        print_bench_error_json("Device does not expose valid Vulkan timestampPeriod");
        return 2;
    }
    const double ns_to_us = static_cast<double>(props.limits.timestampPeriod) * 1e-3;
    constexpr int kChunkPairs = 7;
    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(3 * kChunkPairs);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(rt.device(), &qpi, nullptr, &qp) != VK_SUCCESS) {
        arena.destroy();
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3); rt.destroy_pipeline(bs2);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3); rt.destroy_pipeline(cs2);
        rt.destroy();
        print_bench_error_json("vkCreateQueryPool failed");
        return 2;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();
    auto run_paired = [&](int total_pairs, auto&& emit_base, auto&& emit_cand, int warm_passes)
        -> std::vector<std::pair<double, double>> {
        const int w_iters = std::max(warm_passes, 30);
        rt.begin_cmd(cb, true);
        for (int w = 0; w < w_iters; ++w) emit_base(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<std::pair<double, double>> out_pairs;
        out_pairs.reserve(static_cast<size_t>(total_pairs));
        std::vector<uint64_t> ts(static_cast<size_t>(3 * kChunkPairs), 0u);
        for (int off = 0; off < total_pairs; off += kChunkPairs) {
            const int c = std::min(kChunkPairs, total_pairs - off);
            rt.begin_cmd(cb, true);
            vkCmdResetQueryPool(cb, qp, 0u, static_cast<uint32_t>(c * 3));
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 0u);
                if ((gi & 1) == 0) emit_base(cb); else emit_cand(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 1u);
                if ((gi & 1) == 0) emit_cand(cb); else emit_base(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 2u);
            }
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);
            vkGetQueryPoolResults(
                rt.device(), qp, 0u, static_cast<uint32_t>(c * 3),
                static_cast<size_t>(c * 3) * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                const double d0 = static_cast<double>(ts[q + 1u] - ts[q + 0u]) * ns_to_us;
                const double d1 = static_cast<double>(ts[q + 2u] - ts[q + 1u]) * ns_to_us;
                if ((gi & 1) == 0) out_pairs.emplace_back(d0, d1);
                else out_pairs.emplace_back(d1, d0);
            }
        }
        return out_pairs;
    };

    auto pairs = run_paired(
        pair_count,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp1, bs2, 1u); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp1, cs2, 1u); },
        warmups);
    auto sec_pairs = run_paired(
        11,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp3, bs2, 3u); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp3, cs2, 3u); },
        10);
    std::vector<double> sb, sc;
    for (const auto& sp : sec_pairs) { sb.push_back(sp.first); sc.push_back(sp.second); }

    rt.free_command_buffer(cb);
    vkDestroyQueryPool(rt.device(), qp, nullptr);
    arena.destroy();
    rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3); rt.destroy_pipeline(bs2);
    rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3); rt.destroy_pipeline(cs2);
    rt.destroy();

    const int64_t declared_bytes = static_cast<int64_t>(w_bytes) + static_cast<int64_t>(kK + kV) * 4LL;
    const int64_t declared_flops = 2LL * static_cast<int64_t>(kV) * static_cast<int64_t>(kK);
    print_bench_json(pairs, declared_bytes, declared_flops, compute_median(sb), compute_median(sc));
    return 0;
}

// ============================================================================
// gemv_f32.comp (MoE Router F32 GEMV probe)
// ============================================================================

void cpu_gemv_f32_ref(const float* w, const float* x, float* y, uint32_t K, uint32_t N, uint32_t B, bool accumulate) {
    for (uint32_t bi = 0; bi < B; ++bi) {
        const float* xb = x + static_cast<size_t>(bi) * K;
        float* yb = y + static_cast<size_t>(bi) * N;
        for (uint32_t r = 0; r < N; ++r) {
            const float* wr = w + static_cast<size_t>(r) * K;
            double acc = accumulate ? static_cast<double>(yb[r]) : 0.0;
            for (uint32_t i = 0; i < K; ++i) {
                acc += static_cast<double>(wr[i]) * static_cast<double>(xb[i]);
            }
            yb[r] = static_cast<float>(acc);
        }
    }
}

int run_gemv_f32_parity(const std::string& cand_spv, int seed) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_parity_json({}, err); return 2; }
    auto p_b1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvF), 32u, {{0, 1u}}, &err);
    auto p_b3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvF), 32u, {{0, 3u}}, &err);
    if (!p_b1.valid() || !p_b3.valid()) {
        rt.destroy_pipeline(p_b1); rt.destroy_pipeline(p_b3); rt.destroy();
        print_parity_json({}, err.empty() ? "Failed to create gemv_f32 pipeline" : err);
        return 2;
    }

    struct Case { const char* name; bool hidden; uint32_t N; uint32_t K; uint32_t B; bool acc; };
    const Case cases[] = {
        {"gemv_f32_b1_256x1024",        false, 256u, 1024u, 1u, false},
        {"gemv_f32_b3_256x1024",        false, 256u, 1024u, 3u, false},
        {"hidden_gemv_f32_b1_197x1024", true,  197u, 1024u, 1u, false},
        {"hidden_gemv_f32_b3_512x3072", true,  512u, 3072u, 3u, false},
        {"hidden_gemv_f32_b2_389x2048", true,  389u, 2048u, 2u, false},
        {"hidden_gemv_f32_b1_acc_512",  true,  256u,  512u, 1u, true},
    };

    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    strix::VkMegaArena arena;
    arena.init(&rt, 64ull * 1024ull * 1024ull, false, false);
    VkCommandBuffer cb = rt.alloc_command_buffer();
    std::vector<ShapeMetric> results;

    for (const auto& cs : cases) {
        std::vector<float> w_host(static_cast<size_t>(cs.N) * cs.K);
        std::vector<float> x_host(static_cast<size_t>(cs.B) * cs.K);
        std::vector<float> y_init(static_cast<size_t>(cs.B) * cs.N, 0.0f);
        for (auto& v : w_host) v = nd(rng);
        for (auto& v : x_host) v = nd(rng);
        if (cs.acc) for (auto& v : y_init) v = nd(rng);
        std::vector<float> y_ref = y_init;
        cpu_gemv_f32_ref(w_host.data(), x_host.data(), y_ref.data(), cs.K, cs.N, cs.B, cs.acc);

        auto bw = arena.alloc_copy(w_host.data(), w_host.size() * sizeof(float), 256);
        auto bx = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
        auto by = arena.alloc_copy(y_init.data(), y_init.size() * sizeof(float), 256);

        PcGemvF pc{bw.bda, bx.bda, by.bda, cs.K, cs.N, cs.B, cs.acc ? 1u : 0u};
        const auto& pipe = (cs.B == 1u) ? p_b1 : p_b3;
        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (cs.N + 1u) >> 1, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<float> y_got(y_ref.size(), 0.0f);
        std::memcpy(y_got.data(), by.host_ptr, y_got.size() * sizeof(float));
        results.push_back(compare_vectors(cs.name, cs.hidden, y_ref.data(), y_got.data(), y_got.size(), 1e-4, 0.999999));
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(p_b1); rt.destroy_pipeline(p_b3);
    rt.destroy();
    print_parity_json(results);
    for (const auto& s : results) if (!s.passed) return 1;
    return 0;
}

int run_gemv_f32_benchmark(const std::string& base_spv, const std::string& cand_spv, int warmups, int pair_count) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_bench_error_json(err); return 2; }
    auto bp1 = rt.create_pipeline_from_file(base_spv, sizeof(PcGemvF), 32u, {{0, 1u}}, &err);
    auto bp3 = rt.create_pipeline_from_file(base_spv, sizeof(PcGemvF), 32u, {{0, 3u}}, &err);
    auto cp1 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvF), 32u, {{0, 1u}}, &err);
    auto cp3 = rt.create_pipeline_from_file(cand_spv, sizeof(PcGemvF), 32u, {{0, 3u}}, &err);
    if (!bp1.valid() || !bp3.valid() || !cp1.valid() || !cp3.valid()) {
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
        rt.destroy();
        print_bench_error_json(err.empty() ? "Failed to create gemv_f32 benchmark pipelines" : err);
        return 2;
    }

    // 16 rotating N=512, K=3072 F32 router slabs -> 96 MiB (> 16 MiB LLC)
    constexpr uint32_t kN = 512u, kK = 3072u, kSlabs = 16u;
    const size_t one_w_bytes = static_cast<size_t>(kN) * kK * sizeof(float);
    std::mt19937 rng(7331u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> w_all(static_cast<size_t>(kSlabs) * kN * kK);
    for (auto& v : w_all) v = nd(rng);
    std::vector<float> x_host(3u * kK);
    for (auto& v : x_host) v = nd(rng);

    strix::VkMegaArena arena;
    arena.init(&rt, w_all.size() * sizeof(float) + 8ull * 1024ull * 1024ull, false, false);
    auto bw = arena.alloc_copy(w_all.data(), w_all.size() * sizeof(float), 256);
    auto bx = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
    auto by = arena.alloc(3u * kN * sizeof(float), 256);

    auto append_pass = [&](VkCommandBuffer cb, const strix::VkComputePipeline& p, uint32_t B) {
        for (uint32_t s = 0; s < kSlabs; ++s) {
            PcGemvF pc{bw.bda + static_cast<uint64_t>(s) * one_w_bytes, bx.bda, by.bda, kK, kN, B, 0u};
            rt.cmd_dispatch(cb, p, &pc, sizeof(pc), (kN + 1u) >> 1, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(rt.physical_device(), &props);
    if (props.limits.timestampPeriod <= 0.0f) {
        arena.destroy();
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
        rt.destroy();
        print_bench_error_json("Device does not expose valid Vulkan timestampPeriod");
        return 2;
    }
    const double ns_to_us = static_cast<double>(props.limits.timestampPeriod) * 1e-3;
    constexpr int kChunkPairs = 7;
    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(3 * kChunkPairs);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(rt.device(), &qpi, nullptr, &qp) != VK_SUCCESS) {
        arena.destroy();
        rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
        rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
        rt.destroy();
        print_bench_error_json("vkCreateQueryPool failed");
        return 2;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();
    auto run_paired = [&](int total_pairs, auto&& emit_base, auto&& emit_cand, int warm_passes)
        -> std::vector<std::pair<double, double>> {
        const int w_iters = std::max(warm_passes, 30);
        rt.begin_cmd(cb, true);
        for (int w = 0; w < w_iters; ++w) emit_base(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        std::vector<std::pair<double, double>> out_pairs;
        out_pairs.reserve(static_cast<size_t>(total_pairs));
        std::vector<uint64_t> ts(static_cast<size_t>(3 * kChunkPairs), 0u);
        for (int off = 0; off < total_pairs; off += kChunkPairs) {
            const int c = std::min(kChunkPairs, total_pairs - off);
            rt.begin_cmd(cb, true);
            vkCmdResetQueryPool(cb, qp, 0u, static_cast<uint32_t>(c * 3));
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 0u);
                if ((gi & 1) == 0) emit_base(cb); else emit_cand(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 1u);
                if ((gi & 1) == 0) emit_cand(cb); else emit_base(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 2u);
            }
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);
            vkGetQueryPoolResults(
                rt.device(), qp, 0u, static_cast<uint32_t>(c * 3),
                static_cast<size_t>(c * 3) * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                const double d0 = static_cast<double>(ts[q + 1u] - ts[q + 0u]) * ns_to_us;
                const double d1 = static_cast<double>(ts[q + 2u] - ts[q + 1u]) * ns_to_us;
                if ((gi & 1) == 0) out_pairs.emplace_back(d0, d1);
                else out_pairs.emplace_back(d1, d0);
            }
        }
        return out_pairs;
    };

    auto pairs = run_paired(
        pair_count,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp1, 1u); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp1, 1u); },
        warmups);
    auto sec_pairs = run_paired(
        11,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp3, 3u); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp3, 3u); },
        10);
    std::vector<double> sb, sc;
    for (const auto& sp : sec_pairs) { sb.push_back(sp.first); sc.push_back(sp.second); }

    rt.free_command_buffer(cb);
    vkDestroyQueryPool(rt.device(), qp, nullptr);
    arena.destroy();
    rt.destroy_pipeline(bp1); rt.destroy_pipeline(bp3);
    rt.destroy_pipeline(cp1); rt.destroy_pipeline(cp3);
    rt.destroy();

    const int64_t declared_bytes = static_cast<int64_t>(kSlabs) * static_cast<int64_t>(one_w_bytes) +
                                   static_cast<int64_t>(kSlabs) * static_cast<int64_t>(kK + kN) * 4LL;
    const int64_t declared_flops = static_cast<int64_t>(kSlabs) * 2LL * static_cast<int64_t>(kN) * static_cast<int64_t>(kK);
    print_bench_json(pairs, declared_bytes, declared_flops, compute_median(sb), compute_median(sc));
    return 0;
}

// ============================================================================
// nemochonk_gdp.comp (Householder-3 GDP DeltaNet recurrence probe)
// ============================================================================

void cpu_gdp_ref(
    const float* qkvgba, const float* conv_w, const float* conv_st_in, const float* ssm_a,
    const float* ssm_dt, const float* ssm_norm, const float* state_in, uint32_t B, bool commit,
    std::vector<float>& conv_st_out, std::vector<float>& state_out, std::vector<float>& y_out,
    std::vector<float>& state_snap_out) {
    constexpr uint32_t H = 24u, D = 128u, V = 64u, R = 3u, C = 16896u, STRIDE = 18528u;
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    conv_st_out.assign(conv_st_in, conv_st_in + 3u * C);
    state_out.assign(state_in, state_in + H * V * D);
    y_out.assign(static_cast<size_t>(B) * 1536u, 0.0f);
    state_snap_out.assign(static_cast<size_t>(B) * H * V * D, 0.0f);

    std::vector<float> conv_out(static_cast<size_t>(B) * C, 0.0f);
    for (uint32_t ch = 0; ch < C; ++ch) {
        float h0 = conv_st_out[0u * C + ch];
        float h1 = conv_st_out[1u * C + ch];
        float h2 = conv_st_out[2u * C + ch];
        const float w0 = conv_w[ch * 4u + 0u];
        const float w1 = conv_w[ch * 4u + 1u];
        const float w2 = conv_w[ch * 4u + 2u];
        const float w3 = conv_w[ch * 4u + 3u];
        for (uint32_t b = 0; b < B; ++b) {
            const float cur = qkvgba[static_cast<size_t>(b) * STRIDE + ch];
            const float cv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
            conv_out[static_cast<size_t>(b) * C + ch] = cv / (1.0f + std::exp(-cv));
            h0 = h1; h1 = h2; h2 = cur;
        }
        if (commit) {
            conv_st_out[0u * C + ch] = h0;
            conv_st_out[1u * C + ch] = h1;
            conv_st_out[2u * C + ch] = h2;
        }
    }

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t sub = 0; sub < 96u; ++sub) {
            float* p = conv_out.data() + static_cast<size_t>(b) * C + sub * 128u;
            double ss = 0.0;
            for (uint32_t d = 0; d < 128u; ++d) ss += static_cast<double>(p[d]) * static_cast<double>(p[d]);
            const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1e-6));
            for (uint32_t d = 0; d < 128u; ++d) p[d] *= inv;
        }
        float beta[R * H];
        float decay[H];
        const float* row = qkvgba + static_cast<size_t>(b) * STRIDE;
        for (uint32_t st = 0; st < R; ++st) {
            for (uint32_t h = 0; h < H; ++h) {
                const float br = row[18432u + st * H + h];
                beta[st * H + h] = 1.0f / (1.0f + std::exp(-br));
            }
        }
        for (uint32_t h = 0; h < H; ++h) {
            const float x = row[18504u + h] + ssm_dt[h];
            const float sp = (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
            decay[h] = std::exp(ssm_a[h] * sp);
        }
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t j = 0; j < V; ++j) {
                float* s = state_out.data() + (h * V + j) * D;
                for (uint32_t d = 0; d < D; ++d) s[d] *= decay[h];
                for (uint32_t st = 0; st < R; ++st) {
                    const float* kv = conv_out.data() + static_cast<size_t>(b) * C + 3072u + st * 3072u + h * D;
                    const float vh = conv_out[static_cast<size_t>(b) * C + 12288u + st * 1536u + h * V + j];
                    double kv_dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) kv_dot += static_cast<double>(s[d]) * static_cast<double>(kv[d]);
                    const float delta = (vh - static_cast<float>(kv_dot)) * beta[st * H + h];
                    for (uint32_t d = 0; d < D; ++d) s[d] += delta * kv[d];
                }
                const float* qv = conv_out.data() + static_cast<size_t>(b) * C + h * D;
                double qdot = 0.0;
                for (uint32_t d = 0; d < D; ++d) qdot += static_cast<double>(s[d]) * static_cast<double>(qv[d]);
                y_out[static_cast<size_t>(b) * 1536u + h * V + j] = static_cast<float>(qdot) * kInvSqrt128;
                if (!commit) {
                    std::memcpy(state_snap_out.data() + (static_cast<size_t>(b) * H * V + h * V + j) * D, s, D * sizeof(float));
                }
            }
            // Mode 3: y *= SiLU(gate), per-group-64 RMSNorm(1e-5) * ssm_norm
            double ss = 0.0;
            for (uint32_t j = 0; j < V; ++j) {
                const float gv = row[16896u + h * V + j];
                const float sg = gv / (1.0f + std::exp(-gv));
                float yg = y_out[static_cast<size_t>(b) * 1536u + h * V + j] * sg;
                y_out[static_cast<size_t>(b) * 1536u + h * V + j] = yg;
                ss += static_cast<double>(yg) * static_cast<double>(yg);
            }
            const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / 64.0 + 1e-5));
            for (uint32_t j = 0; j < V; ++j) {
                y_out[static_cast<size_t>(b) * 1536u + h * V + j] *= inv_rms * ssm_norm[h * V + j];
            }
        }
    }
}

int run_gdp_parity(const std::string& cand_spv, int seed, bool test_fused_m6) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_parity_json({}, err); return 2; }
    auto pipe = rt.create_pipeline_from_file(cand_spv, sizeof(PcGdp), 32u, {}, &err);
    if (!pipe.valid()) {
        rt.destroy();
        print_parity_json({}, err.empty() ? "Failed to create nemochonk_gdp pipeline" : err);
        return 2;
    }

    constexpr uint32_t H = 24u, D = 128u, V = 64u, C = 16896u, STRIDE = 18528u;
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> neg_a(-0.5f, -0.05f);

    strix::VkMegaArena arena;
    arena.init(&rt, 64ull * 1024ull * 1024ull, false, false);
    VkCommandBuffer cb = rt.alloc_command_buffer();
    std::vector<ShapeMetric> results;

    auto run_case = [&](const char* name, bool hidden, uint32_t B, bool commit, bool fused_m6) {
        std::vector<float> qkv(static_cast<size_t>(B) * STRIDE);
        std::vector<float> cw(static_cast<size_t>(C) * 4u);
        std::vector<float> cst(3u * C);
        std::vector<float> sa(H), dt(H), sn(1536u);
        std::vector<float> st(static_cast<size_t>(H) * V * D);
        for (auto& x : qkv) x = nd(rng);
        for (auto& x : cw)  x = nd(rng);
        for (auto& x : cst) x = nd(rng);
        for (auto& x : sa)  x = neg_a(rng);
        for (auto& x : dt)  x = nd(rng);
        for (auto& x : sn)  x = 0.8f + 0.4f * std::fabs(nd(rng));
        for (auto& x : st)  x = nd(rng);

        std::vector<float> ref_cst, ref_st, ref_y, ref_snap;
        cpu_gdp_ref(qkv.data(), cw.data(), cst.data(), sa.data(), dt.data(), sn.data(), st.data(),
                    B, commit, ref_cst, ref_st, ref_y, ref_snap);

        auto bqkv  = arena.alloc_copy(qkv.data(), qkv.size() * sizeof(float), 256);
        auto bcw   = arena.alloc_copy(cw.data(), cw.size() * sizeof(float), 256);
        auto bcst  = arena.alloc_copy(cst.data(), cst.size() * sizeof(float), 256);
        auto bcout = arena.alloc(static_cast<size_t>(B) * C * sizeof(float), 256);
        auto bba   = arena.alloc(static_cast<size_t>(B) * 96u * sizeof(float), 256);
        auto bst   = arena.alloc_copy(st.data(), st.size() * sizeof(float), 256);
        auto by    = arena.alloc(static_cast<size_t>(B) * 1536u * sizeof(float), 256);
        auto bsa   = arena.alloc_copy(sa.data(), sa.size() * sizeof(float), 256);
        auto bdt   = arena.alloc_copy(dt.data(), dt.size() * sizeof(float), 256);
        auto bsn   = arena.alloc_copy(sn.data(), sn.size() * sizeof(float), 256);
        auto bcsn  = arena.alloc(static_cast<size_t>(B) * 3u * C * sizeof(float), 256);
        auto bssn  = arena.alloc(static_cast<size_t>(B) * H * V * D * sizeof(float), 256);

        rt.begin_cmd(cb, true);
        if (B == 1u && commit) {
            PcGdp p4{bqkv.bda, bcw.bda, bcst.bda, bcout.bda, bba.bda, bst.bda, by.bda, bsa.bda, bdt.bda, 4u, 1u, 1u, 1e-6f};
            rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), 34u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        } else {
            PcGdp p0{bqkv.bda, bcw.bda, bcst.bda, bcout.bda, bba.bda, bst.bda, by.bda, commit ? 0ul : bcsn.bda, 0ul, 0u, B, commit ? 1u : 0u, 1e-6f};
            rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 132u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcGdp p1{bqkv.bda, bcw.bda, bcst.bda, bcout.bda, bba.bda, bst.bda, by.bda, bsa.bda, bdt.bda, 1u, B, 0u, 1e-6f};
            rt.cmd_dispatch(cb, pipe, &p1, sizeof(p1), (B * 97u + 3u) >> 2, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
        if (fused_m6) {
            // Mode 6: fused recurrence + SiLU(gate) + per-group-64 RMSNorm * ssm_norm (ssm_norm passed in conv_w_addr).
            PcGdp p6{bqkv.bda, bsn.bda, bcst.bda, bcout.bda, bba.bda, bst.bda, by.bda, commit ? 0ul : bssn.bda, 0ul, 6u, B, commit ? 0u : 1u, 1e-5f};
            rt.cmd_dispatch(cb, pipe, &p6, sizeof(p6), H, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        } else {
            PcGdp p2{bqkv.bda, bcw.bda, bcst.bda, bcout.bda, bba.bda, bst.bda, by.bda, commit ? 0ul : bssn.bda, 0ul, 2u, B, commit ? 0u : 1u, 0.0f};
            rt.cmd_dispatch(cb, pipe, &p2, sizeof(p2), 384u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcGdp p3{bqkv.bda, 0ul, 0ul, 0ul, 0ul, 0ul, by.bda, bsn.bda, 0ul, 3u, B, 0u, 1e-5f};
            rt.cmd_dispatch(cb, pipe, &p3, sizeof(p3), (B * H + 3u) >> 2, 1u, 1u);
            rt.cmd_barrier_compute(cb);
        }
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<float> got_y(ref_y.size());
        std::memcpy(got_y.data(), by.host_ptr, got_y.size() * sizeof(float));
        results.push_back(compare_vectors(std::string(name) + "_y", hidden, ref_y.data(), got_y.data(), got_y.size(), 1e-4, 0.999999));

        if (!commit) {
            std::vector<float> got_snap(ref_snap.size());
            std::memcpy(got_snap.data(), bssn.host_ptr, got_snap.size() * sizeof(float));
            results.push_back(compare_vectors(std::string(name) + "_snap", hidden, ref_snap.data(), got_snap.data(), got_snap.size(), 1e-4, 0.999999));
        } else {
            std::vector<float> got_st(ref_st.size());
            std::memcpy(got_st.data(), bst.host_ptr, got_st.size() * sizeof(float));
            results.push_back(compare_vectors(std::string(name) + "_state", hidden, ref_st.data(), got_st.data(), got_st.size(), 1e-4, 0.999999));
            std::vector<float> got_cst(ref_cst.size());
            std::memcpy(got_cst.data(), bcst.host_ptr, got_cst.size() * sizeof(float));
            results.push_back(compare_vectors(std::string(name) + "_conv_st", hidden, ref_cst.data(), got_cst.data(), got_cst.size(), 1e-4, 0.999999));
        }
    };

    run_case("gdp_b1_commit", false, 1u, true, false);
    run_case("gdp_b3_verify", false, 3u, false, false);
    if (test_fused_m6) {
        run_case("hidden_gdp_m6_b1_commit", true, 1u, true, true);
        run_case("hidden_gdp_m6_b3_verify", true, 3u, false, true);
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(pipe);
    rt.destroy();
    print_parity_json(results);
    for (const auto& s : results) if (!s.passed) return 1;
    return 0;
}

int run_gdp_benchmark(const std::string& base_spv, const std::string& cand_spv, int warmups, int pair_count, bool cand_fused_m6) {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) { print_bench_error_json(err); return 2; }
    auto bp = rt.create_pipeline_from_file(base_spv, sizeof(PcGdp), 32u, {}, &err);
    auto cp = rt.create_pipeline_from_file(cand_spv, sizeof(PcGdp), 32u, {}, &err);
    if (!bp.valid() || !cp.valid()) {
        rt.destroy_pipeline(bp); rt.destroy_pipeline(cp); rt.destroy();
        print_bench_error_json(err.empty() ? "Failed to create nemochonk_gdp benchmark pipelines" : err);
        return 2;
    }

    // 32 rotating GDP layer states (matches NemoChonk-95B 32 GDP layers -> 24 MiB state, 48 MiB R+W > 16 MiB LLC!)
    constexpr uint32_t kLayers = 32u, H = 24u, D = 128u, V = 64u, C = 16896u, STRIDE = 18528u;
    const size_t st_elems = static_cast<size_t>(H) * V * D;
    const size_t st_bytes = st_elems * sizeof(float);
    const size_t cst_bytes = 3u * C * sizeof(float);
    const size_t qkv_bytes = 3u * STRIDE * sizeof(float);
    std::mt19937 rng(3232u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> neg_a(-0.5f, -0.05f);

    std::vector<float> qkv(3u * STRIDE), cw(static_cast<size_t>(C) * 4u), cst(3u * C), sa(H), dt(H), sn(1536u);
    for (auto& x : qkv) x = nd(rng);
    for (auto& x : cw)  x = nd(rng);
    for (auto& x : cst) x = nd(rng);
    for (auto& x : sa)  x = neg_a(rng);
    for (auto& x : dt)  x = nd(rng);
    for (auto& x : sn)  x = 1.0f;

    strix::VkMegaArena arena;
    arena.init(&rt, 64ull * 1024ull * 1024ull, false, false);
    auto bqkv  = arena.alloc_copy(qkv.data(), qkv_bytes, 256);
    auto bcw   = arena.alloc_copy(cw.data(), cw.size() * sizeof(float), 256);
    auto bcout = arena.alloc(3u * C * sizeof(float), 256);
    auto bba   = arena.alloc(3u * 96u * sizeof(float), 256);
    auto by    = arena.alloc(3u * 1536u * sizeof(float), 256);
    auto bsa   = arena.alloc_copy(sa.data(), sa.size() * sizeof(float), 256);
    auto bdt   = arena.alloc_copy(dt.data(), dt.size() * sizeof(float), 256);
    auto bsn   = arena.alloc_copy(sn.data(), sn.size() * sizeof(float), 256);
    auto bcsn  = arena.alloc(3u * cst_bytes, 256);
    auto bssn  = arena.alloc(3u * st_bytes, 256);
    auto bcsts = arena.alloc(kLayers * cst_bytes, 256);
    auto bsts  = arena.alloc(kLayers * st_bytes, 256);

    auto append_pass = [&](VkCommandBuffer cb, const strix::VkComputePipeline& pipe, uint32_t B, bool fused_m6) {
        const bool commit = (B == 1u);
        for (uint32_t l = 0; l < kLayers; ++l) {
            const uint64_t cst_bda = bcsts.bda + static_cast<uint64_t>(l) * cst_bytes;
            const uint64_t st_bda  = bsts.bda  + static_cast<uint64_t>(l) * st_bytes;
            if (B == 1u) {
                PcGdp p4{bqkv.bda, bcw.bda, cst_bda, bcout.bda, bba.bda, st_bda, by.bda, bsa.bda, bdt.bda, 4u, 1u, 1u, 1e-6f};
                rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), 34u, 1u, 1u);
                rt.cmd_barrier_compute(cb);
            } else {
                PcGdp p0{bqkv.bda, bcw.bda, cst_bda, bcout.bda, bba.bda, st_bda, by.bda, bcsn.bda, 0ul, 0u, B, 0u, 1e-6f};
                rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 132u, 1u, 1u);
                rt.cmd_barrier_compute(cb);
                PcGdp p1{bqkv.bda, bcw.bda, cst_bda, bcout.bda, bba.bda, st_bda, by.bda, bsa.bda, bdt.bda, 1u, B, 0u, 1e-6f};
                rt.cmd_dispatch(cb, pipe, &p1, sizeof(p1), (B * 97u + 3u) >> 2, 1u, 1u);
                rt.cmd_barrier_compute(cb);
            }
            if (fused_m6) {
                PcGdp p6{bqkv.bda, bsn.bda, cst_bda, bcout.bda, bba.bda, st_bda, by.bda, commit ? 0ul : bssn.bda, 0ul, 6u, B, commit ? 0u : 1u, 1e-5f};
                rt.cmd_dispatch(cb, pipe, &p6, sizeof(p6), H, 1u, 1u);
                rt.cmd_barrier_compute(cb);
            } else {
                PcGdp p2{bqkv.bda, bcw.bda, cst_bda, bcout.bda, bba.bda, st_bda, by.bda, commit ? 0ul : bssn.bda, 0ul, 2u, B, commit ? 0u : 1u, 0.0f};
                rt.cmd_dispatch(cb, pipe, &p2, sizeof(p2), 384u, 1u, 1u);
                rt.cmd_barrier_compute(cb);
                PcGdp p3{bqkv.bda, 0ul, 0ul, 0ul, 0ul, 0ul, by.bda, bsn.bda, 0ul, 3u, B, 0u, 1e-5f};
                rt.cmd_dispatch(cb, pipe, &p3, sizeof(p3), (B * H + 3u) >> 2, 1u, 1u);
                rt.cmd_barrier_compute(cb);
            }
        }
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(rt.physical_device(), &props);
    if (props.limits.timestampPeriod <= 0.0f) {
        arena.destroy(); rt.destroy_pipeline(bp); rt.destroy_pipeline(cp); rt.destroy();
        print_bench_error_json("Device does not expose valid Vulkan timestampPeriod");
        return 2;
    }
    const double ns_to_us = static_cast<double>(props.limits.timestampPeriod) * 1e-3;
    constexpr int kChunkPairs = 7;
    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = static_cast<uint32_t>(3 * kChunkPairs);
    VkQueryPool qp = VK_NULL_HANDLE;
    if (vkCreateQueryPool(rt.device(), &qpi, nullptr, &qp) != VK_SUCCESS) {
        arena.destroy(); rt.destroy_pipeline(bp); rt.destroy_pipeline(cp); rt.destroy();
        print_bench_error_json("vkCreateQueryPool failed");
        return 2;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();
    auto run_paired = [&](int total_pairs, auto&& emit_base, auto&& emit_cand, int warm_passes)
        -> std::vector<std::pair<double, double>> {
        const int w_iters = std::max(warm_passes, 30);
        rt.begin_cmd(cb, true);
        for (int w = 0; w < w_iters; ++w) emit_base(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        std::vector<std::pair<double, double>> out_pairs;
        out_pairs.reserve(static_cast<size_t>(total_pairs));
        std::vector<uint64_t> ts(static_cast<size_t>(3 * kChunkPairs), 0u);
        for (int off = 0; off < total_pairs; off += kChunkPairs) {
            const int c = std::min(kChunkPairs, total_pairs - off);
            rt.begin_cmd(cb, true);
            vkCmdResetQueryPool(cb, qp, 0u, static_cast<uint32_t>(c * 3));
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 0u);
                if ((gi & 1) == 0) emit_base(cb); else emit_cand(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 1u);
                if ((gi & 1) == 0) emit_cand(cb); else emit_base(cb);
                rt.cmd_barrier_compute(cb);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, q + 2u);
            }
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);
            vkGetQueryPoolResults(
                rt.device(), qp, 0u, static_cast<uint32_t>(c * 3),
                static_cast<size_t>(c * 3) * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            for (int j = 0; j < c; ++j) {
                const int gi = off + j;
                const uint32_t q = static_cast<uint32_t>(j * 3);
                const double d0 = static_cast<double>(ts[q + 1u] - ts[q + 0u]) * ns_to_us;
                const double d1 = static_cast<double>(ts[q + 2u] - ts[q + 1u]) * ns_to_us;
                if ((gi & 1) == 0) out_pairs.emplace_back(d0, d1);
                else out_pairs.emplace_back(d1, d0);
            }
        }
        return out_pairs;
    };

    auto pairs = run_paired(
        pair_count,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp, 1u, false); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp, 1u, cand_fused_m6); },
        warmups);
    auto sec_pairs = run_paired(
        11,
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, bp, 3u, false); },
        [&](VkCommandBuffer cbuf) { append_pass(cbuf, cp, 3u, cand_fused_m6); },
        10);
    std::vector<double> sb, sc;
    for (const auto& sp : sec_pairs) { sb.push_back(sp.first); sc.push_back(sp.second); }

    rt.free_command_buffer(cb);
    vkDestroyQueryPool(rt.device(), qp, nullptr);
    arena.destroy();
    rt.destroy_pipeline(bp); rt.destroy_pipeline(cp);
    rt.destroy();

    const int64_t declared_bytes = static_cast<int64_t>(kLayers) * (2LL * static_cast<int64_t>(st_bytes) + 2LL * static_cast<int64_t>(cst_bytes));
    const int64_t declared_flops = static_cast<int64_t>(kLayers) * static_cast<int64_t>(H) * V * D * 8LL;
    print_bench_json(pairs, declared_bytes, declared_flops, compute_median(sb), compute_median(sc));
    return 0;
}

std::string get_arg(int argc, char** argv, const char* flag) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) return std::string(argv[i + 1]);
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = get_arg(argc, argv, "--mode");
    const std::string kernel = get_arg(argc, argv, "--kernel");
    const std::string base_spv = get_arg(argc, argv, "--baseline-spv");
    const std::string cand_spv = get_arg(argc, argv, "--candidate-spv");
    const std::string seed_str = get_arg(argc, argv, "--seed");
    const std::string warm_str = get_arg(argc, argv, "--warmups");
    const std::string pair_str = get_arg(argc, argv, "--pairs");

    const int seed = seed_str.empty() ? 1337 : std::atoi(seed_str.c_str());
    const int warmups = warm_str.empty() ? 15 : std::max(1, std::atoi(warm_str.c_str()));
    const int pairs = pair_str.empty() ? 21 : std::max(3, std::atoi(pair_str.c_str()));
    bool gdp_fused_m6 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gdp-fused-m6") == 0) gdp_fused_m6 = true;
    }

    if (mode == "parity") {
        if (cand_spv.empty()) {
            print_parity_json({}, "--candidate-spv is required");
            return 1;
        }
        if (kernel == "moe") return run_moe_parity(cand_spv, seed);
        if (kernel == "mqa") return run_mqa_parity(cand_spv, seed);
        if (kernel == "gemv_q8_0") return run_gemv_q8_0_parity(cand_spv, seed);
        if (kernel == "lm_head_extrema") return run_lm_head_extrema_parity(cand_spv, seed);
        if (kernel == "gemv_f32") return run_gemv_f32_parity(cand_spv, seed);
        if (kernel == "nemochonk_gdp") return run_gdp_parity(cand_spv, seed, gdp_fused_m6);
        print_parity_json({}, "Unknown --kernel (use moe, mqa, gemv_q8_0, lm_head_extrema, gemv_f32, or nemochonk_gdp)");
        return 1;
    }

    if (mode == "benchmark") {
        if (base_spv.empty() || cand_spv.empty()) {
            print_bench_error_json("--baseline-spv and --candidate-spv are required");
            return 1;
        }
        if (kernel == "moe") return run_moe_benchmark(base_spv, cand_spv, warmups, pairs);
        if (kernel == "mqa") return run_mqa_benchmark(base_spv, cand_spv, warmups, pairs);
        if (kernel == "gemv_q8_0") return run_gemv_q8_0_benchmark(base_spv, cand_spv, warmups, pairs);
        if (kernel == "lm_head_extrema") return run_lm_head_extrema_benchmark(base_spv, cand_spv, warmups, pairs);
        if (kernel == "gemv_f32") return run_gemv_f32_benchmark(base_spv, cand_spv, warmups, pairs);
        if (kernel == "nemochonk_gdp") return run_gdp_benchmark(base_spv, cand_spv, warmups, pairs, gdp_fused_m6);
        print_bench_error_json("Unknown --kernel (use moe, mqa, gemv_q8_0, lm_head_extrema, gemv_f32, or nemochonk_gdp)");
        return 1;
    }

    std::fprintf(stderr, "Usage: strix-nemochonk-shader-probe --mode parity|benchmark "
                         "--kernel moe|mqa|gemv_q8_0|lm_head_extrema|gemv_f32|nemochonk_gdp "
                         "[--baseline-spv <path>] --candidate-spv <path> [--seed N] [--warmups N] [--pairs N] [--gdp-fused-m6]\n");
    return 1;
}
