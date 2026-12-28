// tools/kv-polar-bench: PolarTurboQuant (PTQ v1) vs read-only KV codec baselines.
//
// CLASSICAL CPU ONLY. The observed fixtures are read-only KVEX0001 extract
// bundles produced by the capture tool; no raw model KV, prompt text or model
// weights are written to the output. Synthetic fixtures are deterministic and
// explicitly labelled. No GPU kernel is executed: the codec's GPU layout is
// described in its header, not run here.
//
// Metrics per fixture/codec: actual wire bytes, compression ratio, relative
// Frobenius error, cosine, K-self-attention softmax KL, top-k attention
// overlap, V-output relative error under the reference attention weights,
// encode/decode microseconds.
//
// Baselines are compiled from their own sources (read-only) and called through
// their public APIs: KVQL (kv_quant_ladder), KVMP (kv_mixed_precision_codec),
// KVRE (kv_rot_entropy_codec) and STR-KV (str_kv_codec).

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_polar_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/str_kv_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ptq = cyber_llama::ptq;
namespace kvq = cyber_llama::kvquant;
namespace kvmp = cyber_llama::kvmp;
namespace kvre = cyber_llama::kvrotent;
namespace strkv = cyber_llama::strkv;

// -----------------------------------------------------------------------------
// Small helpers
// -----------------------------------------------------------------------------

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

std::string hex32(const uint8_t d[32]) {
    static const char * h = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = h[(d[i] >> 4) & 0xF];
        s[2 * i + 1] = h[d[i] & 0xF];
    }
    return s;
}

std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += c;
                }
        }
    }
    return o;
}

bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0) f.read(reinterpret_cast<char *>(out.data()), n);
    return static_cast<bool>(f) || f.eof();
}

// -----------------------------------------------------------------------------
// Fixtures
// -----------------------------------------------------------------------------

struct KvPair {
    uint32_t slot = 0;
    uint32_t head = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    std::vector<float> K;
    std::vector<float> V;
};

struct Fixture {
    std::string name;
    std::string kind;   // OBSERVED-CAPTURED | SYNTHETIC
    std::string source; // path or generator description
    std::string sha256;
    uint64_t file_bytes = 0;
    uint32_t slots = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t tokens = 0;
    std::vector<KvPair> pairs;
};

bool parse_kvex(const std::vector<uint8_t> & blob, Fixture & fx, std::string & err) {
    constexpr size_t kHeader = 8 + 7 * 4;
    if (blob.size() < kHeader) { err = "RED:truncated"; return false; }
    static const char magic[8] = {'K', 'V', 'E', 'X', '0', '0', '0', '1'};
    if (std::memcmp(blob.data(), magic, 8) != 0) { err = "RED:bad-magic"; return false; }
    uint32_t h[7];
    for (int i = 0; i < 7; ++i) h[i] = rd_u32(blob.data() + 8 + i * 4);
    if (h[0] != 1) { err = "RED:unsupported-version"; return false; }
    fx.slots = h[1];
    fx.tokens = h[2];
    fx.kv_heads = h[3];
    fx.head_dim = h[4];
    const uint32_t v_trans = h[5];
    if (h[6] != 0 || v_trans > 1 || fx.slots == 0 || fx.tokens == 0 ||
        fx.kv_heads == 0 || fx.head_dim == 0) {
        err = "RED:malformed";
        return false;
    }
    const uint64_t width = static_cast<uint64_t>(fx.kv_heads) * fx.head_dim;
    const uint64_t mat = static_cast<uint64_t>(fx.tokens) * width;
    const uint64_t layer_bytes = mat * 2ull * 4ull;
    const uint64_t need = kHeader + static_cast<uint64_t>(fx.slots) * 12ull +
                          static_cast<uint64_t>(fx.slots) * layer_bytes;
    if (need != blob.size()) { err = need > blob.size() ? "RED:truncated" : "RED:trailing"; return false; }
    size_t off = kHeader;
    for (uint32_t s = 0; s < fx.slots; ++s) {
        const uint32_t slot = rd_u32(blob.data() + off);
        const uint32_t rows = rd_u32(blob.data() + off + 4);
        const uint32_t cols = rd_u32(blob.data() + off + 8);
        off += 12;
        if (slot != s || rows != fx.tokens || cols != width) { err = "RED:malformed"; return false; }
        const size_t k_base = off;
        const size_t v_base = off + static_cast<size_t>(mat) * 4;
        for (uint32_t h = 0; h < fx.kv_heads; ++h) {
            KvPair p;
            p.slot = s;
            p.head = h;
            p.tokens = fx.tokens;
            p.dim = fx.head_dim;
            p.K.resize(static_cast<size_t>(rows) * fx.head_dim);
            p.V.resize(static_cast<size_t>(rows) * fx.head_dim);
            for (uint32_t r = 0; r < rows; ++r) {
                const size_t col = static_cast<size_t>(r) * width + h * fx.head_dim;
                std::memcpy(p.K.data() + static_cast<size_t>(r) * fx.head_dim,
                            blob.data() + k_base + col * 4, fx.head_dim * 4);
                std::memcpy(p.V.data() + static_cast<size_t>(r) * fx.head_dim,
                            blob.data() + v_base + col * 4, fx.head_dim * 4);
            }
            fx.pairs.push_back(std::move(p));
        }
        off += static_cast<size_t>(layer_bytes);
    }
    err = "OK";
    return true;
}

uint64_t g_lcg = 0x50545131BEEF1234ULL;
double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}
double next_gauss() {
    double u1 = next_unit();
    if (u1 < 1e-12) u1 = 1e-12;
    const double u2 = next_unit();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

Fixture make_synthetic(const std::string & name, int kind) {
    Fixture fx;
    fx.name = name;
    fx.kind = "SYNTHETIC";
    fx.source = "deterministic LCG generator in kv_polar_bench";
    fx.slots = 1;
    fx.kv_heads = 2;
    fx.head_dim = 64;
    fx.tokens = 32;
    for (uint32_t h = 0; h < 2; ++h) {
        KvPair p;
        p.slot = 0;
        p.head = h;
        p.tokens = fx.tokens;
        p.dim = fx.head_dim;
        const size_t n = static_cast<size_t>(p.tokens) * p.dim;
        p.K.resize(n);
        p.V.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double g = next_gauss();
            if (kind == 1) { // heavy tail
                const double u = std::max(next_unit(), 1e-9);
                g = -std::log(u) * (next_unit() < 0.5 ? -1.0 : 1.0);
            } else if (kind == 2) { // outlier channels
                g = next_gauss();
                if ((i % p.dim) == 3 || (i % p.dim) == 17) g *= 20.0;
            } else if (kind == 3) { // low-rank + noise
                g = std::sin(0.07 * i) + 0.5 * std::cos(0.013 * i) + 0.05 * next_gauss();
            }
            p.K[i] = static_cast<float>(g);
            p.V[i] = static_cast<float>(0.7 * g + 0.3 * next_gauss());
        }
        fx.pairs.push_back(std::move(p));
    }
    return fx;
}

// -----------------------------------------------------------------------------
// Metrics
// -----------------------------------------------------------------------------

void softmax_row(const double * s, uint32_t n, double * p) {
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < n; ++i) mx = std::max(mx, s[i]);
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        p[i] = std::exp(s[i] - mx);
        sum += p[i];
    }
    if (!(sum > 0.0)) {
        for (uint32_t i = 0; i < n; ++i) p[i] = 1.0 / n;
        return;
    }
    for (uint32_t i = 0; i < n; ++i) p[i] /= sum;
}

struct PairMetrics {
    double rel = 0.0;
    double cosine = 1.0;
    double kl = 0.0;
    double topk = 1.0;
    double vout_rel = 0.0;
};

PairMetrics pair_metrics(const KvPair & src, const std::vector<float> & K_rec,
                         const std::vector<float> & V_rec) {
    PairMetrics m;
    const uint32_t t = src.tokens;
    const uint32_t d = src.dim;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));

    // Reconstruction error over K and V.
    double se = 0.0, sr = 0.0, dot = 0.0, nk = 0.0, nr = 0.0;
    for (size_t i = 0; i < src.K.size(); ++i) {
        const double a = src.K[i], b = K_rec[i];
        se += (a - b) * (a - b);
        sr += a * a;
        dot += a * b;
        nk += a * a;
        nr += b * b;
    }
    for (size_t i = 0; i < src.V.size(); ++i) {
        const double a = src.V[i], b = V_rec[i];
        se += (a - b) * (a - b);
        sr += a * a;
        dot += a * b;
        nk += a * a;
        nr += b * b;
    }
    m.rel = sr > 0.0 ? std::sqrt(se / sr) : 0.0;
    m.cosine = (nk > 0.0 && nr > 0.0) ? dot / std::sqrt(nk * nr) : 1.0;

    // K self-key attention proxy: q = k rows, scores = K K^T / sqrt(d).
    std::vector<double> sref(static_cast<size_t>(t) * t);
    std::vector<double> srec(static_cast<size_t>(t) * t);
    for (uint32_t i = 0; i < t; ++i) {
        for (uint32_t j = 0; j < t; ++j) {
            double a = 0.0, b = 0.0;
            for (uint32_t k = 0; k < d; ++k) {
                a += static_cast<double>(src.K[static_cast<size_t>(i) * d + k]) *
                     src.K[static_cast<size_t>(j) * d + k];
                b += static_cast<double>(K_rec[static_cast<size_t>(i) * d + k]) *
                     K_rec[static_cast<size_t>(j) * d + k];
            }
            sref[static_cast<size_t>(i) * t + j] = a * inv_sqrt_d;
            srec[static_cast<size_t>(i) * t + j] = b * inv_sqrt_d;
        }
    }
    const uint32_t k = std::min<uint32_t>(5, t);
    std::vector<double> pref(t), prec(t);
    std::vector<uint32_t> idx(t);
    double kl_sum = 0.0;
    double topk_sum = 0.0;
    for (uint32_t i = 0; i < t; ++i) {
        softmax_row(sref.data() + static_cast<size_t>(i) * t, t, pref.data());
        softmax_row(srec.data() + static_cast<size_t>(i) * t, t, prec.data());
        for (uint32_t j = 0; j < t; ++j) {
            const double pr = pref[j];
            if (pr <= 0.0) continue;
            const double pc = std::max(prec[j], 1e-12);
            kl_sum += pr * std::log(pr / pc);
        }
        for (uint32_t j = 0; j < t; ++j) idx[j] = j;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](uint32_t a, uint32_t b) { return pref[a] > pref[b]; });
        std::vector<uint32_t> top_ref(idx.begin(), idx.begin() + k);
        for (uint32_t j = 0; j < t; ++j) idx[j] = j;
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](uint32_t a, uint32_t b) { return prec[a] > prec[b]; });
        std::vector<uint32_t> top_rec(idx.begin(), idx.begin() + k);
        uint32_t hit = 0;
        for (uint32_t a : top_ref) {
            if (std::find(top_rec.begin(), top_rec.end(), a) != top_rec.end()) ++hit;
        }
        topk_sum += static_cast<double>(hit) / k;
    }
    m.kl = kl_sum / t;
    m.topk = topk_sum / t;

    // V output under the reference attention weights.
    std::vector<double> out_ref(static_cast<size_t>(t) * d, 0.0);
    std::vector<double> out_rec(static_cast<size_t>(t) * d, 0.0);
    for (uint32_t i = 0; i < t; ++i) {
        softmax_row(sref.data() + static_cast<size_t>(i) * t, t, pref.data());
        for (uint32_t j = 0; j < t; ++j) {
            for (uint32_t c = 0; c < d; ++c) {
                out_ref[static_cast<size_t>(i) * d + c] +=
                    pref[j] * src.V[static_cast<size_t>(j) * d + c];
                out_rec[static_cast<size_t>(i) * d + c] +=
                    pref[j] * V_rec[static_cast<size_t>(j) * d + c];
            }
        }
    }
    double vse = 0.0, vsr = 0.0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        vse += (out_ref[i] - out_rec[i]) * (out_ref[i] - out_rec[i]);
        vsr += out_ref[i] * out_ref[i];
    }
    m.vout_rel = vsr > 0.0 ? std::sqrt(vse / vsr) : 0.0;
    return m;
}

// -----------------------------------------------------------------------------
// Codec runners
// -----------------------------------------------------------------------------

struct CodecOut {
    bool ok = false;
    std::string status = "NODATA:not-run";
    std::vector<uint8_t> wire;
    std::vector<float> recon;
    double enc_us = 0.0;
    double dec_us = 0.0;
};

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point a) {
    return std::chrono::duration<double, std::micro>(Clock::now() - a).count();
}

CodecOut run_ptq(const std::vector<float> & x, uint32_t tokens, uint32_t dim,
                 const ptq::PtqConfig & cfg) {
    CodecOut o;
    auto t0 = Clock::now();
    ptq::PtqStats st;
    const ptq::PtqStatus e = ptq::ptq_encode(x.data(), x.size(), cfg, o.wire, &st);
    o.enc_us = us_since(t0);
    if (e != ptq::PtqStatus::Ok) { o.status = ptq::ptq_status_reason(e); return o; }
    t0 = Clock::now();
    const ptq::PtqStatus d = ptq::ptq_decode(o.wire.data(), o.wire.size(), o.recon);
    o.dec_us = us_since(t0);
    if (d != ptq::PtqStatus::Ok) { o.status = ptq::ptq_status_reason(d); return o; }
    o.ok = o.recon.size() == x.size();
    o.status = o.ok ? "OK" : "RED:size";
    (void)tokens;
    (void)dim;
    return o;
}

CodecOut run_kvql(const std::vector<float> & x, uint32_t dim, uint8_t bits) {
    CodecOut o;
    kvq::KvQuantConfig cfg;
    cfg.block_size = 32;
    cfg.bits = bits;
    cfg.mode = kvq::KvQuantMode::Symmetric;
    cfg.rotate = true;
    (void)dim;
    auto t0 = Clock::now();
    kvq::KvQuantStats st;
    const kvq::KvQuantStatus e = kvq::kv_quant_encode(x.data(), x.size(), cfg, o.wire, &st);
    o.enc_us = us_since(t0);
    if (e != kvq::KvQuantStatus::Ok) { o.status = kvq::kv_quant_status_reason(e); return o; }
    t0 = Clock::now();
    const kvq::KvQuantStatus d = kvq::kv_quant_decode(o.wire.data(), o.wire.size(), o.recon);
    o.dec_us = us_since(t0);
    if (d != kvq::KvQuantStatus::Ok) { o.status = kvq::kv_quant_status_reason(d); return o; }
    o.ok = true;
    o.status = "OK";
    return o;
}

CodecOut run_kvmp(const std::vector<float> & x, uint32_t tokens, uint32_t dim,
                  const kvmp::KvMpConfig & cfg) {
    CodecOut o;
    auto t0 = Clock::now();
    kvmp::KvMpStats st;
    const kvmp::KvMpStatus e = kvmp::kv_mp_encode(x.data(), x.size(), cfg, o.wire, &st);
    o.enc_us = us_since(t0);
    if (e != kvmp::KvMpStatus::Ok) { o.status = kvmp::kv_mp_status_reason(e); return o; }
    t0 = Clock::now();
    const kvmp::KvMpStatus d = kvmp::kv_mp_decode(o.wire.data(), o.wire.size(), o.recon);
    o.dec_us = us_since(t0);
    if (d != kvmp::KvMpStatus::Ok) { o.status = kvmp::kv_mp_status_reason(d); return o; }
    o.ok = o.recon.size() == x.size();
    o.status = o.ok ? "OK" : "RED:size";
    (void)tokens;
    (void)dim;
    return o;
}

CodecOut run_kvre(const std::vector<float> & x, uint32_t tokens, uint32_t dim,
                  const kvre::KvRotConfig & cfg) {
    CodecOut o;
    auto t0 = Clock::now();
    kvre::KvRotStats st;
    const kvre::KvRotStatus e =
        kvre::kv_rot_encode(x.data(), tokens, dim, cfg, o.wire, &st);
    o.enc_us = us_since(t0);
    if (e != kvre::KvRotStatus::Ok) { o.status = kvre::kv_rot_status_reason(e); return o; }
    t0 = Clock::now();
    uint32_t r = 0, w = 0;
    const kvre::KvRotStatus d =
        kvre::kv_rot_decode(o.wire.data(), o.wire.size(), o.recon, &r, &w);
    o.dec_us = us_since(t0);
    if (d != kvre::KvRotStatus::Ok) { o.status = kvre::kv_rot_status_reason(d); return o; }
    o.ok = o.recon.size() == x.size();
    o.status = o.ok ? "OK" : "RED:size";
    return o;
}

CodecOut run_strkv(const std::vector<float> & x, uint32_t tokens, uint32_t dim,
                   const strkv::StrKvConfig & cfg_in, uint16_t layer, uint16_t head) {
    CodecOut o;
    strkv::StrKvConfig cfg = cfg_in;
    strkv::StrKvBlockView b;
    b.data = x.data();
    b.tokens = tokens;
    b.dim = dim;
    b.layer = layer;
    b.head = head;
    b.kind = strkv::StrKvKind::Key;
    b.t0 = 0;
    b.final_anchor = true;
    std::vector<strkv::StrKvBlockView> blocks{b};
    auto t0 = Clock::now();
    strkv::StrKvStats st;
    const strkv::StrKvStatus e = strkv::str_kv_encode_blocks(blocks, cfg, o.wire, &st);
    o.enc_us = us_since(t0);
    if (e != strkv::StrKvStatus::Ok) { o.status = strkv::str_kv_status_reason(e); return o; }
    t0 = Clock::now();
    std::vector<strkv::StrKvDecodedBlock> dec;
    const strkv::StrKvStatus d =
        strkv::str_kv_decode_blocks(o.wire.data(), o.wire.size(), cfg, dec);
    o.dec_us = us_since(t0);
    if (d != strkv::StrKvStatus::Ok) { o.status = strkv::str_kv_status_reason(d); return o; }
    if (dec.size() != 1) { o.status = "RED:block-count"; return o; }
    o.recon = dec[0].data;
    o.ok = o.recon.size() == x.size();
    o.status = o.ok ? "OK" : "RED:size";
    return o;
}

// -----------------------------------------------------------------------------
// Row aggregation
// -----------------------------------------------------------------------------

struct Row {
    std::string fixture;
    std::string codec;
    std::string target;
    uint32_t slices = 0;
    uint32_t ok = 0;
    uint32_t metric_samples = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    double rel_sum = 0.0;
    double cos_sum = 0.0;
    double kl_sum = 0.0;
    double topk_sum = 0.0;
    double vout_sum = 0.0;
    double enc_us = 0.0;
    double dec_us = 0.0;
    std::string status;

    void add(const CodecOut & o, const PairMetrics & m, uint64_t raw) {
        ++slices;
        raw_bytes += raw;
        if (!o.ok) {
            if (status.empty()) status = o.status;
            return;
        }
        ++ok;
        wire_bytes += o.wire.size();
        rel_sum += m.rel;
        cos_sum += m.cosine;
        kl_sum += m.kl;
        topk_sum += m.topk;
        vout_sum += m.vout_rel;
        enc_us += o.enc_us;
        dec_us += o.dec_us;
        if (status.empty() || status == "OK") status = "OK";
    }

    // One K/V pair contributes two slices and one set of attention metrics.
    void add_pair(const CodecOut & k, const CodecOut & v, const PairMetrics & m,
                  uint64_t raw) {
        raw_bytes += raw;
        slices += 2;
        wire_bytes += k.wire.size() + v.wire.size();
        enc_us += k.enc_us + v.enc_us;
        dec_us += k.dec_us + v.dec_us;
        if (!k.ok || !v.ok) {
            if (status.empty()) status = !k.ok ? k.status : v.status;
            return;
        }
        ok += 2;
        ++metric_samples;
        rel_sum += m.rel;
        cos_sum += m.cosine;
        kl_sum += m.kl;
        topk_sum += m.topk;
        vout_sum += m.vout_rel;
        if (status.empty() || status == "OK") status = "OK";
    }

    double ratio() const {
        return wire_bytes > 0 ? static_cast<double>(raw_bytes) / wire_bytes : 0.0;
    }
    double bpv() const {
        return wire_bytes > 0 ? static_cast<double>(wire_bytes) * 8.0 /
                                    static_cast<double>(raw_bytes / 4) : 0.0;
    }
    double mean_rel() const { return metric_samples ? rel_sum / metric_samples : 0.0; }
    double mean_cos() const { return metric_samples ? cos_sum / metric_samples : 0.0; }
    double mean_kl() const { return metric_samples ? kl_sum / metric_samples : 0.0; }
    double mean_topk() const { return metric_samples ? topk_sum / metric_samples : 0.0; }
    double mean_vout() const { return metric_samples ? vout_sum / metric_samples : 0.0; }
};

struct CodecSpec {
    std::string name;
    std::string target;
    enum class Kind { Ptq8, Ptq4, Ptq3, PtqAdaptive, PtqTurbo, Kvql8, Kvql4, Kvql3,
                     Kvmp4, KvmpAdaptive, Kvre4, KvreAdaptive, Strkv5, Strkv2 } kind;
    bool wants_strkv() const { return kind == Kind::Strkv5 || kind == Kind::Strkv2; }
};

const std::vector<CodecSpec> & codec_specs() {
    static const std::vector<CodecSpec> specs = {
        {"PTQ-8", "8-bit", CodecSpec::Kind::Ptq8},
        {"PTQ-4", "4-bit", CodecSpec::Kind::Ptq4},
        {"PTQ-3", "3-bit", CodecSpec::Kind::Ptq3},
        {"PTQ-adaptive-5pct", "adaptive, target 5%", CodecSpec::Kind::PtqAdaptive},
        {"PTQ-turbo-3+2", "3-bit + 2-bit residual", CodecSpec::Kind::PtqTurbo},
        {"KVQL-8", "8-bit", CodecSpec::Kind::Kvql8},
        {"KVQL-4", "4-bit", CodecSpec::Kind::Kvql4},
        {"KVQL-3", "3-bit", CodecSpec::Kind::Kvql3},
        {"KVMP-4", "4-bit (forced)", CodecSpec::Kind::Kvmp4},
        {"KVMP-adaptive-5pct", "adaptive, target 5%", CodecSpec::Kind::KvmpAdaptive},
        {"KVRE-4", "4-bit (fixed)", CodecSpec::Kind::Kvre4},
        {"KVRE-adaptive-5pct", "adaptive, target 5%", CodecSpec::Kind::KvreAdaptive},
        {"STRKV-5pct", "target 5%", CodecSpec::Kind::Strkv5},
        {"STRKV-2pct", "target 2%", CodecSpec::Kind::Strkv2},
    };
    return specs;
}

CodecOut run_spec(const CodecSpec & spec, const std::vector<float> & x,
                  uint32_t tokens, uint32_t dim) {
    switch (spec.kind) {
        case CodecSpec::Kind::Ptq8:
        case CodecSpec::Kind::Ptq4:
        case CodecSpec::Kind::Ptq3: {
            ptq::PtqConfig c;
            c.dim = dim;
            c.heads = 1;
            c.block_size = 32;
            c.rotation = ptq::PtqRotation::Polar;
            c.adaptive = false;
            c.bits = spec.kind == CodecSpec::Kind::Ptq8 ? 8
                    : spec.kind == CodecSpec::Kind::Ptq4 ? 4 : 3;
            c.residual_bits = 0;
            c.enforce_error_budget = false;
            return run_ptq(x, tokens, dim, c);
        }
        case CodecSpec::Kind::PtqAdaptive: {
            ptq::PtqConfig c;
            c.dim = dim;
            c.heads = 1;
            c.block_size = 32;
            c.rotation = ptq::PtqRotation::Polar;
            c.adaptive = true;
            c.min_bits = 2;
            c.max_bits = 8;
            c.residual_bits = 3;
            c.max_rel_error = 0.05;
            return run_ptq(x, tokens, dim, c);
        }
        case CodecSpec::Kind::PtqTurbo: {
            ptq::PtqConfig c;
            c.dim = dim;
            c.heads = 1;
            c.block_size = 32;
            c.rotation = ptq::PtqRotation::Polar;
            c.adaptive = false;
            c.bits = 3;
            c.residual_bits = 2;
            c.enforce_error_budget = false;
            return run_ptq(x, tokens, dim, c);
        }
        case CodecSpec::Kind::Kvql8:
        case CodecSpec::Kind::Kvql4:
        case CodecSpec::Kind::Kvql3:
            return run_kvql(x, dim, spec.kind == CodecSpec::Kind::Kvql8 ? 8
                                  : spec.kind == CodecSpec::Kind::Kvql4 ? 4 : 3);
        case CodecSpec::Kind::Kvmp4: {
            kvmp::KvMpConfig c;
            c.tile_size = 32;
            c.row_width = dim;
            c.rotate = true;
            c.max_rel_error = 1.0;
            for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) c.allow_bits[i] = false;
            c.allow_bits[static_cast<uint32_t>(kvmp::KvMpWidth::W4)] = true;
            c.allow_entropy = true;
            c.allow_raw_tiles = false;
            c.allow_raw_fallback = false;
            return run_kvmp(x, tokens, dim, c);
        }
        case CodecSpec::Kind::KvmpAdaptive: {
            kvmp::KvMpConfig c;
            c.tile_size = 32;
            c.row_width = dim;
            c.rotate = true;
            c.max_rel_error = 0.05;
            c.max_tile_rel_error = 0.0;
            return run_kvmp(x, tokens, dim, c);
        }
        case CodecSpec::Kind::Kvre4: {
            kvre::KvRotConfig c;
            c.block_size = 32;
            c.quant_mode = kvre::KvRotQuantMode::Symmetric;
            c.bit_mode = kvre::KvRotBitMode::Fixed;
            c.bits = 4;
            c.rotate = true;
            c.allow_entropy = true;
            c.allow_raw_fallback = false;
            return run_kvre(x, tokens, dim, c);
        }
        case CodecSpec::Kind::KvreAdaptive: {
            kvre::KvRotConfig c;
            c.block_size = 32;
            c.quant_mode = kvre::KvRotQuantMode::Symmetric;
            c.bit_mode = kvre::KvRotBitMode::Adaptive;
            c.min_bits = 2;
            c.max_bits = 8;
            c.target_rel_error = 0.05;
            c.rotate = true;
            c.allow_entropy = true;
            c.allow_raw_fallback = true;
            return run_kvre(x, tokens, dim, c);
        }
        case CodecSpec::Kind::Strkv5:
        case CodecSpec::Kind::Strkv2: {
            strkv::StrKvConfig c;
            c.max_rel_error = spec.kind == CodecSpec::Kind::Strkv5 ? 0.05 : 0.02;
            c.enforce_error_budget = true;
            c.min_ratio = 1.0;
            c.max_candidates = 128;
            c.tt_rank_ladder = {1, 2, 4};
            c.matrix_rank_ladder = {1, 2, 4};
            c.residual_bit_ladder = {2, 4, 6, 8};
            c.residual_block_size = 32;
            c.residual_codecs = {strkv::StrKvResidualCodec::Kvql};
            c.allow_sparse_outlier = true;
            c.allow_raw_fallback = true;
            return run_strkv(x, tokens, dim, c, 0, 0);
        }
    }
    CodecOut o;
    o.status = "NODATA:unknown-spec";
    return o;
}

// -----------------------------------------------------------------------------
// JSON output
// -----------------------------------------------------------------------------

std::string json_string(const std::string & s) { return "\"" + json_escape(s) + "\""; }

void emit_json(std::ostream & os, const std::vector<Fixture> & fixtures,
               const std::vector<Row> & rows, bool quick) {
    os << "{\n";
    os << "  \"schema\": \"cyber-llama.kv-polar-bench.v1\",\n";
    os << "  \"execution_class\": "
       << json_string(ptq::ptq_execution_class()) << ",\n";
    os << "  \"avx2_available\": " << (ptq::ptq_avx2_available() ? "true" : "false")
       << ",\n";
    os << "  \"quick\": " << (quick ? "true" : "false") << ",\n";
    os << "  \"fixtures\": [\n";
    for (size_t i = 0; i < fixtures.size(); ++i) {
        const Fixture & f = fixtures[i];
        os << "    {\"name\": " << json_string(f.name)
           << ", \"kind\": " << json_string(f.kind)
           << ", \"source\": " << json_string(f.source)
           << ", \"sha256\": " << json_string(f.sha256)
           << ", \"file_bytes\": " << f.file_bytes
           << ", \"slots\": " << f.slots
           << ", \"kv_heads\": " << f.kv_heads
           << ", \"head_dim\": " << f.head_dim
           << ", \"tokens\": " << f.tokens
           << ", \"pairs\": " << f.pairs.size() << "}"
           << (i + 1 < fixtures.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row & r = rows[i];
        std::ostringstream num;
        num << std::setprecision(9);
        os << "    {\"fixture\": " << json_string(r.fixture)
           << ", \"codec\": " << json_string(r.codec)
           << ", \"target\": " << json_string(r.target)
           << ", \"slices\": " << r.slices
           << ", \"ok_slices\": " << r.ok
           << ", \"metric_samples\": " << r.metric_samples
           << ", \"raw_bytes\": " << r.raw_bytes
           << ", \"wire_bytes\": " << r.wire_bytes
           << ", \"ratio\": " << r.ratio()
           << ", \"bits_per_value\": " << r.bpv()
           << ", \"rel_frobenius\": " << r.mean_rel()
           << ", \"cosine\": " << r.mean_cos()
           << ", \"attention_kl\": " << r.mean_kl()
           << ", \"topk_overlap\": " << r.mean_topk()
           << ", \"vout_rel\": " << r.mean_vout()
           << ", \"encode_us\": " << r.enc_us
           << ", \"decode_us\": " << r.dec_us
           << ", \"status\": " << json_string(r.status) << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}

} // namespace

int main(int argc, char ** argv) {
    std::vector<std::string> extracts;
    std::string json_path;
    uint32_t max_pairs = 4;
    bool quick = false;
    bool include_strkv = true;
    bool include_synthetic = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--extract" && i + 1 < argc) {
            extracts.push_back(argv[++i]);
        } else if (a == "--json" && i + 1 < argc) {
            json_path = argv[++i];
        } else if (a == "--max-pairs" && i + 1 < argc) {
            max_pairs = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        } else if (a == "--no-strkv") {
            include_strkv = false;
        } else if (a == "--no-synthetic") {
            include_synthetic = false;
        } else if (a == "--quick") {
            quick = true;
            max_pairs = std::min(max_pairs, 2u);
        } else if (a == "-h" || a == "--help") {
            std::printf(
                "usage: kv_polar_bench [--extract KVEX.bin]... [--json OUT.json]\n"
                "                      [--max-pairs N] [--quick] [--no-strkv]\n"
                "                      [--no-synthetic]\n");
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:unknown-argument:%s\n", a.c_str());
            return 3;
        }
    }

    std::vector<Fixture> fixtures;
    for (const std::string & path : extracts) {
        std::vector<uint8_t> blob;
        if (!read_file(path, blob)) {
            std::fprintf(stderr, "NODATA:unreadable-extract:%s\n", path.c_str());
            continue;
        }
        Fixture fx;
        fx.name = "captured:" + path;
        fx.kind = "OBSERVED-CAPTURED";
        fx.source = path;
        fx.file_bytes = blob.size();
        uint8_t digest[32];
        ptq::ptq_sha256(blob.data(), blob.size(), digest);
        fx.sha256 = hex32(digest);
        std::string err;
        if (!parse_kvex(blob, fx, err)) {
            std::fprintf(stderr, "NODATA:extract-parse:%s:%s\n", path.c_str(), err.c_str());
            continue;
        }
        if (fx.pairs.size() > max_pairs) fx.pairs.resize(max_pairs);
        fixtures.push_back(std::move(fx));
    }
    if (include_synthetic) {
        fixtures.push_back(make_synthetic("synthetic-gauss", 0));
        fixtures.push_back(make_synthetic("synthetic-heavy", 1));
        fixtures.push_back(make_synthetic("synthetic-outlier", 2));
        fixtures.push_back(make_synthetic("synthetic-lowrank", 3));
    }
    if (fixtures.empty()) {
        std::fprintf(stderr, "NODATA:no-fixtures\n");
        return 3;
    }

    std::vector<Row> rows;
    for (const Fixture & fx : fixtures) {
        for (const CodecSpec & spec : codec_specs()) {
            if (spec.wants_strkv() && (!include_strkv || quick)) continue;
            Row row;
            row.fixture = fx.name;
            row.codec = spec.name;
            row.target = spec.target;
            for (const KvPair & p : fx.pairs) {
                const uint64_t raw = (p.K.size() + p.V.size()) * 4ull;
                const CodecOut k = run_spec(spec, p.K, p.tokens, p.dim);
                const CodecOut v = run_spec(spec, p.V, p.tokens, p.dim);
                const PairMetrics m =
                    (k.ok && v.ok && k.recon.size() == p.K.size() &&
                     v.recon.size() == p.V.size())
                        ? pair_metrics(p, k.recon, v.recon)
                        : PairMetrics{};
                row.add_pair(k, v, m, raw);
            }
            rows.push_back(std::move(row));
        }
    }

    std::printf("%-26s %-18s %8s %8s %7s %8s %7s %6s %9s %9s\n",
                "fixture", "codec", "ratio", "bpv", "rel", "cos", "KL", "topk",
                "enc_us", "dec_us");
    for (const Row & r : rows) {
        std::printf("%-26.26s %-18.18s %8.3f %8.3f %7.4f %8.5f %7.4f %6.3f %9.1f %9.1f\n",
                    r.fixture.c_str(), r.codec.c_str(), r.ratio(), r.bpv(),
                    r.mean_rel(), r.mean_cos(), r.mean_kl(), r.mean_topk(),
                    r.enc_us, r.dec_us);
    }

    if (!json_path.empty()) {
        std::ofstream out(json_path);
        if (!out) {
            std::fprintf(stderr, "NODATA:json-output-unwritable:%s\n", json_path.c_str());
            return 3;
        }
        emit_json(out, fixtures, rows, quick);
    }
    return 0;
}
