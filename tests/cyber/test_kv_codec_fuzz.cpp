// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_codec_fuzz; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R264 bounded deterministic adversarial / differential conformance harness
// for the completed classical KV compression codecs.
//
// No external test framework. All inputs are deterministic synthetic data
// driven by an explicit seed. Valid encode/decode roundtrips are exercised
// alongside malformed, truncated, mutated and trailing-byte wires; every
// decoder must fail closed with a typed NODATA/RED reason and never crash,
// read out of bounds, leak, hang, or silently accept corrupt wire bytes.
//
// Usage: test_kv_codec_fuzz [--seed N]

#include "cyber_llama/kv_autoencoder.hpp"
#include "cyber_llama/kv_codec_guard.hpp"
#include "cyber_llama/kv_codec_registry.hpp"
#include "cyber_llama/kv_cross_layer.hpp"
#include "cyber_llama/kv_dictionary_codec.hpp"
#include "cyber_llama/kv_entropy_codec.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_head_sharing.hpp"
#include "cyber_llama/kv_lattice_codec.hpp"
#include "cyber_llama/kv_outlier_codec.hpp"
#include "cyber_llama/kv_pq_codec.hpp"
#include "cyber_llama/kv_quality_eval.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_tensor_train_codec.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64)
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }
    double unit() { return static_cast<double>(next() >> 11u) / 9007199254740992.0; }
    float sym() { return static_cast<float>(2.0 * unit() - 1.0); }
};

// ---------------------------------------------------------------------------
// Harness bookkeeping
// ---------------------------------------------------------------------------

uint64_t g_seed = 0x523236345246555aULL; // "R264RFUZ"
int g_failures = 0;
int g_max_print = 40;
int g_printed = 0;

struct ModStats {
    const char * name;
    int valid_cases = 0;
    long malformed_cases = 0;
    int fails = 0;
};

std::vector<ModStats> g_stats;

ModStats & reg(const char * name) {
    g_stats.push_back(ModStats{name, 0, 0, 0});
    return g_stats.back();
}

void fail(ModStats & ms, const std::string & msg) {
    ++ms.fails;
    ++g_failures;
    if (g_printed < g_max_print) {
        ++g_printed;
        std::fprintf(stderr, "  [FAIL %s] %s\n", ms.name, msg.c_str());
    }
}

bool check(ModStats & ms, bool cond, const std::string & msg) {
    if (!cond) fail(ms, msg);
    return cond;
}

bool starts_with(const std::string & s, const char * p) {
    return s.rfind(p, 0) == 0;
}

bool typed_reason(const std::string & s) {
    return starts_with(s, "NODATA:") || starts_with(s, "RED:");
}

// ---------------------------------------------------------------------------
// Synthetic data helpers
// ---------------------------------------------------------------------------

std::vector<float> gen_data(size_t n, int kind, Rng & rng) {
    std::vector<float> v(n, 0.0f);
    switch (kind % 6) {
        case 0: // uniform random
            for (float & x : v) x = rng.sym();
            break;
        case 1: // all zeros
            break;
        case 2: // heavy outliers
            for (float & x : v) x = 0.25f * rng.sym();
            if (n > 0) v[n / 3] = 64.0f;
            if (n > 5) v[(n * 2) / 3] = -48.0f;
            break;
        case 3: // smooth structured
            for (size_t i = 0; i < n; ++i) {
                const double t = static_cast<double>(i);
                v[i] = static_cast<float>(2.0 * std::sin(0.13 * t) + 0.4 * std::cos(0.41 * t));
            }
            break;
        case 4: // low-rank-ish repeated pattern
            for (size_t i = 0; i < n; ++i) {
                const size_t k = i % 16;
                v[i] = static_cast<float>((k % 4) - 1.5) + 0.05f * rng.sym();
            }
            break;
        default: // sparse impulses
            for (size_t i = 0; i < n; i += 11) v[i] = (i & 1u) ? 12.0f : -9.0f;
            break;
    }
    return v;
}

// Deterministic shared-latent multi-head / cross-layer tensor generator.
std::vector<float> gen_lowrank_blocks(uint32_t outer, uint32_t tokens,
                                      uint32_t dim, uint32_t rank, Rng & rng) {
    std::vector<float> lat(static_cast<size_t>(tokens) * rank);
    for (float & x : lat) x = rng.sym();
    std::vector<float> out(static_cast<size_t>(outer) * tokens * dim, 0.0f);
    for (uint32_t o = 0; o < outer; ++o) {
        std::vector<float> coef(static_cast<size_t>(rank) * dim);
        for (float & x : coef) x = rng.sym();
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (uint32_t k = 0; k < rank; ++k) {
                    acc += static_cast<double>(lat[static_cast<size_t>(t) * rank + k]) *
                           static_cast<double>(coef[static_cast<size_t>(k) * dim + d]);
                }
                acc += 0.003 * static_cast<double>(rng.sym());
                out[(static_cast<size_t>(o) * tokens + t) * dim + d] =
                    static_cast<float>(acc);
            }
        }
    }
    return out;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Generic malformed-wire / null-pointer fuzz driver
// ---------------------------------------------------------------------------

struct ProbeResult {
    bool ok = false;
    bool out_cleared = false;
    std::string reason;
};

using DecodeProbe = std::function<ProbeResult(const uint8_t *, size_t)>;

void check_malformed_result(ModStats & ms, const ProbeResult & r,
                            const std::string & ctx, bool expect_cleared) {
    ++ms.malformed_cases;
    if (r.ok) {
        fail(ms, ctx + ": malformed input accepted as Ok");
        return;
    }
    if (!typed_reason(r.reason)) {
        fail(ms, ctx + ": failure reason not typed NODATA:/RED: -> '" + r.reason + "'");
    }
    if (expect_cleared && !r.out_cleared) {
        fail(ms, ctx + ": decoder did not clear output on failure");
    }
}

void fuzz_wire(ModStats & ms, const std::vector<uint8_t> & wire,
               const DecodeProbe & probe, uint64_t seed, bool expect_cleared = true) {
    if (!check(ms, !wire.empty(), "valid wire is empty before fuzz")) return;
    Rng rng(seed ^ 0xD1CEB00CULL);

    // Null / zero-length calls.
    check_malformed_result(ms, probe(nullptr, 0), "nullptr,len=0", expect_cleared);
    check_malformed_result(ms, probe(nullptr, 16), "nullptr,len=16", expect_cleared);
    check_malformed_result(ms, probe(wire.data(), 0), "validptr,len=0", expect_cleared);

    // Truncations: dense sweep of the header region plus fractions.
    std::vector<size_t> truncs;
    const size_t dense_cap = std::min<size_t>(wire.size(), 48);
    for (size_t n = 0; n < dense_cap; ++n) truncs.push_back(n);
    for (size_t n : {wire.size() / 4, wire.size() / 2, (wire.size() * 3) / 4,
                     wire.size() > 1 ? wire.size() - 1 : 0,
                     wire.size() > 2 ? wire.size() - 2 : 0,
                     wire.size() > 8 ? wire.size() - 8 : 0}) {
        if (n < wire.size()) truncs.push_back(n);
    }
    std::sort(truncs.begin(), truncs.end());
    truncs.erase(std::unique(truncs.begin(), truncs.end()), truncs.end());
    for (size_t n : truncs) {
        std::vector<uint8_t> t(wire.begin(), wire.begin() + static_cast<long>(n));
        ProbeResult r = probe(t.empty() ? nullptr : t.data(), t.size());
        check_malformed_result(ms, r, "truncate@" + std::to_string(n), expect_cleared);
    }

    // Single-bit / byte mutations: header offsets, payload fractions, random.
    std::vector<size_t> offsets;
    const size_t header_scan = std::min<size_t>(wire.size(), 136);
    for (size_t o = 0; o < header_scan; o += 7) offsets.push_back(o);
    for (int i = 0; i < 24; ++i) {
        offsets.push_back(static_cast<size_t>(rng.next() % wire.size()));
    }
    offsets.push_back(wire.size() - 1);
    std::sort(offsets.begin(), offsets.end());
    offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
    for (size_t o : offsets) {
        for (uint8_t mask : {uint8_t(0x01), uint8_t(0x80)}) {
            std::vector<uint8_t> w = wire;
            w[o] = static_cast<uint8_t>(w[o] ^ mask);
            ProbeResult r = probe(w.data(), w.size());
            check_malformed_result(ms, r,
                                   "flip@" + std::to_string(o) + " mask=" + std::to_string(mask),
                                   expect_cleared);
        }
    }

    // Trailing and leading junk.
    for (size_t extra : {size_t(1), size_t(4), size_t(64)}) {
        std::vector<uint8_t> w = wire;
        for (size_t i = 0; i < extra; ++i) w.push_back(static_cast<uint8_t>(0xFF - i));
        ProbeResult r = probe(w.data(), w.size());
        check_malformed_result(ms, r, "trailing+" + std::to_string(extra), expect_cleared);

        std::vector<uint8_t> p(extra, 0xA5);
        p.insert(p.end(), wire.begin(), wire.end());
        r = probe(p.data(), p.size());
        check_malformed_result(ms, r, "prepend+" + std::to_string(extra), expect_cleared);
    }

    // Whole-buffer garbage of varied lengths.
    for (size_t len : {size_t(0), size_t(1), size_t(2), size_t(4), size_t(8), size_t(16),
                       size_t(32), size_t(64), size_t(128), size_t(257)}) {
        std::vector<uint8_t> g(len);
        for (uint8_t & b : g) b = static_cast<uint8_t>(rng.next() & 0xFFu);
        ProbeResult r = probe(g.empty() ? nullptr : g.data(), g.size());
        check_malformed_result(ms, r, "garbage len=" + std::to_string(len), expect_cleared);
    }
    for (uint8_t fill : {uint8_t(0x00), uint8_t(0xFF), uint8_t(0x7F)}) {
        std::vector<uint8_t> g(wire.size(), fill);
        ProbeResult r = probe(g.data(), g.size());
        check_malformed_result(ms,
                               r, "filled=" + std::to_string(fill), expect_cleared);
    }

    // Same-size random mutation of a copy (multiple passes).
    for (int pass = 0; pass < 4; ++pass) {
        std::vector<uint8_t> w = wire;
        const size_t nmut = 1 + static_cast<size_t>(rng.next() % 5);
        for (size_t i = 0; i < nmut; ++i) {
            w[static_cast<size_t>(rng.next() % w.size())] =
                static_cast<uint8_t>(rng.next() & 0xFFu);
        }
        ProbeResult r = probe(w.data(), w.size());
        check_malformed_result(ms, r, "random-mut pass=" + std::to_string(pass), expect_cleared);
    }
}

// ---------------------------------------------------------------------------
// Deep resealed-wire fuzz helpers (bypass integrity tags, exercise parser)
// ---------------------------------------------------------------------------

uint32_t rd32le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void wr32le(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void wr64le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

uint64_t fuzz_fnv1a64(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void fuzz_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    cyber_llama::kvoutlier::kv_outlier_sha256(data, len, out);
}

void reseal_quant_wire(std::vector<uint8_t> & w) {
    if (w.size() < 40) return;
    const uint64_t h = fuzz_fnv1a64(
        fuzz_fnv1a64(14695981039346656037ULL, w.data(), 32), w.data() + 40, w.size() - 40);
    wr64le(w.data() + 32, h);
}

void reseal_ec_wire(std::vector<uint8_t> & w) {
    if (w.size() < 72) return;
    const uint64_t h = fuzz_fnv1a64(
        fuzz_fnv1a64(14695981039346656037ULL, w.data(), 32), w.data() + 72, w.size() - 72);
    wr64le(w.data() + 32, h);
    std::vector<uint8_t> material;
    material.insert(material.end(), w.begin(), w.begin() + 40);
    material.insert(material.end(), w.begin() + 72, w.end());
    uint8_t digest[32];
    fuzz_sha256(material.data(), material.size(), digest);
    std::memcpy(w.data() + 40, digest, 32);
}

void reseal_pq_wire(std::vector<uint8_t> & w) {
    if (w.size() < 80) return;
    const uint64_t h = fuzz_fnv1a64(
        fuzz_fnv1a64(14695981039346656037ULL, w.data(), 40), w.data() + 80, w.size() - 80);
    wr64le(w.data() + 40, h);
    uint8_t digest[32];
    fuzz_sha256(w.data() + 80, w.size() - 80, digest);
    std::memcpy(w.data() + 48, digest, 32);
}

uint32_t fuzz_field_value(Rng & rng, int selector) {
    switch (selector % 8) {
        case 0: return 0u;
        case 1: return 1u;
        case 2: return 2u;
        case 3: return 3u;
        case 4: return 0xFFFFFFFFu;
        case 5: return 0x7FFFFFFFu;
        case 6: return 0x80000000u;
        default: return static_cast<uint32_t>(rng.next());
    }
}

void fuzz_quant_resealed(ModStats & ms, const std::vector<uint8_t> & base, uint64_t seed) {
    Rng rng(seed ^ 0x51445545ULL);
    static const size_t fields[] = {4, 5, 6, 7, 8, 12, 16, 20, 24};
    for (int it = 0; it < 300; ++it) {
        std::vector<uint8_t> w = base;
        const int kind = static_cast<int>(rng.next() % 5u);
        if (kind == 0) {
            const size_t off = fields[rng.next() % (sizeof(fields) / sizeof(fields[0]))];
            const uint32_t v = fuzz_field_value(rng, it);
            if (off == 24) wr64le(w.data() + 24, v);
            else if (off >= 8 && off <= 20) wr32le(w.data() + off, v);
            else w[off] = static_cast<uint8_t>(v & 0xFFu);
        } else if (kind == 1) {
            w[rng.next() % 40u] = static_cast<uint8_t>(rng.next());
        } else if (kind == 2) {
            if (w.size() > 40) {
                const size_t off = 40 + static_cast<size_t>(rng.next() % (w.size() - 40));
                w[off] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
            }
        } else if (kind == 3) {
            if (w.size() >= 44) {
                const size_t off = 40 + static_cast<size_t>(rng.next() % (w.size() - 43));
                wr32le(w.data() + off, static_cast<uint32_t>(rng.next()));
            }
        } else {
            for (int j = 0; j < 3 && w.size() > 40; ++j) {
                const size_t off = 40 + static_cast<size_t>(rng.next() % (w.size() - 40));
                w[off] = static_cast<uint8_t>(rng.next());
            }
        }
        reseal_quant_wire(w);
        std::vector<float> out = {1.0f, 2.0f, 3.0f};
        cyber_llama::kvquant::KvQuantStats st;
        const cyber_llama::kvquant::KvQuantStatus s =
            cyber_llama::kvquant::kv_quant_decode(w.data(), w.size(), out, &st);
        ++ms.malformed_cases;
        if (s == cyber_llama::kvquant::KvQuantStatus::Ok) {
            if (!all_finite(out)) fail(ms, "resealed quant accepted non-finite output");
            if (out.size() != rd32le(w.data() + 12)) fail(ms, "resealed quant decoded size mismatch");
        } else {
            if (!typed_reason(cyber_llama::kvquant::kv_quant_status_reason(s)))
                fail(ms, "resealed quant failure reason untyped");
            if (!out.empty()) fail(ms, "resealed quant failure did not clear output");
        }
    }
}

void fuzz_ec_resealed(ModStats & ms, const std::vector<uint8_t> & base, uint64_t seed) {
    Rng rng(seed ^ 0x45434445ULL);
    static const size_t fields[] = {4, 5, 6, 7, 8, 12, 16, 20, 24, 28};
    for (int it = 0; it < 300; ++it) {
        std::vector<uint8_t> w = base;
        const int kind = static_cast<int>(rng.next() % 5u);
        if (kind == 0) {
            const size_t off = fields[rng.next() % (sizeof(fields) / sizeof(fields[0]))];
            const uint32_t v = fuzz_field_value(rng, it);
            if (off >= 8 && off <= 28) wr32le(w.data() + off, v);
            else w[off] = static_cast<uint8_t>(v & 0xFFu);
        } else if (kind == 1) {
            w[rng.next() % 72u] = static_cast<uint8_t>(rng.next());
        } else if (kind == 2) {
            if (w.size() > 72) {
                const size_t off = 72 + static_cast<size_t>(rng.next() % (w.size() - 72));
                w[off] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
            }
        } else if (kind == 3) {
            if (w.size() >= 76) {
                const size_t off = 72 + static_cast<size_t>(rng.next() % (w.size() - 75));
                wr32le(w.data() + off, static_cast<uint32_t>(rng.next()));
            }
        } else {
            for (int j = 0; j < 3 && w.size() > 72; ++j) {
                const size_t off = 72 + static_cast<size_t>(rng.next() % (w.size() - 72));
                w[off] = static_cast<uint8_t>(rng.next());
            }
        }
        reseal_ec_wire(w);
        std::vector<float> out = {1.0f, 2.0f, 3.0f};
        cyber_llama::kvec::KvEcStats st;
        const cyber_llama::kvec::KvEcStatus s =
            cyber_llama::kvec::kv_ec_decode(w.data(), w.size(), out, &st);
        ++ms.malformed_cases;
        if (s == cyber_llama::kvec::KvEcStatus::Ok) {
            if (!all_finite(out)) fail(ms, "resealed ec accepted non-finite output");
            if (out.size() != rd32le(w.data() + 16)) fail(ms, "resealed ec decoded size mismatch");
        } else {
            if (!typed_reason(cyber_llama::kvec::kv_ec_status_reason(s)))
                fail(ms, "resealed ec failure reason untyped");
            if (!out.empty()) fail(ms, "resealed ec failure did not clear output");
        }
    }
}

void fuzz_pq_resealed(ModStats & ms, const std::vector<uint8_t> & base, uint64_t seed) {
    Rng rng(seed ^ 0x50515545ULL);
    static const size_t fields[] = {4, 5, 6, 7, 8, 12, 16, 20, 24, 25};
    for (int it = 0; it < 300; ++it) {
        std::vector<uint8_t> w = base;
        const int kind = static_cast<int>(rng.next() % 5u);
        if (kind == 0) {
            const size_t off = fields[rng.next() % (sizeof(fields) / sizeof(fields[0]))];
            const uint32_t v = fuzz_field_value(rng, it);
            if (off >= 8 && off <= 20) wr32le(w.data() + off, v);
            else w[off] = static_cast<uint8_t>(v & 0xFFu);
        } else if (kind == 1) {
            w[rng.next() % 80u] = static_cast<uint8_t>(rng.next());
        } else if (kind == 2) {
            if (w.size() > 80) {
                const size_t off = 80 + static_cast<size_t>(rng.next() % (w.size() - 80));
                w[off] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
            }
        } else if (kind == 3) {
            if (w.size() >= 84) {
                const size_t off = 80 + static_cast<size_t>(rng.next() % (w.size() - 83));
                wr32le(w.data() + off, static_cast<uint32_t>(rng.next()));
            }
        } else {
            for (int j = 0; j < 3 && w.size() > 80; ++j) {
                const size_t off = 80 + static_cast<size_t>(rng.next() % (w.size() - 80));
                w[off] = static_cast<uint8_t>(rng.next());
            }
        }
        reseal_pq_wire(w);
        std::vector<float> out = {1.0f, 2.0f, 3.0f};
        cyber_llama::kvpq::KvPqStats st;
        const cyber_llama::kvpq::KvPqStatus s =
            cyber_llama::kvpq::kv_pq_decode(w.data(), w.size(), out, &st);
        ++ms.malformed_cases;
        if (s == cyber_llama::kvpq::KvPqStatus::Ok) {
            if (!all_finite(out)) fail(ms, "resealed pq accepted non-finite output");
            const uint64_t expect = static_cast<uint64_t>(rd32le(w.data() + 8)) *
                                    rd32le(w.data() + 12);
            if (out.size() != expect) fail(ms, "resealed pq decoded size mismatch");
        } else {
            if (!typed_reason(cyber_llama::kvpq::kv_pq_status_reason(s)))
                fail(ms, "resealed pq failure reason untyped");
            if (!out.empty()) fail(ms, "resealed pq failure did not clear output");
        }
    }
}

// ---------------------------------------------------------------------------
// 1. kv_quant_ladder
// ---------------------------------------------------------------------------

void test_quant_ladder() {
    using namespace cyber_llama::kvquant;
    ModStats & ms = reg("kv_quant_ladder");
    Rng rng(g_seed ^ 0x1001ULL);

    struct CfgCase { const char * name; KvQuantConfig cfg; };
    std::vector<CfgCase> cases;
    {
        KvQuantConfig c; c.bits = 8; c.block_size = 32; c.rotate = true;
        cases.push_back({"b8-rot", c});
        c.bits = 4; cases.push_back({"b4-rot", c});
        c.bits = 2; cases.push_back({"b2-rot", c});
        c.bits = 4; c.mode = KvQuantMode::Asymmetric; cases.push_back({"b4-asym", c});
        c.mode = KvQuantMode::Symmetric; c.lossless_raw = true; c.bits = 8;
        cases.push_back({"raw", c});
        c.lossless_raw = false; c.bits = 2; c.codebook = {-1.0f, -0.33f, 0.33f, 1.0f};
        cases.push_back({"codebook", c});
    }

    for (const CfgCase & cc : cases) {
        if (!check(ms, kv_quant_config_valid(cc.cfg),
                   std::string("config_valid false for ") + cc.name)) continue;
        for (int kind = 0; kind < 5; ++kind) {
            const size_t n = (kind == 1) ? 96 : 96 + static_cast<size_t>(kind * 7);
            std::vector<float> data = gen_data(n, kind, rng);
            std::vector<uint8_t> w1, w2;
            KvQuantStats st;
            const KvQuantStatus es = kv_quant_encode(data.data(), n, cc.cfg, w1, &st);
            if (!check(ms, es == KvQuantStatus::Ok,
                       std::string("encode failed ") + cc.name + " kind=" + std::to_string(kind) +
                       " reason=" + kv_quant_status_reason(es))) continue;
            if (!check(ms, st.wire_bytes == w1.size(), "stats.wire_bytes mismatch")) continue;
            if (!check(ms, kv_quant_encode(data.data(), n, cc.cfg, w2, nullptr) == KvQuantStatus::Ok &&
                               w2 == w1, "encode non-deterministic")) continue;
            ++ms.valid_cases;
            std::vector<float> back;
            const KvQuantStatus ds = kv_quant_decode(w1.data(), w1.size(), back);
            if (!check(ms, ds == KvQuantStatus::Ok,
                       std::string("decode failed ") + cc.name + " reason=" +
                       kv_quant_status_reason(ds))) continue;
            check(ms, back.size() == n, "decoded size mismatch");
            check(ms, all_finite(back), "decoded non-finite");
            if (cc.cfg.lossless_raw) {
                check(ms, std::memcmp(back.data(), data.data(), n * sizeof(float)) == 0,
                      "lossless_raw not bit-exact");
            }
        }
    }

    // Invalid inputs.
    {
        KvQuantConfig c; c.bits = 4; c.block_size = 32;
        std::vector<uint8_t> w;
        std::vector<float> nan_data(32, 1.0f);
        nan_data[3] = std::numeric_limits<float>::quiet_NaN();
        KvQuantStatus s = kv_quant_encode(nan_data.data(), nan_data.size(), c, w);
        check(ms, s != KvQuantStatus::Ok && typed_reason(kv_quant_status_reason(s)),
              "NaN input accepted");
        check(ms, w.empty(), "wire not cleared on NaN failure");
        s = kv_quant_encode(nullptr, 32, c, w);
        check(ms, s != KvQuantStatus::Ok && typed_reason(kv_quant_status_reason(s)),
              "nullptr input accepted");
        KvQuantConfig bad = c; bad.block_size = 0;
        check(ms, !kv_quant_config_valid(bad), "invalid block_size accepted");
    }

    // Wire fuzz using representative valid wires.
    for (const CfgCase & cc : cases) {
        std::vector<float> data = gen_data(97, 2, rng);
        std::vector<uint8_t> w;
        if (kv_quant_encode(data.data(), data.size(), cc.cfg, w) != KvQuantStatus::Ok) continue;
        DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            std::vector<float> out = {123.0f, -456.0f};
            KvQuantStats st;
            const KvQuantStatus s = kv_quant_decode(p, len, out, &st);
            r.ok = (s == KvQuantStatus::Ok);
            r.reason = kv_quant_status_reason(s);
            r.out_cleared = out.empty();
            return r;
        };
        fuzz_wire(ms, w, probe, g_seed ^ 0x1100ULL, true);
        fuzz_quant_resealed(ms, w, g_seed ^ 0x1110ULL);
    }
}

// ---------------------------------------------------------------------------
// 2. kv_error_compensation
// ---------------------------------------------------------------------------

void test_error_compensation() {
    using namespace cyber_llama::kvec;
    ModStats & ms = reg("kv_error_compensation");
    Rng rng(g_seed ^ 0x2002ULL);

    struct Case { const char * name; KvEcConfig cfg; };
    std::vector<Case> cases;
    {
        KvEcConfig c; c.bits = 8; c.block_size = 32; c.auto_fallback = false;
        cases.push_back({"b8", c});
        c.bits = 4; cases.push_back({"b4", c});
        c.bits = 2; cases.push_back({"b2", c});
        c.bits = 4; c.dither = true; c.dither_seed = 0x12345678ULL;
        cases.push_back({"b4-dither", c});
        c.dither = false; c.auto_fallback = true; cases.push_back({"b4-auto", c});
        KvEcConfig raw; raw.lossless_raw = true; raw.bits = 8; raw.block_size = 32;
        cases.push_back({"raw", raw});
    }

    for (const Case & cc : cases) {
        if (!check(ms, kv_ec_config_valid(cc.cfg),
                   std::string("config_valid false ") + cc.name)) continue;
        for (int kind = 0; kind < 5; ++kind) {
            std::vector<float> data = gen_data(192 + static_cast<size_t>(kind), kind, rng);
            std::vector<uint8_t> w1, w2;
            KvEcStats st;
            const KvEcStatus es = kv_ec_encode(data.data(), data.size(), cc.cfg, w1, &st);
            if (!check(ms, es == KvEcStatus::Ok,
                       std::string("encode failed ") + cc.name + " kind=" + std::to_string(kind) +
                       " reason=" + kv_ec_status_reason(es))) continue;
            if (!check(ms, kv_ec_encode(data.data(), data.size(), cc.cfg, w2) == KvEcStatus::Ok &&
                               w2 == w1, "encode non-deterministic")) continue;
            ++ms.valid_cases;
            std::vector<float> back;
            const KvEcStatus ds = kv_ec_decode(w1.data(), w1.size(), back);
            if (!check(ms, ds == KvEcStatus::Ok,
                       std::string("decode failed ") + cc.name + " reason=" +
                       kv_ec_status_reason(ds))) continue;
            check(ms, back.size() == data.size(), "decoded size mismatch");
            check(ms, all_finite(back), "decoded non-finite");
            if (cc.cfg.lossless_raw) {
                check(ms, std::memcmp(back.data(), data.data(), data.size() * sizeof(float)) == 0,
                      "lossless_raw not bit-exact");
            }
        }
    }

    {
        KvEcConfig c; c.bits = 4;
        std::vector<uint8_t> w;
        std::vector<float> inf(64, 0.5f);
        inf[7] = std::numeric_limits<float>::infinity();
        KvEcStatus s = kv_ec_encode(inf.data(), inf.size(), c, w);
        check(ms, s != KvEcStatus::Ok && typed_reason(kv_ec_status_reason(s)),
              "Inf input accepted");
        check(ms, w.empty(), "wire not cleared on Inf failure");
        s = kv_ec_encode(nullptr, 8, c, w);
        check(ms, s != KvEcStatus::Ok && typed_reason(kv_ec_status_reason(s)),
              "nullptr input accepted");
    }

    {
        KvEcConfig c; c.bits = 4; c.block_size = 32;
        const std::vector<float> data = gen_data(157, 3, rng);
        std::vector<uint8_t> w;
        check(ms, kv_ec_encode(data.data(), data.size(), c, w, nullptr) == KvEcStatus::Ok,
              "fuzz seed encode failed");
        DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            std::vector<float> out = {7.0f, -9.0f};
            KvEcStats st;
            const KvEcStatus s = kv_ec_decode(p, len, out, &st);
            r.ok = (s == KvEcStatus::Ok);
            r.reason = kv_ec_status_reason(s);
            r.out_cleared = out.empty();
            return r;
        };
        fuzz_wire(ms, w, probe, g_seed ^ 0x2200ULL, true);
        fuzz_ec_resealed(ms, w, g_seed ^ 0x2210ULL);
    }
}

// ---------------------------------------------------------------------------
// 3. kv_entropy_codec
// ---------------------------------------------------------------------------

void test_entropy_codec() {
    using namespace cyber_llama::kventropy;
    ModStats & ms = reg("kv_entropy_codec");
    Rng rng(g_seed ^ 0x3003ULL);

    const KvEntropyMode modes[] = {KvEntropyMode::Fixed, KvEntropyMode::Huffman,
                                   KvEntropyMode::Rice, KvEntropyMode::Rle, KvEntropyMode::Auto};
    std::vector<uint8_t> saved_res32, saved_i8, saved_i4;

    for (KvEntropyMode mode : modes) {
        for (int pattern = 0; pattern < 4; ++pattern) {
            KvEntropyConfig cfg;
            cfg.mode = mode;
            cfg.block_size = 32;
            cfg.row_width = 32;
            const size_t n = 96;
            std::vector<int32_t> r32(n);
            for (size_t i = 0; i < n; ++i) {
                if (pattern == 0) r32[i] = 0;
                else if (pattern == 1) r32[i] = static_cast<int32_t>(i % 5) - 2;
                else if (pattern == 2) r32[i] = (i % 8 == 0) ? 100000 : -3;
                else r32[i] = static_cast<int32_t>(rng.next() & 0xFFFFu) - 32768;
            }
            std::vector<uint8_t> w1, w2;
            KvEntropyStats st;
            const KvEntropyStatus es =
                kv_entropy_encode_residual32(r32.data(), n, cfg, w1, &st);
            if (!check(ms, es == KvEntropyStatus::Ok,
                       "res32 encode mode=" + std::to_string(static_cast<int>(mode)) +
                       " pat=" + std::to_string(pattern) + " reason=" +
                       kv_entropy_status_reason(es))) continue;
            if (!check(ms, kv_entropy_encode_residual32(r32.data(), n, cfg, w2) ==
                                   KvEntropyStatus::Ok && w2 == w1,
                       "res32 non-deterministic")) continue;
            ++ms.valid_cases;
            std::vector<int32_t> back;
            const KvEntropyStatus ds = kv_entropy_decode(w1.data(), w1.size(), back);
            check(ms, ds == KvEntropyStatus::Ok && back == r32, "res32 roundtrip mismatch");
            if (mode == KvEntropyMode::Auto && pattern == 2) saved_res32 = w1;
        }
    }

    // int8
    {
        KvEntropyConfig cfg; cfg.mode = KvEntropyMode::Auto; cfg.block_size = 32;
        std::vector<int8_t> v(96);
        for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int8_t>(rng.next() & 0xFFu);
        std::vector<uint8_t> w;
        KvEntropyStatus s = kv_entropy_encode_int8(v.data(), v.size(), cfg, w);
        if (check(ms, s == KvEntropyStatus::Ok, std::string("int8 encode failed ") +
                                                      kv_entropy_status_reason(s))) {
            ++ms.valid_cases;
            std::vector<int8_t> back;
            KvEntropyStatus ds = kv_entropy_decode_int8(w.data(), w.size(), back);
            check(ms, ds == KvEntropyStatus::Ok && back == v, "int8 roundtrip mismatch");
            saved_i8 = w;
        }
    }
    // int4
    {
        KvEntropyConfig cfg; cfg.mode = KvEntropyMode::Huffman; cfg.block_size = 32;
        std::vector<int8_t> v(95);
        for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<int8_t>((rng.next() % 16u) - 8);
        std::vector<uint8_t> w;
        KvEntropyStatus s = kv_entropy_encode_int4(v.data(), v.size(), cfg, w);
        if (check(ms, s == KvEntropyStatus::Ok, std::string("int4 encode failed ") +
                                                      kv_entropy_status_reason(s))) {
            ++ms.valid_cases;
            std::vector<int8_t> back;
            KvEntropyStatus ds = kv_entropy_decode_int4(w.data(), w.size(), back);
            check(ms, ds == KvEntropyStatus::Ok && back == v, "int4 roundtrip mismatch");
            saved_i4 = w;
        }
    }
    // invalid
    {
        KvEntropyConfig cfg;
        std::vector<uint8_t> w;
        KvEntropyStatus s = kv_entropy_encode_residual32(nullptr, 8, cfg, w);
        check(ms, s != KvEntropyStatus::Ok && typed_reason(kv_entropy_status_reason(s)),
              "nullptr accepted");
        std::vector<int32_t> empty;
        s = kv_entropy_encode_residual32(empty.data(), 0, cfg, w);
        check(ms, s != KvEntropyStatus::Ok && typed_reason(kv_entropy_status_reason(s)),
              "empty accepted");
    }

    if (!saved_res32.empty()) {
        DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            std::vector<int32_t> out = {123, -456};
            KvEntropyStats st;
            const KvEntropyStatus s = kv_entropy_decode(p, len, out, &st);
            r.ok = (s == KvEntropyStatus::Ok);
            r.reason = kv_entropy_status_reason(s);
            r.out_cleared = out.empty();
            return r;
        };
        fuzz_wire(ms, saved_res32, probe, g_seed ^ 0x3300ULL, true);
    }
    if (!saved_i8.empty()) {
        DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            std::vector<int8_t> out = {11, -22};
            const KvEntropyStatus s = kv_entropy_decode_int8(p, len, out);
            r.ok = (s == KvEntropyStatus::Ok);
            r.reason = kv_entropy_status_reason(s);
            r.out_cleared = out.empty();
            return r;
        };
        fuzz_wire(ms, saved_i8, probe, g_seed ^ 0x3301ULL, true);
    }
    if (!saved_i4.empty()) {
        DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            std::vector<int8_t> out = {11, -22};
            const KvEntropyStatus s = kv_entropy_decode_int4(p, len, out);
            r.ok = (s == KvEntropyStatus::Ok);
            r.reason = kv_entropy_status_reason(s);
            r.out_cleared = out.empty();
            return r;
        };
        fuzz_wire(ms, saved_i4, probe, g_seed ^ 0x3302ULL, true);
    }
}

// ---------------------------------------------------------------------------
// 4. kv_head_sharing
// ---------------------------------------------------------------------------

void test_head_sharing() {
    using namespace cyber_llama::kvshare;
    ModStats & ms = reg("kv_head_sharing");
    Rng rng(g_seed ^ 0x4004ULL);

    KvHeadSharingConfig cfg;
    cfg.rank = 2;
    cfg.max_rank = 0;
    cfg.num_clusters = 0;
    cfg.cluster_similarity_threshold = 0.4;
    cfg.max_cluster_rel_error = 0.2;
    cfg.max_head_rel_error = 0.3;
    cfg.lossless_fallback = true;
    check(ms, kv_share_config_valid(cfg), "config_valid false");

    for (int kind = 0; kind < 4; ++kind) {
        const uint32_t H = 4, T = 16, D = 8;
        std::vector<float> blocks;
        if (kind < 2) {
            blocks = gen_lowrank_blocks(H, T, D, 2, rng);
        } else {
            blocks = gen_data(static_cast<size_t>(H) * T * D, kind, rng);
        }
        std::vector<uint8_t> w1, w2;
        KvShareStats st;
        const int32_t rc = kv_share_compress(blocks.data(), H, T, D, cfg, w1, &st);
        if (!check(ms, rc == 0, std::string("compress failed kind=") + std::to_string(kind) +
                                     " reason=" + kv_share_status_reason(static_cast<KvShareStatus>(rc))))
            continue;
        if (!check(ms, kv_share_compress(blocks.data(), H, T, D, cfg, w2) == 0 &&
                               w2 == w1, "compress non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        uint32_t oh = 0, ot = 0, od = 0;
        const int32_t drc = kv_share_decompress(w1.data(), w1.size(), back, &oh, &ot, &od);
        if (!check(ms, drc == 0, std::string("decompress failed reason=") +
                                     kv_share_status_reason(static_cast<KvShareStatus>(drc)))) continue;
        check(ms, back.size() == blocks.size() && oh == H && ot == T && od == D,
              "decoded shape/size mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f, 3.0f};
                const int32_t s = kv_share_decompress(p, len, out);
                r.ok = (s == 0);
                r.reason = kv_share_status_reason(static_cast<KvShareStatus>(s));
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0x4400ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, kv_share_compress(nullptr, 2, 8, 4, cfg, w) != 0, "nullptr accepted");
        KvHeadSharingConfig bad = cfg; bad.rank = 0;
        check(ms, !kv_share_config_valid(bad), "rank0 config accepted");
    }
}

// ---------------------------------------------------------------------------
// 5. spectral_tensor_kv (ASTR)
// ---------------------------------------------------------------------------

void test_spectral_tensor() {
    using namespace cyber_llama::astr;
    ModStats & ms = reg("spectral_tensor_kv");
    Rng rng(g_seed ^ 0x5005ULL);

    AstrConfig cfg;
    cfg.max_rank = 8;
    cfg.min_rank = 0;
    cfg.enforce_error_budget = true;
    cfg.max_rel_error = 0.05;
    cfg.lossless_fallback = true;
    cfg.svd_oversample = 4;
    cfg.svd_power_iters = 2;
    check(ms, astr_config_valid(cfg), "config_valid false");

    for (int kind = 0; kind < 4; ++kind) {
        const uint32_t T = 16, D = 16;
        std::vector<float> data = (kind == 0) ? gen_lowrank_blocks(1, T, D, 3, rng)
                                              : gen_data(static_cast<size_t>(T) * D, kind, rng);
        std::vector<uint8_t> w1, w2;
        AstrStats st;
        const int32_t rc = astr_kv_compress(data.data(), T, D, nullptr, cfg, w1, &st);
        if (!check(ms, rc == 0, std::string("compress failed kind=") + std::to_string(kind) +
                                     " reason=" + astr_status_reason(rc))) continue;
        if (!check(ms, astr_kv_compress(data.data(), T, D, nullptr, cfg, w2) == 0 && w2 == w1,
                   "compress non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        uint32_t ot = 0, od = 0;
        const int32_t drc = astr_kv_decompress(w1.data(), w1.size(), back, &ot, &od);
        if (!check(ms, drc == 0, std::string("decompress failed reason=") + astr_status_reason(drc)))
            continue;
        check(ms, back.size() == data.size() && ot == T && od == D, "decoded shape mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                const int32_t s = astr_kv_decompress(p, len, out);
                r.ok = (s == 0);
                r.reason = astr_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0x5500ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        std::vector<float> d(64, 0.5f);
        check(ms, astr_kv_compress(nullptr, 8, 8, nullptr, cfg, w) != 0, "nullptr accepted");
        d[0] = std::numeric_limits<float>::quiet_NaN();
        int32_t rc = astr_kv_compress(d.data(), 8, 8, nullptr, cfg, w);
        check(ms, rc != 0 && typed_reason(astr_status_reason(rc)), "NaN input accepted");
        AstrConfig bad = cfg; bad.max_rank = kAstrMaxRank + 1;
        check(ms, !astr_config_valid(bad), "bad rank config accepted");
    }
}

// ---------------------------------------------------------------------------
// 6. shard_kv
// ---------------------------------------------------------------------------

void test_shard_kv() {
    using namespace cyber_llama::shardkv;
    ModStats & ms = reg("shard_kv");
    Rng rng(g_seed ^ 0x6006ULL);

    ShardKvConfig cfg;
    cfg.max_rank = 8;
    cfg.rank_energy_tail = 0.01;
    cfg.group_size = 32;
    cfg.target_residual_bits = 2.0;
    cfg.rotate = true;
    cfg.residual_fwht = false;
    cfg.allow_lossless_fallback = false;
    cfg.max_rel_error = 1.0;
    check(ms, shard_kv_config_valid(cfg), "config_valid false");

    for (int kind = 0; kind < 4; ++kind) {
        const uint32_t T = 16, D = 16;
        std::vector<float> data = (kind == 0) ? gen_lowrank_blocks(1, T, D, 3, rng)
                                              : gen_data(static_cast<size_t>(T) * D, kind, rng);
        std::vector<uint8_t> w1, w2;
        ShardKvStats st;
        const ShardKvStatus es = shard_kv_encode(data.data(), T, D, nullptr, cfg, w1, &st);
        if (!check(ms, es == ShardKvStatus::Ok,
                   std::string("encode failed kind=") + std::to_string(kind) + " reason=" +
                   shard_kv_status_reason(es))) continue;
        if (!check(ms, shard_kv_encode(data.data(), T, D, nullptr, cfg, w2) ==
                               ShardKvStatus::Ok && w2 == w1,
                   "encode non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        uint32_t ot = 0, od = 0;
        const ShardKvStatus ds = shard_kv_decode(w1.data(), w1.size(), back, &ot, &od);
        if (!check(ms, ds == ShardKvStatus::Ok,
                   std::string("decode failed reason=") + shard_kv_status_reason(ds))) continue;
        check(ms, back.size() == data.size() && ot == T && od == D, "decoded shape mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        // Query dot on valid wire must be finite; malformed must error.
        std::vector<float> q(static_cast<size_t>(D), 0.5f);
        double dot = 0.0;
        check(ms, shard_kv_query_dot(w1.data(), w1.size(), 0, q.data(), &dot) ==
                       ShardKvStatus::Ok && std::isfinite(dot),
              "query_dot failed on valid wire");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                const ShardKvStatus s = shard_kv_decode(p, len, out);
                r.ok = (s == ShardKvStatus::Ok);
                r.reason = shard_kv_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0x6600ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, shard_kv_encode(nullptr, 8, 8, nullptr, cfg, w) != ShardKvStatus::Ok,
              "nullptr accepted");
        ShardKvConfig bad = cfg; bad.rotate = true; bad.group_size = 0;
        check(ms, !shard_kv_config_valid(bad), "bad group_size accepted");
    }
}

// ---------------------------------------------------------------------------
// 7. kv_outlier_codec
// ---------------------------------------------------------------------------

void test_outlier() {
    using namespace cyber_llama::kvoutlier;
    ModStats & ms = reg("kv_outlier_codec");
    Rng rng(g_seed ^ 0x7007ULL);

    KvOutlierConfig cfg;
    cfg.block_size = 32;
    cfg.outlier_k = 4;
    cfg.select_mode = KvOutlierSelectMode::Channel;
    cfg.outlier_precision = KvOutlierPrecision::F16;
    cfg.base_bits = 4;
    cfg.min_bits = 2;
    cfg.max_bits = 8;
    cfg.rotate = true;
    cfg.adaptive_bits = true;
    cfg.target_rel_error = 0.01;
    cfg.exact_fallback = true;
    check(ms, kv_outlier_config_valid(cfg, 32), "config_valid false");

    for (int kind = 0; kind < 3; ++kind) {
        const size_t rows = 16, width = 32;
        std::vector<float> data = gen_data(rows * width, kind == 0 ? 2 : (kind == 1 ? 0 : 1), rng);
        // channel outliers in kind 0
        if (kind == 0) {
            for (size_t r = 0; r < rows; ++r) data[r * width + 5] *= 40.0f;
        }
        std::vector<uint8_t> w1, w2;
        KvOutlierStats st;
        const KvOutlierStatus es =
            kv_outlier_encode_block(data.data(), rows, width, cfg, w1, &st);
        if (!check(ms, es == KvOutlierStatus::Ok,
                   std::string("encode failed kind=") + std::to_string(kind) + " reason=" +
                   kv_outlier_status_reason(es))) continue;
        if (!check(ms, kv_outlier_encode_block(data.data(), rows, width, cfg, w2) ==
                               KvOutlierStatus::Ok && w2 == w1,
                   "encode non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        size_t orows = 0, owidth = 0;
        const KvOutlierStatus ds =
            kv_outlier_decode_block(w1.data(), w1.size(), back, orows, owidth);
        if (!check(ms, ds == KvOutlierStatus::Ok,
                   std::string("decode failed reason=") + kv_outlier_status_reason(ds))) continue;
        check(ms, back.size() == data.size() && orows == rows && owidth == width,
              "decoded shape mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                size_t rr = 0, ww = 0;
                const KvOutlierStatus s = kv_outlier_decode_block(p, len, out, rr, ww);
                r.ok = (s == KvOutlierStatus::Ok);
                r.reason = kv_outlier_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0x7700ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, kv_outlier_encode_block(nullptr, 4, 4, cfg, w) != KvOutlierStatus::Ok,
              "nullptr accepted");
        KvOutlierConfig bad = cfg; bad.block_size = 3;
        check(ms, !kv_outlier_config_valid(bad, 32), "non-pow2 rotate block accepted");
    }
}

// ---------------------------------------------------------------------------
// 8. kv_dictionary_codec
// ---------------------------------------------------------------------------

void test_dictionary() {
    using namespace cyber_llama::kvdict;
    ModStats & ms = reg("kv_dictionary_codec");
    Rng rng(g_seed ^ 0x8008ULL);

    const uint32_t dim = 8, atoms = 4;
    KvDictDictionary dict;
    dict.dim = dim;
    dict.num_atoms = atoms;
    dict.layer_id = 3;
    dict.train_seed = 11;
    dict.train_max_atoms = 8;
    dict.train_max_iterations = 4;
    dict.atoms.assign(static_cast<size_t>(dim) * atoms, 0.0f);
    // Orthonormal-ish deterministic atoms (cosine rows).
    for (uint32_t a = 0; a < atoms; ++a) {
        double norm2 = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            const double val = std::cos(0.7 * (static_cast<double>(a) + 1.0) *
                                        (static_cast<double>(j) + 1.0));
            dict.atoms[static_cast<size_t>(a) * dim + j] = static_cast<float>(val);
            norm2 += val * val;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(norm2));
        for (uint32_t j = 0; j < dim; ++j) dict.atoms[static_cast<size_t>(a) * dim + j] *= inv;
    }
    check(ms, kv_dict_dictionary_valid(dict), "manual dictionary invalid");

    KvDictCodecConfig cfg;
    cfg.max_sparse_atoms = 4;
    cfg.coefficient_bits = 8;
    cfg.min_residual_bits = 2;
    cfg.max_residual_bits = 4;
    cfg.max_rel_error = 0.05;
    cfg.lossless_fallback = true;
    cfg.max_bits_per_element = 0;
    check(ms, kv_dict_config_valid(cfg), "config_valid false");

    // Serialize dictionary and fuzz dictionary deserializer too.
    std::vector<uint8_t> dwire;
    if (check(ms, kv_dict_serialize_dictionary(dict, dwire) == KvDictStatus::Ok,
              "serialize dictionary failed")) {
        KvDictDictionary back;
        check(ms, kv_dict_deserialize_dictionary(dwire.data(), dwire.size(), back) ==
                           KvDictStatus::Ok && back.dim == dict.dim &&
                       back.num_atoms == dict.num_atoms &&
                       back.atoms == dict.atoms,
              "dictionary roundtrip mismatch");
        ++ms.valid_cases;
        DecodeProbe dprobe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            KvDictDictionary d;
            const KvDictStatus s = kv_dict_deserialize_dictionary(p, len, d);
            r.ok = (s == KvDictStatus::Ok);
            r.reason = kv_dict_status_reason(s);
            r.out_cleared = d.atoms.empty();
            return r;
        };
        fuzz_wire(ms, dwire, dprobe, g_seed ^ 0x8800ULL, true);
    }

    for (int kind = 0; kind < 3; ++kind) {
        const size_t blocks = 6;
        std::vector<float> blocks_data(blocks * dim, 0.0f);
        for (size_t b = 0; b < blocks; ++b) {
            for (uint32_t j = 0; j < dim; ++j) {
                if (kind == 0) {
                    const uint32_t a = static_cast<uint32_t>((b + j) % atoms);
                    blocks_data[b * dim + j] =
                        (a & 1u ? 1.0f : -1.0f) * 0.8f * dict.atoms[a * dim + j];
                } else if (kind == 1) {
                    blocks_data[b * dim + j] = 0.0f;
                } else {
                    blocks_data[b * dim + j] = rng.sym();
                }
            }
        }
        std::vector<uint8_t> w1, w2;
        KvDictStats st;
        const KvDictStatus es = kv_dict_encode(dict, blocks_data.data(), blocks, cfg, w1, &st);
        if (!check(ms, es == KvDictStatus::Ok,
                   std::string("encode failed kind=") + std::to_string(kind) + " reason=" +
                   kv_dict_status_reason(es))) continue;
        if (!check(ms, kv_dict_encode(dict, blocks_data.data(), blocks, cfg, w2) ==
                               KvDictStatus::Ok && w2 == w1,
                   "encode non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        const KvDictStatus ds = kv_dict_decode(w1.data(), w1.size(), back);
        if (!check(ms, ds == KvDictStatus::Ok,
                   std::string("decode failed reason=") + kv_dict_status_reason(ds))) continue;
        check(ms, back.size() == blocks_data.size(), "decoded size mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                KvDictStats st2;
                const KvDictStatus s = kv_dict_decode(p, len, out, &st2);
                r.ok = (s == KvDictStatus::Ok);
                r.reason = kv_dict_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0x8801ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, kv_dict_encode(dict, nullptr, 4, cfg, w) != KvDictStatus::Ok,
              "nullptr accepted");
        KvDictDictionary bad = dict;
        bad.atoms.resize(3);
        check(ms, !kv_dict_dictionary_valid(bad), "bad dictionary size accepted");
    }
}

// ---------------------------------------------------------------------------
// 9. kv_lattice_codec
// ---------------------------------------------------------------------------

void test_lattice() {
    using namespace cyber_llama::kvlattice;
    ModStats & ms = reg("kv_lattice_codec");
    Rng rng(g_seed ^ 0x9009ULL);

    struct CfgCase { const char * name; KvLatticeConfig cfg; };
    std::vector<CfgCase> cases;
    {
        KvLatticeConfig c;
        c.block_size = 64;
        c.lattice = KvLatticeKind::E8;
        c.min_coord_bits = 4;
        c.max_coord_bits = 4;
        c.rotate = true;
        c.max_rel_error = 1.0;
        cases.push_back({"e8-b4", c});
        c.min_coord_bits = 3; c.max_coord_bits = 6; c.lattice = KvLatticeKind::Auto;
        cases.push_back({"auto", c});
        c.lattice = KvLatticeKind::D4; c.rotate = false; c.min_coord_bits = 4; c.max_coord_bits = 4;
        cases.push_back({"d4-norot", c});
        c.lattice = KvLatticeKind::Integer; c.rotate = true;
        cases.push_back({"z8", c});
    }
    for (const CfgCase & cc : cases) {
        if (!check(ms, kv_lattice_config_valid(cc.cfg),
                   std::string("config_valid false ") + cc.name)) continue;
        for (int kind = 0; kind < 4; ++kind) {
            std::vector<float> data = gen_data(128, kind, rng);
            std::vector<uint8_t> w1, w2;
            KvLatticeStats st;
            const KvLatticeStatus es =
                kv_lattice_encode(data.data(), data.size(), cc.cfg, w1, &st);
            if (!check(ms, es == KvLatticeStatus::Ok,
                       std::string("encode failed ") + cc.name + " kind=" +
                           std::to_string(kind) + " reason=" + kv_lattice_status_reason(es)))
                continue;
            if (!check(ms, kv_lattice_encode(data.data(), data.size(), cc.cfg, w2) ==
                                   KvLatticeStatus::Ok && w2 == w1,
                       "encode non-deterministic")) continue;
            ++ms.valid_cases;
            std::vector<float> back;
            const KvLatticeStatus ds = kv_lattice_decode(w1.data(), w1.size(), back);
            if (!check(ms, ds == KvLatticeStatus::Ok,
                       std::string("decode failed reason=") + kv_lattice_status_reason(ds)))
                continue;
            check(ms, back.size() == data.size(), "decoded size mismatch");
            check(ms, all_finite(back), "decoded non-finite");
            if (kind == 0 && std::strcmp(cc.name, "e8-b4") == 0) {
                DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                    ProbeResult r;
                    std::vector<float> out = {1.0f, 2.0f};
                    KvLatticeStats dst;
                    const KvLatticeStatus s = kv_lattice_decode(p, len, out, &dst);
                    r.ok = (s == KvLatticeStatus::Ok);
                    r.reason = kv_lattice_status_reason(s);
                    r.out_cleared = out.empty();
                    return r;
                };
                fuzz_wire(ms, w1, probe, g_seed ^ 0x9900ULL, true);
            }
        }
    }
    {
        KvLatticeConfig c;
        std::vector<uint8_t> w;
        check(ms, kv_lattice_encode(nullptr, 64, c, w) != KvLatticeStatus::Ok,
              "nullptr accepted");
        KvLatticeConfig bad = c; bad.block_size = 7;
        check(ms, !kv_lattice_config_valid(bad), "bad block size accepted");
        std::vector<float> nan(64, 1.0f);
        nan[5] = std::numeric_limits<float>::quiet_NaN();
        KvLatticeStatus s = kv_lattice_encode(nan.data(), nan.size(), c, w);
        check(ms, s != KvLatticeStatus::Ok && typed_reason(kv_lattice_status_reason(s)),
              "NaN input accepted");
    }
}

// ---------------------------------------------------------------------------
// 10. kv_pq_codec
// ---------------------------------------------------------------------------

void test_pq() {
    using namespace cyber_llama::kvpq;
    ModStats & ms = reg("kv_pq_codec");
    Rng rng(g_seed ^ 0xA00AULL);

    KvPqConfig cfg;
    cfg.dim = 8;
    cfg.coarse_centroids = 4;
    cfg.subquantizers = 2;
    cfg.subq_bits = 2;
    cfg.residual_stages = 1;
    cfg.max_iters = 4;
    cfg.seed = 0x1234ULL;
    cfg.exact_fallback = true;
    check(ms, kv_pq_config_valid(cfg), "config_valid false");

    for (int kind = 0; kind < 3; ++kind) {
        const uint32_t vectors = 16, dim = 8;
        std::vector<float> data = gen_lowrank_blocks(1, vectors, dim, 2, rng);
        if (kind == 1) data = gen_data(static_cast<size_t>(vectors) * dim, 2, rng);
        if (kind == 2) {
            data.assign(static_cast<size_t>(vectors) * dim, 0.0f);
            for (size_t i = 0; i < data.size(); ++i) data[i] = 0.25f * rng.sym();
        }
        std::vector<uint8_t> w1, w2;
        KvPqStats st;
        const KvPqStatus es = kv_pq_encode(data.data(), data.size(), cfg, w1, &st);
        if (!check(ms, es == KvPqStatus::Ok,
                   std::string("encode failed kind=") + std::to_string(kind) + " reason=" +
                   kv_pq_status_reason(es))) continue;
        if (!check(ms, kv_pq_encode(data.data(), data.size(), cfg, w2) == KvPqStatus::Ok &&
                               w2 == w1,
                   "encode non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        const KvPqStatus ds = kv_pq_decode(w1.data(), w1.size(), back);
        if (!check(ms, ds == KvPqStatus::Ok,
                   std::string("decode failed reason=") + kv_pq_status_reason(ds))) continue;
        check(ms, back.size() == data.size(), "decoded size mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                KvPqStats st2;
                const KvPqStatus s = kv_pq_decode(p, len, out, &st2);
                r.ok = (s == KvPqStatus::Ok);
                r.reason = kv_pq_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0xAA00ULL, true);
            fuzz_pq_resealed(ms, w1, g_seed ^ 0xAA10ULL);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, kv_pq_encode(nullptr, 64, cfg, w) != KvPqStatus::Ok, "nullptr accepted");
        KvPqConfig bad = cfg; bad.subquantizers = 0;
        check(ms, !kv_pq_config_valid(bad), "bad subquantizers accepted");
    }
}

// ---------------------------------------------------------------------------
// 11. kv_tensor_train_codec
// ---------------------------------------------------------------------------

void test_tensor_train() {
    using namespace cyber_llama::kvtensor;
    ModStats & ms = reg("kv_tensor_train_codec");
    Rng rng(g_seed ^ 0xB00BULL);

    KvTensorCodecConfig cfg;
    cfg.reshape = KvTensorReshape::AsGiven;
    cfg.max_rank = 4;
    cfg.min_rank = 1;
    cfg.max_rel_error = 0.05;
    cfg.max_abs_error = -1.0;
    cfg.max_bytes = 0;
    cfg.core_bit_ladder = {0};
    cfg.lossless_fallback = false;
    cfg.jacobi_sweeps = 16;
    cfg.jacobi_tol = 1e-10;
    check(ms, kv_tensor_config_valid(cfg), "config_valid false");

    for (int kind = 0; kind < 2; ++kind) {
        KvTensorShape sh;
        std::vector<float> data;
        if (kind == 0) {
            sh.d0 = 8; sh.d1 = 8; sh.d2 = 1; sh.matrix = true;
            data = gen_lowrank_blocks(1, 8, 8, 2, rng);
        } else {
            sh.d0 = 4; sh.d1 = 4; sh.d2 = 4; sh.matrix = false;
            // Low-rank tensor as outer product of two vectors + smooth terms.
            data.assign(64, 0.0f);
            std::vector<float> a(4), b(4), c(4);
            for (int i = 0; i < 4; ++i) { a[i] = rng.sym(); b[i] = rng.sym(); c[i] = rng.sym(); }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < 4; ++k)
                        data[(i * 4 + j) * 4 + k] = a[i] * b[j] * c[k] + 0.01f * rng.sym();
        }
        std::vector<uint8_t> w1, w2;
        KvTensorEncodeStats st;
        const KvTensorStatus es = kv_tensor_encode(data.data(), sh, cfg, w1, &st);
        if (!check(ms, es == KvTensorStatus::Ok,
                   std::string("encode failed kind=") + std::to_string(kind) + " reason=" +
                   kv_tensor_status_reason(es))) continue;
        if (!check(ms, kv_tensor_encode(data.data(), sh, cfg, w2) == KvTensorStatus::Ok &&
                               w2 == w1,
                   "encode non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        KvTensorDecodeStats dst;
        const KvTensorStatus ds = kv_tensor_decode(w1.data(), w1.size(), back, &dst);
        if (!check(ms, ds == KvTensorStatus::Ok,
                   std::string("decode failed reason=") + kv_tensor_status_reason(ds))) continue;
        check(ms, back.size() == data.size(), "decoded size mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                KvTensorDecodeStats dst2;
                const KvTensorStatus s = kv_tensor_decode(p, len, out, &dst2);
                r.ok = (s == KvTensorStatus::Ok);
                r.reason = kv_tensor_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0xBB00ULL, true);
        }
    }
    {
        KvTensorShape sh; sh.d0 = 4; sh.d1 = 4; sh.matrix = true;
        std::vector<uint8_t> w;
        check(ms, kv_tensor_encode(nullptr, sh, cfg, w) != KvTensorStatus::Ok, "nullptr accepted");
        KvTensorCodecConfig bad = cfg; bad.max_rank = 0; bad.min_rank = 1;
        check(ms, !kv_tensor_config_valid(bad), "bad rank config accepted");
        std::vector<float> nan(16, 0.5f);
        nan[2] = std::numeric_limits<float>::infinity();
        check(ms, kv_tensor_encode(nan.data(), sh, cfg, w) != KvTensorStatus::Ok,
              "Inf input accepted");
    }
}

// ---------------------------------------------------------------------------
// 12. kv_cross_layer
// ---------------------------------------------------------------------------

void test_cross_layer() {
    using namespace cyber_llama::kvx;
    ModStats & ms = reg("kv_cross_layer");
    Rng rng(g_seed ^ 0xC00CULL);

    KvCrossLayerConfig cfg;
    cfg.max_rank = 2;
    cfg.bits = 4;
    cfg.block_size = 8;
    cfg.ridge_lambda = 1e-3;
    cfg.max_rel_error = 0.5;
    cfg.min_improvement = 0.01;
    cfg.rotate_residual = true;
    cfg.allow_shared_predictor = true;
    cfg.allow_per_head_predictor = true;
    cfg.lossless_fallback = true;
    check(ms, kv_cross_layer_config_valid(cfg), "config_valid false");

    for (int kind = 0; kind < 3; ++kind) {
        const uint32_t L = 3, H = 2, T = 8, D = 8;
        std::vector<float> data;
        if (kind == 0) {
            // Shared across heads/layers with per-layer perturbation.
            data = gen_lowrank_blocks(L * H, T, D, 2, rng);
        } else {
            data = gen_data(static_cast<size_t>(L) * H * T * D, kind, rng);
        }
        std::vector<uint8_t> w1, w2;
        KvCrossLayerStats st;
        const int32_t rc = kv_cross_layer_compress(data.data(), L, H, T, D, cfg, w1, &st);
        if (!check(ms, rc == 0, std::string("compress failed kind=") + std::to_string(kind) +
                                     " reason=" + kvx_status_reason(static_cast<KvxStatus>(rc))))
            continue;
        if (!check(ms, kv_cross_layer_compress(data.data(), L, H, T, D, cfg, w2) == 0 &&
                               w2 == w1,
                   "compress non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        uint32_t ol = 0, oh = 0, ot = 0, od = 0;
        const int32_t drc = kv_cross_layer_decompress(w1.data(), w1.size(), back, &ol, &oh,
                                                      &ot, &od);
        if (!check(ms, drc == 0, std::string("decompress failed reason=") +
                                     kvx_status_reason(static_cast<KvxStatus>(drc)))) continue;
        check(ms, back.size() == data.size() && ol == L && oh == H && ot == T && od == D,
              "decoded shape mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                const int32_t s = kv_cross_layer_decompress(p, len, out);
                r.ok = (s == 0);
                r.reason = kvx_status_reason(static_cast<KvxStatus>(s));
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0xCC00ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, kv_cross_layer_compress(nullptr, 2, 2, 8, 8, cfg, w) != 0, "nullptr accepted");
        KvCrossLayerConfig bad = cfg; bad.bits = 1;
        check(ms, !kv_cross_layer_config_valid(bad), "bad bits accepted");
    }
}

// ---------------------------------------------------------------------------
// 13. kv_autoencoder
// ---------------------------------------------------------------------------

void test_autoencoder() {
    using namespace cyber_llama::kv_autoencoder;
    ModStats & ms = reg("kv_autoencoder");
    Rng rng(g_seed ^ 0xD00DULL);

    const uint32_t dim = 4;
    // Small deterministic low-rank training set.
    std::vector<float> train = gen_lowrank_blocks(1, 32, dim, 1, rng);

    KvAeTrainConfig tcfg;
    tcfg.architecture = KvAeArchitecture::Linear;
    tcfg.dim = dim;
    tcfg.latent_dim = 1;
    tcfg.hidden_dim = 0;
    tcfg.epochs = 5;
    tcfg.learning_rate = 0.02;
    tcfg.optimizer = KvAeOptimizer::Adam;
    tcfg.seed = 0x123456ULL;
    tcfg.max_train_blocks = 64;
    tcfg.l2 = 0.0;
    check(ms, kv_ae_train_config_valid(tcfg), "train config invalid");

    KvAeModel model;
    KvAeTrainStats tst;
    KvAeStatus ts = kv_ae_train(train.data(), train.size(), tcfg, model, &tst);
    if (!check(ms, ts == KvAeStatus::Ok, std::string("train failed reason=") +
                                            kv_ae_status_reason(ts))) return;
    check(ms, kv_ae_model_valid(model), "trained model invalid");
    ++ms.valid_cases;

    std::vector<uint8_t> mwire;
    if (check(ms, kv_ae_serialize_model(model, mwire) == KvAeStatus::Ok,
              "serialize model failed")) {
        KvAeModel mback;
        check(ms, kv_ae_deserialize_model(mwire.data(), mwire.size(), mback) == KvAeStatus::Ok,
              "deserialize model failed");
        check(ms, kv_ae_serialize_model(mback, mwire) == KvAeStatus::Ok && mwire.size() >= 128,
              "model reserialize failed");
        DecodeProbe mprobe = [](const uint8_t * p, size_t len) -> ProbeResult {
            ProbeResult r;
            KvAeModel m;
            const KvAeStatus s = kv_ae_deserialize_model(p, len, m);
            r.ok = (s == KvAeStatus::Ok);
            r.reason = kv_ae_status_reason(s);
            r.out_cleared = m.layers.empty();
            return r;
        };
        fuzz_wire(ms, mwire, mprobe, g_seed ^ 0xDD00ULL, true);
    }

    KvAeCodecConfig ccfg;
    ccfg.max_rel_error = 0.05;
    ccfg.max_bytes_per_block = 0;
    ccfg.min_width = 1;
    ccfg.max_width = 0;
    ccfg.allow_int4 = true;
    ccfg.allow_int8 = true;
    ccfg.lossless_fallback = true;
    check(ms, kv_ae_codec_config_valid(ccfg), "codec config invalid");

    for (int kind = 0; kind < 3; ++kind) {
        const size_t blocks = 6;
        std::vector<float> test = gen_lowrank_blocks(1, blocks, dim, 1, rng);
        if (kind == 1) test = gen_data(blocks * dim, 2, rng);
        if (kind == 2) test.assign(blocks * dim, 0.0f);
        std::vector<uint8_t> w1, w2;
        KvAeStats st;
        const KvAeStatus es = kv_ae_encode(model, test.data(), test.size(), ccfg, w1, &st);
        if (!check(ms, es == KvAeStatus::Ok,
                   std::string("encode failed kind=") + std::to_string(kind) + " reason=" +
                   kv_ae_status_reason(es))) continue;
        if (!check(ms, kv_ae_encode(model, test.data(), test.size(), ccfg, w2) == KvAeStatus::Ok &&
                               w2 == w1,
                   "encode non-deterministic")) continue;
        ++ms.valid_cases;
        std::vector<float> back;
        KvAeDecodeStats dst;
        const KvAeStatus ds = kv_ae_decode(w1.data(), w1.size(), back, &dst);
        if (!check(ms, ds == KvAeStatus::Ok,
                   std::string("decode failed reason=") + kv_ae_status_reason(ds))) continue;
        check(ms, back.size() == test.size(), "decoded size mismatch");
        check(ms, all_finite(back), "decoded non-finite");
        if (kind == 0) {
            DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
                ProbeResult r;
                std::vector<float> out = {1.0f, 2.0f};
                KvAeDecodeStats dst2;
                const KvAeStatus s = kv_ae_decode(p, len, out, &dst2);
                r.ok = (s == KvAeStatus::Ok);
                r.reason = kv_ae_status_reason(s);
                r.out_cleared = out.empty();
                return r;
            };
            fuzz_wire(ms, w1, probe, g_seed ^ 0xDD01ULL, true);
        }
    }
    {
        std::vector<uint8_t> w;
        check(ms, kv_ae_encode(model, nullptr, 8, ccfg, w) != KvAeStatus::Ok, "nullptr accepted");
        std::vector<float> nan(8, 0.5f);
        nan[1] = std::numeric_limits<float>::quiet_NaN();
        KvAeStatus s = kv_ae_encode(model, nan.data(), nan.size(), ccfg, w);
        check(ms, s != KvAeStatus::Ok && typed_reason(kv_ae_status_reason(s)),
              "NaN input accepted");
    }
}

// ---------------------------------------------------------------------------
// 14. kv_codec_guard
// ---------------------------------------------------------------------------

void test_codec_guard() {
    using namespace cyber_llama::kvguard;
    ModStats & ms = reg("kv_codec_guard");

    OwnerKey owner; owner.tenant = "tenant-a"; owner.session = "sess-1";
    GuardPolicy policy;
    policy.allowed_codecs = {"identity.v1", "rle.v1"};
    KvCodecGuard guard(policy);
    GuardContext ctx;
    ctx.owner = owner;
    ctx.session_id = 42;
    ctx.granted_rights = kRightsKnownMask;

    EnvelopeSpec spec;
    spec.codec_id = "identity.v1";
    spec.config = "dtype=f32;layout=row";
    spec.output_dim = 8;
    spec.owner_tag_value = owner_tag(owner);
    spec.session_id = ctx.session_id;
    spec.nonce = 1;
    spec.rights = kRightRead | kRightDecode;
    GuardBlockSpec b0; b0.payload = {1, 2, 3, 4, 5, 6};
    GuardBlockSpec b1; b1.payload = {7, 8, 9};
    spec.blocks = {b0, b1};

    std::vector<uint8_t> env;
    std::string detail;
    GuardCode gc = build_envelope(spec, env, &detail);
    if (!check(ms, gc == GuardCode::Ok, "build_envelope failed: " + detail)) return;
    {
        GuardResult res = guard.inspect(env, ctx);
        check(ms, res.ok(), "valid envelope rejected: " + res.reason);
        check(ms, res.blocks.size() == 2, "valid envelope block count mismatch");
        ++ms.valid_cases;
    }
    // Duplicate envelope and nonce replay detection (fresh guard).
    {
        KvCodecGuard g2(policy);
        GuardResult r1 = g2.inspect(env, ctx);
        GuardResult r2 = g2.inspect(env, ctx);
        check(ms, r1.ok() && !r2.ok() && r2.code == GuardCode::DuplicateEnvelope,
              "duplicate envelope not detected");
        EnvelopeSpec spec2 = spec;
        GuardBlockSpec b2; b2.payload = {9, 8, 7, 6};
        spec2.blocks = {b2};
        std::vector<uint8_t> env2;
        if (check(ms, build_envelope(spec2, env2) == GuardCode::Ok, "build env2 failed")) {
            GuardResult r3 = g2.inspect(env2, ctx);
            check(ms, !r3.ok() && r3.code == GuardCode::ReplayDetected,
                  "nonce replay not detected");
        }
    }

    DecodeProbe probe = [policy, ctx](const uint8_t * p, size_t len) -> ProbeResult {
        ProbeResult r;
        KvCodecGuard g(policy);
        GuardResult res = g.inspect(p, len, ctx);
        r.ok = res.ok();
        r.reason = res.reason;
        r.out_cleared = res.blocks.empty();
        return r;
    };
    fuzz_wire(ms, env, probe, g_seed ^ 0xEE00ULL, true);

    // Adversarial header overrides via builder should never crash inspect.
    for (uint32_t bc : {0u, 3u, 0xFFFFFFFFu}) {
        EnvelopeSpec bad = spec;
        bad.wire_block_count = bc;
        std::vector<uint8_t> be;
        GuardCode c = build_envelope(bad, be);
        if (c == GuardCode::Ok) {
            KvCodecGuard g(policy);
            GuardResult res = g.inspect(be, ctx);
            check(ms, !res.ok() && typed_reason(res.reason),
                  "adversarial block count accepted or untyped");
        }
    }
}

// ---------------------------------------------------------------------------
// 15. kv_codec_registry
// ---------------------------------------------------------------------------

namespace regcallbacks {
using namespace cyber_llama::kvcodec;

KvCodecStatus id_encode(const KvCodecRequest & request,
                        std::vector<uint8_t> & payload,
                        double & relative_error,
                        std::string & detail) {
    (void)detail;
    if (request.data == nullptr && request.size != 0) return KvCodecStatus::InvalidArgument;
    payload.assign(request.data, request.data + request.size);
    relative_error = 0.0;
    return KvCodecStatus::Ok;
}

KvCodecStatus id_decode(const std::vector<uint8_t> & payload,
                        const KvCodecRequest & request,
                        std::vector<uint8_t> & output,
                        std::string & detail) {
    (void)request; (void)detail;
    output = payload;
    return KvCodecStatus::Ok;
}

KvCodecStatus rle_encode(const KvCodecRequest & request,
                         std::vector<uint8_t> & payload,
                         double & relative_error,
                         std::string & detail) {
    (void)detail;
    if (request.data == nullptr && request.size != 0) return KvCodecStatus::InvalidArgument;
    payload.clear();
    for (size_t i = 0; i < request.size; ) {
        size_t j = i + 1;
        while (j < request.size && request.data[j] == request.data[i] && j - i < 255) ++j;
        payload.push_back(request.data[i]);
        payload.push_back(static_cast<uint8_t>(j - i));
        i = j;
    }
    relative_error = 0.0;
    return KvCodecStatus::Ok;
}

KvCodecStatus rle_decode(const std::vector<uint8_t> & payload,
                         const KvCodecRequest & request,
                         std::vector<uint8_t> & output,
                         std::string & detail) {
    (void)request; (void)detail;
    if (payload.size() % 2 != 0) return KvCodecStatus::InvalidPayload;
    output.clear();
    for (size_t i = 0; i < payload.size(); i += 2) {
        if (payload[i + 1] == 0) return KvCodecStatus::InvalidPayload;
        output.insert(output.end(), payload[i + 1], payload[i]);
    }
    return KvCodecStatus::Ok;
}
} // namespace regcallbacks

void test_codec_registry() {
    using namespace cyber_llama::kvcodec;
    ModStats & ms = reg("kv_codec_registry");

    KvCodecRegistry registry;
    KvCodecDescriptor idd;
    idd.id = "identity.v1";
    idd.version = 1;
    idd.capability = "identity";
    idd.streaming = false;
    idd.deterministic = true;
    idd.max_bytes_per_block = 0;
    idd.max_relative_error_bound = 0.0;
    idd.min_quality = 1.0;
    idd.is_lossless = true;
    idd.default_config = "raw";
    check(ms, registry.register_codec(idd, regcallbacks::id_encode, regcallbacks::id_decode) ==
                   KvCodecStatus::Ok, "register identity failed");

    KvCodecDescriptor rled;
    rled = idd;
    rled.id = "rle.v1";
    rled.capability = "rle";
    rled.is_lossless = true;
    rled.default_config = "rle";
    check(ms, registry.register_codec(rled, regcallbacks::rle_encode, regcallbacks::rle_decode) ==
                   KvCodecStatus::Ok, "register rle failed");

    std::vector<uint8_t> data = {1, 1, 1, 2, 3, 3, 3, 3, 0, 0, 9};
    std::vector<uint8_t> env, out;
    KvEncodeRequest req;
    req.codec_id = "identity.v1";
    req.data = data.data();
    req.size = data.size();
    req.config = "raw";
    KvEnvelopeInfo info;
    KvCodecStatus es = encode_kv_envelope(registry, req, env, &info);
    if (!check(ms, es == KvCodecStatus::Ok,
               std::string("encode envelope failed: ") + kv_codec_status_reason(es))) return;
    check(ms, decode_kv_envelope(registry, env, out) == KvCodecStatus::Ok && out == data,
          "identity envelope roundtrip mismatch");
    ++ms.valid_cases;

    req.codec_id = "rle.v1";
    req.config = "rle";
    std::vector<uint8_t> renv, rout;
    check(ms, encode_kv_envelope(registry, req, renv, &info) == KvCodecStatus::Ok,
          "encode rle envelope failed");
    check(ms, decode_kv_envelope(registry, renv, rout) == KvCodecStatus::Ok && rout == data,
          "rle envelope roundtrip mismatch");
    ++ms.valid_cases;

    DecodeProbe probe = [registry](const uint8_t * p, size_t len) -> ProbeResult {
        ProbeResult r;
        std::vector<uint8_t> in;
        if (p != nullptr && len != 0) in.assign(p, p + len);
        std::vector<uint8_t> output = {0xAA, 0xBB, 0xCC};
        KvEnvelopeInfo inf;
        const KvCodecStatus s = decode_kv_envelope(registry, in, output, &inf);
        r.ok = (s == KvCodecStatus::Ok);
        r.reason = kv_codec_status_reason(s);
        // Contract: on failure output is left untouched.
        r.out_cleared = (output.size() == 3 && output[0] == 0xAA &&
                         output[1] == 0xBB && output[2] == 0xCC);
        return r;
    };
    fuzz_wire(ms, env, probe, g_seed ^ 0xF00DULL, true);
    fuzz_wire(ms, renv, probe, g_seed ^ 0xF00EULL, true);

    // Registry validation + malformed registration.
    check(ms, registry.validate().ok(), "registry validate failed");
    check(ms, registry.register_codec(idd, regcallbacks::id_encode,
                                      regcallbacks::id_decode) == KvCodecStatus::DuplicateCodec,
          "duplicate codec accepted");
}

// ---------------------------------------------------------------------------
// 16. kv_quality_eval
// ---------------------------------------------------------------------------

void test_quality_eval() {
    using namespace cyber_llama::kvqe;
    ModStats & ms = reg("kv_quality_eval");
    Rng rng(g_seed ^ 0x1111ULL);

    SyntheticSpec spec;
    spec.pattern = KvPattern::Clustered;
    spec.heads = 2;
    spec.tokens = 16;
    spec.queries = 3;
    spec.dim = 8;
    spec.seed = 0x5245323634ULL;
    spec.clusters = 2;
    spec.low_rank = 2;
    spec.needles = 1;
    FixtureResult fr = make_synthetic_fixture(spec);
    if (!check(ms, fr.status.ok(), "make_synthetic_fixture failed: " + fr.status.token())) return;
    check(ms, fr.fixture.keys.data.size() == 2u * 16u * 8u, "fixture keys size mismatch");

    Status ser_st;
    std::vector<uint8_t> snap = serialize_kv_snapshot(fr.fixture.keys, fr.fixture.queries, &ser_st);
    if (!check(ms, ser_st.ok() && !snap.empty(), "serialize snapshot failed: " + ser_st.token()))
        return;
    SnapshotResult pr = parse_kv_snapshot(snap.data(), snap.size());
    if (check(ms, pr.status.ok(), "parse snapshot roundtrip failed: " + pr.status.token())) {
        check(ms, pr.snapshot.keys.data == fr.fixture.keys.data &&
                       pr.snapshot.queries.data == fr.fixture.queries.data,
              "snapshot roundtrip data mismatch");
        ++ms.valid_cases;
    }
    check(ms, pr.snapshot.keys.heads == fr.fixture.keys.heads &&
                   pr.snapshot.keys.tokens == fr.fixture.keys.tokens &&
                   pr.snapshot.keys.dim == fr.fixture.keys.dim,
          "snapshot roundtrip shape mismatch");

    DecodeProbe probe = [](const uint8_t * p, size_t len) -> ProbeResult {
        ProbeResult r;
        SnapshotResult res = parse_kv_snapshot(p, len);
        r.ok = res.status.ok();
        r.reason = res.status.token();
        r.out_cleared = res.snapshot.keys.data.empty() && res.snapshot.queries.data.empty();
        return r;
    };
    fuzz_wire(ms, snap, probe, g_seed ^ 0x1112ULL, false);

    // Invalid tensor / snapshot inputs.
    {
        KvTensor bad;
        bad.heads = 1; bad.tokens = 2; bad.dim = 3; bad.data = {1.0f, 2.0f}; // wrong size
        Status st = validate_tensor(bad, "keys");
        check(ms, !st.ok() && typed_reason(st.token()), "inconsistent tensor accepted");
        KvTensor nan;
        nan.heads = 1; nan.tokens = 4; nan.dim = 2; nan.data.assign(8, 0.5f);
        nan.data[2] = std::numeric_limits<float>::quiet_NaN();
        st = validate_tensor(nan, "keys");
        check(ms, !st.ok() && typed_reason(st.token()), "NaN tensor accepted");
        Status ser2;
        std::vector<uint8_t> badsnap = serialize_kv_snapshot(bad, fr.fixture.queries, &ser2);
        check(ms, !ser2.ok() && typed_reason(ser2.token()) && badsnap.empty(),
              "bad tensor serialized");
    }

    // Baseline evaluator determinism + report seal on a small fixture.
    {
        CodecRegistry reg = make_baseline_registry();
        EvalRequest req;
        req.keys = fr.fixture.keys;
        req.queries = fr.fixture.queries;
        req.needles = fr.fixture.needles;
        req.fixture_label = fr.fixture.fixture_label;
        req.codec_ids = {"none", "rotate_int4"};
        EvalReport rep1 = evaluate_kv_compression(req, reg);
        EvalReport rep2 = evaluate_kv_compression(req, reg);
        if (check(ms, rep1.status.ok(),
                  "evaluate_kv_compression failed: " + rep1.status.token())) {
            check(ms, rep1.receipt_sha256 == rep2.receipt_sha256,
                  "evaluation non-deterministic");
            check(ms, verify_report_seal(rep1), "report seal verification failed");
            ++ms.valid_cases;
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            g_seed = std::strtoull(argv[++i], nullptr, 0);
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("usage: %s [--seed N]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 2;
        }
    }

    std::printf("[r264] kv codec deterministic fuzz harness seed=0x%016llx\n",
                static_cast<unsigned long long>(g_seed));

    test_quant_ladder();
    test_error_compensation();
    test_entropy_codec();
    test_head_sharing();
    test_spectral_tensor();
    test_shard_kv();
    test_outlier();
    test_dictionary();
    test_lattice();
    test_pq();
    test_tensor_train();
    test_cross_layer();
    test_autoencoder();
    test_codec_guard();
    test_codec_registry();
    test_quality_eval();

    long total_malformed = 0;
    long total_valid = 0;
    int total_fails = 0;
    std::printf("%-26s %8s %10s %6s\n", "module", "valid", "malformed", "fails");
    for (const ModStats & ms : g_stats) {
        std::printf("%-26s %8d %10ld %6d\n", ms.name, ms.valid_cases,
                    ms.malformed_cases, ms.fails);
        total_valid += ms.valid_cases;
        total_malformed += ms.malformed_cases;
        total_fails += ms.fails;
    }
    std::printf("[r264] modules=%zu valid_cases=%ld malformed_cases=%ld failures=%d\n",
                g_stats.size(), total_valid, total_malformed, total_fails);
    return total_fails == 0 ? 0 : 1;
}
