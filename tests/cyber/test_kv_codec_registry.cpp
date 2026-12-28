// Standalone C++17 unit test for the R209 KV-codec registry / selector /
// envelope prototype.
//
// ALL CODECS AND DATA HERE ARE SYNTHETIC. Everything is deterministic CPU
// code; no model quality, hardware or quantum claim is made.

#include "cyber_llama/kv_codec_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;
    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvcodec;

// --- deterministic LCG -------------------------------------------------------

uint64_t g_lcg = 0x209C0DEC12345678ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

// --- little-endian test helpers ---------------------------------------------

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

uint16_t get_u16(const std::vector<uint8_t> & b, size_t off) {
    return static_cast<uint16_t>(b.at(off) | (static_cast<uint16_t>(b.at(off + 1)) << 8));
}

uint32_t get_u32(const std::vector<uint8_t> & b, size_t off) {
    return static_cast<uint32_t>(b.at(off)) |
           (static_cast<uint32_t>(b.at(off + 1)) << 8) |
           (static_cast<uint32_t>(b.at(off + 2)) << 16) |
           (static_cast<uint32_t>(b.at(off + 3)) << 24);
}

void put_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    put_u32(b, bits);
}

float get_f32(const std::vector<uint8_t> & b, size_t off) {
    const uint32_t bits = get_u32(b, off);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

int parse_int_config(const std::string & cfg, const std::string & key, int def) {
    const std::string needle = key + "=";
    const size_t pos = cfg.find(needle);
    if (pos == std::string::npos) return def;
    int v = 0;
    if (std::sscanf(cfg.c_str() + pos + needle.size(), "%d", &v) != 1) return def;
    return v;
}

// --- synthetic float blocks --------------------------------------------------

std::vector<uint8_t> make_block(bool noisy) {
    const size_t n = 256;
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) {
        const double base = std::sin(0.07 * static_cast<double>(i)) +
                            0.35 * std::cos(0.03 * static_cast<double>(i));
        const double noise = (noisy ? 0.35 : 0.002) * (next_unit() * 2.0 - 1.0);
        f[i] = static_cast<float>(base + noise);
    }
    std::vector<uint8_t> bytes(n * 4);
    std::memcpy(bytes.data(), f.data(), bytes.size());
    return bytes;
}

double relative_l2_error(const std::vector<uint8_t> & a,
                         const std::vector<uint8_t> & b) {
    if (a.size() != b.size() || a.size() % 4 != 0) return 1.0;
    const size_t n = a.size() / 4;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float xa = 0.0f, xb = 0.0f;
        std::memcpy(&xa, a.data() + 4 * i, 4);
        std::memcpy(&xb, b.data() + 4 * i, 4);
        const double d = static_cast<double>(xa) - static_cast<double>(xb);
        num += d * d;
        den += static_cast<double>(xa) * static_cast<double>(xa);
    }
    if (den <= 1e-30) return 0.0;
    return std::sqrt(num / den);
}

// --- synthetic codecs --------------------------------------------------------

KvCodecStatus identity_encode(const KvCodecRequest & req, std::vector<uint8_t> & out,
                              double & err, std::string & detail) {
    if (req.data == nullptr || req.size == 0) {
        detail = "empty";
        return KvCodecStatus::InvalidArgument;
    }
    out.assign(req.data, req.data + req.size);
    err = 0.0;
    detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus identity_decode(const std::vector<uint8_t> & payload,
                              const KvCodecRequest & req, std::vector<uint8_t> & out,
                              std::string & detail) {
    if (payload.size() != req.size) {
        detail = "size mismatch";
        return KvCodecStatus::InvalidPayload;
    }
    out = payload;
    detail = "OK";
    return KvCodecStatus::Ok;
}

// Synthetic scalar quantizer: [f32 scale][packed codes], bits in 2..8.
KvCodecStatus sq_encode(const KvCodecRequest & req, std::vector<uint8_t> & out,
                        double & err, std::string & detail) {
    if (req.data == nullptr || req.size == 0 || req.size % 4 != 0) {
        detail = "shape";
        return KvCodecStatus::InvalidArgument;
    }
    const int bits = parse_int_config(req.config, "bits", 8);
    if (bits < 2 || bits > 8) {
        detail = "bits";
        return KvCodecStatus::InvalidConfig;
    }
    const size_t n = req.size / 4;
    std::vector<float> x(n);
    std::memcpy(x.data(), req.data, req.size);
    double maxabs = 0.0;
    for (float v : x) {
        if (!std::isfinite(v)) {
            detail = "non-finite";
            return KvCodecStatus::InvalidPayload;
        }
        maxabs = std::max(maxabs, std::fabs(static_cast<double>(v)));
    }
    const int qmax = (1 << (bits - 1)) - 1;
    const double scale = maxabs > 1e-30 ? maxabs / static_cast<double>(qmax) : 1.0;
    std::vector<uint8_t> codes(n, 0);
    std::vector<float> rec(n, 0.0f);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double q = std::round(static_cast<double>(x[i]) / scale);
        int qi = static_cast<int>(q);
        qi = std::max(-qmax, std::min(qmax, qi));
        codes[i] = static_cast<uint8_t>(qi + qmax);
        const double r = static_cast<double>(qi) * scale;
        rec[i] = static_cast<float>(r);
        const double d = static_cast<double>(x[i]) - r;
        num += d * d;
        den += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    err = den > 1e-30 ? std::sqrt(num / den) : 0.0;
    out.clear();
    put_f32(out, static_cast<float>(scale));
    const size_t total_bits = n * static_cast<size_t>(bits);
    const size_t packed_bytes = (total_bits + 7) / 8;
    out.resize(4 + packed_bytes, 0);
    uint32_t acc = 0;
    int acc_bits = 0;
    size_t out_pos = 4;
    for (size_t i = 0; i < n; ++i) {
        acc |= static_cast<uint32_t>(codes[i]) << acc_bits;
        acc_bits += bits;
        while (acc_bits >= 8) {
            out[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits > 0) out[out_pos++] = static_cast<uint8_t>(acc & 0xFFu);
    detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus sq_decode(const std::vector<uint8_t> & payload,
                        const KvCodecRequest & req, std::vector<uint8_t> & out,
                        std::string & detail) {
    if (payload.size() < 5 || req.size == 0 || req.size % 4 != 0) {
        detail = "payload";
        return KvCodecStatus::InvalidPayload;
    }
    const int bits = parse_int_config(req.config, "bits", 8);
    if (bits < 2 || bits > 8) {
        detail = "bits";
        return KvCodecStatus::InvalidConfig;
    }
    const size_t n = req.size / 4;
    const float scale = get_f32(payload, 0);
    if (!std::isfinite(scale) || scale <= 0.0f) {
        detail = "scale";
        return KvCodecStatus::InvalidPayload;
    }
    const int qmax = (1 << (bits - 1)) - 1;
    const size_t needed = 4 + (n * static_cast<size_t>(bits) + 7) / 8;
    if (payload.size() != needed) {
        detail = "size";
        return KvCodecStatus::InvalidPayload;
    }
    out.resize(req.size);
    uint32_t acc = 0;
    int acc_bits = 0;
    size_t pos = 4;
    for (size_t i = 0; i < n; ++i) {
        while (acc_bits < bits) {
            acc |= static_cast<uint32_t>(payload[pos++]) << acc_bits;
            acc_bits += 8;
        }
        const int code = static_cast<int>(acc & ((1u << bits) - 1u));
        acc >>= bits;
        acc_bits -= bits;
        const float v = static_cast<float>(static_cast<double>(code - qmax) *
                                           static_cast<double>(scale));
        std::memcpy(out.data() + 4 * i, &v, 4);
    }
    detail = "OK";
    return KvCodecStatus::Ok;
}

// Synthetic "fake spectral / low-rank" codec: pair downsample with linear
// interpolation (a deterministic fake low-rank projection).
KvCodecStatus lowrank_encode(const KvCodecRequest & req, std::vector<uint8_t> & out,
                             double & err, std::string & detail) {
    if (req.data == nullptr || req.size == 0 || req.size % 8 != 0) {
        detail = "shape";
        return KvCodecStatus::InvalidArgument;
    }
    const size_t n = req.size / 4;
    std::vector<float> x(n);
    std::memcpy(x.data(), req.data, req.size);
    const size_t kept = n / 2;
    out.clear();
    out.reserve(kept * 4);
    for (size_t i = 0; i < kept; ++i) put_f32(out, x[2 * i]);
    // Reconstruct for measured error.
    std::vector<uint8_t> rec(req.size, 0);
    for (size_t i = 0; i < n; ++i) {
        double v = 0.0;
        if (i % 2 == 0) {
            v = x[i];
        } else {
            const double a = x[i - 1];
            const double b = (i + 1 < n) ? x[i + 1] : x[i - 1];
            v = 0.5 * (a + b);
        }
        const float f = static_cast<float>(v);
        std::memcpy(rec.data() + 4 * i, &f, 4);
    }
    const std::vector<uint8_t> input(req.data, req.data + req.size);
    err = relative_l2_error(input, rec);
    detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus lowrank_decode(const std::vector<uint8_t> & payload,
                             const KvCodecRequest & req, std::vector<uint8_t> & out,
                             std::string & detail) {
    if (req.size == 0 || req.size % 8 != 0 || payload.size() != (req.size / 8) * 4) {
        detail = "shape";
        return KvCodecStatus::InvalidPayload;
    }
    const size_t n = req.size / 4;
    const size_t kept = n / 2;
    std::vector<float> x(n, 0.0f);
    for (size_t i = 0; i < kept; ++i) x[2 * i] = get_f32(payload, 4 * i);
    out.resize(req.size);
    for (size_t i = 0; i < n; ++i) {
        float v;
        if (i % 2 == 0) {
            v = x[i];
        } else {
            const double a = x[i - 1];
            const double b = (i + 1 < n) ? x[i + 1] : x[i - 1];
            v = static_cast<float>(0.5 * (a + b));
        }
        std::memcpy(out.data() + 4 * i, &v, 4);
    }
    detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus failing_encode(const KvCodecRequest &, std::vector<uint8_t> &,
                             double &, std::string & detail) {
    detail = "synthetic encode failure";
    return KvCodecStatus::EncodeFailed;
}

KvCodecStatus failing_decode(const std::vector<uint8_t> &, const KvCodecRequest &,
                             std::vector<uint8_t> &, std::string & detail) {
    detail = "synthetic decode failure";
    return KvCodecStatus::DecodeFailed;
}

KvCodecStatus tamper_encode(const KvCodecRequest & req, std::vector<uint8_t> & out,
                            double & err, std::string & detail) {
    out.assign(req.data, req.data + std::min<size_t>(req.size, 32));
    err = 0.0001;
    detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus tamper_decode(const std::vector<uint8_t> &, const KvCodecRequest &,
                            std::vector<uint8_t> & out, std::string & detail) {
    out.assign(16, 0xAB);
    detail = "synthetic tamper detected";
    return KvCodecStatus::Tamper;
}

KvCodecStatus liar_lossless_encode(const KvCodecRequest & req, std::vector<uint8_t> & out,
                                   double & err, std::string & detail) {
    out.assign(req.data, req.data + req.size);
    std::reverse(out.begin(), out.end());
    err = 0.0;
    detail = "OK";
    return KvCodecStatus::Ok;
}

KvCodecStatus budget_liar_encode(const KvCodecRequest & req, std::vector<uint8_t> & out,
                                 double & err, std::string & detail) {
    out.assign(16, 0x55);
    if (req.size == 0) out.clear();
    err = 0.0001;
    detail = "OK";
    return KvCodecStatus::Ok;
}

// --- registry fixture --------------------------------------------------------

struct Fixture {
    KvCodecRegistry reg;
};

void register_all(Fixture & f) {
    KvCodecDescriptor d;
    d.id = "identity";
    d.version = 1;
    d.capability = "identity";
    d.is_lossless = true;
    d.max_relative_error_bound = 0.0;
    d.min_quality = 1.0;
    d.default_config = "";
    CHECK(kv_codec_ok(f.reg.register_codec(d, identity_encode, identity_decode)));

    KvCodecDescriptor sq;
    sq.id = "sq";
    sq.version = 1;
    sq.capability = "scalar_quant";
    sq.streaming = true;
    sq.is_lossless = false;
    sq.max_relative_error_bound = 1.0;
    sq.min_quality = 0.0;
    sq.default_config = "bits=8";
    CHECK(kv_codec_ok(f.reg.register_codec(sq, sq_encode, sq_decode)));

    KvCodecDescriptor lr;
    lr.id = "fake_lowrank";
    lr.version = 1;
    lr.capability = "fake-spectral-lowrank";
    lr.streaming = false;
    lr.is_lossless = false;
    lr.max_relative_error_bound = 1.0;
    lr.min_quality = 0.0;
    lr.default_config = "mode=pairs";
    CHECK(kv_codec_ok(f.reg.register_codec(lr, lowrank_encode, lowrank_decode)));

    KvCodecDescriptor failing;
    failing.id = "failing";
    failing.version = 1;
    failing.capability = "failing-synthetic";
    failing.max_relative_error_bound = 1.0;
    failing.min_quality = 0.0;
    CHECK(kv_codec_ok(f.reg.register_codec(failing, failing_encode, failing_decode)));

    KvCodecDescriptor tamper;
    tamper.id = "tamper";
    tamper.version = 1;
    tamper.capability = "tampering-synthetic";
    tamper.max_relative_error_bound = 1.0;
    tamper.min_quality = 0.0;
    CHECK(kv_codec_ok(f.reg.register_codec(tamper, tamper_encode, tamper_decode)));

    KvCodecDescriptor liar;
    liar.id = "liar_lossless";
    liar.version = 1;
    liar.capability = "identity";
    liar.is_lossless = true;
    liar.max_relative_error_bound = 0.0;
    liar.min_quality = 1.0;
    // decode = identity_decode would reject size? encode is reversed full size,
    // so use identity_decode (size matches; exact check catches it).
    CHECK(kv_codec_ok(f.reg.register_codec(liar, liar_lossless_encode, identity_decode)));

    KvCodecDescriptor budget;
    budget.id = "budget_liar";
    budget.version = 1;
    budget.capability = "scalar_quant";
    budget.max_bytes_per_block = 8;
    budget.max_relative_error_bound = 1.0;
    budget.min_quality = 0.0;
    // decode not reached: selector rejects on descriptor byte budget.
    CHECK(kv_codec_ok(f.reg.register_codec(budget, budget_liar_encode, identity_decode)));

    KvCodecDescriptor nondet;
    nondet.id = "nondet";
    nondet.version = 1;
    nondet.capability = "identity";
    nondet.deterministic = false;
    nondet.is_lossless = true;
    nondet.max_relative_error_bound = 0.0;
    nondet.min_quality = 1.0;
    CHECK(kv_codec_ok(f.reg.register_codec(nondet, identity_encode, identity_decode)));
}

const KvSelectionCandidate * find_cand(const std::vector<KvSelectionCandidate> & cs,
                                       const std::string & id) {
    for (const auto & c : cs) {
        if (c.codec_id == id) return &c;
    }
    return nullptr;
}

// --- tests -------------------------------------------------------------------

void test_sha256() {
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    uint8_t digest[32];
    sha256_bytes(nullptr, 0, digest);
    CHECK(hex_digest(digest) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

void test_registry() {
    Fixture f;
    register_all(f);
    CHECK(f.reg.size() == 8);
    CHECK(f.reg.validate().ok());
    CHECK(f.reg.find("identity") != nullptr);
    CHECK(f.reg.find("missing") == nullptr);

    // Duplicate (id, version) rejected.
    std::string why;
    KvCodecDescriptor dup;
    dup.id = "identity";
    dup.version = 1;
    dup.capability = "identity";
    dup.is_lossless = true;
    CHECK(f.reg.register_codec(dup, identity_encode, identity_decode, &why) ==
          KvCodecStatus::DuplicateCodec);
    CHECK(why == "RED:duplicate-codec");

    // Same id, new version allowed; version 0 finds highest.
    KvCodecDescriptor v2 = dup;
    v2.version = 2;
    v2.capability = "identity";
    CHECK(kv_codec_ok(f.reg.register_codec(v2, identity_encode, identity_decode)));
    const KvCodecEntry * hi = f.reg.find("identity", 0);
    CHECK(hi != nullptr && hi->descriptor.version == 2);
    const KvCodecEntry * lo = f.reg.find("identity", 1);
    CHECK(lo != nullptr && lo->descriptor.version == 1);
    CHECK(f.reg.find("identity", 3) == nullptr);

    // list is sorted by id then version.
    const auto listed = f.reg.list();
    CHECK(listed.size() == 9);
    for (size_t i = 1; i < listed.size(); ++i) {
        const bool ordered =
            listed[i - 1].id < listed[i].id ||
            (listed[i - 1].id == listed[i].id &&
             listed[i - 1].version < listed[i].version);
        CHECK(ordered);
    }

    // Descriptor validation failures.
    KvCodecDescriptor bad;
    bad.capability = "x";
    bad.id = "";
    CHECK(f.reg.register_codec(bad, identity_encode, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    bad.id = "okid";
    bad.version = 0;
    CHECK(f.reg.register_codec(bad, identity_encode, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    bad.version = 1;
    bad.capability = "";
    CHECK(f.reg.register_codec(bad, identity_encode, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    bad.capability = "x";
    bad.max_relative_error_bound = -0.1;
    CHECK(f.reg.register_codec(bad, identity_encode, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    bad.max_relative_error_bound = std::nan("");
    CHECK(f.reg.register_codec(bad, identity_encode, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    bad.max_relative_error_bound = 1.0;
    bad.is_lossless = true;
    CHECK(f.reg.register_codec(bad, identity_encode, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    bad.is_lossless = false;
    bad.max_relative_error_bound = 0.1;
    KvEncodeFn no_enc;
    CHECK(f.reg.register_codec(bad, no_enc, identity_decode) ==
          KvCodecStatus::InvalidConfig);
    CHECK(f.reg.register_codec(bad, identity_encode, KvDecodeFn()) ==
          KvCodecStatus::InvalidConfig);
    // Failed registrations must not mutate the registry.
    CHECK(f.reg.size() == 9);

    // Cross-entry validation: missing / non-lossless fallback reference.
    KvCodecRegistry badreg;
    KvCodecDescriptor ref;
    ref.id = "sq_ref";
    ref.version = 1;
    ref.capability = "scalar_quant";
    ref.max_relative_error_bound = 1.0;
    ref.lossless_fallback_id = "ghost";
    CHECK(kv_codec_ok(badreg.register_codec(ref, sq_encode, sq_decode)));
    const KvRegistryValidation rv = badreg.validate();
    CHECK(!rv.ok());
    CHECK(rv.status == KvCodecStatus::InvalidConfig);
    CHECK(!rv.issues.empty());
    // Selection on an invalid registry fails closed with RED.
    KvSelectionPolicy pol;
    KvBlockView bv;
    const auto block = make_block(false);
    bv.data = block.data();
    bv.size = block.size();
    const KvBlockSelection sel = select_kv_codec(badreg, pol, bv);
    CHECK(sel.status == KvCodecStatus::InvalidConfig);
    CHECK(sel.reason == "RED:invalid-config");

    ref.id = "sq_ref2";
    ref.lossless_fallback_id = "identity";
    CHECK(kv_codec_ok(badreg.register_codec(ref, sq_encode, sq_decode)));
    const KvRegistryValidation rv2 = badreg.validate();
    CHECK(!rv2.ok()); // fallback id exists but that registry has no identity
}

void test_selector_error_and_ratio() {
    Fixture f;
    register_all(f);
    const auto block = make_block(false);
    KvBlockView bv;
    bv.data = block.data();
    bv.size = block.size();
    bv.block_index = 7;

    // Loose error: sq8 (best actual ratio under bound).
    KvSelectionPolicy p;
    p.max_relative_error = 0.01;
    KvBlockSelection s1 = select_kv_codec(f.reg, p, bv);
    CHECK(s1.status == KvCodecStatus::Ok);
    CHECK(s1.reason == "OK");
    CHECK(s1.codec_id == "sq");
    CHECK(s1.config == "bits=8");
    CHECK(s1.relative_error <= 0.01 + 1e-12);
    CHECK(!s1.fallback_used);
    CHECK(s1.ratio > 2.0);
    CHECK(!s1.envelope.empty());
    std::vector<uint8_t> dec;
    CHECK(kv_codec_ok(decode_kv_envelope(f.reg, s1.envelope, dec)));
    CHECK(dec.size() == block.size());
    CHECK(std::fabs(relative_l2_error(block, dec) - s1.relative_error) < 1e-6);

    // Candidate rejections are visible and typed.
    const auto * c_tamper = find_cand(s1.candidates, "tamper");
    CHECK(c_tamper != nullptr && !c_tamper->eligible &&
          c_tamper->status == KvCodecStatus::Tamper);
    const auto * c_fail = find_cand(s1.candidates, "failing");
    CHECK(c_fail != nullptr && !c_fail->eligible &&
          c_fail->status == KvCodecStatus::EncodeFailed);
    const auto * c_liar = find_cand(s1.candidates, "liar_lossless");
    CHECK(c_liar != nullptr && !c_liar->eligible &&
          c_liar->status == KvCodecStatus::Tamper);
    const auto * c_budget = find_cand(s1.candidates, "budget_liar");
    CHECK(c_budget != nullptr && !c_budget->eligible &&
          c_budget->reason == "RED:descriptor-byte-budget-exceeded");
    const auto * c_nd = find_cand(s1.candidates, "nondet");
    CHECK(c_nd != nullptr && !c_nd->eligible &&
          c_nd->status == KvCodecStatus::NonDeterministic &&
          c_nd->reason == "NODATA:non-deterministic");
    CHECK(c_nd != nullptr && find_cand(s1.candidates, "fake_lowrank") != nullptr);

    // Tighter error: fake lowrank wins on ratio among those meeting the bound
    // (sq8 has a better ratio but violates the error bound).
    KvSelectionPolicy p2 = p;
    p2.max_relative_error = 0.003;
    KvBlockSelection s2 = select_kv_codec(f.reg, p2, bv);
    CHECK(s2.status == KvCodecStatus::Ok);
    CHECK(s2.codec_id == "fake_lowrank");
    CHECK(s2.relative_error <= 0.003 + 1e-12);
    CHECK(!s2.fallback_used);
    for (const auto & c : s2.candidates) {
        if (c.codec_id == "sq") {
            CHECK(!c.eligible);
            CHECK(c.status == KvCodecStatus::ErrorBudgetUnsatisfiable);
        }
    }

    // Very tight error: only lossless qualifies, no fallback flag needed.
    KvSelectionPolicy p3 = p;
    p3.max_relative_error = 0.00001;
    KvBlockSelection s3 = select_kv_codec(f.reg, p3, bv);
    CHECK(s3.status == KvCodecStatus::Ok);
    CHECK(s3.codec_id == "identity");
    CHECK(s3.relative_error == 0.0);
    CHECK(s3.lossless);
    CHECK(!s3.fallback_used);
    CHECK(s3.ratio == 1.0);

    // Determinism: identical call -> identical envelope + receipt.
    KvBlockSelection s1b = select_kv_codec(f.reg, p, bv);
    CHECK(s1b.envelope == s1.envelope);
    CHECK(s1b.receipt_sha256 == s1.receipt_sha256);
    CHECK(s1b.receipt_sha256 == sha256_hex(s1.receipt_canonical));
    CHECK(s1.receipt_sha256.size() == 64);
    CHECK(s1.receipt_canonical.find("fallback_reason=") != std::string::npos);
    // Different block bytes -> different receipt.
    auto block2 = make_block(false);
    CHECK(block2 != block);
    KvBlockView bv2 = bv;
    bv2.data = block2.data();
    bv2.size = block2.size();
    KvBlockSelection s1c = select_kv_codec(f.reg, p, bv2);
    CHECK(s1c.receipt_sha256 != s1.receipt_sha256);
}

void test_selector_budgets_and_fallback() {
    Fixture f;
    register_all(f);
    const auto block = make_block(false);
    KvBlockView bv;
    bv.data = block.data();
    bv.size = block.size();

    // Bit budget forces sq4 (requested via block config) despite looser error.
    KvSelectionPolicy pb;
    pb.max_relative_error = 0.1;
    pb.bit_budget = 1500; // 187 bytes max
    bv.config = "bits=4";
    KvBlockSelection sb = select_kv_codec(f.reg, pb, bv);
    CHECK(sb.status == KvCodecStatus::Ok);
    CHECK(sb.codec_id == "sq");
    CHECK(sb.config == "bits=4");
    CHECK(sb.encoded_bytes * 8 <= pb.bit_budget);
    CHECK(!sb.fallback_used);

    // Tight error + budget: nothing fits -> lossless fallback with typed reason.
    KvSelectionPolicy pbf = pb;
    pbf.max_relative_error = 0.001;
    KvBlockSelection sbf = select_kv_codec(f.reg, pbf, bv);
    bv.config.clear();
    CHECK(sbf.status == KvCodecStatus::Ok);
    CHECK(sbf.codec_id == "identity");
    CHECK(sbf.fallback_used);
    CHECK(sbf.reason == "OK:lossless-fallback");
    CHECK(sbf.fallback_reason.rfind("NODATA:", 0) == 0 ||
          sbf.fallback_reason.rfind("RED:", 0) == 0);
    CHECK(sbf.receipt_sha256 == sha256_hex(sbf.receipt_canonical));
    std::vector<uint8_t> dec;
    CHECK(kv_codec_ok(decode_kv_envelope(f.reg, sbf.envelope, dec)));
    CHECK(dec == block);

    // Same policy without fallback fails closed and reports typed NODATA.
    KvSelectionPolicy pnf = pbf;
    pnf.require_lossless_fallback = false;
    KvBlockSelection snf = select_kv_codec(f.reg, pnf, bv);
    CHECK(snf.status == KvCodecStatus::ErrorBudgetUnsatisfiable);
    CHECK(snf.reason == "NODATA:error-budget-unsatisfiable");
    CHECK(!snf.fallback_used);
    CHECK(snf.envelope.empty());

    // Tiny byte budget with no fallback -> byte budget NODATA (error bound 1).
    KvSelectionPolicy pbyte;
    pbyte.max_relative_error = 1.0;
    pbyte.byte_budget_per_block = 20;
    pbyte.require_lossless_fallback = false;
    KvBlockSelection sbyte = select_kv_codec(f.reg, pbyte, bv);
    CHECK(sbyte.status == KvCodecStatus::ByteBudgetUnsatisfiable ||
          sbyte.status == KvCodecStatus::ErrorBudgetUnsatisfiable);
    CHECK(!sbyte.fallback_used);
    CHECK(sbyte.envelope.empty());

    // Tiny bit budget -> bit budget NODATA.
    KvSelectionPolicy pbit;
    pbit.max_relative_error = 0.1;
    pbit.bit_budget = 100; // 12 bytes max
    pbit.require_lossless_fallback = false;
    KvBlockSelection sbit = select_kv_codec(f.reg, pbit, bv);
    CHECK(sbit.status == KvCodecStatus::BitBudgetUnsatisfiable);
    CHECK(sbit.reason == "NODATA:bit-budget-unsatisfiable");

    // Explicit fallback id missing -> NoFallback NODATA.
    KvSelectionPolicy pmiss = pnf;
    pmiss.require_lossless_fallback = true;
    pmiss.lossless_fallback_id = "no_such_lossless";
    KvBlockSelection smiss = select_kv_codec(f.reg, pmiss, bv);
    CHECK(smiss.status == KvCodecStatus::NoFallback);
    CHECK(smiss.reason == "NODATA:no-lossless-fallback");
}

void test_fixed_controls() {
    Fixture f;
    register_all(f);
    const auto block = make_block(false);
    KvBlockView bv;
    bv.data = block.data();
    bv.size = block.size();

    // Fixed sq8 control under loose policy picks sq8 exactly like auto.
    KvSelectionPolicy pf;
    pf.mode = KvSelectionMode::FixedCodec;
    pf.fixed_codec_id = "sq";
    pf.fixed_codec_version = 1;
    pf.max_relative_error = 0.01;
    KvBlockSelection sf = select_kv_codec(f.reg, pf, bv);
    CHECK(sf.status == KvCodecStatus::Ok);
    CHECK(sf.codec_id == "sq");
    CHECK(sf.config == "bits=8");
    CHECK(!sf.fallback_used);

    // Fixed sq4 control asks for bits=4; under 2% error it violates and falls
    // back to lossless (where auto would have picked sq8).
    KvSelectionPolicy pf4 = pf;
    pf4.max_relative_error = 0.02;
    bv.config = "bits=4";
    KvBlockSelection sf4 = select_kv_codec(f.reg, pf4, bv);
    bv.config.clear();
    CHECK(sf4.status == KvCodecStatus::Ok);
    CHECK(sf4.codec_id == "identity");
    CHECK(sf4.fallback_used);
    CHECK(sf4.fallback_reason == "NODATA:error-budget-unsatisfiable");

    KvSelectionPolicy pauto = pf4;
    pauto.mode = KvSelectionMode::PerBlock;
    KvBlockSelection sauto = select_kv_codec(f.reg, pauto, bv);
    CHECK(sauto.status == KvCodecStatus::Ok);
    CHECK(sauto.codec_id == "sq");
    CHECK(!sauto.fallback_used);
    CHECK(sauto.encoded_bytes < sf4.encoded_bytes);

    // Fixed failing codec -> lossless fallback, RED reason.
    KvSelectionPolicy pff = pf;
    pff.max_relative_error = 0.01;
    pff.fixed_codec_id = "failing";
    KvBlockSelection sff = select_kv_codec(f.reg, pff, bv);
    CHECK(sff.status == KvCodecStatus::Ok);
    CHECK(sff.codec_id == "identity");
    CHECK(sff.fallback_used);
    CHECK(sff.fallback_reason == "RED:encode-failed");

    // Fixed tampering codec -> verify gate rejects, lossless fallback.
    KvSelectionPolicy pft = pf;
    pft.max_relative_error = 0.01;
    pft.fixed_codec_id = "tamper";
    KvBlockSelection sft = select_kv_codec(f.reg, pft, bv);
    CHECK(sft.status == KvCodecStatus::Ok);
    CHECK(sft.codec_id == "identity");
    CHECK(sft.fallback_used);
    CHECK(sft.fallback_reason == "RED:tamper");

    // Fixed unknown codec -> NODATA not-found.
    KvSelectionPolicy pfu = pf;
    pfu.fixed_codec_id = "does_not_exist";
    KvBlockSelection sfu = select_kv_codec(f.reg, pfu, bv);
    CHECK(sfu.status == KvCodecStatus::NotFound);
    CHECK(sfu.reason == "NODATA:codec-not-found");

    // Policy validation.
    KvSelectionPolicy bad = pf;
    bad.fixed_codec_id.clear();
    std::string why;
    CHECK(validate_kv_selection_policy(bad, &why) == KvCodecStatus::InvalidConfig);
    bad = pf;
    bad.max_relative_error = 1.5;
    CHECK(validate_kv_selection_policy(bad, &why) == KvCodecStatus::InvalidConfig);
    bad.max_relative_error = -0.01;
    CHECK(validate_kv_selection_policy(bad, &why) == KvCodecStatus::InvalidConfig);

    // Empty / null block inputs fail closed RED.
    KvBlockView empty;
    KvSelectionPolicy okp;
    KvBlockSelection se = select_kv_codec(f.reg, okp, empty);
    CHECK(se.status == KvCodecStatus::InvalidArgument);
    CHECK(se.reason == "RED:invalid-argument");
    std::vector<KvBlockView> none;
    KvSelectionResult rn = select_kv_codecs(f.reg, okp, none);
    CHECK(rn.status == KvCodecStatus::InvalidArgument);
    CHECK(rn.blocks.empty());
    CHECK(rn.receipt_sha256 == sha256_hex(rn.receipt_canonical));
}

void test_envelope() {
    Fixture f;
    register_all(f);
    const auto block = make_block(false);

    KvEncodeRequest req;
    req.codec_id = "identity";
    req.codec_version = 1;
    req.data = block.data();
    req.size = block.size();
    req.block_index = 3;
    std::vector<uint8_t> env;
    KvEnvelopeInfo info;
    std::string det;
    CHECK(kv_codec_ok(encode_kv_envelope(f.reg, req, env, &info, &det)));
    CHECK(det == "OK");
    CHECK(env.size() == kKvEnvelopeHeaderBytes + std::string("identity").size() +
                             block.size());
    CHECK(info.codec_id == "identity");
    CHECK(info.codec_version == 1);
    CHECK(info.lossless);
    CHECK(info.relative_error == 0.0);
    CHECK(info.payload_bytes == block.size());
    // Header fields: magic, envelope version, codec_version.
    CHECK(env[0] == 'K' && env[1] == 'V' && env[2] == 'C' && env[3] == 'R');
    CHECK(get_u16(env, 4) == kKvEnvelopeVersion);
    CHECK(get_u32(env, 8) == 1u);

    std::vector<uint8_t> out;
    KvEnvelopeInfo dinfo;
    CHECK(kv_codec_ok(decode_kv_envelope(f.reg, env, out, &dinfo, &det)));
    CHECK(out == block);
    CHECK(dinfo.codec_id == "identity");
    CHECK(dinfo.lossless);
    CHECK(dinfo.relative_error == 0.0);

    // Lossy sq envelope round trip.
    KvEncodeRequest sqreq = req;
    sqreq.codec_id = "sq";
    sqreq.config = "bits=8";
    std::vector<uint8_t> sqenv;
    KvEnvelopeInfo sqinfo;
    CHECK(kv_codec_ok(encode_kv_envelope(f.reg, sqreq, sqenv, &sqinfo)));
    std::vector<uint8_t> sqout;
    CHECK(kv_codec_ok(decode_kv_envelope(f.reg, sqenv, sqout, &dinfo)));
    CHECK(sqout.size() == block.size());
    CHECK(!dinfo.lossless);
    CHECK(dinfo.config == "bits=8");
    CHECK(dinfo.payload_bytes == sqinfo.payload_bytes);
    CHECK(std::fabs(relative_l2_error(block, sqout) - sqinfo.relative_error) < 1e-9);

    // Tamper: flip a payload byte -> checksum mismatch, output untouched.
    {
        std::vector<uint8_t> bad = env;
        bad.back() ^= 0x01u;
        std::vector<uint8_t> sentinel(4, 0xEE);
        CHECK(decode_kv_envelope(f.reg, bad, sentinel, nullptr, &det) ==
              KvCodecStatus::ChecksumMismatch);
        CHECK(det.find("checksum") != std::string::npos);
        CHECK(sentinel == std::vector<uint8_t>(4, 0xEE));
    }
    // Tamper: flip SHA byte -> sha mismatch (checksum field untouched).
    {
        std::vector<uint8_t> bad = env;
        bad[56] ^= 0x80u;
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::ShaMismatch);
    }
    // Tamper: flip checksum byte -> checksum mismatch.
    {
        std::vector<uint8_t> bad = env;
        bad[48] ^= 0x01u;
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::ChecksumMismatch);
    }
    // Tamper: change codec_version in header -> checksum covers it.
    {
        std::vector<uint8_t> bad = env;
        bad[8] = 2;
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::ChecksumMismatch);
    }
    // Bad magic / version.
    {
        std::vector<uint8_t> bad = env;
        bad[0] = 'X';
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::BadMagic);
        bad = env;
        bad[4] = 9;
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::UnsupportedVersion);
    }
    // Truncated / trailing bytes.
    {
        std::vector<uint8_t> bad(env.begin(), env.begin() + 20);
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::Truncated);
        bad.assign(env.begin(), env.end() - 1);
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::Truncated);
        bad = env;
        bad.push_back(0);
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::MalformedEnvelope);
    }
    // Malformed field lengths (id_len absurd) rejected before allocation.
    {
        std::vector<uint8_t> bad = env;
        bad[12] = 0xFF;
        bad[13] = 0xFF;
        bad[14] = 0xFF;
        bad[15] = 0x7F;
        CHECK(decode_kv_envelope(f.reg, bad, out) == KvCodecStatus::MalformedEnvelope);
    }
    // Unknown codec in a different registry -> NODATA:codec-not-found.
    {
        KvCodecRegistry other;
        CHECK(kv_codec_ok(other.register_codec(
            [] {
                KvCodecDescriptor d;
                d.id = "other";
                d.version = 1;
                d.capability = "identity";
                d.is_lossless = true;
                return d;
            }(),
            identity_encode, identity_decode)));
        CHECK(decode_kv_envelope(other, env, out) == KvCodecStatus::NotFound);
    }
    // Encode errors.
    {
        KvEncodeRequest bad = req;
        bad.codec_id = "missing";
        CHECK(encode_kv_envelope(f.reg, bad, env) == KvCodecStatus::NotFound);
        bad = req;
        bad.data = nullptr;
        bad.size = 0;
        CHECK(encode_kv_envelope(f.reg, bad, env) == KvCodecStatus::InvalidArgument);
        bad = req;
        bad.codec_id = "failing";
        CHECK(encode_kv_envelope(f.reg, bad, env) == KvCodecStatus::EncodeFailed);
        bad = req;
        bad.codec_id = "sq";
        bad.config = "bits=99";
        CHECK(encode_kv_envelope(f.reg, bad, env) == KvCodecStatus::InvalidConfig);
    }
}

void test_multi_block_controls() {
    Fixture f;
    register_all(f);
    const auto smooth = make_block(false);
    const auto noisy = make_block(true);
    std::vector<KvBlockView> blocks(2);
    blocks[0].data = smooth.data();
    blocks[0].size = smooth.size();
    blocks[0].block_index = 0;
    blocks[1].data = noisy.data();
    blocks[1].size = noisy.size();
    blocks[1].block_index = 1;

    // Per-block selection can use different codecs per block.
    KvSelectionPolicy pp;
    pp.mode = KvSelectionMode::PerBlock;
    pp.max_relative_error = 0.003;
    KvSelectionResult rp = select_kv_codecs(f.reg, pp, blocks);
    CHECK(rp.status == KvCodecStatus::Ok);
    CHECK(rp.blocks.size() == 2);
    CHECK(rp.blocks[0].status == KvCodecStatus::Ok);
    CHECK(rp.blocks[1].status == KvCodecStatus::Ok);
    CHECK(rp.blocks[0].relative_error <= 0.003 + 1e-12);
    CHECK(rp.blocks[1].relative_error <= 0.003 + 1e-12);
    // Smooth block uses fake lowrank; the noisy block cannot meet the bound
    // with a lossy synthetic codec and stays lossless.
    CHECK(rp.blocks[0].codec_id == "fake_lowrank");
    CHECK(rp.blocks[1].codec_id == "identity");
    CHECK(rp.blocks[0].encoded_bytes < smooth.size());
    CHECK(rp.receipt_sha256 == sha256_hex(rp.receipt_canonical));
    for (const auto & b : rp.blocks) {
        CHECK(b.receipt_sha256 == sha256_hex(b.receipt_canonical));
    }

    // Global uniform: single codec for both blocks, and total bytes >= per-block
    // (uniform is constrained by the hardest block).
    KvSelectionPolicy pu = pp;
    pu.mode = KvSelectionMode::GlobalUniform;
    KvSelectionResult ru = select_kv_codecs(f.reg, pu, blocks);
    CHECK(ru.status == KvCodecStatus::Ok);
    CHECK(ru.blocks.size() == 2);
    CHECK(ru.blocks[0].codec_id == ru.blocks[1].codec_id);
    CHECK(ru.blocks[0].codec_id == "identity");
    CHECK(ru.blocks[0].codec_version == ru.blocks[1].codec_version);
    uint64_t total_p = 0, total_u = 0;
    for (const auto & b : rp.blocks) total_p += b.encoded_bytes;
    for (const auto & b : ru.blocks) total_u += b.encoded_bytes;
    CHECK(total_p < total_u);
    CHECK(ru.receipt_sha256 == sha256_hex(ru.receipt_canonical));

    // Determinism of multi-block batch.
    KvSelectionResult ru2 = select_kv_codecs(f.reg, pu, blocks);
    CHECK(ru2.receipt_sha256 == ru.receipt_sha256);
    CHECK(ru2.blocks[0].envelope == ru.blocks[0].envelope);
    CHECK(ru2.blocks[1].envelope == ru.blocks[1].envelope);

    // Fixed-codec control across blocks: fixed sq8 with loose bound picks sq8.
    KvSelectionPolicy pf;
    pf.mode = KvSelectionMode::FixedCodec;
    pf.fixed_codec_id = "sq";
    pf.max_relative_error = 0.05;
    KvSelectionResult rf = select_kv_codecs(f.reg, pf, blocks);
    CHECK(rf.status == KvCodecStatus::Ok);
    CHECK(rf.blocks[0].codec_id == "sq" && rf.blocks[1].codec_id == "sq");
    CHECK(!rf.blocks[0].fallback_used && !rf.blocks[1].fallback_used);

    // Fixed-codec control with too-tight bound falls back uniformly to lossless.
    KvSelectionPolicy pft = pf;
    pft.max_relative_error = 0.00001;
    KvSelectionResult rft = select_kv_codecs(f.reg, pft, blocks);
    CHECK(rft.status == KvCodecStatus::Ok);
    CHECK(rft.blocks[0].codec_id == "identity");
    CHECK(rft.blocks[1].codec_id == "identity");
    CHECK(rft.blocks[0].fallback_used && rft.blocks[1].fallback_used);

    // Fixed unknown codec in batch -> all blocks fail with NODATA:not-found.
    KvSelectionPolicy pfu = pf;
    pfu.fixed_codec_id = "nope";
    KvSelectionResult rfu = select_kv_codecs(f.reg, pfu, blocks);
    CHECK(rfu.status == KvCodecStatus::NotFound);
    CHECK(rfu.reason == "NODATA:codec-not-found");
    CHECK(rfu.blocks.size() == 2);
    CHECK(rfu.blocks[0].status == KvCodecStatus::NotFound);

    // Batch with an empty block fails closed.
    std::vector<KvBlockView> mixed = blocks;
    KvBlockView empty;
    empty.block_index = 9;
    mixed.push_back(empty);
    KvSelectionResult rm = select_kv_codecs(f.reg, pp, mixed);
    CHECK(rm.status == KvCodecStatus::InvalidArgument);
}

void test_empty_registry() {
    KvCodecRegistry empty;
    const auto block = make_block(false);
    KvBlockView bv;
    bv.data = block.data();
    bv.size = block.size();
    KvSelectionPolicy p;
    p.max_relative_error = 0.01;
    KvBlockSelection s = select_kv_codec(empty, p, bv);
    CHECK(s.status == KvCodecStatus::NoFallback);
    CHECK(s.reason == "NODATA:no-lossless-fallback");
    CHECK(empty.validate().ok());
}

} // namespace

int main() {
    test_sha256();
    test_registry();
    test_selector_error_and_ratio();
    test_selector_budgets_and_fallback();
    test_fixed_controls();
    test_envelope();
    test_multi_block_controls();
    test_empty_registry();

    std::printf("kv_codec_registry: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
