// Standalone C++17 unit test for the clean-room deterministic learned
// dictionary / sparse-coding KV codec.
//
// Zero external test framework dependencies.  All KV blocks, dictionary-like
// mixtures, noise and OOD inputs are SYNTHETIC and deterministic.  This is
// classical CPU numerical code; no quantum algorithm or speedup is claimed.

#include "cyber_llama/kv_dictionary_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

using namespace cyber_llama::kvdict;

// Deterministic LCG independent of any module RNG.
uint64_t g_lcg = 0x9e3779b97f4a7c15ULL;

void reset_lcg(uint64_t seed) { g_lcg = seed; }

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

double next_gauss() {
    double u1 = next_unit();
    if (u1 < 1e-15) u1 = 1e-15;
    const double u2 = next_unit();
    return std::sqrt(-2.0 * std::log(u1)) *
           std::cos(6.28318530717958647692 * u2);
}

uint32_t rd_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void wr_u64_le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint64_t fnv1a64(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Recomputes the header checksum and SHA-256 after a test mutation so the
// payload parser is exercised independently of integrity checks.
void resign_wire(std::vector<uint8_t> & wire) {
    const uint32_t payload_bytes = rd_u32_le(wire.data() + 32);
    uint64_t checksum = fnv1a64(14695981039346656037ULL, wire.data(), 64);
    checksum = fnv1a64(checksum, wire.data() + kKvDictHeaderBytes,
                       payload_bytes);
    wr_u64_le(wire.data() + 64, checksum);
    std::vector<uint8_t> material;
    material.reserve(72 + payload_bytes);
    material.insert(material.end(), wire.begin(), wire.begin() + 72);
    material.insert(material.end(), wire.begin() + kKvDictHeaderBytes,
                    wire.begin() + kKvDictHeaderBytes + payload_bytes);
    uint8_t digest[32];
    kv_dict_sha256_bytes(material.data(), material.size(), digest);
    std::memcpy(wire.data() + 72, digest, 32);
}

struct Fixture {
    uint32_t dim = 64;
    uint32_t k_true = 8;
    std::vector<double> basis; // k_true x dim orthonormal atoms
    std::vector<float> train;  // balanced 2-sparse mixtures + noise
    std::vector<float> test;   // random 2-sparse mixtures + noise
};

// Synthetic dictionary-like KV fixture.  Training blocks are deterministic
// balanced 2-atom mixtures (all pairs, all four sign combinations, repeated)
// with small Gaussian noise; the balanced design gives the true atoms
// distinct covariance eigenvalues so SVD can recover the dictionary subspace
// exactly.  Test blocks are random 2-atom mixtures of the same atoms plus
// independent noise (and are NOT copied from training).
Fixture make_fixture() {
    Fixture fx;
    const uint32_t D = fx.dim;
    const uint32_t K = fx.k_true;
    fx.basis.assign(static_cast<size_t>(K) * D, 0.0);
    reset_lcg(0x9e3779b97f4a7c15ULL);
    for (uint32_t k = 0; k < K; ++k) {
        for (uint32_t i = 0; i < D; ++i) {
            fx.basis[static_cast<size_t>(k) * D + i] = next_gauss();
        }
        for (uint32_t p = 0; p < k; ++p) {
            double dot = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                dot += fx.basis[static_cast<size_t>(k) * D + i] *
                       fx.basis[static_cast<size_t>(p) * D + i];
            }
            for (uint32_t i = 0; i < D; ++i) {
                fx.basis[static_cast<size_t>(k) * D + i] -=
                    dot * fx.basis[static_cast<size_t>(p) * D + i];
            }
        }
        double n2 = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            const double v = fx.basis[static_cast<size_t>(k) * D + i];
            n2 += v * v;
        }
        const double inv = 1.0 / std::sqrt(n2);
        for (uint32_t i = 0; i < D; ++i) {
            fx.basis[static_cast<size_t>(k) * D + i] *= inv;
        }
    }

    const int reps = 3;
    for (int rep = 0; rep < reps; ++rep) {
        for (uint32_t a = 0; a < K; ++a) {
            for (uint32_t b = a + 1; b < K; ++b) {
                const double wa = std::pow(0.82, static_cast<double>(a));
                const double wb = std::pow(0.82, static_cast<double>(b));
                for (int sa = -1; sa <= 1; sa += 2) {
                    for (int sb = -1; sb <= 1; sb += 2) {
                        for (uint32_t i = 0; i < D; ++i) {
                            const double v =
                                static_cast<double>(sa) * wa *
                                    fx.basis[static_cast<size_t>(a) * D + i] +
                                static_cast<double>(sb) * wb *
                                    fx.basis[static_cast<size_t>(b) * D + i] +
                                0.01 * next_gauss();
                            fx.train.push_back(static_cast<float>(v));
                        }
                    }
                }
            }
        }
    }

    const uint32_t n_test = 512;
    fx.test.resize(static_cast<size_t>(n_test) * D);
    for (uint32_t s = 0; s < n_test; ++s) {
        const uint32_t a = static_cast<uint32_t>(next_unit() * K) % K;
        uint32_t b = static_cast<uint32_t>(next_unit() * K) % K;
        if (b == a) b = (b + 1) % K;
        const double ca =
            (next_unit() < 0.5 ? -1.0 : 1.0) * (0.5 + next_unit());
        const double cb =
            (next_unit() < 0.5 ? -1.0 : 1.0) * (0.5 + next_unit());
        for (uint32_t i = 0; i < D; ++i) {
            const double v =
                ca * fx.basis[static_cast<size_t>(a) * D + i] +
                cb * fx.basis[static_cast<size_t>(b) * D + i] +
                0.015 * next_gauss();
            fx.test[static_cast<size_t>(s) * D + i] = static_cast<float>(v);
        }
    }
    return fx;
}

std::vector<float> make_uniform_blocks(uint32_t n, uint32_t dim,
                                       uint32_t seed) {
    reset_lcg(0x123456789abcdef0ULL ^ (static_cast<uint64_t>(seed) << 32));
    std::vector<float> out(static_cast<size_t>(n) * dim);
    for (float & v : out) {
        v = static_cast<float>(-1.0 + 2.0 * next_unit());
    }
    return out;
}

double rel_frobenius(const std::vector<float> & ref,
                     const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double se = 0.0;
    double sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        const double d = a - b;
        se += d * d;
        sr += a * a;
    }
    return std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
}

KvDictTrainConfig train_cfg() {
    KvDictTrainConfig tc;
    tc.max_atoms = 12;
    tc.svd_atoms = 8;
    tc.kmeans_atoms = 4;
    tc.max_iterations = 8;
    tc.refine_iterations = 2;
    tc.max_sparse_atoms = 2;
    tc.max_train_blocks = 512;
    tc.seed = 7;
    tc.layer_id = 42;
    tc.min_atom_energy = 1e-10;
    tc.normalize_atoms = true;
    tc.deduplicate_atoms = true;
    return tc;
}

KvDictCodecConfig codec_cfg() {
    KvDictCodecConfig cfg;
    cfg.max_sparse_atoms = 4;
    cfg.coefficient_bits = 8;
    cfg.min_residual_bits = 2;
    cfg.max_residual_bits = 4;
    cfg.max_rel_error = 0.03;
    cfg.lossless_fallback = true;
    cfg.max_bits_per_element = 0;
    return cfg;
}

// Plain scalar quantization baseline in the test: per block symmetric
// signed fixed point with an f32 scale, same 64-element blocks.
struct PlainQuantResult {
    size_t wire_bytes = 0;
    double rel_error = 0.0;
};

PlainQuantResult plain_quant_baseline(const std::vector<float> & blocks,
                                      uint32_t dim, uint8_t bits) {
    PlainQuantResult r;
    const size_t n_blocks = blocks.size() / dim;
    const int32_t qmax = (1 << (static_cast<int>(bits) - 1)) - 1;
    double se = 0.0;
    double sr = 0.0;
    for (size_t s = 0; s < n_blocks; ++s) {
        const float * blk = blocks.data() + s * dim;
        double max_abs = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(blk[i])));
        }
        const double scale = max_abs > 0.0 ? max_abs / qmax : 0.0;
        r.wire_bytes += 4 + (static_cast<size_t>(dim) * bits + 7) / 8;
        for (uint32_t i = 0; i < dim; ++i) {
            double q = 0.0;
            if (scale > 0.0) {
                const double x = static_cast<double>(blk[i]) / scale;
                q = x >= 0.0 ? std::floor(x + 0.5) : -std::floor(-x + 0.5);
                if (q > qmax) q = qmax;
                if (q < -qmax) q = -qmax;
            }
            const double dec = q * scale;
            const double orig = static_cast<double>(blk[i]);
            const double d = orig - dec;
            se += d * d;
            sr += orig * orig;
        }
    }
    r.rel_error = std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
    return r;
}

void test_sha_and_status() {
    uint8_t digest[32];
    kv_dict_sha256_bytes(reinterpret_cast<const uint8_t *>("abc"), 3, digest);
    CHECK(std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") ==
          kv_dict_digest_hex(digest));
    CHECK(kv_dict_digest_hex(digest).size() == 64);
    const uint8_t * empty = nullptr;
    kv_dict_sha256_bytes(empty, 0, digest);
    CHECK(kv_dict_digest_hex(digest) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    CHECK(std::string(kv_dict_status_reason(KvDictStatus::Ok)) == "OK");
    CHECK(std::string(kv_dict_status_reason(KvDictStatus::InvalidArgument))
              .rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_dict_status_reason(KvDictStatus::NonFiniteInput))
              .rfind("NODATA:", 0) == 0);
    CHECK(std::string(kv_dict_status_reason(KvDictStatus::ErrorBudgetUnsatisfiable))
              .rfind("RED:", 0) == 0);
    CHECK(std::string(kv_dict_status_reason(KvDictStatus::ChecksumMismatch))
              .rfind("RED:", 0) == 0);
    CHECK(std::string(kv_dict_status_reason(KvDictStatus::SizeOverflow))
              .rfind("RED:", 0) == 0);
    CHECK(kv_dict_ok(KvDictStatus::Ok));
    CHECK(!kv_dict_ok(KvDictStatus::MalformedPayload));
}

void test_training_and_dictionary_serialization() {
    const Fixture fx = make_fixture();
    const KvDictTrainConfig tc = train_cfg();
    CHECK(kv_dict_train_config_valid(tc));

    KvDictDictionary dict;
    KvDictTrainStats ts;
    CHECK(kv_dict_train_dictionary(fx.train.data(), fx.train.size() / fx.dim,
                                   fx.dim, tc, dict, &ts) == KvDictStatus::Ok);
    CHECK(ts.status == KvDictStatus::Ok);
    CHECK(ts.dim == fx.dim);
    CHECK(ts.atoms == dict.num_atoms);
    CHECK(ts.atoms >= 8 && ts.atoms <= tc.max_atoms);
    CHECK(ts.svd_atoms_used > 0);
    CHECK(ts.kmeans_atoms_used > 0);
    CHECK(ts.refine_iterations_used > 0);
    CHECK(ts.train_rel_error > 0.0 && ts.train_rel_error < 0.25);
    CHECK(kv_dict_dictionary_valid(dict));
    CHECK(dict.layer_id == tc.layer_id);
    CHECK(dict.train_seed == tc.seed);
    CHECK(dict.train_svd_atoms_used == ts.svd_atoms_used);
    CHECK(dict.train_kmeans_atoms_used == ts.kmeans_atoms_used);
    CHECK(dict.train_refine_iters_used == ts.refine_iterations_used);

    // Deterministic replay: identical training data/config -> identical bytes.
    KvDictDictionary dict2;
    KvDictTrainStats ts2;
    CHECK(kv_dict_train_dictionary(fx.train.data(), fx.train.size() / fx.dim,
                                   fx.dim, tc, dict2, &ts2) == KvDictStatus::Ok);
    CHECK(ts2.atoms == ts.atoms);
    CHECK(ts2.train_rel_error == ts.train_rel_error);
    std::vector<uint8_t> dwire1, dwire2;
    CHECK(kv_dict_serialize_dictionary(dict, dwire1) == KvDictStatus::Ok);
    CHECK(kv_dict_serialize_dictionary(dict2, dwire2) == KvDictStatus::Ok);
    CHECK(dwire1 == dwire2);
    CHECK(dwire1.size() ==
          kKvDictDictHeaderBytes + dict.atoms.size() * sizeof(float));

    // Deserialize round-trip preserves params and exact atom bits.
    KvDictDictionary back;
    CHECK(kv_dict_deserialize_dictionary(dwire1.data(), dwire1.size(), back) ==
          KvDictStatus::Ok);
    CHECK(back.dim == dict.dim);
    CHECK(back.num_atoms == dict.num_atoms);
    CHECK(back.layer_id == dict.layer_id);
    CHECK(back.train_seed == dict.train_seed);
    CHECK(back.train_max_atoms == dict.train_max_atoms);
    CHECK(back.train_max_iterations == dict.train_max_iterations);
    CHECK(back.train_svd_atoms_used == dict.train_svd_atoms_used);
    CHECK(back.train_kmeans_atoms_used == dict.train_kmeans_atoms_used);
    CHECK(back.train_kmeans_iters_used == dict.train_kmeans_iters_used);
    CHECK(back.train_refine_iters_used == dict.train_refine_iters_used);
    CHECK(back.atoms == dict.atoms);
    std::vector<uint8_t> dwire3;
    CHECK(kv_dict_serialize_dictionary(back, dwire3) == KvDictStatus::Ok);
    CHECK(dwire3 == dwire1);

    // Dictionary receipt digest and canonical form.
    KvDictDictionaryReceipt dr = kv_dict_dictionary_receipt(dwire1);
    uint8_t expected[32];
    kv_dict_sha256_bytes(dwire1.data(), dwire1.size(), expected);
    CHECK(std::memcmp(dr.digest, expected, 32) == 0);
    CHECK(dr.dim == dict.dim);
    CHECK(dr.num_atoms == dict.num_atoms);
    CHECK(dr.layer_id == dict.layer_id);
    const std::string dcanon = kv_dict_dictionary_receipt_canonical(dr);
    CHECK(dcanon.rfind("kvdict-dict/v1|", 0) == 0);
    CHECK(dcanon.find("sha256=") != std::string::npos);

    // Dictionary tamper/truncation guards.
    {
        std::vector<uint8_t> bad = dwire1;
        bad[bad.size() - 1] ^= 0x01u;
        KvDictDictionary tmp;
        CHECK(kv_dict_deserialize_dictionary(bad.data(), bad.size(), tmp) ==
              KvDictStatus::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> bad = dwire1;
        bad[64] ^= 0x01u; // checksum excludes the digest bytes
        KvDictDictionary tmp;
        CHECK(kv_dict_deserialize_dictionary(bad.data(), bad.size(), tmp) ==
              KvDictStatus::DigestMismatch);
    }
    {
        std::vector<uint8_t> bad = dwire1;
        bad.pop_back();
        KvDictDictionary tmp;
        CHECK(kv_dict_deserialize_dictionary(bad.data(), bad.size(), tmp) ==
              KvDictStatus::TruncatedWire);
    }
    {
        std::vector<uint8_t> bad = dwire1;
        bad.push_back(0);
        KvDictDictionary tmp;
        CHECK(kv_dict_deserialize_dictionary(bad.data(), bad.size(), tmp) ==
              KvDictStatus::TrailingBytes);
    }
    {
        std::vector<uint8_t> bad = dwire1;
        bad[0] = 'X';
        KvDictDictionary tmp;
        CHECK(kv_dict_deserialize_dictionary(bad.data(), bad.size(), tmp) ==
              KvDictStatus::BadMagic);
    }
}

void test_mixture_matched_bits_and_determinism(const Fixture & fx,
                                               const KvDictDictionary & dict) {
    KvDictCodecConfig cfg = codec_cfg();
    CHECK(kv_dict_config_valid(cfg));

    const size_t n_blocks = fx.test.size() / fx.dim;
    std::vector<uint8_t> wire;
    KvDictStats stats;
    CHECK(kv_dict_encode(dict, fx.test.data(), n_blocks, cfg, wire, &stats) ==
          KvDictStatus::Ok);
    CHECK(stats.status == KvDictStatus::Ok);
    CHECK(stats.dim == fx.dim);
    CHECK(stats.blocks == n_blocks);
    CHECK(stats.sparse_blocks == n_blocks);
    CHECK(stats.raw_blocks == 0);
    CHECK(stats.ood_fallback_blocks == 0);
    CHECK(!stats.lossless_fallback_used);
    CHECK(stats.max_support_used >= 1 &&
          stats.max_support_used <= cfg.max_sparse_atoms);
    CHECK(stats.mean_support_atoms >= 1.0 &&
          stats.mean_support_atoms <= cfg.max_sparse_atoms);
    CHECK(stats.mean_residual_bits >= cfg.min_residual_bits &&
          stats.mean_residual_bits <= cfg.max_residual_bits);
    CHECK(stats.rel_frobenius_error > 0.0);
    CHECK(stats.rel_frobenius_error <= cfg.max_rel_error + 1e-9);
    CHECK(stats.max_block_rel_error <= cfg.max_rel_error + 1e-9);
    CHECK(stats.memory_ratio > 0.0 && stats.memory_ratio < 1.0);
    CHECK(stats.bits_per_element > 0.0 && stats.bits_per_element < 8.0);
    CHECK(stats.wire_bytes == wire.size());
    CHECK(stats.dictionary_bytes >= kKvDictDictHeaderBytes);
    CHECK(stats.payload_bytes == stats.dictionary_bytes +
                                      (stats.wire_bytes - kKvDictHeaderBytes -
                                       stats.dictionary_bytes));

    // Decode and compare exact encoder error accounting with decode output.
    std::vector<float> decoded;
    KvDictStats dstats;
    CHECK(kv_dict_decode(wire.data(), wire.size(), decoded, &dstats) ==
          KvDictStatus::Ok);
    CHECK(dstats.status == KvDictStatus::Ok);
    CHECK(decoded.size() == fx.test.size());
    CHECK(dstats.sparse_blocks == n_blocks);
    CHECK(dstats.raw_blocks == 0);
    CHECK(dstats.bits_per_element == stats.bits_per_element);
    const double decoded_err = rel_frobenius(fx.test, decoded);
    CHECK(std::fabs(decoded_err - stats.rel_frobenius_error) < 1e-9);
    CHECK(decoded_err <= cfg.max_rel_error + 1e-9);

    // Determinism: encode/decode again -> bit-identical wire/output/receipts.
    std::vector<uint8_t> wire2;
    KvDictStats stats2;
    CHECK(kv_dict_encode(dict, fx.test.data(), n_blocks, cfg, wire2, &stats2) ==
          KvDictStatus::Ok);
    CHECK(wire2 == wire);
    CHECK(stats2.rel_frobenius_error == stats.rel_frobenius_error);
    std::vector<float> decoded2;
    CHECK(kv_dict_decode(wire2.data(), wire2.size(), decoded2) ==
          KvDictStatus::Ok);
    CHECK(decoded2 == decoded);

    KvDictReceipt r1 = kv_dict_receipt(wire, stats);
    KvDictReceipt r2 = kv_dict_receipt(wire2, stats2);
    const std::string c1 = kv_dict_receipt_canonical(r1);
    const std::string c2 = kv_dict_receipt_canonical(r2);
    CHECK(c1 == c2);
    CHECK(c1.rfind("kvdict-receipt/v1|", 0) == 0);
    CHECK(r1.dim == fx.dim);
    CHECK(r1.blocks == n_blocks);
    CHECK(r1.num_atoms == dict.num_atoms);
    CHECK(r1.layer_id == dict.layer_id);
    CHECK(r1.svd_atoms_used == dict.train_svd_atoms_used);
    CHECK(r1.kmeans_atoms_used == dict.train_kmeans_atoms_used);
    CHECK(r1.refine_iters_used == dict.train_refine_iters_used);
    CHECK(r1.train_seed == dict.train_seed);
    CHECK(r1.sparse_blocks == n_blocks);
    CHECK(r1.raw_blocks == 0);
    CHECK(r1.wire_bytes == wire.size());
    uint8_t digest[32];
    kv_dict_sha256_bytes(wire.data(), wire.size(), digest);
    CHECK(std::memcmp(r1.digest, digest, 32) == 0);
    CHECK(std::memcmp(r1.dictionary_digest, digest, 32) != 0);
    CHECK(kv_dict_digest_hex(r1.dictionary_digest).size() == 64);
    CHECK(c1.find(kv_dict_digest_hex(r1.digest)) != std::string::npos);
    CHECK(c1.find(kv_dict_digest_hex(r1.dictionary_digest)) != std::string::npos);

    // Matched-bits comparison against plain scalar quantization on mixture.
    PlainQuantResult lower_bits;
    PlainQuantResult upper_bits;
    int lower_b = 0;
    int upper_b = 0;
    for (int b = 2; b <= 8; ++b) {
        const PlainQuantResult pq =
            plain_quant_baseline(fx.test, fx.dim, static_cast<uint8_t>(b));
        if (pq.wire_bytes <= wire.size()) {
            lower_b = b;
            lower_bits = pq;
        }
        if (upper_b == 0 && pq.wire_bytes >= wire.size()) {
            upper_b = b;
            upper_bits = pq;
        }
    }
    CHECK_MSG(lower_b >= 2, "expected a plain-quant bit width at or below codec bits");
    CHECK_MSG(upper_b >= lower_b, "expected adjacent plain-quant bit width");
    CHECK_MSG(decoded_err < lower_bits.rel_error,
              "dictionary codec error must beat plain quant at lower matched bits");
    CHECK_MSG(decoded_err < upper_bits.rel_error,
              "dictionary codec error must beat plain quant at upper matched bits");
    CHECK_MSG(wire.size() <= upper_bits.wire_bytes,
              "dictionary codec must not use more bytes than upper matched quant");
    // Explicit fixture numbers are synthetic; assert a clear margin, not a tie.
    CHECK(decoded_err < 0.5 * lower_bits.rel_error);
    CHECK(decoded_err < 0.75 * upper_bits.rel_error);
    // Stats in the test baseline should show plain quant needs more bits to
    // approach the dictionary codec error on this mixture fixture.
    const PlainQuantResult pq6 =
        plain_quant_baseline(fx.test, fx.dim, 6);
    CHECK(decoded_err < pq6.rel_error || wire.size() < pq6.wire_bytes);
}

void test_ood_fallback_and_error_budget(const Fixture & fx,
                                        const KvDictDictionary & dict) {
    const uint32_t n_random = 256;
    const std::vector<float> random_blocks =
        make_uniform_blocks(n_random, fx.dim, 11);
    KvDictCodecConfig cfg = codec_cfg();
    cfg.max_rel_error = 0.03;
    cfg.lossless_fallback = true;

    // Honest negative: random/OOD blocks do not compress; all fall back raw.
    std::vector<uint8_t> wire;
    KvDictStats stats;
    CHECK(kv_dict_encode(dict, random_blocks.data(), n_random, cfg, wire,
                         &stats) == KvDictStatus::Ok);
    CHECK(stats.sparse_blocks == 0);
    CHECK(stats.raw_blocks == n_random);
    CHECK(stats.ood_fallback_blocks == n_random);
    CHECK(stats.lossless_fallback_used);
    CHECK(stats.max_support_used == 0);
    CHECK(stats.bits_per_element > 32.0);
    CHECK(stats.memory_ratio > 1.0);
    const PlainQuantResult pq4 =
        plain_quant_baseline(random_blocks, fx.dim, 4);
    CHECK(wire.size() > pq4.wire_bytes);
    CHECK(pq4.rel_error < 1.0);

    std::vector<float> decoded;
    CHECK(kv_dict_decode(wire.data(), wire.size(), decoded, &stats) ==
          KvDictStatus::Ok);
    CHECK(decoded.size() == random_blocks.size());
    bool bit_exact = true;
    for (size_t i = 0; i < decoded.size(); ++i) {
        if (std::memcmp(&decoded[i], &random_blocks[i], sizeof(float)) != 0) {
            bit_exact = false;
            break;
        }
    }
    CHECK(bit_exact);

    // Same OOD input without exact fallback: typed unsatisfiable budget.
    KvDictCodecConfig strict = cfg;
    strict.lossless_fallback = false;
    std::vector<uint8_t> strict_wire;
    KvDictStats strict_stats;
    const KvDictStatus s = kv_dict_encode(dict, random_blocks.data(),
                                          n_random, strict, strict_wire,
                                          &strict_stats);
    CHECK(s == KvDictStatus::ErrorBudgetUnsatisfiable);
    CHECK(strict_stats.status == KvDictStatus::ErrorBudgetUnsatisfiable);
    CHECK(strict_wire.empty());
    CHECK(std::string(kv_dict_status_reason(s)).rfind("RED:", 0) == 0);

    // Mixed fixture: mixture blocks sparse, injected OOD blocks raw/exact.
    const size_t n_mix = 256;
    std::vector<float> mixed(static_cast<size_t>(n_mix) * fx.dim);
    const std::vector<float> ood =
        make_uniform_blocks(8, fx.dim, 23);
    std::vector<uint32_t> ood_indices;
    for (size_t b = 0; b < n_mix; ++b) {
        const bool is_ood = (b % 32 == 7) || (b % 32 == 23);
        const float * src =
            is_ood
                ? ood.data() +
                      ((b / 32 * 2 + (b % 32 == 23 ? 1u : 0u)) % 8) * fx.dim
                : fx.test.data() + (b % (fx.test.size() / fx.dim)) * fx.dim;
        std::memcpy(mixed.data() + b * fx.dim, src,
                    sizeof(float) * fx.dim);
        if (is_ood) {
            ood_indices.push_back(static_cast<uint32_t>(b));
        }
    }
    std::vector<uint8_t> mix_wire;
    KvDictStats mix_stats;
    CHECK(kv_dict_encode(dict, mixed.data(), n_mix, cfg, mix_wire,
                         &mix_stats) == KvDictStatus::Ok);
    CHECK(mix_stats.raw_blocks == ood_indices.size());
    CHECK(mix_stats.sparse_blocks == n_mix - ood_indices.size());
    CHECK(mix_stats.lossless_fallback_used);
    CHECK(mix_stats.max_block_rel_error <= cfg.max_rel_error + 1e-9);
    std::vector<float> mix_dec;
    CHECK(kv_dict_decode(mix_wire.data(), mix_wire.size(), mix_dec) ==
          KvDictStatus::Ok);
    for (uint32_t b : ood_indices) {
        for (uint32_t i = 0; i < fx.dim; ++i) {
            const size_t idx = static_cast<size_t>(b) * fx.dim + i;
            CHECK(std::memcmp(&mix_dec[idx], &mixed[idx], sizeof(float)) == 0);
        }
    }

    // Tight sparse bit budget without lossless fallback -> typed RED failure.
    KvDictCodecConfig tight = cfg;
    tight.lossless_fallback = false;
    tight.max_bits_per_element = 2;
    std::vector<uint8_t> tight_wire;
    KvDictStats tight_stats;
    CHECK(kv_dict_encode(dict, fx.test.data(), fx.test.size() / fx.dim, tight,
                         tight_wire, &tight_stats) ==
          KvDictStatus::ErrorBudgetUnsatisfiable);
    CHECK(tight_stats.status == KvDictStatus::ErrorBudgetUnsatisfiable);
    CHECK(tight_wire.empty());
}

void test_wire_tamper_truncation_and_malformed(const Fixture & fx,
                                               const KvDictDictionary & dict) {
    KvDictCodecConfig cfg = codec_cfg();
    cfg.max_rel_error = 0.05;
    std::vector<uint8_t> wire;
    CHECK(kv_dict_encode(dict, fx.test.data(), 64, cfg, wire) ==
          KvDictStatus::Ok);
    CHECK(wire.size() > kKvDictHeaderBytes);

    auto expect_decode = [&](const std::vector<uint8_t> & w,
                             KvDictStatus want) {
        std::vector<float> out;
        KvDictStats st;
        const KvDictStatus got = kv_dict_decode(w.data(), w.size(), out, &st);
        CHECK_MSG(got == want,
                  std::string("got=") + kv_dict_status_reason(got) +
                      " want=" + kv_dict_status_reason(want));
        CHECK(st.status == got);
        CHECK(out.empty());
    };

    {
        std::vector<uint8_t> bad = wire;
        bad[bad.size() - 1] ^= 0x01u;
        expect_decode(bad, KvDictStatus::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> bad = wire;
        bad[72] ^= 0x01u; // digest bytes not covered by the FNV checksum
        expect_decode(bad, KvDictStatus::DigestMismatch);
    }
    {
        std::vector<uint8_t> bad = wire;
        bad[0] = 'X';
        expect_decode(bad, KvDictStatus::BadMagic);
    }
    {
        std::vector<uint8_t> bad = wire;
        bad[4] = 9; // version low byte
        expect_decode(bad, KvDictStatus::UnsupportedVersion);
    }
    {
        std::vector<uint8_t> bad = wire;
        bad[60] = 1; // reserved header byte
        expect_decode(bad, KvDictStatus::MalformedPayload);
    }
    {
        std::vector<uint8_t> bad = wire;
        bad.pop_back();
        expect_decode(bad, KvDictStatus::TruncatedWire);
    }
    {
        std::vector<uint8_t> bad = wire;
        bad.push_back(0);
        expect_decode(bad, KvDictStatus::TrailingBytes);
    }
    {
        std::vector<uint8_t> bad(wire.begin(), wire.begin() + 10);
        expect_decode(bad, KvDictStatus::TruncatedWire);
    }
    {
        // Mutate a block record header while keeping integrity valid: the
        // payload parser itself must reject bit6 set / invalid raw header.
        std::vector<uint8_t> bad = wire;
        const uint32_t dict_bytes = rd_u32_le(bad.data() + 24);
        const size_t rec_off = kKvDictHeaderBytes + dict_bytes;
        CHECK(rec_off < bad.size());
        bad[rec_off] = 0x40u;
        resign_wire(bad);
        expect_decode(bad, KvDictStatus::MalformedPayload);
    }
    {
        std::vector<uint8_t> bad = wire;
        const uint32_t dict_bytes = rd_u32_le(bad.data() + 24);
        const size_t rec_off = kKvDictHeaderBytes + dict_bytes;
        bad[rec_off] = 0x81u; // invalid raw record header
        resign_wire(bad);
        expect_decode(bad, KvDictStatus::MalformedPayload);
    }
    {
        std::vector<float> out;
        KvDictStats st;
        CHECK(kv_dict_decode(nullptr, 0, out, &st) ==
              KvDictStatus::InvalidArgument);
        CHECK(st.status == KvDictStatus::InvalidArgument);
        CHECK(kv_dict_decode(wire.data(), 3, out, &st) ==
              KvDictStatus::TruncatedWire);
    }
}

void test_guards() {
    const Fixture fx = make_fixture();
    const KvDictTrainConfig tc = train_cfg();
    const uint32_t n_train = static_cast<uint32_t>(fx.train.size() / fx.dim);

    // Train config and shape/nonfinite/overflow guards.
    {
        KvDictTrainConfig bad = tc;
        bad.max_atoms = 0;
        CHECK(!kv_dict_train_config_valid(bad));
        KvDictDictionary d;
        CHECK(kv_dict_train_dictionary(fx.train.data(), n_train, fx.dim, bad,
                                       d) == KvDictStatus::ConfigInvalid);
        bad = tc;
        bad.svd_atoms = tc.max_atoms;
        bad.kmeans_atoms = 1; // sum exceeds max_atoms
        CHECK(!kv_dict_train_config_valid(bad));
        bad = tc;
        bad.min_atom_energy = 0.0;
        CHECK(!kv_dict_train_config_valid(bad));
    }
    {
        KvDictDictionary d;
        CHECK(kv_dict_train_dictionary(nullptr, 4, fx.dim, tc, d) ==
              KvDictStatus::InvalidArgument);
        CHECK(kv_dict_train_dictionary(fx.train.data(), 0, fx.dim, tc, d) ==
              KvDictStatus::ShapeMismatch);
        CHECK(kv_dict_train_dictionary(fx.train.data(), 4, 0, tc, d) ==
              KvDictStatus::ShapeMismatch);
        CHECK(kv_dict_train_dictionary(fx.train.data(), 4, kKvDictMaxDim + 1,
                                       tc, d) == KvDictStatus::ShapeMismatch);
        CHECK(kv_dict_train_dictionary(
                  fx.train.data(),
                  static_cast<size_t>(kKvDictMaxElements) + 1, 1, tc, d) ==
              KvDictStatus::SizeOverflow);
        std::vector<float> nan_train(fx.dim, 0.0f);
        nan_train[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(kv_dict_train_dictionary(nan_train.data(), 1, fx.dim, tc, d) ==
              KvDictStatus::NonFiniteInput);
    }

    // Obtain a valid dictionary for encode guards.
    KvDictDictionary dict;
    CHECK(kv_dict_train_dictionary(fx.train.data(), n_train, fx.dim, tc,
                                   dict) == KvDictStatus::Ok);
    const KvDictCodecConfig cfg = codec_cfg();
    CHECK(kv_dict_config_valid(cfg));
    {
        KvDictCodecConfig bad = cfg;
        bad.coefficient_bits = 1;
        CHECK(!kv_dict_config_valid(bad));
        bad = cfg;
        bad.min_residual_bits = 5;
        bad.max_residual_bits = 4;
        CHECK(!kv_dict_config_valid(bad));
        bad = cfg;
        bad.max_rel_error = -0.1;
        CHECK(!kv_dict_config_valid(bad));
        bad = cfg;
        bad.max_rel_error = std::numeric_limits<double>::quiet_NaN();
        CHECK(!kv_dict_config_valid(bad));
    }
    {
        std::vector<uint8_t> wire;
        KvDictStats st;
        CHECK(kv_dict_encode(dict, nullptr, 4, cfg, wire, &st) ==
              KvDictStatus::InvalidArgument);
        CHECK(kv_dict_encode(dict, fx.test.data(), 0, cfg, wire, &st) ==
              KvDictStatus::ShapeMismatch);
        CHECK(kv_dict_encode(dict, fx.test.data(), kKvDictMaxBlocks + 1, cfg,
                             wire, &st) == KvDictStatus::SizeOverflow);
        std::vector<float> nan_blocks(fx.dim * 2, 0.0f);
        nan_blocks[fx.dim + 5] = std::numeric_limits<float>::infinity();
        CHECK(kv_dict_encode(dict, nan_blocks.data(), 2, cfg, wire, &st) ==
              KvDictStatus::NonFiniteInput);
        KvDictCodecConfig bad = cfg;
        bad.max_sparse_atoms = 0;
        CHECK(kv_dict_encode(dict, fx.test.data(), 2, bad, wire, &st) ==
              KvDictStatus::ConfigInvalid);
        KvDictDictionary invalid;
        invalid.dim = 4;
        invalid.num_atoms = 1;
        invalid.atoms = {0.0f, 0.0f, 0.0f, 0.0f}; // zero norm atom
        CHECK(!kv_dict_dictionary_valid(invalid));
        CHECK(kv_dict_encode(invalid, fx.test.data(), 2, cfg, wire, &st) ==
              KvDictStatus::InvalidDictionary);
        std::vector<uint8_t> dw;
        CHECK(kv_dict_serialize_dictionary(invalid, dw) ==
              KvDictStatus::InvalidDictionary);
    }
}

} // namespace

int main() {
    const Fixture fx = make_fixture();
    test_sha_and_status();
    test_training_and_dictionary_serialization();
    test_guards();

    KvDictDictionary dict;
    KvDictTrainStats ts;
    const KvDictTrainConfig tc = train_cfg();
    const uint32_t n_train = static_cast<uint32_t>(fx.train.size() / fx.dim);
    CHECK(kv_dict_train_dictionary(fx.train.data(), n_train, fx.dim, tc, dict,
                                   &ts) == KvDictStatus::Ok);
    test_mixture_matched_bits_and_determinism(fx, dict);
    test_ood_fallback_and_error_budget(fx, dict);
    test_wire_tamper_truncation_and_malformed(fx, dict);

    std::printf("kv_dictionary_codec tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
