// Standalone C++17 unit test for cyber_llama::bridge (embedding bridge).
// Zero external test framework dependencies.
//
// Covers: canonical params/SHA determinism, uncalibrated NODATA, insufficient
// pairs, shape/non-finite guards, ridge/Procrustes/CCA-like fits on synthetic
// paired subspaces, retrieval versus identity/random controls, OOD confidence,
// gated write-back rights/authority/confidence, tamper detection and receipts.
//
// All labels and embeddings are synthetic. No quantum claim is made.

#include "cyber_llama/embedding_bridge.hpp"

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

using namespace cyber_llama::bridge;

// Deterministic LCG, independent of module code.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    double unit() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
    double range(double lo, double hi) { return lo + (hi - lo) * unit(); }
};

bool approx(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

// Modified Gram-Schmidt on the columns of a row-major rows x cols matrix.
void orthonormal_columns(std::vector<double> & m, uint32_t rows, uint32_t cols) {
    for (uint32_t j = 0; j < cols; ++j) {
        for (uint32_t p = 0; p < j; ++p) {
            double proj = 0.0;
            for (uint32_t i = 0; i < rows; ++i) {
                proj += m[static_cast<size_t>(i) * cols + j] *
                        m[static_cast<size_t>(i) * cols + p];
            }
            for (uint32_t i = 0; i < rows; ++i) {
                m[static_cast<size_t>(i) * cols + j] -=
                        proj * m[static_cast<size_t>(i) * cols + p];
            }
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double v = m[static_cast<size_t>(i) * cols + j];
            nrm += v * v;
        }
        nrm = std::sqrt(nrm);
        for (uint32_t i = 0; i < rows; ++i) {
            m[static_cast<size_t>(i) * cols + j] /= nrm;
        }
    }
}

struct Pairs {
    uint32_t n = 0;
    uint32_t ds = 0;
    uint32_t dt = 0;
    uint32_t k = 0;
    std::vector<float> src;
    std::vector<float> tgt;
};

// Two random orthonormal latent bases A (ds x k) and B (dt x k); each row is
// src_i = A z_i + noise, tgt_i = B z_i + noise with the same latent z_i.
Pairs make_pairs(uint32_t n, uint32_t ds, uint32_t dt, uint32_t k, double noise,
                 uint64_t seed) {
    Rng rng(seed);
    std::vector<double> a(static_cast<size_t>(ds) * k);
    std::vector<double> b(static_cast<size_t>(dt) * k);
    for (double & v : a) v = rng.range(-1.0, 1.0);
    for (double & v : b) v = rng.range(-1.0, 1.0);
    orthonormal_columns(a, ds, k);
    orthonormal_columns(b, dt, k);

    Pairs p;
    p.n = n;
    p.ds = ds;
    p.dt = dt;
    p.k = k;
    p.src.assign(static_cast<size_t>(n) * ds, 0.0f);
    p.tgt.assign(static_cast<size_t>(n) * dt, 0.0f);

    // Isotropic latent design: center, orthonormalize columns, scale to
    // Z^T Z = n I. This removes latent anisotropy as a confound, so an
    // orthogonal bridge is identifiable and the controls are matched.
    std::vector<double> zmat(static_cast<size_t>(n) * k);
    for (double & v : zmat) v = rng.range(-1.0, 1.0);
    for (uint32_t j = 0; j < k; ++j) {
        double mean = 0.0;
        for (uint32_t i = 0; i < n; ++i) mean += zmat[static_cast<size_t>(i) * k + j];
        mean /= static_cast<double>(n);
        for (uint32_t i = 0; i < n; ++i) zmat[static_cast<size_t>(i) * k + j] -= mean;
    }
    orthonormal_columns(zmat, n, k);
    const double scale = std::sqrt(static_cast<double>(n));
    for (double & v : zmat) v *= scale;

    std::vector<double> z(k);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < k; ++j) {
            z[j] = zmat[static_cast<size_t>(i) * k + j];
        }
        for (uint32_t d = 0; d < ds; ++d) {
            double v = noise * rng.range(-1.0, 1.0);
            for (uint32_t j = 0; j < k; ++j) {
                v += a[static_cast<size_t>(d) * k + j] * z[j];
            }
            p.src[static_cast<size_t>(i) * ds + d] = static_cast<float>(v);
        }
        for (uint32_t d = 0; d < dt; ++d) {
            double v = noise * rng.range(-1.0, 1.0);
            for (uint32_t j = 0; j < k; ++j) {
                v += b[static_cast<size_t>(d) * k + j] * z[j];
            }
            p.tgt[static_cast<size_t>(i) * dt + d] = static_cast<float>(v);
        }
    }
    return p;
}

double cosine_row(const std::vector<float> & a, size_t ai, uint32_t ad,
                  const std::vector<float> & b, size_t bi, uint32_t bd) {
    double s = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (uint32_t i = 0; i < ad && i < bd; ++i) {
        const double av = a[ai * ad + i];
        const double bv = b[bi * bd + i];
        s += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? s / denom : 0.0;
}

// Top-1 nearest-target retrieval accuracy for n queries.
double retrieval_accuracy(const std::vector<float> & queries, uint32_t qd,
                          const std::vector<float> & targets, uint32_t td,
                          uint32_t n) {
    uint32_t correct = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t best = 0;
        double best_sim = -2.0;
        for (uint32_t j = 0; j < n; ++j) {
            const double sim = cosine_row(queries, i, qd, targets, j, td);
            if (sim > best_sim) {
                best_sim = sim;
                best = j;
            }
        }
        if (best == i) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(n);
}

std::vector<float> map_all(const AlignmentModel & m, const Pairs & p) {
    std::vector<float> out;
    out.reserve(static_cast<size_t>(p.n) * m.tgt_dim);
    for (uint32_t i = 0; i < p.n; ++i) {
        std::vector<float> row;
        const BridgeStatus st = map_latent(m, p.src.data() + static_cast<size_t>(i) * p.ds,
                                           p.ds, row);
        CHECK(st == BridgeStatus::Ok);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::vector<float> identity_control(const Pairs & p) {
    // Only meaningful when the two spaces share a width.
    std::vector<float> out = p.src;
    out.resize(static_cast<size_t>(p.n) * p.dt, 0.0f);
    for (uint32_t i = 0; i < p.n; ++i) {
        for (uint32_t j = 0; j < p.dt; ++j) {
            out[static_cast<size_t>(i) * p.dt + j] =
                    j < p.ds ? p.src[static_cast<size_t>(i) * p.ds + j] : 0.0f;
        }
    }
    return out;
}

std::vector<float> random_control(const Pairs & p, uint64_t seed) {
    Rng rng(seed);
    std::vector<double> w(static_cast<size_t>(p.dt) * p.ds);
    for (double & v : w) v = rng.range(-1.0, 1.0);
    std::vector<float> out(static_cast<size_t>(p.n) * p.dt, 0.0f);
    for (uint32_t i = 0; i < p.n; ++i) {
        for (uint32_t r = 0; r < p.dt; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < p.ds; ++c) {
                acc += w[static_cast<size_t>(r) * p.ds + c] *
                       p.src[static_cast<size_t>(i) * p.ds + c];
            }
            out[static_cast<size_t>(i) * p.dt + r] = static_cast<float>(acc);
        }
    }
    return out;
}

double mean_pair_cosine(const std::vector<float> & mapped, uint32_t md,
                        const std::vector<float> & target, uint32_t td,
                        uint32_t n) {
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += cosine_row(mapped, i, md, target, i, td);
    }
    return acc / static_cast<double>(n);
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

AlignmentModel fit_ok(const Pairs & p, AlignmentMethod method,
                      uint32_t max_rank = 16) {
    AlignmentConfig cfg;
    cfg.method = method;
    cfg.max_rank = max_rank;
    AlignmentModel m;
    const BridgeStatus st = fit_alignment(p.src.data(), p.tgt.data(), p.n, p.ds,
                                          p.dt, cfg, m);
    CHECK(st == BridgeStatus::Ok);
    return m;
}

// ---------------------------------------------------------------------------
// 1. Status vocabulary
// ---------------------------------------------------------------------------

void test_status_strings() {
    CHECK(std::strcmp(bridge_execution_class(),
                      "CLASSICAL-NUMERICAL-LA:ridge-procrustes-cca") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::NotCalibrated),
                      "NODATA:bridge-not-calibrated") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::InsufficientPairs),
                      "NODATA:insufficient-pairs") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::TamperDetected),
                      "RED:bridge-tamper") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::LowConfidence),
                      "RED:bridge-low-confidence") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::OutOfDistribution),
                      "RED:bridge-out-of-distribution") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::RightsDenied),
                      "RED:bridge-rights-denied") == 0);
    CHECK(std::strcmp(bridge_status_reason(BridgeStatus::Disabled),
                      "NODATA:bridge-wiring-disabled") == 0);
    CHECK(std::strcmp(alignment_method_name(AlignmentMethod::Ridge), "ridge") == 0);
    CHECK(std::strcmp(alignment_method_name(AlignmentMethod::Procrustes),
                      "procrustes") == 0);
    CHECK(std::strcmp(alignment_method_name(AlignmentMethod::CcaLike),
                      "cca-like") == 0);

    // Known SHA-256 vector.
    const std::string abc = bridge_sha256_hex("abc", 3);
    CHECK_MSG(abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "SHA-256(abc)");
}

// ---------------------------------------------------------------------------
// 2. Determinism / canonical params
// ---------------------------------------------------------------------------

void test_determinism_and_params() {
    const Pairs p = make_pairs(48, 8, 8, 3, 0.01, 0xA11CEULL);
    const AlignmentModel m1 = fit_ok(p, AlignmentMethod::Ridge);
    const AlignmentModel m2 = fit_ok(p, AlignmentMethod::Ridge);

    CHECK(m1.calibrated);
    CHECK(m1.fit_status == BridgeStatus::Ok);
    CHECK(m1.src_dim == 8 && m1.tgt_dim == 8);
    CHECK(m1.pairs == 48);
    CHECK(m1.rank >= 1 && m1.rank <= 16);
    CHECK(m1.map.size() == 64);
    CHECK(m1.bias.size() == 8);
    CHECK(m1.src_mean.size() == 8);
    CHECK(m1.src_var.size() == 8);
    CHECK(m1.singular_values.size() == m1.rank);
    CHECK(is_hex64(m1.params_sha));
    CHECK(is_hex64(m1.data_fingerprint));

    CHECK_MSG(m1.map == m2.map, "same input -> identical map bits");
    CHECK_MSG(m1.bias == m2.bias, "same input -> identical bias bits");
    CHECK_MSG(m1.params_sha == m2.params_sha, "same input -> identical params SHA");
    CHECK(m1.data_fingerprint == m2.data_fingerprint);

    const std::string json = bridge_params_canonical_json(m1);
    CHECK(json.find("\"schema\":\"cyber.embedding_bridge.params.v1\"") !=
          std::string::npos);
    CHECK_MSG(json.find("params_sha") == std::string::npos,
              "params JSON is the SHA preimage (no params_sha field)");
    CHECK(bridge_params_sha256(m1) == m1.params_sha);

    CHECK(verify_alignment_model(m1) == BridgeStatus::Ok);
    CHECK_MSG(approx(m1.alignment_energy, 1.0, 0.05), "clean synthetic fit R^2");
}

// ---------------------------------------------------------------------------
// 3. Uncalibrated / insufficient / shape guards
// ---------------------------------------------------------------------------

void test_uncalibrated_and_guards() {
    const Pairs p = make_pairs(16, 6, 5, 2, 0.01, 0xB0BULL);

    AlignmentModel empty;
    CHECK(verify_alignment_model(empty) == BridgeStatus::NotCalibrated);
    std::vector<float> out;
    BridgeConfidence conf;
    CHECK(map_latent(empty, p.src.data(), p.ds, out, &conf) ==
          BridgeStatus::NotCalibrated);
    CHECK(out.empty());
    CHECK(conf.status == BridgeStatus::NotCalibrated);
    CHECK_MSG(std::strcmp(bridge_status_reason(conf.status),
                          "NODATA:bridge-not-calibrated") == 0,
              "typed NODATA reason");

    LatentProbe probe(empty);
    CHECK(probe.status() == BridgeStatus::NotCalibrated);
    CHECK(probe.read(p.src.data(), p.ds, out, &conf) ==
          BridgeStatus::NotCalibrated);
    CHECK(out.empty());

    // Too few pairs: typed InsufficientPairs, no partial mapping.
    AlignmentConfig cfg;
    cfg.min_pairs = 8;
    AlignmentModel few;
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), 3, p.ds, p.dt, cfg, few) ==
          BridgeStatus::InsufficientPairs);
    CHECK_MSG(!few.calibrated, "insufficient pairs are not calibrated");
    CHECK(few.fit_status == BridgeStatus::InsufficientPairs);
    CHECK(few.map.empty() && few.bias.empty() && few.params_sha.empty());

    // Shape / cap guards.
    AlignmentModel bad;
    CHECK(fit_alignment(nullptr, p.tgt.data(), p.n, p.ds, p.dt, cfg, bad) ==
          BridgeStatus::InvalidArgument);
    CHECK(fit_alignment(p.src.data(), nullptr, p.n, p.ds, p.dt, cfg, bad) ==
          BridgeStatus::InvalidArgument);
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), 0, p.ds, p.dt, cfg, bad) ==
          BridgeStatus::EmptyInput);
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, 0, p.dt, cfg, bad) ==
          BridgeStatus::EmptyInput);
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, kMaxBridgeDim + 1,
                        p.dt, cfg, bad) == BridgeStatus::DimensionTooLarge);
    AlignmentConfig bad_cfg = cfg;
    bad_cfg.max_rank = 0;
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt, bad_cfg,
                        bad) == BridgeStatus::InvalidArgument);
    bad_cfg = cfg;
    bad_cfg.ridge_lambda = -1.0;
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt, bad_cfg,
                        bad) == BridgeStatus::InvalidArgument);
    bad_cfg = cfg;
    bad_cfg.rank_tolerance = 1.0;
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt, bad_cfg,
                        bad) == BridgeStatus::InvalidArgument);
}

void test_nonfinite_guards() {
    Pairs p = make_pairs(24, 6, 5, 2, 0.01, 0xCAFEULL);
    AlignmentConfig cfg;
    AlignmentModel m;
    p.src[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt, cfg, m) ==
          BridgeStatus::NonFiniteInput);
    CHECK(!m.calibrated && m.map.empty());
    p = make_pairs(24, 6, 5, 2, 0.01, 0xCAFEULL);
    p.tgt[2] = std::numeric_limits<float>::infinity();
    CHECK(fit_alignment(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt, cfg, m) ==
          BridgeStatus::NonFiniteInput);

    // A calibrated model still rejects a non-finite query.
    p = make_pairs(24, 6, 5, 2, 0.01, 0xCAFEULL);
    const AlignmentModel good = fit_ok(p, AlignmentMethod::Ridge);
    std::vector<float> query(p.src.begin(), p.src.begin() + p.ds);
    query[0] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> out(3, 7.0f);
    BridgeConfidence conf;
    CHECK(map_latent(good, query.data(), p.ds, out, &conf) ==
          BridgeStatus::NonFiniteInput);
    CHECK_MSG(out.empty(), "failed mapping clears the output");
    CHECK(conf.status == BridgeStatus::NonFiniteInput);
    CHECK(estimate_confidence(good, query.data(), p.ds, conf) ==
          BridgeStatus::NonFiniteInput);

    // Wrong query width is a shape error, not a silent truncation.
    CHECK(map_latent(good, p.src.data(), p.ds + 1, out) ==
          BridgeStatus::InvalidArgument);
}

// ---------------------------------------------------------------------------
// 4. Retrieval versus controls on synthetic paired subspaces
// ---------------------------------------------------------------------------

void test_retrieval_beats_controls() {
    const Pairs p = make_pairs(48, 8, 8, 3, 0.02, 0xD15EA5EULL);
    const std::vector<float> identity = identity_control(p);
    const std::vector<float> random = random_control(p, 0x5EEDULL);

    const double id_acc = retrieval_accuracy(identity, p.dt, p.tgt, p.dt, p.n);
    const double rnd_acc = retrieval_accuracy(random, p.dt, p.tgt, p.dt, p.n);

    for (AlignmentMethod method : {AlignmentMethod::Ridge,
                                   AlignmentMethod::Procrustes,
                                   AlignmentMethod::CcaLike}) {
        const AlignmentModel m = fit_ok(p, method);
        const std::vector<float> mapped = map_all(m, p);
        const double acc = retrieval_accuracy(mapped, m.tgt_dim, p.tgt, p.dt, p.n);
        const double rt = mean_pair_cosine(mapped, m.tgt_dim, p.tgt, p.dt, p.n);
        const std::string name = alignment_method_name(method);
        CHECK_MSG(acc > id_acc + 0.10, name + " beats identity control");
        CHECK_MSG(acc > rnd_acc + 0.10, name + " beats random control");
        CHECK_MSG(rt > 0.90, name + " round-trip cosine");
        CHECK_MSG(m.alignment_energy > 0.90, name + " R^2");
    }

    // Rank cap is honored by the spectral methods.
    const AlignmentModel capped = fit_ok(p, AlignmentMethod::Procrustes, 2);
    CHECK_MSG(capped.rank <= 2, "max_rank truncates the Procrustes spectrum");
    CHECK(capped.singular_values.size() == capped.rank);

    // Rectangular spaces: the cross-covariance orientation must be respected
    // (regression guard against a transposed read).
    const Pairs rect = make_pairs(40, 6, 5, 3, 0.02, 0x0F0FULL);
    const AlignmentModel rect_m = fit_ok(rect, AlignmentMethod::Procrustes);
    const std::vector<float> rect_mapped = map_all(rect_m, rect);
    CHECK_MSG(mean_pair_cosine(rect_mapped, rect_m.tgt_dim, rect.tgt, rect.dt,
                               rect.n) > 0.90,
              "rectangular Procrustes round-trip");
    CHECK_MSG(retrieval_accuracy(rect_mapped, rect_m.tgt_dim, rect.tgt, rect.dt,
                                 rect.n) > 0.90,
              "rectangular Procrustes retrieval");
}

// ---------------------------------------------------------------------------
// 5. OOD / confidence
// ---------------------------------------------------------------------------

void test_ood_and_confidence() {
    const Pairs p = make_pairs(48, 8, 8, 3, 0.02, 0x00DULL);
    const AlignmentModel m = fit_ok(p, AlignmentMethod::Ridge);

    std::vector<float> in_src(p.src.begin(), p.src.begin() + p.ds);
    BridgeConfidence in_conf;
    CHECK(estimate_confidence(m, in_src.data(), p.ds, in_conf) ==
          BridgeStatus::Ok);
    CHECK_MSG(in_conf.in_distribution, "training-like sample is in distribution");
    CHECK(in_conf.mahalanobis <= in_conf.ood_threshold + 1e-9);

    std::vector<float> ood = in_src;
    for (float & v : ood) {
        v += 8.0f;
    }
    BridgeConfidence ood_conf;
    CHECK(estimate_confidence(m, ood.data(), p.ds, ood_conf) ==
          BridgeStatus::Ok);
    CHECK_MSG(!ood_conf.in_distribution, "shifted sample is out of distribution");
    CHECK(ood_conf.mahalanobis > ood_conf.ood_threshold);
    CHECK_MSG(ood_conf.confidence < in_conf.confidence,
              "OOD confidence is lower");

    // Read still works for an OOD probe (it is a diagnostic), but the write
    // gate refuses by default.
    std::vector<float> mapped;
    CHECK(map_latent(m, ood.data(), p.ds, mapped) == BridgeStatus::Ok);

    WriteBackRights rights;
    rights.read_latent = true;
    rights.write_latent = true;
    WriteBackAuthority auth;
    auth.level = kBridgeAuthorityOperator;
    auth.signed_command = true;
    WriteBackPolicy policy;
    policy.min_confidence = 0.0;
    std::vector<float> target(p.dt, 123.0f);
    WriteBackDecision dec;
    CHECK(gated_write_back(m, ood.data(), p.ds, rights, auth, policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::OutOfDistribution);
    CHECK(!dec.allowed && !dec.in_distribution);
    CHECK_MSG(target[0] == 123.0f, "denied write leaves the target untouched");
}

// ---------------------------------------------------------------------------
// 6. Tamper detection
// ---------------------------------------------------------------------------

void test_tamper_detection() {
    const Pairs p = make_pairs(32, 6, 5, 2, 0.01, 0x7A3ULL);
    const AlignmentModel m = fit_ok(p, AlignmentMethod::Ridge);
    CHECK(verify_alignment_model(m) == BridgeStatus::Ok);

    AlignmentModel tampered = m;
    tampered.map[0] += 0.25;
    CHECK(verify_alignment_model(tampered) == BridgeStatus::TamperDetected);

    LatentProbe probe(tampered);
    CHECK(probe.status() == BridgeStatus::TamperDetected);
    std::vector<float> out;
    CHECK(probe.read(p.src.data(), p.ds, out) == BridgeStatus::TamperDetected);
    CHECK(out.empty());

    WriteBackRights rights;
    rights.read_latent = true;
    rights.write_latent = true;
    WriteBackAuthority auth;
    auth.level = kBridgeAuthorityOperator;
    auth.signed_command = true;
    WriteBackPolicy policy;
    policy.min_confidence = 0.0;
    std::vector<float> target(p.dt, -7.0f);
    WriteBackDecision dec;
    CHECK(gated_write_back(tampered, p.src.data(), p.ds, rights, auth, policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::TamperDetected);
    CHECK(!dec.allowed);
    CHECK(target[0] == -7.0f);

    BridgeReceipt receipt;
    CHECK(emit_bridge_receipt(tampered, dec, receipt) ==
          BridgeStatus::TamperDetected);
    CHECK(receipt.status == BridgeStatus::TamperDetected);
    CHECK(!receipt.write_allowed);

    // Tampering with the stored SHA itself is also detected.
    AlignmentModel sha_tampered = m;
    sha_tampered.params_sha[0] = sha_tampered.params_sha[0] == '0' ? '1' : '0';
    CHECK(verify_alignment_model(sha_tampered) == BridgeStatus::TamperDetected);
}

// ---------------------------------------------------------------------------
// 7. Gated write-back
// ---------------------------------------------------------------------------

void test_write_gates() {
    const Pairs p = make_pairs(40, 8, 8, 3, 0.02, 0x600DULL);
    const AlignmentModel m = fit_ok(p, AlignmentMethod::Ridge);
    const std::vector<float> src(p.src.begin(), p.src.begin() + p.ds);

    WriteBackRights rights;
    rights.read_latent = true;
    rights.write_latent = true;
    WriteBackAuthority auth;
    auth.level = kBridgeAuthorityOperator;
    auth.signed_command = true;
    WriteBackPolicy policy;
    policy.min_confidence = 0.0;
    WriteBackDecision dec;
    std::vector<float> target(p.dt, 42.0f);

    // No rights.
    CHECK(gated_write_back(m, src.data(), p.ds, WriteBackRights{}, auth, policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::RightsDenied);
    CHECK(!dec.allowed && target[0] == 42.0f);

    // Read but no write.
    WriteBackRights read_only;
    read_only.read_latent = true;
    CHECK(gated_write_back(m, src.data(), p.ds, read_only, auth, policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::RightsDenied);

    // Write right but no authority.
    WriteBackAuthority no_auth;
    CHECK(gated_write_back(m, src.data(), p.ds, rights, no_auth, policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::AuthorityDenied);

    // Authority without a signed command (policy requires one).
    WriteBackAuthority unsigned_auth;
    unsigned_auth.level = kBridgeAuthorityOperator;
    CHECK(gated_write_back(m, src.data(), p.ds, rights, unsigned_auth, policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::AuthorityDenied);

    // Verified-write policy requires the extra right.
    WriteBackPolicy verified_policy = policy;
    verified_policy.require_verified_write = true;
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, verified_policy,
                           target.data(), p.dt, dec) ==
          BridgeStatus::RightsDenied);
    rights.write_verified = true;
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, verified_policy,
                           target.data(), p.dt, dec) == BridgeStatus::Ok);

    // Happy path: the target receives exactly the read-side projection.
    std::vector<float> expected;
    CHECK(map_latent(m, src.data(), p.ds, expected) == BridgeStatus::Ok);
    target.assign(p.dt, 42.0f);
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, policy,
                           target.data(), p.dt, dec) == BridgeStatus::Ok);
    CHECK(dec.allowed);
    CHECK(dec.status == BridgeStatus::Ok);
    CHECK(dec.in_distribution);
    CHECK((dec.gate_mask & kGateTargetCapacity) != 0);
    CHECK((dec.gate_mask & kGateAuthority) != 0);
    CHECK((dec.gate_mask & kGateSignedCommand) != 0);
    CHECK_MSG(target == expected, "write equals read projection");

    // Capacity / null guards happen after the semantic gates.
    target.assign(p.dt, 42.0f);
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, policy,
                           target.data(), p.dt - 1, dec) ==
          BridgeStatus::DimensionTooLarge);
    CHECK(!dec.allowed && target[0] == 42.0f);
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, policy, nullptr,
                           p.dt, dec) == BridgeStatus::InvalidArgument);

    // Confidence floor.
    WriteBackPolicy strict = policy;
    strict.min_confidence = 1.0;
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, strict,
                           target.data(), p.dt, dec) ==
          BridgeStatus::LowConfidence);
    CHECK(!dec.allowed);
    strict.min_confidence = 1.5;
    CHECK(gated_write_back(m, src.data(), p.ds, rights, auth, strict,
                           target.data(), p.dt, dec) ==
          BridgeStatus::InvalidArgument);
}

// ---------------------------------------------------------------------------
// 8. Read-only probe + receipts
// ---------------------------------------------------------------------------

void test_probe_readonly_and_receipts() {
    const Pairs p = make_pairs(36, 7, 6, 3, 0.02, 0xFEEDULL);
    const AlignmentModel m = fit_ok(p, AlignmentMethod::CcaLike);
    const std::vector<double> map_before = m.map;
    const std::string sha_before = m.params_sha;

    LatentProbe probe(m);
    CHECK(probe.status() == BridgeStatus::Ok);
    std::vector<float> out;
    BridgeConfidence conf;
    CHECK(probe.read(p.src.data(), p.ds, out, &conf) == BridgeStatus::Ok);
    CHECK(out.size() == m.tgt_dim);
    CHECK(conf.status == BridgeStatus::Ok);
    CHECK_MSG(m.map == map_before, "probe does not mutate the model");
    CHECK(m.params_sha == sha_before);

    WriteBackRights rights;
    rights.read_latent = true;
    rights.write_latent = true;
    WriteBackAuthority auth;
    auth.level = kBridgeAuthorityAuthority;
    auth.signed_command = true;
    WriteBackPolicy policy;
    policy.min_confidence = 0.0;
    std::vector<float> target(m.tgt_dim, 0.0f);
    WriteBackDecision dec;
    CHECK(gated_write_back(m, p.src.data(), p.ds, rights, auth, policy,
                           target.data(), m.tgt_dim, dec) == BridgeStatus::Ok);

    BridgeReceipt r1;
    BridgeReceipt r2;
    CHECK(emit_bridge_receipt(m, dec, r1) == BridgeStatus::Ok);
    CHECK(emit_bridge_receipt(m, dec, r2) == BridgeStatus::Ok);
    CHECK(r1.write_allowed && r1.calibrated && r1.in_distribution);
    CHECK(is_hex64(r1.receipt_sha));
    CHECK(r1.params_sha == m.params_sha);
    CHECK_MSG(r1.receipt_sha == r2.receipt_sha, "receipt SHA is deterministic");
    const std::string json = bridge_receipt_canonical_json(r1);
    CHECK(json.find("\"receipt_sha\":\"") != std::string::npos);
    CHECK(json.find("\"params_sha\":\"") != std::string::npos);
    CHECK(json.find("\"schema\":\"cyber.embedding_bridge.receipt.v1\"") !=
          std::string::npos);

    // A denied decision produces a different receipt SHA.
    WriteBackDecision denied;
    denied.status = BridgeStatus::RightsDenied;
    denied.reason = bridge_status_reason(denied.status);
    BridgeReceipt r3;
    CHECK(emit_bridge_receipt(m, denied, r3) == BridgeStatus::RightsDenied);
    CHECK(!r3.write_allowed);
    CHECK_MSG(r3.receipt_sha != r1.receipt_sha, "receipt binds the decision");
}

// ---------------------------------------------------------------------------
// 9. N3b opt-in boosted alignment ensemble seam
// ---------------------------------------------------------------------------

void test_boosted_ensemble_seam() {
    const Pairs p = make_pairs(48, 8, 8, 3, 0.02, 0xB0057ULL);
    AlignmentConfig acfg;
    acfg.method = AlignmentMethod::Ridge;
    acfg.ridge_lambda = 1e-2;
    acfg.max_rank = 8;
    acfg.min_pairs = 8;

    // Default OFF: typed NODATA and fully reset output.
    AlignmentBoostConfig bcfg;
    CHECK(!bcfg.enabled);
    AlignmentEnsemble ens;
    ens.models.resize(2);
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, bcfg, ens) == BridgeStatus::Disabled);
    CHECK(ens.fit_status == BridgeStatus::Disabled);
    CHECK(!ens.enabled && !ens.calibrated && ens.models.empty());
    CHECK(verify_alignment_ensemble(ens) == BridgeStatus::Disabled);
    AlignmentEnsemble empty_ens;
    CHECK(verify_alignment_ensemble(empty_ens) == BridgeStatus::Disabled);
    std::vector<float> mapped;
    CHECK(map_latent_ensemble(ens, p.src.data(), p.ds, mapped) ==
          BridgeStatus::Disabled);
    CHECK(mapped.empty());
    std::vector<double> mapped64;
    CHECK(map_latent_ensemble_f64(ens, p.src.data(), p.ds, mapped64) ==
          BridgeStatus::Disabled);
    CHECK(mapped64.empty());

    // Invalid boost round cap fails closed.
    AlignmentBoostConfig too_many;
    too_many.enabled = true;
    too_many.max_rounds = kMaxBridgeBoostRounds + 1;
    AlignmentEnsemble bad;
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, too_many, bad) == BridgeStatus::InvalidArgument);
    CHECK(bad.fit_status == BridgeStatus::InvalidArgument && !bad.calibrated);

    // Guard failures propagate typed statuses.
    AlignmentBoostConfig on;
    on.enabled = true;
    on.max_rounds = 2;
    AlignmentEnsemble guard;
    std::vector<float> bad_src = p.src;
    bad_src[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(fit_alignment_boosted(bad_src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, on, guard) == BridgeStatus::NonFiniteInput);
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), 4, p.ds, p.dt,
                                acfg, on, guard) == BridgeStatus::InsufficientPairs);

    // One-shot ensemble wrapper: max_rounds == 0 equals the base model.
    AlignmentBoostConfig one;
    one.enabled = true;
    one.max_rounds = 0;
    AlignmentEnsemble e1a, e1b;
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, one, e1a) == BridgeStatus::Ok);
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, one, e1b) == BridgeStatus::Ok);
    CHECK(e1a.enabled && e1a.calibrated && e1a.fit_status == BridgeStatus::Ok);
    CHECK(e1a.models.size() == 1 && e1a.rounds_requested == 0 &&
          e1a.rounds_completed == 0);
    CHECK(is_hex64(e1a.ensemble_sha) && e1a.ensemble_sha == e1b.ensemble_sha);
    CHECK(verify_alignment_ensemble(e1a) == BridgeStatus::Ok);
    const AlignmentModel base = e1a.models[0];
    std::vector<float> direct, es_out;
    CHECK(map_latent(base, p.src.data(), p.ds, direct) == BridgeStatus::Ok);
    CHECK(map_latent_ensemble(e1a, p.src.data(), p.ds, es_out) ==
          BridgeStatus::Ok);
    CHECK(es_out == direct);
    std::vector<double> direct64, es64;
    CHECK(map_latent_ensemble_f64(e1a, p.src.data(), p.ds, es64) ==
          BridgeStatus::Ok);
    CHECK(es64.size() == p.dt);
    for (uint32_t i = 0; i < p.dt; ++i) {
        direct64.push_back(static_cast<double>(direct[i]));
        CHECK(std::fabs(es64[i] - direct64[i]) <= 1e-5);
    }

    // Boosted ensemble: verified, deterministic, components = 1 + rounds.
    AlignmentBoostConfig boost;
    boost.enabled = true;
    boost.max_rounds = 4;
    AlignmentEnsemble ba, bb;
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, boost, ba) == BridgeStatus::Ok);
    CHECK(fit_alignment_boosted(p.src.data(), p.tgt.data(), p.n, p.ds, p.dt,
                                acfg, boost, bb) == BridgeStatus::Ok);
    CHECK(ba.enabled && ba.calibrated && ba.fit_status == BridgeStatus::Ok);
    CHECK(ba.rounds_requested == 4 && ba.rounds_completed == 4);
    CHECK(ba.models.size() == 5);
    CHECK(ba.ensemble_sha == bb.ensemble_sha);
    CHECK(verify_alignment_ensemble(ba) == BridgeStatus::Ok);
    CHECK(ba.train_residual_rel_rms <= e1a.train_residual_rel_rms + 1e-12);
    BridgeConfidence conf;
    std::vector<float> bo_out;
    CHECK(map_latent_ensemble(ba, p.src.data(), p.ds, bo_out, &conf) ==
          BridgeStatus::Ok);
    CHECK(bo_out.size() == p.dt && conf.status == BridgeStatus::Ok);
    std::vector<double> bo64;
    CHECK(map_latent_ensemble_f64(ba, p.src.data(), p.ds, bo64) ==
          BridgeStatus::Ok);
    CHECK(bo64.size() == p.dt);
    for (uint32_t i = 0; i < p.dt; ++i) {
        CHECK(bo_out[i] == static_cast<float>(bo64[i]));
    }

    // Tamper on any component or ensemble metadata is rejected.
    AlignmentEnsemble t1 = ba;
    t1.models[0].map[0] += 0.25;
    CHECK(verify_alignment_ensemble(t1) == BridgeStatus::TamperDetected);
    std::vector<float> tf;
    CHECK(map_latent_ensemble(t1, p.src.data(), p.ds, tf) ==
          BridgeStatus::TamperDetected);
    CHECK(tf.empty());
    AlignmentEnsemble t2 = ba;
    t2.ensemble_sha[0] = (t2.ensemble_sha[0] == 'a' ? 'b' : 'a');
    CHECK(verify_alignment_ensemble(t2) == BridgeStatus::TamperDetected);
    AlignmentEnsemble t3 = ba;
    t3.rounds_completed += 1;
    CHECK(verify_alignment_ensemble(t3) == BridgeStatus::TamperDetected);
    AlignmentEnsemble t4 = ba;
    t4.models.back().params_sha[0] = (t4.models.back().params_sha[0] == 'a' ? 'b' : 'a');
    CHECK(verify_alignment_ensemble(t4) == BridgeStatus::TamperDetected);

    // Map input guards fail closed.
    std::vector<float> nan_src = p.src;
    nan_src[0] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> g_out = {1.0f, 2.0f};
    CHECK(map_latent_ensemble(ba, nan_src.data(), p.ds, g_out) ==
          BridgeStatus::NonFiniteInput);
    CHECK(g_out.empty());
    CHECK(map_latent_ensemble(ba, p.src.data(), p.ds - 1, g_out) ==
          BridgeStatus::InvalidArgument);
    CHECK(map_latent_ensemble(ba, nullptr, p.ds, g_out) ==
          BridgeStatus::InvalidArgument);
    CHECK(g_out.empty());
}

} // namespace

int main() {
    test_status_strings();
    test_determinism_and_params();
    test_uncalibrated_and_guards();
    test_nonfinite_guards();
    test_retrieval_beats_controls();
    test_ood_and_confidence();
    test_tamper_detection();
    test_write_gates();
    test_probe_readonly_and_receipts();
    test_boosted_ensemble_seam();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
