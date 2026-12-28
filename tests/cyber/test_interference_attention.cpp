// Standalone C++17 unit test for cyber_llama::interference (classical
// interference attention). Zero external test framework dependencies.
//
// Covers: softmax control correctness, interference == control at zero gain,
// constructive/destructive phase behavior, exact phase cancellation, the
// phase_scale coupling, energy/entropy regularizers, sparse top-k, value
// mixing, non-finite/zero-vector/empty/oversize guards, degenerate fallback,
// determinism and receipt SHA, permutation and sign symmetries, and a small
// synthetic CPU throughput check. Every result here is SYNTHETIC: no language
// model is evaluated and no accuracy or speedup over the control is claimed.

#include "cyber_llama/interference_attention.hpp"

#include <algorithm>
#include <chrono>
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

using namespace cyber_llama::interference;

bool near(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

// Deterministic LCG, independent of the module under test.
uint64_t g_lcg = 0x9E3779B97F4A7C15ULL;
double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}
float next_val(float lo, float hi) {
    return static_cast<float>(lo + (hi - lo) * next_unit());
}

struct Fixture {
    std::vector<float> query;
    std::vector<float> keys;
    std::vector<float> values;
    std::vector<float> phases;
    uint32_t n = 0;
    uint32_t d = 0;

    AttentionRow row() const {
        AttentionRow r;
        r.query = query.data();
        r.keys = keys.data();
        r.values = values.empty() ? nullptr : values.data();
        r.phases = phases.empty() ? nullptr : phases.data();
        r.n_keys = n;
        r.dim = d;
        return r;
    }
};

Fixture make_fixture(uint32_t n, uint32_t d) {
    Fixture f;
    f.n = n;
    f.d = d;
    f.query.resize(d);
    f.keys.resize(static_cast<size_t>(n) * d);
    f.values.resize(static_cast<size_t>(n) * d);
    for (float & v : f.query) {
        v = next_val(-2.0f, 2.0f);
    }
    for (float & v : f.keys) {
        v = next_val(-2.0f, 2.0f);
    }
    for (float & v : f.values) {
        v = next_val(-1.0f, 1.0f);
    }
    return f;
}

// Equal-magnitude fixture: q = [1], all keys 0 (all scores 0), supplied phases.
Fixture make_phase_fixture(const std::vector<float> & phases) {
    Fixture f;
    f.n = static_cast<uint32_t>(phases.size());
    f.d = 1;
    f.query = { 1.0f };
    f.keys.assign(f.n, 0.0f);
    f.values.assign(f.n, 0.0f);
    f.phases = phases;
    return f;
}

std::vector<float> run_weights(const Fixture & f, const InterferenceConfig & cfg,
                              AttentionTelemetry * tel = nullptr) {
    std::vector<float> w(f.n, 0.0f);
    const AttentionRow r = f.row();
    const InterferenceStatus st = interference_weights(r, cfg, w.data(), tel);
    CHECK_MSG(st == InterferenceStatus::Ok, interference_status_reason(st));
    return w;
}

std::vector<float> run_control(const Fixture & f, float temperature,
                              uint32_t top_k = 0,
                              AttentionTelemetry * tel = nullptr) {
    std::vector<float> w(f.n, 0.0f);
    const AttentionRow r = f.row();
    const InterferenceStatus st = softmax_weights(r, temperature, top_k, w.data(), tel);
    CHECK_MSG(st == InterferenceStatus::Ok, interference_status_reason(st));
    return w;
}

double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

// -----------------------------------------------------------------------------
// 1. Surface: status strings, mode names, execution class
// -----------------------------------------------------------------------------

void test_surface() {
    std::printf("[surface]\n");
    CHECK(std::strcmp(interference_status_reason(InterferenceStatus::Ok), "OK") == 0);
    CHECK(std::strcmp(interference_status_reason(InterferenceStatus::NonFiniteInput),
                      "NODATA:non-finite-input") == 0);
    CHECK(std::strcmp(interference_mode_name(InterferenceMode::SoftmaxControl),
                      "softmax-control") == 0);
    const std::string execution_class = interference_execution_class();
    CHECK(execution_class.find("CLASSICAL") != std::string::npos);
    CHECK(execution_class.find("quantum") == std::string::npos);
}

// -----------------------------------------------------------------------------
// 2. SHA-256 helper against standard vectors
// -----------------------------------------------------------------------------

void test_sha() {
    std::printf("[sha]\n");
    CHECK(receipt_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(receipt_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(receipt_sha256_hex(
              "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

// -----------------------------------------------------------------------------
// 3. Softmax control
// -----------------------------------------------------------------------------

void test_softmax_control() {
    std::printf("[softmax control]\n");
    Fixture f = make_fixture(7, 5);
    AttentionTelemetry tel;
    const std::vector<float> w = run_control(f, 1.0f, 0, &tel);

    double sum = 0.0;
    for (float v : w) {
        sum += v;
        CHECK(std::isfinite(v));
        CHECK(v >= 0.0f);
    }
    CHECK(near(sum, 1.0, 1e-6));
    CHECK(tel.mode == InterferenceMode::SoftmaxControl);
    CHECK(tel.top_k_kept == 7);
    CHECK(near(tel.weight_sum, 1.0, 1e-6));
    CHECK(tel.max_weight > 0.0);

    // Zero query -> uniform distribution.
    Fixture z = make_fixture(6, 4);
    std::fill(z.query.begin(), z.query.end(), 0.0f);
    const std::vector<float> zw = run_control(z, 1.0f);
    for (float v : zw) {
        CHECK(near(v, 1.0 / 6.0, 1e-6));
    }

    // Known two-key case: q=[1,0], k0=[1,0], k1=[0,1], d=2.
    Fixture k;
    k.n = 2;
    k.d = 2;
    k.query = { 1.0f, 0.0f };
    k.keys = { 1.0f, 0.0f, 0.0f, 1.0f };
    const std::vector<float> kw = run_control(k, 1.0f);
    const double s0 = 1.0 / std::sqrt(2.0);
    const double e0 = std::exp(s0);
    const double e1 = std::exp(0.0);
    CHECK(near(kw[0], e0 / (e0 + e1), 1e-6));
    CHECK(near(kw[1], e1 / (e0 + e1), 1e-6));

    // top-k control keeps exactly k entries.
    const std::vector<float> tw = run_control(f, 1.0f, 3);
    uint32_t kept = 0;
    for (float v : tw) {
        if (v > 0.0f) {
            ++kept;
        }
    }
    CHECK(kept == 3);
}

// -----------------------------------------------------------------------------
// 4. Interference reduces to the control at zero gain
// -----------------------------------------------------------------------------

void test_zero_gain_matches_control() {
    std::printf("[zero gain == control]\n");
    Fixture f = make_fixture(17, 8);
    const float temperatures[] = { 0.5f, 1.0f, 2.0f };
    const uint32_t top_ks[] = { 0, 5 };
    for (float t : temperatures) {
        for (uint32_t tk : top_ks) {
            InterferenceConfig cfg;
            cfg.temperature = t;
            cfg.coherence_gain = 0.0f;
            cfg.top_k = tk;
            AttentionTelemetry it;
            AttentionTelemetry ct;
            const std::vector<float> iw = run_weights(f, cfg, &it);
            const std::vector<float> cw = run_control(f, t, tk, &ct);
            CHECK_MSG(max_diff(iw, cw) < 1e-6,
                      "T=" + std::to_string(t) + " top_k=" + std::to_string(tk));
            CHECK(near(it.entropy, ct.entropy, 1e-9));
            CHECK(near(it.expected_energy, ct.expected_energy, 1e-9));
            CHECK(it.mode == InterferenceMode::Interference);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Constructive / destructive phase behavior
// -----------------------------------------------------------------------------

void test_phase_coherence() {
    std::printf("[phase coherence]\n");
    const double delta = 3.14159265358979323846 / 3.0;
    Fixture f = make_phase_fixture({ 0.0f, static_cast<float>(delta),
                                    static_cast<float>(3.14159265358979323846) });
    InterferenceConfig cfg;
    cfg.coherence_gain = 0.9f;
    AttentionTelemetry tel;
    const std::vector<float> w = run_weights(f, cfg, &tel);

    // A = e^{i delta} (the pi phase cancels the 0 phase), so |A|^2 = 1 and
    // I = 3 -> visibility 1/3, coherent phase delta.
    CHECK(near(tel.visibility, 1.0 / 3.0, 1e-6));
    CHECK(near(tel.mean_phase_cos, std::cos(delta), 1e-6));
    // Constructive (in-phase with A) > neutral > destructive (anti-phase).
    CHECK(w[1] > w[0]);
    CHECK(w[0] > w[2]);
    // And relative to the uniform control.
    CHECK(w[1] > 1.0f / 3.0f);
    CHECK(w[2] < 1.0f / 3.0f);
    double sum = 0.0;
    for (float v : w) {
        sum += v;
    }
    CHECK(near(sum, 1.0, 1e-6));

    // Exact cancellation: equal magnitudes, opposite phases -> A = 0, no
    // interference effect (visibility 0), weights equal the control.
    Fixture c = make_phase_fixture({ 0.0f, static_cast<float>(3.14159265358979323846) });
    AttentionTelemetry ct;
    const std::vector<float> cw = run_weights(c, cfg, &ct);
    CHECK(ct.visibility < 1e-12);
    CHECK(near(ct.mean_phase_cos, 0.0, 1e-6));
    CHECK(near(cw[0], 0.5, 1e-6));
    CHECK(near(cw[1], 0.5, 1e-6));

    // Score-derived phases: changing phase_scale changes the distribution.
    Fixture s = make_fixture(8, 4);
    InterferenceConfig c0;
    c0.phase_scale = 0.0f;
    InterferenceConfig c1;
    c1.phase_scale = 0.7f;
    const std::vector<float> w0 = run_weights(s, c0);
    const std::vector<float> w1 = run_weights(s, c1);
    CHECK(max_diff(w0, w1) > 1e-4);
}

// -----------------------------------------------------------------------------
// 6. Energy / entropy regularizers
// -----------------------------------------------------------------------------

void test_regularizers() {
    std::printf("[regularizers]\n");
    Fixture f = make_fixture(12, 6);
    InterferenceConfig base;
    base.coherence_gain = 0.0f;
    AttentionTelemetry t0;
    const std::vector<float> w0 = run_weights(f, base, &t0);

    InterferenceConfig energy = base;
    energy.energy_weight = 0.5f;
    AttentionTelemetry t1;
    const std::vector<float> w1 = run_weights(f, energy, &t1);
    CHECK(t1.expected_energy < t0.expected_energy - 1e-9);
    double s1 = 0.0;
    for (float v : w1) {
        s1 += v;
    }
    CHECK(near(s1, 1.0, 1e-6));

    InterferenceConfig entropy = base;
    entropy.entropy_weight = 1.0f;
    AttentionTelemetry t2;
    const std::vector<float> w2 = run_weights(f, entropy, &t2);
    CHECK(t2.entropy > t0.entropy + 1e-6);
    double s2 = 0.0;
    for (float v : w2) {
        s2 += v;
    }
    CHECK(near(s2, 1.0, 1e-6));
}

// -----------------------------------------------------------------------------
// 7. Sparse top-k
// -----------------------------------------------------------------------------

void test_top_k() {
    std::printf("[top-k]\n");
    Fixture f = make_fixture(11, 5);
    InterferenceConfig base;
    base.coherence_gain = 0.3f;
    const std::vector<float> dense = run_weights(f, base);

    std::vector<uint32_t> order(f.n);
    for (uint32_t i = 0; i < f.n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&dense](uint32_t a, uint32_t b) {
        if (dense[a] != dense[b]) {
            return dense[a] > dense[b];
        }
        return a < b;
    });

    InterferenceConfig sparse = base;
    sparse.top_k = 4;
    AttentionTelemetry tel;
    const std::vector<float> w = run_weights(f, sparse, &tel);
    uint32_t kept = 0;
    double sum = 0.0;
    for (uint32_t j = 0; j < f.n; ++j) {
        sum += w[j];
        if (w[j] > 0.0f) {
            ++kept;
            bool in_top = false;
            for (uint32_t r = 0; r < 4; ++r) {
                in_top = in_top || (order[r] == j);
            }
            CHECK_MSG(in_top, "kept index not in dense top-4");
        }
    }
    CHECK(kept == 4);
    CHECK(tel.top_k_kept == 4);
    CHECK(near(sum, 1.0, 1e-6));
}

// -----------------------------------------------------------------------------
// 8. Value mixing
// -----------------------------------------------------------------------------

void test_value_mixing() {
    std::printf("[value mixing]\n");
    Fixture f = make_fixture(5, 5);
    // Identity values: out[i] == w[i].
    for (uint32_t j = 0; j < 5; ++j) {
        for (uint32_t i = 0; i < 5; ++i) {
            f.values[static_cast<size_t>(j) * 5 + i] = (i == j) ? 1.0f : 0.0f;
        }
    }
    InterferenceConfig cfg;
    cfg.coherence_gain = 0.4f;
    AttentionTelemetry tel;
    std::vector<float> out(5, 0.0f);
    const AttentionRow r = f.row();
    CHECK(interference_attention(r, cfg, out.data(), &tel) == InterferenceStatus::Ok);
    const std::vector<float> w = run_weights(f, cfg);
    CHECK(max_diff(out, w) < 1e-6);

    // General values: out == sum_j w_j v_j.
    Fixture g = make_fixture(9, 4);
    std::vector<float> gout(4, 0.0f);
    const AttentionRow gr = g.row();
    CHECK(interference_attention(gr, cfg, gout.data(), nullptr) ==
          InterferenceStatus::Ok);
    const std::vector<float> gw = run_weights(g, cfg);
    for (uint32_t i = 0; i < 4; ++i) {
        double acc = 0.0;
        for (uint32_t j = 0; j < 9; ++j) {
            acc += gw[j] * g.values[static_cast<size_t>(j) * 4 + i];
        }
        CHECK(near(gout[i], acc, 1e-6));
    }
}

// -----------------------------------------------------------------------------
// 9. Guards: typed failure for malformed input
// -----------------------------------------------------------------------------

void test_guards() {
    std::printf("[guards]\n");
    Fixture f = make_fixture(4, 3);
    InterferenceConfig cfg;
    std::vector<float> w(4, 0.0f);
    const AttentionRow good = f.row();

    CHECK(softmax_weights(good, 1.0f, 0, nullptr, nullptr) ==
          InterferenceStatus::InvalidArgument);
    CHECK(interference_weights(good, cfg, nullptr, nullptr) ==
          InterferenceStatus::InvalidArgument);
    {
        AttentionRow r = good;
        r.values = nullptr;
        std::vector<float> out(3, 0.0f);
        CHECK(interference_attention(r, cfg, out.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    {
        AttentionRow r = good;
        r.query = nullptr;
        CHECK(interference_weights(r, cfg, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    {
        AttentionRow r = good;
        r.keys = nullptr;
        CHECK(interference_weights(r, cfg, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    {
        AttentionRow r = good;
        r.n_keys = 0;
        CHECK(interference_weights(r, cfg, w.data(), nullptr) ==
              InterferenceStatus::EmptyInput);
    }
    {
        AttentionRow r = good;
        r.dim = 0;
        CHECK(interference_weights(r, cfg, w.data(), nullptr) ==
              InterferenceStatus::EmptyInput);
    }
    {
        Fixture big = make_fixture(1, kMaxHeadDim + 1);
        std::vector<float> bw(1, 0.0f);
        CHECK(interference_weights(big.row(), cfg, bw.data(), nullptr) ==
              InterferenceStatus::DimensionTooLarge);
    }
    {
        Fixture big = make_fixture(kMaxKeys + 1, 1);
        std::vector<float> bw(kMaxKeys + 1, 0.0f);
        CHECK(interference_weights(big.row(), cfg, bw.data(), nullptr) ==
              InterferenceStatus::DimensionTooLarge);
    }
    {
        Fixture bad = make_fixture(4, 3);
        bad.query[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(interference_weights(bad.row(), cfg, w.data(), nullptr) ==
              InterferenceStatus::NonFiniteInput);
    }
    {
        Fixture bad = make_fixture(4, 3);
        bad.keys[1] = std::numeric_limits<float>::infinity();
        CHECK(interference_weights(bad.row(), cfg, w.data(), nullptr) ==
              InterferenceStatus::NonFiniteInput);
    }
    {
        Fixture bad = make_fixture(4, 3);
        bad.phases.assign(4, 0.0f);
        bad.phases[2] = std::numeric_limits<float>::quiet_NaN();
        CHECK(interference_weights(bad.row(), cfg, w.data(), nullptr) ==
              InterferenceStatus::NonFiniteInput);
    }
    {
        Fixture bad = make_fixture(4, 3);
        bad.values[0] = std::numeric_limits<float>::infinity();
        std::vector<float> out(3, 0.0f);
        CHECK(interference_attention(bad.row(), cfg, out.data(), nullptr) ==
              InterferenceStatus::NonFiniteInput);
    }
    {
        InterferenceConfig bad = cfg;
        bad.temperature = 0.0f;
        CHECK(interference_weights(good, bad, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
        bad.temperature = std::numeric_limits<float>::quiet_NaN();
        CHECK(interference_weights(good, bad, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    {
        InterferenceConfig bad = cfg;
        bad.coherence_gain = -1.0f;
        CHECK(interference_weights(good, bad, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    {
        InterferenceConfig bad = cfg;
        bad.top_k = kMaxTopK + 1;
        CHECK(interference_weights(good, bad, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    {
        InterferenceConfig bad = cfg;
        bad.top_k = 5; // n = 4
        CHECK(interference_weights(good, bad, w.data(), nullptr) ==
              InterferenceStatus::InvalidArgument);
    }
    // A failed call leaves a typed telemetry status, never a silent success.
    AttentionTelemetry tel;
    {
        AttentionRow r = good;
        r.n_keys = 0;
        interference_weights(r, cfg, w.data(), &tel);
        CHECK(tel.status == InterferenceStatus::EmptyInput);
    }
}

// -----------------------------------------------------------------------------
// 10. Degenerate fallback
// -----------------------------------------------------------------------------

void test_fallback() {
    std::printf("[fallback]\n");
    const double pi = 3.14159265358979323846;
    // Three equal amplitudes at phase 0 and one at pi: A = 2, I = 4,
    // visibility = 1. With gain 1.5 the anti-phase factor is 1 - 1.5 = -0.5,
    // which is not a probability, so the kernel must fall back.
    Fixture f = make_phase_fixture({ 0.0f, 0.0f, 0.0f, static_cast<float>(pi) });
    InterferenceConfig cfg;
    cfg.coherence_gain = 1.5f;
    AttentionTelemetry tel;
    const std::vector<float> w = run_weights(f, cfg, &tel);
    CHECK(tel.mode == InterferenceMode::FallbackSoftmax);
    CHECK(tel.fallback_triggered);
    CHECK(near(tel.visibility, 1.0, 1e-6));
    for (float v : w) {
        CHECK(near(v, 0.25, 1e-6));
    }

    InterferenceConfig strict = cfg;
    strict.fallback_to_softmax = false;
    std::vector<float> sw(4, 0.0f);
    const AttentionRow r = f.row();
    CHECK(interference_weights(r, strict, sw.data(), nullptr) ==
          InterferenceStatus::Degenerate);
}

// -----------------------------------------------------------------------------
// 11. Determinism, receipt SHA, symmetries
// -----------------------------------------------------------------------------

void test_determinism_and_symmetry() {
    std::printf("[determinism/symmetry]\n");
    Fixture f = make_fixture(9, 6);
    f.phases.resize(9);
    for (float & p : f.phases) {
        p = next_val(-3.0f, 3.0f);
    }
    InterferenceConfig cfg;
    cfg.coherence_gain = 0.6f;
    cfg.phase_scale = 0.3f;
    cfg.energy_weight = 0.1f;

    AttentionTelemetry t1;
    AttentionTelemetry t2;
    const std::vector<float> w1 = run_weights(f, cfg, &t1);
    const std::vector<float> w2 = run_weights(f, cfg, &t2);
    CHECK(std::memcmp(w1.data(), w2.data(), w1.size() * sizeof(float)) == 0);
    CHECK(t1.receipt_fnv1a64 == t2.receipt_fnv1a64);
    CHECK(telemetry_receipt_sha256(t1) == telemetry_receipt_sha256(t2));

    InterferenceConfig other = cfg;
    other.temperature = 1.3f;
    AttentionTelemetry t3;
    run_weights(f, other, &t3);
    CHECK(telemetry_receipt_sha256(t3) != telemetry_receipt_sha256(t1));

    // Permutation equivariance: reversing the key order reverses the weights.
    Fixture p = f;
    for (uint32_t j = 0; j < f.n; ++j) {
        const uint32_t dst = f.n - 1 - j;
        for (uint32_t i = 0; i < f.d; ++i) {
            p.keys[static_cast<size_t>(dst) * f.d + i] =
                    f.keys[static_cast<size_t>(j) * f.d + i];
            p.values[static_cast<size_t>(dst) * f.d + i] =
                    f.values[static_cast<size_t>(j) * f.d + i];
        }
        p.phases[dst] = f.phases[j];
    }
    AttentionTelemetry tp;
    const std::vector<float> wp = run_weights(p, cfg, &tp);
    for (uint32_t j = 0; j < f.n; ++j) {
        CHECK_MSG(near(wp[f.n - 1 - j], w1[j], 1e-6), "permutation mismatch");
    }
    CHECK(near(tp.entropy, t1.entropy, 1e-9));
    CHECK(near(tp.visibility, t1.visibility, 1e-9));

    // Sign symmetry: negating q and every key leaves scores unchanged, so the
    // score-derived interference weights are unchanged.
    Fixture s = f;
    s.phases.clear();
    for (float & v : s.query) {
        v = -v;
    }
    for (float & v : s.keys) {
        v = -v;
    }
    AttentionTelemetry ts1;
    AttentionTelemetry ts2;
    const std::vector<float> ws1 = run_weights(s, cfg, &ts1);
    Fixture s2 = s;
    for (float & v : s2.query) {
        v = -v;
    }
    for (float & v : s2.keys) {
        v = -v;
    }
    const std::vector<float> ws2 = run_weights(s2, cfg, &ts2);
    CHECK(max_diff(ws1, ws2) < 1e-6);
    CHECK(near(ts1.entropy, ts2.entropy, 1e-9));
}

// -----------------------------------------------------------------------------
// 12. Synthetic coherence comparison (labeled; no accuracy claim)
// -----------------------------------------------------------------------------

void test_synthetic_comparison() {
    std::printf("[synthetic comparison]\n");
    const double pi = 3.14159265358979323846;
    // Two in-phase target keys and one anti-phase distractor. By construction
    // the coherent field points at the targets, so interference should move
    // mass from the distractor to the targets relative to the control. This is
    // a mechanism check on a synthetic fixture, NOT evidence of model quality.
    Fixture f = make_phase_fixture({ 0.0f, 0.0f, static_cast<float>(pi) });
    InterferenceConfig cfg;
    cfg.coherence_gain = 0.9f;
    const std::vector<float> wi = run_weights(f, cfg);
    const std::vector<float> wc = run_control(f, 1.0f);

    const double target_i = (wi[0] + wi[1]) / 2.0;
    const double target_c = (wc[0] + wc[1]) / 2.0;
    std::printf("  SYNTHETIC: target mean weight interference=%.6f control=%.6f "
                "distractor interference=%.6f control=%.6f\n",
                target_i, target_c, static_cast<double>(wi[2]),
                static_cast<double>(wc[2]));
    CHECK(target_i > target_c);
    CHECK(wi[2] < wc[2]);
    // Honest framing: the control is already uniform here, so this measures
    // the phase mechanism only. No gain on real attention is claimed.
    CHECK(near(wc[0], 1.0 / 3.0, 1e-6));
}

// -----------------------------------------------------------------------------
// 13. Small synthetic CPU throughput check
// -----------------------------------------------------------------------------

void test_perf() {
    std::printf("[cpu perf]\n");
    Fixture f = make_fixture(1024, 64);
    InterferenceConfig cfg;
    cfg.coherence_gain = 0.5f;
    cfg.phase_scale = 0.3f;
    std::vector<float> w(f.n, 0.0f);
    const AttentionRow r = f.row();

    // Warm up once, then time a fixed number of rows.
    CHECK(interference_weights(r, cfg, w.data(), nullptr) == InterferenceStatus::Ok);
    constexpr int kRows = 32;
    const auto start = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kRows; ++rep) {
        if (interference_weights(r, cfg, w.data(), nullptr) != InterferenceStatus::Ok) {
            CHECK_MSG(false, "perf call failed");
            break;
        }
    }
    const auto stop = std::chrono::steady_clock::now();
    const double seconds =
            std::chrono::duration<double>(stop - start).count();
    const double per_row = seconds / kRows;
    const double key_ops = static_cast<double>(kRows) * f.n * f.d;
    std::printf("  SYNTHETIC perf: n=1024 d=64 rows=%d  %.3f ms/row  %.2f Mkey-ops/s\n",
                kRows, per_row * 1e3, key_ops / seconds / 1e6);
    CHECK(seconds < 5.0); // generous bound; this is a smoke check, not a benchmark
}

} // namespace

int main() {
    std::printf("test_interference_attention (synthetic fixtures, classical CPU)\n");
    test_surface();
    test_sha();
    test_softmax_control();
    test_zero_gain_matches_control();
    test_phase_coherence();
    test_regularizers();
    test_top_k();
    test_value_mixing();
    test_guards();
    test_fallback();
    test_determinism_and_symmetry();
    test_synthetic_comparison();
    test_perf();

    std::printf("%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
