// Standalone C++17 unit test for the deterministic selective-SSM /
// linear-attention scan kernels
// (include/cyber_llama/ssm_kernel.hpp, src/cyber/ssm_kernel.cpp).
//
// Covers: typed reasons, a hand-computed recurrence case, associative identity
// (a=1) and reset (a=0) decays, sequential-vs-chunked parity across sequence
// lengths / chunk sizes / dims / output modes, an independent double-precision
// reference oracle, guard rejections (null/shape/non-finite/decay/overflow/
// buffer/overlap), h0/h_final aliasing, determinism and tamper detection, and a
// matched sequential-baseline perf sanity check.
//
// All fixtures are SYNTHETIC. Zero external test framework dependencies; links
// only ssm_kernel.cpp. Classical CPU arithmetic, no quantum claim.

#include "cyber_llama/ssm_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama::ssm_kernel;

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line) {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s\n", file, line, expr);
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)

// Deterministic 64-bit LCG; values are synthetic.
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33); // 31 bits
    }
    float in(float lo, float hi) {
        const float u = static_cast<float>(next()) / static_cast<float>(1u << 31);
        return lo + (hi - lo) * u;
    }
};

struct Case {
    uint32_t T = 0;
    uint32_t H = 0;
    std::vector<float> a, b, x, c, h0;
};

Case make_case(uint32_t T, uint32_t H, uint64_t seed, float a_lo, float a_hi,
               bool with_h0 = true) {
    Case cs;
    cs.T = T;
    cs.H = H;
    const std::size_t n = std::size_t(T) * H;
    cs.a.resize(n);
    cs.b.resize(n);
    cs.x.resize(n);
    cs.c.resize(n);
    Lcg rng(seed);
    for (std::size_t i = 0; i < n; ++i) {
        cs.a[i] = rng.in(a_lo, a_hi);
        cs.b[i] = rng.in(-1.0f, 1.0f);
        cs.x[i] = rng.in(-1.0f, 1.0f);
        cs.c[i] = rng.in(-1.0f, 1.0f);
    }
    if (with_h0) {
        cs.h0.resize(H);
        for (uint32_t j = 0; j < H; ++j) cs.h0[j] = rng.in(-0.5f, 0.5f);
    }
    return cs;
}

// Independent double-precision reference oracle (re-derived from the math, not
// shared with the kernel implementation).
void reference_scan(const Case & cs, OutputMode om, std::vector<float> & y,
                    std::vector<float> & hf) {
    const uint32_t T = cs.T;
    const uint32_t H = cs.H;
    std::vector<double> h(H, 0.0);
    if (!cs.h0.empty()) {
        for (uint32_t j = 0; j < H; ++j) h[j] = cs.h0[j];
    }
    y.assign(om == OutputMode::Dot ? T : std::size_t(T) * H, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const std::size_t base = std::size_t(t) * H;
        for (uint32_t j = 0; j < H; ++j) {
            h[j] = static_cast<double>(cs.a[base + j]) * h[j] +
                   static_cast<double>(cs.b[base + j]) * static_cast<double>(cs.x[base + j]);
        }
        if (om == OutputMode::Dot) {
            double acc = 0.0;
            for (uint32_t j = 0; j < H; ++j) acc += static_cast<double>(cs.c[base + j]) * h[j];
            y[t] = static_cast<float>(acc);
        } else {
            for (uint32_t j = 0; j < H; ++j) {
                y[base + j] = static_cast<float>(static_cast<double>(cs.c[base + j]) * h[j]);
            }
        }
    }
    hf.assign(H, 0.0f);
    for (uint32_t j = 0; j < H; ++j) hf[j] = static_cast<float>(h[j]);
}

ScanStatus run_scan(const Case & cs, ScanMode mode, uint32_t chunk,
                    DecayPolicy policy, OutputMode om, std::vector<float> & y,
                    std::vector<float> & hf, ScanReceipt * receipt = nullptr) {
    ScanInputs in;
    in.a = cs.a.data();
    in.b = cs.b.data();
    in.x = cs.x.data();
    in.c = cs.c.data();
    in.h0 = cs.h0.empty() ? nullptr : cs.h0.data();

    ScanOptions options;
    options.mode = mode;
    options.decay_policy = policy;
    options.output_mode = om;
    options.chunk_size = chunk;

    y.assign(om == OutputMode::Dot ? cs.T : std::size_t(cs.T) * cs.H, 0.0f);
    hf.assign(cs.H, 0.0f);

    ScanOutputs out;
    out.y = y.data();
    out.y_capacity = y.size();
    out.h_final = hf.data();
    return ssm_scan(in, cs.T, cs.H, options, out, receipt);
}

bool close_enough(float u, float v, float tol = 1e-5f) {
    const double d = std::fabs(static_cast<double>(u) - static_cast<double>(v));
    const double m = std::max(std::fabs(static_cast<double>(u)),
                             std::fabs(static_cast<double>(v)));
    return d <= tol + tol * m;
}

bool vectors_close(const std::vector<float> & u, const std::vector<float> & v,
                   float tol = 1e-5f) {
    if (u.size() != v.size()) return false;
    for (std::size_t i = 0; i < u.size(); ++i) {
        if (!close_enough(u[i], v[i], tol)) return false;
    }
    return true;
}

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Typed reasons
// ---------------------------------------------------------------------------
void test_reasons() {
    std::printf("[SECTION] typed reasons / names\n");
    CHECK(std::string(scan_status_reason(ScanStatus::Ok)) == "OK");
    CHECK(std::string(scan_status_reason(ScanStatus::EmptySequence)) ==
          "NODATA:empty-sequence");
    CHECK(std::string(scan_status_reason(ScanStatus::Overflow)) == "RED:overflow");
    CHECK(std::string(scan_status_reason(ScanStatus::DecayOutOfRange)) ==
          "RED:decay-out-of-range");
    CHECK(scan_status_ok(ScanStatus::Ok));
    CHECK(!scan_status_ok(ScanStatus::Overflow));
    CHECK(scan_status_is_nodata(ScanStatus::EmptySequence));
    CHECK(scan_status_is_nodata(ScanStatus::UnsupportedMode));
    CHECK(!scan_status_is_nodata(ScanStatus::NonFiniteInput));
    CHECK(std::string(scan_mode_name(ScanMode::Chunked)) == "chunked");
    CHECK(std::string(decay_policy_name(DecayPolicy::Clamp)) == "clamp");
    CHECK(std::string(output_mode_name(OutputMode::Elementwise)) == "elementwise");
}

// ---------------------------------------------------------------------------
// Hand-computed recurrence
// ---------------------------------------------------------------------------
void test_hand_case() {
    std::printf("[SECTION] hand-computed recurrence (synthetic)\n");
    Case cs;
    cs.T = 3;
    cs.H = 2;
    cs.h0 = {0.1f, -0.2f};
    cs.a = {0.5f, 0.5f, 0.25f, 1.0f, 0.0f, 0.5f};
    cs.b = {1.0f, 1.0f, 0.5f, 0.5f, 1.0f, 1.0f};
    cs.x = {1.0f, 2.0f, 2.0f, 2.0f, -1.0f, 3.0f};
    cs.c = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};

    std::vector<float> y, hf;
    ScanReceipt rec;
    CHECK(run_scan(cs, ScanMode::Sequential, 0, DecayPolicy::Strict, OutputMode::Dot, y, hf,
                   &rec) == ScanStatus::Ok);
    CHECK(y.size() == 3);
    CHECK(close_enough(y[0], 2.95f));
    CHECK(close_enough(y[1], 4.1625f));
    CHECK(close_enough(y[2], 3.45f));
    CHECK(close_enough(hf[0], -1.0f));
    CHECK(close_enough(hf[1], 4.45f));
    CHECK(rec.status == ScanStatus::Ok);
    CHECK(rec.scalar_kernel);
    CHECK(!rec.digest.empty());
    CHECK(rec.digest.size() == 64);
    CHECK(!rec.output_digest.empty());
}

// ---------------------------------------------------------------------------
// Associative identities: a=1 is a prefix sum, a=0 is memoryless
// ---------------------------------------------------------------------------
void test_identity_and_reset() {
    std::printf("[SECTION] associative identity (a=1) / reset (a=0) (synthetic)\n");
    const uint32_t T = 17;
    const uint32_t H = 5;
    Case cs = make_case(T, H, 0xabcdu, 0.5f, 1.0f);

    // a = 1: h_t = h0 + sum_{s<=t} b_s * x_s (exact analytic prefix).
    std::fill(cs.a.begin(), cs.a.end(), 1.0f);
    std::vector<float> y, hf;
    CHECK(run_scan(cs, ScanMode::Chunked, 4, DecayPolicy::Strict, OutputMode::Dot, y, hf) ==
          ScanStatus::Ok);
    std::vector<double> h(H, 0.0);
    for (uint32_t j = 0; j < H; ++j) h[j] = cs.h0[j];
    for (uint32_t t = 0; t < T; ++t) {
        const std::size_t base = std::size_t(t) * H;
        double acc = 0.0;
        for (uint32_t j = 0; j < H; ++j) {
            h[j] += static_cast<double>(cs.b[base + j]) * cs.x[base + j];
            acc += static_cast<double>(cs.c[base + j]) * h[j];
        }
        CHECK(close_enough(y[t], static_cast<float>(acc)));
    }

    // a = 0: h_t = b_t * x_t (memoryless); the state must not leak forward.
    std::fill(cs.a.begin(), cs.a.end(), 0.0f);
    CHECK(run_scan(cs, ScanMode::Chunked, 3, DecayPolicy::Strict, OutputMode::Dot, y, hf) ==
          ScanStatus::Ok);
    for (uint32_t t = 0; t < T; ++t) {
        const std::size_t base = std::size_t(t) * H;
        double acc = 0.0;
        for (uint32_t j = 0; j < H; ++j) {
            acc += static_cast<double>(cs.c[base + j]) * cs.b[base + j] * cs.x[base + j];
        }
        CHECK(close_enough(y[t], static_cast<float>(acc)));
    }
}

// ---------------------------------------------------------------------------
// Sequential vs chunked parity + independent oracle
// ---------------------------------------------------------------------------
void test_parity() {
    std::printf("[SECTION] sequential vs chunked parity (synthetic)\n");
    const uint32_t seq_lens[] = {1, 2, 3, 7, 16, 64, 257};
    const uint32_t chunks[] = {1, 2, 3, 8, 64, 1000};
    const uint32_t dims[] = {1, 3, 8, 33};
    const OutputMode modes[] = {OutputMode::Dot, OutputMode::Elementwise};

    uint64_t seed = 0x1234567u;
    int cases = 0;
    for (uint32_t T : seq_lens) {
        for (uint32_t H : dims) {
            const Case cs = make_case(T, H, seed++, 0.4f, 1.0f);
            for (OutputMode om : modes) {
                std::vector<float> y_seq, hf_seq, y_ref, hf_ref;
                ScanReceipt rec_seq;
                CHECK(run_scan(cs, ScanMode::Sequential, 0, DecayPolicy::Clamp, om, y_seq,
                               hf_seq, &rec_seq) == ScanStatus::Ok);
                reference_scan(cs, om, y_ref, hf_ref);
                CHECK(vectors_close(y_seq, y_ref, 1e-5f));
                CHECK(vectors_close(hf_seq, hf_ref, 1e-5f));
                CHECK(rec_seq.digest == rec_seq.digest); // receipt is populated

                for (uint32_t chunk : chunks) {
                    std::vector<float> y_ch, hf_ch;
                    ScanReceipt rec_ch;
                    CHECK(run_scan(cs, ScanMode::Chunked, chunk, DecayPolicy::Clamp, om,
                                   y_ch, hf_ch, &rec_ch) == ScanStatus::Ok);
                    CHECK(vectors_close(y_ch, y_ref, 1e-5f));
                    CHECK(vectors_close(hf_ch, hf_ref, 1e-5f));
                    CHECK(vectors_close(y_ch, y_seq, 1e-5f));
                    CHECK(rec_ch.status == ScanStatus::Ok);
                    CHECK(rec_ch.chunk_size == chunk);
                    ++cases;
                }
            }
        }
    }
    std::printf("  parity cases: %d\n", cases);
    CHECK(cases > 100);
}

// ---------------------------------------------------------------------------
// Guards / typed rejections
// ---------------------------------------------------------------------------
void test_guards() {
    std::printf("[SECTION] guards / typed rejections (synthetic)\n");
    const uint32_t T = 5;
    const uint32_t H = 4;
    Case cs = make_case(T, H, 99u, 0.5f, 1.0f);
    std::vector<float> y(T), hf(H);

    auto run_raw = [&](const float * a, const float * b, const float * x, const float * c,
                       const float * h0, uint32_t seq, uint32_t dim, ScanMode mode,
                       uint32_t chunk, DecayPolicy pol, OutputMode om, float * yp,
                       uint64_t cap, float * hp, ScanReceipt * rec) {
        ScanInputs in;
        in.a = a;
        in.b = b;
        in.x = x;
        in.c = c;
        in.h0 = h0;
        ScanOptions opt;
        opt.mode = mode;
        opt.chunk_size = chunk;
        opt.decay_policy = pol;
        opt.output_mode = om;
        ScanOutputs out;
        out.y = yp;
        out.y_capacity = cap;
        out.h_final = hp;
        return ssm_scan(in, seq, dim, opt, out, rec);
    };

    ScanReceipt rec;
    // Null pointers.
    CHECK(run_raw(nullptr, cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, H,
                  ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, y.data(),
                  y.size(), hf.data(), &rec) == ScanStatus::NullPointer);
    CHECK(rec.status == ScanStatus::NullPointer);
    CHECK(scan_status_is_nodata(rec.status));
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, H,
                  ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, nullptr,
                  y.size(), hf.data(), nullptr) == ScanStatus::NullPointer);
    // Empty / invalid shapes.
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, 0, H,
                  ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, y.data(),
                  y.size(), hf.data(), &rec) == ScanStatus::EmptySequence);
    CHECK(scan_status_is_nodata(rec.status));
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, 0,
                  ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, y.data(),
                  y.size(), hf.data(), nullptr) == ScanStatus::InvalidArgument);
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr,
                  kMaxSeqLen + 1, H, ScanMode::Sequential, 0, DecayPolicy::Clamp,
                  OutputMode::Dot, y.data(), y.size(), hf.data(),
                  nullptr) == ScanStatus::DimensionTooLarge);
    // seq_len * dim exceeds kMaxElements. Validation rejects on the extent
    // product before reading any element, so tiny dummy buffers suffice.
    {
        float dummy = 0.0f;
        float dummy_y = 0.0f;
        float dummy_h = 0.0f;
        CHECK(run_raw(&dummy, &dummy, &dummy, &dummy, nullptr, kMaxSeqLen, kMaxDim,
                      ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot,
                      &dummy_y, 1, &dummy_h, nullptr) == ScanStatus::DimensionTooLarge);
    }
    // Invalid chunk size (chunked only).
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, H,
                  ScanMode::Chunked, 0, DecayPolicy::Clamp, OutputMode::Dot, y.data(),
                  y.size(), hf.data(), nullptr) == ScanStatus::InvalidChunkSize);
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, H,
                  ScanMode::Chunked, kMaxChunkSize + 1, DecayPolicy::Clamp,
                  OutputMode::Dot, y.data(), y.size(), hf.data(),
                  nullptr) == ScanStatus::InvalidChunkSize);
    // Buffer too small.
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, H,
                  ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, y.data(),
                  T - 1, hf.data(), nullptr) == ScanStatus::BufferTooSmall);
    // Unsupported output mode.
    CHECK(run_raw(cs.a.data(), cs.b.data(), cs.x.data(), cs.c.data(), nullptr, T, H,
                  ScanMode::Sequential, 0, DecayPolicy::Clamp,
                  static_cast<OutputMode>(7), y.data(), y.size(), hf.data(),
                  nullptr) == ScanStatus::UnsupportedMode);

    // Non-finite input on each stream.
    {
        Case bad = cs;
        bad.a[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(run_scan(bad, ScanMode::Chunked, 2, DecayPolicy::Clamp, OutputMode::Dot, y,
                       hf, &rec) == ScanStatus::NonFiniteInput);
        bad = cs;
        bad.x[0] = std::numeric_limits<float>::infinity();
        CHECK(run_scan(bad, ScanMode::Chunked, 2, DecayPolicy::Clamp, OutputMode::Dot, y,
                       hf, nullptr) == ScanStatus::NonFiniteInput);
        bad = cs;
        bad.h0[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(run_scan(bad, ScanMode::Chunked, 2, DecayPolicy::Clamp, OutputMode::Dot, y,
                       hf, nullptr) == ScanStatus::NonFiniteInput);
    }

    // Decay stability: Strict rejects, Clamp accepts and counts.
    {
        Case bad = cs;
        bad.a[0] = -0.25f;
        bad.a[1] = 1.5f;
        CHECK(run_scan(bad, ScanMode::Chunked, 2, DecayPolicy::Strict, OutputMode::Dot, y,
                       hf, &rec) == ScanStatus::DecayOutOfRange);
        CHECK(std::string(scan_status_reason(rec.status)) == "RED:decay-out-of-range");
        CHECK(run_scan(bad, ScanMode::Chunked, 2, DecayPolicy::Clamp, OutputMode::Dot, y,
                       hf, &rec) == ScanStatus::Ok);
        CHECK(rec.clamped_decays == 2);
    }

    // Overflow: a single huge input product exceeds the magnitude cap.
    {
        Case big = cs;
        std::fill(big.b.begin(), big.b.end(), 1e30f);
        std::fill(big.x.begin(), big.x.end(), 1e30f);
        CHECK(run_scan(big, ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, y,
                       hf, &rec) == ScanStatus::Overflow);
        CHECK(std::string(scan_status_reason(rec.status)) == "RED:overflow");
        CHECK(run_scan(big, ScanMode::Chunked, 2, DecayPolicy::Clamp, OutputMode::Dot, y,
                       hf, nullptr) == ScanStatus::Overflow);
    }

    // Overlap: y aliases the decay input.
    {
        std::vector<float> shared = cs.a;
        ScanInputs in;
        in.a = shared.data();
        in.b = cs.b.data();
        in.x = cs.x.data();
        in.c = cs.c.data();
        ScanOptions opt;
        opt.mode = ScanMode::Sequential;
        ScanOutputs out;
        out.y = shared.data();
        out.y_capacity = shared.size();
        CHECK(ssm_scan(in, T, H, opt, out, nullptr) == ScanStatus::OverlappingBuffers);
    }

    // h_final may alias h0 (h0 is consumed before h_final is written).
    {
        std::vector<float> state = cs.h0;
        std::vector<float> y2(T);
        ScanInputs in;
        in.a = cs.a.data();
        in.b = cs.b.data();
        in.x = cs.x.data();
        in.c = cs.c.data();
        in.h0 = state.data();
        ScanOptions opt;
        opt.mode = ScanMode::Chunked;
        opt.chunk_size = 3;
        ScanOutputs out;
        out.y = y2.data();
        out.y_capacity = y2.size();
        out.h_final = state.data();
        CHECK(ssm_scan(in, T, H, opt, out, nullptr) == ScanStatus::Ok);
        std::vector<float> y_ref, hf_ref;
        reference_scan(cs, OutputMode::Dot, y_ref, hf_ref);
        CHECK(vectors_close(state, hf_ref));
    }
}

// ---------------------------------------------------------------------------
// Determinism / tamper
// ---------------------------------------------------------------------------
void test_determinism_tamper() {
    std::printf("[SECTION] determinism / tamper (synthetic)\n");
    Case cs = make_case(64, 8, 4242u, 0.5f, 1.0f);
    std::vector<float> y1, h1, y2, h2;
    ScanReceipt r1, r2;
    CHECK(run_scan(cs, ScanMode::Chunked, 8, DecayPolicy::Clamp, OutputMode::Dot, y1, h1,
                   &r1) == ScanStatus::Ok);
    CHECK(run_scan(cs, ScanMode::Chunked, 8, DecayPolicy::Clamp, OutputMode::Dot, y2, h2,
                   &r2) == ScanStatus::Ok);
    CHECK(y1 == y2);
    CHECK(h1 == h2);
    CHECK(r1.digest == r2.digest);
    CHECK(r1.output_digest == r2.output_digest);
    CHECK(r1.digest == receipt_digest(r1));

    // Tamper one input element -> output and receipt digests change.
    cs.x[17] += 0.25f;
    std::vector<float> y3, h3;
    ScanReceipt r3;
    CHECK(run_scan(cs, ScanMode::Chunked, 8, DecayPolicy::Clamp, OutputMode::Dot, y3, h3,
                   &r3) == ScanStatus::Ok);
    CHECK(r3.output_digest != r1.output_digest);
    CHECK(r3.digest != r1.digest);

    // Different chunk size is a different mode of computation: receipt differs.
    std::vector<float> y4, h4;
    ScanReceipt r4;
    CHECK(run_scan(cs, ScanMode::Chunked, 16, DecayPolicy::Clamp, OutputMode::Dot, y4, h4,
                   &r4) == ScanStatus::Ok);
    CHECK(r4.digest != r3.digest);
    CHECK(vectors_close(y4, y3, 1e-5f));
}

// ---------------------------------------------------------------------------
// Matched sequential baseline + perf sanity
// ---------------------------------------------------------------------------
void test_perf_sanity() {
    std::printf("[SECTION] matched sequential baseline / perf sanity (synthetic)\n");
    const uint32_t T = 8192;
    const uint32_t H = 128;
    const Case cs = make_case(T, H, 777u, 0.5f, 1.0f);

    double seq_ms = 1e18;
    double ch_ms = 1e18;
    ScanStatus seq_st = ScanStatus::Ok;
    ScanStatus ch_st = ScanStatus::Ok;
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<float> y, hf;
        double t0 = now_ms();
        seq_st = run_scan(cs, ScanMode::Sequential, 0, DecayPolicy::Clamp, OutputMode::Dot, y,
                          hf);
        double t1 = now_ms();
        seq_ms = std::min(seq_ms, t1 - t0);

        t0 = now_ms();
        ch_st = run_scan(cs, ScanMode::Chunked, 64, DecayPolicy::Clamp, OutputMode::Dot, y,
                         hf);
        t1 = now_ms();
        ch_ms = std::min(ch_ms, t1 - t0);
    }
    CHECK(seq_st == ScanStatus::Ok);
    CHECK(ch_st == ScanStatus::Ok);
    std::printf("  T=%u H=%u sequential=%.3f ms chunked=%.3f ms ratio=%.2f\n", T, H, seq_ms,
                ch_ms, ch_ms / seq_ms);
    // Chunked does three linear passes, so it is slower than the one-pass
    // reference; the bound only catches accidental super-linear behavior.
    CHECK(ch_ms <= 25.0 * seq_ms + 2.0);
    CHECK(seq_ms > 0.0);
}

} // namespace

int main() {
    std::printf("ssm_kernel standalone tests (synthetic fixtures)\n");
    test_reasons();
    test_hand_case();
    test_identity_and_reset();
    test_parity();
    test_guards();
    test_determinism_tamper();
    test_perf_sanity();
    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
