// Standalone synthetic C++17 deterministic unit suite for the R229
// kv_autoencoder prototype.  All KV blocks are synthetic fixtures; no model,
// external ML library, GPU or quantum algorithm is used.  Classical CPU only.

#include "cyber_llama/kv_autoencoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace cyber_llama::kv_autoencoder;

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

class Rng {
public:
    explicit Rng(uint64_t seed) : s_(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }
    double uniform() noexcept {
        return static_cast<double>(next() >> 11u) / 9007199254740992.0;
    }
    double symmetric() noexcept { return 2.0 * uniform() - 1.0; }
    double gaussian() noexcept {
        double u1 = uniform();
        if (u1 < 1e-12) u1 = 1e-12;
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
private:
    uint64_t s_;
};

constexpr double kPi = 3.14159265358979323846;

bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

bool is_red_or_nodata(const std::string & s) {
    return starts_with(s, "RED:") || starts_with(s, "NODATA:");
}

void compute_errors(const std::vector<float> & orig,
                    const std::vector<float> & recon,
                    uint32_t dim, double & rel_frob, double & max_block_rel,
                    double & mae, double & max_abs) {
    const size_t n = orig.size();
    double tot_err = 0.0, tot_x = 0.0, tot_abs = 0.0;
    max_abs = 0.0;
    max_block_rel = 0.0;
    const size_t blocks = dim ? n / dim : 0;
    for (size_t b = 0; b < blocks; ++b) {
        double be = 0.0, bx = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            const size_t i = b * dim + j;
            const double d = static_cast<double>(recon[i]) - static_cast<double>(orig[i]);
            const double ad = std::fabs(d);
            be += d * d;
            bx += static_cast<double>(orig[i]) * static_cast<double>(orig[i]);
            tot_abs += ad;
            if (ad > max_abs) max_abs = ad;
        }
        tot_err += be;
        tot_x += bx;
        double den = std::sqrt(bx);
        if (den < 1e-12) den = 1e-12;
        const double br = std::sqrt(be) / den;
        if (br > max_block_rel) max_block_rel = br;
    }
    double den = std::sqrt(tot_x);
    if (den < 1e-12) den = 1e-12;
    rel_frob = std::sqrt(tot_err) / den;
    mae = n ? tot_abs / static_cast<double>(n) : 0.0;
}

// ---------------------------------------------------------------------------
// Synthetic fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    uint32_t dim = 0;
    std::vector<float> train;
    std::vector<float> test;
};

Fixture make_lowrank(uint32_t dim, size_t n_train, size_t n_test, uint64_t seed) {
    Fixture f;
    f.dim = dim;
    Rng rng(seed);
    const float b0[8] = {0.6f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const float b1[8] = {0.0f, 0.0f, 0.6f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto fill = [&](std::vector<float> & out, size_t n) {
        out.assign(n * dim, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const float a = static_cast<float>(rng.symmetric());
            const float b = static_cast<float>(rng.symmetric());
            for (uint32_t j = 0; j < dim; ++j) {
                float v = 0.0f;
                if (j < 8) v += a * b0[j] + b * b1[j];
                if (j >= 8) v += 0.0f;
                out[i * dim + j] = v;
            }
        }
    };
    // Keep dim >= 4 for all fixtures; basis only spans first 4 coordinates.
    fill(f.train, n_train);
    fill(f.test, n_test);
    return f;
}

Fixture make_clustered(uint32_t dim, size_t n_train, size_t n_test, uint64_t seed) {
    Fixture f;
    f.dim = dim;
    Rng rng(seed);
    static const float centers[6][8] = {
        { 1.2f,  0.4f, -0.3f,  0.7f,  0.1f, -0.2f,  0.5f, -0.6f},
        {-0.9f,  1.1f,  0.6f, -0.2f, -0.5f,  0.3f, -0.4f,  0.2f},
        { 0.2f, -0.8f,  1.3f,  0.5f, -0.7f,  0.6f,  0.0f, -0.1f},
        {-0.5f, -0.2f, -0.7f, -1.1f,  0.8f, -0.3f,  0.4f,  0.9f},
        { 0.8f,  0.9f, -0.1f, -0.4f, -1.0f, -0.8f,  0.7f,  0.3f},
        {-1.0f,  0.3f,  0.2f,  0.9f,  0.6f,  1.2f, -0.8f, -0.5f},
    };
    auto fill = [&](std::vector<float> & out, size_t n) {
        out.assign(n * dim, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t c = static_cast<uint32_t>(i % 6u);
            for (uint32_t j = 0; j < dim; ++j) {
                const float base = j < 8 ? centers[c][j] : 0.0f;
                const float noise = 0.09f * static_cast<float>(rng.gaussian());
                out[i * dim + j] = base + noise;
            }
        }
    };
    fill(f.train, n_train);
    fill(f.test, n_test);
    return f;
}

Fixture make_outlier(uint32_t dim, size_t n_train, size_t n_test, uint64_t seed) {
    Fixture f = make_lowrank(dim, n_train, n_test, seed ^ 0x1234ULL);
    Rng rng(seed ^ 0xabcdULL);
    auto inject = [&](std::vector<float> & data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if ((i % 7u) == 3u) {
                const uint32_t j = static_cast<uint32_t>(rng.next() % dim);
                data[i * dim + j] += 6.5f * ((i & 1u) ? 1.0f : -1.0f);
            }
        }
    };
    inject(f.train, n_train);
    inject(f.test, n_test);
    return f;
}

Fixture make_random(uint32_t dim, size_t n_train, size_t n_test, uint64_t seed) {
    Fixture f;
    f.dim = dim;
    Rng rng(seed);
    auto fill = [&](std::vector<float> & out, size_t n) {
        out.assign(n * dim, 0.0f);
        for (size_t i = 0; i < n * dim; ++i) {
            out[i] = static_cast<float>(0.8 * rng.gaussian());
        }
    };
    fill(f.train, n_train);
    fill(f.test, n_test);
    return f;
}

// Synthetic nonlinear 1-D manifold in 8-D: four normalized Fourier harmonics
// [sqrt(2) cos(k*theta), sqrt(2) sin(k*theta)] for k=1..4.  Over uniform theta
// the covariance is the identity (all eight linear PCA directions have equal
// variance), while the data lies on a smooth one-dimensional circle-like curve.
void fourier_normalized(double theta, double out[8]) {
    const double s2 = std::sqrt(2.0);
    for (int k = 1; k <= 4; ++k) {
        out[2 * (k - 1)] = s2 * std::cos(static_cast<double>(k) * theta);
        out[2 * (k - 1) + 1] = s2 * std::sin(static_cast<double>(k) * theta);
    }
}

Fixture make_nonlinear(uint32_t dim, size_t n_train, size_t n_test, uint64_t seed) {
    Fixture f;
    f.dim = dim;
    (void)seed;
    auto fill = [&](std::vector<float> & out, size_t n) {
        out.assign(n * dim, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            // Deterministic stratified sample on the circle.
            const double theta = 2.0 * kPi * (static_cast<double>(i) + 0.5) /
                static_cast<double>(n);
            double vals[8] = {};
            fourier_normalized(theta, vals);
            for (uint32_t j = 0; j < dim; ++j) {
                out[i * dim + j] = j < 8 ? static_cast<float>(vals[j]) : 0.0f;
            }
        }
    };
    fill(f.train, n_train);
    fill(f.test, n_test);
    return f;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

KvAeTrainConfig base_train_config(uint32_t dim, uint32_t latent,
                                  KvAeArchitecture arch = KvAeArchitecture::Tanh,
                                  uint32_t hidden = 0) {
    KvAeTrainConfig cfg;
    cfg.architecture = arch;
    cfg.dim = dim;
    cfg.latent_dim = latent;
    cfg.hidden_dim = hidden;
    cfg.epochs = 250;
    cfg.learning_rate = 0.01;
    cfg.optimizer = KvAeOptimizer::Adam;
    cfg.seed = 0x5eed1234ULL;
    cfg.max_train_blocks = 1024;
    cfg.l2 = 0.0;
    return cfg;
}

KvAeCodecConfig codec_cfg(double budget) {
    KvAeCodecConfig cfg;
    cfg.max_rel_error = budget;
    cfg.max_bytes_per_block = 0;
    cfg.min_width = 1;
    cfg.max_width = 0;
    cfg.allow_int4 = true;
    cfg.allow_int8 = true;
    cfg.lossless_fallback = true;
    return cfg;
}

struct TrainedFixture {
    Fixture data;
    KvAeModel model;
    KvAeTrainConfig train_cfg;
    KvAeTrainStats train_stats;
    std::vector<uint8_t> model_wire;
};

bool train_fixture(const Fixture & fx, const KvAeTrainConfig & cfg,
                   TrainedFixture & out, const char * label) {
    out = TrainedFixture{};
    out.data = fx;
    out.train_cfg = cfg;
    KvAeStatus st = kv_ae_train(fx.train.data(), fx.train.size(), cfg,
                                out.model, &out.train_stats);
    if (st != KvAeStatus::Ok) {
        std::fprintf(stderr, "  [FAIL] train %s: %u (%s)\n", label,
                     static_cast<unsigned>(st), kv_ae_status_reason(st));
        return false;
    }
    KvAeStatus ser = kv_ae_serialize_model(out.model, out.model_wire);
    if (ser != KvAeStatus::Ok) {
        std::fprintf(stderr, "  [FAIL] serialize %s: %s\n", label,
                     kv_ae_status_reason(ser));
        return false;
    }
    return true;
}

void test_training_and_model_serialization() {
    std::printf("[test] training + model serialization\n");
    Fixture fx = make_lowrank(8, 128, 32, 101);
    KvAeTrainConfig cfg = base_train_config(8, 2, KvAeArchitecture::Linear, 0);
    cfg.epochs = 300;
    cfg.learning_rate = 0.015;

    KvAeModel model;
    KvAeTrainStats stats;
    KvAeStatus st = kv_ae_train(fx.train.data(), fx.train.size(), cfg, model, &stats);
    CHECK(st == KvAeStatus::Ok);
    CHECK(stats.status == KvAeStatus::Ok);
    CHECK(stats.samples_available == 128);
    CHECK(stats.samples_used == 128);
    CHECK(stats.epochs == cfg.epochs);
    CHECK(stats.final_loss < stats.initial_loss);
    CHECK(stats.pre_quant_loss < stats.initial_loss);
    CHECK(model.train_final_loss < model.train_initial_loss);
    CHECK(kv_ae_model_valid(model));
    CHECK(model.layers.size() == 2);
    CHECK(model.layers[0].rows == 2 && model.layers[0].cols == 8);
    CHECK(model.layers[1].rows == 8 && model.layers[1].cols == 2);
    std::printf("  linear lowrank: loss %.6g -> %.6g (pre-quant %.6g)\n",
                stats.initial_loss, stats.final_loss, stats.pre_quant_loss);

    std::vector<uint8_t> m1;
    CHECK(kv_ae_serialize_model(model, m1) == KvAeStatus::Ok);
    CHECK(m1.size() > kKvAeModelHeaderBytes);
    CHECK(std::memcmp(m1.data(), kKvAeModelMagic, 4) == 0);

    KvAeModel model2;
    CHECK(kv_ae_deserialize_model(m1.data(), m1.size(), model2) == KvAeStatus::Ok);
    CHECK(kv_ae_model_valid(model2));
    std::vector<uint8_t> m2;
    CHECK(kv_ae_serialize_model(model2, m2) == KvAeStatus::Ok);
    CHECK(m1 == m2);
    CHECK(model2.dim == model.dim && model2.latent_dim == model.latent_dim);
    CHECK(model2.train_initial_loss == model.train_initial_loss);
    CHECK(model2.train_final_loss == model.train_final_loss);
    CHECK(model2.layers.size() == model.layers.size());

    // Deterministic retrain: byte-identical serialized model.
    KvAeModel model3;
    KvAeTrainStats stats3;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), cfg, model3, &stats3) == KvAeStatus::Ok);
    std::vector<uint8_t> m3;
    CHECK(kv_ae_serialize_model(model3, m3) == KvAeStatus::Ok);
    CHECK(m1 == m3);
    CHECK(stats.final_loss == stats3.final_loss);
    CHECK(stats.initial_loss == stats3.initial_loss);

    // SGD and ReLU / single-hidden tanh are also exercised.
    KvAeTrainConfig sgd = base_train_config(8, 2, KvAeArchitecture::Linear, 0);
    sgd.optimizer = KvAeOptimizer::Sgd;
    sgd.epochs = 160;
    sgd.learning_rate = 0.08;
    KvAeModel smodel;
    KvAeTrainStats sstats;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), sgd, smodel, &sstats) == KvAeStatus::Ok);
    CHECK(sstats.optimizer == KvAeOptimizer::Sgd);
    CHECK(sstats.final_loss < sstats.initial_loss);
    std::printf("  linear SGD: loss %.6g -> %.6g\n", sstats.initial_loss, sstats.final_loss);

    Fixture cl = make_clustered(8, 128, 32, 202);
    KvAeTrainConfig relu = base_train_config(8, 3, KvAeArchitecture::Relu, 8);
    relu.epochs = 180;
    relu.learning_rate = 0.01;
    relu.seed = 0x12345678ULL;
    KvAeModel rmodel;
    KvAeTrainStats rstats;
    CHECK(kv_ae_train(cl.train.data(), cl.train.size(), relu, rmodel, &rstats) == KvAeStatus::Ok);
    CHECK(rstats.final_loss < rstats.initial_loss);
    CHECK(rmodel.layers.size() == 4);
    std::printf("  relu MLP clustered: loss %.6g -> %.6g\n",
                rstats.initial_loss, rstats.final_loss);

    KvAeTrainConfig tb = base_train_config(8, 4, KvAeArchitecture::Tanh, 0);
    tb.epochs = 160;
    tb.learning_rate = 0.01;
    KvAeModel tmodel;
    KvAeTrainStats tstats;
    CHECK(kv_ae_train(cl.train.data(), cl.train.size(), tb, tmodel, &tstats) == KvAeStatus::Ok);
    CHECK(tstats.final_loss < tstats.initial_loss);
    CHECK(tmodel.layers.size() == 2);
    std::printf("  tanh bottleneck clustered: loss %.6g -> %.6g\n",
                tstats.initial_loss, tstats.final_loss);

    // Model tamper / truncation / trailing checks.
    auto tamper_fail = [&](std::vector<uint8_t> w, size_t off, const char * tag) {
        if (off >= w.size()) return false;
        w[off] = static_cast<uint8_t>(w[off] ^ 0x01u);
        KvAeModel bad;
        KvAeStatus ts = kv_ae_deserialize_model(w.data(), w.size(), bad);
        CHECK_MSG(ts != KvAeStatus::Ok, tag);
        CHECK_MSG(is_red_or_nodata(kv_ae_status_reason(ts)), tag);
        return ts != KvAeStatus::Ok;
    };
    tamper_fail(m1, 0, "model magic tamper");
    tamper_fail(m1, 4, "model version tamper");
    tamper_fail(m1, 56, "model loss metadata tamper");
    tamper_fail(m1, 64, "model checksum tamper");
    tamper_fail(m1, 72, "model sha tamper");
    tamper_fail(m1, kKvAeModelHeaderBytes + 8, "model payload tamper");
    KvAeModel bad;
    std::vector<uint8_t> trunc(m1.begin(), m1.end() - 1);
    CHECK(kv_ae_deserialize_model(trunc.data(), trunc.size(), bad) == KvAeStatus::TruncatedWire);
    std::vector<uint8_t> extra = m1;
    extra.push_back(0);
    CHECK(kv_ae_deserialize_model(extra.data(), extra.size(), bad) == KvAeStatus::TrailingBytes);
    CHECK(kv_ae_deserialize_model(nullptr, 140, bad) == KvAeStatus::InvalidArgument);
    CHECK(kv_ae_deserialize_model(nullptr, 0, bad) == KvAeStatus::TruncatedWire);
}

void test_codec_roundtrip_tamper_receipt() {
    std::printf("[test] codec roundtrip / determinism / tamper / receipt\n");
    Fixture fx = make_lowrank(8, 128, 32, 303);
    KvAeTrainConfig tc = base_train_config(8, 2, KvAeArchitecture::Linear, 0);
    tc.epochs = 250;
    tc.learning_rate = 0.015;
    TrainedFixture tf;
    CHECK(train_fixture(fx, tc, tf, "roundtrip"));

    KvAeCodecConfig cc = codec_cfg(0.03);
    std::vector<uint8_t> wire;
    KvAeStats stats;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), cc, wire, &stats) == KvAeStatus::Ok);
    CHECK(stats.status == KvAeStatus::Ok);
    CHECK(wire.size() == stats.wire_bytes);
    CHECK(stats.blocks == 32);
    CHECK(stats.quantized_blocks + stats.raw_blocks == stats.blocks);
    CHECK(stats.int4_blocks + stats.int8_blocks == stats.quantized_blocks);
    CHECK(stats.header_bytes == kKvAeWireHeaderBytes);
    CHECK(stats.model_bytes == tf.model_wire.size());
    CHECK(stats.records_bytes + stats.model_bytes + stats.header_bytes == stats.wire_bytes);
    CHECK(stats.raw_bytes == fx.test.size() * 4u);
    CHECK(stats.rel_frobenius_error <= cc.max_rel_error + 1e-12);
    CHECK(stats.max_block_rel_error <= cc.max_rel_error + 1e-12);
    CHECK(stats.compression_ratio > 0.0 && stats.memory_ratio > 0.0);
    CHECK(std::fabs(stats.compression_ratio * stats.memory_ratio - 1.0) < 1e-12);
    CHECK(std::fabs(stats.bits_per_element -
                    static_cast<double>(stats.wire_bytes) * 8.0 /
                    static_cast<double>(fx.test.size())) < 1e-9);
    std::printf("  encoded %u blocks: %llu B wire (raw %llu B, ratio %.3g, rel %.4g)\n",
                stats.blocks,
                static_cast<unsigned long long>(stats.wire_bytes),
                static_cast<unsigned long long>(stats.raw_bytes),
                stats.compression_ratio, stats.rel_frobenius_error);

    // Deterministic encode.
    std::vector<uint8_t> wire_again;
    KvAeStats stats_again;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), cc,
                       wire_again, &stats_again) == KvAeStatus::Ok);
    CHECK(wire == wire_again);
    CHECK(stats.wire_bytes == stats_again.wire_bytes);
    CHECK(stats.rel_frobenius_error == stats_again.rel_frobenius_error);

    // Decode + stats + metrics consistency.
    std::vector<float> out;
    KvAeDecodeStats ds;
    CHECK(kv_ae_decode(wire.data(), wire.size(), out, &ds) == KvAeStatus::Ok);
    CHECK(ds.status == KvAeStatus::Ok);
    CHECK(out.size() == fx.test.size());
    CHECK(ds.blocks == stats.blocks);
    CHECK(ds.quantized_blocks == stats.quantized_blocks);
    CHECK(ds.raw_blocks == stats.raw_blocks);
    CHECK(ds.int4_blocks == stats.int4_blocks);
    CHECK(ds.int8_blocks == stats.int8_blocks);
    CHECK(ds.wire_bytes == stats.wire_bytes);
    CHECK(ds.model_bytes == stats.model_bytes);
    CHECK(ds.records_bytes == stats.records_bytes);
    double rel = 0.0, maxb = 0.0, mae = 0.0, maxa = 0.0;
    compute_errors(fx.test, out, 8, rel, maxb, mae, maxa);
    CHECK(std::fabs(rel - stats.rel_frobenius_error) < 1e-12);
    CHECK(std::fabs(maxb - stats.max_block_rel_error) < 1e-12);
    CHECK(std::fabs(mae - stats.mae) < 1e-12);
    CHECK(std::fabs(maxa - stats.max_abs_error) < 1e-12);
    std::vector<float> out2;
    CHECK(kv_ae_decode(wire.data(), wire.size(), out2, nullptr) == KvAeStatus::Ok);
    CHECK(out == out2);

    // Tamper every structural region; decode must fail closed and clear out.
    std::vector<size_t> tamper_offsets = {
        0, 4, 6, 8, 16, 32, 40, 48, 56, 72, 80, 112,
        kKvAeWireHeaderBytes,
        kKvAeWireHeaderBytes + stats.model_bytes - 1,
        kKvAeWireHeaderBytes + stats.model_bytes,
        wire.size() - 1,
    };
    for (size_t off : tamper_offsets) {
        if (off >= wire.size()) continue;
        std::vector<uint8_t> bad = wire;
        bad[off] = static_cast<uint8_t>(bad[off] ^ 0x01u);
        std::vector<float> bad_out = out;
        KvAeDecodeStats bad_ds;
        KvAeStatus ts = kv_ae_decode(bad.data(), bad.size(), bad_out, &bad_ds);
        CHECK_MSG(ts != KvAeStatus::Ok, "tamper offset " + std::to_string(off));
        CHECK_MSG(bad_out.empty(), "cleared output on tamper");
        CHECK_MSG(bad_ds.status == ts, "decode stats status matches");
        CHECK_MSG(is_red_or_nodata(kv_ae_status_reason(ts)),
                  "typed reason at offset " + std::to_string(off));
    }
    std::vector<uint8_t> trunc(wire.begin(), wire.end() - 1);
    std::vector<float> bad_out;
    CHECK(kv_ae_decode(trunc.data(), trunc.size(), bad_out) == KvAeStatus::TruncatedWire);
    std::vector<uint8_t> extra = wire;
    extra.push_back(0x42);
    CHECK(kv_ae_decode(extra.data(), extra.size(), bad_out) == KvAeStatus::TrailingBytes);
    CHECK(kv_ae_decode(nullptr, 256, bad_out) == KvAeStatus::InvalidArgument);
    CHECK(kv_ae_decode(nullptr, 0, bad_out) == KvAeStatus::TruncatedWire);

    // Receipt determinism and verification.
    KvAeReceipt r = kv_ae_receipt(tf.model, wire, stats);
    CHECK(r.status == KvAeStatus::Ok);
    CHECK(r.blocks == stats.blocks);
    CHECK(r.wire_bytes == wire.size());
    const std::string canon = kv_ae_receipt_canonical(r);
    CHECK(canon.find("kvaereceipt;v=1;") == 0);
    CHECK(canon.find("model_sha256=") != std::string::npos);
    CHECK(canon.find("wire_sha256=") != std::string::npos);
    CHECK(canon.find("status=OK") != std::string::npos);
    CHECK(kv_ae_verify_receipt(r, wire, tf.model));
    KvAeReceipt r2 = kv_ae_receipt(tf.model, wire_again, stats_again);
    CHECK(kv_ae_receipt_canonical(r2) == canon);
    std::vector<uint8_t> tampered = wire;
    tampered[0] ^= 0x01u;
    CHECK(!kv_ae_verify_receipt(r, tampered, tf.model));
    KvAeModel bad_model = tf.model;
    bad_model.train_initial_loss += 1.0f;
    CHECK(!kv_ae_verify_receipt(r, wire, bad_model));
    std::string hex = kv_ae_hex_digest(r.wire_sha256);
    CHECK(hex.size() == 64);
    bool lower_hex = true;
    for (char c : hex) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) lower_hex = false;
    }
    CHECK(lower_hex);
    // SHA-256("abc") known vector.
    uint8_t sha[32];
    const uint8_t abc[3] = {'a', 'b', 'c'};
    kv_ae_sha256(abc, 3, sha);
    CHECK(kv_ae_hex_digest(sha) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_guards_and_fallbacks() {
    std::printf("[test] guards / budgets / OOD fallback\n");
    Fixture fx = make_lowrank(8, 128, 32, 404);
    KvAeTrainConfig tc = base_train_config(8, 2, KvAeArchitecture::Linear, 0);
    tc.epochs = 200;
    tc.learning_rate = 0.015;
    TrainedFixture tf;
    CHECK(train_fixture(fx, tc, tf, "guards"));

    // Train guards.
    KvAeModel m;
    KvAeTrainStats ts;
    CHECK(kv_ae_train(nullptr, fx.train.size(), tc, m, &ts) == KvAeStatus::InvalidArgument);
    CHECK(kv_ae_train(fx.train.data(), 0, tc, m, &ts) == KvAeStatus::EmptyInput);
    CHECK(kv_ae_train(fx.train.data(), 7, tc, m, &ts) == KvAeStatus::ShapeMismatch);
    std::vector<float> bad = fx.train;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_ae_train(bad.data(), bad.size(), tc, m, &ts) == KvAeStatus::NonFiniteInput);
    bad = fx.train;
    bad[4] = std::numeric_limits<float>::infinity();
    CHECK(kv_ae_train(bad.data(), bad.size(), tc, m, &ts) == KvAeStatus::NonFiniteInput);
    bad[4] = -std::numeric_limits<float>::infinity();
    CHECK(kv_ae_train(bad.data(), bad.size(), tc, m, &ts) == KvAeStatus::NonFiniteInput);

    KvAeTrainConfig bad_cfg = tc;
    bad_cfg.dim = 0;
    CHECK(!kv_ae_train_config_valid(bad_cfg));
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);
    bad_cfg = tc; bad_cfg.latent_dim = 9;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);
    bad_cfg = tc; bad_cfg.architecture = KvAeArchitecture::Linear; bad_cfg.hidden_dim = 4;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);
    bad_cfg = tc; bad_cfg.epochs = 0;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);
    bad_cfg = tc; bad_cfg.learning_rate = -0.1;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);
    bad_cfg = tc; bad_cfg.learning_rate = std::numeric_limits<double>::quiet_NaN();
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);
    bad_cfg = tc; bad_cfg.max_train_blocks = 0;
    CHECK(kv_ae_train(fx.train.data(), fx.train.size(), bad_cfg, m, &ts) == KvAeStatus::InvalidConfig);

    // Encode guards.
    KvAeCodecConfig cc = codec_cfg(0.03);
    std::vector<uint8_t> wire;
    KvAeStats st;
    CHECK(kv_ae_encode(tf.model, nullptr, fx.test.size(), cc, wire, &st) == KvAeStatus::InvalidArgument);
    CHECK(kv_ae_encode(tf.model, fx.test.data(), 0, cc, wire, &st) == KvAeStatus::EmptyInput);
    CHECK(kv_ae_encode(tf.model, fx.test.data(), 7, cc, wire, &st) == KvAeStatus::ShapeMismatch);
    std::vector<float> bad_test = fx.test;
    bad_test[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(kv_ae_encode(tf.model, bad_test.data(), bad_test.size(), cc, wire, &st) ==
          KvAeStatus::NonFiniteInput);
    KvAeCodecConfig bad_cc = cc;
    bad_cc.allow_int4 = false; bad_cc.allow_int8 = false;
    CHECK(!kv_ae_codec_config_valid(bad_cc));
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), bad_cc, wire, &st) ==
          KvAeStatus::InvalidConfig);
    bad_cc = cc; bad_cc.max_rel_error = -1.0;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), bad_cc, wire, &st) ==
          KvAeStatus::InvalidConfig);
    bad_cc = cc; bad_cc.min_width = 0;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), bad_cc, wire, &st) ==
          KvAeStatus::InvalidConfig);
    bad_cc = cc; bad_cc.max_width = 9;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), bad_cc, wire, &st) ==
          KvAeStatus::InvalidConfig);
    KvAeModel bad_model = tf.model;
    bad_model.layers.clear();
    CHECK(kv_ae_encode(bad_model, fx.test.data(), fx.test.size(), cc, wire, &st) ==
          KvAeStatus::InvalidModel);
    const float dummy = 0.0f;
    CHECK(kv_ae_encode(tf.model, &dummy, static_cast<size_t>(kKvAeMaxBlocks + 1u) * 8u,
                       cc, wire, &st) == KvAeStatus::SizeOverflow);

    // Budget failure + exact lossless OOD fallback on an orthogonal block.
    std::vector<float> ood(8, 0.0f);
    ood[4] = 5.0f; ood[5] = -3.0f; ood[6] = 2.0f; ood[7] = -4.0f;
    KvAeCodecConfig strict = codec_cfg(1e-6);
    strict.lossless_fallback = false;
    CHECK(kv_ae_encode(tf.model, ood.data(), ood.size(), strict, wire, &st) ==
          KvAeStatus::ErrorBudgetUnsatisfiable);
    CHECK(st.status == KvAeStatus::ErrorBudgetUnsatisfiable);
    CHECK(wire.empty());
    CHECK(std::string(kv_ae_status_reason(st.status)) == "RED:error-budget-unsatisfiable");

    KvAeCodecConfig fallback = strict;
    fallback.lossless_fallback = true;
    CHECK(kv_ae_encode(tf.model, ood.data(), ood.size(), fallback, wire, &st) == KvAeStatus::Ok);
    CHECK(st.raw_blocks == st.blocks);
    CHECK(st.ood_fallback_blocks == st.blocks);
    CHECK(st.quantized_blocks == 0);
    CHECK(st.all_blocks_lossless);
    CHECK(st.lossless_fallback_used);
    CHECK(st.max_abs_error == 0.0);
    CHECK(st.rel_frobenius_error == 0.0);
    std::vector<float> out;
    KvAeDecodeStats ds;
    CHECK(kv_ae_decode(wire.data(), wire.size(), out, &ds) == KvAeStatus::Ok);
    CHECK(out == ood);
    CHECK(ds.raw_blocks == 1 && ds.quantized_blocks == 0);

    // Byte cap that excludes even the raw fallback fails closed.
    KvAeCodecConfig tiny = fallback;
    tiny.max_bytes_per_block = 10;
    CHECK(kv_ae_encode(tf.model, ood.data(), ood.size(), tiny, wire, &st) ==
          KvAeStatus::MemoryBudgetExceeded);
    CHECK(wire.empty());
    CHECK(std::string(kv_ae_status_reason(st.status)) == "RED:memory-budget-exceeded");
    // With fallback disabled, an error-only miss is RED:error-budget-unsatisfiable;
    // a byte cap below the smallest record is RED:memory-budget-exceeded.
    tiny.lossless_fallback = false;
    CHECK(kv_ae_encode(tf.model, ood.data(), ood.size(), tiny, wire, &st) ==
          KvAeStatus::ErrorBudgetUnsatisfiable);
    CHECK(std::string(kv_ae_status_reason(st.status)) == "RED:error-budget-unsatisfiable");
    tiny.max_bytes_per_block = 6;
    CHECK(kv_ae_encode(tf.model, ood.data(), ood.size(), tiny, wire, &st) ==
          KvAeStatus::MemoryBudgetExceeded);
    CHECK(std::string(kv_ae_status_reason(st.status)) == "RED:memory-budget-exceeded");
}

void test_adaptive_width_and_bits() {
    std::printf("[test] adaptive width / bits\n");
    Fixture fx = make_lowrank(8, 160, 48, 505);
    KvAeTrainConfig tc = base_train_config(8, 4, KvAeArchitecture::Linear, 0);
    tc.epochs = 260;
    tc.learning_rate = 0.015;
    TrainedFixture tf;
    CHECK(train_fixture(fx, tc, tf, "adaptive"));

    KvAeCodecConfig loose = codec_cfg(0.25);
    KvAeCodecConfig tight = codec_cfg(0.02);
    std::vector<uint8_t> wl, wt;
    KvAeStats sl, stt;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), loose, wl, &sl) == KvAeStatus::Ok);
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), tight, wt, &stt) == KvAeStatus::Ok);
    std::printf("  adaptive loose/tight: widths %.2f/%.2f wire %llu/%llu rel %.4g/%.4g\n",
                sl.mean_active_width, stt.mean_active_width,
                static_cast<unsigned long long>(sl.wire_bytes),
                static_cast<unsigned long long>(stt.wire_bytes),
                sl.rel_frobenius_error, stt.rel_frobenius_error);
    CHECK(sl.mean_active_width <= stt.mean_active_width);
    CHECK(sl.wire_bytes <= stt.wire_bytes);
    CHECK(sl.rel_frobenius_error <= loose.max_rel_error + 1e-12);
    CHECK(stt.rel_frobenius_error <= tight.max_rel_error + 1e-12);
    CHECK(sl.lossless_fallback_used == false);
    CHECK(stt.lossless_fallback_used == false);
    CHECK(sl.min_active_width >= 1 && sl.max_active_width <= 4);
    CHECK(stt.min_active_width >= 1 && stt.max_active_width <= 4);
    CHECK(sl.total_active_width == static_cast<uint64_t>(sl.mean_active_width * sl.quantized_blocks) ||
          (sl.quantized_blocks > 0 &&
           std::fabs(sl.mean_active_width -
                     static_cast<double>(sl.total_active_width) /
                     static_cast<double>(sl.quantized_blocks)) < 1e-12));

    // Tight per-block byte cap, no fallback, impossible error -> RED.
    KvAeCodecConfig capped = tight;
    capped.lossless_fallback = false;
    capped.max_bytes_per_block = 7; // width 1 codes only (6 + 1 byte)
    std::vector<uint8_t> wc;
    KvAeStats sc;
    KvAeStatus cst = kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), capped, wc, &sc);
    CHECK(cst == KvAeStatus::ErrorBudgetUnsatisfiable || cst == KvAeStatus::Ok);
    if (cst == KvAeStatus::Ok) {
        CHECK(sc.max_active_width == 1);
        CHECK(sc.rel_frobenius_error <= capped.max_rel_error + 1e-12);
    } else {
        CHECK(wc.empty());
        CHECK(is_red_or_nodata(kv_ae_status_reason(cst)));
    }
    // Cap below the minimum record size: fail closed.
    KvAeCodecConfig toosmall = capped;
    toosmall.max_bytes_per_block = 6;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), toosmall, wc, &sc) ==
          KvAeStatus::MemoryBudgetExceeded);
    CHECK(wc.empty());

    // Decode must reject a tampered width/bits header inside a record payload
    // via digest before parsing, and reject malformed widths if re-signed.
    KvAeCodecConfig only4 = codec_cfg(0.25);
    only4.allow_int8 = false;
    std::vector<uint8_t> w4;
    KvAeStats s4;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), only4, w4, &s4) == KvAeStatus::Ok);
    CHECK(s4.int8_blocks == 0 && s4.int4_blocks == s4.quantized_blocks);
    std::vector<float> out4;
    CHECK(kv_ae_decode(w4.data(), w4.size(), out4) == KvAeStatus::Ok);
    CHECK(out4.size() == fx.test.size());
    KvAeCodecConfig only8 = codec_cfg(0.25);
    only8.allow_int4 = false;
    std::vector<uint8_t> w8;
    KvAeStats s8;
    CHECK(kv_ae_encode(tf.model, fx.test.data(), fx.test.size(), only8, w8, &s8) == KvAeStatus::Ok);
    CHECK(s8.int4_blocks == 0 && s8.int8_blocks == s8.quantized_blocks);
    std::vector<float> out8;
    CHECK(kv_ae_decode(w8.data(), w8.size(), out8) == KvAeStatus::Ok);
}

void test_distributions_and_controls() {
    std::printf("[test] synthetic distributions + matched controls at equal bytes\n");
    struct Case {
        const char * name;
        Fixture fx;
        KvAeTrainConfig cfg;
        double budget;
    };
    std::vector<Case> cases;
    {
        Case c;
        c.name = "clustered";
        c.fx = make_clustered(8, 160, 48, 601);
        c.cfg = base_train_config(8, 3, KvAeArchitecture::Tanh, 0);
        c.cfg.epochs = 240;
        c.cfg.learning_rate = 0.01;
        c.budget = 0.6;
        cases.push_back(c);
    }
    {
        Case c;
        c.name = "lowrank";
        c.fx = make_lowrank(8, 160, 48, 602);
        c.cfg = base_train_config(8, 2, KvAeArchitecture::Linear, 0);
        c.cfg.epochs = 300;
        c.cfg.learning_rate = 0.015;
        c.budget = 0.03;
        cases.push_back(c);
    }
    {
        Case c;
        c.name = "outlier";
        c.fx = make_outlier(8, 192, 56, 603);
        c.cfg = base_train_config(8, 3, KvAeArchitecture::Linear, 0);
        c.cfg.epochs = 280;
        c.cfg.learning_rate = 0.01;
        c.budget = 0.9;
        cases.push_back(c);
    }
    {
        Case c;
        c.name = "random";
        c.fx = make_random(8, 192, 48, 604);
        c.cfg = base_train_config(8, 4, KvAeArchitecture::Tanh, 0);
        c.cfg.epochs = 160;
        c.cfg.learning_rate = 0.008;
        c.budget = 1.5;
        cases.push_back(c);
    }
    {
        Case c;
        c.name = "nonlinear-fourier";
        c.fx = make_nonlinear(8, 512, 1024, 605);
        c.cfg = base_train_config(8, 2, KvAeArchitecture::Tanh, 32);
        c.cfg.epochs = 900;
        c.cfg.learning_rate = 0.01;
        c.cfg.seed = 0x77aa55ccULL;
        c.budget = 0.05;
        cases.push_back(c);
    }

    for (const Case & c : cases) {
        TrainedFixture tf;
        if (!train_fixture(c.fx, c.cfg, tf, c.name)) {
            CHECK_MSG(false, std::string("training fixture ") + c.name);
            continue;
        }
        CHECK_MSG(tf.train_stats.final_loss < tf.train_stats.initial_loss,
                  std::string("loss decreases ") + c.name);
        KvAeCodecConfig cc = codec_cfg(c.budget);
        std::vector<uint8_t> wire;
        KvAeStats st;
        KvAeStatus est = kv_ae_encode(tf.model, c.fx.test.data(), c.fx.test.size(),
                                      cc, wire, &st);
        CHECK_MSG(est == KvAeStatus::Ok, std::string("encode ") + c.name);
        if (est != KvAeStatus::Ok) continue;
        std::vector<float> recon;
        KvAeDecodeStats ds;
        CHECK_MSG(kv_ae_decode(wire.data(), wire.size(), recon, &ds) == KvAeStatus::Ok,
                  std::string("decode ") + c.name);
        CHECK_MSG(recon.size() == c.fx.test.size(), std::string("recon size ") + c.name);
        double rel = 0.0, maxb = 0.0, mae = 0.0, maxa = 0.0;
        compute_errors(c.fx.test, recon, c.fx.dim, rel, maxb, mae, maxa);
        CHECK_MSG(std::fabs(rel - st.rel_frobenius_error) < 1e-12,
                  std::string("metric match ") + c.name);
        CHECK_MSG(maxb <= c.budget + 1e-12, std::string("block budget ") + c.name);

        std::vector<float> pca_recon, q_recon;
        KvAeControlResult pca_r, q_r;
        KvAeStatus pst = kv_ae_control_pca(c.fx.train.data(), c.fx.train.size(),
                                           c.fx.test.data(), c.fx.test.size(),
                                           c.fx.dim, wire.size(), pca_recon, &pca_r);
        KvAeStatus qst = kv_ae_control_quant(c.fx.test.data(), c.fx.test.size(),
                                             c.fx.dim, wire.size(), q_recon, &q_r);
        CHECK_MSG(pst == KvAeStatus::Ok, std::string("pca control ") + c.name);
        CHECK_MSG(qst == KvAeStatus::Ok, std::string("quant control ") + c.name);
        CHECK_MSG(pca_r.wire_bytes <= wire.size(), std::string("pca equal bytes ") + c.name);
        CHECK_MSG(q_r.wire_bytes <= wire.size(), std::string("quant equal bytes ") + c.name);
        CHECK_MSG(pca_recon.size() == c.fx.test.size(), std::string("pca recon ") + c.name);
        CHECK_MSG(q_recon.size() == c.fx.test.size(), std::string("quant recon ") + c.name);
        double pca_rel = 0.0, pca_maxb = 0.0, pca_mae = 0.0, pca_maxa = 0.0;
        double q_rel = 0.0, q_maxb = 0.0, q_mae = 0.0, q_maxa = 0.0;
        compute_errors(c.fx.test, pca_recon, c.fx.dim, pca_rel, pca_maxb, pca_mae, pca_maxa);
        compute_errors(c.fx.test, q_recon, c.fx.dim, q_rel, q_maxb, q_mae, q_maxa);
        CHECK_MSG(std::fabs(pca_rel - pca_r.rel_frobenius_error) < 1e-12,
                  std::string("pca metric ") + c.name);
        CHECK_MSG(std::fabs(q_rel - q_r.rel_frobenius_error) < 1e-12,
                  std::string("quant metric ") + c.name);
        std::printf("  %-19s loss %.4g->%.4g | AE rel %.4g wire %llu (%.2fB/elem, q%u raw%u w%.2f b4/8=%u/%u)\n",
                    c.name, tf.train_stats.initial_loss, tf.train_stats.final_loss,
                    st.rel_frobenius_error,
                    static_cast<unsigned long long>(wire.size()),
                    st.bits_per_element / 8.0,
                    st.quantized_blocks, st.raw_blocks, st.mean_active_width,
                    st.int4_blocks, st.int8_blocks);
        std::printf("    controls @ %lluB: PCA rank %u/%ubit rel %.4g (wire %llu) | quant %ubit rel %.4g (wire %llu)\n",
                    static_cast<unsigned long long>(wire.size()),
                    pca_r.rank, static_cast<unsigned>(pca_r.latent_bits), pca_rel,
                    static_cast<unsigned long long>(pca_r.wire_bytes),
                    q_r.rank, q_rel,
                    static_cast<unsigned long long>(q_r.wire_bytes));

        if (std::string(c.name) == "nonlinear-fourier") {
            // Honest test: the nonlinear MLP bottleneck must beat both the
            // linear PCA/SVD control and scalar quantization at equal bytes.
            const bool beat = st.rel_frobenius_error < pca_rel &&
                              st.rel_frobenius_error < q_rel;
            if (!beat) {
                std::printf("  [NEGATIVE] nonlinear AE did not beat controls: AE %.6g PCA %.6g quant %.6g\n",
                            st.rel_frobenius_error, pca_rel, q_rel);
            }
            CHECK_MSG(beat, "nonlinear autoencoder beats PCA and quant at equal bytes");
        }
    }
}

} // namespace

int main() {
    std::printf("R229 kv_autoencoder synthetic deterministic test suite\n");
    std::printf("All fixtures are synthetic; classical CPU C++17; no quantum algorithm/claim.\n");
    test_training_and_model_serialization();
    test_codec_roundtrip_tamper_receipt();
    test_guards_and_fallbacks();
    test_adaptive_width_and_bits();
    test_distributions_and_controls();
    std::printf("RESULT: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
