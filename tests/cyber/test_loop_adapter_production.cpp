// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_adapter_production; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (test for the W13 loop adapter bank and full-weight loop controller).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 test for the opt-in per-loop adapter bank in the
// full-weight loop controller (W13 production closure).
// SYNTHETIC fixtures only; classical CPU arithmetic; no quantum claim.

#include "cyber_llama/full_weight_loop_controller.hpp"
#include "cyber_llama/loop_adapter_bank.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::fwlc;

int g_passed = 0;
int g_failed = 0;

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (expr) {                                                          \
            ++g_passed;                                                      \
        } else {                                                             \
            ++g_failed;                                                      \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);       \
        }                                                                    \
    } while (0)

LayerSpec make_layer(uint32_t layer, uint64_t bytes) {
    LayerSpec l;
    l.layer = layer;
    l.shard_id = "shard-" + std::to_string(layer);
    l.shard_bytes = bytes;
    l.shard_available = true;
    l.initially_resident = false;
    l.self_weight = 0.72;
    l.neighbor_weight = 0.22;
    l.bias = 0.35;
    return l;
}

HopSpec make_hop(uint32_t index, std::vector<uint32_t> layers) {
    HopSpec h;
    h.hop_index = index;
    h.layers = std::move(layers);
    h.mode = LoopMode::Banach;
    h.kv_base_bytes = 1000;
    h.kv_extra_bytes = 100;
    h.kv_shadow_raw_bytes_per_pass = 200;
    return h;
}

Request make_request() {
    Request req;
    req.task_id = "adapter-production-cutwire";
    req.model.name = "synthetic-4x8";
    req.model.n_layers = 4;
    req.model.dim = 8;
    for (uint32_t l = 0; l < 4; ++l) {
        req.model.layers.push_back(make_layer(l, 4096));
    }
    req.hops.push_back(make_hop(0, {0, 1}));
    req.hops.push_back(make_hop(1, {2, 3}));
    req.initial_state = {0.25, -0.40, 0.30, 0.10, -0.20, 0.45, -0.35, 0.15};
    return req;
}

Config make_config() {
    Config c = default_config();
    c.policy = MobilizationPolicy::OnDemand;
    c.enable_prefetch = true;
    c.prefetch_lookahead = 4;
    c.vram_budget_bytes = 32768;
    c.max_layer_evals = 256;
    c.kv.enabled = true;
    c.kv.compression_ratio = 0.25;
    c.kv.max_ratio = 1.25;
    c.halt.min_loop_passes = 3;
    c.halt.max_loop_passes = 3;
    c.halt.residual_threshold = 0.0; // never early-halt
    c.halt.allow_early_halt = false;
    c.halt.require_verifier = false;
    return c;
}

cyber_llama::loop_adapter::Bank make_bank(uint32_t hidden = 8) {
    const uint32_t R = 2;
    const uint32_t P = 3;
    std::vector<double> a(static_cast<std::size_t>(P) * R * hidden);
    std::vector<double> b(static_cast<std::size_t>(P) * hidden * R);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = 0.05 * static_cast<double>((i % 5) + 1) * ((i % 2) ? -1.0 : 1.0);
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = 0.04 * static_cast<double>((i % 3) + 1);
    }
    const auto report = cyber_llama::loop_adapter::make_bank(
            4, hidden, 3, P, R, 0.7, a, b);
    return report.bank;
}

void test_default_off_unchanged() {
    const Request request = make_request();
    const Config config = make_config();
    const RunReceipt off = run(request, config);
    CHECK(off.status == Status::Ok);
    CHECK(!off.adapter_enabled);
    CHECK(off.adapter_status == "NODATA:disabled");
    CHECK(off.adapter_bank_sha256 == "none");
    CHECK(off.adapter_passes_applied == 0);
    const RunReceipt again = run(request, config);
    CHECK(off.receipt_sha256 == again.receipt_sha256);
    std::string error;
    CHECK(verify_receipt(off, request, config, &error));

    Request banked = request;
    banked.adapter_bank = make_bank();
    const RunReceipt on = run(banked, config);
    CHECK(on.status == Status::Ok);
    CHECK(on.adapter_enabled);
    CHECK(on.adapter_status == "OBSERVED");
    CHECK(on.adapter_bank_sha256 == banked.adapter_bank.bank_sha256);
    CHECK(on.adapter_passes_applied == on.passes_executed);
    CHECK(on.adapter_passes_applied == 3);
    CHECK(on.adapter_delta_norm > 0.0);
    CHECK(on.receipt_sha256 != off.receipt_sha256);
    CHECK(verify_receipt(on, banked, config, &error));
    // The bank actually changes the committed latent state.
    CHECK(on.final_state != off.final_state);
    // Deterministic.
    const RunReceipt on2 = run(banked, config);
    CHECK(on2.receipt_sha256 == on.receipt_sha256);
}

void test_fail_closed() {
    Request request = make_request();
    const Config config = make_config();

    // Tampered weight (still a valid hex float textually, checksum disagrees).
    cyber_llama::loop_adapter::Bank tampered = make_bank();
    tampered.adapter_a[0] += 0.5;
    request.adapter_bank = tampered;
    const RunReceipt tamper = run(request, config);
    CHECK(tamper.status == Status::RedTamper);
    CHECK(!tamper.committed);
    CHECK(tamper.adapter_status == "RED:bank-tamper");
    CHECK(tamper.adapter_passes_applied == 0);

    // Hidden width mismatch: typed RED, never applied.
    request.adapter_bank = make_bank(4);
    const RunReceipt mismatch = run(request, config);
    CHECK(mismatch.status == Status::RedAdapterMismatch);
    CHECK(mismatch.reason == "RED:adapter-mismatch");
    CHECK(!mismatch.committed);
    CHECK(mismatch.adapter_status == "RED:adapter-dim-mismatch");

    // No bank at all: the default-off path is untouched.
    request.adapter_bank = {};
    const RunReceipt off = run(request, config);
    CHECK(off.status == Status::Ok);
    CHECK(!off.adapter_enabled);
}

void test_no_loop_control() {
    Request request = make_request();
    request.adapter_bank = make_bank();
    const Config config = make_config();
    const RunReceipt no_loop = run_control(request, config, ControlKind::NoLoop);
    CHECK(no_loop.status == Status::Ok);
    CHECK(no_loop.passes_executed == 1);
    CHECK(no_loop.adapter_passes_applied == 1);
    CHECK(no_loop.adapter_enabled);
    Config control_config = config;
    control_config.halt.min_loop_passes = 1;
    control_config.halt.max_loop_passes = 1;
    if (control_config.pass_modes.size() > 1) control_config.pass_modes.resize(1);
    std::string error;
    CHECK(verify_receipt(no_loop, request, control_config, &error));
}

}  // namespace

int main() {
    test_default_off_unchanged();
    test_fail_closed();
    test_no_loop_control();
    std::printf("checks: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
