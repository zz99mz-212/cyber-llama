// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module model_hot_reload; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic model lifecycle/hot-swap state machine).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test suite for cyber_llama::model_lifecycle.
//
// SYNTHETIC ONLY: every manifest, payload, VRAM figure and health verdict is a
// synthetic fixture. No model is loaded, no GPU is touched, no wall clock is
// read and no thread is used. All orderings are deterministic single-threaded
// interleavings that model concurrent request/lease activity.
//
// Zero external test framework dependencies.

#include "cyber_llama/model_hot_reload.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::model_lifecycle;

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

constexpr uint64_t kMiB = 1024ull * 1024ull;

// -----------------------------------------------------------------------------
// Fixtures (all synthetic)
// -----------------------------------------------------------------------------

std::vector<uint8_t> bytes(const std::string & text) {
    return std::vector<uint8_t>(text.begin(), text.end());
}

LifecycleConfig base_config() {
    LifecycleConfig cfg;
    cfg.max_resident_generations = 4;
    cfg.max_parallel_slots = 4;
    cfg.require_provenance = true;
    cfg.allowed_licenses = {"apache-2.0"};
    cfg.engine.known = true;
    cfg.engine.max_context_tokens = 8192;
    cfg.engine.kv_element_bits_mask = (1ull << 16) | (1ull << 8);
    cfg.engine.loop_supported = true;
    cfg.engine.hop_supported = false;
    cfg.engine.supported_architectures = {"llama", "cyber-llama"};
    cfg.resources.known = true;
    cfg.resources.vram_capacity_bytes = 1ull << 30; // 1 GiB synthetic
    cfg.resources.vram_reserved_bytes = 0;
    cfg.max_event_log_entries = 4096;
    return cfg;
}

CandidateManifest base_manifest(uint32_t version, const std::string & payload = "payload") {
    CandidateManifest manifest;
    manifest.model_id = "synthetic-llama";
    manifest.model_version = version;
    manifest.architecture = "llama";
    manifest.license = "apache-2.0";
    manifest.rights = RightsLevel::Allowed;
    manifest.provenance_source = "synthetic://r247";
    manifest.payload_sha256 = sha256_hex(payload);
    manifest.weights_bytes = 128 * kMiB;
    manifest.kv_bytes = 32 * kMiB;
    manifest.scratch_bytes = 8 * kMiB; // 168 MiB total
    manifest.context_tokens = 4096;
    manifest.kv_element_bits = 16;
    return manifest;
}

CandidateSpec candidate(uint32_t version, const std::string & payload = "payload",
                        bool bind_manifest_digest = true) {
    CandidateSpec spec;
    spec.manifest = base_manifest(version, payload);
    spec.payload = bytes(payload);
    if (bind_manifest_digest) {
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
    }
    return spec;
}

LifecycleState state_of(ModelLifecycleManager & manager, ModelHandle handle) {
    GenerationInfo info;
    if (!manager.inspect(handle, &info)) return LifecycleState::Empty;
    return info.state;
}

uint64_t leases_of(ModelLifecycleManager & manager, ModelHandle handle) {
    GenerationInfo info;
    return manager.inspect(handle, &info) ? info.lease_count : 0;
}

void expect_code(const LifecycleResult & result, LifecycleCode code) {
    CHECK(result.code == code);
    CHECK(result.reason == std::string(lifecycle_code_reason(code)));
}

ModelHandle bring_up(ModelLifecycleManager & manager, uint32_t version,
                     const std::string & payload = "payload") {
    const LifecycleResult staged = manager.stage_candidate(candidate(version, payload));
    CHECK(staged.ok());
    const LifecycleResult verified = manager.verify_candidate(staged.handle);
    CHECK(verified.ok());
    const LifecycleResult activated = manager.activate(verified.handle);
    CHECK(activated.ok());
    return activated.handle;
}

// -----------------------------------------------------------------------------
// 0. SHA-256 and canonical digest basics
// -----------------------------------------------------------------------------
void test_sha_and_manifest_digest() {
    std::printf("[SECTION] sha256 + manifest canonical digest\n");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(is_sha256_hex(sha256_hex("abc")));
    CHECK(!is_sha256_hex("ABC"));
    CHECK(!is_sha256_hex(std::string(63, 'a')));
    CHECK(sha256_hex(nullptr, 0) == sha256_hex(""));
    CHECK(sha256_hex(nullptr, 4).empty());

    CandidateManifest m = base_manifest(1);
    const std::string a = candidate_manifest_sha256(m);
    CHECK(is_sha256_hex(a));
    CHECK(a == candidate_manifest_sha256(m));
    m.model_version = 2;
    CHECK(a != candidate_manifest_sha256(m));
    m = base_manifest(1);
    m.rights = RightsLevel::UnknownQuarantine;
    CHECK(a != candidate_manifest_sha256(m));
}

// -----------------------------------------------------------------------------
// 1. Stage -> verify -> activate, then a second generation swap
// -----------------------------------------------------------------------------
void test_stage_verify_activate_flow() {
    std::printf("[SECTION] stage/verify/activate flow\n");
    ModelLifecycleManager manager(base_config());
    CHECK(manager.config_valid());

    const LifecycleResult staged = manager.stage_candidate(candidate(1, "p1"));
    CHECK(staged.ok());
    CHECK(staged.handle.generation == 1);
    CHECK(staged.handle.token == 1);
    CHECK(manager.next_generation_id() == 2);
    CHECK(manager.resident_count() == 1);
    CHECK(state_of(manager, staged.handle) == LifecycleState::Staged);

    const LifecycleResult verified = manager.verify_candidate(staged.handle);
    CHECK(verified.ok());
    CHECK(state_of(manager, staged.handle) == LifecycleState::Verified);

    const LifecycleResult activated = manager.activate(verified.handle);
    CHECK(activated.ok());
    CHECK(state_of(manager, activated.handle) == LifecycleState::Active);

    ModelHandle active{};
    CHECK(manager.find_active(&active));
    CHECK(active == activated.handle);
    CHECK(!manager.find_last_known_good(nullptr));
    CHECK(manager.receipts().size() == 3);
    for (const LifecycleReceipt & receipt : manager.receipts()) {
        CHECK(receipt.ok());
        CHECK(verify_lifecycle_receipt(receipt));
    }
    CHECK(manager.event_log_sha256() == sha256_hex(manager.event_log_json()));

    const ModelHandle second = bring_up(manager, 2, "p2");
    CHECK(state_of(manager, activated.handle) == LifecycleState::Draining);
    CHECK(state_of(manager, second) == LifecycleState::Active);
    CHECK(manager.resident_count() == 2);
    ModelHandle lkg{};
    CHECK(manager.find_last_known_good(&lkg));
    CHECK(lkg == activated.handle);

    const LifecycleResult retired = manager.retire(activated.handle);
    CHECK(retired.ok());
    CHECK(state_of(manager, activated.handle) == LifecycleState::Retired);
    CHECK(manager.resident_count() == 1);
    CHECK(!manager.find_last_known_good(nullptr));
}

// -----------------------------------------------------------------------------
// 2. In-flight lease pins the old generation; new requests use the new one
// -----------------------------------------------------------------------------
void test_in_flight_drain_pins_old_generation() {
    std::printf("[SECTION] in-flight drain / lease pinning\n");
    ModelLifecycleManager manager(base_config());
    const ModelHandle first = bring_up(manager, 1, "p1");

    const LifecycleResult in_flight = manager.acquire_lease(first);
    CHECK(in_flight.ok());
    CHECK(in_flight.lease.lease_id == 1);
    CHECK(leases_of(manager, first) == 1);

    const ModelHandle second = bring_up(manager, 2, "p2");
    CHECK(state_of(manager, first) == LifecycleState::Draining);
    CHECK(state_of(manager, second) == LifecycleState::Active);

    const LifecycleResult request = manager.acquire_request_lease();
    CHECK(request.ok());
    CHECK(request.handle.generation == second.generation);
    CHECK(request.handle != first);
    CHECK(manager.release_lease(request.lease).ok());

    const LifecycleResult blocked = manager.retire(first);
    CHECK(!blocked.ok());
    CHECK(blocked.reason == "RED:drain-incomplete");
    CHECK(state_of(manager, first) == LifecycleState::Draining);
    CHECK(leases_of(manager, first) == 1);

    CHECK(manager.release_lease(in_flight.lease).ok());
    CHECK(leases_of(manager, first) == 0);
    CHECK(manager.retire(first).ok());
    CHECK(state_of(manager, first) == LifecycleState::Retired);
}

// -----------------------------------------------------------------------------
// 3. require_quiesced defers activation until leases drain
// -----------------------------------------------------------------------------
void test_require_quiesced_defers_activation() {
    std::printf("[SECTION] require_quiesced activation gate\n");
    ModelLifecycleManager manager(base_config());
    const ModelHandle first = bring_up(manager, 1, "p1");
    const LifecycleResult lease = manager.acquire_lease(first);
    CHECK(lease.ok());

    const LifecycleResult staged = manager.stage_candidate(candidate(2, "p2"));
    CHECK(staged.ok());
    const LifecycleResult verified = manager.verify_candidate(staged.handle);
    CHECK(verified.ok());

    ActivationGate gate;
    gate.require_quiesced = true;
    const LifecycleResult deferred = manager.activate(verified.handle, gate);
    CHECK(!deferred.ok());
    CHECK(deferred.reason == "NODATA:drain-pending");
    CHECK(state_of(manager, first) == LifecycleState::Active);
    CHECK(state_of(manager, verified.handle) == LifecycleState::Verified);

    CHECK(manager.release_lease(lease.lease).ok());
    const LifecycleResult activated = manager.activate(verified.handle, gate);
    CHECK(activated.ok());
    CHECK(state_of(manager, first) == LifecycleState::Draining);
    CHECK(state_of(manager, verified.handle) == LifecycleState::Active);
}

// -----------------------------------------------------------------------------
// 4. Health/timeout failures keep the last generation serving; rollback
// -----------------------------------------------------------------------------
void test_failure_rollback_atomicity() {
    std::printf("[SECTION] health/timeout rollback atomicity\n");
    ModelLifecycleManager manager(base_config());
    const ModelHandle first = bring_up(manager, 1, "p1");

    const LifecycleResult staged2 = manager.stage_candidate(candidate(2, "p2"));
    CHECK(staged2.ok());
    const LifecycleResult verified2 = manager.verify_candidate(staged2.handle);
    CHECK(verified2.ok());

    ActivationGate unhealthy;
    unhealthy.health = HealthVerdict::Failed;
    const LifecycleResult health_fail = manager.activate(verified2.handle, unhealthy);
    CHECK(!health_fail.ok());
    CHECK(health_fail.reason == "RED:health-check-failed");
    CHECK(state_of(manager, first) == LifecycleState::Active);
    CHECK(state_of(manager, verified2.handle) == LifecycleState::Failed);
    ModelHandle active{};
    CHECK(manager.find_active(&active));
    CHECK(active == first);
    CHECK(!manager.find_last_known_good(nullptr));
    CHECK(manager.retire(verified2.handle).ok());

    const LifecycleResult staged3 = manager.stage_candidate(candidate(3, "p3"));
    CHECK(staged3.ok());
    const LifecycleResult verified3 = manager.verify_candidate(staged3.handle);
    CHECK(verified3.ok());
    ActivationGate timeout;
    timeout.timed_out = true;
    const LifecycleResult timeout_fail = manager.activate(verified3.handle, timeout);
    CHECK(!timeout_fail.ok());
    CHECK(timeout_fail.reason == "NODATA:activation-timeout");
    CHECK(state_of(manager, first) == LifecycleState::Active);
    CHECK(state_of(manager, verified3.handle) == LifecycleState::Failed);
    CHECK(manager.retire(verified3.handle).ok());

    const ModelHandle fourth = bring_up(manager, 4, "p4");
    CHECK(state_of(manager, first) == LifecycleState::Draining);
    CHECK(state_of(manager, fourth) == LifecycleState::Active);
    CHECK(manager.rollback().ok());
    CHECK(state_of(manager, fourth) == LifecycleState::RolledBack);
    CHECK(state_of(manager, first) == LifecycleState::Active);
    CHECK(!manager.find_last_known_good(nullptr));
    CHECK(manager.retire(fourth).ok());

    // Explicit drain followed by a failed activation restores the old model.
    const LifecycleResult drain = manager.begin_drain(first);
    CHECK(drain.ok());
    CHECK(state_of(manager, first) == LifecycleState::Draining);
    const LifecycleResult staged5 = manager.stage_candidate(candidate(5, "p5"));
    CHECK(staged5.ok());
    const LifecycleResult verified5 = manager.verify_candidate(staged5.handle);
    CHECK(verified5.ok());
    ActivationGate degraded;
    degraded.health = HealthVerdict::Degraded;
    const LifecycleResult degraded_fail = manager.activate(verified5.handle, degraded);
    CHECK(!degraded_fail.ok());
    CHECK(degraded_fail.reason == "RED:health-check-failed");
    CHECK(state_of(manager, first) == LifecycleState::Active);
    CHECK(state_of(manager, verified5.handle) == LifecycleState::Failed);
    CHECK(manager.retire(verified5.handle).ok());
}

// -----------------------------------------------------------------------------
// 5. Capacity / VRAM / license / rights / capability / tamper rejections
// -----------------------------------------------------------------------------
void test_staging_and_verification_rejections() {
    std::printf("[SECTION] capacity / VRAM / license / rights / tamper rejections\n");

    { // generation capacity
        LifecycleConfig cfg = base_config();
        cfg.max_resident_generations = 1;
        ModelLifecycleManager manager(cfg);
        CHECK(manager.stage_candidate(candidate(1, "p1")).ok());
        expect_code(manager.stage_candidate(candidate(2, "p2")), LifecycleCode::CapacityExceeded);
    }
    { // VRAM envelope
        LifecycleConfig cfg = base_config();
        cfg.resources.vram_capacity_bytes = 64 * kMiB;
        ModelLifecycleManager manager(cfg);
        const LifecycleResult staged = manager.stage_candidate(candidate(1, "p1"));
        CHECK(staged.ok()); // resource admission happens at verify
        expect_code(manager.verify_candidate(staged.handle), LifecycleCode::VramExceeded);
        CHECK(state_of(manager, staged.handle) == LifecycleState::Failed);
    }
    { // unknown memory is typed absence
        LifecycleConfig cfg = base_config();
        cfg.resources.known = false;
        ModelLifecycleManager manager(cfg);
        const LifecycleResult staged = manager.stage_candidate(candidate(1, "p1"));
        CHECK(staged.ok());
        expect_code(manager.verify_candidate(staged.handle), LifecycleCode::MemoryUnknown);
    }
    { // license allowlist
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.manifest.license = "gpl-3.0";
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        const LifecycleResult staged = manager.stage_candidate(spec);
        CHECK(staged.ok());
        expect_code(manager.verify_candidate(staged.handle), LifecycleCode::LicenseDenied);
    }
    { // unknown license
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.manifest.license.clear();
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        const LifecycleResult staged = manager.stage_candidate(spec);
        CHECK(staged.ok());
        expect_code(manager.verify_candidate(staged.handle), LifecycleCode::LicenseUnknown);
    }
    { // rights default-deny
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.manifest.rights = RightsLevel::UnknownQuarantine;
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        const LifecycleResult staged = manager.stage_candidate(spec);
        CHECK(staged.ok());
        expect_code(manager.verify_candidate(staged.handle), LifecycleCode::RightsQuarantined);

        spec.manifest.model_version = 2;
        spec.manifest.rights = RightsLevel::Denied;
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        const LifecycleResult staged2 = manager.stage_candidate(spec);
        CHECK(staged2.ok());
        expect_code(manager.verify_candidate(staged2.handle), LifecycleCode::RightsDenied);
    }
    { // manifest tamper (expected digest mismatch)
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.expected_manifest_sha256 = std::string(64, 'a');
        expect_code(manager.stage_candidate(spec), LifecycleCode::ManifestTamper);
    }
    { // malformed expected digest
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.expected_manifest_sha256 = "not-a-digest";
        expect_code(manager.stage_candidate(spec), LifecycleCode::InvalidArgument);
    }
    { // payload tamper detected at verify
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "good");
        spec.payload = bytes("evil");
        const LifecycleResult staged = manager.stage_candidate(spec);
        CHECK(staged.ok());
        expect_code(manager.verify_candidate(staged.handle), LifecycleCode::PayloadTamper);
        CHECK(state_of(manager, staged.handle) == LifecycleState::Failed);
    }
    { // capability incompatibility
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.manifest.context_tokens = 16384;
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        expect_code(manager.stage_candidate(spec), LifecycleCode::CapabilityIncompatible);

        spec = candidate(1, "p1");
        spec.manifest.kv_element_bits = 32;
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        expect_code(manager.stage_candidate(spec), LifecycleCode::CapabilityIncompatible);
    }
    { // loop requirement
        LifecycleConfig cfg = base_config();
        cfg.engine.loop_supported = false;
        ModelLifecycleManager manager(cfg);
        CandidateSpec spec = candidate(1, "p1");
        spec.manifest.loop_required = true;
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        expect_code(manager.stage_candidate(spec), LifecycleCode::CapabilityIncompatible);
    }
    { // capability unknown
        LifecycleConfig cfg = base_config();
        cfg.engine.known = false;
        ModelLifecycleManager manager(cfg);
        expect_code(manager.stage_candidate(candidate(1, "p1")), LifecycleCode::CapabilityUnknown);
    }
    { // provenance missing
        ModelLifecycleManager manager(base_config());
        CandidateSpec spec = candidate(1, "p1");
        spec.manifest.provenance_source.clear();
        spec.expected_manifest_sha256 = candidate_manifest_sha256(spec.manifest);
        expect_code(manager.stage_candidate(spec), LifecycleCode::ProvenanceMissing);
    }
    { // invalid config fails every operation closed
        LifecycleConfig cfg = base_config();
        cfg.max_resident_generations = 0;
        ModelLifecycleManager manager(cfg);
        CHECK(!manager.config_valid());
        expect_code(manager.stage_candidate(candidate(1, "p1")), LifecycleCode::InvalidConfig);
    }
}

// -----------------------------------------------------------------------------
// 6. Lease ordering determinism, double release, RAII guard
// -----------------------------------------------------------------------------
void test_lease_ordering_determinism() {
    std::printf("[SECTION] lease ordering determinism + RAII guard\n");
    auto run = [](ModelLifecycleManager & manager) {
        std::vector<uint64_t> ids;
        const ModelHandle handle = bring_up(manager, 1, "p1");
        std::vector<LeaseHandle> leases;
        for (int i = 0; i < 3; ++i) {
            const LifecycleResult result = manager.acquire_lease(handle);
            CHECK(result.ok());
            leases.push_back(result.lease);
            ids.push_back(result.lease.lease_id);
        }
        CHECK(leases_of(manager, handle) == 3);
        const size_t order[3] = {1, 0, 2}; // deterministic out-of-order release
        for (size_t index : order) {
            CHECK(manager.release_lease(leases[index]).ok());
        }
        CHECK(leases_of(manager, handle) == 0);
        const LifecycleResult duplicate = manager.release_lease(leases[1]);
        CHECK(!duplicate.ok());
        CHECK(duplicate.reason == "RED:invalid-lease");
        return ids;
    };

    ModelLifecycleManager a(base_config());
    ModelLifecycleManager b(base_config());
    const std::vector<uint64_t> ids_a = run(a);
    const std::vector<uint64_t> ids_b = run(b);
    CHECK(ids_a == ids_b);
    CHECK(ids_a.size() == 3 && ids_a[0] == 1 && ids_a[1] == 2 && ids_a[2] == 3);
    CHECK(a.event_log_json() == b.event_log_json());
    CHECK(a.event_log_sha256() == b.event_log_sha256());

    ModelLifecycleManager manager(base_config());
    const ModelHandle handle = bring_up(manager, 1, "p1");
    {
        const LifecycleResult lease = manager.acquire_lease(handle);
        CHECK(lease.ok());
        GenerationLease guard(manager, lease.lease);
        CHECK(guard.valid());
        CHECK(leases_of(manager, handle) == 1);
    }
    CHECK(leases_of(manager, handle) == 0);
}

// -----------------------------------------------------------------------------
// 7. Invalid transitions, stale handles and duplicate generations
// -----------------------------------------------------------------------------
void test_invalid_transitions_and_guards() {
    std::printf("[SECTION] invalid transitions / stale handles / duplicates\n");
    ModelLifecycleManager manager(base_config());
    const LifecycleResult staged = manager.stage_candidate(candidate(1, "p1"));
    CHECK(staged.ok());

    expect_code(manager.retire(staged.handle), LifecycleCode::InvalidTransition);
    expect_code(manager.begin_drain(staged.handle), LifecycleCode::InvalidTransition);
    expect_code(manager.activate(staged.handle), LifecycleCode::InvalidTransition);

    ModelHandle stale = staged.handle;
    stale.token += 1;
    CHECK(!manager.inspect(stale, nullptr));
    expect_code(manager.verify_candidate(stale), LifecycleCode::StaleHandle);

    expect_code(manager.release_lease(LeaseHandle{999, staged.handle.generation}),
                LifecycleCode::InvalidLease);
    expect_code(manager.stage_candidate(candidate(1, "p1")), LifecycleCode::DuplicateGeneration);

    CHECK(manager.verify_candidate(staged.handle).ok());
    expect_code(manager.verify_candidate(staged.handle), LifecycleCode::InvalidTransition);
    CHECK(manager.activate(staged.handle).ok());
    expect_code(manager.activate(staged.handle), LifecycleCode::InvalidTransition);

    const LifecycleResult lease = manager.acquire_lease(staged.handle);
    CHECK(lease.ok());
    CHECK(manager.begin_drain(staged.handle).ok());
    expect_code(manager.acquire_request_lease(), LifecycleCode::NotActive);
    CHECK(manager.release_lease(lease.lease).ok());
    CHECK(manager.retire(staged.handle).ok());
    expect_code(manager.retire(staged.handle), LifecycleCode::InvalidTransition);

    ModelLifecycleManager fresh(base_config());
    expect_code(fresh.rollback(), LifecycleCode::NoLastKnownGood);
}

// -----------------------------------------------------------------------------
// 8. Receipt / event-log determinism, tamper detection, bounded log
// -----------------------------------------------------------------------------
void test_receipts_tamper_and_determinism() {
    std::printf("[SECTION] receipts / tamper / determinism\n");
    auto run = [](ModelLifecycleManager & manager) {
        const ModelHandle first = bring_up(manager, 1, "p1");
        const LifecycleResult lease = manager.acquire_lease(first);
        CHECK(lease.ok());
        const ModelHandle second = bring_up(manager, 2, "p2");
        CHECK(manager.release_lease(lease.lease).ok());
        CHECK(manager.rollback().ok());
        CHECK(manager.retire(second).ok());
    };

    ModelLifecycleManager a(base_config());
    ModelLifecycleManager b(base_config());
    run(a);
    run(b);

    CHECK(a.event_log_json() == b.event_log_json());
    CHECK(a.event_log_sha256() == b.event_log_sha256());
    CHECK(a.receipts().size() == b.receipts().size());
    CHECK(!a.receipts().empty());
    for (size_t i = 0; i < a.receipts().size() && i < b.receipts().size(); ++i) {
        CHECK(a.receipts()[i].canonical_json == b.receipts()[i].canonical_json);
        CHECK(a.receipts()[i].digest == b.receipts()[i].digest);
        CHECK(verify_lifecycle_receipt(a.receipts()[i]));
    }

    LifecycleReceipt tampered = a.receipts().back();
    tampered.operation += "-x";
    CHECK(!verify_lifecycle_receipt(tampered));

    tampered = a.receipts().back();
    tampered.digest[0] = tampered.digest[0] == 'a' ? 'b' : 'a';
    CHECK(!verify_lifecycle_receipt(tampered));

    tampered = a.receipts().back();
    tampered.canonical_json += " ";
    CHECK(!verify_lifecycle_receipt(tampered));

    const std::string log = a.event_log_json();
    CHECK(sha256_hex(log) == a.event_log_sha256());
    std::string modified = log;
    modified[0] = modified[0] == '{' ? '[' : '{';
    CHECK(sha256_hex(modified) != a.event_log_sha256());

    LifecycleConfig cfg = base_config();
    cfg.max_event_log_entries = 3;
    ModelLifecycleManager bounded(cfg);
    (void)bring_up(bounded, 1, "p1"); // stage + verify + activate = 3 events
    CHECK(bounded.events().size() == 3);
    CHECK(bounded.dropped_events() == 0);
    const LifecycleResult extra = bounded.acquire_request_lease();
    CHECK(extra.ok());
    CHECK(bounded.events().size() == 3);
    CHECK(bounded.dropped_events() == 1);
    CHECK(bounded.event_log_json().find("\"dropped_events\":1") != std::string::npos);
    CHECK(bounded.release_lease(extra.lease).ok());
}

} // namespace

int main() {
    test_sha_and_manifest_digest();
    test_stage_verify_activate_flow();
    test_in_flight_drain_pins_old_generation();
    test_require_quiesced_defers_activation();
    test_failure_rollback_atomicity();
    test_staging_and_verification_rejections();
    test_lease_ordering_determinism();
    test_invalid_transitions_and_guards();
    test_receipts_tamper_and_determinism();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
