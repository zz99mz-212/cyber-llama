// Standalone C++17 unit test for the deterministic hybrid recurrent state
// manager (include/cyber_llama/hybrid_state.hpp, src/cyber/hybrid_state.cpp).
//
// Covers: typed slots and guards, P=1 exact parity, shadow/final-pass-only
// commit, wrong/duplicate hook rejection, fork/COW and snapshot/restore hash
// identity, cross-session leak prevention, byte budget/capacity/overflow
// refusals, non-finite rejection, determinism, and a matched naive
// commit-every-pass negative control.
//
// Zero external test framework dependencies; links only hybrid_state.cpp.

#include "cyber_llama/hybrid_state.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama::hybrid_state;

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

Shape sh(std::initializer_list<int64_t> dims) {
    Shape s;
    s.dims.assign(dims.begin(), dims.end());
    return s;
}

std::vector<uint8_t> bytes_of(const std::vector<float> & values) {
    std::vector<uint8_t> out(values.size() * sizeof(float));
    if (!values.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

TensorView f32_view(const Shape & shape, const std::vector<float> & values) {
    TensorView view;
    view.dtype = DType::F32;
    view.shape = shape;
    view.data = values.data();
    view.bytes = static_cast<uint64_t>(values.size() * sizeof(float));
    return view;
}

TensorView raw_view(DType dtype, const Shape & shape, const void * data, uint64_t bytes) {
    TensorView view;
    view.dtype = dtype;
    view.shape = shape;
    view.data = data;
    view.bytes = bytes;
    return view;
}

bool read_f32(const HybridStateManager & manager, const SessionAccess & access,
              const SlotKey & key, std::vector<float> & out) {
    std::vector<uint8_t> raw;
    if (manager.read_committed(access, key, raw) != StateCode::Ok) {
        return false;
    }
    if (raw.size() % sizeof(float) != 0) {
        return false;
    }
    out.resize(raw.size() / sizeof(float));
    if (!raw.empty()) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    return true;
}

// Reference ShortConv rolling shift:
//   out[0] = tok[0], out[i] = state[i-1]
void shift_ref(const std::vector<float> & state, const std::vector<float> & tok,
               std::vector<float> & out) {
    out.assign(state.size(), 0.0f);
    out[0] = tok[0];
    for (std::size_t i = 1; i < state.size(); ++i) {
        out[i] = state[i - 1];
    }
}

// ---------------------------------------------------------------------------
// Shape / dtype / typed reasons
// ---------------------------------------------------------------------------

void test_shape_dtype_reasons() {
    std::printf("[SECTION] shape/dtype/typed reasons\n");

    Shape empty;
    CHECK(!empty.valid());
    CHECK(!sh({0}).valid());
    CHECK(!sh({-3}).valid());

    const Shape s23 = sh({2, 3});
    CHECK(s23.valid());
    CHECK(s23.element_count() == 6);
    uint64_t bytes = 0;
    CHECK(s23.byte_size(DType::F32, bytes));
    CHECK(bytes == 24);
    CHECK(s23.byte_size(DType::F16, bytes));
    CHECK(bytes == 12);
    CHECK(s23.canonical() == "[2,3]");

    // Extent product overflow and byte-count overflow are both refused.
    const Shape count_overflow = sh({int64_t(1) << 62, 8});
    CHECK(!count_overflow.valid());
    CHECK(count_overflow.element_count() == 0);
    CHECK(!count_overflow.byte_size(DType::F32, bytes));

    const Shape byte_overflow = sh({int64_t(1) << 62});
    CHECK(byte_overflow.valid()); // 2^62 elements fit uint64 ...
    CHECK(!byte_overflow.byte_size(DType::F32, bytes)); // ... but 2^64 bytes do not

    CHECK(dtype_element_size(DType::F32) == 4);
    CHECK(dtype_element_size(DType::F16) == 2);
    CHECK(dtype_element_size(DType::BF16) == 2);
    CHECK(dtype_element_size(static_cast<DType>(99)) == 0);
    CHECK(!dtype_valid(static_cast<DType>(99)));
    CHECK(std::string(dtype_name(DType::BF16)) == "bf16");

    CHECK(std::string(slot_kind_name(SlotKind::Ssm)) == "ssm");
    CHECK(std::string(slot_kind_name(SlotKind::KvAttention)) == "kv");
    CHECK(!slot_kind_valid(static_cast<SlotKind>(-1)));

    // Every code has an explicit OK / NODATA / RED reason, never a bare claim.
    CHECK(std::string(state_code_reason(StateCode::Ok)) == "OK");
    const StateCode all[] = {
        StateCode::InvalidArgument, StateCode::NotFound, StateCode::ShapeMismatch,
        StateCode::DtypeMismatch,   StateCode::NonFinite, StateCode::CapacityExceeded,
        StateCode::BudgetExceeded, StateCode::ForbiddenCommit,
        StateCode::AlreadyCommitted, StateCode::Tamper, StateCode::Leaked,
        StateCode::Conflict,
    };
    for (const StateCode code : all) {
        const std::string reason = state_code_reason(code);
        CHECK(reason.rfind("NODATA:", 0) == 0 || reason.rfind("RED:", 0) == 0);
    }
    CHECK(std::string(state_code_reason(StateCode::NonFinite)) == "RED:non-finite");
    CHECK(std::string(state_code_reason(StateCode::ForbiddenCommit)) ==
          "RED:forbidden-commit");
    CHECK(std::string(state_code_reason(StateCode::Tamper)) == "RED:tamper");
    CHECK(std::string(state_code_reason(StateCode::Leaked)) == "RED:cross-session-leak");
    CHECK(std::string(state_code_reason(StateCode::NotFound)) == "NODATA:not-found");

    // Hooks: only the last pass AND last stage is final.
    CHECK((CommitHook{0, 1, 0, 1}.is_final()));
    CHECK((!CommitHook{0, 3, 0, 1}.is_final()));
    CHECK((!CommitHook{2, 3, 0, 2}.is_final()));
    CHECK((CommitHook{2, 3, 1, 2}.is_final()));
    CHECK((!CommitHook{3, 3, 0, 1}.well_formed()));
    CHECK((!CommitHook{0, 0, 0, 1}.well_formed()));

    // SHA-256 is the canonical digest primitive.
    CHECK(HybridStateManager::sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(HybridStateManager::sha256_hex("", 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

// ---------------------------------------------------------------------------
// Sessions, capacity, byte budget, overflow guards
// ---------------------------------------------------------------------------

void test_open_capacity_budget() {
    std::printf("[SECTION] sessions/capacity/budget/overflow\n");

    {
        HybridStateConfig cfg;
        cfg.budget_bytes = 1024;
        cfg.max_slots = 2;
        HybridStateManager m(cfg);
        CHECK(m.open_session(7, 0xA1) == StateCode::Ok);
        CHECK(m.open_session(7, 0xA1) == StateCode::Ok); // idempotent
        CHECK(m.open_session(8, 0xA1) == StateCode::Leaked); // token reuse
        CHECK(m.open_session(9, 0) == StateCode::InvalidArgument);
        CHECK(m.session_count() == 1);

        const SessionAccess a{7, 0xA1};
        const SlotKey k0{0, 0, SlotKind::Conv};
        const SlotKey k1{0, 1, SlotKind::Ssm};
        const SlotKey k2{0, 2, SlotKind::KvAttention};
        CHECK(m.open_slot(a, k0, DType::F32, sh({4, 4})) == StateCode::Ok);
        CHECK(m.open_slot(a, k0, DType::F32, sh({4, 4})) == StateCode::Conflict);
        CHECK(m.open_slot(a, k1, DType::F32, sh({4, 4})) == StateCode::Ok);
        CHECK(m.open_slot(a, k2, DType::F32, sh({4, 4})) == StateCode::CapacityExceeded);
        CHECK(m.slot_count() == 2);

        // Identity guards: unknown session, wrong token, zero token.
        CHECK(m.open_slot(SessionAccess{11, 0xA1}, k2, DType::F32, sh({1})) ==
              StateCode::NotFound);
        CHECK(m.open_slot(SessionAccess{7, 0xBAD}, k2, DType::F32, sh({1})) ==
              StateCode::Leaked);
        CHECK(m.open_slot(SessionAccess{7, 0}, k2, DType::F32, sh({1})) ==
              StateCode::InvalidArgument);

        // Invalid shape/dtype never creates a slot.
        CHECK(m.open_slot(a, k2, DType::F32, sh({0})) == StateCode::InvalidArgument);
        CHECK(m.open_slot(a, k2, static_cast<DType>(42), sh({1})) ==
              StateCode::InvalidArgument);
        CHECK(m.slot_count() == 2);
    }

    {
        HybridStateConfig cfg;
        cfg.budget_bytes = 40;
        cfg.max_slots = 8;
        HybridStateManager m(cfg);
        const SessionAccess a{1, 0x11};
        CHECK(m.open_session(1, 0x11) == StateCode::Ok);
        const SlotKey k{0, 0, SlotKind::Conv};
        CHECK(m.open_slot(a, k, DType::F32, sh({8})) == StateCode::Ok); // 32 bytes
        CHECK(m.unique_bytes() == 32);
        CHECK(m.open_slot(a, SlotKey{0, 1, SlotKind::Ssm}, DType::F32, sh({4})) ==
              StateCode::BudgetExceeded); // 32 + 16 > 40
        CHECK(m.slot_count() == 1);

        // A shadow that would exceed the budget is refused before any write.
        const std::string before = m.slot_digest(a, k);
        const std::vector<float> tok(8, 1.0f);
        CHECK(m.stage(a, k, CommitHook{0, 1, 0, 1}, f32_view(sh({8}), tok)) ==
              StateCode::BudgetExceeded);
        SlotView view;
        CHECK(m.slot_view(a, k, view));
        CHECK(!view.has_pending);
        CHECK(m.slot_digest(a, k) == before);

        // Shape byte overflow is typed NODATA, not a wrap-around allocation.
        CHECK(m.open_slot(a, SlotKey{0, 2, SlotKind::KvAttention}, DType::F32,
                          sh({int64_t(1) << 62})) == StateCode::InvalidArgument);
    }

    {
        // Exact byte boundary is admitted; one extra element is refused.
        HybridStateConfig cfg;
        cfg.budget_bytes = 32;
        cfg.max_slots = 8;
        HybridStateManager m(cfg);
        const SessionAccess a{2, 0x22};
        CHECK(m.open_session(2, 0x22) == StateCode::Ok);
        CHECK(m.open_slot(a, SlotKey{0, 0, SlotKind::Conv}, DType::F32, sh({8})) ==
              StateCode::Ok);
        CHECK(m.unique_bytes() == 32);
        CHECK(m.open_slot(a, SlotKey{0, 1, SlotKind::Conv}, DType::F32, sh({1})) ==
              StateCode::BudgetExceeded);
    }
}

// ---------------------------------------------------------------------------
// P=1 exact parity
// ---------------------------------------------------------------------------

void test_p1_parity() {
    std::printf("[SECTION] P=1 exact parity\n");

    HybridStateManager m;
    const SessionAccess a{3, 0x33};
    CHECK(m.open_session(3, 0x33) == StateCode::Ok);

    const SlotKey kc{0, 0, SlotKind::Conv};
    CHECK(m.open_slot(a, kc, DType::F32, sh({4})) == StateCode::Ok);
    const std::vector<float> zero(4, 0.0f);
    const std::vector<float> tok{10.0f, 20.0f, 30.0f, 40.0f};
    std::vector<float> expected;
    shift_ref(zero, tok, expected);

    const CommitHook p1{0, 1, 0, 1};
    CHECK(m.stage(a, kc, p1, f32_view(sh({4}), expected)) == StateCode::Ok);

    // Shadow read is visible, committed read is still the initial state.
    std::vector<uint8_t> pending;
    CHECK(m.read_pending(a, kc, pending) == StateCode::Ok);
    CHECK(pending == bytes_of(expected));
    std::vector<float> committed;
    CHECK(read_f32(m, a, kc, committed));
    CHECK(committed == zero);

    CHECK(m.commit(a, kc, p1) == StateCode::Ok);
    CHECK(read_f32(m, a, kc, committed));
    CHECK(committed == expected); // bit-exact reference parity
    CHECK(m.commit(a, kc, p1) == StateCode::AlreadyCommitted);

    // KV attention state, F16 storage: raw payload parity.
    const SlotKey kkv{0, 1, SlotKind::KvAttention};
    CHECK(m.open_slot(a, kkv, DType::F16, sh({2})) == StateCode::Ok);
    const uint16_t half_values[2] = {0x3c00u, 0x4000u}; // 1.0, 2.0
    CHECK(m.stage(a, kkv, p1, raw_view(DType::F16, sh({2}), half_values, 4)) ==
          StateCode::Ok);
    CHECK(m.commit(a, kkv, p1) == StateCode::Ok);
    std::vector<uint8_t> raw;
    CHECK(m.read_committed(a, kkv, raw) == StateCode::Ok);
    CHECK(raw.size() == 4);
    CHECK(std::memcmp(raw.data(), half_values, 4) == 0);

    // SSM recurrent tensor, BF16 storage: raw payload parity.
    const SlotKey kssm{0, 2, SlotKind::Ssm};
    CHECK(m.open_slot(a, kssm, DType::BF16, sh({1})) == StateCode::Ok);
    const uint16_t bf_value = 0x3f80u; // 1.0
    CHECK(m.stage(a, kssm, p1, raw_view(DType::BF16, sh({1}), &bf_value, 2)) ==
          StateCode::Ok);
    CHECK(m.commit(a, kssm, p1) == StateCode::Ok);
    CHECK(m.read_committed(a, kssm, raw) == StateCode::Ok);
    CHECK(raw.size() == 2 && raw[0] == 0x80 && raw[1] == 0x3f);
}

// ---------------------------------------------------------------------------
// Shadow reads and final-pass-only commit
// ---------------------------------------------------------------------------

void test_shadow_final_pass_only() {
    std::printf("[SECTION] shadow/final-pass-only commit\n");

    HybridStateManager m;
    const SessionAccess a{4, 0x44};
    CHECK(m.open_session(4, 0x44) == StateCode::Ok);
    const SlotKey k{0, 0, SlotKind::Conv};
    CHECK(m.open_slot(a, k, DType::F32, sh({4})) == StateCode::Ok);

    const std::string d0 = m.slot_digest(a, k);
    CHECK(!d0.empty());

    const CommitHook h0{0, 3, 0, 1};
    const CommitHook h1{1, 3, 0, 1};
    const CommitHook h2{2, 3, 0, 1};
    const std::vector<float> t0{1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> t1{2.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> t2{3.0f, 0.0f, 0.0f, 0.0f};

    // Intermediate passes stage a shadow; committed digest never changes.
    CHECK(m.stage(a, k, h0, f32_view(sh({4}), t0)) == StateCode::Ok);
    CHECK(m.slot_digest(a, k) == d0);
    CHECK(m.commit(a, k, h0) == StateCode::ForbiddenCommit);
    CHECK(m.slot_digest(a, k) == d0);

    CHECK(m.stage(a, k, h1, f32_view(sh({4}), t1)) == StateCode::Ok);
    CHECK(m.slot_digest(a, k) == d0);
    CHECK(m.commit(a, k, h1) == StateCode::ForbiddenCommit);
    CHECK(m.slot_digest(a, k) == d0);
    // A final hook with matching pass/stage indices but different pass totals
    // is a different hook: it must not commit the pass-1-of-3 shadow.
    CHECK(m.commit(a, k, CommitHook{1, 2, 0, 1}) == StateCode::ForbiddenCommit);
    CHECK(m.slot_digest(a, k) == d0);

    // Final pass is staged but not yet committed.
    CHECK(m.stage(a, k, h2, f32_view(sh({4}), t2)) == StateCode::Ok);
    SlotView view;
    CHECK(m.slot_view(a, k, view));
    CHECK(view.has_pending);
    CHECK(view.pending_pass == 2);
    CHECK(view.pending_stage == 0);
    CHECK(view.generation == 0);
    CHECK(m.slot_digest(a, k) == d0);

    // Wrong hook (staged pass 2, asked to commit pass 1) is refused.
    CHECK(m.commit(a, k, h1) == StateCode::ForbiddenCommit);
    CHECK(m.slot_digest(a, k) == d0);

    // Final commit happens exactly once.
    CHECK(m.commit(a, k, h2) == StateCode::Ok);
    CHECK(m.slot_view(a, k, view));
    CHECK(view.generation == 1);
    CHECK(!view.has_pending);
    const std::string d1 = m.slot_digest(a, k);
    CHECK(d1 != d0);
    CHECK(m.commit(a, k, h2) == StateCode::AlreadyCommitted);
    CHECK(m.slot_digest(a, k) == d1);

    // Re-staging the final hook and asking for an older hook is refused.
    CHECK(m.stage(a, k, h2, f32_view(sh({4}), t2)) == StateCode::Ok);
    CHECK(m.commit(a, k, h1) == StateCode::ForbiddenCommit);
    // A stale shadow may not overwrite a newer one.
    CHECK(m.stage(a, k, h1, f32_view(sh({4}), t1)) == StateCode::ForbiddenCommit);
    CHECK(m.slot_digest(a, k) == d1);

    // Final payload is the last pass only.
    std::vector<float> committed;
    CHECK(read_f32(m, a, k, committed));
    CHECK(committed == t2);
}

// ---------------------------------------------------------------------------
// Matched naive negative control: commit every pass diverges
// ---------------------------------------------------------------------------

void test_naive_control_diverges() {
    std::printf("[SECTION] naive commit-every-pass negative control\n");

    const std::vector<float> initial(4, 0.0f);
    const std::vector<float> passes[3] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {2.0f, 0.0f, 0.0f, 0.0f},
        {3.0f, 0.0f, 0.0f, 0.0f},
    };

    // Gated reference: every pass reads the initial state; only the last pass
    // is committed.
    std::vector<float> final_only;
    shift_ref(initial, passes[2], final_only);

    // Naive reference: each pass commits in place, so pass 2 reads pass 1's
    // committed output. This is the matched control the gate must diverge from.
    std::vector<float> naive = initial;
    for (const auto & tok : passes) {
        std::vector<float> next;
        shift_ref(naive, tok, next);
        naive = next;
    }
    CHECK(naive != final_only);
    CHECK(naive[1] == passes[1][0]); // 2.0: leaked intermediate state
    CHECK(final_only[1] == initial[0]); // 0.0: initial state preserved

    // The manager agrees with the gated reference, not the naive control.
    HybridStateManager m;
    const SessionAccess a{5, 0x55};
    CHECK(m.open_session(5, 0x55) == StateCode::Ok);
    const SlotKey k{0, 0, SlotKind::Conv};
    CHECK(m.open_slot(a, k, DType::F32, sh({4})) == StateCode::Ok);
    for (int p = 0; p < 2; ++p) {
        CHECK(m.stage(a, k, CommitHook{static_cast<uint32_t>(p), 3, 0, 1},
                      f32_view(sh({4}), passes[p])) == StateCode::Ok);
    }
    CHECK(m.stage(a, k, CommitHook{2, 3, 0, 1}, f32_view(sh({4}), passes[2])) ==
          StateCode::Ok);
    CHECK(m.commit(a, k, CommitHook{2, 3, 0, 1}) == StateCode::Ok);
    std::vector<float> committed;
    CHECK(read_f32(m, a, k, committed));
    CHECK(committed == final_only);
    CHECK(committed != naive);
}

// ---------------------------------------------------------------------------
// Fork / copy-on-write / leak prevention
// ---------------------------------------------------------------------------

void test_fork_cow_isolation() {
    std::printf("[SECTION] fork/COW/isolation\n");

    HybridStateManager m;
    const SessionAccess parent{10, 0x10};
    const uint32_t child_id = 11;
    const uint64_t child_token = 0x11;
    const SessionAccess child{child_id, child_token};
    CHECK(m.open_session(parent.session, parent.token) == StateCode::Ok);

    const SlotKey k{0, 0, SlotKind::Conv};
    CHECK(m.open_slot(parent, k, DType::F32, sh({4})) == StateCode::Ok);
    const CommitHook p1{0, 1, 0, 1};
    const std::vector<float> initial{1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(m.stage(parent, k, p1, f32_view(sh({4}), initial)) == StateCode::Ok);
    CHECK(m.commit(parent, k, p1) == StateCode::Ok);

    const std::string parent_slot = m.slot_digest(parent, k);
    const std::string parent_session = m.session_digest(parent);
    const uint64_t unique_before = m.unique_bytes();
    const uint64_t referenced_before = m.referenced_bytes();
    CHECK(unique_before == 16);
    CHECK(referenced_before == 16);

    const ForkReceipt fork = m.fork_session(parent, child_id, child_token);
    CHECK(fork.code == StateCode::Ok);
    CHECK(fork.shared_slots == 1);
    CHECK(fork.shared_bytes == 16);
    CHECK(fork.parent_digest == parent_session);
    CHECK(fork.parent_payload_digest == fork.child_payload_digest);

    // Metadata-only fork: no new unique bytes, references double.
    CHECK(m.unique_bytes() == unique_before);
    CHECK(m.referenced_bytes() == referenced_before + 16);
    CHECK(m.slot_digest(child, k) == parent_slot);
    CHECK(m.session_payload_digest(child) == m.session_payload_digest(parent));
    CHECK(m.session_digest(parent) == parent_session);

    SlotView view;
    CHECK(m.slot_view(parent, k, view));
    CHECK(view.shared);
    CHECK(m.slot_view(child, k, view));
    CHECK(view.shared);

    // Duplicate child and token reuse are refused.
    CHECK(m.fork_session(parent, child_id, 0x22).code == StateCode::Conflict);
    CHECK(m.fork_session(parent, 13, child_token).code == StateCode::Leaked);

    // Wrong ownership token is a typed leak, not a silent miss.
    CHECK(m.stage(SessionAccess{child_id, parent.token}, k, p1,
                  f32_view(sh({4}), initial)) == StateCode::Leaked);
    CHECK(m.verify_isolation(parent) == StateCode::Ok);
    CHECK(m.verify_isolation(child) == StateCode::Ok);

    // Child commit diverges without touching the parent.
    const std::vector<float> child_values{9.0f, 9.0f, 9.0f, 9.0f};
    CHECK(m.stage(child, k, p1, f32_view(sh({4}), child_values)) == StateCode::Ok);
    CHECK(m.commit(child, k, p1) == StateCode::Ok);
    CHECK(m.slot_digest(parent, k) == parent_slot);
    CHECK(m.slot_digest(child, k) != parent_slot);
    CHECK(m.verify_integrity(parent) == StateCode::Ok);
    CHECK(m.verify_integrity(child) == StateCode::Ok);

    // Tamper seam is copy-on-write: a second forked child corrupts its own
    // clone only; the parent stays hash-identical and verifiable.
    const ForkReceipt fork2 = m.fork_session(parent, 14, 0x14);
    CHECK(fork2.code == StateCode::Ok);
    const SessionAccess child2{14, 0x14};
    CHECK(m.slot_view(child2, k, view));
    CHECK(view.shared);
    CHECK(m.mutate_committed_for_test(child2, k, 0, 0x01));
    CHECK(m.verify_integrity(child2) == StateCode::Tamper);
    CHECK(m.verify_integrity(parent) == StateCode::Ok);
    CHECK(m.slot_digest(parent, k) == parent_slot);
    CHECK(m.verify_isolation(parent) == StateCode::Ok);
    CHECK(m.clear_slot(child2, k) == StateCode::Ok);
    CHECK(m.verify_integrity(child2) == StateCode::Ok);

    // Hop isolation: same layer, different hop, independent slots.
    const SlotKey hop0{0, 1, SlotKind::Ssm};
    const SlotKey hop1{1, 1, SlotKind::Ssm};
    CHECK(m.open_slot(parent, hop0, DType::F32, sh({2})) == StateCode::Ok);
    CHECK(m.open_slot(parent, hop1, DType::F32, sh({2})) == StateCode::Ok);
    const std::string hop1_before = m.slot_digest(parent, hop1);
    const std::vector<float> hop_values{5.0f, 6.0f};
    CHECK(m.stage(parent, hop0, p1, f32_view(sh({2}), hop_values)) == StateCode::Ok);
    CHECK(m.slot_digest(parent, hop1) == hop1_before);
    CHECK(m.commit(parent, hop0, p1) == StateCode::Ok);
    CHECK(m.slot_digest(parent, hop0) != hop1_before);
    CHECK(m.slot_digest(parent, hop1) == hop1_before);
    CHECK(m.verify_isolation(parent) == StateCode::Ok);
}

// ---------------------------------------------------------------------------
// Snapshot / restore identity
// ---------------------------------------------------------------------------

void test_snapshot_restore_identity() {
    std::printf("[SECTION] snapshot/restore identity\n");

    HybridStateManager m;
    const SessionAccess a{20, 0x20};
    const SessionAccess b{21, 0x21};
    CHECK(m.open_session(a.session, a.token) == StateCode::Ok);
    CHECK(m.open_session(b.session, b.token) == StateCode::Ok);

    const SlotKey k{0, 0, SlotKind::Ssm};
    CHECK(m.open_slot(a, k, DType::F32, sh({4})) == StateCode::Ok);
    const CommitHook p1{0, 1, 0, 1};
    const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(m.stage(a, k, p1, f32_view(sh({4}), values)) == StateCode::Ok);
    CHECK(m.commit(a, k, p1) == StateCode::Ok);

    const std::string digest_before = m.session_digest(a);
    const uint64_t unique_before = m.unique_bytes();
    CHECK(unique_before == 16);

    uint64_t snapshot = 0;
    CHECK(m.snapshot_session(a, snapshot) == StateCode::Ok);
    CHECK(snapshot == 1);
    CHECK(m.unique_bytes() == unique_before); // metadata only

    // Diverge with a second final hook (pass 1 of 2).
    const CommitHook h2{1, 2, 0, 1};
    const std::vector<float> changed{7.0f, 8.0f, 9.0f, 10.0f};
    CHECK(m.stage(a, k, h2, f32_view(sh({4}), changed)) == StateCode::Ok);
    CHECK(m.commit(a, k, h2) == StateCode::Ok);
    CHECK(m.session_digest(a) != digest_before);
    // Snapshot still pins the old buffer: old + new are both live.
    CHECK(m.unique_bytes() == unique_before + 16);

    CHECK(m.restore_session(a, snapshot) == StateCode::Ok);
    CHECK(m.session_digest(a) == digest_before); // hash identity restored
    CHECK(m.unique_bytes() == unique_before);    // diverged buffer released
    SlotView view;
    CHECK(m.slot_view(a, k, view));
    CHECK(!view.has_pending);
    CHECK(m.verify_integrity(a) == StateCode::Ok);

    // Cross-session restore and unknown snapshot are refused.
    CHECK(m.restore_session(b, snapshot) == StateCode::Leaked);
    CHECK(m.restore_session(a, 999) == StateCode::NotFound);
    CHECK(m.release_snapshot(b, snapshot) == StateCode::Leaked);
    CHECK(m.release_snapshot(a, snapshot) == StateCode::Ok);
    CHECK(m.restore_session(a, snapshot) == StateCode::NotFound);

    // A snapshot of an empty session restores to the empty state.
    uint64_t empty_snapshot = 0;
    CHECK(m.snapshot_session(b, empty_snapshot) == StateCode::Ok);
    const std::string empty_digest = m.session_digest(b);
    CHECK(m.restore_session(b, empty_snapshot) == StateCode::Ok);
    CHECK(m.session_digest(b) == empty_digest);
    CHECK(m.release_snapshot(b, empty_snapshot) == StateCode::Ok);
}

// ---------------------------------------------------------------------------
// Budget refusal, reset/clear, snapshot accounting
// ---------------------------------------------------------------------------

void test_budget_reset_clear() {
    std::printf("[SECTION] budget refusal/reset/clear\n");

    HybridStateConfig cfg;
    cfg.budget_bytes = 64;
    cfg.max_slots = 8;
    HybridStateManager m(cfg);
    const SessionAccess a{30, 0x30};
    CHECK(m.open_session(a.session, a.token) == StateCode::Ok);

    const SlotKey k0{0, 0, SlotKind::Conv};
    const SlotKey k1{0, 1, SlotKind::Ssm};
    CHECK(m.open_slot(a, k0, DType::F32, sh({8})) == StateCode::Ok); // 32
    CHECK(m.open_slot(a, k1, DType::F32, sh({8})) == StateCode::Ok); // 32
    CHECK(m.unique_bytes() == 64);

    const CommitHook p1{0, 1, 0, 1};
    const std::vector<float> tok(8, 1.0f);
    const std::string before = m.slot_digest(a, k1);
    CHECK(m.stage(a, k1, p1, f32_view(sh({8}), tok)) == StateCode::BudgetExceeded);
    SlotView view;
    CHECK(m.slot_view(a, k1, view));
    CHECK(!view.has_pending);
    CHECK(m.slot_digest(a, k1) == before);

    // Clear zeroes in place (unique buffer), so the budget is unchanged.
    CHECK(m.clear_slot(a, k1) == StateCode::Ok);
    CHECK(m.unique_bytes() == 64);
    CHECK(m.stage(a, k1, p1, f32_view(sh({8}), tok)) == StateCode::BudgetExceeded);

    // Reset drops slots AND snapshots: the budget is actually reclaimed.
    uint64_t snapshot = 0;
    CHECK(m.snapshot_session(a, snapshot) == StateCode::Ok);
    CHECK(m.reset_session(a) == StateCode::Ok);
    CHECK(m.unique_bytes() == 0);
    CHECK(m.slot_count() == 0);
    CHECK(m.open_slot(a, k0, DType::F32, sh({8})) == StateCode::Ok);
    CHECK(m.unique_bytes() == 32);

    // Close removes the session and its state.
    CHECK(m.close_session(a) == StateCode::Ok);
    CHECK(!m.has_session(a.session));
    CHECK(m.unique_bytes() == 0);
    CHECK(m.close_session(a) == StateCode::NotFound);
}

// ---------------------------------------------------------------------------
// Non-finite / dtype / shape guards
// ---------------------------------------------------------------------------

void test_typed_guards() {
    std::printf("[SECTION] nonfinite/dtype/shape guards\n");

    HybridStateManager m;
    const SessionAccess a{40, 0x40};
    CHECK(m.open_session(a.session, a.token) == StateCode::Ok);
    const SlotKey kf{0, 0, SlotKind::Conv};
    CHECK(m.open_slot(a, kf, DType::F32, sh({4})) == StateCode::Ok);
    const CommitHook p1{0, 1, 0, 1};
    const std::string before = m.slot_digest(a, kf);

    const float nan_values[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f, 4.0f};
    CHECK(m.stage(a, kf, p1, raw_view(DType::F32, sh({4}), nan_values, 16)) ==
          StateCode::NonFinite);
    const float inf_values[4] = {1.0f, 2.0f, 3.0f, std::numeric_limits<float>::infinity()};
    CHECK(m.stage(a, kf, p1, raw_view(DType::F32, sh({4}), inf_values, 16)) ==
          StateCode::NonFinite);
    SlotView view;
    CHECK(m.slot_view(a, kf, view));
    CHECK(!view.has_pending);
    CHECK(m.slot_digest(a, kf) == before);

    // Dtype / shape / byte / null guards, all before any write.
    const uint16_t half_values[4] = {0x3c00u, 0x4000u, 0x4200u, 0x4400u};
    CHECK(m.stage(a, kf, p1, raw_view(DType::F16, sh({4}), half_values, 8)) ==
          StateCode::DtypeMismatch);
    const std::vector<float> four{1.0f, 2.0f, 3.0f, 4.0f};
    CHECK(m.stage(a, kf, p1, f32_view(sh({2, 2}), four)) == StateCode::ShapeMismatch);
    TensorView short_view = f32_view(sh({4}), four);
    short_view.bytes = 8;
    CHECK(m.stage(a, kf, p1, short_view) == StateCode::ShapeMismatch);
    TensorView null_view = f32_view(sh({4}), four);
    null_view.data = nullptr;
    CHECK(m.stage(a, kf, p1, null_view) == StateCode::InvalidArgument);

    // F16 NaN / BF16 Inf are decoded for the guard, stored bytes untouched.
    const SlotKey k16{0, 1, SlotKind::KvAttention};
    CHECK(m.open_slot(a, k16, DType::F16, sh({2})) == StateCode::Ok);
    const uint16_t nan16[2] = {0x3c00u, 0x7e00u};
    CHECK(m.stage(a, k16, p1, raw_view(DType::F16, sh({2}), nan16, 4)) ==
          StateCode::NonFinite);

    const SlotKey kbf{0, 2, SlotKind::Ssm};
    CHECK(m.open_slot(a, kbf, DType::BF16, sh({1})) == StateCode::Ok);
    const uint16_t inf_bf[1] = {0x7f80u};
    CHECK(m.stage(a, kbf, p1, raw_view(DType::BF16, sh({1}), inf_bf, 2)) ==
          StateCode::NonFinite);

    const uint16_t ok16[2] = {0x3c00u, 0x4000u};
    CHECK(m.stage(a, k16, p1, raw_view(DType::F16, sh({2}), ok16, 4)) == StateCode::Ok);
    CHECK(m.commit(a, k16, p1) == StateCode::Ok);
    std::vector<uint8_t> raw;
    CHECK(m.read_committed(a, k16, raw) == StateCode::Ok);
    CHECK(raw.size() == 4 && std::memcmp(raw.data(), ok16, 4) == 0);
}

// ---------------------------------------------------------------------------
// Determinism and canonical receipt
// ---------------------------------------------------------------------------

bool build_deterministic_scene(HybridStateManager & m) {
    const SessionAccess a{50, 0x50};
    if (m.open_session(a.session, a.token) != StateCode::Ok) return false;
    const SlotKey k{0, 0, SlotKind::Conv};
    if (m.open_slot(a, k, DType::F32, sh({4})) != StateCode::Ok) return false;
    const std::vector<float> t0{1.0f, 2.0f, 3.0f, 4.0f};
    if (m.stage(a, k, CommitHook{0, 2, 0, 1}, f32_view(sh({4}), t0)) != StateCode::Ok) {
        return false;
    }
    if (m.commit(a, k, CommitHook{0, 2, 0, 1}) != StateCode::ForbiddenCommit) {
        return false;
    }
    const std::vector<float> t1{5.0f, 6.0f, 7.0f, 8.0f};
    if (m.stage(a, k, CommitHook{1, 2, 0, 1}, f32_view(sh({4}), t1)) != StateCode::Ok) {
        return false;
    }
    if (m.commit(a, k, CommitHook{1, 2, 0, 1}) != StateCode::Ok) return false;
    if (m.fork_session(a, 51, 0x51).code != StateCode::Ok) return false;
    uint64_t snapshot = 0;
    if (m.snapshot_session(a, snapshot) != StateCode::Ok) return false;
    return true;
}

void test_determinism_receipt() {
    std::printf("[SECTION] determinism/canonical receipt\n");

    HybridStateManager m1;
    HybridStateManager m2;
    CHECK(build_deterministic_scene(m1));
    CHECK(build_deterministic_scene(m2));

    const SessionAccess a{50, 0x50};
    CHECK(m1.session_digest(a) == m2.session_digest(a));
    CHECK(m1.session_payload_digest(a) == m2.session_payload_digest(a));
    CHECK(m1.canonical_receipt_json() == m2.canonical_receipt_json());
    CHECK(m1.receipt_digest() == m2.receipt_digest());
    CHECK(m1.receipt_digest() == m1.receipt_digest()); // stable
    CHECK(m1.receipt_digest().size() == 64);

    const std::string json = m1.canonical_receipt_json();
    CHECK(json.find(' ') == std::string::npos);
    CHECK(json.find('\n') == std::string::npos);
    CHECK(json.find("\"sessions\"") != std::string::npos);
    CHECK(json.find("\"unique_bytes\"") != std::string::npos);
    CHECK(json.rfind("{\"", 0) == 0);

    // Sorted canonical ordering of the slot projection.
    std::vector<SlotView> slots = m1.session_slots(a);
    CHECK(slots.size() == 1);
    if (!slots.empty()) {
        CHECK(slots[0].key == (SlotKey{0, 0, SlotKind::Conv}));
        CHECK(slots[0].generation == 1);
    }
}

} // namespace

int main() {
    std::printf("test_hybrid_state: deterministic hybrid recurrent state manager\n");
    test_shape_dtype_reasons();
    test_open_capacity_budget();
    test_p1_parity();
    test_shadow_final_pass_only();
    test_naive_control_diverges();
    test_fork_cow_isolation();
    test_snapshot_restore_identity();
    test_budget_reset_clear();
    test_typed_guards();
    test_determinism_receipt();
    std::printf("[SUMMARY] passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
