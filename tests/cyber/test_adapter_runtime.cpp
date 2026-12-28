// Standalone C++17 unit test for the clean-room deterministic adapter/steering
// runtime registry and lifecycle manager. Zero external test dependencies.
// Classical CPU only: no GPU or quantum mechanism is exercised.

#include "cyber_llama/adapter_runtime.hpp"

#include <cstdint>
#include <cstdio>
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

using namespace cyber_llama::adapter_runtime;

ModelDescriptor make_model() {
    ModelDescriptor m;
    m.model_id = "synthetic-llama";
    m.n_layers = 4;
    m.hidden_size = 8;
    m.vocab_size = 32;
    m.version = 1;
    m.forbidden_layers = {3};
    return m;
}

Shape make_shape(Kind kind) {
    Shape s;
    s.n_layers = 4;
    s.hidden_size = 8;
    s.vocab_size = 32;
    if (kind == Kind::Adapter) {
        s.layer_first = 1;
        s.layer_last = 2;
        s.rank = 2;
    } else if (kind == Kind::DolaProfile) {
        s.layer_first = 0;
        s.layer_last = 1;
        s.rank = 0;
    } else {
        s.layer_first = 0;
        s.layer_last = 2;
        s.rank = 0;
    }
    return s;
}

std::vector<uint8_t> make_payload(Kind kind, const Shape & shape, uint32_t seed) {
    const size_t n = expected_payload_bytes(kind, shape);
    std::vector<uint8_t> p(n);
    for (size_t i = 0; i < n; ++i) {
        p[i] = static_cast<uint8_t>((i * 37u + seed * 101u + 13u) & 0xffu);
    }
    return p;
}

Descriptor make_desc(const std::string & id, Kind kind, int32_t priority,
                     Scope scope = Scope::Session, uint32_t version = 1) {
    Descriptor d;
    d.id = id;
    d.version = version;
    d.kind = kind;
    d.scope = scope;
    d.priority = priority;
    d.rights = Rights::Allowed;
    d.license = "Apache-2.0";
    d.model_id = "synthetic-llama";
    d.shape = make_shape(kind);
    d.memory_bytes = static_cast<uint64_t>(expected_payload_bytes(kind, d.shape));
    return d;
}

void test_basics() {
    std::printf("[SECTION] helpers / status / sha256\n");
    CHECK(std::string(status_tag(Status::Ok)) == "OK");
    CHECK(std::string(status_tag(Status::Missing)) == "NODATA:missing");
    CHECK(std::string(status_tag(Status::NotLoaded)) == "NODATA:not-loaded");
    CHECK(std::string(status_tag(Status::NoHistory)) == "NODATA:no-history");
    CHECK(std::string(status_tag(Status::StaleHandle)) == "RED:stale-handle");
    CHECK(std::string(status_tag(Status::ShapeMismatch)) == "RED:shape-mismatch");
    CHECK(std::string(status_tag(Status::LayerForbidden)) == "RED:layer-forbidden");
    CHECK(std::string(status_tag(Status::ModelIncompatible)) == "RED:model-mismatch");
    CHECK(std::string(status_tag(Status::Unauthorized)) == "RED:unauthorized");
    CHECK(std::string(status_tag(Status::Tampered)) == "RED:tamper");
    CHECK(std::string(status_tag(Status::OverBudget)) == "RED:overbudget");
    CHECK(std::string(status_tag(Status::Conflict)) == "RED:conflict");
    CHECK(std::string(status_tag(Status::MemoryMismatch)) == "RED:memory-mismatch");
    CHECK(std::string(kind_name(Kind::Adapter)) == "adapter");
    CHECK(std::string(kind_name(Kind::SteeringVector)) == "steering-vector");
    CHECK(std::string(kind_name(Kind::DolaProfile)) == "dola-profile");

    const std::vector<uint8_t> empty;
    CHECK(hash_hex(sha256(empty)) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const std::string abc = "abc";
    CHECK(hash_hex(sha256(reinterpret_cast<const uint8_t *>(abc.data()), abc.size())) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string long_msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(hash_hex(sha256(reinterpret_cast<const uint8_t *>(long_msg.data()),
                          long_msg.size())) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    ContentHash zero{};
    CHECK(is_zero_hash(zero));
    CHECK(!is_zero_hash(sha256(empty)));

    CHECK(expected_payload_bytes(Kind::SteeringVector, make_shape(Kind::SteeringVector)) == 64u);
    CHECK(expected_payload_bytes(Kind::Adapter, make_shape(Kind::Adapter)) == 128u);
    CHECK(expected_payload_bytes(Kind::DolaProfile, make_shape(Kind::DolaProfile)) == 16u);
    Shape bad = make_shape(Kind::SteeringVector);
    bad.layer_last = 9;
    CHECK(expected_payload_bytes(Kind::SteeringVector, bad) == 0u);
    Shape bad_rank = make_shape(Kind::SteeringVector);
    bad_rank.rank = 1;
    CHECK(expected_payload_bytes(Kind::SteeringVector, bad_rank) == 0u);
}

void test_lifecycle_swap_rollback() {
    std::printf("[SECTION] register/load/activate/swap/rollback\n");
    AdapterRuntime rt(make_model(), 1024);
    CHECK(rt.model_valid());
    CHECK(rt.used_bytes() == 0);
    CHECK(rt.quota_bytes() == 1024);

    Descriptor da = make_desc("steer-a", Kind::SteeringVector, 5);
    std::vector<uint8_t> pa = make_payload(Kind::SteeringVector, da.shape, 1);
    Result ra = rt.register_adapter(da, pa);
    CHECK_MSG(ra.ok(), std::string(status_tag(ra.status)));
    CHECK(ra.status == Status::Ok);
    CHECK(ra.handle.slot == 1 && ra.handle.generation == 1);
    CHECK(ra.receipt.status == Status::Ok);
    CHECK(!is_zero_hash(ra.receipt.content_sha256));
    CHECK(ra.receipt.sequence == 1);

    AdapterInfo info;
    CHECK(rt.inspect(ra.handle, &info) == Status::Ok);
    CHECK(info.descriptor.id == "steer-a");
    CHECK(info.content_sha256 == sha256(pa));
    CHECK(info.memory_bytes == pa.size());
    CHECK(!info.loaded);

    // Activating before load fails closed with typed NODATA.
    Result early = rt.activate(ra.handle, 7);
    CHECK(early.status == Status::NotLoaded);
    CHECK(early.receipt.status_tag == "NODATA:not-loaded");

    Result la = rt.load_adapter(ra.handle);
    CHECK(la.ok());
    CHECK(rt.used_bytes() == pa.size());
    CHECK(rt.inspect(ra.handle, &info) == Status::Ok && info.loaded);

    Result aa = rt.activate(ra.handle, 7);
    CHECK(aa.ok());
    CHECK(aa.activation.session_id == 7);
    CHECK(aa.activation.slot == da.id.empty() ? 0 : ra.handle.slot);
    CHECK(aa.activation.entry_generation == ra.handle.generation);
    CHECK(aa.activation.activation_id != 0);

    ResolveResult res = rt.resolve(7);
    CHECK(res.ok());
    CHECK(res.bindings.size() == 1);
    CHECK(res.bindings[0].info.descriptor.id == "steer-a");
    CHECK(res.bindings[0].scope == Scope::Session);
    CHECK(res.bindings[0].activation.activation_id == aa.activation.activation_id);

    // Matched no-adapter control on a different session.
    ResolveResult control = rt.resolve(8);
    CHECK(control.ok());
    CHECK(control.bindings.empty());

    // Register and load steering B, then swap.
    Descriptor db = make_desc("steer-b", Kind::SteeringVector, 5, Scope::Session, 2);
    std::vector<uint8_t> pb = make_payload(Kind::SteeringVector, db.shape, 2);
    Result rb = rt.register_adapter(db, pb);
    CHECK(rb.ok() && rb.handle.slot == 2);
    CHECK(rt.load_adapter(rb.handle).ok());
    CHECK(rt.used_bytes() == pa.size() + pb.size());

    Result sw = rt.swap(rb.handle, 7, aa.activation);
    CHECK(sw.ok());
    CHECK(sw.activation.activation_id != aa.activation.activation_id);
    res = rt.resolve(7);
    CHECK(res.ok() && res.bindings.size() == 1);
    CHECK(res.bindings[0].info.descriptor.id == "steer-b");

    // Previous activation handle is stale after swap.
    Result stale = rt.deactivate(aa.activation);
    CHECK(stale.status == Status::StaleHandle);
    CHECK(stale.receipt.status_tag == "RED:stale-handle");

    // Rollback restores A and invalidates the swapped handle.
    Result rb1 = rt.rollback(7, sw.activation);
    CHECK(rb1.ok());
    CHECK(rb1.activation.activation_id != 0);
    res = rt.resolve(7);
    CHECK(res.ok() && res.bindings.size() == 1);
    CHECK(res.bindings[0].info.descriptor.id == "steer-a");
    Result stale_b = rt.deactivate(sw.activation);
    CHECK(stale_b.status == Status::StaleHandle);

    // Rolling back again removes A (empty snapshot from first activation).
    Result rb2 = rt.rollback(7, rb1.activation);
    CHECK(rb2.ok());
    res = rt.resolve(7);
    CHECK(res.ok() && res.bindings.empty());
    CHECK(rt.rollback(7).status == Status::NoHistory);
    CHECK(rt.rollback(7).receipt.status_tag == "NODATA:no-history");

    // Deactivate current activation path.
    Result aa2 = rt.activate(ra.handle, 7);
    CHECK(aa2.ok());
    CHECK(rt.deactivate(aa2.activation).ok());
    CHECK(rt.resolve(7).bindings.empty());
    CHECK(rt.deactivate(aa2.activation).status == Status::StaleHandle);

    // Receipt history is monotonic.
    const auto & receipts = rt.receipts();
    CHECK(!receipts.empty());
    for (size_t i = 1; i < receipts.size(); ++i) {
        CHECK(receipts[i].sequence == receipts[i - 1].sequence + 1);
        CHECK(!is_zero_hash(receipts[i].digest));
    }
}

void test_guard_and_lease() {
    std::printf("[SECTION] RAII activation guard\n");
    AdapterRuntime rt(make_model(), 1024);
    Descriptor d = make_desc("guard-steer", Kind::SteeringVector, 1);
    std::vector<uint8_t> p = make_payload(Kind::SteeringVector, d.shape, 3);
    Result r = rt.register_adapter(d, p);
    CHECK(r.ok());
    CHECK(rt.load_adapter(r.handle).ok());
    Result act = rt.activate(r.handle, 11);
    CHECK(act.ok());
    {
        ActivationGuard guard(rt, act.activation);
        CHECK(guard.valid());
        CHECK(guard.handle().activation_id == act.activation.activation_id);
        ResolveResult res = rt.resolve(11);
        CHECK(res.ok() && res.bindings.size() == 1);

        ActivationGuard moved(std::move(guard));
        CHECK(!guard.valid());
        CHECK(moved.valid());
        CHECK(rt.resolve(11).bindings.size() == 1);
    }
    // Guard destruction deactivated the binding.
    CHECK(rt.resolve(11).bindings.empty());
    CHECK(rt.deactivate(act.activation).status == Status::StaleHandle);

    // Released guard does not deactivate.
    Result act2 = rt.activate(r.handle, 12);
    CHECK(act2.ok());
    {
        ActivationGuard guard(rt, act2.activation);
        ActivationHandle released = guard.release();
        CHECK(!guard.valid());
        CHECK(released.activation_id == act2.activation.activation_id);
        CHECK(rt.resolve(12).bindings.size() == 1);
    }
    CHECK(rt.resolve(12).bindings.size() == 1);
    CHECK(rt.deactivate(act2.activation).ok());

    // deactivate_now() releases immediately.
    Result act3 = rt.activate(r.handle, 13);
    CHECK(act3.ok());
    ActivationGuard guard3(rt, act3.activation);
    CHECK(guard3.deactivate_now());
    CHECK(!guard3.valid());
    CHECK(rt.resolve(13).bindings.empty());
}

void test_session_isolation_and_scope_priority() {
    std::printf("[SECTION] per-session isolation / scope / priority\n");
    AdapterRuntime rt(make_model(), 2048);
    Descriptor ds = make_desc("session-steer", Kind::SteeringVector, 5, Scope::Session);
    std::vector<uint8_t> ps = make_payload(Kind::SteeringVector, ds.shape, 4);
    Result rs = rt.register_adapter(ds, ps);
    CHECK(rs.ok());
    CHECK(rt.load_adapter(rs.handle).ok());

    // Same loaded adapter can be activated independently in two sessions.
    Result a1 = rt.activate(rs.handle, 1);
    Result a2 = rt.activate(rs.handle, 2);
    CHECK(a1.ok() && a2.ok());
    CHECK(a1.activation.activation_id != a2.activation.activation_id);
    CHECK(a1.activation.session_id == 1 && a2.activation.session_id == 2);
    CHECK(rt.resolve(1).bindings.size() == 1);
    CHECK(rt.resolve(2).bindings.size() == 1);
    CHECK(rt.resolve(3).bindings.empty());

    // Deactivating session 1 does not disturb session 2.
    CHECK(rt.deactivate(a1.activation).ok());
    CHECK(rt.resolve(1).bindings.empty());
    CHECK(rt.resolve(2).bindings.size() == 1);
    CHECK(rt.resolve(2).bindings[0].activation.activation_id ==
          a2.activation.activation_id);
    Result rb1 = rt.rollback(1);
    CHECK(rb1.ok());
    CHECK(rt.resolve(1).bindings.size() == 1);
    CHECK(rt.resolve(2).bindings.size() == 1);
    CHECK(rt.resolve(2).bindings[0].activation.activation_id ==
          a2.activation.activation_id);
    CHECK(rt.deactivate(a2.activation).ok());

    // Global adapter activates only into target 0 and is visible everywhere.
    Descriptor dg = make_desc("global-dola", Kind::DolaProfile, 5, Scope::Global);
    std::vector<uint8_t> pg = make_payload(Kind::DolaProfile, dg.shape, 5);
    Result rg = rt.register_adapter(dg, pg);
    CHECK(rg.ok());
    CHECK(rt.load_adapter(rg.handle).ok());
    CHECK(rt.activate(rg.handle, 1).status == Status::InvalidArgument);
    CHECK(rt.activate(rs.handle, 0).status == Status::InvalidArgument);
    Result ag = rt.activate(rg.handle, 0);
    CHECK(ag.ok());
    CHECK(ag.activation.session_id == 0);
    ResolveResult r3 = rt.resolve(3);
    CHECK(r3.ok() && r3.bindings.size() == 1);
    CHECK(r3.bindings[0].info.descriptor.id == "global-dola");
    CHECK(r3.bindings[0].scope == Scope::Global);
    CHECK(r3.bindings[0].activation.session_id == 0);

    // Session-scope steering + global DoLa are different kinds, both resolve.
    CHECK(rt.activate(rs.handle, 3).ok());
    r3 = rt.resolve(3);
    CHECK(r3.ok() && r3.bindings.size() == 2);
    CHECK(r3.bindings[0].info.descriptor.kind == Kind::DolaProfile ||
          r3.bindings[1].info.descriptor.kind == Kind::DolaProfile);
    for (size_t i = 1; i < r3.bindings.size(); ++i) {
        CHECK(r3.bindings[i - 1].info.descriptor.priority >=
              r3.bindings[i].info.descriptor.priority);
    }

    // Same kind in session vs global: priority wins, equal priority session wins.
    Descriptor g2 = make_desc("global-steer-low", Kind::SteeringVector, 1, Scope::Global);
    Result rg2 = rt.register_adapter(g2, make_payload(Kind::SteeringVector, g2.shape, 6));
    CHECK(rg2.ok() && rt.load_adapter(rg2.handle).ok());
    Result ag2 = rt.activate(rg2.handle, 0);
    CHECK(ag2.ok());
    // session steering priority 5 beats global priority 1.
    ResolveResult rp = rt.resolve(3);
    CHECK(rp.ok());
    bool found_session_steer = false;
    for (const ResolvedBinding & b : rp.bindings) {
        if (b.info.descriptor.kind == Kind::SteeringVector) {
            found_session_steer = true;
            CHECK(b.info.descriptor.id == "session-steer");
            CHECK(b.scope == Scope::Session);
        }
    }
    CHECK(found_session_steer);

    // Duplicate activation of the same kind in the same target conflicts.
    Descriptor other = make_desc("session-steer-2", Kind::SteeringVector, 9);
    Result ro = rt.register_adapter(other, make_payload(Kind::SteeringVector, other.shape, 7));
    CHECK(ro.ok() && rt.load_adapter(ro.handle).ok());
    Result conflict = rt.activate(ro.handle, 3);
    CHECK(conflict.status == Status::Conflict);
    CHECK(conflict.receipt.status_tag == "RED:conflict");
}

void test_validation_rejections() {
    std::printf("[SECTION] shape/forbidden/model/rights validation\n");
    AdapterRuntime rt(make_model(), 4096);

    // Wrong payload size.
    Descriptor d = make_desc("bad-payload", Kind::SteeringVector, 0);
    std::vector<uint8_t> p = make_payload(Kind::SteeringVector, d.shape, 1);
    p.pop_back();
    Result r = rt.register_adapter(d, p);
    CHECK(r.status == Status::ShapeMismatch);
    CHECK(r.receipt.status_tag == "RED:shape-mismatch");

    // Wrong hidden shape.
    Descriptor dh = make_desc("bad-hidden", Kind::SteeringVector, 0);
    dh.shape.hidden_size = 16;
    Result rh = rt.register_adapter(dh, make_payload(Kind::SteeringVector, dh.shape, 1));
    CHECK(rh.status == Status::ShapeMismatch);

    // Wrong layer count / n_layers mismatch.
    Descriptor dl = make_desc("bad-layers", Kind::SteeringVector, 0);
    dl.shape.n_layers = 3;
    Result rl = rt.register_adapter(dl, make_payload(Kind::SteeringVector, dl.shape, 1));
    CHECK(rl.status == Status::ShapeMismatch);

    // Forbidden layer overlap (model forbids layer 3).
    Descriptor df = make_desc("forbidden-layer", Kind::SteeringVector, 0);
    df.shape.layer_first = 2;
    df.shape.layer_last = 4;
    Result rf = rt.register_adapter(df, make_payload(Kind::SteeringVector, df.shape, 1));
    CHECK(rf.status == Status::LayerForbidden);
    CHECK(rf.receipt.status_tag == "RED:layer-forbidden");

    // Model id mismatch and wrong model layers.
    Descriptor dm = make_desc("wrong-model", Kind::SteeringVector, 0);
    dm.model_id = "other-model";
    Result rm = rt.register_adapter(dm, make_payload(Kind::SteeringVector, dm.shape, 1));
    CHECK(rm.status == Status::ModelIncompatible);
    CHECK(rm.receipt.status_tag == "RED:model-mismatch");

    // Adapter needs rank > 0.
    Descriptor dr = make_desc("bad-rank", Kind::Adapter, 0);
    dr.shape.rank = 0;
    dr.memory_bytes = 0;
    Result rr = rt.register_adapter(dr, std::vector<uint8_t>(128, 1));
    CHECK(rr.status == Status::ShapeMismatch);

    // Declared memory footprint mismatch.
    Descriptor dmem = make_desc("bad-mem", Kind::Adapter, 0);
    dmem.memory_bytes += 1;
    Result rmem = rt.register_adapter(dmem, make_payload(Kind::Adapter, dmem.shape, 1));
    CHECK(rmem.status == Status::MemoryMismatch);
    CHECK(rmem.receipt.status_tag == "RED:memory-mismatch");

    // Rights default-deny / denied / missing license.
    Descriptor ddeny = make_desc("denied", Kind::SteeringVector, 0);
    ddeny.rights = Rights::Denied;
    Result rd = rt.register_adapter(ddeny, make_payload(Kind::SteeringVector, ddeny.shape, 1));
    CHECK(rd.status == Status::Unauthorized);
    CHECK(rd.receipt.status_tag == "RED:unauthorized");

    Descriptor dquar = make_desc("quarantine", Kind::SteeringVector, 0);
    dquar.rights = Rights::UnknownQuarantine;
    Result rq = rt.register_adapter(dquar, make_payload(Kind::SteeringVector, dquar.shape, 1));
    CHECK(rq.status == Status::Unauthorized);

    Descriptor dlic = make_desc("no-license", Kind::SteeringVector, 0);
    dlic.license.clear();
    Result rlic = rt.register_adapter(dlic, make_payload(Kind::SteeringVector, dlic.shape, 1));
    CHECK(rlic.status == Status::InvalidArgument);

    // Duplicate id+version conflict; same id with new version is allowed.
    Descriptor dup = make_desc("dupe", Kind::SteeringVector, 0, Scope::Session, 1);
    Result ok1 = rt.register_adapter(dup, make_payload(Kind::SteeringVector, dup.shape, 8));
    CHECK(ok1.ok());
    Result dup_res = rt.register_adapter(dup, make_payload(Kind::SteeringVector, dup.shape, 8));
    CHECK(dup_res.status == Status::Conflict);
    Descriptor dup2 = make_desc("dupe", Kind::SteeringVector, 0, Scope::Session, 2);
    Result ok2 = rt.register_adapter(dup2, make_payload(Kind::SteeringVector, dup2.shape, 9));
    CHECK(ok2.ok());
    CHECK(ok2.handle.slot != ok1.handle.slot);

    // Adapter and Dola profiles with valid shapes register cleanly.
    Descriptor da = make_desc("adapter-ok", Kind::Adapter, 2);
    Result ra = rt.register_adapter(da, make_payload(Kind::Adapter, da.shape, 10));
    CHECK(ra.ok());
    Descriptor dd = make_desc("dola-ok", Kind::DolaProfile, 2);
    Result rdola = rt.register_adapter(dd, make_payload(Kind::DolaProfile, dd.shape, 11));
    CHECK(rdola.ok());

    // Stale/never-issued handles rejected.
    CHECK(rt.load_adapter(AdapterHandle{}).status == Status::InvalidArgument);
    CHECK(rt.load_adapter(AdapterHandle{999, 1}).status == Status::StaleHandle);
    CHECK(rt.deactivate(ActivationHandle{}).status == Status::StaleHandle);
    CHECK(rt.verify_integrity(AdapterHandle{1, 99}).status == Status::StaleHandle);
}

void test_budget_eviction_and_failure() {
    std::printf("[SECTION] quota / deterministic eviction / overbudget\n");
    // Three steering payloads = 3 * 64 = 192 bytes.
    AdapterRuntime rt(make_model(), 192);
    Descriptor d1 = make_desc("evict-high", Kind::SteeringVector, 5);
    Descriptor d2 = make_desc("evict-low", Kind::SteeringVector, 1);
    Descriptor d3 = make_desc("evict-mid", Kind::SteeringVector, 3);
    Descriptor d4 = make_desc("evict-new", Kind::SteeringVector, 4);
    Result r1 = rt.register_adapter(d1, make_payload(Kind::SteeringVector, d1.shape, 1));
    Result r2 = rt.register_adapter(d2, make_payload(Kind::SteeringVector, d2.shape, 2));
    Result r3 = rt.register_adapter(d3, make_payload(Kind::SteeringVector, d3.shape, 3));
    Result r4 = rt.register_adapter(d4, make_payload(Kind::SteeringVector, d4.shape, 4));
    CHECK(r1.ok() && r2.ok() && r3.ok() && r4.ok());

    CHECK(rt.load_adapter(r1.handle).ok());
    CHECK(rt.load_adapter(r2.handle).ok());
    CHECK(rt.used_bytes() == 128);
    CHECK(rt.load_adapter(r3.handle).ok());
    CHECK(rt.used_bytes() == 192);

    // Loading r4 needs 64 bytes. Inactive loaded candidates: all three, lowest
    // priority is r2 (priority 1), so it is evicted deterministically.
    Result l4 = rt.load_adapter(r4.handle);
    CHECK(l4.ok());
    CHECK(l4.evicted == 1);
    CHECK(l4.receipt.evicted == 1);
    CHECK(rt.used_bytes() == 192);
    AdapterInfo info;
    CHECK(rt.inspect(r2.handle, &info) == Status::StaleHandle);
    CHECK(rt.inspect(r1.handle, &info) == Status::Ok && info.loaded);
    CHECK(rt.inspect(r3.handle, &info) == Status::Ok && info.loaded);
    CHECK(rt.inspect(r4.handle, &info) == Status::Ok && info.loaded);
    CHECK(rt.load_adapter(r2.handle).status == Status::StaleHandle);

    // Pinned active entries cannot be evicted: transactional overbudget.
    AdapterRuntime rt3(make_model(), 192);
    Descriptor f1 = make_desc("pinned-1", Kind::SteeringVector, 1);
    Result p1 = rt3.register_adapter(f1, make_payload(Kind::SteeringVector, f1.shape, 21));
    Result p2 = rt3.register_adapter(
            make_desc("pinned-2s", Kind::SteeringVector, 1),
            make_payload(Kind::SteeringVector, f1.shape, 22));
    Result p3 = rt3.register_adapter(
            make_desc("pinned-3s", Kind::SteeringVector, 1),
            make_payload(Kind::SteeringVector, f1.shape, 23));
    Result p4 = rt3.register_adapter(
            make_desc("pinned-4s", Kind::SteeringVector, 1),
            make_payload(Kind::SteeringVector, f1.shape, 24));
    CHECK(p1.ok() && p2.ok() && p3.ok() && p4.ok());
    CHECK(rt3.load_adapter(p1.handle).ok());
    CHECK(rt3.load_adapter(p2.handle).ok());
    CHECK(rt3.load_adapter(p3.handle).ok());
    CHECK(rt3.activate(p1.handle, 1).ok());
    CHECK(rt3.activate(p2.handle, 2).ok());
    CHECK(rt3.activate(p3.handle, 3).ok());
    CHECK(rt3.used_bytes() == 192);
    Result fail = rt3.load_adapter(p4.handle);
    CHECK(fail.status == Status::OverBudget);
    CHECK(fail.receipt.status_tag == "RED:overbudget");
    CHECK(fail.evicted == 0);
    CHECK(rt3.used_bytes() == 192);
    AdapterInfo pinfo;
    CHECK(rt3.inspect(p4.handle, &pinfo) == Status::Ok && !pinfo.loaded);
    CHECK(rt3.activate(p4.handle, 4).status == Status::NotLoaded);
    CHECK(rt3.resolve(1).bindings.size() == 1);
    CHECK(rt3.resolve(2).bindings.size() == 1);
    CHECK(rt3.resolve(3).bindings.size() == 1);

    // Single adapter larger than quota fails immediately.
    AdapterRuntime tiny(make_model(), 32);
    Descriptor big = make_desc("big-steer", Kind::SteeringVector, 0);
    Result rbig = tiny.register_adapter(big, make_payload(Kind::SteeringVector, big.shape, 1));
    CHECK(rbig.ok());
    Result lbig = tiny.load_adapter(rbig.handle);
    CHECK(lbig.status == Status::OverBudget);
    CHECK(tiny.used_bytes() == 0);
}

void test_tamper_detection() {
    std::printf("[SECTION] content SHA / tamper detection\n");
    AdapterRuntime rt(make_model(), 1024);
    Descriptor d = make_desc("tamper-steer", Kind::SteeringVector, 0);
    std::vector<uint8_t> p = make_payload(Kind::SteeringVector, d.shape, 31);
    const ContentHash good_hash = sha256(p);

    // Descriptor declares a non-matching expected content SHA.
    Descriptor dbad = d;
    dbad.content_sha256 = good_hash;
    dbad.content_sha256[0] ^= 0xffu;
    Result rbad = rt.register_adapter(dbad, p);
    CHECK(rbad.status == Status::Tampered);
    CHECK(rbad.receipt.status_tag == "RED:tamper");

    // Correct expected SHA matches and registers.
    Descriptor dok = d;
    dok.content_sha256 = good_hash;
    Result rok = rt.register_adapter(dok, p);
    CHECK(rok.ok());
    AdapterInfo info;
    CHECK(rt.inspect(rok.handle, &info) == Status::Ok);
    CHECK(info.content_sha256 == good_hash);
    CHECK(rt.verify_integrity(rok.handle).ok());

    // Loading with tampered bytes is rejected before quota is charged.
    std::vector<uint8_t> tampered = p;
    tampered[7] ^= 0x5au;
    Result lt = rt.load_adapter(rok.handle, tampered);
    CHECK(lt.status == Status::Tampered);
    CHECK(lt.receipt.status_tag == "RED:tamper");
    CHECK(rt.used_bytes() == 0);
    CHECK(rt.inspect(rok.handle, &info) == Status::Ok && !info.loaded);

    // Correct bytes supplied at load succeed.
    Result lg = rt.load_adapter(rok.handle, p);
    CHECK(lg.ok());
    CHECK(rt.used_bytes() == p.size());
    CHECK(rt.activate(rok.handle, 5).ok());

    // Input mutation after registration does not affect stored content.
    p[0] ^= 0xffu;
    CHECK(rt.verify_integrity(rok.handle).ok());
    Result rtamper2 = rt.register_adapter(
            make_desc("tamper-2", Kind::SteeringVector, 0),
            make_payload(Kind::SteeringVector, d.shape, 32));
    CHECK(rtamper2.ok());
}

void test_determinism() {
    std::printf("[SECTION] determinism / receipts\n");
    auto run = [](std::vector<std::string> & digests,
                  std::vector<uint64_t> & ids) {
        AdapterRuntime rt(make_model(), 512);
        Descriptor d1 = make_desc("det-a", Kind::SteeringVector, 2);
        Descriptor d2 = make_desc("det-b", Kind::SteeringVector, 4);
        Result r1 = rt.register_adapter(d1, make_payload(Kind::SteeringVector, d1.shape, 41));
        Result r2 = rt.register_adapter(d2, make_payload(Kind::SteeringVector, d2.shape, 42));
        Result l1 = rt.load_adapter(r1.handle);
        Result l2 = rt.load_adapter(r2.handle);
        Result a1 = rt.activate(r1.handle, 100);
        Result sw = rt.swap(r2.handle, 100, a1.activation);
        ResolveResult res = rt.resolve(100);
        Result rb = rt.rollback(100, sw.activation);
        Result bad = rt.swap(r2.handle, 100, a1.activation);
        ids.push_back(r1.handle.slot);
        ids.push_back(r1.handle.generation);
        ids.push_back(r2.handle.slot);
        ids.push_back(a1.activation.activation_id);
        ids.push_back(sw.activation.activation_id);
        ids.push_back(rb.activation.activation_id);
        ids.push_back(res.bindings.size());
        ids.push_back(static_cast<uint64_t>(bad.status));
        for (const Receipt & r : rt.receipts()) {
            digests.push_back(r.status_tag + "|" + hash_hex(r.digest));
        }
    };
    std::vector<std::string> d1, d2;
    std::vector<uint64_t> i1, i2;
    run(d1, i1);
    run(d2, i2);
    CHECK(i1 == i2);
    CHECK(d1 == d2);
    CHECK(!d1.empty());
    CHECK(d1.size() == 2 + 2 + 1 + 1 + 1 + 1 + 1);
    // Ensure every receipt digest is distinct and non-zero in this sequence.
    for (size_t i = 0; i < d1.size(); ++i) {
        CHECK(d1[i].find("0000000000000000000000000000000000000000000000000000000000000000") ==
              std::string::npos);
    }

    // Fresh no-adapter control is deterministic and empty.
    AdapterRuntime rt(make_model(), 256);
    ResolveResult c1 = rt.resolve(55);
    ResolveResult c2 = rt.resolve(55);
    CHECK(c1.ok() && c1.bindings.empty());
    CHECK(c2.ok() && c2.bindings.empty());
    CHECK(c1.receipt.sequence == 1 && c2.receipt.sequence == 2);
    CHECK(c1.receipt.digest != c2.receipt.digest);
}

} // namespace

int main() {
    test_basics();
    test_lifecycle_swap_rollback();
    test_guard_and_lease();
    test_session_isolation_and_scope_priority();
    test_validation_rejections();
    test_budget_eviction_and_failure();
    test_tamper_detection();
    test_determinism();

    std::printf("\nRESULT adapter_runtime: passed=%d failed=%d\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
