// Standalone C++17 unit test for the clean-room deterministic per-loop
// low-rank modulation / hyper-adapter bank prototype (R324). Classical CPU
// scalar arithmetic only; all fixtures are SYNTHETIC. Zero external deps.

#include "cyber_llama/loop_lowrank_modulator.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line,
                         expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg)                                                 \
    g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::loop_mod;

Config make_config(uint32_t dim = 8, uint32_t n_loops = 4,
                   uint32_t rank_cap = 2, uint32_t max_entries = 16) {
    Config c;
    c.dim = dim;
    c.n_loops = n_loops;
    c.rank_cap = rank_cap;
    c.max_entries = max_entries;
    c.schedule = ScheduleMode::PerLoop;
    c.rights = Rights::Allowed;
    return c;
}

AdapterEntry make_lowrank(uint32_t loop, uint32_t dim, uint32_t rank,
                          double aval, double bval, int32_t priority = 0) {
    AdapterEntry e;
    e.loop_index = loop;
    e.kind = ModulationKind::LowRank;
    e.rank = rank;
    e.priority = priority;
    e.a.assign(static_cast<size_t>(rank) * dim, aval);
    e.b.assign(static_cast<size_t>(dim) * rank, bval);
    return e;
}

AdapterEntry make_unit_rank1(uint32_t loop, uint32_t dim, uint32_t a_index,
                             uint32_t b_index, double scale,
                             int32_t priority = 0) {
    AdapterEntry e;
    e.loop_index = loop;
    e.kind = ModulationKind::LowRank;
    e.rank = 1;
    e.priority = priority;
    e.a.assign(dim, 0.0);
    e.b.assign(dim, 0.0);
    e.a[a_index] = 1.0;
    e.b[b_index] = scale;
    return e;
}

AdapterEntry make_film(uint32_t loop, const std::vector<double> & gamma,
                       const std::vector<double> & beta,
                       int32_t priority = 0) {
    AdapterEntry e;
    e.loop_index = loop;
    e.kind = ModulationKind::Film;
    e.rank = 0;
    e.priority = priority;
    e.gamma = gamma;
    e.beta = beta;
    return e;
}

void write_u32_le(std::vector<uint8_t> & b, size_t off, uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) {
        b[off + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

uint32_t read_u32_le(const std::vector<uint8_t> & b, size_t off) {
    uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(b[off + i]) << (8u * i);
    }
    return v;
}

void recompute_header_crc(std::vector<uint8_t> & b) {
    write_u32_le(b, 12, 0u);
    const uint32_t c = crc32_bytes(b.data(), kHeaderBytes);
    write_u32_le(b, 12, c);
}

void test_helpers_and_status() {
    std::printf("[SECTION] helpers / status / receipts\n");
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string c = claim();
    CHECK(c.find("SYNTHETIC") != std::string::npos);
    CHECK(c.find("no quantum") != std::string::npos);
    CHECK(c.find("classical CPU") != std::string::npos);

    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(crc32_bytes(nullptr, 0) == 0u);
    const char * nine = "123456789";
    CHECK(crc32_bytes(reinterpret_cast<const uint8_t *>(nine), 9) ==
          0xcbf43926u);

    CHECK(std::string(status_token(Status::Ok)) == "OK");
    CHECK(std::string(status_token(Status::NoDataInvalidConfig)) ==
          "NODATA:invalid-config");
    CHECK(std::string(status_token(Status::NoDataNonFinite)) ==
          "NODATA:non-finite");
    CHECK(std::string(status_token(Status::RedRankCap)) == "RED:rank-cap");
    CHECK(std::string(status_token(Status::RedEnergyBudget)) ==
          "RED:energy-budget");
    CHECK(std::string(status_token(Status::RedTamper)) == "RED:tamper");
    CHECK(std::string(status_token(Status::RedChecksum)) == "RED:checksum");
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataEmpty));
    CHECK(!status_is_nodata(Status::RedTamper));
    CHECK(status_is_red(Status::RedTamper));
    CHECK(!status_is_red(Status::NoDataEmpty));
    CHECK(std::string(schedule_mode_name(ScheduleMode::PhaseGated)) ==
          "phase-gated");
    CHECK(std::string(modulation_kind_name(ModulationKind::Hybrid)) ==
          "hybrid");

    // Config validation failures are typed NODATA.
    std::string why;
    Config bad = make_config();
    bad.dim = 1;
    CHECK(validate_config(bad, &why) == Status::NoDataInvalidConfig);
    CHECK(!why.empty());
    bad = make_config();
    bad.rank_cap = 99;
    CHECK(validate_config(bad, &why) == Status::NoDataInvalidConfig);
    bad = make_config();
    bad.guards.delta_norm_budget = 0.0;
    CHECK(validate_config(bad, &why) == Status::NoDataInvalidConfig);
    CHECK(validate_config(make_config(), &why) == Status::Ok);

    // Default-deny rights on config/operations.
    Config denied;
    denied.dim = 4;
    denied.n_loops = 2;
    denied.rank_cap = 1;
    denied.max_entries = 2;
    CHECK(validate_config(denied) == Status::Ok);
    CHECK(denied.rights == Rights::UnknownQuarantine);
    AdapterBank denied_bank(denied);
    CHECK(denied_bank.valid());
    AdapterEntry e = make_unit_rank1(0, 8, 0, 0, 1.0);
    CHECK(denied_bank.add_entry(e) == Status::RedUnauthorized);
    CHECK(denied_bank.apply(0, std::vector<double>(4, 1.0)).status ==
          Status::RedUnauthorized);

    // Receipt sealing / tamper detection.
    Config cfg = make_config();
    AdapterBank bank(cfg);
    Receipt rec;
    CHECK(bank.clear(&rec) == Status::Ok);
    CHECK(verify_receipt(rec));
    CHECK(rec.digest.size() == 64);
    Receipt tampered = rec;
    tampered.detail = "tampered";
    CHECK(!verify_receipt(tampered));
    Receipt rec2;
    CHECK(bank.add_entry(e, &rec2) == Status::Ok);
    CHECK(rec2.sequence > rec.sequence);
    CHECK(verify_receipt(rec2));
}

void test_entry_validation_and_budgets() {
    std::printf("[SECTION] entry validation / energy / norm budgets\n");
    Config cfg = make_config(8, 4, 2, 8);
    AdapterEntry e = make_unit_rank1(0, 8, 0, 0, 1.0);
    CHECK(validate_entry(cfg, e) == Status::Ok);
    CHECK(std::fabs(entry_energy(e, 8) - 2.0) < 1e-12);
    CHECK(std::fabs(entry_operator_norm(e, 8) - 1.0) < 1e-12);
    CHECK(entry_param_count(e) == 16);

    AdapterEntry bad = e;
    bad.rank = 3;
    bad.a.assign(3 * 8, 1.0);
    bad.b.assign(8 * 3, 1.0);
    CHECK(validate_entry(cfg, bad) == Status::RedRankCap);

    bad = e;
    bad.rank = 0;
    bad.a.clear();
    bad.b.clear();
    CHECK(validate_entry(cfg, bad) == Status::RedRankInvalid);

    bad = e;
    bad.a.pop_back();
    CHECK(validate_entry(cfg, bad) == Status::RedShapeMismatch);

    bad = e;
    bad.a[0] = std::nan("");
    CHECK(validate_entry(cfg, bad) == Status::NoDataNonFinite);

    AdapterEntry film = make_film(0, std::vector<double>(8, 1.0),
                                  std::vector<double>(8, 0.0));
    CHECK(validate_entry(cfg, film) == Status::Ok);
    CHECK(entry_energy(film, 8) == 0.0);
    CHECK(entry_is_zero_modulation(film, 8));
    CHECK(entry_is_zero_modulation(make_lowrank(0, 8, 2, 0.0, 0.0), 8));
    CHECK(!entry_is_zero_modulation(e, 8));
    AdapterEntry badfilm = film;
    badfilm.rank = 1;
    CHECK(validate_entry(cfg, badfilm) == Status::RedRankInvalid);
    badfilm = film;
    badfilm.gamma.pop_back();
    CHECK(validate_entry(cfg, badfilm) == Status::RedShapeMismatch);

    Config tight = cfg;
    tight.guards.entry_energy_budget = 1.5;
    CHECK(validate_entry(tight, e) == Status::RedEnergyBudget);
    Config tight_norm = cfg;
    tight_norm.guards.entry_norm_budget = 0.5;
    CHECK(validate_entry(tight_norm, e) == Status::RedNormBudget);

    Config shared = cfg;
    shared.schedule = ScheduleMode::Shared;
    AdapterEntry wrong_loop = make_unit_rank1(1, 8, 0, 0, 1.0);
    CHECK(validate_entry(shared, wrong_loop) == Status::RedShapeMismatch);
    AdapterEntry loop0 = make_unit_rank1(0, 8, 0, 0, 1.0);
    CHECK(validate_entry(shared, loop0) == Status::Ok);
}

void test_apply_identity_and_guards() {
    std::printf("[SECTION] apply / exact identity / guards / composition\n");
    Config cfg = make_config(8, 4, 2, 8);
    AdapterBank bank(cfg);
    std::vector<double> h = {1.0, -2.0, 0.5, 3.0, 0.0, 1.5, -1.0, 2.0};

    // Empty bank is exact bitwise identity.
    ApplyResult empty = bank.apply(0, h);
    CHECK(empty.ok());
    CHECK(empty.identity_exact);
    CHECK(empty.delta_norm == 0.0);
    CHECK(empty.applied_entries == 0);
    CHECK(empty.out == h);
    CHECK(verify_receipt(empty.receipt));

    // Zero low-rank entry is also exact identity.
    AdapterEntry zero = make_lowrank(0, 8, 2, 0.0, 0.0);
    CHECK(bank.add_entry(zero) == Status::Ok);
    CHECK(bank.zero_modulation());
    CHECK(bank.param_count() == 32);
    ApplyResult zi = bank.apply(0, h);
    CHECK(zi.ok());
    CHECK(zi.identity_exact);
    CHECK(zi.delta_norm == 0.0);
    CHECK(zi.out == h);
    CHECK(zi.applied_entries == 1);
    CHECK(bank.apply(1, h).identity_exact);

    // Add non-zero low-rank entries on loop 1.
    Config cfg1 = make_config(8, 4, 1, 8);
    AdapterBank b2(cfg1);
    CHECK(b2.add_entry(make_unit_rank1(1, 8, 0, 0, 2.0)) == Status::Ok);
    CHECK(b2.add_entry(make_unit_rank1(1, 8, 1, 1, 1.0)) == Status::Ok);
    // Sorted stable with equal priority: out[0]=h0+2*h0, out[1]=h1+h1.
    ApplyResult r = b2.apply(1, h);
    CHECK(r.ok());
    CHECK(!r.identity_exact);
    CHECK(r.applied_entries == 2);
    CHECK(std::fabs(r.out[0] - (h[0] + 2.0 * h[0])) < 1e-12);
    CHECK(std::fabs(r.out[1] - (h[1] + h[1])) < 1e-12);
    for (size_t i = 2; i < h.size(); ++i) {
        CHECK(std::fabs(r.out[i] - h[i]) < 1e-12);
    }
    CHECK(verify_receipt(r.receipt));
    CHECK(b2.apply(0, h).identity_exact);

    // Priority ordering is ascending and stable on ties.
    AdapterBank b3(make_config(8, 4, 1, 8));
    AdapterEntry p2 = make_unit_rank1(0, 8, 0, 0, 2.0, 2);
    AdapterEntry p1 = make_unit_rank1(0, 8, 1, 0, 3.0, 1);
    CHECK(b3.add_entry(p2) == Status::Ok);
    CHECK(b3.add_entry(p1) == Status::Ok);
    CHECK(b3.entries().size() == 2);
    CHECK(b3.entries()[0].priority == 1);
    CHECK(b3.entries()[1].priority == 2);

    // Shape / non-finite / loop errors leave output untouched.
    std::vector<double> out = {9.0, 9.0};
    Receipt rr;
    CHECK(b2.apply(1, std::vector<double>(3, 1.0), &out, &rr) ==
          Status::RedShapeMismatch);
    CHECK(out.size() == 2 && out[0] == 9.0);
    std::vector<double> badh = h;
    badh[2] = std::numeric_limits<double>::infinity();
    CHECK(b2.apply(1, badh, &out) == Status::NoDataNonFinite);
    CHECK(b2.apply(9, h, &out) == Status::RedShapeMismatch);

    // Entry rank cap / bank budgets / max entries fail atomically.
    AdapterBank cap_bank(make_config(8, 4, 2, 8));
    AdapterEntry rank3 = make_lowrank(0, 8, 3, 0.1, 0.1);
    CHECK(cap_bank.add_entry(rank3) == Status::RedRankCap);
    CHECK(cap_bank.entry_count() == 0);

    Config ebul = make_config(8, 4, 1, 8);
    ebul.guards.bank_energy_budget = 3.0;
    AdapterBank energy_bank(ebul);
    CHECK(energy_bank.add_entry(make_unit_rank1(0, 8, 0, 0, 1.0)) ==
          Status::Ok); // energy 2
    const std::string digest_before = energy_bank.content_sha256();
    CHECK(energy_bank.add_entry(make_unit_rank1(1, 8, 0, 0, 1.0)) ==
          Status::RedEnergyBudget);
    CHECK(energy_bank.entry_count() == 1);
    CHECK(energy_bank.content_sha256() == digest_before);

    AdapterBank limit_bank(make_config(8, 4, 1, 1));
    CHECK(limit_bank.add_entry(make_unit_rank1(0, 8, 0, 0, 1.0)) ==
          Status::Ok);
    CHECK(limit_bank.add_entry(make_unit_rank1(1, 8, 0, 0, 1.0)) ==
          Status::RedLimitExceeded);

    // Delta-norm guard.
    Config dcfg = make_config(8, 4, 1, 4);
    dcfg.guards.delta_norm_budget = 0.5;
    AdapterBank dbank(dcfg);
    CHECK(dbank.add_entry(make_unit_rank1(0, 8, 0, 0, 2.0)) == Status::Ok);
    ApplyResult dres = dbank.apply(0, h);
    CHECK(dres.status == Status::RedNormBudget);
    CHECK(dres.out.empty());
    CHECK(dres.receipt.delta_norm > 0.5);
    CHECK(verify_receipt(dres.receipt));

    // State-norm guard (including the identity path).
    Config scfg = make_config(8, 4, 1, 4);
    scfg.guards.state_norm_budget = 1.0;
    AdapterBank sbank(scfg);
    CHECK(sbank.add_entry(make_lowrank(0, 8, 1, 0.0, 0.0)) == Status::Ok);
    std::vector<double> out_unused = {7.0};
    CHECK(sbank.apply(0, h, &out_unused) == Status::RedStateBudget);
    CHECK(out_unused.size() == 1 && out_unused[0] == 7.0);

    // Clear returns to identity.
    CHECK(b2.clear() == Status::Ok);
    CHECK(b2.entry_count() == 0);
    CHECK(b2.apply(1, h).identity_exact);
}

void test_phase_schedule_and_off() {
    std::printf("[SECTION] phase gate / schedule modes\n");
    Config cfg = make_config(4, 4, 1, 4);
    cfg.schedule = ScheduleMode::PhaseGated;
    cfg.phase_period = 2;
    cfg.phase_multiplier = 1;
    cfg.phase_offset = 0.0;
    cfg.phase_threshold = 0.0;
    CHECK(std::fabs(phase_gate(cfg, 0) - 0.0) < 1e-12);
    CHECK(std::fabs(phase_gate(cfg, 1) - 1.0) < 1e-12);
    CHECK(std::fabs(phase_gate(cfg, 2) - 0.0) < 1e-12);
    CHECK(std::fabs(phase_gate(cfg, 3) - 1.0) < 1e-12);
    cfg.phase_threshold = 1.1;
    CHECK(validate_config(cfg) == Status::NoDataInvalidConfig);
    cfg.phase_threshold = 0.0;

    AdapterBank bank(cfg);
    CHECK(bank.add_entry(make_unit_rank1(0, 4, 0, 0, 2.0)) == Status::Ok);
    CHECK(bank.add_entry(make_unit_rank1(1, 4, 0, 0, 2.0)) == Status::Ok);
    std::vector<double> h = {1.0, 2.0, 3.0, 4.0};
    ApplyResult r0 = bank.apply(0, h);
    CHECK(r0.ok() && r0.identity_exact && r0.applied_entries == 0);
    CHECK(r0.out == h);
    ApplyResult r1 = bank.apply(1, h);
    CHECK(r1.ok() && !r1.identity_exact && r1.applied_entries == 1);
    CHECK(std::fabs(r1.out[0] - (1.0 + 2.0 * 1.0)) < 1e-12);

    // Off schedule ignores entries and is exact identity.
    Config off = make_config(4, 4, 1, 4);
    off.schedule = ScheduleMode::Off;
    AdapterBank off_bank(off);
    CHECK(off_bank.add_entry(make_unit_rank1(0, 4, 0, 0, 2.0)) ==
          Status::Ok);
    CHECK(off_bank.zero_modulation());
    ApplyResult ro = off_bank.apply(0, h);
    CHECK(ro.ok() && ro.identity_exact && ro.applied_entries == 0);
    CHECK(ro.out == h);
    CHECK(phase_gate(off, 0) == 0.0);

    // Shared schedule ignores loop index for apply but requires entry loop 0.
    Config shared = make_config(4, 4, 1, 4);
    shared.schedule = ScheduleMode::Shared;
    AdapterBank sb(shared);
    CHECK(sb.add_entry(make_unit_rank1(1, 4, 0, 0, 2.0)) ==
          Status::RedShapeMismatch);
    CHECK(sb.add_entry(make_unit_rank1(0, 4, 0, 0, 2.0)) == Status::Ok);
    for (uint32_t l = 0; l < 4; ++l) {
        ApplyResult r = sb.apply(l, h);
        CHECK(r.ok() && !r.identity_exact);
        CHECK(std::fabs(r.out[0] - 3.0) < 1e-12);
    }
}

void test_merge_ema_consensus() {
    std::printf("[SECTION] merge / EMA / consensus\n");
    Config cfg = make_config(4, 4, 1, 8);
    AdapterBank a(cfg), b(cfg);
    CHECK(a.add_entry(make_unit_rank1(0, 4, 0, 0, 1.0, 2)) == Status::Ok);
    CHECK(b.add_entry(make_unit_rank1(1, 4, 1, 0, 1.0, 1)) == Status::Ok);
    const std::string before = a.content_sha256();
    Receipt mr;
    CHECK(a.merge_from(b, &mr) == Status::Ok);
    CHECK(verify_receipt(mr));
    CHECK(a.entry_count() == 2);
    CHECK(a.entries()[0].priority == 1);
    CHECK(a.entries()[1].priority == 2);
    CHECK(a.content_sha256() != before);

    std::vector<double> h = {1.0, 2.0, 3.0, 4.0};
    ApplyResult r0 = a.apply(0, h);
    CHECK(r0.ok());
    CHECK(std::fabs(r0.out[0] - (h[0] + h[0])) < 1e-12);
    ApplyResult r1 = a.apply(1, h);
    CHECK(r1.ok());
    CHECK(std::fabs(r1.out[0] - (h[0] + h[1])) < 1e-12);

    // Conflicting bank config is RED:conflict and atomic.
    AdapterBank incompatible(make_config(8, 4, 1, 8));
    const size_t before_count = a.entry_count();
    CHECK(a.merge_from(incompatible) == Status::RedConflict);
    CHECK(a.entry_count() == before_count);

    // Failed merge due to max entries is atomic.
    Config small = make_config(4, 4, 1, 2);
    AdapterBank sa(small), sb(small);
    CHECK(sa.add_entry(make_unit_rank1(0, 4, 0, 0, 1.0)) == Status::Ok);
    CHECK(sb.add_entry(make_unit_rank1(1, 4, 1, 0, 1.0)) == Status::Ok);
    CHECK(sb.add_entry(make_unit_rank1(2, 4, 1, 0, 1.0)) == Status::Ok);
    CHECK(sa.merge_from(sb) == Status::RedLimitExceeded);
    CHECK(sa.entry_count() == 1);

    // EMA blends the unique entry for a loop.
    Config ecfg = make_config(4, 4, 1, 8);
    AdapterBank eb(ecfg);
    AdapterEntry olde = make_unit_rank1(0, 4, 0, 0, 1.0);
    CHECK(eb.add_entry(olde) == Status::Ok);
    AdapterEntry inc = make_unit_rank1(0, 4, 0, 0, 5.0);
    inc.a[0] = 3.0;
    Receipt er;
    CHECK(eb.ema_update(0, inc, 0.25, &er) == Status::Ok);
    CHECK(verify_receipt(er));
    CHECK(std::fabs(eb.entries()[0].a[0] - 2.5) < 1e-12);
    CHECK(std::fabs(eb.entries()[0].b[0] - 4.0) < 1e-12);
    CHECK(eb.ema_update(0, inc, 1.5) == Status::NoDataInvalidConfig);
    CHECK(eb.ema_update(1, make_unit_rank1(0, 4, 0, 0, 1.0), 0.5) ==
          Status::RedShapeMismatch);
    // Empty loop inserts the incoming entry.
    AdapterEntry inc2 = make_unit_rank1(2, 4, 1, 1, 2.0);
    CHECK(eb.ema_update(2, inc2, 0.5) == Status::Ok);
    CHECK(eb.entry_count() == 2);

    // Consensus across passes converges toward the common mean.
    Config ccfg = make_config(2, 2, 1, 4);
    AdapterBank cb(ccfg);
    CHECK(cb.add_entry(make_film(0, {3.0, 1.0}, {0.0, 0.0})) == Status::Ok);
    CHECK(cb.add_entry(make_film(1, {1.0, 3.0}, {0.0, 0.0})) == Status::Ok);
    Receipt cr;
    CHECK(cb.consensus_update(0.5, 1, &cr) == Status::Ok);
    CHECK(verify_receipt(cr));
    CHECK(std::fabs(cb.entries()[0].gamma[0] - 2.5) < 1e-12);
    CHECK(std::fabs(cb.entries()[0].gamma[1] - 1.5) < 1e-12);
    CHECK(std::fabs(cb.entries()[1].gamma[0] - 1.5) < 1e-12);
    CHECK(std::fabs(cb.entries()[1].gamma[1] - 2.5) < 1e-12);
    CHECK(cb.consensus_update(0.5, 1) == Status::Ok);
    CHECK(std::fabs(cb.entries()[0].gamma[0] - 2.25) < 1e-12);
    CHECK(std::fabs(cb.entries()[0].gamma[1] - 1.75) < 1e-12);
    CHECK(cb.consensus_update(2.0, 1) == Status::NoDataInvalidConfig);
    CHECK(cb.consensus_update(0.5, 1000) == Status::RedLimitExceeded);

    AdapterBank mixed(ccfg);
    CHECK(mixed.add_entry(make_film(0, {2.0, 1.0}, {0.0, 0.0})) ==
          Status::Ok);
    CHECK(mixed.add_entry(make_unit_rank1(1, 2, 0, 0, 1.0)) == Status::Ok);
    CHECK(mixed.consensus_update(0.5, 1) == Status::RedShapeMismatch);
}

void test_serialization_and_tamper() {
    std::printf("[SECTION] serialization / checksum / SHA / tamper\n");
    Config cfg = make_config(4, 3, 2, 8);
    AdapterBank bank(cfg);
    AdapterEntry complex = make_unit_rank1(1, 4, 2, 1, 1.5, 3);
    complex.a[1] = -0.25;
    complex.a[3] = 2.0;
    complex.b[2] = 0.75;
    CHECK(bank.add_entry(complex) == Status::Ok);
    AdapterEntry film = make_film(2, {1.5, 0.5, 1.0, 1.0},
                                  {0.1, -0.2, 0.0, 0.3});
    CHECK(bank.add_entry(film) == Status::Ok);
    AdapterEntry hybrid;
    hybrid.loop_index = 0;
    hybrid.kind = ModulationKind::Hybrid;
    hybrid.rank = 1;
    hybrid.priority = -1;
    hybrid.a.assign(4, 0.2);
    hybrid.b.assign(4, 0.1);
    hybrid.gamma = {1.0, 1.2, 1.0, 1.0};
    hybrid.beta = {0.0, 0.0, 0.1, 0.0};
    CHECK(bank.add_entry(hybrid) == Status::Ok);

    SerializeResult sres = serialize_bank(bank);
    CHECK(sres.ok());
    CHECK(verify_receipt(sres.receipt));
    CHECK(sres.bytes.size() >= kHeaderBytes);
    CHECK(sres.sha256.size() == 64);
    CHECK(sres.sha256 ==
          sha256_hex(sres.bytes.data(), sres.bytes.size()));
    CHECK(sres.receipt.payload_bytes == sres.bytes.size());
    CHECK(sres.bytes[0] == 'C' && sres.bytes[1] == 'L' &&
          sres.bytes[2] == 'L' && sres.bytes[3] == 'M');
    CHECK(read_u32_le(sres.bytes, 4) == kFormatVersion);
    CHECK(read_u32_le(sres.bytes, 8) == kHeaderBytes);
    {
        std::vector<uint8_t> hdr(sres.bytes.begin(),
                                 sres.bytes.begin() + kHeaderBytes);
        const uint32_t stored_crc = read_u32_le(sres.bytes, 12);
        write_u32_le(hdr, 12, 0u);
        CHECK(crc32_bytes(hdr.data(), kHeaderBytes) == stored_crc);
    }

    DeserializeResult dres = deserialize_bank(sres.bytes);
    CHECK(dres.ok());
    CHECK(verify_receipt(dres.receipt));
    CHECK(dres.bank.entry_count() == 3);
    CHECK(dres.bank.content_sha256() == bank.content_sha256());
    CHECK(dres.bank.config().dim == 4);
    CHECK(dres.bank.config().n_loops == 3);
    CHECK(dres.bank.config().rank_cap == 2);
    CHECK(dres.bank.param_count() == bank.param_count());
    std::vector<double> h = {0.5, -0.75, 1.25, 2.0};
    for (uint32_t l = 0; l < 3; ++l) {
        ApplyResult a = bank.apply(l, h);
        ApplyResult b = dres.bank.apply(l, h);
        CHECK(a.ok() && b.ok());
        CHECK(a.out.size() == b.out.size());
        for (size_t i = 0; i < a.out.size(); ++i) {
            CHECK(a.out[i] == b.out[i]);
        }
    }

    // Empty bank round-trip.
    AdapterBank empty(cfg);
    SerializeResult es = serialize_bank(empty);
    CHECK(es.ok());
    DeserializeResult ed = deserialize_bank(es.bytes);
    CHECK(ed.ok());
    CHECK(ed.bank.entry_count() == 0);
    CHECK(ed.bank.apply(0, h).identity_exact);

    // Payload tamper -> CRC mismatch.
    std::vector<uint8_t> t = sres.bytes;
    t.back() ^= 0x01u;
    CHECK(deserialize_bank(t).status == Status::RedChecksum);
    // Recompute payload CRC but leave payload SHA -> RED:tamper.
    const uint64_t payload_len = [&]() {
        uint64_t v = 0;
        for (unsigned i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(t[16 + i]) << (8u * i);
        }
        return v;
    }();
    write_u32_le(t, 56, crc32_bytes(t.data() + kHeaderBytes,
                                    static_cast<size_t>(payload_len)));
    recompute_header_crc(t);
    CHECK(deserialize_bank(t).status == Status::RedTamper);

    // Header tamper -> header CRC mismatch.
    t = sres.bytes;
    t[64] ^= 0x01u;
    CHECK(deserialize_bank(t).status == Status::RedChecksum);

    // Truncated / trailing / malformed / unsupported version.
    std::vector<uint8_t> trunc(sres.bytes.begin(), sres.bytes.begin() + 32);
    CHECK(deserialize_bank(trunc).status == Status::RedTruncated);
    trunc = sres.bytes;
    trunc.pop_back();
    CHECK(deserialize_bank(trunc).status == Status::RedTruncated);
    std::vector<uint8_t> trailing = sres.bytes;
    trailing.push_back(0u);
    CHECK(deserialize_bank(trailing).status == Status::RedMalformed);
    std::vector<uint8_t> badmagic = sres.bytes;
    badmagic[0] = 'X';
    CHECK(deserialize_bank(badmagic).status == Status::RedMalformed);
    std::vector<uint8_t> badhdr = sres.bytes;
    write_u32_le(badhdr, 8, 64u);
    recompute_header_crc(badhdr);
    CHECK(deserialize_bank(badhdr).status == Status::RedMalformed);
    std::vector<uint8_t> badver = sres.bytes;
    write_u32_le(badver, 4, 99u);
    recompute_header_crc(badver);
    CHECK(deserialize_bank(badver).status == Status::RedUnsupportedVersion);

    // Unauthorized serialization and deserialization.
    Config denied = make_config(4, 3, 2, 8);
    denied.rights = Rights::UnknownQuarantine;
    AdapterBank denied_bank(denied);
    CHECK(serialize_bank(denied_bank).status == Status::RedUnauthorized);
    std::vector<uint8_t> unauth = sres.bytes;
    write_u32_le(unauth, 84, 0u); // rights = UnknownQuarantine
    recompute_header_crc(unauth);
    CHECK(deserialize_bank(unauth).status == Status::RedUnauthorized);
}

BenchResult run_bench(SyntheticTask task, BenchMode mode) {
    BenchConfig c;
    c.task = task;
    c.mode = mode;
    return run_synthetic_task(c);
}

void test_synthetic_benchmark() {
    std::printf("[SECTION] synthetic looped-core benchmark / matched controls\n");
    const BenchMode modes[] = {
        BenchMode::PlainLoop,          BenchMode::ZeroAdapter,
        BenchMode::PhaseScheduleOnly,  BenchMode::FrozenStaticAdapter,
        BenchMode::SharedAdapter,      BenchMode::PerLoopAdapter,
        BenchMode::SharedFilm,         BenchMode::PerLoopFilm};
    const SyntheticTask tasks[] = {SyntheticTask::AlternatingStages,
                                   SyntheticTask::RotationStages,
                                   SyntheticTask::LoopUniform};
    for (SyntheticTask task : tasks) {
        for (BenchMode mode : modes) {
            BenchResult r = run_bench(task, mode);
            CHECK_MSG(r.ok(), std::string(synthetic_task_name(task)) + "/" +
                                 bench_mode_name(mode) + " " +
                                 status_token(r.status));
            CHECK(verify_receipt(r.receipt));
            CHECK(r.guards_ok);
            CHECK(std::isfinite(r.eval_mse) && r.eval_mse >= 0.0);
            CHECK(std::isfinite(r.train_mse) && r.train_mse >= 0.0);
            CHECK(std::fabs(r.eval_rms * r.eval_rms - r.eval_mse) <
                  1e-12 * (1.0 + r.eval_mse));
            CHECK(r.effective_bytes_f32 == r.param_count * 4u);
            if (mode == BenchMode::PlainLoop ||
                mode == BenchMode::PhaseScheduleOnly) {
                CHECK(r.param_count == 0 && r.wire_bytes == 0);
                CHECK(r.bank_entries == 0);
            } else {
                CHECK(r.wire_bytes >= kHeaderBytes);
                CHECK(r.bank_entries >= 1);
            }
        }
    }

    // Zero adapter is an exact matched identity control for the plain loop.
    BenchResult plain_alt = run_bench(SyntheticTask::AlternatingStages,
                                      BenchMode::PlainLoop);
    BenchResult zero_alt = run_bench(SyntheticTask::AlternatingStages,
                                     BenchMode::ZeroAdapter);
    CHECK(plain_alt.eval_mse == plain_alt.plain_reference_mse);
    CHECK(zero_alt.eval_mse == zero_alt.plain_reference_mse);
    CHECK(zero_alt.eval_mse == plain_alt.eval_mse);
    CHECK(zero_alt.train_mse == plain_alt.train_mse);
    CHECK(zero_alt.param_count == 32); // zero factors still cost params

    // Alternating stages: per-loop low-rank specialization fits exactly while
    // shared single adapter / plain / phase / frozen static cannot.
    BenchResult shared_alt = run_bench(SyntheticTask::AlternatingStages,
                                       BenchMode::SharedAdapter);
    BenchResult perloop_alt = run_bench(SyntheticTask::AlternatingStages,
                                        BenchMode::PerLoopAdapter);
    BenchResult phase_alt = run_bench(SyntheticTask::AlternatingStages,
                                      BenchMode::PhaseScheduleOnly);
    BenchResult frozen_alt = run_bench(SyntheticTask::AlternatingStages,
                                       BenchMode::FrozenStaticAdapter);
    BenchResult perloop_film_alt = run_bench(SyntheticTask::AlternatingStages,
                                             BenchMode::PerLoopFilm);
    std::printf("  alt: plain=%.3e phase=%.3e frozen=%.3e shared=%.3e "
                "per-loop=%.3e per-loop-film=%.3e\n",
                plain_alt.eval_mse, phase_alt.eval_mse, frozen_alt.eval_mse,
                shared_alt.eval_mse, perloop_alt.eval_mse,
                perloop_film_alt.eval_mse);
    CHECK(perloop_alt.eval_mse < 1e-12);
    CHECK(shared_alt.eval_mse > 1e-4);
    CHECK(perloop_alt.eval_mse < shared_alt.eval_mse * 1e-4);
    CHECK(perloop_film_alt.eval_mse < 1e-12);
    CHECK(shared_alt.param_count == 32);
    CHECK(perloop_alt.param_count == 128); // 4 loops x 32 params
    CHECK(phase_alt.param_count == 0);
    CHECK(frozen_alt.param_count == 32);
    CHECK(frozen_alt.eval_mse > perloop_alt.eval_mse * 1000.0);
    CHECK(shared_alt.param_count * 4 == perloop_alt.param_count);

    // Rotation stages: off-diagonal rank-2 transforms are representable by
    // per-loop low-rank but not by diagonal FiLM.
    BenchResult plain_rot = run_bench(SyntheticTask::RotationStages,
                                      BenchMode::PlainLoop);
    BenchResult shared_rot = run_bench(SyntheticTask::RotationStages,
                                       BenchMode::SharedAdapter);
    BenchResult perloop_rot = run_bench(SyntheticTask::RotationStages,
                                        BenchMode::PerLoopAdapter);
    BenchResult perloop_film_rot = run_bench(SyntheticTask::RotationStages,
                                             BenchMode::PerLoopFilm);
    std::printf("  rot: plain=%.3e shared=%.3e per-loop=%.3e "
                "per-loop-film=%.3e\n",
                plain_rot.eval_mse, shared_rot.eval_mse,
                perloop_rot.eval_mse, perloop_film_rot.eval_mse);
    CHECK(perloop_rot.eval_mse < 1e-12);
    CHECK(shared_rot.eval_mse > 1e-4);
    CHECK(perloop_rot.eval_mse < shared_rot.eval_mse * 1e-4);
    CHECK(perloop_film_rot.eval_mse > 1e-4);
    CHECK(perloop_film_rot.eval_mse > perloop_rot.eval_mse * 1000.0);

    // Loop-uniform task: honest parity/negative. Both shared and per-loop fit
    // the same rank-2 stage; per-loop spends 4x parameters for no real gain.
    BenchResult shared_uni = run_bench(SyntheticTask::LoopUniform,
                                       BenchMode::SharedAdapter);
    BenchResult perloop_uni = run_bench(SyntheticTask::LoopUniform,
                                        BenchMode::PerLoopAdapter);
    std::printf("  uniform: shared=%.3e per-loop=%.3e params=%llu/%llu\n",
                shared_uni.eval_mse, perloop_uni.eval_mse,
                static_cast<unsigned long long>(shared_uni.param_count),
                static_cast<unsigned long long>(perloop_uni.param_count));
    CHECK(shared_uni.eval_mse < 1e-12);
    CHECK(perloop_uni.eval_mse < 1e-12);
    CHECK(std::fabs(perloop_uni.eval_mse - shared_uni.eval_mse) < 1e-9);
    CHECK(perloop_uni.param_count == shared_uni.param_count * 4);
    CHECK(perloop_uni.wire_bytes > shared_uni.wire_bytes);

    // Invalid benchmark configs fail closed with sealed receipts.
    BenchConfig bad;
    bad.dim = 2;
    BenchResult br = run_synthetic_task(bad);
    CHECK(br.status == Status::NoDataInvalidConfig);
    CHECK(status_is_nodata(br.status));
    CHECK(verify_receipt(br.receipt));
    bad = BenchConfig();
    bad.rank_cap = 5;
    CHECK(run_synthetic_task(bad).status == Status::NoDataInvalidConfig);
    bad = BenchConfig();
    bad.train_samples = 4; // < dim
    CHECK(run_synthetic_task(bad).status == Status::NoDataInvalidConfig);

    // Guard failures propagate as typed RED from the bank path.
    BenchResult ok_bench = run_bench(SyntheticTask::AlternatingStages,
                                     BenchMode::PerLoopAdapter);
    CHECK(ok_bench.receipt.payload_bytes == ok_bench.wire_bytes);
    CHECK(ok_bench.receipt.param_count == ok_bench.param_count);
}

} // namespace

int main() {
    std::printf("loop_lowrank_modulator prototype tests (SYNTHETIC, classical CPU)\n");
    test_helpers_and_status();
    test_entry_validation_and_budgets();
    test_apply_identity_and_guards();
    test_phase_schedule_and_off();
    test_merge_ema_consensus();
    test_serialization_and_tamper();
    test_synthetic_benchmark();
    std::printf("\n[SUMMARY] passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
