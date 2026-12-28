// Standalone C++17 unit test suite for cyber_llama::kv_arena (R144).
// Deterministic bounded KV/scratch arena allocator. Zero external frameworks.
//
// Covers: config/alignment guards, reserve/commit/free/reuse/coalescing,
// best-fit placement, grow (in-place + relocation) and shrink, compaction with
// live content preservation, OOM/quota/limit/overflow typed fail-closed paths,
// stale/double-free/NODATA handling, determinism/tamper poisoning, and matched
// naive bump + vector controls over synthetic deterministic traces.

#include "cyber_llama/kv_arena.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

using cyber_llama::kv_arena::ArenaCode;
using cyber_llama::kv_arena::ArenaConfig;
using cyber_llama::kv_arena::ArenaOutcome;
using cyber_llama::kv_arena::ArenaOwner;
using cyber_llama::kv_arena::ArenaReceipt;
using cyber_llama::kv_arena::ArenaTelemetry;
using cyber_llama::kv_arena::BlockHandle;
using cyber_llama::kv_arena::BlockInfo;
using cyber_llama::kv_arena::BlockReceipt;
using cyber_llama::kv_arena::CompactionReceipt;
using cyber_llama::kv_arena::FreeReceipt;
using cyber_llama::kv_arena::IntegrityReport;
using cyber_llama::kv_arena::KvArena;
using cyber_llama::kv_arena::ReadReceipt;
using cyber_llama::kv_arena::ReserveReceipt;
using cyber_llama::kv_arena::WriteReceipt;
using cyber_llama::kv_arena::reason_is_nodata;
using cyber_llama::kv_arena::reason_is_red;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = std::string()) {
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

constexpr uint64_t PAGE = 4096;

ArenaOwner O(const char * tenant, const char * session) {
    ArenaOwner o;
    o.tenant = tenant;
    o.session = session;
    return o;
}

ArenaConfig make_cfg(uint64_t pages, uint64_t page = PAGE) {
    ArenaConfig cfg;
    cfg.page_size = page;
    cfg.alignment = 64;
    cfg.capacity_bytes = pages * page;
    cfg.max_block_bytes = 0;
    cfg.max_blocks = 64;
    cfg.default_session_quota_bytes = cfg.capacity_bytes;
    cfg.default_tenant_quota_bytes = cfg.capacity_bytes;
    return cfg;
}

std::vector<uint8_t> pattern_bytes(uint64_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    uint64_t x = seed * 0x9e3779b97f4a7c15ull + 0x123456789abcdefull;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        out[i] = static_cast<uint8_t>((x * 2685821657736338717ull) >> 56);
    }
    return out;
}

bool fill_block(KvArena & arena, BlockHandle h, uint64_t seed, uint64_t len) {
    std::vector<uint8_t> data = pattern_bytes(seed, static_cast<size_t>(len));
    WriteReceipt wr = arena.write(h, 0, data.data(), len);
    return wr.outcome.ok() && wr.bytes_written == len;
}

bool bytes_equal(const std::vector<uint8_t> & a,
                 const std::vector<uint8_t> & b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size()) == 0);
}

bool all_zero(const std::vector<uint8_t> & data, size_t begin, size_t end) {
    if (end > data.size() || begin > end) {
        return false;
    }
    for (size_t i = begin; i < end; ++i) {
        if (data[i] != 0) {
            return false;
        }
    }
    return true;
}

bool is_hex_digest(const std::string & s) {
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

// -----------------------------------------------------------------------------
// 1. Config validation, alignment, reserve/commit/read/write basics
// -----------------------------------------------------------------------------
void test_config_and_basic_lifecycle() {
    std::printf("[SECTION] config guards + alignment + reserve/commit/write/read\n");

    {
        ArenaConfig bad = make_cfg(4);
        bad.page_size = 3000;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
        CHECK(arena.config_status().reason.rfind("RED:invalid-config", 0) == 0);
        ReserveReceipt rr = arena.reserve(O("t", "s"), 1);
        CHECK(rr.outcome.code == ArenaCode::InvalidConfig);
        CHECK(reason_is_red(rr.outcome.reason));
    }
    {
        ArenaConfig bad = make_cfg(4);
        bad.alignment = PAGE * 2;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
    }
    {
        ArenaConfig bad = make_cfg(4);
        bad.capacity_bytes += 1;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
    }
    {
        ArenaConfig bad = make_cfg(4);
        bad.max_block_bytes = bad.capacity_bytes + PAGE;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
    }
    {
        ArenaConfig bad = make_cfg(4);
        bad.max_blocks = 0;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
    }
    {
        ArenaConfig bad = make_cfg(4);
        bad.default_session_quota_bytes = 0;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
    }
    {
        ArenaConfig bad = make_cfg(4);
        bad.capacity_bytes = cyber_llama::kv_arena::kArenaHardMaxCapacityBytes + PAGE;
        KvArena arena(bad);
        CHECK(arena.config_status().code == ArenaCode::InvalidConfig);
        CHECK(arena.telemetry().outcome.code == ArenaCode::InvalidConfig);
    }

    KvArena arena(make_cfg(8));
    CHECK(arena.config_status().ok());

    ReserveReceipt r1 = arena.reserve(O("tenantA", "session1"), 1);
    CHECK(r1.outcome.ok());
    CHECK(r1.offset == 0);
    CHECK(r1.reserved_bytes == PAGE);
    CHECK(r1.handle.id == 1 && r1.handle.generation == 1);
    CHECK(r1.offset % arena.config().alignment == 0);
    CHECK(r1.offset % arena.config().page_size == 0);

    BlockInfo i1 = arena.info(r1.handle);
    CHECK(i1.outcome.ok());
    CHECK(i1.active && !i1.has_data);
    CHECK(i1.reserved_bytes == PAGE && i1.committed_bytes == 0);
    CHECK(i1.owner == "tenantA/session1");

    ReadReceipt uncommitted = arena.read(r1.handle);
    CHECK(uncommitted.outcome.code == ArenaCode::Uncommitted);
    CHECK(uncommitted.outcome.reason == "NODATA:uncommitted");
    CHECK(reason_is_nodata(uncommitted.outcome.reason));
    CHECK(!reason_is_red(uncommitted.outcome.reason));

    BlockReceipt c1 = arena.commit(r1.handle, 100);
    CHECK(c1.outcome.ok());
    CHECK(c1.committed_bytes == PAGE);
    CHECK(c1.offset == 0 && c1.reserved_bytes == PAGE);
    ReadReceipt zeroed = arena.read(r1.handle);
    CHECK(zeroed.outcome.ok());
    CHECK(zeroed.data.size() == PAGE);
    CHECK(all_zero(zeroed.data, 0, PAGE));

    const uint64_t checksum_before = arena.info(r1.handle).content_checksum;
    const char * hello = "hello-arena";
    WriteReceipt w1 = arena.write(r1.handle, 10,
                                  reinterpret_cast<const uint8_t *>(hello), 11);
    CHECK(w1.outcome.ok());
    CHECK(w1.bytes_written == 11);
    CHECK(w1.checksum != checksum_before);
    ReadReceipt rdata = arena.read(r1.handle);
    CHECK(rdata.outcome.ok());
    CHECK(std::memcmp(rdata.data.data() + 10, hello, 11) == 0);

    WriteReceipt out_of_range = arena.write(
        r1.handle, PAGE - 2, reinterpret_cast<const uint8_t *>(hello), 11);
    CHECK(out_of_range.outcome.code == ArenaCode::InvalidArgument);
    CHECK(out_of_range.outcome.reason.find("range") != std::string::npos);

    ReserveReceipt r2 = arena.reserve(O("tenantA", "session2"), PAGE + 1);
    CHECK(r2.outcome.ok());
    CHECK(r2.reserved_bytes == 2 * PAGE);
    CHECK(r2.offset == PAGE);
    CHECK(r2.offset % arena.config().alignment == 0);
    CHECK(r2.offset % arena.config().page_size == 0);

    BlockReceipt too_big_commit = arena.commit(r2.handle, 3 * PAGE);
    CHECK(too_big_commit.outcome.code == ArenaCode::InvalidArgument);
    CHECK(too_big_commit.outcome.reason.find("commit-exceeds-reserved") !=
          std::string::npos);

    // Commit is monotonic/idempotent within committed bytes.
    BlockReceipt c2 = arena.commit(r2.handle, 10);
    CHECK(c2.outcome.ok() && c2.committed_bytes == PAGE);
    BlockReceipt again = arena.commit(r2.handle, 10);
    CHECK(again.outcome.ok() && again.committed_bytes == PAGE);

    CHECK(arena.verify_integrity().outcome.ok());
}

// -----------------------------------------------------------------------------
// 2. Reuse, coalescing, best-fit policy
// -----------------------------------------------------------------------------
void test_reuse_coalescing_best_fit() {
    std::printf("[SECTION] allocation reuse + coalescing + best-fit placement\n");

    KvArena arena(make_cfg(16));
    const ArenaOwner owner = O("tenantA", "session1");
    ReserveReceipt a = arena.reserve(owner, PAGE);       // pages 0
    ReserveReceipt b = arena.reserve(owner, 4 * PAGE);   // pages 1..4
    ReserveReceipt c = arena.reserve(owner, PAGE);       // page 5
    ReserveReceipt d = arena.reserve(owner, 2 * PAGE);   // pages 6..7
    ReserveReceipt e = arena.reserve(owner, PAGE);       // page 8
    CHECK(a.outcome.ok() && b.outcome.ok() && c.outcome.ok());
    CHECK(d.outcome.ok() && e.outcome.ok());
    CHECK(b.offset == 1 * PAGE && c.offset == 5 * PAGE);
    CHECK(d.offset == 6 * PAGE && e.offset == 8 * PAGE);

    CHECK(arena.free(b.handle).outcome.ok());
    CHECK(arena.free(d.handle).outcome.ok());
    ArenaTelemetry t = arena.telemetry();
    CHECK(t.free_extents == 3);
    CHECK(t.free_bytes == 13 * PAGE);
    CHECK(t.largest_free_extent == 7 * PAGE);
    CHECK(t.fragmentation_ppm == 461538);

    // Best-fit picks the exact 2-page hole (D) rather than the 4-page hole (B).
    ReserveReceipt f = arena.reserve(owner, 2 * PAGE);
    CHECK(f.outcome.ok());
    CHECK(f.offset == 6 * PAGE);
    CHECK(f.reserved_bytes == 2 * PAGE);
    CHECK(arena.telemetry().free_extents == 2);
    CHECK(arena.verify_integrity().outcome.ok());

    // Full coalescing after freeing a contiguous set.
    KvArena arena2(make_cfg(8));
    ReserveReceipt x1 = arena2.reserve(owner, PAGE);
    ReserveReceipt x2 = arena2.reserve(owner, PAGE);
    ReserveReceipt x3 = arena2.reserve(owner, PAGE);
    CHECK(x1.outcome.ok() && x2.outcome.ok() && x3.outcome.ok());
    FreeReceipt f1 = arena2.free(x1.handle);
    CHECK(f1.outcome.ok() && f1.free_extents == 2);
    CHECK(arena2.free(x3.handle).outcome.ok());
    CHECK(arena2.telemetry().free_extents == 2);
    FreeReceipt f2 = arena2.free(x2.handle);
    CHECK(f2.outcome.ok());
    CHECK(f2.free_extents == 1);
    CHECK(f2.released_bytes == PAGE);
    CHECK(f2.largest_free_extent == 8 * PAGE);
    CHECK(arena2.telemetry().free_bytes == 8 * PAGE);
    CHECK(arena2.telemetry().fragmentation_ppm == 0);

    // The whole coalesced span is reusable as one 8-page block.
    ReserveReceipt full = arena2.reserve(owner, 8 * PAGE);
    CHECK(full.outcome.ok());
    CHECK(full.offset == 0);
    CHECK(full.reserved_bytes == 8 * PAGE);
    CHECK(arena2.telemetry().free_extents == 0);
    CHECK(arena2.telemetry().occupancy_ppm == 1000000);
}

// -----------------------------------------------------------------------------
// 3. grow (in-place + relocation) and shrink
// -----------------------------------------------------------------------------
void test_grow_shrink() {
    std::printf("[SECTION] grow in-place/relocation + shrink + rollback on failure\n");

    {
        KvArena arena(make_cfg(6));
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt a = arena.reserve(owner, PAGE);
        ReserveReceipt b = arena.reserve(owner, PAGE);
        CHECK(a.outcome.ok() && b.outcome.ok());
        CHECK(arena.commit(a.handle, PAGE).outcome.ok());
        CHECK(fill_block(arena, a.handle, 11, PAGE));
        CHECK(arena.free(b.handle).outcome.ok());

        std::vector<uint8_t> before = arena.read(a.handle).data;
        BlockReceipt g = arena.grow(a.handle, 2 * PAGE - 17);
        CHECK(g.outcome.ok());
        CHECK(!g.relocated);
        CHECK(g.offset == 0);
        CHECK(g.old_offset == 0);
        CHECK(g.reserved_bytes == 2 * PAGE);
        CHECK(g.committed_bytes == 2 * PAGE);
        CHECK(g.charge_delta == PAGE);
        ReadReceipt after = arena.read(a.handle);
        CHECK(after.outcome.ok() && after.data.size() == 2 * PAGE);
        CHECK(std::memcmp(after.data.data(), before.data(), PAGE) == 0);
        CHECK(all_zero(after.data, PAGE, 2 * PAGE));

        std::vector<uint8_t> p2 = pattern_bytes(12, PAGE);
        CHECK(arena.write(a.handle, PAGE, p2.data(), PAGE).outcome.ok());
        std::vector<uint8_t> full_before_shrink = arena.read(a.handle).data;

        BlockReceipt sh = arena.shrink(a.handle, PAGE);
        CHECK(sh.outcome.ok());
        CHECK(sh.committed_bytes == PAGE);
        CHECK(sh.reserved_bytes == 2 * PAGE);
        std::vector<uint8_t> shrunk = arena.read(a.handle).data;
        CHECK(shrunk.size() == PAGE);
        CHECK(std::memcmp(shrunk.data(), before.data(), PAGE) == 0);

        // Re-commit within the retained reservation zero-fills the tail.
        BlockReceipt rec = arena.commit(a.handle, 2 * PAGE);
        CHECK(rec.outcome.ok() && rec.committed_bytes == 2 * PAGE);
        std::vector<uint8_t> recommitted = arena.read(a.handle).data;
        CHECK(recommitted.size() == 2 * PAGE);
        CHECK(std::memcmp(recommitted.data(), before.data(), PAGE) == 0);
        CHECK(all_zero(recommitted, PAGE, 2 * PAGE));

        BlockReceipt sh0 = arena.shrink(a.handle, 0);
        CHECK(sh0.outcome.ok() && sh0.committed_bytes == 0);
        ReadReceipt none = arena.read(a.handle);
        CHECK(none.outcome.code == ArenaCode::Uncommitted);

        BlockReceipt bad_shrink = arena.shrink(a.handle, PAGE);
        CHECK(bad_shrink.outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.verify_integrity().outcome.ok());
    }

    {
        // Relocation: C sits before live D, so grow(C) cannot extend in place.
        KvArena arena(make_cfg(6));
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt a = arena.reserve(owner, PAGE);
        ReserveReceipt b = arena.reserve(owner, PAGE);
        ReserveReceipt c = arena.reserve(owner, PAGE);
        ReserveReceipt d = arena.reserve(owner, PAGE);
        CHECK(a.outcome.ok() && b.outcome.ok() && c.outcome.ok() && d.outcome.ok());
        CHECK(arena.commit(c.handle, PAGE).outcome.ok());
        CHECK(fill_block(arena, c.handle, 33, PAGE));
        CHECK(arena.commit(d.handle, PAGE).outcome.ok());
        CHECK(fill_block(arena, d.handle, 44, PAGE));
        const std::vector<uint8_t> c_before = arena.read(c.handle).data;
        const std::vector<uint8_t> d_before = arena.read(d.handle).data;
        CHECK(arena.free(a.handle).outcome.ok());
        CHECK(arena.free(b.handle).outcome.ok());

        BlockReceipt g = arena.grow(c.handle, 2 * PAGE - 3);
        CHECK(g.outcome.ok());
        CHECK(g.relocated);
        CHECK(g.old_offset == 2 * PAGE);
        CHECK(g.offset == 0);
        CHECK(g.reserved_bytes == 2 * PAGE);
        CHECK(g.committed_bytes == 2 * PAGE);
        CHECK(g.charge_delta == PAGE);
        ReadReceipt c_after = arena.read(c.handle);
        CHECK(c_after.outcome.ok());
        CHECK(c_after.data.size() == 2 * PAGE);
        CHECK(std::memcmp(c_after.data.data(), c_before.data(), PAGE) == 0);
        CHECK(all_zero(c_after.data, PAGE, 2 * PAGE));
        BlockInfo ci = arena.info(c.handle);
        CHECK(ci.outcome.ok() && ci.offset == 0);
        BlockInfo di = arena.info(d.handle);
        CHECK(di.outcome.ok() && di.offset == 3 * PAGE);
        CHECK(bytes_equal(arena.read(d.handle).data, d_before));
        CHECK(arena.verify_integrity().outcome.ok());
    }

    {
        // Failed growth must leave the block untouched.
        KvArena arena(make_cfg(4));
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt a = arena.reserve(owner, PAGE);
        ReserveReceipt b = arena.reserve(owner, PAGE);
        ReserveReceipt c = arena.reserve(owner, PAGE);
        ReserveReceipt d = arena.reserve(owner, PAGE);
        CHECK(a.outcome.ok() && b.outcome.ok() && c.outcome.ok() && d.outcome.ok());
        CHECK(arena.free(d.handle).outcome.ok()); // 1-page hole after active C
        CHECK(arena.commit(a.handle, PAGE).outcome.ok());
        CHECK(fill_block(arena, a.handle, 55, PAGE));
        const std::vector<uint8_t> before = arena.read(a.handle).data;
        const BlockInfo info_before = arena.info(a.handle);
        const std::string digest_before = arena.state_digest();

        BlockReceipt oom = arena.grow(a.handle, 2 * PAGE);
        CHECK(oom.outcome.code == ArenaCode::OutOfMemory);
        CHECK(oom.outcome.reason == "RED:oom:fragmented");
        BlockInfo info_a = arena.info(a.handle);
        CHECK(info_a.outcome.ok());
        CHECK(info_a.offset == 0 && info_a.reserved_bytes == PAGE &&
              info_a.committed_bytes == PAGE);
        CHECK(bytes_equal(arena.read(a.handle).data, before));
        // Only the grow failure counters changed, not block metadata/content.
        CHECK(arena.info(a.handle).content_checksum ==
              info_before.content_checksum);
        CHECK(digest_before.size() == 64);
    }

    {
        // Quota failure on grow leaves the block untouched.
        ArenaConfig cfg = make_cfg(6);
        cfg.default_session_quota_bytes = 2 * PAGE;
        cfg.default_tenant_quota_bytes = 2 * PAGE;
        KvArena arena(cfg);
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt a = arena.reserve(owner, PAGE);
        CHECK(a.outcome.ok());
        CHECK(arena.commit(a.handle, PAGE).outcome.ok());
        CHECK(fill_block(arena, a.handle, 66, PAGE));
        const std::vector<uint8_t> before = arena.read(a.handle).data;
        BlockReceipt q = arena.grow(a.handle, 3 * PAGE);
        CHECK(q.outcome.code == ArenaCode::QuotaExceeded);
        CHECK(q.outcome.reason == "RED:quota-exceeded:session");
        BlockInfo info_a = arena.info(a.handle);
        CHECK(info_a.outcome.ok() && info_a.reserved_bytes == PAGE &&
              info_a.committed_bytes == PAGE);
        CHECK(bytes_equal(arena.read(a.handle).data, before));
        CHECK(arena.telemetry().quota_rejections == 1);

        BlockReceipt too_small = arena.grow(a.handle, PAGE);
        CHECK(too_small.outcome.code == ArenaCode::InvalidArgument);
        CHECK(too_small.outcome.reason.find("not-growth") != std::string::npos);
    }
}

// -----------------------------------------------------------------------------
// 4. Fragmentation telemetry, compaction, live content/offset preservation
// -----------------------------------------------------------------------------
void test_fragmentation_compaction() {
    std::printf("[SECTION] fragmentation telemetry + compaction integrity\n");

    KvArena arena(make_cfg(6));
    const ArenaOwner owner = O("tenantA", "session1");
    ReserveReceipt a = arena.reserve(owner, PAGE);
    ReserveReceipt b = arena.reserve(owner, PAGE);
    ReserveReceipt c = arena.reserve(owner, PAGE);
    ReserveReceipt d = arena.reserve(owner, PAGE);
    ReserveReceipt e = arena.reserve(owner, PAGE);
    ReserveReceipt f = arena.reserve(owner, PAGE);
    CHECK(a.outcome.ok() && b.outcome.ok() && c.outcome.ok());
    CHECK(d.outcome.ok() && e.outcome.ok() && f.outcome.ok());
    for (const auto & pr : {a, b, c, d, e, f}) {
        CHECK(arena.commit(pr.handle, PAGE).outcome.ok());
    }
    CHECK(fill_block(arena, a.handle, 101, PAGE));
    CHECK(fill_block(arena, b.handle, 102, PAGE));
    CHECK(fill_block(arena, c.handle, 103, PAGE));
    CHECK(fill_block(arena, d.handle, 104, PAGE));
    CHECK(fill_block(arena, e.handle, 105, PAGE));
    CHECK(fill_block(arena, f.handle, 106, PAGE));
    const std::vector<uint8_t> a_bytes = arena.read(a.handle).data;
    const std::vector<uint8_t> c_bytes = arena.read(c.handle).data;
    const std::vector<uint8_t> e_bytes = arena.read(e.handle).data;
    const std::vector<uint8_t> f_bytes = arena.read(f.handle).data;

    CHECK(arena.free(b.handle).outcome.ok());
    CHECK(arena.free(d.handle).outcome.ok());
    ArenaTelemetry pre = arena.telemetry();
    CHECK(pre.free_extents == 2);
    CHECK(pre.free_bytes == 2 * PAGE);
    CHECK(pre.largest_free_extent == PAGE);
    CHECK(pre.fragmentation_ppm == 500000);
    CHECK(pre.committed_bytes == 4 * PAGE);
    CHECK(pre.reserved_bytes == 4 * PAGE);
    CHECK(pre.active_blocks == 4);
    CHECK(pre.committed_blocks == 4);
    CHECK(pre.peak_reserved_bytes == 6 * PAGE);

    // Fragmented allocation of 2 pages fails despite 2 free pages total.
    ReserveReceipt oom = arena.reserve(owner, 2 * PAGE);
    CHECK(oom.outcome.code == ArenaCode::OutOfMemory);
    CHECK(oom.outcome.reason == "RED:oom:fragmented");

    const std::string digest_before = arena.state_digest();
    CompactionReceipt comp = arena.compact();
    CHECK(comp.outcome.ok());
    CHECK(comp.blocks_moved == 3);
    CHECK(comp.bytes_copied == 3 * PAGE);
    CHECK(comp.moves.size() == 3);
    CHECK(comp.moves[0].id == 3);
    CHECK(comp.moves[0].old_offset == 2 * PAGE);
    CHECK(comp.moves[0].new_offset == PAGE);
    CHECK(comp.moves[1].id == 5);
    CHECK(comp.moves[1].old_offset == 4 * PAGE);
    CHECK(comp.moves[1].new_offset == 2 * PAGE);
    CHECK(comp.moves[2].id == 6);
    CHECK(comp.moves[2].old_offset == 5 * PAGE);
    CHECK(comp.moves[2].new_offset == 3 * PAGE);
    CHECK(comp.moves[0].reserved_bytes == PAGE);
    CHECK(comp.moves[0].copied_bytes == PAGE);
    CHECK(comp.free_extents_before == 2);
    CHECK(comp.free_extents_after == 1);
    CHECK(comp.free_bytes_after == 2 * PAGE);
    CHECK(is_hex_digest(comp.digest_before));
    CHECK(is_hex_digest(comp.digest_after));
    CHECK(comp.digest_before == digest_before);
    CHECK(comp.digest_after != comp.digest_before);

    // Handles stay valid; offsets are updated coherently; contents preserved.
    BlockInfo ai = arena.info(a.handle);
    BlockInfo ci = arena.info(c.handle);
    BlockInfo ei = arena.info(e.handle);
    BlockInfo fi = arena.info(f.handle);
    CHECK(ai.outcome.ok() && ai.offset == 0);
    CHECK(ci.outcome.ok() && ci.offset == PAGE);
    CHECK(ei.outcome.ok() && ei.offset == 2 * PAGE);
    CHECK(fi.outcome.ok() && fi.offset == 3 * PAGE);
    CHECK(bytes_equal(arena.read(a.handle).data, a_bytes));
    CHECK(bytes_equal(arena.read(c.handle).data, c_bytes));
    CHECK(bytes_equal(arena.read(e.handle).data, e_bytes));
    CHECK(bytes_equal(arena.read(f.handle).data, f_bytes));
    ArenaTelemetry post = arena.telemetry();
    CHECK(post.free_extents == 1);
    CHECK(post.free_bytes == 2 * PAGE);
    CHECK(post.fragmentation_ppm == 0);
    CHECK(post.blocks_moved_total == 3);
    CHECK(post.bytes_compacted_total == 3 * PAGE);
    CHECK(arena.verify_integrity().outcome.ok());

    ReserveReceipt big = arena.reserve(owner, 2 * PAGE);
    CHECK(big.outcome.ok());
    CHECK(big.offset == 4 * PAGE);
    CHECK(big.reserved_bytes == 2 * PAGE);

    // Compaction also moves reserved-only blocks without inventing data.
    KvArena arena2(make_cfg(6));
    ReserveReceipt r1 = arena2.reserve(owner, PAGE);
    ReserveReceipt r2 = arena2.reserve(owner, PAGE);
    ReserveReceipt r3 = arena2.reserve(owner, PAGE);
    CHECK(r1.outcome.ok() && r2.outcome.ok() && r3.outcome.ok());
    CHECK(arena2.commit(r3.handle, PAGE).outcome.ok());
    CHECK(fill_block(arena2, r3.handle, 303, PAGE));
    const std::vector<uint8_t> r3_bytes = arena2.read(r3.handle).data;
    CHECK(arena2.free(r1.handle).outcome.ok());
    CompactionReceipt comp2 = arena2.compact();
    CHECK(comp2.outcome.ok());
    CHECK(comp2.blocks_moved == 2); // r2 (reserved) and r3 (committed)
    BlockInfo r2i = arena2.info(r2.handle);
    BlockInfo r3i = arena2.info(r3.handle);
    CHECK(r2i.outcome.ok() && r2i.offset == 0 && r2i.reserved_bytes == PAGE &&
          !r2i.has_data);
    CHECK(r3i.outcome.ok() && r3i.offset == PAGE && r3i.has_data);
    CHECK(bytes_equal(arena2.read(r3.handle).data, r3_bytes));
    CHECK(arena2.verify_integrity().outcome.ok());
}

// -----------------------------------------------------------------------------
// 5. OOM / quota / limit / overflow / invalid argument fail-closed
// -----------------------------------------------------------------------------
void test_oom_quota_limits() {
    std::printf("[SECTION] OOM/quota/limit/overflow typed fail-closed\n");

    {
        ArenaConfig cfg = make_cfg(2);
        cfg.default_session_quota_bytes = 4 * PAGE;
        cfg.default_tenant_quota_bytes = 4 * PAGE;
        KvArena arena(cfg);
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt r = arena.reserve(owner, 2 * PAGE);
        CHECK(r.outcome.ok());
        ReserveReceipt oom = arena.reserve(owner, PAGE);
        CHECK(oom.outcome.code == ArenaCode::OutOfMemory);
        CHECK(oom.outcome.reason == "RED:oom:capacity");
        CHECK(reason_is_red(oom.outcome.reason));
        ArenaTelemetry t = arena.telemetry();
        CHECK(t.oom_rejections == 1 && t.failed_allocations == 1);
        CHECK(t.reserved_bytes == 2 * PAGE);
        CHECK(arena.free(r.handle).outcome.ok());
        CHECK(arena.reserve(owner, 2 * PAGE).outcome.ok());
    }

    {
        // Fragmented OOM then compact then success.
        KvArena arena(make_cfg(4));
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt b1 = arena.reserve(owner, PAGE);
        ReserveReceipt b2 = arena.reserve(owner, PAGE);
        ReserveReceipt b3 = arena.reserve(owner, PAGE);
        ReserveReceipt b4 = arena.reserve(owner, PAGE);
        CHECK(b1.outcome.ok() && b2.outcome.ok() && b3.outcome.ok() && b4.outcome.ok());
        CHECK(arena.free(b2.handle).outcome.ok());
        CHECK(arena.free(b4.handle).outcome.ok());
        ReserveReceipt frag = arena.reserve(owner, 2 * PAGE);
        CHECK(frag.outcome.code == ArenaCode::OutOfMemory);
        CHECK(frag.outcome.reason == "RED:oom:fragmented");
        CHECK(arena.compact().outcome.ok());
        ReserveReceipt ok = arena.reserve(owner, 2 * PAGE);
        CHECK(ok.outcome.ok());
        CHECK(ok.offset == 2 * PAGE);
    }

    {
        // Session quota vs tenant quota + overrides.
        ArenaConfig cfg = make_cfg(8);
        cfg.default_session_quota_bytes = 2 * PAGE;
        cfg.default_tenant_quota_bytes = 4 * PAGE;
        KvArena arena(cfg);
        const ArenaOwner a1 = O("tenantA", "s1");
        const ArenaOwner a2 = O("tenantA", "s2");
        const ArenaOwner b1 = O("tenantB", "s1");
        ReserveReceipt r1 = arena.reserve(a1, 2 * PAGE);
        CHECK(r1.outcome.ok());
        ReserveReceipt q_s = arena.reserve(a1, PAGE);
        CHECK(q_s.outcome.code == ArenaCode::QuotaExceeded);
        CHECK(q_s.outcome.reason == "RED:quota-exceeded:session");
        CHECK(arena.owner_usage(a1).session_used == 2 * PAGE);
        CHECK(arena.telemetry().quota_rejections == 1);

        ReserveReceipt other_session = arena.reserve(a2, PAGE);
        CHECK(other_session.outcome.ok());
        ReserveReceipt other_session_q = arena.reserve(a2, 2 * PAGE);
        CHECK(other_session_q.outcome.code == ArenaCode::QuotaExceeded);
        CHECK(other_session_q.outcome.reason == "RED:quota-exceeded:session");

        // tenantA usage is 3 pages; tenant quota is 4 pages, so 1 page fits.
        ReserveReceipt tenant_fit = arena.reserve(a2, PAGE);
        CHECK(tenant_fit.outcome.ok());
        CHECK(arena.set_session_quota(a2, 4 * PAGE).ok());
        ReserveReceipt tenant_q = arena.reserve(a2, PAGE);
        CHECK(tenant_q.outcome.code == ArenaCode::QuotaExceeded);
        CHECK(tenant_q.outcome.reason == "RED:quota-exceeded:tenant");
        ReserveReceipt other_tenant = arena.reserve(b1, PAGE);
        CHECK(other_tenant.outcome.ok());

        // Per-owner overrides (lowering below usage is allowed; future growth fails).
        CHECK(arena.set_session_quota(a1, PAGE).ok());
        CHECK(arena.owner_usage(a1).session_quota == PAGE);
        CHECK(arena.owner_usage(a1).session_used == 2 * PAGE);
        CHECK(arena.set_session_quota(a1, 0).code == ArenaCode::InvalidArgument);
        CHECK(arena.set_tenant_quota("tenantB", 2 * PAGE).ok());
        CHECK(arena.owner_usage(b1).tenant_quota == 2 * PAGE);
        CHECK(arena.set_tenant_quota("", PAGE).code == ArenaCode::InvalidArgument);
        CHECK(arena.set_tenant_quota("bad/tenant", PAGE).code ==
              ArenaCode::InvalidArgument);
        CHECK(arena.set_session_quota(O("", "s"), PAGE).code ==
              ArenaCode::InvalidArgument);
        CHECK(arena.owner_usage(O("", "s")).outcome.code == ArenaCode::InvalidArgument);
    }

    {
        // Max block size + max blocks.
        ArenaConfig cfg = make_cfg(4);
        cfg.max_block_bytes = PAGE;
        cfg.max_blocks = 2;
        KvArena arena(cfg);
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt too_big = arena.reserve(owner, PAGE + 1);
        CHECK(too_big.outcome.code == ArenaCode::LimitExceeded);
        CHECK(too_big.outcome.reason == "RED:limit-exceeded:block-size");
        ReserveReceipt r1 = arena.reserve(owner, PAGE);
        ReserveReceipt r2 = arena.reserve(owner, PAGE);
        CHECK(r1.outcome.ok() && r2.outcome.ok());
        ReserveReceipt r3 = arena.reserve(owner, PAGE);
        CHECK(r3.outcome.code == ArenaCode::LimitExceeded);
        CHECK(r3.outcome.reason == "RED:limit-exceeded:blocks");
        CHECK(arena.free(r1.handle).outcome.ok());
        ReserveReceipt reused = arena.reserve(owner, PAGE);
        CHECK(reused.outcome.ok());
        CHECK(reused.handle.id == r1.handle.id);
        CHECK(reused.handle.generation == r1.handle.generation + 1);
        CHECK(arena.verify_integrity().outcome.ok());
    }

    {
        // Overflow, zero sizes, malformed owners.
        KvArena arena(make_cfg(4));
        const ArenaOwner owner = O("t", "s");
        ReserveReceipt ov = arena.reserve(owner, std::numeric_limits<uint64_t>::max());
        CHECK(ov.outcome.code == ArenaCode::Overflow);
        CHECK(ov.outcome.reason == "RED:overflow:size");
        ReserveReceipt ov2 = arena.reserve(
            owner, std::numeric_limits<uint64_t>::max() - PAGE + 2);
        CHECK(ov2.outcome.code == ArenaCode::Overflow);
        ReserveReceipt zero = arena.reserve(owner, 0);
        CHECK(zero.outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.reserve(O("", "s"), PAGE).outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.reserve(O("t", ""), PAGE).outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.reserve(O("t/x", "s"), PAGE).outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.reserve(O("t", "s/x"), PAGE).outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.reserve(O("t\nx", "s"), PAGE).outcome.code == ArenaCode::InvalidArgument);
        std::string long_name(129, 'a');
        CHECK(arena.reserve(O(long_name.c_str(), "s"), PAGE).outcome.code ==
              ArenaCode::InvalidArgument);
        ReserveReceipt r = arena.reserve(owner, PAGE);
        CHECK(r.outcome.ok());
        CHECK(arena.commit(r.handle, std::numeric_limits<uint64_t>::max()).outcome.code ==
              ArenaCode::Overflow);
        CHECK(arena.commit(r.handle, 0).outcome.code == ArenaCode::InvalidArgument);
        CHECK(arena.grow(r.handle, std::numeric_limits<uint64_t>::max() - PAGE + 2).outcome.code ==
              ArenaCode::Overflow);
        CHECK(arena.write(r.handle, 0, nullptr, 1).outcome.code ==
              ArenaCode::InvalidArgument);
        const uint8_t b = 7;
        CHECK(arena.write(r.handle, 0, &b, 1).outcome.code ==
              ArenaCode::InvalidArgument); // no committed bytes yet
        CHECK(arena.commit(r.handle, 1).outcome.ok());
        CHECK(arena.write(r.handle, 0, &b, 1).outcome.ok());
    }
}

// -----------------------------------------------------------------------------
// 6. Stale handles, double free, NODATA
// -----------------------------------------------------------------------------
void test_stale_double_free_nodata() {
    std::printf("[SECTION] stale handle + double-free + NODATA\n");

    KvArena arena(make_cfg(4));
    const ArenaOwner owner = O("tenantA", "session1");
    ReserveReceipt r1 = arena.reserve(owner, PAGE);
    CHECK(r1.outcome.ok());
    const BlockHandle stale_handle = r1.handle;
    FreeReceipt fr = arena.free(r1.handle);
    CHECK(fr.outcome.ok());

    FreeReceipt df = arena.free(stale_handle);
    CHECK(df.outcome.code == ArenaCode::DoubleFree);
    CHECK(df.outcome.reason == "RED:double-free");
    CHECK(reason_is_red(df.outcome.reason));
    CHECK(arena.telemetry().double_free_rejects == 1);

    BlockInfo freed_info = arena.info(stale_handle);
    CHECK(freed_info.outcome.code == ArenaCode::NotFound);
    CHECK(freed_info.outcome.reason == "NODATA:not-found");
    CHECK(reason_is_nodata(freed_info.outcome.reason));

    ReadReceipt freed_read = arena.read(stale_handle);
    CHECK(freed_read.outcome.code == ArenaCode::DoubleFree);
    BlockReceipt freed_commit = arena.commit(stale_handle, PAGE);
    CHECK(freed_commit.outcome.code == ArenaCode::DoubleFree);

    ReserveReceipt r2 = arena.reserve(owner, PAGE);
    CHECK(r2.outcome.ok());
    CHECK(r2.handle.id == stale_handle.id);
    CHECK(r2.handle.generation == stale_handle.generation + 1);

    // Old handle is now stale even though the slot is live again.
    BlockInfo old_info = arena.info(stale_handle);
    CHECK(old_info.outcome.code == ArenaCode::StaleHandle);
    CHECK(old_info.outcome.reason == "RED:stale-handle");
    CHECK(arena.free(stale_handle).outcome.code == ArenaCode::StaleHandle);
    CHECK(arena.telemetry().stale_handle_rejects == 1);
    const uint8_t b = 1;
    CHECK(arena.write(stale_handle, 0, &b, 1).outcome.code ==
          ArenaCode::StaleHandle);
    CHECK(arena.commit(stale_handle, PAGE).outcome.code ==
          ArenaCode::StaleHandle);
    CHECK(arena.grow(stale_handle, PAGE * 2).outcome.code ==
          ArenaCode::StaleHandle);
    CHECK(arena.shrink(stale_handle, 1).outcome.code ==
          ArenaCode::StaleHandle);
    CHECK(arena.telemetry().stale_handle_rejects == 5);

    BlockHandle zero_id{0, 1};
    CHECK(arena.info(zero_id).outcome.code == ArenaCode::InvalidHandle);
    BlockHandle too_big{9999, 1};
    CHECK(arena.info(too_big).outcome.code == ArenaCode::InvalidHandle);
    CHECK(arena.free(BlockHandle{r2.handle.id, 0}).outcome.code ==
          ArenaCode::InvalidHandle);

    // Double-free of a never-reused slot still rejects.
    CHECK(arena.commit(r2.handle, PAGE).outcome.ok());
    CHECK(arena.free(r2.handle).outcome.ok());
    CHECK(arena.free(r2.handle).outcome.code == ArenaCode::DoubleFree);
    CHECK(arena.telemetry().double_free_rejects == 3);
    CHECK(arena.verify_integrity().outcome.ok());
}

// -----------------------------------------------------------------------------
// 7. Determinism, digest/receipt, tamper poisoning
// -----------------------------------------------------------------------------
void run_deterministic_trace(KvArena & arena) {
    const ArenaOwner a = O("tenantA", "s1");
    const ArenaOwner b = O("tenantB", "s2");
    ReserveReceipt r1 = arena.reserve(a, 2 * PAGE);
    CHECK(r1.outcome.ok());
    CHECK(arena.commit(r1.handle, 2 * PAGE).outcome.ok());
    CHECK(fill_block(arena, r1.handle, 1, 2 * PAGE));
    ReserveReceipt r2 = arena.reserve(b, PAGE);
    CHECK(r2.outcome.ok());
    CHECK(arena.commit(r2.handle, PAGE).outcome.ok());
    CHECK(fill_block(arena, r2.handle, 2, PAGE));
    ReserveReceipt r3 = arena.reserve(a, 3 * PAGE);
    CHECK(r3.outcome.ok());
    CHECK(arena.commit(r3.handle, PAGE).outcome.ok());
    CHECK(fill_block(arena, r3.handle, 3, PAGE));
    std::vector<uint8_t> tail = pattern_bytes(9, 8);
    WriteReceipt out_of_range = arena.write(r3.handle, PAGE - 4, tail.data(), 8);
    CHECK(out_of_range.outcome.code == ArenaCode::InvalidArgument);
    CHECK(arena.free(r2.handle).outcome.ok());
    CHECK(arena.shrink(r3.handle, 0).outcome.ok());
    CHECK(arena.grow(r3.handle, 4 * PAGE - 5).outcome.ok());
    CHECK(fill_block(arena, r3.handle, 4, PAGE));
    // Deliberate typed fragmentation OOM recorded in the trace.
    ReserveReceipt bad = arena.reserve(a, 4 * PAGE);
    CHECK(bad.outcome.code == ArenaCode::OutOfMemory);
    CHECK(bad.outcome.reason == "RED:oom:fragmented");
    CHECK(arena.compact().outcome.ok());
    ReserveReceipt r4 = arena.reserve(b, PAGE);
    CHECK(r4.outcome.ok());
    CHECK(arena.commit(r4.handle, PAGE).outcome.ok());
    CHECK(fill_block(arena, r4.handle, 5, PAGE));
    CHECK(arena.verify_integrity().outcome.ok());
}

void test_determinism_and_tamper() {
    std::printf("[SECTION] deterministic receipts/digests + tamper fail-closed\n");

    KvArena a1(make_cfg(10));
    KvArena a2(make_cfg(10));
    run_deterministic_trace(a1);
    run_deterministic_trace(a2);
    ArenaReceipt r1 = a1.receipt();
    ArenaReceipt r2 = a2.receipt();
    CHECK(r1.outcome.ok() && r2.outcome.ok());
    CHECK(is_hex_digest(r1.state_digest));
    CHECK(is_hex_digest(r1.trace_digest));
    CHECK(r1.state_digest == r2.state_digest);
    CHECK(r1.trace_digest == r2.trace_digest);
    CHECK(r1.reserved_bytes == r2.reserved_bytes);
    CHECK(r1.committed_bytes == r2.committed_bytes);
    CHECK(r1.active_blocks == r2.active_blocks);
    CHECK(r1.free_extents == r2.free_extents);
    CHECK(r1.peak_reserved_bytes == r2.peak_reserved_bytes);
    CHECK(r1.failed_allocations == r2.failed_allocations);
    CHECK(r1.quota_rejections == r2.quota_rejections);
    CHECK(a1.state_digest() == a2.state_digest());
    CHECK(a1.trace_digest() == a2.trace_digest());

    // A content change changes the state digest deterministically.
    const std::string before_write = a1.state_digest();
    const uint8_t one = 0x5a;
    BlockHandle some{1, 1};
    CHECK(a1.write(some, 0, &one, 1).outcome.ok());
    CHECK(a1.state_digest() != before_write);

    // Tamper detection and fail-closed poisoning.
    KvArena clean(make_cfg(4));
    const ArenaOwner owner = O("tenantA", "session1");
    ReserveReceipt r = clean.reserve(owner, PAGE);
    CHECK(r.outcome.ok());
    CHECK(clean.commit(r.handle, PAGE).outcome.ok());
    CHECK(fill_block(clean, r.handle, 77, PAGE));
    IntegrityReport good = clean.verify_integrity();
    CHECK(good.outcome.ok());
    CHECK(good.active_blocks == 1);
    CHECK(good.bytes_checked == PAGE);
    const std::string clean_digest = clean.state_digest();
    CHECK(is_hex_digest(clean_digest));
    CHECK(!clean.debug_flip_backing_byte(clean.config().capacity_bytes, 0x01));
    CHECK(clean.debug_flip_backing_byte(r.offset + 17, 0x01));

    IntegrityReport bad = clean.verify_integrity();
    CHECK(bad.outcome.code == ArenaCode::Tamper);
    CHECK(bad.outcome.reason == "RED:tamper");
    CHECK(bad.tamper_events == 1);
    CHECK(clean.state_digest() != clean_digest);
    ArenaTelemetry tt = clean.telemetry();
    CHECK(tt.poisoned && tt.outcome.code == ArenaCode::Tamper);
    CHECK(tt.tamper_events == 1);

    // Every mutation/data path is poisoned; queries still report tamper state.
    CHECK(clean.reserve(owner, PAGE).outcome.code == ArenaCode::Tamper);
    CHECK(clean.commit(r.handle, PAGE).outcome.code == ArenaCode::Tamper);
    CHECK(clean.grow(r.handle, PAGE * 2).outcome.code == ArenaCode::Tamper);
    CHECK(clean.shrink(r.handle, 1).outcome.code == ArenaCode::Tamper);
    CHECK(clean.free(r.handle).outcome.code == ArenaCode::Tamper);
    CHECK(clean.write(r.handle, 0, &one, 1).outcome.code == ArenaCode::Tamper);
    CHECK(clean.read(r.handle).outcome.code == ArenaCode::Tamper);
    CHECK(clean.compact().outcome.code == ArenaCode::Tamper);
    CHECK(clean.set_session_quota(owner, PAGE).code == ArenaCode::Tamper);
    CHECK(clean.verify_integrity().outcome.code == ArenaCode::Tamper);
    CHECK(clean.telemetry().tamper_events == 2);
    CHECK(clean.receipt().outcome.code == ArenaCode::Tamper);
}

// -----------------------------------------------------------------------------
// 8. Matched naive bump + vector control on synthetic deterministic trace
// -----------------------------------------------------------------------------
struct BumpControl {
    uint64_t capacity = 0;
    uint64_t page = 0;
    uint64_t cursor = 0;
    uint64_t peak = 0;
    uint64_t allocations = 0;
    uint64_t oom = 0;

    uint64_t allocate(uint64_t bytes) {
        const uint64_t aligned = ((bytes + page - 1) / page) * page;
        if (aligned > capacity - cursor) {
            ++oom;
            return std::numeric_limits<uint64_t>::max();
        }
        const uint64_t off = cursor;
        cursor += aligned;
        ++allocations;
        if (cursor > peak) {
            peak = cursor;
        }
        return off;
    }
};

enum class CtlStatus { Ok, Invalid, Stale, DoubleFree };

struct VectorControl {
    struct Slot {
        bool used = false;
        bool active = false;
        uint32_t generation = 0;
        uint64_t reserved = 0;
        uint64_t committed = 0;
        std::vector<uint8_t> data;
    };
    std::vector<Slot> slots;

    CtlStatus validate(BlockHandle h, uint32_t & idx) const {
        if (h.id == 0 || h.generation == 0 || h.id > slots.size()) {
            return CtlStatus::Invalid;
        }
        const Slot & s = slots[h.id - 1];
        if (!s.used) {
            return CtlStatus::Invalid;
        }
        if (s.generation != h.generation) {
            return CtlStatus::Stale;
        }
        if (!s.active) {
            return CtlStatus::DoubleFree;
        }
        idx = h.id - 1;
        return CtlStatus::Ok;
    }

    BlockHandle reserve(uint64_t reserved) {
        BlockHandle h;
        size_t reuse = slots.size();
        bool append = false;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].used && !slots[i].active &&
                slots[i].generation < std::numeric_limits<uint32_t>::max()) {
                reuse = i;
                break;
            }
        }
        if (reuse == slots.size()) {
            append = true;
        }
        if (append) {
            Slot s;
            s.used = true;
            s.active = true;
            s.generation = 1;
            s.reserved = reserved;
            s.committed = 0;
            s.data.assign(static_cast<size_t>(reserved), 0);
            slots.push_back(s);
            h.id = static_cast<uint32_t>(slots.size());
            h.generation = 1;
        } else {
            Slot & s = slots[reuse];
            s.used = true;
            s.active = true;
            s.generation += 1;
            s.reserved = reserved;
            s.committed = 0;
            s.data.assign(static_cast<size_t>(reserved), 0);
            h.id = static_cast<uint32_t>(reuse + 1);
            h.generation = s.generation;
        }
        return h;
    }

    CtlStatus commit(BlockHandle h, uint64_t bytes, uint64_t page) {
        uint32_t idx = 0;
        CtlStatus st = validate(h, idx);
        if (st != CtlStatus::Ok) {
            return st;
        }
        Slot & s = slots[idx];
        const uint64_t target = ((bytes + page - 1) / page) * page;
        if (target > s.reserved) {
            return CtlStatus::Invalid;
        }
        if (target > s.committed) {
            // data already zero beyond committed
            s.committed = target;
        }
        return CtlStatus::Ok;
    }

    CtlStatus write(BlockHandle h, uint64_t offset,
                    const std::vector<uint8_t> & bytes) {
        uint32_t idx = 0;
        CtlStatus st = validate(h, idx);
        if (st != CtlStatus::Ok) {
            return st;
        }
        Slot & s = slots[idx];
        if (offset > s.committed || bytes.size() > s.committed - offset) {
            return CtlStatus::Invalid;
        }
        std::memcpy(s.data.data() + offset, bytes.data(), bytes.size());
        return CtlStatus::Ok;
    }

    CtlStatus grow(BlockHandle h, uint64_t target_committed) {
        uint32_t idx = 0;
        CtlStatus st = validate(h, idx);
        if (st != CtlStatus::Ok) {
            return st;
        }
        Slot & s = slots[idx];
        if (target_committed <= s.committed) {
            return CtlStatus::Invalid;
        }
        const uint64_t old_committed = s.committed;
        const uint64_t new_reserved = std::max(s.reserved, target_committed);
        s.data.resize(static_cast<size_t>(new_reserved), 0);
        s.reserved = new_reserved;
        s.committed = target_committed;
        if (old_committed < target_committed) {
            std::fill(s.data.begin() + static_cast<std::ptrdiff_t>(old_committed),
                      s.data.begin() + static_cast<std::ptrdiff_t>(target_committed),
                      static_cast<uint8_t>(0));
        }
        return CtlStatus::Ok;
    }

    CtlStatus shrink(BlockHandle h, uint64_t target_committed) {
        uint32_t idx = 0;
        CtlStatus st = validate(h, idx);
        if (st != CtlStatus::Ok) {
            return st;
        }
        Slot & s = slots[idx];
        if (target_committed >= s.committed) {
            return CtlStatus::Invalid;
        }
        std::fill(s.data.begin() + static_cast<std::ptrdiff_t>(target_committed),
                  s.data.begin() + static_cast<std::ptrdiff_t>(s.committed),
                  static_cast<uint8_t>(0));
        s.committed = target_committed;
        return CtlStatus::Ok;
    }

    CtlStatus free_block(BlockHandle h) {
        uint32_t idx = 0;
        CtlStatus st = validate(h, idx);
        if (st != CtlStatus::Ok) {
            return st;
        }
        Slot & s = slots[idx];
        s.active = false;
        s.reserved = 0;
        s.committed = 0;
        s.data.clear();
        s.data.shrink_to_fit();
        return CtlStatus::Ok;
    }

    uint64_t total_reserved_pages(uint64_t page) const {
        uint64_t total = 0;
        for (const auto & s : slots) {
            if (s.active) {
                total += s.reserved / page;
            }
        }
        return total;
    }

    const Slot * get(BlockHandle h) const {
        uint32_t idx = 0;
        if (validate(h, idx) != CtlStatus::Ok) {
            return nullptr;
        }
        return &slots[idx];
    }
};

bool same_reject(ArenaCode code, CtlStatus status) {
    switch (status) {
        case CtlStatus::Invalid:    return code == ArenaCode::InvalidHandle;
        case CtlStatus::Stale:      return code == ArenaCode::StaleHandle;
        case CtlStatus::DoubleFree: return code == ArenaCode::DoubleFree;
        case CtlStatus::Ok:         return false;
    }
    return false;
}

void test_matched_controls() {
    std::printf("[SECTION] matched naive bump + vector control on synthetic trace\n");

    // (a) Naive bump control exhausts capacity while the arena reuses coalesced holes.
    {
        ArenaConfig cfg = make_cfg(8);
        KvArena arena(cfg);
        BumpControl bump;
        bump.capacity = cfg.capacity_bytes;
        bump.page = cfg.page_size;
        const ArenaOwner owner = O("t", "s");
        std::vector<BlockHandle> blocks;
        for (uint64_t i = 0; i < 8; ++i) {
            ReserveReceipt r = arena.reserve(owner, PAGE);
            CHECK(r.outcome.ok());
            CHECK(arena.commit(r.handle, PAGE).outcome.ok());
            CHECK(fill_block(arena, r.handle, i + 1, PAGE));
            blocks.push_back(r.handle);
            CHECK(bump.allocate(PAGE) != std::numeric_limits<uint64_t>::max());
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(arena.free(blocks[static_cast<size_t>(i)]).outcome.ok());
        }
        ReserveReceipt reused = arena.reserve(owner, 3 * PAGE);
        CHECK(reused.outcome.ok());
        CHECK(reused.offset == 0);
        CHECK(arena.commit(reused.handle, 3 * PAGE).outcome.ok());
        CHECK(fill_block(arena, reused.handle, 99, 3 * PAGE));
        CHECK(arena.telemetry().oom_rejections == 0);
        const uint64_t bump_off = bump.allocate(3 * PAGE);
        CHECK(bump_off == std::numeric_limits<uint64_t>::max());
        CHECK(bump.oom == 1);
        CHECK(bump.peak == cfg.capacity_bytes);
        CHECK(arena.telemetry().peak_reserved_bytes <= cfg.capacity_bytes);
        CHECK(arena.verify_integrity().outcome.ok());
    }

    // (b) Vector control mirrors a deterministic mixed trace (allocation, commit,
    // write, stale/double-free, grow, shrink) with exact content parity.
    {
        ArenaConfig cfg = make_cfg(64);
        cfg.max_blocks = 32;
        cfg.default_session_quota_bytes = cfg.capacity_bytes;
        cfg.default_tenant_quota_bytes = cfg.capacity_bytes;
        KvArena arena(cfg);
        VectorControl ctl;
        const ArenaOwner owners[4] = {
            O("tenantA", "s1"), O("tenantA", "s2"),
            O("tenantB", "s1"), O("tenantB", "s2"),
        };
        uint64_t rng = 0x1440c0ffee123456ull;
        auto next = [&rng]() -> uint64_t {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return rng;
        };
        std::vector<BlockHandle> live;
        std::vector<BlockHandle> stale;
        uint64_t ok_reserves = 0;
        uint64_t ok_frees = 0;
        uint64_t rejects = 0;
        uint64_t compactions = 0;

        // Helper to mirror a rejected/validated handle op against the control.
        auto expect_handle_op = [&](CtlStatus ctl_status, ArenaOutcome arena_out,
                                    const char * what) {
            if (ctl_status == CtlStatus::Ok) {
                CHECK_MSG(arena_out.ok(), what);
            } else {
                CHECK_MSG(same_reject(arena_out.code, ctl_status), what);
                ++rejects;
            }
        };

        for (int step = 0; step < 180; ++step) {
            const uint64_t r = next();
            int kind = static_cast<int>(r % 12);
            const uint64_t live_pages = ctl.total_reserved_pages(PAGE);
            if (kind <= 4) {
                if (live.size() >= 12 || live_pages >= 40) {
                    kind = (live.empty() ? 5 : 6);
                }
            }
            if (kind <= 4) {
                const ArenaOwner & owner = owners[(r >> 8) % 4];
                const uint64_t pages = 1 + ((r >> 16) % 2);
                const uint64_t requested = pages * PAGE - ((r >> 24) % 64);
                const uint64_t aligned = pages * PAGE;
                // For a 1-page request, ensure requested > 0.
                const uint64_t bytes = requested == 0 ? 1 : requested;
                const BlockHandle ch = ctl.reserve(aligned);
                ReserveReceipt ar = arena.reserve(owner, bytes);
                if (!ar.outcome.ok() &&
                    ar.outcome.code == ArenaCode::OutOfMemory) {
                    CompactionReceipt cr = arena.compact();
                    CHECK(cr.outcome.ok());
                    ++compactions;
                    ar = arena.reserve(owner, bytes);
                }
                CHECK(ar.outcome.ok());
                CHECK(ar.reserved_bytes == aligned);
                CHECK(ar.handle == ch);
                CHECK(ar.offset % cfg.page_size == 0);
                CHECK(ar.offset % cfg.alignment == 0);
                live.push_back(ar.handle);
                ++ok_reserves;
            } else if (kind <= 7) {
                if (!stale.empty() && ((r >> 8) % 5 == 0)) {
                    const size_t idx = static_cast<size_t>((r >> 12) % stale.size());
                    const BlockHandle h = stale[idx];
                    const CtlStatus cs = ctl.free_block(h);
                    FreeReceipt fr = arena.free(h);
                    expect_handle_op(cs, fr.outcome, "stale free parity");
                } else if (!live.empty()) {
                    const size_t idx = static_cast<size_t>((r >> 12) % live.size());
                    const BlockHandle h = live[idx];
                    const CtlStatus cs = ctl.free_block(h);
                    CHECK(cs == CtlStatus::Ok);
                    FreeReceipt fr = arena.free(h);
                    CHECK(fr.outcome.ok());
                    stale.push_back(h);
                    live.erase(live.begin() + static_cast<std::ptrdiff_t>(idx));
                    ++ok_frees;
                }
            } else if (kind == 8) {
                if (!live.empty()) {
                    const size_t idx = static_cast<size_t>((r >> 12) % live.size());
                    const BlockHandle h = live[idx];
                    const VectorControl::Slot * slot = ctl.get(h);
                    CHECK(slot != nullptr);
                    if (slot != nullptr) {
                        const uint64_t res_pages = slot->reserved / PAGE;
                        const uint64_t target_pages = 1 + ((r >> 20) % res_pages);
                        const uint64_t bytes = target_pages * PAGE;
                        const CtlStatus cs = ctl.commit(h, bytes, PAGE);
                        BlockReceipt br = arena.commit(h, bytes);
                        expect_handle_op(cs, br.outcome, "commit parity");
                        if (cs == CtlStatus::Ok) {
                            const auto * after = ctl.get(h);
                            CHECK(after != nullptr);
                            if (after != nullptr) {
                                CHECK(br.committed_bytes == after->committed);
                            }
                        }
                    }
                }
            } else if (kind == 9) {
                if (!live.empty()) {
                    const size_t idx = static_cast<size_t>((r >> 12) % live.size());
                    const BlockHandle h = live[idx];
                    const VectorControl::Slot * slot = ctl.get(h);
                    if (slot != nullptr && slot->committed > 0) {
                        const uint64_t len = 1 + ((r >> 20) % slot->committed);
                        const uint64_t offset =
                            (slot->committed - len == 0)
                                ? 0
                                : ((r >> 32) % (slot->committed - len + 1));
                        std::vector<uint8_t> data =
                            pattern_bytes(r ^ 0xabcdefull, static_cast<size_t>(len));
                        const CtlStatus cs = ctl.write(h, offset, data);
                        WriteReceipt wr = arena.write(h, offset, data.data(), len);
                        expect_handle_op(cs, wr.outcome, "write parity");
                        if (cs == CtlStatus::Ok) {
                            ReadReceipt ar = arena.read(h);
                            const auto * after = ctl.get(h);
                            CHECK(ar.outcome.ok());
                            CHECK(after != nullptr);
                            if (after != nullptr) {
                                std::vector<uint8_t> expected(
                                    after->data.begin(),
                                    after->data.begin() +
                                        static_cast<std::ptrdiff_t>(after->committed));
                                CHECK(bytes_equal(ar.data, expected));
                            }
                        }
                    }
                }
            } else if (kind == 10) {
                if (!live.empty() && live_pages < 44) {
                    const size_t idx = static_cast<size_t>((r >> 12) % live.size());
                    const BlockHandle h = live[idx];
                    const VectorControl::Slot * slot = ctl.get(h);
                    if (slot != nullptr) {
                        const uint64_t target = slot->committed + PAGE;
                        const uint64_t new_reserved =
                            std::max(slot->reserved, target);
                        const uint64_t delta = new_reserved - slot->reserved;
                        const uint64_t new_size = target - ((r >> 20) % 64);
                        const CtlStatus cs = ctl.grow(h, target);
                        CHECK(cs == CtlStatus::Ok);
                        BlockReceipt gr = arena.grow(h, new_size);
                        if (!gr.outcome.ok() &&
                            gr.outcome.code == ArenaCode::OutOfMemory) {
                            CHECK(arena.compact().outcome.ok());
                            ++compactions;
                            gr = arena.grow(h, new_size);
                        }
                        CHECK(gr.outcome.ok());
                        CHECK(gr.committed_bytes == target);
                        CHECK(gr.reserved_bytes == new_reserved);
                        CHECK(gr.charge_delta == delta);
                    }
                }
            } else { // shrink
                if (!live.empty()) {
                    const size_t idx = static_cast<size_t>((r >> 12) % live.size());
                    const BlockHandle h = live[idx];
                    const VectorControl::Slot * slot = ctl.get(h);
                    if (slot != nullptr && slot->committed > 0) {
                        const uint64_t target =
                            slot->committed >= 2 * PAGE ||
                                    slot->committed == PAGE
                                ? (slot->committed == PAGE
                                       ? 0
                                       : slot->committed - PAGE)
                                : 0;
                        const uint64_t new_size = target;
                        const CtlStatus cs = ctl.shrink(h, target);
                        CHECK(cs == CtlStatus::Ok);
                        BlockReceipt sr = arena.shrink(h, new_size);
                        CHECK(sr.outcome.ok());
                        CHECK(sr.committed_bytes == target);
                    }
                }
            }
        }

        // Explicit stale-handle check guarantees stale/double-free reject coverage.
        if (!stale.empty()) {
            const BlockHandle h = stale.front();
            const CtlStatus cs = ctl.free_block(h);
            FreeReceipt fr = arena.free(h);
            expect_handle_op(cs, fr.outcome, "explicit stale rejection");
            CHECK(fr.outcome.code == ArenaCode::DoubleFree ||
                  fr.outcome.code == ArenaCode::StaleHandle);
        }
        // Ensure at least one deterministic stale handle exists.
        if (stale.empty()) {
            ReserveReceipt rr = arena.reserve(owners[0], PAGE);
            CHECK(rr.outcome.ok());
            BlockHandle h = rr.handle;
            CHECK(arena.free(h).outcome.ok());
            CHECK(ctl.free_block(h) == CtlStatus::Ok);
            stale.push_back(h);
            ReserveReceipt rr2 = arena.reserve(owners[0], PAGE);
            CHECK(rr2.outcome.ok());
            BlockHandle ch2 = ctl.reserve(PAGE);
            CHECK(rr2.handle == ch2);
            FreeReceipt fr = arena.free(h);
            CtlStatus cs = ctl.free_block(h);
            expect_handle_op(cs, fr.outcome, "forced stale rejection");
        }

        CHECK(ok_reserves >= 10);
        CHECK(ok_frees >= 5);
        CHECK(rejects >= 1);
        CHECK(arena.verify_integrity().outcome.ok());

        // Final live-set content parity against the vector control.
        uint64_t compared = 0;
        for (const BlockHandle & h : live) {
            const VectorControl::Slot * slot = ctl.get(h);
            CHECK(slot != nullptr);
            if (slot == nullptr) {
                continue;
            }
            BlockInfo ai = arena.info(h);
            CHECK(ai.outcome.ok());
            CHECK(ai.offset % cfg.page_size == 0);
            CHECK(ai.reserved_bytes == slot->reserved);
            CHECK(ai.committed_bytes == slot->committed);
            if (slot->committed == 0) {
                CHECK(arena.read(h).outcome.code == ArenaCode::Uncommitted);
            } else {
                ReadReceipt ar = arena.read(h);
                CHECK(ar.outcome.ok());
                std::vector<uint8_t> expected(
                    slot->data.begin(),
                    slot->data.begin() + static_cast<std::ptrdiff_t>(slot->committed));
                CHECK(bytes_equal(ar.data, expected));
                ++compared;
            }
        }
        CHECK(compared >= 1);
        ArenaReceipt receipt = arena.receipt();
        CHECK(is_hex_digest(receipt.state_digest));
        CHECK(is_hex_digest(receipt.trace_digest));
        CHECK(arena.telemetry().stale_handle_rejects +
                  arena.telemetry().double_free_rejects >= 1);
        std::printf("  [INFO] trace: reserves=%llu frees=%llu rejects=%llu "
                    "compactions=%llu compared_blocks=%llu\n",
                    static_cast<unsigned long long>(ok_reserves),
                    static_cast<unsigned long long>(ok_frees),
                    static_cast<unsigned long long>(rejects),
                    static_cast<unsigned long long>(compactions),
                    static_cast<unsigned long long>(compared));
    }
}

} // namespace

int main() {
    std::printf("== R144 kv_arena deterministic bounded arena test ==\n");
    test_config_and_basic_lifecycle();
    test_reuse_coalescing_best_fit();
    test_grow_shrink();
    test_fragmentation_compaction();
    test_oom_quota_limits();
    test_stale_double_free_nodata();
    test_determinism_and_tamper();
    test_matched_controls();
    std::printf("\n[SUMMARY] passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
