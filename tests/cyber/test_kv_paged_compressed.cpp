// Standalone C++17 test suite for the paged compressed-KV memory hierarchy.
//
// ALL FIXTURES ARE SYNTHETIC. The manager and codecs are classical CPU code
// only (no quantum algorithm, no quantum speedup, no hardware claim).
// Zero external test-framework dependencies.
// Label: SYNTHETIC / CLASSICAL CPU / NO-QUANTUM.

#include "cyber_llama/kv_paged_compressed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace cyber_llama::kvpaged;
using namespace cyber_llama::kvguard;
namespace kvpaged = cyber_llama::kvpaged;
namespace kvguard = cyber_llama::kvguard;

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

inline cyber_llama::kvpaged::Status as_status(
    const cyber_llama::kvpaged::Status & status) {
    return status;
}
inline cyber_llama::kvpaged::Status as_status(
    const cyber_llama::kvpaged::StoreResult & result) {
    return result.status;
}
inline cyber_llama::kvpaged::Status as_status(
    const cyber_llama::kvpaged::GetResult & result) {
    return result.status;
}

#define CHECK_STATUS(expr)                                                       \
    do {                                                                         \
        const auto _status = as_status(expr);                                     \
        g_tr.check(_status.ok(), #expr, __FILE__, __LINE__, _status.reason);      \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uni(float lo, float hi) {
        const double u = static_cast<double>(next_u64() >> 11) *
                         (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) +
                                  static_cast<double>(hi - lo) * u);
    }
};

constexpr uint32_t T = 8;
constexpr uint32_t D = 32;
constexpr uint64_t PAGE_ELEMENTS = static_cast<uint64_t>(T) * D;

double rel_error(const std::vector<float> & ref, const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double sum_error = 0.0;
    double sum_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        const double d = a - b;
        sum_error += d * d;
        sum_ref += a * a;
    }
    if (sum_ref == 0.0) {
        return sum_error == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::sqrt(sum_error / sum_ref);
}

bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Smooth, low-rank-ish KV-like synthetic page.
std::vector<float> make_page(uint64_t id, float noise = 0.001f) {
    std::vector<float> out(PAGE_ELEMENTS);
    Rng rng(id * 0x9E3779B97F4A7C15ULL + 7);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            const float base = std::sin(0.11f * static_cast<float>(t + 1)) *
                               std::cos(0.07f * static_cast<float>(d + 1));
            const float drift = 0.25f * std::sin(0.013f * static_cast<float>(id) +
                                                0.09f * static_cast<float>(t));
            const float spike = (d == (t % 5)) ? 0.8f : 0.0f;
            out[static_cast<size_t>(t) * D + d] =
                0.7f * base + drift + spike + noise * rng.uni(-1.0f, 1.0f);
        }
    }
    return out;
}

kvpaged::AccessContext ctx(const std::string & tenant = "acme",
                           const std::string & session = "s1",
                           uint64_t rights = kvguard::kRightRead |
                                             kvguard::kRightDecode) {
    kvpaged::AccessContext access;
    access.owner.tenant = tenant;
    access.owner.session = session;
    access.rights = rights;
    return access;
}

kvpaged::Config base_config(kvpaged::PageCodec codec, uint32_t hot_pages) {
    kvpaged::Config cfg;
    cfg.tokens_per_page = T;
    cfg.dim = D;
    cfg.hot_capacity_pages = hot_pages;
    cfg.max_hot_bytes = 1u << 20;
    cfg.max_pages = 64;
    cfg.max_cold_bytes = 1u << 20;
    cfg.codec.codec = codec;
    cfg.codec.max_rel_error = 0.05;
    cfg.guard.limits.max_relative_error = 0.05;
    return cfg;
}

std::unique_ptr<kvpaged::PagedCompressedKv> make_manager(const kvpaged::Config & cfg) {
    auto created = kvpaged::PagedCompressedKv::create(cfg);
    g_tr.check(created.status.ok(), "manager create", __FILE__, __LINE__,
               created.status.reason);
    if (!created.status.ok()) return nullptr;
    return std::move(created.manager);
}

std::unique_ptr<kvpaged::PagedCompressedKv> make_manager(
    const kvpaged::Config & cfg, kvpaged::RecomputeFn fn) {
    auto manager = make_manager(cfg);
    if (manager) manager->set_recompute_fn(std::move(fn));
    return manager;
}

std::vector<uint8_t> make_envelope(const kvguard::OwnerKey & owner,
                                   uint64_t session_tag, uint64_t rights,
                                   kvpaged::PageCodec codec,
                                   const std::vector<uint8_t> & payload,
                                   uint32_t raw_bytes, uint32_t dim,
                                   double relative_error) {
    kvguard::EnvelopeSpec spec;
    spec.codec_id = kvpaged::page_codec_id(codec);
    spec.config = "codec=shkv;tokens=8";
    spec.output_dim = dim;
    spec.owner_tag_value = kvguard::owner_tag(owner);
    spec.session_id = session_tag;
    spec.nonce = 0xABCDEF01u;
    spec.rights = rights;
    kvguard::GuardBlockSpec block;
    block.payload = payload;
    block.wire_raw_len = raw_bytes;
    block.wire_enc_len = static_cast<uint32_t>(payload.size());
    block.wire_dim = dim;
    block.wire_relative_error = relative_error;
    spec.blocks.push_back(std::move(block));
    std::vector<uint8_t> envelope;
    kvguard::build_envelope(spec, envelope, nullptr);
    return envelope;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_contract() {
    using namespace cyber_llama::kvpaged;

    CHECK(std::string(execution_class()) == "classical-cpu");
    CHECK(std::string(scope_note()).find("no quantum") != std::string::npos);
    CHECK(code_is_nodata(Code::NotFound));
    CHECK(code_is_nodata(Code::StaleNoRecompute));
    CHECK(!code_is_nodata(Code::TamperDetected));
    CHECK(std::string(code_reason(Code::TamperDetected)) == "RED:tamper-detected");
    CHECK(std::string(page_codec_id(PageCodec::ShardKv)) == "shkv.v1");

    Config cfg = base_config(PageCodec::ShardKv, 4);
    std::string reason;
    CHECK(config_valid(cfg, &reason));

    Config bad = cfg;
    bad.dim = 0;
    CHECK(!config_valid(bad, &reason));
    bad = cfg;
    bad.tokens_per_page = 0;
    CHECK(!config_valid(bad, &reason));
    bad = cfg;
    bad.hot_capacity_pages = 0;
    CHECK(!config_valid(bad, &reason));
    bad = cfg;
    bad.max_hot_bytes = 1;
    CHECK(!config_valid(bad, &reason));
    bad = cfg;
    bad.guard.allowed_codecs.clear();
    CHECK(!config_valid(bad, &reason));
    bad = cfg;
    bad.guard.limits.max_relative_error = 0.001;
    CHECK(!config_valid(bad, &reason));
    bad = cfg;
    bad.codec.max_rel_error = 2.0;
    CHECK(!config_valid(bad, &reason));

    auto invalid = PagedCompressedKv::create(bad);
    CHECK(invalid.status.code == Code::InvalidConfig);
    CHECK(invalid.manager == nullptr);

    auto valid = PagedCompressedKv::create(cfg);
    CHECK(valid.status.ok());
    CHECK(valid.manager != nullptr);
}

void test_store_roundtrip_ratio() {
    using namespace cyber_llama::kvpaged;
    Config cfg = base_config(PageCodec::QuantLadder, 4);
    cfg.codec.quant_bits = 8;
    auto manager = make_manager(cfg);
    if (!manager) return;
    const AccessContext access = ctx();

    std::vector<std::vector<float>> originals;
    for (uint64_t page = 1; page <= 8; ++page) {
        const std::vector<float> data = make_page(page);
        originals.push_back(data);
        const StoreResult stored =
            manager->store_page(access, page, data.data(), false, false);
        CHECK_MSG(stored.status.ok(), stored.status.reason);
        CHECK(stored.codec == PageCodec::QuantLadder);
        CHECK(stored.envelope_sha256.size() == 64);
        CHECK(stored.rel_error <= 0.05 + 1e-9);
        CHECK(stored.wire_bytes > 0);
    }

    for (uint64_t page = 1; page <= 8; ++page) {
        const GetResult got = manager->get_page(access, page);
        CHECK_MSG(got.status.ok(), got.status.reason);
        CHECK(got.data.size() == PAGE_ELEMENTS);
        CHECK(rel_error(originals[page - 1], got.data) <= 0.05 + 1e-6);
        for (float value : got.data) CHECK(std::isfinite(value));
    }
    // Warm a page again to observe a hot hit after the cold sweep.
    CHECK(manager->get_page(access, 8).hit);

    const Metrics & metrics = manager->metrics();
    CHECK(metrics.pages_live == 8);
    CHECK(metrics.cold_wire_bytes < metrics.uncompressed_paging_bytes);
    CHECK(metrics.cold_ratio > 0.0 && metrics.cold_ratio < 1.0);
    CHECK(metrics.memory_saving > 0.0 && metrics.memory_saving < 1.0);
    CHECK(metrics.faults > 0);
    CHECK(metrics.hits > 0);

    PageInfo info;
    CHECK_STATUS(manager->page_info(access, 8, info));
    CHECK(info.state == PageState::Valid);
    CHECK(info.hot);
    CHECK(info.envelope_sha256.size() == 64);
    CHECK(info.wire_bytes == info.envelope_bytes);

    const std::vector<float> duplicate = make_page(3);
    CHECK(manager->store_page(access, 3, duplicate.data()).status.code ==
          Code::DuplicatePage);
    const StoreResult replaced =
        manager->store_page(access, 3, duplicate.data(), false, true);
    CHECK_MSG(replaced.status.ok(), replaced.status.reason);
    CHECK(replaced.replaced);
    CHECK(manager->metrics().replacements == 1);

    std::vector<float> bad = make_page(9);
    bad[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK(manager->store_page(access, 9, bad.data()).status.code ==
          Code::InvalidArgument);
    CHECK(manager->store_page(access, 9, nullptr).status.code ==
          Code::InvalidArgument);

    const auto tenants = manager->tenant_metrics();
    CHECK(tenants.size() == 1);
    CHECK(tenants.at("acme").pages == 8);
    CHECK(tenants.at("acme").cold_bytes == manager->metrics().cold_wire_bytes);

    const Receipt receipt = manager->receipt();
    CHECK(receipt.sha256.size() == 64);
    CHECK(receipt.canonical.find("kvpaged-receipt/v1") == 0);
    CHECK(manager->state_digest().size() == 64);
    CHECK(!manager->canonical_state().empty());
}

void test_shard_codec_roundtrip() {
    using namespace cyber_llama::kvpaged;
    auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
    if (!manager) return;
    const AccessContext access = ctx();
    for (uint64_t page = 1; page <= 6; ++page) {
        const std::vector<float> data = make_page(page);
        const StoreResult stored = manager->store_page(access, page, data.data());
        CHECK_MSG(stored.status.ok(), stored.status.reason);
        CHECK(stored.codec == PageCodec::ShardKv);
        CHECK(stored.rel_error <= 0.05 + 1e-9);
        CHECK(stored.lossless == (stored.rel_error == 0.0));
    }
    for (uint64_t page = 1; page <= 6; ++page) {
        const GetResult got = manager->get_page(access, page);
        CHECK_MSG(got.status.ok(), got.status.reason);
        CHECK(rel_error(make_page(page), got.data) <= 0.05 + 1e-6);
    }
    CHECK(manager->metrics().pages_live == 6);
}

void test_per_page_codec_mix() {
    using namespace cyber_llama::kvpaged;
    Config cfg = base_config(PageCodec::QuantLadder, 4);
    cfg.codec.quant_bits = 8;
    auto manager = make_manager(cfg);
    if (!manager) return;
    const AccessContext access = ctx();

    CHECK_STATUS(manager->store_page(access, 1, make_page(1).data()));
    CHECK_STATUS(manager->store_page_with_codec(access, 2, make_page(2).data(),
                                                PageCodec::RawF32));
    CHECK_STATUS(manager->store_page_with_codec(access, 3, make_page(3).data(),
                                                PageCodec::ShardKv));
    CHECK_STATUS(manager->store_page_with_codec(access, 4, make_page(4).data(),
                                                PageCodec::QuantLadder));

    PageInfo info;
    CHECK_STATUS(manager->page_info(access, 1, info));
    CHECK(info.codec == PageCodec::QuantLadder);
    CHECK_STATUS(manager->page_info(access, 2, info));
    CHECK(info.codec == PageCodec::RawF32);
    CHECK(info.lossless);
    CHECK_STATUS(manager->page_info(access, 3, info));
    CHECK(info.codec == PageCodec::ShardKv);

    const GetResult exact = manager->get_page(access, 2);
    CHECK_MSG(exact.status.ok(), exact.status.reason);
    CHECK(bit_equal(exact.data, make_page(2)));
    const GetResult lossy = manager->get_page(access, 3);
    CHECK_MSG(lossy.status.ok(), lossy.status.reason);
    CHECK(rel_error(make_page(3), lossy.data) <= 0.05 + 1e-6);

    // A codec outside the guard allowlist is refused, never silently swapped.
    Config narrow = cfg;
    narrow.guard.allowed_codecs = {page_codec_id(PageCodec::QuantLadder)};
    auto strict = make_manager(narrow);
    if (!strict) return;
    CHECK(strict->store_page_with_codec(access, 5, make_page(5).data(),
                                        PageCodec::RawF32)
              .status.code == Code::GuardRejected);
}

void test_lossless_controls() {
    using namespace cyber_llama::kvpaged;

    // Exact raw-f32 control: bit-identical, honest overhead (ratio >= 1).
    {
        auto manager = make_manager(base_config(PageCodec::RawF32, 8));
        if (!manager) return;
        const AccessContext access = ctx();
        for (uint64_t page = 1; page <= 4; ++page) {
            const std::vector<float> data = make_page(page);
            CHECK_STATUS(manager->store_page(access, page, data.data()));
        }
        for (uint64_t page = 1; page <= 4; ++page) {
            const GetResult got = manager->get_page(access, page);
            CHECK_MSG(got.status.ok(), got.status.reason);
            CHECK(bit_equal(got.data, make_page(page)));
        }
        CHECK(manager->metrics().cold_ratio >= 1.0);
        CHECK(manager->metrics().memory_saving <= 0.0);
    }

    // Lossless quant ladder lane: exact bits.
    {
        Config cfg = base_config(PageCodec::QuantLadder, 8);
        cfg.codec.force_lossless = true;
        auto manager = make_manager(cfg);
        if (!manager) return;
        const AccessContext access = ctx();
        for (uint64_t page = 1; page <= 4; ++page) {
            const std::vector<float> data = make_page(page);
            CHECK_STATUS(manager->store_page(access, page, data.data()));
        }
        for (uint64_t page = 1; page <= 4; ++page) {
            const GetResult got = manager->get_page(access, page);
            CHECK_MSG(got.status.ok(), got.status.reason);
            CHECK(bit_equal(got.data, make_page(page)));
        }
    }

    // Lossy 8-bit ladder: within budget and actually smaller.
    {
        Config cfg = base_config(PageCodec::QuantLadder, 8);
        cfg.codec.quant_bits = 8;
        auto manager = make_manager(cfg);
        if (!manager) return;
        const AccessContext access = ctx();
        for (uint64_t page = 1; page <= 6; ++page) {
            const std::vector<float> data = make_page(page);
            const StoreResult stored = manager->store_page(access, page, data.data());
            CHECK_MSG(stored.status.ok(), stored.status.reason);
            CHECK(stored.rel_error <= cfg.codec.max_rel_error + 1e-9);
        }
        const Metrics & metrics = manager->metrics();
        CHECK(metrics.cold_wire_bytes < metrics.uncompressed_paging_bytes);
        CHECK(metrics.cold_ratio < 1.0);
    }
}

void test_hot_hit_miss_and_eviction() {
    using namespace cyber_llama::kvpaged;
    auto manager = make_manager(base_config(PageCodec::ShardKv, 2));
    if (!manager) return;
    const AccessContext access = ctx();

    for (uint64_t page = 1; page <= 3; ++page) {
        const std::vector<float> data = make_page(page);
        CHECK_STATUS(manager->store_page(access, page, data.data()));
    }
    CHECK(manager->metrics().evictions == 1);
    CHECK(manager->metrics().hot_pages == 2);

    const GetResult first = manager->get_page(access, 1);
    CHECK(first.status.ok());
    CHECK(first.fault);
    CHECK(!first.hit);
    const GetResult second = manager->get_page(access, 1);
    CHECK(second.status.ok());
    CHECK(second.hit);
    CHECK(!second.fault);

    CHECK(manager->metrics().hits == 1);
    CHECK(manager->metrics().misses == 1); // one cold fault for page 1
    CHECK(manager->metrics().faults == 1);

    // Explicit eviction and pinned protection.
    CHECK_STATUS(manager->pin_page(access, 1));
    CHECK(manager->evict_page(access, 1).code == Code::Pinned);
    CHECK_STATUS(manager->unpin_page(access, 1));
    CHECK_STATUS(manager->evict_page(access, 1));
    const GetResult after_evict = manager->get_page(access, 1);
    CHECK(after_evict.fault);

    // Evicting a hot page works once and is then typed NotFound.
    CHECK_STATUS(manager->evict_page(access, 3));
    CHECK(manager->evict_page(access, 3).code == Code::NotFound);
    // Pin/unpin misuse is typed.
    CHECK(manager->unpin_page(access, 2).code == Code::InvalidArgument);
    CHECK(manager->pin_page(access, 99).code == Code::NotFound);

    CHECK_STATUS(manager->clear_hot());
    CHECK(manager->metrics().hot_pages == 0);
}

void test_prefetch_lookahead() {
    using namespace cyber_llama::kvpaged;
    Config cfg = base_config(PageCodec::ShardKv, 2);
    cfg.lookahead_pages = 1;
    auto plain = make_manager(cfg);
    auto prefetch = make_manager(cfg);
    if (!plain || !prefetch) return;
    const AccessContext access = ctx();

    for (uint64_t page = 1; page <= 6; ++page) {
        const std::vector<float> data = make_page(page);
        CHECK_STATUS(plain->store_page(access, page, data.data()));
        CHECK_STATUS(prefetch->store_page(access, page, data.data()));
    }
    CHECK_STATUS(plain->clear_hot());
    CHECK_STATUS(prefetch->clear_hot());

    for (uint64_t page = 1; page <= 6; ++page) {
        CHECK(plain->get_page(access, page).status.ok());
    }
    for (uint64_t page = 1; page <= 6; ++page) {
        CHECK(prefetch->get_page(access, page).status.ok());
        if (page < 6) {
            uint32_t filled = 0;
            CHECK(prefetch->prefetch_lookahead(access, page, 1, &filled).ok());
            CHECK(filled == 1);
        }
    }

    const Metrics & plain_metrics = plain->metrics();
    const Metrics & prefetch_metrics = prefetch->metrics();
    CHECK(prefetch_metrics.hits > plain_metrics.hits);
    CHECK(prefetch_metrics.modeled_critical_ticks <
          plain_metrics.modeled_critical_ticks);
    CHECK(prefetch_metrics.prefetch_fills == 5);
    CHECK(prefetch_metrics.prefetch_used == 5);
    CHECK(prefetch_metrics.modeled_ticks > plain_metrics.modeled_ticks);

    // Prefetching a hot page is a no-op (no extra fill).
    const uint64_t fills = prefetch->metrics().prefetch_fills;
    CHECK(prefetch->prefetch_page(access, 6).ok());
    CHECK(prefetch->metrics().prefetch_fills == fills);
    // Prefetching an absent page is typed NODATA.
    CHECK(prefetch->prefetch_page(access, 99).code == Code::NotFound);

    // Deterministic prefetch order is ascending.
    const std::vector<uint64_t> & order = prefetch->metrics().prefetch_order;
    CHECK(std::is_sorted(order.begin(), order.end()));
}

void test_pinned_retention() {
    using namespace cyber_llama::kvpaged;
    auto manager = make_manager(base_config(PageCodec::ShardKv, 2));
    if (!manager) return;
    const AccessContext access = ctx();

    for (uint64_t page = 1; page <= 3; ++page) {
        const std::vector<float> data = make_page(page);
        CHECK_STATUS(manager->store_page(access, page, data.data()));
    }
    CHECK(manager->get_page(access, 1).status.ok());
    CHECK_STATUS(manager->pin_page(access, 1));

    for (uint64_t page = 4; page <= 6; ++page) {
        const std::vector<float> data = make_page(page);
        CHECK_STATUS(manager->store_page(access, page, data.data()));
    }
    for (uint64_t page = 2; page <= 6; ++page) {
        CHECK(manager->get_page(access, page).status.ok());
        PageInfo info;
        CHECK_STATUS(manager->page_info(access, 1, info));
        CHECK(info.hot);
        CHECK(info.pin_count == 1);
    }
    const GetResult pinned_hit = manager->get_page(access, 1);
    CHECK(pinned_hit.hit);

    // Attention-critical protection behaves like a pin for eviction.
    CHECK_STATUS(manager->set_attention_critical(access, 1, true));
    CHECK_STATUS(manager->unpin_page(access, 1));
    for (uint64_t page = 2; page <= 6; ++page) {
        CHECK(manager->get_page(access, page).status.ok());
    }
    PageInfo info;
    CHECK_STATUS(manager->page_info(access, 1, info));
    CHECK(info.hot);
    CHECK(info.attention_critical);
    CHECK(manager->evict_page(access, 1).code == Code::Pinned);

    // Once unprotected the page can be evicted by the LRU.
    CHECK_STATUS(manager->set_attention_critical(access, 1, false));
    for (uint64_t page = 2; page <= 6; ++page) {
        CHECK(manager->get_page(access, page).status.ok());
    }
    CHECK_STATUS(manager->page_info(access, 1, info));
    CHECK(!info.hot);

    // All-pinned hot tier refuses new insertions with a typed RED.
    auto pinned_manager = make_manager(base_config(PageCodec::ShardKv, 1));
    if (!pinned_manager) return;
    const std::vector<float> data = make_page(1);
    CHECK_STATUS(pinned_manager->store_page(access, 1, data.data(), true));
    const std::vector<float> other = make_page(2);
    const StoreResult refused =
        pinned_manager->store_page(access, 2, other.data());
    CHECK(refused.status.code == Code::HotTierFull);
}

void test_tamper_and_malformed() {
    using namespace cyber_llama::kvpaged;
    const AccessContext access = ctx();
    const uint64_t session = kvguard::fnv1a64(access.owner.session.data(),
                                              access.owner.session.size());

    // Bit tamper: record checksum catches it before the guard.
    {
        auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->clear_hot());
        const std::vector<uint8_t> * envelope = manager->debug_envelope(access, 1);
        CHECK(envelope != nullptr);
        if (envelope == nullptr) return;
        std::vector<uint8_t> tampered = *envelope;
        tampered.back() ^= 0x40u;
        CHECK(manager->debug_replace_envelope(access, 1, tampered, false));
        const GetResult got = manager->get_page(access, 1);
        CHECK(!got.status.ok());
        CHECK(got.status.code == Code::ChecksumMismatch ||
              got.status.code == Code::TamperDetected ||
              got.status.code == Code::ShaMismatch);
        CHECK(manager->metrics().tamper_detections >= 1);
        PageInfo info;
        CHECK_STATUS(manager->page_info(access, 1, info));
        CHECK(info.state == PageState::Poisoned);
        // Without a recompute seam the poisoned page keeps failing, typed.
        const GetResult again = manager->get_page(access, 1);
        CHECK(!again.status.ok());
    }

    // Same tamper with a recompute seam: regenerated and served.
    {
        auto manager = make_manager(
            base_config(PageCodec::ShardKv, 4),
            [](const PageKey & key, uint32_t, uint32_t, std::vector<float> & out) {
                out = make_page(key.page);
                return Status{};
            });
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->clear_hot());
        const std::vector<uint8_t> * envelope = manager->debug_envelope(access, 1);
        CHECK(envelope != nullptr);
        if (envelope == nullptr) return;
        std::vector<uint8_t> tampered = *envelope;
        tampered.back() ^= 0x40u;
        CHECK(manager->debug_replace_envelope(access, 1, tampered, false));
        const GetResult got = manager->get_page(access, 1);
        CHECK_MSG(got.status.ok(), got.status.reason);
        CHECK(got.recomputed);
        CHECK(manager->metrics().stale_recomputes == 1);
        PageInfo info;
        CHECK_STATUS(manager->page_info(access, 1, info));
        CHECK(info.state == PageState::Valid);
        CHECK(info.generation == 2);
    }

    // Malformed inner codec wire inside a valid, resealed envelope.
    {
        auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->clear_hot());
        std::vector<uint8_t> garbage(64, 0);
        garbage[0] = 'S';
        garbage[1] = 'H';
        garbage[2] = 'K';
        garbage[3] = 'V';
        garbage[4] = 1;
        const std::vector<uint8_t> envelope = make_envelope(
            access.owner, session, access.rights, PageCodec::ShardKv, garbage,
            static_cast<uint32_t>(PAGE_ELEMENTS * sizeof(float)), D, 0.0);
        CHECK(manager->debug_replace_envelope(access, 1, envelope, true));
        const GetResult got = manager->get_page(access, 1);
        CHECK(!got.status.ok());
        CHECK(manager->metrics().decompress_failures >= 1);
    }

    // Malformed codec with recompute: recovered.
    {
        auto manager = make_manager(
            base_config(PageCodec::ShardKv, 4),
            [](const PageKey & key, uint32_t, uint32_t, std::vector<float> & out) {
                out = make_page(key.page);
                return Status{};
            });
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->clear_hot());
        std::vector<uint8_t> garbage(64, 0);
        garbage[0] = 'S';
        garbage[1] = 'H';
        garbage[2] = 'K';
        garbage[3] = 'V';
        const std::vector<uint8_t> envelope = make_envelope(
            access.owner, session, access.rights, PageCodec::ShardKv, garbage,
            static_cast<uint32_t>(PAGE_ELEMENTS * sizeof(float)), D, 0.0);
        CHECK(manager->debug_replace_envelope(access, 1, envelope, true));
        const GetResult got = manager->get_page(access, 1);
        CHECK_MSG(got.status.ok(), got.status.reason);
        CHECK(got.recomputed);
    }

    // Validly sealed envelope carrying a different owner: guard rejects it.
    {
        auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->clear_hot());
        const std::vector<uint8_t> payload(64, 0x11);
        const kvguard::OwnerKey other{"other", "s1"};
        const std::vector<uint8_t> envelope = make_envelope(
            other, session, access.rights, PageCodec::ShardKv, payload,
            static_cast<uint32_t>(PAGE_ELEMENTS * sizeof(float)), D, 0.0);
        CHECK(manager->debug_replace_envelope(access, 1, envelope, true));
        const GetResult got = manager->get_page(access, 1);
        CHECK(!got.status.ok());
        CHECK(manager->metrics().guard_rejections >= 1 ||
              manager->metrics().tamper_detections >= 1);
    }

    // Truncated envelope.
    {
        auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->clear_hot());
        const std::vector<uint8_t> * envelope = manager->debug_envelope(access, 1);
        CHECK(envelope != nullptr);
        if (envelope == nullptr) return;
        std::vector<uint8_t> truncated(envelope->begin(), envelope->begin() + 64);
        CHECK(manager->debug_replace_envelope(access, 1, truncated, false));
        CHECK(!manager->get_page(access, 1).status.ok());
    }

    // Stale page: typed NODATA without a recompute seam, recovered with one.
    {
        auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->mark_stale(access, 1));
        const GetResult got = manager->get_page(access, 1);
        CHECK(got.status.code == Code::StaleNoRecompute);
        CHECK(got.stale);
    }
    {
        auto manager = make_manager(
            base_config(PageCodec::ShardKv, 4),
            [](const PageKey & key, uint32_t, uint32_t, std::vector<float> & out) {
                out = make_page(key.page);
                return Status{};
            });
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK_STATUS(manager->mark_stale(access, 1));
        const GetResult got = manager->get_page(access, 1);
        CHECK_MSG(got.status.ok(), got.status.reason);
        CHECK(got.stale);
        CHECK(got.recomputed);
    }

    // Debug seam respects ownership.
    {
        auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK(manager->debug_envelope(ctx("acme", "s2"), 1) == nullptr);
        CHECK(!manager->debug_replace_envelope(ctx("acme", "s2"), 1, {}, true));
    }
}

void test_ownership_rights() {
    using namespace cyber_llama::kvpaged;
    auto manager = make_manager(base_config(PageCodec::ShardKv, 4));
    if (!manager) return;
    const AccessContext owner = ctx("acme", "s1");
    const std::vector<float> data = make_page(7);
    CHECK_STATUS(manager->store_page(owner, 7, data.data()));

    CHECK(manager->get_page(ctx("acme", "s2"), 7).status.code ==
          Code::OwnershipDenied);
    CHECK(manager->get_page(ctx("other", "s1"), 7).status.code ==
          Code::NotFound);
    CHECK(manager->get_page(ctx("acme", "s1", kvguard::kRightRead), 7).status.code ==
          Code::RightsDenied);
    CHECK(manager->get_page(ctx("acme", "s1", kvguard::kRightRead |
                                               kvguard::kRightDecode |
                                               kvguard::kRightExport), 7)
              .status.ok());

    CHECK(manager->store_page(ctx("acme", "s2"), 7, data.data()).status.code ==
          Code::OwnershipDenied);
    CHECK(manager->store_page(ctx("acme", "s1", kvguard::kRightRead), 8,
                              data.data())
              .status.code == Code::RightsDenied);
    CHECK(manager->store_page(ctx("acme", "s1", kvguard::kRightRead |
                                               kvguard::kRightDecode |
                                               (1ull << 40)), 8, data.data())
              .status.code == Code::RightsDenied);
    CHECK(manager->store_page(ctx("", "s1"), 8, data.data()).status.code ==
          Code::InvalidArgument);
    CHECK(manager->store_page(ctx("acme", ""), 8, data.data()).status.code ==
          Code::InvalidArgument);

    PageInfo info;
    CHECK(manager->page_info(ctx("acme", "s2"), 7, info).code ==
          Code::OwnershipDenied);

    const auto tenants = manager->tenant_metrics();
    CHECK(tenants.count("acme") == 1);
    CHECK(tenants.at("acme").pages == 1);
    CHECK(tenants.at("acme").errors >= 1);
    CHECK(manager->metrics().uncompressed_paging_bytes ==
          PAGE_ELEMENTS * sizeof(float));
}

void test_bounds() {
    using namespace cyber_llama::kvpaged;
    const AccessContext access = ctx();

    {
        Config cfg = base_config(PageCodec::ShardKv, 4);
        cfg.max_pages = 3;
        auto manager = make_manager(cfg);
        if (!manager) return;
        for (uint64_t page = 1; page <= 3; ++page) {
            const std::vector<float> data = make_page(page);
            CHECK_STATUS(manager->store_page(access, page, data.data()));
        }
        const std::vector<float> fourth = make_page(4);
        CHECK(manager->store_page(access, 4, fourth.data()).status.code ==
              Code::BoundsExceeded);
        // Replacement at the page bound is still allowed.
        CHECK_STATUS(manager->store_page(access, 3, fourth.data(), false, true));
    }

    {
        Config cfg = base_config(PageCodec::ShardKv, 2);
        cfg.max_cold_bytes = 1;
        auto manager = make_manager(cfg);
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK(manager->store_page(access, 1, data.data()).status.code ==
              Code::ColdTierFull);
    }

    {
        Config cfg = base_config(PageCodec::ShardKv, 2);
        cfg.max_event_log = 2;
        auto manager = make_manager(cfg);
        if (!manager) return;
        for (uint64_t page = 1; page <= 5; ++page) {
            const std::vector<float> data = make_page(page);
            CHECK_STATUS(manager->store_page(access, page, data.data()));
        }
        CHECK_STATUS(manager->clear_hot());
        for (uint64_t page = 1; page <= 5; ++page) {
            CHECK(manager->get_page(access, page).status.ok());
        }
        CHECK(manager->metrics().fault_order.size() == 2);
    }

    {
        // Page larger than the hot byte cap is a typed bound.
        Config cfg = base_config(PageCodec::ShardKv, 2);
        cfg.max_hot_bytes = PAGE_ELEMENTS * sizeof(float);
        auto manager = make_manager(cfg);
        if (!manager) return;
        const std::vector<float> data = make_page(1);
        CHECK_STATUS(manager->store_page(access, 1, data.data()));
        CHECK(manager->metrics().hot_bytes == PAGE_ELEMENTS * sizeof(float));
    }
}

void test_determinism() {
    using namespace cyber_llama::kvpaged;
    const auto run_trace = [](PagedCompressedKv & manager) {
        const AccessContext access = ctx();
        for (uint64_t page = 1; page <= 6; ++page) {
            const std::vector<float> data = make_page(page);
            CHECK_STATUS(manager.store_page(access, page, data.data()));
        }
        CHECK_STATUS(manager.clear_hot());
        for (uint64_t page : {1ull, 2ull, 1ull, 3ull, 4ull, 2ull, 5ull, 6ull, 3ull}) {
            CHECK(manager.get_page(access, page).status.ok());
            uint32_t filled = 0;
            manager.prefetch_lookahead(access, page, 1, &filled);
        }
        CHECK(manager.get_page(access, 99).status.code == Code::NotFound);
    };

    auto first = make_manager(base_config(PageCodec::ShardKv, 2));
    auto second = make_manager(base_config(PageCodec::ShardKv, 2));
    if (!first || !second) return;
    run_trace(*first);
    run_trace(*second);

    CHECK(first->metrics().hits == second->metrics().hits);
    CHECK(first->metrics().misses == second->metrics().misses);
    CHECK(first->metrics().faults == second->metrics().faults);
    CHECK(first->metrics().evictions == second->metrics().evictions);
    CHECK(first->metrics().prefetch_fills == second->metrics().prefetch_fills);
    CHECK(first->metrics().fault_order == second->metrics().fault_order);
    CHECK(first->metrics().prefetch_order == second->metrics().prefetch_order);
    CHECK(first->receipt().sha256 == second->receipt().sha256);
    CHECK(first->canonical_state() == second->canonical_state());

    // Sensitivity: a different codec produces a different receipt.
    auto control = make_manager(base_config(PageCodec::RawF32, 2));
    if (!control) return;
    run_trace(*control);
    CHECK(control->receipt().sha256 != first->receipt().sha256);
}

void test_matched_controls() {
    using namespace cyber_llama::kvpaged;
    const AccessContext access = ctx();

    Config compressed_cfg = base_config(PageCodec::QuantLadder, 2);
    compressed_cfg.codec.quant_bits = 8;
    auto compressed = make_manager(compressed_cfg);
    auto control = make_manager(base_config(PageCodec::RawF32, 2));
    Config unmanaged_cfg = compressed_cfg;
    unmanaged_cfg.hot_capacity_pages = 16;
    auto unmanaged = make_manager(unmanaged_cfg);
    if (!compressed || !control || !unmanaged) return;

    for (uint64_t page = 1; page <= 6; ++page) {
        const std::vector<float> data = make_page(page);
        CHECK_STATUS(compressed->store_page(access, page, data.data()));
        CHECK_STATUS(control->store_page(access, page, data.data()));
        CHECK_STATUS(unmanaged->store_page(access, page, data.data()));
    }
    CHECK_STATUS(compressed->clear_hot());
    CHECK_STATUS(control->clear_hot());

    const std::vector<uint64_t> trace = {1, 2, 3, 1, 4, 5, 2, 6, 1, 4};
    for (uint64_t page : trace) {
        const GetResult c = compressed->get_page(access, page);
        const GetResult r = control->get_page(access, page);
        CHECK(c.status.ok());
        CHECK(r.status.ok());
        CHECK(rel_error(make_page(page), c.data) <= 0.05 + 1e-6);
        CHECK(bit_equal(r.data, make_page(page)));
    }

    // Compression must not change the paging decisions of the matched policy.
    CHECK(compressed->metrics().hits == control->metrics().hits);
    CHECK(compressed->metrics().misses == control->metrics().misses);
    CHECK(compressed->metrics().faults == control->metrics().faults);
    CHECK(compressed->metrics().evictions == control->metrics().evictions);
    CHECK(compressed->metrics().cold_wire_bytes <
          control->metrics().cold_wire_bytes);

    // Unmanaged (no eviction) control: every page served hot after warm-up.
    for (uint64_t page = 1; page <= 6; ++page) {
        const GetResult got = unmanaged->get_page(access, page);
        CHECK(got.status.ok());
        CHECK(got.hit);
    }
    CHECK(unmanaged->metrics().faults == 0);
    CHECK(unmanaged->metrics().evictions == 0);
    CHECK(unmanaged->metrics().hits == 6);
}

void test_lifecycle_and_close() {
    using namespace cyber_llama::kvpaged;
    auto manager = make_manager(base_config(PageCodec::ShardKv, 2));
    if (!manager) return;
    const AccessContext access = ctx();
    const std::vector<float> data = make_page(1);
    CHECK_STATUS(manager->store_page(access, 1, data.data()));
    CHECK(!manager->closed());
    manager->close();
    CHECK(manager->closed());
    CHECK(manager->get_page(access, 1).status.code == Code::Closed);
    CHECK(manager->store_page(access, 2, data.data()).status.code == Code::Closed);
    CHECK(manager->prefetch_page(access, 1).code == Code::Closed);
}

} // namespace

int main() {
    std::printf("test_kv_paged_compressed: SYNTHETIC fixtures, CLASSICAL CPU, "
                "NO-QUANTUM\n");
    test_contract();
    test_store_roundtrip_ratio();
    test_shard_codec_roundtrip();
    test_per_page_codec_mix();
    test_lossless_controls();
    test_hot_hit_miss_and_eviction();
    test_prefetch_lookahead();
    test_pinned_retention();
    test_tamper_and_malformed();
    test_ownership_rights();
    test_bounds();
    test_determinism();
    test_matched_controls();
    test_lifecycle_and_close();

    std::printf("test_kv_paged_compressed: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
