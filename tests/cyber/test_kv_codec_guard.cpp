// Standalone C++17 unit test suite for cyber_llama::kvguard
// (deterministic safe envelope / guard / quarantine layer for compressed KV
// codecs). Zero external test framework dependencies.
//
// Every envelope and codec in this file is SYNTHETIC. No quantum mechanism is
// used or claimed: this is a classical CPU validation layer.

#include "cyber_llama/kv_codec_guard.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using cyber_llama::kvguard::EnvelopeSpec;
using cyber_llama::kvguard::GuardBlockSpec;
using cyber_llama::kvguard::GuardCode;
using cyber_llama::kvguard::GuardContext;
using cyber_llama::kvguard::GuardLimits;
using cyber_llama::kvguard::GuardPolicy;
using cyber_llama::kvguard::GuardResult;
using cyber_llama::kvguard::KvCodecGuard;
using cyber_llama::kvguard::OwnerKey;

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

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

std::vector<uint8_t> bytes(std::initializer_list<int> values) {
    std::vector<uint8_t> out;
    for (const int value : values) {
        out.push_back(static_cast<uint8_t>(value));
    }
    return out;
}

OwnerKey owner(const char * tenant = "tenant-a", const char * session = "sess-1") {
    OwnerKey key;
    key.tenant = tenant;
    key.session = session;
    return key;
}

GuardContext context(uint64_t session_id = 42) {
    GuardContext ctx;
    ctx.owner = owner();
    ctx.session_id = session_id;
    ctx.granted_rights = cyber_llama::kvguard::kRightsKnownMask;
    return ctx;
}

GuardPolicy policy() {
    GuardPolicy p;
    p.allowed_codecs = {"identity.v1", "rle.v1", "ckv2.v2"};
    return p;
}

EnvelopeSpec valid_spec(const GuardContext & ctx, uint64_t nonce = 1) {
    EnvelopeSpec spec;
    spec.codec_id = "identity.v1";
    spec.config = "dtype=f32;layout=row";
    spec.output_dim = 8;
    spec.owner_tag_value = cyber_llama::kvguard::owner_tag(ctx.owner);
    spec.session_id = ctx.session_id;
    spec.nonce = nonce;
    spec.rights = cyber_llama::kvguard::kRightRead | cyber_llama::kvguard::kRightDecode;

    GuardBlockSpec first;
    first.payload = bytes({1, 2, 3, 4});
    GuardBlockSpec second;
    second.payload = bytes({5, 6});
    spec.blocks = {first, second};
    return spec;
}

std::vector<uint8_t> build(const EnvelopeSpec & spec, const char * file, int line) {
    std::vector<uint8_t> envelope;
    std::string detail;
    const GuardCode code = cyber_llama::kvguard::build_envelope(spec, envelope, &detail);
    g_tr.check(code == GuardCode::Ok, "build_envelope == Ok", file, line, detail);
    return envelope;
}

#define BUILD(spec) build((spec), __FILE__, __LINE__)

GuardResult inspect(KvCodecGuard & guard, const std::vector<uint8_t> & envelope,
                    const GuardContext & ctx, const char * file, int line) {
    const GuardResult result = guard.inspect(envelope, ctx);
    g_tr.check(result.receipt_sha256
                   == cyber_llama::kvguard::sha256_hex(result.receipt_canonical.data(),
                                                       result.receipt_canonical.size()),
               "receipt SHA-256 seals canonical receipt", file, line);
    return result;
}

#define INSPECT(guard, envelope, ctx) inspect((guard), (envelope), (ctx), __FILE__, __LINE__)

std::string sha_of(const std::vector<uint8_t> & data) {
    return cyber_llama::kvguard::sha256_hex(data.data(), data.size());
}

// -----------------------------------------------------------------------------
// 1. SHA-256 known-answer vectors and determinism.
// -----------------------------------------------------------------------------
void test_sha256_vectors() {
    std::printf("[SECTION] SHA-256 known answers / determinism\n");
    CHECK(cyber_llama::kvguard::sha256_hex("", 0)
          == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(cyber_llama::kvguard::sha256_hex("abc", 3)
          == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string a = cyber_llama::kvguard::sha256_hex("hello", 5);
    const std::string b = cyber_llama::kvguard::sha256_hex("hello", 5);
    CHECK(a == b);
    CHECK(a.size() == 64u);
    CHECK(cyber_llama::kvguard::fnv1a64("hello", 5)
          == cyber_llama::kvguard::fnv1a64("hello", 5));
}

// -----------------------------------------------------------------------------
// 2. Valid small control is accepted, unpacked, deterministic and sealed.
// -----------------------------------------------------------------------------
void test_valid_small_control() {
    std::printf("[SECTION] valid small synthetic control accepted + unpacked\n");
    const GuardContext ctx = context();
    const EnvelopeSpec spec = valid_spec(ctx);
    const std::vector<uint8_t> envelope = BUILD(spec);
    CHECK(envelope.size() > cyber_llama::kvguard::kEnvelopeHeaderBytes);

    KvCodecGuard guard(policy());
    const GuardResult result = INSPECT(guard, envelope, ctx);
    CHECK(result.ok());
    CHECK(result.reason == "OK");
    CHECK(!result.quarantined);
    CHECK(result.codec_id == "identity.v1");
    CHECK(result.config == "dtype=f32;layout=row");
    CHECK(result.block_count == 2u);
    CHECK(result.output_dim == 8u);
    CHECK(result.payload_bytes == 6u);
    CHECK(result.output_bytes == 6u);
    CHECK(result.blocks.size() == 2u);
    CHECK(result.max_relative_error == 0.0);
    CHECK(result.session_id == ctx.session_id);
    CHECK(result.owner_tag == cyber_llama::kvguard::owner_tag(ctx.owner));
    CHECK(result.envelope_sha256 == sha_of(envelope));
    CHECK(result.blocks[0].payload == bytes({1, 2, 3, 4}));
    CHECK(result.blocks[1].payload == bytes({5, 6}));
    CHECK(result.blocks[0].payload_sha256
          == cyber_llama::kvguard::sha256_hex(result.blocks[0].payload.data(),
                                             result.blocks[0].payload.size()));
    CHECK(contains(result.receipt_canonical, "\"accepted\":true"));
    CHECK(guard.metrics().inspected == 1u);
    CHECK(guard.metrics().accepted == 1u);
    CHECK(guard.metrics().rejected == 0u);

    // Determinism: a fresh guard yields the identical receipt and digest.
    KvCodecGuard second_guard(policy());
    const GuardResult second = INSPECT(second_guard, envelope, ctx);
    CHECK(second.ok());
    CHECK(second.receipt_canonical == result.receipt_canonical);
    CHECK(second.receipt_sha256 == result.receipt_sha256);
    CHECK(second.envelope_sha256 == result.envelope_sha256);

    // The same guard rejects the exact envelope as a duplicate.
    const GuardResult duplicate = INSPECT(guard, envelope, ctx);
    CHECK(duplicate.code == GuardCode::DuplicateEnvelope);
    CHECK(duplicate.quarantined);
    CHECK(duplicate.blocks.empty());
    CHECK(guard.metrics().duplicate_rejected == 1u);
    CHECK(guard.quarantine_size() == 1u);
}

// -----------------------------------------------------------------------------
// 3. Canonical config checks.
// -----------------------------------------------------------------------------
void test_config_canonical() {
    std::printf("[SECTION] canonical config encoding\n");
    const GuardContext ctx = context();

    EnvelopeSpec good = valid_spec(ctx);
    good.config = "a=1;b=2;z=last";
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(good), ctx).ok());
    }

    const char * bad[] = {"b=2;a=1", "a=1;a=2", "a=1;b= x", "a=1;", "=1", "a=", "a=1;b=2=3"};
    for (const char * config : bad) {
        EnvelopeSpec spec = valid_spec(ctx, 7);
        spec.config = config;
        KvCodecGuard guard(policy());
        const GuardResult result = INSPECT(guard, BUILD(spec), ctx);
        CHECK_MSG(result.code == GuardCode::ConfigInvalid, config);
        CHECK(result.blocks.empty());
    }

    // A config over the policy cap is refused before any payload allocation.
    EnvelopeSpec huge = valid_spec(ctx, 8);
    huge.config = "a=" + std::string(128, 'x');
    GuardPolicy small = policy();
    small.limits.max_config_bytes = 32;
    KvCodecGuard guard(small);
    CHECK(INSPECT(guard, BUILD(huge), ctx).code == GuardCode::ConfigInvalid);
}

// -----------------------------------------------------------------------------
// 4. Fake lengths / truncation / trailing bytes.
// -----------------------------------------------------------------------------
void test_fake_lengths() {
    std::printf("[SECTION] fake lengths / truncation / trailing bytes\n");
    const GuardContext ctx = context();

    EnvelopeSpec longer_payload = valid_spec(ctx, 11);
    longer_payload.wire_payload_len = 64;
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(longer_payload), ctx).code == GuardCode::Truncated);
    }

    EnvelopeSpec longer_codec = valid_spec(ctx, 12);
    longer_codec.wire_codec_id_len = 4096;
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(longer_codec), ctx).code == GuardCode::NonCanonical);
    }

    EnvelopeSpec longer_config = valid_spec(ctx, 13);
    longer_config.wire_config_len = 64;
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(longer_config), ctx).code == GuardCode::Truncated);
    }

    const std::vector<uint8_t> valid = BUILD(valid_spec(ctx, 14));
    {
        std::vector<uint8_t> trailing = valid;
        trailing.push_back(0u);
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, trailing, ctx).code == GuardCode::TrailingBytes);
    }
    {
        std::vector<uint8_t> truncated(valid.begin(), valid.end() - 1);
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, truncated, ctx).code == GuardCode::Truncated);
    }
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, std::vector<uint8_t>(), ctx).code == GuardCode::Truncated);
    }
    {
        KvCodecGuard guard(policy());
        const GuardResult result = guard.inspect(nullptr, 4, ctx);
        CHECK(result.code == GuardCode::InvalidArgument);
    }
}

// -----------------------------------------------------------------------------
// 5. Expansion bomb, output caps, dimensions, counts, allocation overflow.
// -----------------------------------------------------------------------------
void test_bombs_and_caps() {
    std::printf("[SECTION] expansion bomb / output caps / allocation overflow\n");
    const GuardContext ctx = context();

    {
        GuardPolicy p = policy();
        p.limits.max_expansion_ratio = 8;
        EnvelopeSpec bomb = valid_spec(ctx, 21);
        bomb.blocks.clear();
        GuardBlockSpec block;
        block.payload = bytes({0, 1, 2, 3, 4, 5, 6, 7});
        block.wire_raw_len = 4096;
        bomb.blocks.push_back(block);
        bomb.wire_output_len = 4096;
        KvCodecGuard guard(p);
        CHECK(INSPECT(guard, BUILD(bomb), ctx).code == GuardCode::ExpansionBomb);
    }
    {
        GuardPolicy p = policy();
        p.limits.max_output_bytes = 64;
        EnvelopeSpec big = valid_spec(ctx, 22);
        big.wire_output_len = 4096;
        KvCodecGuard guard(p);
        CHECK(INSPECT(guard, BUILD(big), ctx).code == GuardCode::OutputCapExceeded);
    }
    {
        EnvelopeSpec overflow = valid_spec(ctx, 23);
        overflow.wire_payload_len = std::numeric_limits<uint64_t>::max();
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(overflow), ctx).code == GuardCode::AllocationOverflow);
    }
    {
        GuardPolicy p = policy();
        p.limits.max_blocks = 2;
        EnvelopeSpec many = valid_spec(ctx, 24);
        GuardBlockSpec third;
        third.payload = bytes({9});
        many.blocks.push_back(third);
        KvCodecGuard guard(p);
        CHECK(INSPECT(guard, BUILD(many), ctx).code == GuardCode::BlockCountExceeded);
    }
    {
        GuardPolicy p = policy();
        p.limits.max_output_dim = 4;
        EnvelopeSpec wide = valid_spec(ctx, 25);
        wide.output_dim = 4;
        wide.wire_output_dim = 8;
        KvCodecGuard guard(p);
        CHECK(INSPECT(guard, BUILD(wide), ctx).code == GuardCode::OutputDimExceeded);
    }
    {
        GuardPolicy p = policy();
        p.limits.max_output_count = 32;
        EnvelopeSpec count = valid_spec(ctx, 26);
        count.output_dim = 16;
        count.blocks.clear();
        for (int i = 0; i < 4; ++i) {
            GuardBlockSpec block;
            block.payload = bytes({static_cast<int>(i)});
            block.wire_raw_len = 1;
            count.blocks.push_back(block);
        }
        count.wire_output_len = 4;
        KvCodecGuard guard(p);
        CHECK(INSPECT(guard, BUILD(count), ctx).code == GuardCode::OutputCountExceeded);
    }
    {
        EnvelopeSpec zero_blocks = valid_spec(ctx, 27);
        zero_blocks.blocks.clear();
        zero_blocks.wire_block_count = 0;
        zero_blocks.wire_meta_len = 0;
        zero_blocks.wire_payload_len = 0;
        zero_blocks.wire_output_len = 0;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(zero_blocks), ctx).code == GuardCode::BlockCountMismatch);
    }
}

// -----------------------------------------------------------------------------
// 6. Codec id allowlist / unknown codec.
// -----------------------------------------------------------------------------
void test_codec_allowlist() {
    std::printf("[SECTION] codec-id allowlist / unknown codec (NODATA)\n");
    const GuardContext ctx = context();

    EnvelopeSpec unknown = valid_spec(ctx, 31);
    unknown.codec_id = "evil.codec";
    {
        KvCodecGuard guard(policy());
        const GuardResult result = INSPECT(guard, BUILD(unknown), ctx);
        CHECK(result.code == GuardCode::UnknownCodec);
        CHECK(result.reason == "NODATA:unknown-codec");
        CHECK(cyber_llama::kvguard::guard_is_nodata(result.code));
        CHECK(!cyber_llama::kvguard::guard_is_nodata(GuardCode::ShaMismatch));
    }
    {
        GuardPolicy deny_all = policy();
        deny_all.allowed_codecs.clear();
        KvCodecGuard guard(deny_all);
        CHECK(INSPECT(guard, BUILD(valid_spec(ctx, 32)), ctx).code
              == GuardCode::CodecNotAllowed);
    }
    {
        EnvelopeSpec upper = valid_spec(ctx, 33);
        upper.codec_id = "Identity.V1";
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(upper), ctx).code == GuardCode::NonCanonical);
    }
    {
        EnvelopeSpec nul = valid_spec(ctx, 34);
        nul.codec_id = std::string("id\0v1", 5);
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(nul), ctx).code == GuardCode::NonCanonical);
    }
}

// -----------------------------------------------------------------------------
// 7. Per-block error bounds and NaN/Inf.
// -----------------------------------------------------------------------------
void test_error_bounds() {
    std::printf("[SECTION] per-block error bound / NaN / Inf\n");
    const GuardContext ctx = context();

    const double bad_values[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    for (const double value : bad_values) {
        EnvelopeSpec spec = valid_spec(ctx, 41);
        spec.blocks[0].wire_relative_error = value;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::NonFiniteError);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 42);
        spec.blocks[0].wire_relative_error = 0.5;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::ErrorBoundExceeded);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 43);
        spec.blocks[0].wire_relative_error = -0.1;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::ErrorBoundExceeded);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 44);
        spec.blocks[0].wire_relative_error = 0.01;
        spec.blocks[1].wire_relative_error = 0.02;
        KvCodecGuard guard(policy());
        const GuardResult result = INSPECT(guard, BUILD(spec), ctx);
        CHECK(result.ok());
        CHECK(std::fabs(result.max_relative_error - 0.02) < 1e-15);
    }
}

// -------------------------------------------------------------------------
// 8. Dimension and block-table mismatches.
// -------------------------------------------------------------------------
void test_dimensions_and_table() {
    std::printf("[SECTION] dimension / block-table mismatches\n");
    const GuardContext ctx = context();

    {
        EnvelopeSpec spec = valid_spec(ctx, 51);
        spec.blocks[0].wire_dim = 9;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::DimMismatch);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 52);
        spec.blocks[0].wire_dim = 0;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::OutputDimExceeded);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 53);
        spec.wire_output_dim = 0;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::OutputDimExceeded);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 54);
        spec.blocks[0].wire_raw_len = 0;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::BlockLengthInvalid);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 55);
        spec.blocks[0].wire_enc_len = 0;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::BlockLengthInvalid);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 56);
        spec.blocks[0].wire_enc_len = 5;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::LengthMismatch);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 57);
        spec.blocks[0].wire_raw_len = 5;
        spec.wire_output_len = 6;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::LengthMismatch);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 58);
        spec.wire_output_len = 7;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::LengthMismatch);
    }
}

// -----------------------------------------------------------------------------
// 9. Integrity tamper: checksum, SHA, magic, version, canonical fields.
// -----------------------------------------------------------------------------
void test_integrity_tamper() {
    std::printf("[SECTION] checksum/SHA/canonical tamper\n");
    const GuardContext ctx = context();
    const std::vector<uint8_t> valid = BUILD(valid_spec(ctx, 61));

    {
        std::vector<uint8_t> tampered = valid;
        tampered.back() ^= 0xffu;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> tampered = valid;
        tampered[cyber_llama::kvguard::kEnvelopeShaOffset] ^= 0xffu;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::ShaMismatch);
    }
    {
        std::vector<uint8_t> tampered = valid;
        tampered[0] = 'X';
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::BadMagic);
    }
    {
        std::vector<uint8_t> tampered = valid;
        tampered[4] = 2;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::UnsupportedVersion);
    }
    {
        std::vector<uint8_t> tampered = valid;
        tampered[6] = 1;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::NonCanonical);
    }
    {
        std::vector<uint8_t> tampered = valid;
        tampered[120] = 1;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::NonCanonical);
    }
    {
        // Non-zero reserved field inside the block table, resealed so the
        // checksum/SHA are valid: the canonical check must still refuse it.
        const EnvelopeSpec spec = valid_spec(ctx, 62);
        std::vector<uint8_t> tampered = BUILD(spec);
        const size_t meta0 = cyber_llama::kvguard::kEnvelopeHeaderBytes
                           + spec.codec_id.size() + spec.config.size();
        tampered[meta0 + 12] = 1;
        CHECK(cyber_llama::kvguard::reseal_envelope(tampered));
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, tampered, ctx).code == GuardCode::NonCanonical);
    }
}

// -----------------------------------------------------------------------------
// 10. Duplicate / replay / bounded ledger.
// -----------------------------------------------------------------------------
void test_duplicate_and_replay() {
    std::printf("[SECTION] duplicate / replay / bounded ledger\n");
    const GuardContext ctx = context();
    const std::vector<uint8_t> first = BUILD(valid_spec(ctx, 71));
    EnvelopeSpec second_spec = valid_spec(ctx, 71);
    second_spec.blocks[0].payload = bytes({9, 9, 9, 9});
    const std::vector<uint8_t> second = BUILD(second_spec);

    KvCodecGuard guard(policy());
    CHECK(INSPECT(guard, first, ctx).ok());
    CHECK(INSPECT(guard, first, ctx).code == GuardCode::DuplicateEnvelope);
    CHECK(INSPECT(guard, second, ctx).code == GuardCode::ReplayDetected);
    CHECK(guard.metrics().duplicate_rejected == 1u);
    CHECK(guard.metrics().replay_rejected == 1u);

    // A fresh guard has no replay history and accepts the second envelope.
    KvCodecGuard fresh(policy());
    CHECK(INSPECT(fresh, second, ctx).ok());

    // Bounded ledger: capacity 1 evicts deterministically.
    GuardPolicy bounded = policy();
    bounded.max_replay_entries = 1;
    KvCodecGuard ring(bounded);
    EnvelopeSpec third_spec = valid_spec(ctx, 72);
    const std::vector<uint8_t> third = BUILD(third_spec);
    EnvelopeSpec ring_second_spec = valid_spec(ctx, 73);
    const std::vector<uint8_t> ring_second = BUILD(ring_second_spec);
    CHECK(INSPECT(ring, first, ctx).ok());
    CHECK(INSPECT(ring, ring_second, ctx).ok()); // evicts first
    CHECK(INSPECT(ring, first, ctx).ok());       // accepted again after eviction
    CHECK(ring.replay_size() == 1u);

    // Explicit reset restores acceptance.
    KvCodecGuard reset_guard(policy());
    CHECK(INSPECT(reset_guard, third, ctx).ok());
    CHECK(INSPECT(reset_guard, third, ctx).code == GuardCode::DuplicateEnvelope);
    reset_guard.reset_ledgers();
    CHECK(INSPECT(reset_guard, third, ctx).ok());
}

// -----------------------------------------------------------------------------
// 11. Ownership / session / rights tags (default-deny).
// -----------------------------------------------------------------------------
void test_ownership_session_rights() {
    std::printf("[SECTION] ownership / session / rights tags\n");
    const GuardContext ctx = context();

    {
        EnvelopeSpec spec = valid_spec(ctx, 81);
        spec.wire_session_id = ctx.session_id + 1;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::UnauthorizedSession);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 82);
        spec.wire_owner_tag = cyber_llama::kvguard::owner_tag(owner("tenant-a", "other"));
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::UnauthorizedSession);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 83);
        spec.wire_rights = cyber_llama::kvguard::kRightRead;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::RightsDenied);
    }
    {
        EnvelopeSpec spec = valid_spec(ctx, 84);
        spec.wire_rights = cyber_llama::kvguard::kRightRead
                         | cyber_llama::kvguard::kRightDecode | (1ull << 40);
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), ctx).code == GuardCode::RightsDenied);
    }
    {
        // No privilege escalation: the envelope claims export but the caller
        // only holds read+decode.
        GuardContext limited = ctx;
        limited.granted_rights = cyber_llama::kvguard::kRightRead
                               | cyber_llama::kvguard::kRightDecode;
        EnvelopeSpec spec = valid_spec(ctx, 85);
        spec.wire_rights = cyber_llama::kvguard::kRightRead
                         | cyber_llama::kvguard::kRightDecode
                         | cyber_llama::kvguard::kRightExport;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(spec), limited).code == GuardCode::RightsDenied);
    }
    {
        GuardContext no_decode = ctx;
        no_decode.granted_rights = cyber_llama::kvguard::kRightRead;
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(valid_spec(ctx, 86)), no_decode).code
              == GuardCode::RightsDenied);
    }
    {
        GuardContext bad_owner = ctx;
        bad_owner.owner.tenant.clear();
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(valid_spec(ctx, 87)), bad_owner).code
              == GuardCode::UnauthorizedSession);
    }
    {
        // Explicit control: disabling the owner match admits a foreign tag.
        GuardPolicy relaxed = policy();
        relaxed.require_owner_match = false;
        EnvelopeSpec spec = valid_spec(ctx, 88);
        spec.wire_owner_tag = 0xdeadbeefu;
        KvCodecGuard guard(relaxed);
        CHECK(INSPECT(guard, BUILD(spec), ctx).ok());
    }
}

// -----------------------------------------------------------------------------
// 12. Quarantine policy, metrics and canonical receipts.
// -----------------------------------------------------------------------------
void test_quarantine_and_metrics() {
    std::printf("[SECTION] quarantine policy / metrics / receipts\n");
    const GuardContext ctx = context();
    GuardPolicy p = policy();
    p.max_quarantine_entries = 2;
    KvCodecGuard guard(p);

    EnvelopeSpec unknown = valid_spec(ctx, 91);
    unknown.codec_id = "evil.codec";
    const GuardResult first = INSPECT(guard, BUILD(unknown), ctx);
    CHECK(first.code == GuardCode::UnknownCodec);
    CHECK(first.quarantined);
    CHECK(first.blocks.empty());
    CHECK(first.envelope_sha256 == sha_of(BUILD(unknown)));

    std::vector<uint8_t> bad_magic = BUILD(valid_spec(ctx, 92));
    bad_magic[0] = 'X';
    CHECK(INSPECT(guard, bad_magic, ctx).code == GuardCode::BadMagic);

    std::vector<uint8_t> bad_checksum = BUILD(valid_spec(ctx, 93));
    bad_checksum.back() ^= 0xffu;
    const GuardResult third = INSPECT(guard, bad_checksum, ctx);
    CHECK(third.code == GuardCode::ChecksumMismatch);

    CHECK(guard.metrics().inspected == 3u);
    CHECK(guard.metrics().rejected == 3u);
    CHECK(guard.metrics().quarantined == 3u);
    CHECK(guard.metrics().integrity_rejected == 2u);

    const std::vector<cyber_llama::kvguard::QuarantineRecord> records =
        guard.quarantine_records();
    CHECK(records.size() == 2u); // bounded ring keeps the newest two
    CHECK(records[0].sequence == 2u);
    CHECK(records[1].sequence == 3u);
    CHECK(records[1].code == GuardCode::ChecksumMismatch);
    CHECK(records[1].envelope_bytes == bad_checksum.size());
    CHECK(records[1].receipt_sha256 == third.receipt_sha256);

    const std::string metrics = guard.metrics().canonical();
    CHECK(metrics.find("\"accepted\":") == 1u);
    CHECK(metrics.find("\"replay_rejected\":") != std::string::npos);
    CHECK(guard.metrics().sha256()
          == cyber_llama::kvguard::sha256_hex(metrics.data(), metrics.size()));

    // Rejection receipts are deterministic across fresh guards.
    KvCodecGuard other(policy());
    const GuardResult repeat = INSPECT(other, BUILD(unknown), ctx);
    CHECK(repeat.receipt_canonical == first.receipt_canonical);
    CHECK(repeat.receipt_sha256 == first.receipt_sha256);
}

// -----------------------------------------------------------------------------
// 13. Envelope cap + builder determinism.
// -----------------------------------------------------------------------------
void test_envelope_cap_and_builder() {
    std::printf("[SECTION] envelope cap / builder determinism\n");
    const GuardContext ctx = context();
    const EnvelopeSpec spec = valid_spec(ctx, 101);

    const std::vector<uint8_t> a = BUILD(spec);
    const std::vector<uint8_t> b = BUILD(spec);
    CHECK(a == b);

    GuardPolicy small = policy();
    small.limits.max_envelope_bytes = 64;
    KvCodecGuard guard(small);
    CHECK(INSPECT(guard, a, ctx).code == GuardCode::EnvelopeTooLarge);
}

// -----------------------------------------------------------------------------
// 14. Bad magic / version via the builder overrides.
// -----------------------------------------------------------------------------
void test_builder_overrides() {
    std::printf("[SECTION] builder overrides (magic/version)\n");
    const GuardContext ctx = context();

    EnvelopeSpec magic = valid_spec(ctx, 111);
    magic.wire_magic = "BAD!";
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(magic), ctx).code == GuardCode::BadMagic);
    }
    EnvelopeSpec version = valid_spec(ctx, 112);
    version.wire_version = 2;
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(version), ctx).code == GuardCode::UnsupportedVersion);
    }
    EnvelopeSpec flags = valid_spec(ctx, 113);
    flags.wire_flags = 1;
    {
        KvCodecGuard guard(policy());
        CHECK(INSPECT(guard, BUILD(flags), ctx).code == GuardCode::NonCanonical);
    }
}

} // namespace

int main() {
    std::printf("[SYNTHETIC] kv_codec_guard test suite - all envelopes/codecs are synthetic\n");
    test_sha256_vectors();
    test_valid_small_control();
    test_config_canonical();
    test_fake_lengths();
    test_bombs_and_caps();
    test_codec_allowlist();
    test_error_bounds();
    test_dimensions_and_table();
    test_integrity_tamper();
    test_duplicate_and_replay();
    test_ownership_session_rights();
    test_quarantine_and_metrics();
    test_envelope_cap_and_builder();
    test_builder_overrides();

    std::printf("\n[SUMMARY] %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
