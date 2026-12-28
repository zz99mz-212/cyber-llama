// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_prompt_cache_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the additive server prompt-cache/checkpoint
// storage codec wrapper in tools/server/server-context.cpp.
//
// The test compiles only the wrapper section of server-context.cpp via
// CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST; all fixtures are
// synthetic serialized-state byte blobs. No model, server or network needed.

#define CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST 1
#include "../../tools/server/server-context.cpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace cyber_kv_cache_codec;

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

bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

std::vector<uint8_t> pattern_bytes(size_t n, uint8_t seed = 0) {
    std::vector<uint8_t> out(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if ((i % 64) < 40) {
            out[i] = static_cast<uint8_t>((seed + (i / 64) * 3) & 0xff);
        } else {
            out[i] = static_cast<uint8_t>((seed ^ i) & 0x0f);
        }
    }
    return out;
}

void set_env_codec(const char * value) {
    if (value == nullptr) {
        unsetenv("CYBER_LLAMA_KV_CACHE_CODEC");
    } else {
        setenv("CYBER_LLAMA_KV_CACHE_CODEC", value, 1);
    }
}

void test_env_config_and_lossless_default() {
    const std::vector<uint8_t> raw = pattern_bytes(4096, 7);
    std::vector<uint8_t> out;
    std::string reason;

    set_env_codec(nullptr);
    {
        const Config cfg = config_from_env();
        CHECK(!cfg.requested);
        CHECK(cfg.valid);
        CHECK(cfg.codec == Codec::Lossless);
        CHECK(!is_enabled(cfg));
        CHECK(encode(raw, out, &reason, cfg));
        CHECK(out == raw); // default bit-identical
        CHECK(reason == "OK");
        out.clear();
        CHECK(decode(raw, out, &reason, cfg));
        CHECK(out == raw);
    }

    set_env_codec("lossless");
    {
        const Config cfg = config_from_env();
        CHECK(cfg.requested);
        CHECK(cfg.valid);
        CHECK(cfg.codec == Codec::Lossless);
        CHECK(!is_enabled(cfg));
        out.clear();
        CHECK(encode(raw, out, &reason, cfg));
        CHECK(out == raw); // explicit lossless bit-identical
    }

    set_env_codec("kvql8");
    {
        const Config cfg = config_from_env();
        CHECK(cfg.requested);
        CHECK(cfg.valid);
        CHECK(cfg.codec == Codec::Kvql8);
        CHECK(is_enabled(cfg));
    }

    set_env_codec("not-a-codec");
    {
        const Config cfg = config_from_env();
        CHECK(cfg.requested);
        CHECK(!cfg.valid);
        CHECK(cfg.reason == "NODATA:unknown-kv-cache-codec");
        CHECK(!is_enabled(cfg));
        std::vector<uint8_t> bad;
        const uint64_t err_before = g_errors_total.load();
        CHECK(!encode(raw, bad, &reason, cfg));
        CHECK(bad.empty());
        CHECK(starts_with(reason, "NODATA:"));
        CHECK(!decode(raw, bad, &reason, cfg));
        CHECK(bad.empty());
        CHECK(starts_with(reason, "NODATA:"));
        CHECK(g_errors_total.load() >= err_before + 2);
    }

    set_env_codec(nullptr);
}

void test_roundtrip_all_codecs() {
    const Codec codecs[] = {
        Codec::Kvql8, Codec::Kvql4, Codec::Shard, Codec::Astr, Codec::Stack,
    };
    const size_t sizes[] = {
        1, 7, 15, 64, 1024, 4096, 65537, 262144, 262145, 300003,
    };

    for (Codec codec : codecs) {
        for (size_t n : sizes) {
            const std::vector<uint8_t> raw = pattern_bytes(n, static_cast<uint8_t>(n));
            std::vector<uint8_t> stored;
            std::vector<uint8_t> decoded;
            std::string reason;
            CHECK(encode_with_codec(codec, raw, stored, &reason));
            CHECK_MSG(reason == "OK", std::string(codec_name(codec)) + " size " + std::to_string(n) + " reason " + reason);
            CHECK(stored.size() > kPrefixBytes + cyber_llama::kvguard::kEnvelopeHeaderBytes);
            CHECK(stored.size() > kPrefixBytes);
            CHECK(std::memcmp(stored.data(), kPrefix, kPrefixBytes) == 0);

            CHECK(decode_allow_raw(stored, decoded, false, &reason));
            CHECK_MSG(reason == "OK", std::string(codec_name(codec)) + " size " + std::to_string(n) + " decode " + reason);
            CHECK_MSG(decoded == raw, std::string(codec_name(codec)) + " size " + std::to_string(n));

            // strict decode must reject unwrapped/raw bytes
            decoded.clear();
            CHECK(!decode_allow_raw(raw, decoded, false, &reason));
            CHECK(decoded.empty());
            CHECK(reason == "RED:bad-magic");

            // permissive decode is pass-through for legacy/default raw states
            decoded.clear();
            CHECK(decode_allow_raw(raw, decoded, true, &reason));
            CHECK(decoded == raw);
        }
    }

    // Structured zeros should actually compress for at least one codec.
    const std::vector<uint8_t> zeros(65536, 0);
    for (Codec codec : {Codec::Kvql8, Codec::Kvql4, Codec::Shard, Codec::Astr, Codec::Stack}) {
        std::vector<uint8_t> stored;
        std::string reason;
        CHECK(encode_with_codec(codec, zeros, stored, &reason));
        CHECK(stored.size() < zeros.size());
    }
}

void test_tamper_and_malformed() {
    const std::vector<uint8_t> raw = pattern_bytes(8192, 19);
    std::vector<uint8_t> stored;
    std::string reason;
    CHECK(encode_with_codec(Codec::Stack, raw, stored, &reason));
    CHECK(!stored.empty());

    // Corrupt outer prefix -> strict decode rejects with typed RED.
    {
        std::vector<uint8_t> bad = stored;
        bad[0] ^= 0xff;
        std::vector<uint8_t> out;
        CHECK(!decode_allow_raw(bad, out, false, &reason));
        CHECK(out.empty());
        CHECK(starts_with(reason, "RED:"));
    }

    // Corrupt envelope header/config/meta/payload bytes -> guard rejects typed.
    {
        const size_t touches[] = {
            kPrefixBytes + 4,   // guard magic
            kPrefixBytes + 8,   // codec id len
            kPrefixBytes + 20,  // block count
            stored.size() / 2,  // metadata/payload
            stored.size() - 1,  // payload tail
        };
        for (size_t pos : touches) {
            std::vector<uint8_t> bad = stored;
            bad[pos] ^= 0x5a;
            std::vector<uint8_t> out;
            CHECK(!decode_allow_raw(bad, out, false, &reason));
            CHECK(out.empty());
            CHECK(starts_with(reason, "RED:") || starts_with(reason, "NODATA:"));
        }
    }

    // Truncation and trailing bytes fail closed.
    {
        std::vector<uint8_t> trunc(stored.begin(), stored.end() - 13);
        std::vector<uint8_t> out;
        CHECK(!decode_allow_raw(trunc, out, false, &reason));
        CHECK(out.empty());
        CHECK(starts_with(reason, "RED:"));

        std::vector<uint8_t> extra = stored;
        extra.push_back(0x42);
        out.clear();
        CHECK(!decode_allow_raw(extra, out, false, &reason));
        CHECK(out.empty());
        CHECK(starts_with(reason, "RED:"));
    }

    // Empty, short-prefix, random malformed payloads.
    {
        std::vector<uint8_t> out;
        const std::vector<uint8_t> empty;
        CHECK(!decode_allow_raw(empty, out, false, &reason));
        CHECK(reason == "RED:truncated");

        std::vector<uint8_t> shortp(kPrefix, kPrefix + 3);
        CHECK(!decode_allow_raw(shortp, out, false, &reason));
        CHECK(starts_with(reason, "RED:"));

        CHECK(!decode_allow_raw(raw, out, false, &reason));
        CHECK(reason == "RED:bad-magic");

        std::vector<uint8_t> pref_only(kPrefix, kPrefix + kPrefixBytes);
        pref_only.resize(kPrefixBytes + 32, 0);
        CHECK(!decode_allow_raw(pref_only, out, false, &reason));
        CHECK(starts_with(reason, "RED:"));
    }

    // Guard semantic rejections: valid checksum/SHA but wrong owner / wrong config.
    {
        using namespace cyber_llama::kvguard;
        const std::vector<uint8_t> chunk = {1, 2, 3, 4};
        EnvelopeSpec spec;
        spec.codec_id = codec_id_for(Codec::Kvql8);
        spec.config = config_for(Codec::Kvql8);
        spec.output_dim = 1;
        OwnerKey other;
        other.tenant = "other";
        other.session = "other";
        spec.owner_tag_value = owner_tag(other);
        spec.session_id = kSessionId;
        spec.nonce = 0;
        spec.rights = kRightRead | kRightDecode;
        GuardBlockSpec block;
        block.payload = {0, 1, 2, 3, 4}; // tag 0 + raw chunk
        block.wire_raw_len = 4;
        block.wire_enc_len = 5;
        block.wire_dim = 1;
        block.wire_relative_error = 0.0;
        spec.blocks = {block};
        std::vector<uint8_t> env;
        CHECK(build_envelope(spec, env) == GuardCode::Ok);
        std::vector<uint8_t> wrapped(kPrefix, kPrefix + kPrefixBytes);
        wrapped.insert(wrapped.end(), env.begin(), env.end());
        std::vector<uint8_t> out;
        CHECK(!decode_allow_raw(wrapped, out, false, &reason));
        CHECK(reason == "RED:unauthorized-session");

        // Valid envelope + allowed codec id but mismatched canonical config.
        EnvelopeSpec wrong_cfg = spec;
        wrong_cfg.owner_tag_value = owner_tag(cache_owner());
        wrong_cfg.config = config_for(Codec::Kvql4);
        env.clear();
        CHECK(build_envelope(wrong_cfg, env) == GuardCode::Ok);
        wrapped.assign(kPrefix, kPrefix + kPrefixBytes);
        wrapped.insert(wrapped.end(), env.begin(), env.end());
        out.clear();
        CHECK(!decode_allow_raw(wrapped, out, false, &reason));
        CHECK(reason == "RED:config-invalid");
    }
}

void test_metrics() {
    const uint64_t saves0    = g_saves_total.load();
    const uint64_t loads0    = g_loads_total.load();
    const uint64_t errors0   = g_errors_total.load();
    const uint64_t raw0      = g_raw_bytes_total.load();
    const uint64_t stored0   = g_stored_bytes_total.load();

    const std::vector<uint8_t> raw = pattern_bytes(16384, 3);
    std::vector<uint8_t> stored;
    std::vector<uint8_t> out;
    std::string reason;
    CHECK(encode_with_codec(Codec::Stack, raw, stored, &reason));
    CHECK(decode_allow_raw(stored, out, false, &reason));
    CHECK(out == raw);

    CHECK(g_saves_total.load() == saves0 + 1);
    CHECK(g_loads_total.load() == loads0 + 1);
    CHECK(g_raw_bytes_total.load() >= raw0 + 2 * raw.size());
    CHECK(g_stored_bytes_total.load() >= stored0 + 2 * stored.size());
    CHECK(g_last_raw_bytes.load() == raw.size());
    CHECK(g_last_stored_bytes.load() == stored.size());
    CHECK(g_last_ratio.load() > 0.0);
    CHECK(compression_ratio(100, 50) == 2.0);
    CHECK(compression_ratio(100, 0) == 0.0);

    std::vector<uint8_t> bad(stored.begin(), stored.end() - 1);
    CHECK(!decode_allow_raw(bad, out, false, &reason));
    CHECK(g_errors_total.load() > errors0);
}

} // namespace

int main() {
    test_env_config_and_lossless_default();
    test_roundtrip_all_codecs();
    test_tamper_and_malformed();
    test_metrics();

    std::printf("test_server_prompt_cache_codec: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
