// Standalone C++17 unit test for the opt-in production attention-KV codec
// seam (include/cyber_llama/kv_cache_seam.hpp).
//
// Synthetic fixtures only; classical CPU numerical code. Verifies default-off,
// fail-closed env/config parsing, exact identity control, codec encode/decode
// finiteness and error budget, shape/type/non-finite refusals and determinism.

#include "cyber_llama/kv_cache_seam.hpp"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama::kvseam;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * what) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", what);
    }
}

std::vector<float> make_matrix(uint32_t rows, uint32_t width, uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(rows) * width);
    uint64_t s = 0x9e3779b97f4a7c15ull ^ seed;
    for (size_t i = 0; i < v.size(); ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t r = s * 0x2545F4914F6CDD1Dull;
        const double u = static_cast<double>(r >> 11) / 9007199254740992.0;
        const double t = static_cast<double>(i) / static_cast<double>(v.size() + 1);
        v[i] = static_cast<float>((u - 0.5) * 3.0 + std::sin(t * 6.2831853) * 0.5);
    }
    return v;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

void clear_env() {
    unsetenv("CYBER_LLAMA_KV_SEAM_CODEC");
    unsetenv("CYBER_LLAMA_KV_SEAM_MAX_REL_ERROR");
    unsetenv("CYBER_LLAMA_KV_SEAM_STRICT");
    unsetenv("CYBER_LLAMA_KV_SEAM_STRKV_CANDIDATES");
    unsetenv("CYBER_LLAMA_KV_SEAM_STRKV_ALLOW_TT");
    unsetenv("CYBER_LLAMA_KV_SEAM_STRKV_TT_PAIRS");
    unsetenv("CYBER_LLAMA_KV_SEAM_KVMP_TILE");
    unsetenv("CYBER_LLAMA_KV_SEAM_KVMP_V2");
    unsetenv("CYBER_LLAMA_KV_SEAM_KVRE_BLOCK");
    unsetenv("CYBER_LLAMA_KV_SEAM_KVRE_BITS");
    unsetenv("CYBER_LLAMA_KV_SEAM_KVRE_ADAPTIVE");
    unsetenv("CYBER_LLAMA_KV_SEAM_PTQ_BLOCK");
    unsetenv("CYBER_LLAMA_KV_SEAM_MPS_MAX_RANK");
    unsetenv("CYBER_LLAMA_KV_SEAM_MPS_POWER_ITERS");
    unsetenv("CYBER_LLAMA_KV_RESIDENT_CODEC");
    unsetenv("CYBER_LLAMA_KV_RESIDENT_BLOCK");
    unsetenv("CYBER_LLAMA_KV_RECR_CODEC");
    unsetenv("CYBER_LLAMA_KV_RECR_MAX_REL_ERROR");
    unsetenv("CYBER_LLAMA_KV_RECR_CHUNK");
}

} // namespace

int main() {
    clear_env();

    // 1. default off
    {
        Engine e;
        check(!e.enabled(), "default seam disabled");
        check(e.stats().status == "OFF", "default stats status OFF");
        auto m = make_matrix(8, 32, 1);
        auto orig = m;
        const int32_t rc = e.transform(m.data(), 8, 32, 0, 16, 2, false, 2);
        check(rc == 0 && m == orig, "default seam leaves data untouched");
    }

    // 2. parse_codec aliases
    {
        Codec c = Codec::Off;
        check(parse_codec("off", c) && c == Codec::Off, "parse off");
        check(parse_codec("identity", c) && c == Codec::Identity, "parse identity");
        check(parse_codec("str-kv", c) && c == Codec::Strkv, "parse str-kv alias");
        check(parse_codec("KVMP", c) && c == Codec::Kvmp, "parse case-insensitive kvmp");
        check(parse_codec("kvre", c) && c == Codec::Kvre, "parse kvre");
        check(parse_codec("ptq", c) && c == Codec::Ptq, "parse ptq");
        check(parse_codec("MPS-KV", c) && c == Codec::Mps, "parse mps-kv alias");
        check(!parse_codec("bogus", c), "reject unknown codec");
    }

    // 3. invalid environment fails closed (disabled, data untouched)
    {
        setenv("CYBER_LLAMA_KV_SEAM_CODEC", "bogus", 1);
        Engine e;
        check(!e.enabled(), "invalid codec env disabled");
        check(e.stats().status.find("NODATA:invalid-config") == 0, "invalid codec typed NODATA");
        auto m = make_matrix(4, 32, 2);
        auto orig = m;
        check(e.transform(m.data(), 4, 32, 0, 16, 2, false, 2) == 0 && m == orig,
              "invalid config leaves data untouched");
        clear_env();
    }
    {
        setenv("CYBER_LLAMA_KV_SEAM_CODEC", "kvmp", 1);
        setenv("CYBER_LLAMA_KV_SEAM_MAX_REL_ERROR", "nan", 1);
        Engine e;
        check(!e.enabled(), "invalid max_rel_error env disabled");
        check(e.stats().status.find("NODATA:invalid-config") == 0, "invalid max_rel_error typed NODATA");
        clear_env();
    }
    {
        setenv("CYBER_LLAMA_KV_SEAM_CODEC", "kvmp", 1);
        setenv("CYBER_LLAMA_KV_SEAM_MAX_REL_ERROR", "0.02", 1);
        Engine e;
        check(e.enabled() && e.config().codec == Codec::Kvmp, "valid env config enables kvmp");
        check(e.stats().status == "OK", "valid env status OK");
        clear_env();
    }

    // 4. identity matched control
    {
        Config cfg;
        cfg.codec = Codec::Identity;
        Engine e(cfg);
        auto m = make_matrix(12, 64, 3);
        auto orig = m;
        check(e.transform(m.data(), 12, 64, 2, 16, 4, false, 2) == 0, "identity returns ok");
        check(m == orig, "identity bit-exact");
        const auto & st = e.stats();
        check(st.identity_checks == 1 && st.identity_mismatches == 0, "identity checked");
        check(st.wire_bytes == st.stock_bytes && st.stock_bytes == m.size() * 2,
              "identity wire mirrors stock bytes");
        check(st.rel_error_max == 0.0, "identity rel error zero");
    }

    // 5. every codec encode/decode path: finite, deterministic, budget honoured
    auto run_codec = [&](Codec codec, const char * name) {
        Config cfg;
        cfg.codec = codec;
        cfg.max_rel_error = (codec == Codec::Strkv) ? 0.10 : 0.03;
        cfg.strkv_max_candidates = 24;
        cfg.strkv_allow_tt = false;
        cfg.kvre_bits = 8;
        Engine e(cfg);
        check(e.enabled(), name);
        const uint32_t rows = 24;
        const uint32_t width = 128;
        const uint32_t head_dim = 32;
        const uint32_t n_heads = 4;
        auto m = make_matrix(rows, width, 7);
        auto m2 = m;
        auto orig = m;
        const int32_t rc = e.transform(m.data(), rows, width, 1, head_dim, n_heads, false, 2);
        const int32_t rc2 = e.transform(m2.data(), rows, width, 1, head_dim, n_heads, false, 2);
        check(rc == 0 && rc2 == 0, "transform rc 0");
        check(all_finite(m), "decoded finite");
        check(m == m2, "deterministic decoded output");
        const auto & st = e.stats();
        check(st.encode_calls >= 1 || st.fallback_calls >= 1, "codec exercised or typed fallback");
        if (st.decode_calls >= 1 && st.fallback_calls == 0 && st.no_gain_calls == 0) {
            check(st.wire_bytes < st.stock_bytes, "wire smaller than F16 stock bytes");
            check(st.rel_error_max <= effective_max_rel_error(cfg) * 1.05 + 1e-6,
                  "relative error within budget");
            check(m != orig, "lossy codec changed values");
        } else {
            check(m == orig, "fallback leaves original values");
            check(st.last_reason.find("NODATA:") == 0 || st.last_reason.find("RED:") == 0,
                  "fallback typed reason");
        }
        std::printf("  codec %s: calls=%llu fallback=%llu no_gain=%llu wire=%llu stock=%llu rel_max=%.6g last=%s\n",
                    name,
                    (unsigned long long) st.transform_calls,
                    (unsigned long long) st.fallback_calls,
                    (unsigned long long) st.no_gain_calls,
                    (unsigned long long) st.wire_bytes,
                    (unsigned long long) st.stock_bytes,
                    st.rel_error_max,
                    st.last_reason.c_str());
    };
    run_codec(Codec::Kvmp, "kvmp");
    run_codec(Codec::Kvre, "kvre");
    run_codec(Codec::Ptq, "ptq");
    run_codec(Codec::Mps, "mps");

    // STRKV without TT is the bounded residual/base path; keep fixture small.
    {
        Config cfg;
        cfg.codec = Codec::Strkv;
        cfg.max_rel_error = 0.10;
        cfg.strkv_max_candidates = 16;
        cfg.strkv_allow_tt = false;
        Engine e(cfg);
        check(e.enabled(), "strkv enabled");
        const uint32_t rows = 16, width = 64;
        auto m = make_matrix(rows, width, 9);
        auto orig = m;
        const int32_t rc = e.transform(m.data(), rows, width, 0, 16, 4, true, 2);
        check(rc == 0, "strkv transform rc 0");
        check(all_finite(m), "strkv finite");
        const auto & st = e.stats();
        check(st.fallback_calls >= 1 || (st.decode_calls >= 1 && st.wire_bytes < st.stock_bytes),
              "strkv exercised or typed fallback");
        if (st.fallback_calls > 0) check(m == orig, "strkv fallback leaves original");
        std::printf("  codec strkv: fallback=%llu wire=%llu stock=%llu rel_max=%.6g last=%s\n",
                    (unsigned long long) st.fallback_calls,
                    (unsigned long long) st.wire_bytes,
                    (unsigned long long) st.stock_bytes,
                    st.rel_error_max,
                    st.last_reason.c_str());
    }

    // 6. non-finite input fails closed (strict=false keeps stock values)
    {
        Config cfg;
        cfg.codec = Codec::Kvmp;
        Engine e(cfg);
        auto m = make_matrix(8, 32, 11);
        m[3] = std::numeric_limits<float>::quiet_NaN();
        auto orig = m;
        check(e.transform(m.data(), 8, 32, 0, 16, 2, false, 2) == 0, "nonfinite fallback rc 0");
        check(e.stats().nonfinite_input == 1 && e.stats().fallback_calls == 1, "nonfinite counted");
        check(std::isnan(m[3]) && std::memcmp(&m[0], &orig[0], sizeof(float) * 3) == 0,
              "nonfinite leaves data untouched");
    }

    // 7. shape mismatch and strict fail-closed
    {
        Config cfg;
        cfg.codec = Codec::Ptq;
        cfg.strict = true;
        Engine e(cfg);
        auto m = make_matrix(8, 32, 13);
        auto orig = m;
        const int32_t rc = e.transform(m.data(), 8, 32, 0, 16, 3, false, 2);
        check(rc < 0, "ptq shape mismatch strict negative");
        check(e.stats().shape_errors == 1 && m == orig, "shape mismatch counted, untouched");
        check(e.last_reason().find("NODATA:") == 0, "shape mismatch typed NODATA");
    }

    // 8. unsupported stock element size fails closed
    {
        Config cfg;
        cfg.codec = Codec::Identity;
        Engine e(cfg);
        auto m = make_matrix(4, 32, 15);
        auto orig = m;
        check(e.transform(m.data(), 4, 32, 0, 16, 2, false, 1) == 0, "unsupported elem size rc 0");
        check(e.stats().unsupported_type == 1 && m == orig, "unsupported type counted");
    }

    // 9. resident env config: valid, invalid, block bounds
    {
        setenv("CYBER_LLAMA_KV_RESIDENT_CODEC", "kvmp", 1);
        setenv("CYBER_LLAMA_KV_RESIDENT_BLOCK", "16", 1);
        Engine e;
        check(e.enabled() && e.config().resident, "resident env enables kvmp");
        check(e.config().resident_block_size == 16, "resident block parsed");
        check(e.stats().resident, "resident stats flag set");
        clear_env();
    }
    {
        setenv("CYBER_LLAMA_KV_RESIDENT_CODEC", "bogus", 1);
        Engine e;
        check(!e.enabled() && !e.config().resident, "invalid resident codec disabled");
        check(e.stats().status.find("NODATA:invalid-config") == 0, "invalid resident typed NODATA");
        clear_env();
    }
    {
        setenv("CYBER_LLAMA_KV_RESIDENT_CODEC", "kvmp", 1);
        setenv("CYBER_LLAMA_KV_RESIDENT_BLOCK", "3", 1);
        Engine e;
        check(!e.enabled(), "resident block out of range disabled");
        check(e.stats().status.find("NODATA:invalid-config") == 0,
              "resident block typed NODATA");
        clear_env();
    }

    // 10. resident identity encode_block/decode_block: exact raw control
    {
        Config cfg;
        cfg.codec = Codec::Identity;
        cfg.resident = true;
        Engine e(cfg);
        const uint32_t rows = 8, width = 64;
        auto m = make_matrix(rows, width, 21);
        std::vector<uint8_t> wire;
        bool exact_raw = false;
        double rel = 1.0;
        const int32_t rc = e.encode_block(m.data(), rows, width, 0, 16, 4, false, 2,
                                          wire, exact_raw, rel);
        check(rc == 0 && exact_raw, "resident identity exact raw");
        check(wire.size() == m.size() * 2, "resident identity wire mirrors f16 bytes");
        check(rel == 0.0, "resident identity rel zero");
        std::vector<float> out;
        check(e.decode_block(wire.data(), wire.size(), rows, width, 0, 16, 4, false, 2,
                             exact_raw, out) == 0, "resident identity decode ok");
        check(out.size() == m.size() && all_finite(out), "resident identity decode finite");
        std::vector<uint8_t> wire2;
        bool exact2 = false;
        double rel2 = 0.0;
        check(e.encode_block(m.data(), rows, width, 0, 16, 4, false, 2, wire2, exact2, rel2) == 0,
              "resident identity encode repeat ok");
        check(wire == wire2, "resident identity deterministic wire");
    }

    // 11. resident kvmp encode_block/decode_block: compressed, finite, budgeted
    {
        Config cfg;
        cfg.codec = Codec::Kvmp;
        cfg.resident = true;
        cfg.max_rel_error = 0.03;
        Engine e(cfg);
        const uint32_t rows = 24, width = 128, hd = 32, nh = 4;
        auto m = make_matrix(rows, width, 23);
        std::vector<uint8_t> wire;
        bool exact_raw = true;
        double rel = 0.0;
        check(e.encode_block(m.data(), rows, width, 1, hd, nh, false, 2, wire, exact_raw, rel) == 0,
              "resident kvmp encode ok");
        check(!exact_raw, "resident kvmp compressed");
        check(wire.size() < m.size() * 2, "resident kvmp wire smaller than f16 stock");
        check(rel > 0.0 && rel <= 0.03 * 1.05 + 1e-6, "resident kvmp rel within budget");
        std::vector<float> out, out2;
        check(e.decode_block(wire.data(), wire.size(), rows, width, 1, hd, nh, false, 2,
                             exact_raw, out) == 0, "resident kvmp decode ok");
        check(e.decode_block(wire.data(), wire.size(), rows, width, 1, hd, nh, false, 2,
                             exact_raw, out2) == 0, "resident kvmp decode repeat ok");
        check(out == out2, "resident kvmp decode deterministic");
        check(all_finite(out), "resident kvmp decoded finite");
        std::vector<uint8_t> bad = wire;
        bad[bad.size() / 2] ^= 0x5au;
        std::vector<float> bad_out;
        check(e.decode_block(bad.data(), bad.size(), rows, width, 1, hd, nh, false, 2,
                             exact_raw, bad_out) != 0, "resident kvmp tampered wire rejected");
    }

    // 12. resident non-finite input fails closed (encode negative, wire empty)
    {
        Config cfg;
        cfg.codec = Codec::Kvmp;
        cfg.resident = true;
        Engine e(cfg);
        auto m = make_matrix(8, 32, 25);
        m[7] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> wire;
        bool exact_raw = false;
        double rel = 0.0;
        const int32_t rc = e.encode_block(m.data(), 8, 32, 0, 16, 2, false, 2,
                                          wire, exact_raw, rel);
        check(rc < 0 && wire.empty(), "resident nonfinite input fails closed");
        check(e.stats().nonfinite_input == 1, "resident nonfinite input counted");
    }

    // 13. resident impossible budget falls back to exact raw (non-strict)
    {
        Config cfg;
        cfg.codec = Codec::Kvmp;
        cfg.resident = true;
        cfg.max_rel_error = 1e-9;
        Engine e(cfg);
        const uint32_t rows = 12, width = 64;
        auto m = make_matrix(rows, width, 27);
        std::vector<uint8_t> wire;
        bool exact_raw = false;
        double rel = 0.0;
        const int32_t rc = e.encode_block(m.data(), rows, width, 0, 16, 4, false, 2,
                                          wire, exact_raw, rel);
        check(rc == 0 && exact_raw, "resident impossible budget falls back exact raw");
        check(wire.size() == m.size() * 2, "resident raw fallback size is stock f16");
        check(e.stats().fallback_calls >= 1, "resident raw fallback counted");
        std::vector<float> out;
        check(e.decode_block(wire.data(), wire.size(), rows, width, 0, 16, 4, false, 2,
                             exact_raw, out) == 0 && all_finite(out),
              "resident raw fallback decodes finite");
    }

    // 14. resident exact-size wire capacity across codecs + KVRE ratio/tamper
    {
        struct Case { Codec c; const char * name; };
        const Case cases[] = {
            {Codec::Kvmp, "kvmp"},
            {Codec::Kvre, "kvre"},
            {Codec::Strkv, "strkv"},
            {Codec::Ptq, "ptq"},
        };
        const uint32_t rows = 16, width = 128, hd = 32, nh = 4;
        auto m = make_matrix(rows, width, 31);
        for (const auto & cs : cases) {
            Config cfg;
            cfg.codec = cs.c;
            cfg.resident = true;
            cfg.max_rel_error = 0.05;
            Engine e(cfg);
            std::vector<uint8_t> wire;
            bool exact_raw = true;
            double rel = 0.0;
            const int32_t rc = e.encode_block(m.data(), rows, width, 2, hd, nh, false, 2,
                                              wire, exact_raw, rel);
            const std::string nm = cs.name;
            check(rc == 0, (nm + " resident encode ok").c_str());
            check(wire.capacity() == wire.size(), (nm + " wire capacity exact (no geometric slack)").c_str());
            if (!exact_raw) {
                check(wire.size() < m.size() * 2, (nm + " compressed wire smaller than f16 stock").c_str());
                check(rel > 0.0 && rel <= 0.05 * 1.05 + 1e-6, (nm + " rel within budget").c_str());
                std::vector<uint8_t> bad = wire;
                bad[bad.size() / 2] ^= 0x5au;
                std::vector<float> bad_out;
                check(e.decode_block(bad.data(), bad.size(), rows, width, 2, hd, nh, false, 2,
                                     false, bad_out) != 0, (nm + " tampered wire rejected").c_str());
            }
            std::vector<float> out;
            check(e.decode_block(wire.data(), wire.size(), rows, width, 2, hd, nh, false, 2,
                                 exact_raw, out) == 0 && all_finite(out),
                  (nm + " decode ok finite").c_str());
        }
        // KVRE default (max_rel_error 0.02, 8-bit adaptive) synthetic ratio gate
        {
            Config cfg;
            cfg.codec = Codec::Kvre;
            cfg.resident = true;
            Engine e(cfg);
            std::vector<uint8_t> wire;
            bool exact_raw = false;
            double rel = 0.0;
            check(e.encode_block(m.data(), rows, width, 0, hd, nh, false, 2,
                                 wire, exact_raw, rel) == 0, "kvre default encode ok");
            check(wire.capacity() == wire.size(), "kvre default wire capacity exact");
            const double ratio = wire.empty() ? 1.0
                : static_cast<double>(wire.size()) / static_cast<double>(m.size() * 2);
            std::printf("kvre default synthetic wire=%zu stock=%zu ratio=%.4f rel=%.4f exact_raw=%d\n",
                        wire.size(), m.size() * 2, ratio, rel, exact_raw ? 1 : 0);
            check(exact_raw || ratio <= 0.65, "kvre default resident ratio <= 0.65 of f16 stock");
        }
        // identity exact raw capacity is exact as well
        {
            Config cfg;
            cfg.codec = Codec::Identity;
            cfg.resident = true;
            Engine e(cfg);
            std::vector<uint8_t> wire;
            bool exact_raw = false;
            double rel = 0.0;
            check(e.encode_block(m.data(), rows, width, 0, hd, nh, false, 2,
                                 wire, exact_raw, rel) == 0, "identity encode ok");
            check(exact_raw && wire.capacity() == wire.size(), "identity wire capacity exact");
        }
    }

    // 15. recurrent-state wire codec (REC1/RCC1) config + chunk envelope
    {
        clear_env();
        {
            Config rc = recr_config_from_env();
            check(rc.codec == Codec::Off && rc.parse_error.empty(), "recr default off");
        }
        {
            setenv("CYBER_LLAMA_KV_RECR_CODEC", "bogus", 1);
            Config rc = recr_config_from_env();
            check(rc.codec == Codec::Off && rc.parse_error.rfind("NODATA:invalid-config", 0) == 0,
                  "recr invalid codec typed disabled");
            Engine e(rc);
            check(!e.enabled(), "recr invalid config engine disabled");
            clear_env();
        }
        {
            setenv("CYBER_LLAMA_KV_RECR_CODEC", "kvre", 1);
            setenv("CYBER_LLAMA_KV_RECR_MAX_REL_ERROR", "0.05", 1);
            setenv("CYBER_LLAMA_KV_RECR_CHUNK", "64", 1);
            Config rc = recr_config_from_env();
            check(rc.codec == Codec::Kvre && rc.parse_error.empty() &&
                  rc.recr_chunk_width == 64 && rc.max_rel_error == 0.05,
                  "recr kvre config parsed");
            clear_env();
        }
        {
            setenv("CYBER_LLAMA_KV_RECR_CODEC", "kvre", 1);
            setenv("CYBER_LLAMA_KV_RECR_CHUNK", "96", 1);
            Config rc = recr_config_from_env();
            check(rc.codec == Codec::Off && rc.parse_error.rfind("NODATA:invalid-config", 0) == 0,
                  "recr non-pow2 chunk rejected");
            clear_env();
        }
        const uint32_t rows = 16, width = 64;
        auto m = make_matrix(rows, width, 41);
        struct RCase { Codec c; const char * name; };
        const RCase cases[] = {
            {Codec::Identity, "identity"}, {Codec::Kvmp, "kvmp"},
            {Codec::Kvre, "kvre"}, {Codec::Strkv, "strkv"},
            {Codec::Ptq, "ptq"},
        };
        for (const auto & cs : cases) {
            Config rc;
            rc.codec = cs.c;
            rc.max_rel_error = 0.05;
            rc.recr_chunk_width = 64;
            rc.kvre_block_size = 16;
            rc.ptq_block_size = 16;
            rc.kvmp_tile_size = 64;
            rc.strkv_max_candidates = 64;
            Engine e(rc);
            check(e.enabled(), (std::string("recr ") + cs.name + " engine enabled").c_str());
            std::vector<uint8_t> chunk;
            bool exact_raw = false;
            double rel = 0.0;
            const int32_t enc = recr_encode_chunk(e, m.data(), rows, width, 3, 4,
                                                  chunk, exact_raw, rel);
            check(enc == 0 && chunk.size() > kRecrChunkHeaderBytes,
                  (std::string("recr ") + cs.name + " chunk encode ok").c_str());
            if (enc != 0) continue;
            std::vector<float> out;
            const int32_t dec = recr_decode_chunk(e, chunk.data(), chunk.size(), rows, width,
                                                  3, 4, out);
            check(dec == 0 && out.size() == m.size() && all_finite(out),
                  (std::string("recr ") + cs.name + " chunk decode finite").c_str());
            if (dec == 0) {
                if (cs.c == Codec::Identity) {
                    check(exact_raw && out == m, "recr identity exact raw roundtrip");
                } else if (!exact_raw) {
                    const double eff = effective_max_rel_error(rc);
                    check(rel >= 0.0 && rel <= eff * 1.05 + 1e-6,
                          (std::string("recr ") + cs.name + " rel within budget").c_str());
                    check(out != m, (std::string("recr ") + cs.name + " is lossy").c_str());
                }
            }
            // Determinism of encoding
            std::vector<uint8_t> chunk2;
            bool er2 = false; double rel2 = 0.0;
            check(recr_encode_chunk(e, m.data(), rows, width, 3, 4, chunk2, er2, rel2) == 0 &&
                  chunk2 == chunk && er2 == exact_raw,
                  (std::string("recr ") + cs.name + " deterministic wire").c_str());
            // Wire tamper (byte in digest / header / wire) rejected fail closed
            for (size_t off : {size_t(0), size_t(12), size_t(36), size_t(44),
                               chunk.size() / 2, chunk.size() - 1}) {
                std::vector<uint8_t> bad = chunk;
                bad[off] ^= 0x5au;
                std::vector<float> bad_out;
                check(recr_decode_chunk(e, bad.data(), bad.size(), rows, width, 3, 4,
                                        bad_out) != 0 && bad_out.empty(),
                      (std::string("recr ") + cs.name + " tampered chunk rejected").c_str());
            }
            // Truncation and geometry/codec/engine mismatch rejected
            {
                std::vector<float> bo;
                check(recr_decode_chunk(e, chunk.data(), chunk.size() - 1, rows, width,
                                        3, 4, bo) != 0, "recr truncated chunk rejected");
                check(recr_decode_chunk(e, chunk.data(), chunk.size(), rows + 1, width,
                                        3, 4, bo) != 0, "recr wrong rows rejected");
                check(recr_decode_chunk(e, chunk.data(), chunk.size(), rows, width,
                                        4, 4, bo) != 0, "recr wrong layer rejected");
                check(recr_decode_chunk(e, chunk.data(), chunk.size(), rows, width,
                                        3, 2, bo) != 0, "recr wrong elem size rejected");
            }
            // Different codec engine must reject the chunk (codec tag check)
            if (cs.c != Codec::Identity) {
                Config other = rc;
                other.codec = (cs.c == Codec::Kvre) ? Codec::Kvmp : Codec::Kvre;
                Engine eo(other);
                std::vector<float> bo;
                check(recr_decode_chunk(eo, chunk.data(), chunk.size(), rows, width,
                                        3, 4, bo) != 0, "recr codec-tag mismatch rejected");
            }
        }
        // Non-finite chunk input fails closed (empty chunk, negative)
        {
            Config rc;
            rc.codec = Codec::Kvre;
            rc.max_rel_error = 0.05;
            rc.recr_chunk_width = 64;
            Engine e(rc);
            auto bad = m;
            bad[123] = std::numeric_limits<float>::infinity();
            std::vector<uint8_t> chunk;
            bool er = false; double rel = 0.0;
            check(recr_encode_chunk(e, bad.data(), rows, width, 0, 4, chunk, er, rel) < 0 &&
                  chunk.empty(), "recr nonfinite input fails closed");
        }
        // Disabled engine refuses chunk encode
        {
            Engine e;
            std::vector<uint8_t> chunk;
            bool er = false; double rel = 0.0;
            check(recr_encode_chunk(e, m.data(), rows, width, 0, 4, chunk, er, rel) < 0,
                  "recr disabled engine refuses encode");
        }
    }

    std::printf("test_kv_cache_seam: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
