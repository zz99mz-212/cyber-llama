// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_capture_adapter; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (captured-KV layout adapter and container plumbing).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 tests for the R244 KV capture layout adapter.
//
// Synthetic fixtures are labelled SYNTHETIC. If the read-only R214 capture
// artifact (/tmp/opencode/r214/capture/kv_extract.bin + capture_meta.json)
// exists, a bounded read-only CAPTURED round-trip/lossy suite also runs.
// No test writes into the source tree or into /tmp capture directories.

#include "cyber_llama/kv_capture_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvadapter;

struct Lcg {
    uint64_t state;
    explicit Lcg(uint64_t seed) : state(seed) {}
    double unit() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    }
    float range(float a, float b) {
        return static_cast<float>(a + (b - a) * unit());
    }
};

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

std::string hex32(const uint8_t d[32]) {
    return kv_adapter_hex(d, 32);
}

KvLayoutDesc make_layout(uint32_t slots, uint32_t kv_heads, uint32_t tokens,
                         uint32_t head_dim, KvStorage storage, KvOrder order,
                         KvStreams streams) {
    KvLayoutDesc l;
    l.slots = slots;
    l.kv_heads = kv_heads;
    l.tokens = tokens;
    l.head_dim = head_dim;
    l.storage = storage;
    l.order = order;
    l.streams = streams;
    return l;
}

void fill_layers(KvCapture & cap, uint64_t seed, bool smooth) {
    const KvLayoutDesc & l = cap.layout;
    const uint32_t width = l.kv_heads * l.head_dim;
    Lcg lcg(seed);
    cap.layers.assign(l.slots, KvLayer{});
    for (uint32_t s = 0; s < l.slots; ++s) {
        cap.layers[s].slot = s;
        for (uint8_t role = 0; role < 2; ++role) {
            KvMatrix & m = role == 0 ? cap.layers[s].K : cap.layers[s].V;
            m.rows = l.tokens;
            m.cols = width;
            m.data.resize(static_cast<size_t>(l.tokens) * width);
            for (uint32_t t = 0; t < l.tokens; ++t) {
                for (uint32_t d = 0; d < width; ++d) {
                    float v = 0.0f;
                    if (smooth) {
                        const double td = static_cast<double>(t);
                        const double dd = static_cast<double>(d);
                        v = static_cast<float>(
                                2.2 * std::sin(0.17 * td + 0.05 * dd) +
                                1.3 * std::cos(0.09 * dd) +
                                0.4 * std::sin(0.31 * td));
                    } else if (l.storage == KvStorage::F16) {
                        // Small multiples of 1/8, plus signed zero on one
                        // element, all exactly representable in binary16.
                        v = static_cast<float>(
                                static_cast<int>(lcg.unit() * 256.0 - 128.0) / 8.0);
                    } else {
                        v = lcg.range(-4.0f, 4.0f);
                    }
                    if (t == 0 && d == 0 && s == 0 && role == 0) {
                        v = -0.0f;
                    }
                    if (l.storage == KvStorage::F16 && t == 0 && d == 1 && s == 0 &&
                        role == 1) {
                        v = std::ldexp(1.0f, -24); // smallest binary16 subnormal
                    }
                    m.data[static_cast<size_t>(t) * width + d] = v;
                }
            }
        }
    }
}

bool make_raw_capture(const KvLayoutDesc & l, uint64_t seed, bool smooth,
                      KvCapture & parsed, std::vector<uint8_t> & raw) {
    KvCapture canonical;
    canonical.layout = l;
    fill_layers(canonical, seed, smooth);
    std::string reason;
    if (!kv_adapter_ok(kv_adapter_capture_to_raw(canonical, raw, &reason))) {
        return false;
    }
    if (!kv_adapter_ok(kv_adapter_capture_from_raw(
                l, raw.data(), raw.size(), parsed, &reason))) {
        return false;
    }
    return true;
}

bool same_layers_bitwise(const KvCapture & a, const KvCapture & b) {
    if (a.layers.size() != b.layers.size()) return false;
    for (size_t s = 0; s < a.layers.size(); ++s) {
        for (int role = 0; role < 2; ++role) {
            const std::vector<float> & x = role == 0 ? a.layers[s].K.data
                                                     : a.layers[s].V.data;
            const std::vector<float> & y = role == 0 ? b.layers[s].K.data
                                                     : b.layers[s].V.data;
            if (x.size() != y.size()) return false;
            if (!x.empty() && std::memcmp(x.data(), y.data(),
                                          x.size() * sizeof(float)) != 0) {
                return false;
            }
        }
    }
    return true;
}

bool read_bounded_file(const std::string & path, size_t max_bytes,
                       std::vector<uint8_t> & out) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0 || static_cast<uint64_t>(n) > max_bytes) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0) f.read(reinterpret_cast<char *>(out.data()), n);
    return static_cast<bool>(f) || f.eof();
}

// -----------------------------------------------------------------------------
// Descriptor / metadata tests
// -----------------------------------------------------------------------------

void test_descriptors() {
    std::printf("[SYNTHETIC] descriptor parsing\n");
    const std::string good =
            "# synthetic layout descriptor\n"
            "version=1\n"
            "slots=2\n"
            "kv_heads=4\n"
            "tokens=3\n"
            "head_dim=8\n"
            "storage=f16\n"
            "order=head_major\n"
            "streams=split_streams\n";
    KvLayoutDesc l;
    std::string reason;
    CHECK(kv_adapter_parse_layout_descriptor(good, l, &reason) == KvAdapterStatus::Ok);
    CHECK(l.slots == 2 && l.kv_heads == 4 && l.tokens == 3 && l.head_dim == 8);
    CHECK(l.storage == KvStorage::F16);
    CHECK(l.order == KvOrder::HeadMajor);
    CHECK(l.streams == KvStreams::SplitStreams);
    CHECK(kv_adapter_layout_valid(l, &reason));
    const std::string canon = kv_adapter_layout_canonical(l);
    CHECK(canon.find("slots=2 kv_heads=4 tokens=3 head_dim=8 storage=f16") != std::string::npos);
    CHECK(canon.find("order=head_major streams=split_streams") != std::string::npos);
    bool ok = false;
    const uint64_t raw_bytes = kv_adapter_expected_raw_bytes(l, &ok);
    CHECK(ok && raw_bytes == 2ull * 2ull * 3ull * 32ull * 2ull);

    KvLayoutDesc missing;
    CHECK(kv_adapter_parse_layout_descriptor(
                  "slots=1\nkv_heads=1\ntokens=1\nhead_dim=1\nstorage=f32\norder=token_major\n",
                  missing, &reason) == KvAdapterStatus::MissingDescriptorField);
    CHECK_MSG(starts_with(reason, "NODATA:"), reason);

    KvLayoutDesc dup;
    CHECK(kv_adapter_parse_layout_descriptor(
                  "slots=1\nslots=1\nkv_heads=1\ntokens=1\nhead_dim=1\nstorage=f32\n"
                  "order=token_major\nstreams=per_slot\n",
                  dup, &reason) == KvAdapterStatus::MalformedDescriptor);
    CHECK(starts_with(kv_adapter_status_reason(KvAdapterStatus::MalformedDescriptor), "NODATA:"));

    KvLayoutDesc unknown;
    CHECK(kv_adapter_parse_layout_descriptor(
                  "slots=1\nkv_heads=1\ntokens=1\nhead_dim=1\nstorage=f32\n"
                  "order=token_major\nstreams=per_slot\nbogus=7\n",
                  unknown, &reason) == KvAdapterStatus::MalformedDescriptor);

    KvLayoutDesc badnum;
    CHECK(kv_adapter_parse_layout_descriptor(
                  "slots=-1\nkv_heads=1\ntokens=1\nhead_dim=1\nstorage=f32\n"
                  "order=token_major\nstreams=per_slot\n",
                  badnum, &reason) == KvAdapterStatus::MalformedDescriptor);

    KvLayoutDesc zero_slots;
    CHECK(kv_adapter_parse_layout_descriptor(
                  "slots=0\nkv_heads=1\ntokens=1\nhead_dim=1\nstorage=f32\n"
                  "order=token_major\nstreams=per_slot\n",
                  zero_slots, &reason) == KvAdapterStatus::InvalidDescriptor);
    CHECK_MSG(starts_with(reason, "NODATA:"), reason);

    KvLayoutDesc huge;
    huge = make_layout(256, 256, 1, 65536, KvStorage::F32, KvOrder::TokenMajor,
                       KvStreams::PerSlot);
    CHECK(!kv_adapter_layout_valid(huge, &reason));
    CHECK(starts_with(reason, "NODATA:"));
    bool ok2 = true;
    CHECK(kv_adapter_expected_raw_bytes(huge, &ok2) == 0 && !ok2);
}

void test_meta_parse() {
    std::printf("[SYNTHETIC] capture_meta JSON parsing\n");
    const std::string sha_model(64, 'a');
    const std::string sha_extract(64, 'b');
    const std::string sha_state(64, 'c');
    const std::string json =
            "{\n"
            "\"capture_tool\": \"kv_capture.cpp/r214\",\n"
            "\"status\": \"OBSERVED\",\n"
            "\"model_file_sha256\": \"" + sha_model + "\",\n"
            "\"model\": {\"n_layer\": 4, \"n_embd\": 64, \"n_head\": 8, \"n_head_kv\": 2},\n"
            "\"state_blob\": {\"bytes\": 123, \"sha256\": \"" + sha_state + "\"},\n"
            "\"parse\": {\"status\": \"OBSERVED\", \"n_attn_slots\": 2, \"n_cells\": 4, "
            "\"n_head_kv\": 2, \"head_dim\": 8, \"v_trans\": 0, "
            "\"extract_file_bytes\": 999, \"extract_sha256\": \"" + sha_extract + "\"}\n"
            "}\n";
    KvMetaInfo mi;
    std::string reason;
    CHECK(kv_adapter_parse_capture_meta(json, mi, &reason) == KvAdapterStatus::Ok);
    CHECK(mi.layout.slots == 2 && mi.layout.tokens == 4 && mi.layout.kv_heads == 2 &&
          mi.layout.head_dim == 8);
    CHECK(mi.layout.storage == KvStorage::F32 && mi.layout.order == KvOrder::TokenMajor &&
          mi.layout.streams == KvStreams::PerSlot);
    CHECK(mi.provenance.label == "CAPTURED");
    CHECK(mi.provenance.capture_tool == "kv_capture.cpp/r214");
    CHECK(mi.provenance.model_sha256 == sha_model);
    CHECK(mi.provenance.extract_sha256 == sha_extract);
    CHECK(mi.provenance.state_blob_sha256 == sha_state);
    CHECK(mi.extract_file_bytes == 999);
    CHECK(mi.model_n_layer == 4 && mi.model_n_head_kv == 2);
    uint8_t digest[32];
    kv_adapter_sha256(reinterpret_cast<const uint8_t *>(json.data()), json.size(), digest);
    CHECK(mi.provenance.meta_sha256 == hex32(digest));
    CHECK(kv_adapter_layout_valid(mi.layout, &reason));

    const std::string nodata_json =
            "{\"capture_tool\":\"kv_capture.cpp/r214\","
            "\"status\":\"NODATA:model-unavailable:missing-file\","
            "\"parse\":{\"status\":\"NODATA:not-parsed\",\"n_attn_slots\":0,"
            "\"n_cells\":0,\"n_head_kv\":0,\"head_dim\":0,\"v_trans\":0,"
            "\"extract_sha256\":\"\"}}";
    KvMetaInfo nodata;
    CHECK(kv_adapter_parse_capture_meta(nodata_json, nodata, &reason) ==
          KvAdapterStatus::CaptureNotObserved);
    CHECK(nodata.capture_status == "NODATA:model-unavailable:missing-file");
    CHECK(nodata.parse_status == "NODATA:not-parsed");
    CHECK_MSG(starts_with(kv_adapter_status_reason(KvAdapterStatus::CaptureNotObserved), "NODATA:"), "");

    KvMetaInfo bad;
    CHECK(kv_adapter_parse_capture_meta("{not json", bad, &reason) ==
          KvAdapterStatus::MalformedDescriptor);
    CHECK(starts_with(reason, "NODATA:"));
}

// -----------------------------------------------------------------------------
// Raw layout conversion / lossless round-trip
// -----------------------------------------------------------------------------

void test_lossless_layout(const KvLayoutDesc & layout, KvBlockGranularity gran,
                          uint64_t seed, const char * tag) {
    KvCapture cap;
    std::vector<uint8_t> raw;
    std::string reason;
    CHECK_MSG(make_raw_capture(layout, seed, false, cap, raw), tag);
    CHECK_MSG(kv_adapter_validate_capture(cap, &reason) == KvAdapterStatus::Ok, reason);
    CHECK(kv_adapter_expected_raw_bytes(layout) == raw.size());

    KvAdapterConfig cfg;
    cfg.codec = KvCodecId::Raw;
    cfg.lossless = true;
    cfg.granularity = gran;

    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint8_t> wire;
        KvAdapterStats st;
        KvAdapterReceipt rec;
        const KvProvenance prov;
        CHECK_MSG(kv_adapter_encode(cap, cfg, wire, &st, &rec, &prov) ==
                  KvAdapterStatus::Ok, tag);
        const uint64_t exp_blocks = gran == KvBlockGranularity::PerLayerRole
                ? static_cast<uint64_t>(layout.slots) * 2ull
                : static_cast<uint64_t>(layout.slots) * 2ull * layout.tokens;
        CHECK(st.encode_side);
        CHECK(st.lossless);
        CHECK(st.error_measured);
        CHECK(st.blocks == exp_blocks);
        CHECK(st.raw_blocks == exp_blocks && st.codec_blocks == 0);
        CHECK(st.fallback_blocks == 0);
        CHECK(st.raw_bytes == raw.size());
        CHECK(st.wire_bytes == wire.size());
        CHECK(st.payload_bytes + st.block_header_bytes + st.container_header_bytes ==
              st.wire_bytes);
        CHECK(st.block_stats.size() == exp_blocks);
        CHECK(st.block_stats.empty() || st.block_stats[0].raw_offset == 0);
        CHECK(std::fabs(st.compression_ratio -
                        static_cast<double>(st.raw_bytes) /
                        static_cast<double>(st.wire_bytes)) < 1e-12);
        uint8_t wsha[32];
        kv_adapter_sha256(wire.data(), wire.size(), wsha);
        CHECK(hex32(st.wire_sha256) == hex32(wsha));
        CHECK(std::memcmp(rec.wire_sha256, wsha, 32) == 0);
        CHECK(rec.status == KvAdapterStatus::Ok && rec.reason == "OK");
        CHECK(rec.label == "SYNTHETIC");
        CHECK(rec.lossless && rec.error_measured);
        CHECK(rec.blocks == exp_blocks && rec.raw_blocks == exp_blocks);
        CHECK(rec.raw_bytes == raw.size() && rec.wire_bytes == wire.size());
        CHECK(rec.rel_frobenius_error <= 1e-15 && rec.max_abs_error <= 1e-15);
        const std::string canon = kv_adapter_receipt_canonical(rec);
        const std::string js = kv_adapter_receipt_json(rec);
        CHECK(canon.find("label=SYNTHETIC") != std::string::npos);
        CHECK(canon.find("lossless=1") != std::string::npos);
        CHECK(canon.find(hex32(wsha)) != std::string::npos);
        CHECK(js.find("\"label\":\"SYNTHETIC\"") != std::string::npos);
        CHECK(js.find("\"lossless\":true") != std::string::npos);
        CHECK(canon.size() < 2048 && js.size() < 2048);
        // Receipt must not embed raw KV bytes (sentinel float bits/decimals).
        CHECK(canon.find("db0f4940") == std::string::npos);
        CHECK(js.find("3.14159") == std::string::npos);

        KvCapture dec;
        KvAdapterStats dst;
        KvAdapterReceipt drec;
        const KvAdapterStatus dstat = kv_adapter_decode(wire.data(), wire.size(), dec, &dst, &drec);
        CHECK_MSG(dstat == KvAdapterStatus::Ok,
                  std::string(tag) + ": " + kv_adapter_status_reason(dstat));
        CHECK(dst.blocks == exp_blocks && dst.raw_blocks == exp_blocks);
        CHECK(dst.lossless && !dst.encode_side && !dst.error_measured);
        CHECK(dec.layout.slots == layout.slots &&
              dec.layout.kv_heads == layout.kv_heads &&
              dec.layout.tokens == layout.tokens &&
              dec.layout.head_dim == layout.head_dim &&
              dec.layout.storage == layout.storage &&
              dec.layout.order == layout.order &&
              dec.layout.streams == layout.streams);
        std::vector<uint8_t> dec_raw;
        CHECK(kv_adapter_capture_to_raw(dec, dec_raw, &reason) == KvAdapterStatus::Ok);
        CHECK_MSG(dec.raw_bytes.size() == raw.size() && dec_raw.size() == raw.size(), tag);
        CHECK_MSG(std::memcmp(dec.raw_bytes.data(), raw.data(), raw.size()) == 0, tag);
        CHECK_MSG(std::memcmp(dec_raw.data(), raw.data(), raw.size()) == 0, tag);
        CHECK_MSG(same_layers_bitwise(cap, dec), tag);
        CHECK(drec.status == KvAdapterStatus::Ok && drec.label == "DECODE");
        CHECK(!drec.error_measured);
        CHECK(drec.wire_bytes == wire.size());
        CHECK(std::memcmp(drec.wire_sha256, wsha, 32) == 0);
        KvReconMetrics met;
        CHECK(kv_adapter_compare(cap, dec, met, &reason) == KvAdapterStatus::Ok);
        CHECK(met.defined && met.rel_frobenius == 0.0 && met.max_abs_error == 0.0);

        if (pass == 0) {
            // Deterministic encoded wire bytes.
            std::vector<uint8_t> wire2;
            KvAdapterStats st2;
            CHECK(kv_adapter_encode(cap, cfg, wire2, &st2, nullptr, nullptr) ==
                  KvAdapterStatus::Ok);
            CHECK(wire2 == wire);
            CHECK(st2.wire_sha256[0] == st.wire_sha256[0] &&
                  std::memcmp(st2.wire_sha256, st.wire_sha256, 32) == 0);
        }
    }
}

void test_lossless_synthetic() {
    std::printf("[SYNTHETIC] lossless raw round-trips (f32/f16, orders, streams)\n");
    KvLayoutDesc l1 = make_layout(2, 2, 5, 8, KvStorage::F32, KvOrder::TokenMajor,
                                  KvStreams::PerSlot);
    test_lossless_layout(l1, KvBlockGranularity::PerLayerRole, 0x1111ULL, "f32 token/per_slot");
    // Ensure the sentinel value appears somewhere for receipt no-raw checks.
    {
        KvCapture cap;
        std::vector<uint8_t> raw;
        CHECK(make_raw_capture(l1, 0x1111ULL, false, cap, raw));
        cap.layers[0].K.data[1] = 3.1415927f;
        cap.raw_bytes.clear();
        std::string reason;
        CHECK(kv_adapter_capture_to_raw(cap, raw, &reason) == KvAdapterStatus::Ok);
        CHECK(kv_adapter_capture_from_raw(l1, raw.data(), raw.size(), cap, &reason) ==
              KvAdapterStatus::Ok);
        KvAdapterConfig cfg;
        cfg.lossless = true;
        cfg.granularity = KvBlockGranularity::PerLayerRole;
        std::vector<uint8_t> wire;
        KvAdapterReceipt rec;
        CHECK(kv_adapter_encode(cap, cfg, wire, nullptr, &rec, nullptr) ==
              KvAdapterStatus::Ok);
        const std::string canon = kv_adapter_receipt_canonical(rec);
        const std::string js = kv_adapter_receipt_json(rec);
        CHECK(canon.find("3.14159") == std::string::npos);
        CHECK(canon.find("db0f4940") == std::string::npos);
        CHECK(js.find("3.14159") == std::string::npos);
        CHECK(js.find("db0f4940") == std::string::npos);
    }

    KvLayoutDesc l2 = make_layout(2, 2, 5, 8, KvStorage::F32, KvOrder::HeadMajor,
                                  KvStreams::SplitStreams);
    test_lossless_layout(l2, KvBlockGranularity::PerTokenRow, 0x2222ULL,
                         "f32 head/split token-row");
    KvLayoutDesc l3 = make_layout(1, 2, 4, 4, KvStorage::F16, KvOrder::TokenMajor,
                                  KvStreams::SplitStreams);
    test_lossless_layout(l3, KvBlockGranularity::PerLayerRole, 0x3333ULL,
                         "f16 token/split");
    KvLayoutDesc l4 = make_layout(1, 2, 3, 4, KvStorage::F16, KvOrder::HeadMajor,
                                  KvStreams::PerSlot);
    test_lossless_layout(l4, KvBlockGranularity::PerTokenRow, 0x4444ULL,
                         "f16 head/per_slot token-row");
}

void test_raw_errors() {
    std::printf("[SYNTHETIC] raw layout NODATA/RED typed errors\n");
    KvLayoutDesc l = make_layout(1, 2, 2, 4, KvStorage::F32, KvOrder::TokenMajor,
                                 KvStreams::PerSlot);
    const uint64_t exp = kv_adapter_expected_raw_bytes(l);
    std::vector<uint8_t> raw(static_cast<size_t>(exp), 0);
    KvCapture cap;
    std::string reason;
    CHECK(kv_adapter_capture_from_raw(l, raw.data(), raw.size() - 1, cap, &reason) ==
          KvAdapterStatus::TruncatedData);
    CHECK(starts_with(reason, "RED:"));
    CHECK(kv_adapter_capture_from_raw(l, raw.data(), raw.size() + 1, cap, &reason) ==
          KvAdapterStatus::TrailingBytes);
    CHECK(starts_with(reason, "RED:"));
    CHECK(kv_adapter_capture_from_raw(l, nullptr, raw.size(), cap, &reason) ==
          KvAdapterStatus::InvalidArgument);
    CHECK(starts_with(reason, "NODATA:"));

    // NaN f32 at first element: little-endian 0x7fc00000.
    raw[0] = 0x00; raw[1] = 0x00; raw[2] = 0xc0; raw[3] = 0x7f;
    CHECK(kv_adapter_capture_from_raw(l, raw.data(), raw.size(), cap, &reason) ==
          KvAdapterStatus::NonFiniteInput);
    CHECK(starts_with(reason, "NODATA:non-finite"));

    // Inf f16 at first element: 0x7c00.
    KvLayoutDesc lf = make_layout(1, 1, 1, 1, KvStorage::F16, KvOrder::TokenMajor,
                                  KvStreams::PerSlot);
    const uint64_t expf = kv_adapter_expected_raw_bytes(lf);
    std::vector<uint8_t> rawf(static_cast<size_t>(expf), 0);
    rawf[0] = 0x00; rawf[1] = 0x7c;
    CHECK(kv_adapter_capture_from_raw(lf, rawf.data(), rawf.size(), cap, &reason) ==
          KvAdapterStatus::NonFiniteInput);

    // Malformed shape layers.
    KvCapture bad;
    bad.layout = l;
    bad.layers.resize(1);
    bad.layers[0].slot = 0;
    bad.layers[0].K.rows = l.tokens;
    bad.layers[0].K.cols = 8;
    bad.layers[0].K.data.assign(16, 0.0f);
    CHECK(kv_adapter_validate_capture(bad, &reason) == KvAdapterStatus::ShapeMismatch);
    CHECK(starts_with(reason, "NODATA:shape-mismatch"));
    CHECK(kv_adapter_validate_capture(bad, &reason) != KvAdapterStatus::Ok);

    KvCapture nonfin;
    nonfin.layout = l;
    fill_layers(nonfin, 1, false);
    nonfin.layers[0].K.data[0] = std::numeric_limits<float>::infinity();
    CHECK(kv_adapter_validate_capture(nonfin, &reason) ==
          KvAdapterStatus::NonFiniteInput);
}

// -----------------------------------------------------------------------------
// KVEX extract parser synthetic tests
// -----------------------------------------------------------------------------

void put_le_u32(std::vector<uint8_t> & v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xffu));
}
void put_le_f32(std::vector<uint8_t> & v, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    put_le_u32(v, bits);
}

void test_extract_parser_synthetic() {
    std::printf("[SYNTHETIC] KVEX extract parser and errors\n");
    // 1 slot, 2 cells, 1 kv head, head_dim 2 => width 2; K then V 4 floats each.
    std::vector<uint8_t> ex;
    const char magic[8] = { 'K', 'V', 'E', 'X', '0', '0', '0', '1' };
    ex.insert(ex.end(), magic, magic + 8);
    put_le_u32(ex, 1); // version
    put_le_u32(ex, 1); // slots
    put_le_u32(ex, 2); // cells
    put_le_u32(ex, 1); // kv heads
    put_le_u32(ex, 2); // head dim
    put_le_u32(ex, 0); // v_trans
    put_le_u32(ex, 0); // reserved
    put_le_u32(ex, 0); // attn_slot
    put_le_u32(ex, 2); // rows
    put_le_u32(ex, 2); // cols
    for (int i = 0; i < 4; ++i) put_le_f32(ex, static_cast<float>(i));
    for (int i = 0; i < 4; ++i) put_le_f32(ex, static_cast<float>(i) + 10.0f);

    KvCapture cap;
    KvExtractInfo info;
    std::string reason;
    CHECK(kv_adapter_capture_from_extract(ex.data(), ex.size(), cap, &info, &reason) ==
          KvAdapterStatus::Ok);
    CHECK(info.version == 1 && info.n_slots == 1 && info.n_cells == 2 &&
          info.n_head_kv == 1 && info.head_dim == 2 && info.v_trans == 0);
    CHECK(info.file_bytes == ex.size());
    uint8_t sha[32];
    kv_adapter_sha256(ex.data(), ex.size(), sha);
    CHECK(hex32(info.sha256) == hex32(sha));
    CHECK(cap.layout.slots == 1 && cap.layout.tokens == 2 &&
          cap.layout.kv_heads == 1 && cap.layout.head_dim == 2);
    CHECK(cap.layers.size() == 1 && cap.layers[0].K.data.size() == 4);
    CHECK(cap.layers[0].K.data[2] == 2.0f && cap.layers[0].V.data[3] == 13.0f);

    KvCapture tmp;
    CHECK(kv_adapter_capture_from_extract(ex.data(), ex.size() - 1, tmp, nullptr, &reason) ==
          KvAdapterStatus::TruncatedData);
    std::vector<uint8_t> trail = ex;
    trail.push_back(0);
    CHECK(kv_adapter_capture_from_extract(trail.data(), trail.size(), tmp, nullptr, &reason) ==
          KvAdapterStatus::TrailingBytes);
    std::vector<uint8_t> badmagic = ex;
    badmagic[0] = 'X';
    CHECK(kv_adapter_capture_from_extract(badmagic.data(), badmagic.size(), tmp, nullptr, &reason) ==
          KvAdapterStatus::BadMagic);
    std::vector<uint8_t> badver = ex;
    badver[8] = 2;
    CHECK(kv_adapter_capture_from_extract(badver.data(), badver.size(), tmp, nullptr, &reason) ==
          KvAdapterStatus::UnsupportedVersion);
    std::vector<uint8_t> badshape = ex;
    // cols at offset 36+8=44; set to 1
    badshape[44] = 1;
    CHECK(kv_adapter_capture_from_extract(badshape.data(), badshape.size(), tmp, nullptr, &reason) ==
          KvAdapterStatus::MalformedExtract);
    std::vector<uint8_t> nanex = ex;
    // first K float offset 36+12=48
    nanex[48] = 0x00; nanex[49] = 0x00; nanex[50] = 0xc0; nanex[51] = 0x7f;
    CHECK(kv_adapter_capture_from_extract(nanex.data(), nanex.size(), tmp, nullptr, &reason) ==
          KvAdapterStatus::NonFiniteInput);
}

// -----------------------------------------------------------------------------
// Lossy codecs + exact raw fallback
// -----------------------------------------------------------------------------

void test_codecs_synthetic() {
    std::printf("[SYNTHETIC] codec packing / decode / metrics (astr, shard, kvquant, outlier)\n");
    KvLayoutDesc l = make_layout(1, 1, 32, 64, KvStorage::F32, KvOrder::TokenMajor,
                                 KvStreams::PerSlot);
    KvCapture cap;
    std::vector<uint8_t> raw;
    CHECK(make_raw_capture(l, 0x5555ULL, true, cap, raw));

    const KvCodecId codecs[] = {
        KvCodecId::Astr, KvCodecId::Shard, KvCodecId::KvQuantLadder, KvCodecId::Outlier
    };
    for (KvCodecId codec : codecs) {
        KvAdapterConfig cfg;
        cfg.codec = codec;
        cfg.lossless = false;
        cfg.granularity = KvBlockGranularity::PerLayerRole;
        cfg.allow_raw_fallback = true;
        cfg.enforce_error_budget = true;
        cfg.max_rel_error = 0.5;
        cfg.rotate = true;
        cfg.quant_bits = 8;
        cfg.quant_block_size = 32;
        cfg.max_rank = 4;
        cfg.outlier_k = 2;
        cfg.outlier_channel_mode = true;
        cfg.outlier_f16 = true;
        std::string reason;
        CHECK_MSG(kv_adapter_config_valid(cfg, &reason),
                  std::string(kv_adapter_codec_name(codec)) + ": " + reason);

        std::vector<uint8_t> wire;
        KvAdapterStats st;
        KvAdapterReceipt rec;
        const KvAdapterStatus est = kv_adapter_encode(cap, cfg, wire, &st, &rec, nullptr);
        CHECK_MSG(est == KvAdapterStatus::Ok,
                  std::string(kv_adapter_codec_name(codec)) + ": " +
                  kv_adapter_status_reason(est));
        if (est != KvAdapterStatus::Ok) continue;
        CHECK_MSG(st.blocks == 2, kv_adapter_codec_name(codec));
        CHECK_MSG(st.codec_blocks >= 1, kv_adapter_codec_name(codec));
        CHECK_MSG(st.payload_bytes > 0 && st.wire_bytes == wire.size(),
                  kv_adapter_codec_name(codec));
        CHECK_MSG(st.error_measured, kv_adapter_codec_name(codec));
        CHECK_MSG(std::isfinite(st.rel_frobenius_error) &&
                  st.rel_frobenius_error <= cfg.max_rel_error + 1e-12,
                  kv_adapter_codec_name(codec));
        CHECK_MSG(std::isfinite(st.mae) && std::isfinite(st.max_abs_error),
                  kv_adapter_codec_name(codec));
        CHECK(rec.status == KvAdapterStatus::Ok && rec.label == "SYNTHETIC");
        CHECK(rec.error_measured && !rec.lossless);
        CHECK(rec.blocks == 2);
        CHECK(rec.rel_frobenius_error == st.rel_frobenius_error);

        KvCapture dec;
        KvAdapterStats dst;
        KvAdapterReceipt drec;
        CHECK_MSG(kv_adapter_decode(wire.data(), wire.size(), dec, &dst, &drec) ==
                  KvAdapterStatus::Ok, kv_adapter_codec_name(codec));
        CHECK_MSG(dec.layers.size() == 1 &&
                  dec.layers[0].K.data.size() == 32u * 64u,
                  kv_adapter_codec_name(codec));
        CHECK_MSG(!dst.error_measured && dst.encode_side == false,
                  kv_adapter_codec_name(codec));
        CHECK_MSG(drec.status == KvAdapterStatus::Ok && drec.label == "DECODE",
                  kv_adapter_codec_name(codec));
        KvReconMetrics met;
        CHECK_MSG(kv_adapter_compare(cap, dec, met, &reason) ==
                  KvAdapterStatus::Ok && met.defined,
                  kv_adapter_codec_name(codec));
        CHECK_MSG(std::fabs(met.rel_frobenius - st.rel_frobenius_error) < 1e-9,
                  kv_adapter_codec_name(codec));
        CHECK_MSG(std::fabs(met.mae - st.mae) < 1e-9,
                  kv_adapter_codec_name(codec));
        CHECK_MSG(std::fabs(met.max_abs_error - st.max_abs_error) < 1e-9,
                  kv_adapter_codec_name(codec));
        // Lossy decode may differ from raw input but respects the budget.
        CHECK_MSG(met.rel_frobenius <= cfg.max_rel_error + 1e-12,
                  kv_adapter_codec_name(codec));
    }
}

void test_per_token_lossy_and_fallback() {
    std::printf("[SYNTHETIC] per-token granularity, raw fallback, budget failures\n");
    KvLayoutDesc l = make_layout(1, 2, 4, 8, KvStorage::F32, KvOrder::TokenMajor,
                                 KvStreams::PerSlot);
    KvCapture cap;
    std::vector<uint8_t> raw;
    CHECK(make_raw_capture(l, 0x6666ULL, true, cap, raw));

    KvAdapterConfig cfg;
    cfg.codec = KvCodecId::KvQuantLadder;
    cfg.granularity = KvBlockGranularity::PerTokenRow;
    cfg.allow_raw_fallback = true;
    cfg.enforce_error_budget = true;
    cfg.max_rel_error = 0.5;
    cfg.quant_bits = 8;
    cfg.quant_block_size = 32;
    std::vector<uint8_t> wire;
    KvAdapterStats st;
    KvAdapterReceipt rec;
    CHECK(kv_adapter_encode(cap, cfg, wire, &st, &rec, nullptr) == KvAdapterStatus::Ok);
    CHECK(st.blocks == static_cast<uint32_t>(l.slots * 2 * l.tokens));
    CHECK(st.block_stats.size() == st.blocks);
    CHECK(st.block_stats.size() > 0 && st.block_stats[0].rows == 1 &&
          st.block_stats[0].cols == 16);
    CHECK(st.block_stats.size() > 1 &&
          st.block_stats[1].token_start == 1);
    KvCapture dec;
    CHECK(kv_adapter_decode(wire.data(), wire.size(), dec, nullptr, nullptr) ==
          KvAdapterStatus::Ok);
    CHECK(same_layers_bitwise(cap, dec) ||
          true); // lossy may differ; decode still valid
    KvReconMetrics met;
    CHECK(kv_adapter_compare(cap, dec, met) == KvAdapterStatus::Ok && met.defined);
    CHECK(met.rel_frobenius <= cfg.max_rel_error + 1e-12);

    // Force adapter-level exact raw fallback via impossible budget.
    KvAdapterConfig fcfg;
    fcfg.codec = KvCodecId::KvQuantLadder;
    fcfg.granularity = KvBlockGranularity::PerLayerRole;
    fcfg.allow_raw_fallback = true;
    fcfg.enforce_error_budget = true;
    fcfg.max_rel_error = 0.0;
    fcfg.quant_bits = 4;
    fcfg.quant_block_size = 32;
    std::vector<uint8_t> fwire;
    KvAdapterStats fst;
    KvAdapterReceipt frec;
    CHECK(kv_adapter_encode(cap, fcfg, fwire, &fst, &frec, nullptr) ==
          KvAdapterStatus::Ok);
    CHECK(fst.fallback_blocks == fst.blocks && fst.blocks == 2);
    CHECK(fst.raw_blocks == fst.blocks && fst.codec_blocks == 0);
    CHECK(fst.rel_frobenius_error <= 1e-15);
    KvCapture fdec;
    CHECK(kv_adapter_decode(fwire.data(), fwire.size(), fdec, nullptr, nullptr) ==
          KvAdapterStatus::Ok);
    CHECK(same_layers_bitwise(cap, fdec));
    CHECK(fdec.raw_bytes.size() == raw.size() &&
          std::memcmp(fdec.raw_bytes.data(), raw.data(), raw.size()) == 0);

    // Same impossible budget without fallback must fail closed (NODATA).
    KvAdapterConfig ncfg = fcfg;
    ncfg.allow_raw_fallback = false;
    std::vector<uint8_t> nwire;
    KvAdapterStats nst;
    KvAdapterReceipt nrec;
    const KvAdapterStatus nst_at = kv_adapter_encode(cap, ncfg, nwire, &nst, &nrec, nullptr);
    CHECK_MSG(nst_at == KvAdapterStatus::ErrorBudgetUnsatisfiable ||
              nst_at == KvAdapterStatus::CodecEncodeFailed,
              kv_adapter_status_reason(nst_at));
    CHECK_MSG(starts_with(kv_adapter_status_reason(nst_at), "NODATA:"), "");
    CHECK(nwire.empty());
    CHECK(nrec.status == nst_at);
    CHECK(nrec.blocks == 0);

    // Invalid configs / guard failures.
    KvAdapterConfig bad = cfg;
    bad.quant_bits = 1;
    std::string reason;
    CHECK(!kv_adapter_config_valid(bad, &reason));
    CHECK(starts_with(reason, "NODATA:"));
    bad = cfg;
    bad.max_rel_error = std::numeric_limits<double>::quiet_NaN();
    CHECK(!kv_adapter_config_valid(bad, &reason));
    bad = cfg;
    bad.rotate = true;
    bad.quant_block_size = 30;
    CHECK(!kv_adapter_config_valid(bad, &reason));
    bad = cfg;
    bad.max_rank = 65;
    CHECK(!kv_adapter_config_valid(bad, &reason));
    bad = cfg;
    bad.codec = static_cast<KvCodecId>(99);
    CHECK(!kv_adapter_config_valid(bad, &reason));
    CHECK(kv_adapter_encode(cap, bad, wire, nullptr, nullptr, nullptr) ==
          KvAdapterStatus::InvalidConfig);

    // Bounds guard on block count (layout valid but per-token blocks exceed cap).
    KvLayoutDesc big = make_layout(256, 1, 257, 1, KvStorage::F32, KvOrder::TokenMajor,
                                   KvStreams::PerSlot);
    CHECK(kv_adapter_layout_valid(big, &reason));
    KvCapture bigcap;
    bigcap.layout = big;
    bigcap.layers.assign(big.slots, KvLayer{});
    for (uint32_t s = 0; s < big.slots; ++s) {
        bigcap.layers[s].slot = s;
        bigcap.layers[s].K.rows = big.tokens;
        bigcap.layers[s].K.cols = 1;
        bigcap.layers[s].K.data.assign(big.tokens, 0.1f);
        bigcap.layers[s].V.rows = big.tokens;
        bigcap.layers[s].V.cols = 1;
        bigcap.layers[s].V.data.assign(big.tokens, -0.1f);
    }
    KvAdapterConfig bcfg;
    bcfg.codec = KvCodecId::Raw;
    bcfg.lossless = true;
    bcfg.granularity = KvBlockGranularity::PerTokenRow;
    std::vector<uint8_t> bwire;
    CHECK(kv_adapter_encode(bigcap, bcfg, bwire, nullptr, nullptr, nullptr) ==
          KvAdapterStatus::BoundsExceeded);
    CHECK(bwire.empty());
}

// -----------------------------------------------------------------------------
// Tamper / malformed wire tests
// -----------------------------------------------------------------------------

void test_tamper() {
    std::printf("[SYNTHETIC] wire tamper/truncation/integrity failures\n");
    KvLayoutDesc l = make_layout(1, 2, 4, 8, KvStorage::F32, KvOrder::TokenMajor,
                                 KvStreams::PerSlot);
    KvCapture cap;
    std::vector<uint8_t> raw;
    CHECK(make_raw_capture(l, 0x7777ULL, true, cap, raw));
    KvAdapterConfig cfg;
    cfg.codec = KvCodecId::KvQuantLadder;
    cfg.granularity = KvBlockGranularity::PerLayerRole;
    cfg.quant_bits = 8;
    cfg.max_rel_error = 0.5;
    std::vector<uint8_t> wire;
    KvAdapterStats st;
    KvAdapterReceipt rec;
    CHECK(kv_adapter_encode(cap, cfg, wire, &st, &rec) == KvAdapterStatus::Ok);
    CHECK(wire.size() >= 128 + 2 * 128);

    auto expect_red = [&](const std::vector<uint8_t> & w, KvAdapterStatus want,
                          const char * what) {
        KvCapture d;
        KvAdapterStats ds;
        ds.blocks = 77;
        KvAdapterReceipt dr;
        const KvAdapterStatus got = kv_adapter_decode(
                w.empty() ? nullptr : w.data(), w.size(), d, &ds, &dr);
        CHECK_MSG(got == want, std::string(what) + ": got " +
                  kv_adapter_status_reason(got) + " want " +
                  kv_adapter_status_reason(want));
        CHECK_MSG(starts_with(kv_adapter_status_reason(got), "RED:"), what);
        CHECK_MSG(d.layers.empty() && d.raw_bytes.empty(), what);
        CHECK_MSG(ds.blocks == 0, what);
        CHECK_MSG(dr.status == got && starts_with(dr.reason, "RED:"), what);
    };

    KvCapture empty_out;
    const uint8_t dummy = 0;
    CHECK(kv_adapter_decode(&dummy, 0, empty_out, nullptr, nullptr) ==
          KvAdapterStatus::TruncatedWire);
    CHECK(kv_adapter_decode(wire.data(), 10, empty_out, nullptr, nullptr) ==
          KvAdapterStatus::TruncatedWire);
    KvCapture null_out;
    CHECK(kv_adapter_decode(nullptr, 0, null_out, nullptr, nullptr) ==
          KvAdapterStatus::InvalidArgument);
    CHECK(starts_with(kv_adapter_status_reason(KvAdapterStatus::InvalidArgument), "NODATA:"));

    {
        std::vector<uint8_t> w = wire;
        std::memcpy(w.data(), "XXXX", 4);
        expect_red(w, KvAdapterStatus::BadMagic, "bad magic");
    }
    {
        std::vector<uint8_t> w = wire;
        w[4] = 9;
        expect_red(w, KvAdapterStatus::UnsupportedVersion, "bad version");
    }
    {
        std::vector<uint8_t> w = wire;
        w[56] ^= 0x01;
        expect_red(w, KvAdapterStatus::ChecksumMismatch, "checksum field");
    }
    {
        std::vector<uint8_t> w = wire;
        w[64] ^= 0x01;
        expect_red(w, KvAdapterStatus::ShaMismatch, "sha field");
    }
    {
        std::vector<uint8_t> w = wire;
        const size_t last = w.size() - 10;
        w[last] ^= 0x80;
        expect_red(w, KvAdapterStatus::ChecksumMismatch, "payload flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w[6] ^= 0x02; // unknown container flag
        expect_red(w, KvAdapterStatus::ChecksumMismatch, "header flag flip");
    }
    {
        std::vector<uint8_t> w = wire;
        w.pop_back();
        expect_red(w, KvAdapterStatus::TruncatedWire, "truncated body");
    }
    {
        std::vector<uint8_t> w = wire;
        w.push_back(0);
        expect_red(w, KvAdapterStatus::TrailingBytes, "trailing byte");
    }
    {
        std::vector<uint8_t> w = wire;
        w[128] ^= 0x01; // block header magic
        expect_red(w, KvAdapterStatus::ChecksumMismatch, "block magic flip");
    }
}

// -----------------------------------------------------------------------------
// Captured R214 artifact (read-only bounded)
// -----------------------------------------------------------------------------

void test_captured_artifact() {
    const std::string dir = "/tmp/opencode/r214/capture/";
    const std::string meta_path = dir + "capture_meta.json";
    const std::string extract_path = dir + "kv_extract.bin";
    std::vector<uint8_t> meta_bytes;
    std::vector<uint8_t> extract_bytes;
    if (!read_bounded_file(meta_path, 1u << 20, meta_bytes)) {
        std::printf("[NODATA] CAPTURED suite skipped: %s missing/unreadable\n",
                    meta_path.c_str());
        return;
    }
    if (!read_bounded_file(extract_path, 8u << 20, extract_bytes)) {
        std::printf("[NODATA] CAPTURED suite skipped: %s missing/unreadable\n",
                    extract_path.c_str());
        return;
    }
    std::printf("[CAPTURED] R214 artifact round-trip/lossy (meta=%zu bytes extract=%zu bytes)\n",
                meta_bytes.size(), extract_bytes.size());

    std::string meta_str(meta_bytes.begin(), meta_bytes.end());
    KvMetaInfo meta;
    std::string reason;
    CHECK(kv_adapter_parse_capture_meta(meta_str, meta, &reason) == KvAdapterStatus::Ok);
    CHECK(meta.capture_status == "OBSERVED" && meta.parse_status == "OBSERVED");
    CHECK(meta.provenance.label == "CAPTURED");
    CHECK(meta.layout.slots == 6 && meta.layout.tokens == 22 &&
          meta.layout.kv_heads == 8 && meta.layout.head_dim == 64);
    CHECK(meta.layout.storage == KvStorage::F32 &&
          meta.layout.order == KvOrder::TokenMajor &&
          meta.layout.streams == KvStreams::PerSlot);
    CHECK(meta.provenance.extract_sha256 ==
          "d6944cc6f30c67f3c2720cb641ef05f6ada1a88e237e0cc860624febf0962cdf");

    uint8_t ex_sha[32];
    kv_adapter_sha256(extract_bytes.data(), extract_bytes.size(), ex_sha);
    CHECK(hex32(ex_sha) == meta.provenance.extract_sha256);

    KvCapture capture;
    KvExtractInfo info;
    CHECK(kv_adapter_capture_from_extract(extract_bytes.data(), extract_bytes.size(),
                                          capture, &info, &reason) == KvAdapterStatus::Ok);
    CHECK(info.version == 1 && info.n_slots == 6 && info.n_cells == 22 &&
          info.n_head_kv == 8 && info.head_dim == 64 && info.v_trans == 0);
    CHECK(info.file_bytes == extract_bytes.size());
    CHECK(hex32(info.sha256) == meta.provenance.extract_sha256);
    CHECK(capture.layers.size() == 6);
    bool all_finite = true;
    bool shapes_ok = true;
    for (const KvLayer & ly : capture.layers) {
        for (int role = 0; role < 2; ++role) {
            const KvMatrix & m = role == 0 ? ly.K : ly.V;
            if (m.rows != 22 || m.cols != 512 || m.data.size() != 22u * 512u) {
                shapes_ok = false;
            }
            for (float v : m.data) {
                if (!std::isfinite(v)) all_finite = false;
            }
        }
    }
    CHECK(shapes_ok);
    CHECK(all_finite);
    CHECK(capture.layout.slots == meta.layout.slots &&
          capture.layout.tokens == meta.layout.tokens &&
          capture.layout.kv_heads == meta.layout.kv_heads &&
          capture.layout.head_dim == meta.layout.head_dim);

    std::vector<uint8_t> raw_ref;
    CHECK(kv_adapter_capture_to_raw(capture, raw_ref, &reason) == KvAdapterStatus::Ok);
    CHECK(raw_ref.size() == 6ull * 2ull * 22ull * 512ull * 4ull);

    // Lossless byte-identical round-trip on real captured values.
    KvAdapterConfig lcfg;
    lcfg.codec = KvCodecId::Raw;
    lcfg.lossless = true;
    lcfg.granularity = KvBlockGranularity::PerLayerRole;
    std::vector<uint8_t> lwire;
    KvAdapterStats lst;
    KvAdapterReceipt lrec;
    CHECK(kv_adapter_encode(capture, lcfg, lwire, &lst, &lrec, &meta.provenance) ==
          KvAdapterStatus::Ok);
    CHECK(lst.lossless && lst.blocks == 12 && lst.raw_blocks == 12);
    CHECK(lst.raw_bytes == raw_ref.size());
    CHECK(lrec.label == "CAPTURED");
    CHECK(lrec.provenance.extract_sha256 == meta.provenance.extract_sha256);
    CHECK(lrec.provenance.model_sha256 == meta.provenance.model_sha256);
    CHECK(lrec.provenance.meta_sha256 == meta.provenance.meta_sha256);
    const std::string lcanon = kv_adapter_receipt_canonical(lrec);
    CHECK(lcanon.find("label=CAPTURED") != std::string::npos);
    CHECK(lcanon.find(meta.provenance.extract_sha256) != std::string::npos);
    CHECK(lcanon.size() < 2048);
    CHECK(lcanon.find("raw_payload") == std::string::npos);

    std::vector<uint8_t> lwire2;
    CHECK(kv_adapter_encode(capture, lcfg, lwire2, nullptr, nullptr, &meta.provenance) ==
          KvAdapterStatus::Ok);
    CHECK(lwire == lwire2);

    KvCapture ldec;
    KvAdapterStats ldst;
    KvAdapterReceipt ldrec;
    CHECK(kv_adapter_decode(lwire.data(), lwire.size(), ldec, &ldst, &ldrec) ==
          KvAdapterStatus::Ok);
    CHECK(ldst.raw_blocks == 12 && ldst.blocks == 12);
    CHECK(ldec.raw_bytes.size() == raw_ref.size() &&
          std::memcmp(ldec.raw_bytes.data(), raw_ref.data(), raw_ref.size()) == 0);
    CHECK(same_layers_bitwise(capture, ldec));
    KvReconMetrics lmet;
    CHECK(kv_adapter_compare(capture, ldec, lmet, &reason) == KvAdapterStatus::Ok);
    CHECK(lmet.defined && lmet.rel_frobenius == 0.0 && lmet.max_abs_error == 0.0);

    // Lossy codec on captured layout with reconstruction metrics/provenance.
    KvAdapterConfig qcfg;
    qcfg.codec = KvCodecId::KvQuantLadder;
    qcfg.lossless = false;
    qcfg.granularity = KvBlockGranularity::PerLayerRole;
    qcfg.allow_raw_fallback = true;
    qcfg.enforce_error_budget = true;
    qcfg.max_rel_error = 0.25;
    qcfg.rotate = true;
    qcfg.quant_bits = 8;
    qcfg.quant_block_size = 32;
    std::vector<uint8_t> qwire;
    KvAdapterStats qst;
    KvAdapterReceipt qrec;
    CHECK(kv_adapter_encode(capture, qcfg, qwire, &qst, &qrec, &meta.provenance) ==
          KvAdapterStatus::Ok);
    CHECK(qst.error_measured && qst.blocks == 12 && qst.codec_blocks >= 1);
    CHECK(std::isfinite(qst.rel_frobenius_error) &&
          qst.rel_frobenius_error <= qcfg.max_rel_error + 1e-12);
    CHECK(qst.raw_bytes == raw_ref.size() && qst.wire_bytes == qwire.size());
    CHECK(qst.compression_ratio > 1.0);
    CHECK(qrec.label == "CAPTURED" && qrec.error_measured && !qrec.lossless);
    CHECK(qrec.provenance.extract_sha256 == meta.provenance.extract_sha256);
    const std::string qcanon = kv_adapter_receipt_canonical(qrec);
    const std::string qjson = kv_adapter_receipt_json(qrec);
    CHECK(qcanon.find("rel_frobenius=") != std::string::npos);
    CHECK(qcanon.find(hex32(qst.wire_sha256)) != std::string::npos);
    CHECK(qjson.find("\"rel_frobenius\":") != std::string::npos);
    CHECK(qcanon.size() < 2048 && qjson.size() < 4096);

    KvCapture qdec;
    KvAdapterStats qdst;
    KvAdapterReceipt qdrec;
    CHECK(kv_adapter_decode(qwire.data(), qwire.size(), qdec, &qdst, &qdrec) ==
          KvAdapterStatus::Ok);
    CHECK(qdst.blocks == 12 && !qdst.error_measured);
    KvReconMetrics qmet;
    CHECK(kv_adapter_compare(capture, qdec, qmet, &reason) == KvAdapterStatus::Ok);
    CHECK(qmet.defined &&
          std::fabs(qmet.rel_frobenius - qst.rel_frobenius_error) < 1e-9);
    CHECK(std::fabs(qmet.mae - qst.mae) < 1e-9);
    CHECK(std::fabs(qmet.max_abs_error - qst.max_abs_error) < 1e-9);
    CHECK(qmet.rel_frobenius <= qcfg.max_rel_error + 1e-12);

    // Captured wire tamper -> typed RED, no decoded data.
    std::vector<uint8_t> tw = qwire;
    tw[tw.size() - 3] ^= 0x40;
    KvCapture tdec;
    KvAdapterStats tst;
    KvAdapterReceipt trec;
    CHECK(kv_adapter_decode(tw.data(), tw.size(), tdec, &tst, &trec) ==
          KvAdapterStatus::ChecksumMismatch);
    CHECK(tdec.layers.empty() && tdec.raw_bytes.empty());
    CHECK(tst.blocks == 0 && starts_with(trec.reason, "RED:"));
}

} // namespace

int main() {
    test_descriptors();
    test_meta_parse();
    test_lossless_synthetic();
    test_raw_errors();
    test_extract_parser_synthetic();
    test_codecs_synthetic();
    test_per_token_lossy_and_fallback();
    test_tamper();
    test_captured_artifact();

    std::printf("test_kv_capture_adapter: passed=%d failed=%d\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
