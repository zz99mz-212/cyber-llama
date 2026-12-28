// Standalone C++17 deterministic unit suite for:
//   cyber_llama::gguf_probe (bounded GGUF metadata prober prototype)
// Zero external test framework dependencies.

#include "cyber_llama/gguf_probe.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using cyber_llama::gguf_probe::CapabilityDescriptor;
using cyber_llama::gguf_probe::GgufType;
using cyber_llama::gguf_probe::MetadataEntry;
using cyber_llama::gguf_probe::ProbeLimits;
using cyber_llama::gguf_probe::ProbeResult;
using cyber_llama::gguf_probe::ProbeStatus;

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

bool nearly(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

bool has_missing(const CapabilityDescriptor & d, const std::string & field) {
    const auto missing = cyber_llama::gguf_probe::missing_capability_fields(d);
    for (const auto & m : missing) {
        if (m == field) return true;
    }
    return false;
}

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

const MetadataEntry * find_entry(const ProbeResult & r, const std::string & key) {
    for (const auto & e : r.metadata) {
        if (e.key == key) return &e;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Synthetic GGUF fixture builders
// ---------------------------------------------------------------------------

struct Buf {
    std::vector<uint8_t> b;

    void raw(const void * p, size_t n) {
        if (n == 0) return;
        const uint8_t * c = static_cast<const uint8_t *>(p);
        b.insert(b.end(), c, c + n);
    }
    void u8(uint8_t v) { b.push_back(v); }
    void u16(uint16_t v) {
        u8(static_cast<uint8_t>(v & 0xffu));
        u8(static_cast<uint8_t>((v >> 8u) & 0xffu));
    }
    void u32(uint32_t v) {
        for (unsigned i = 0; i < 4; ++i) {
            u8(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
        }
    }
    void u64(uint64_t v) {
        for (unsigned i = 0; i < 8; ++i) {
            u8(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
        }
    }
    void i8(int8_t v) { u8(static_cast<uint8_t>(v)); }
    void i16(int16_t v) { u16(static_cast<uint16_t>(v)); }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void f64(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u64(bits);
    }
    void str(const std::string & s) {
        u64(s.size());
        raw(s.data(), s.size());
    }
};

struct Meta {
    Buf body;
    uint64_t count = 0;

    void key(const std::string & k) {
        body.str(k);
        ++count;
    }
    void add_str(const std::string & k, const std::string & v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::String));
        body.str(v);
    }
    void add_u8(const std::string & k, uint8_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::UInt8));
        body.u8(v);
    }
    void add_i8(const std::string & k, int8_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Int8));
        body.i8(v);
    }
    void add_u16(const std::string & k, uint16_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::UInt16));
        body.u16(v);
    }
    void add_i16(const std::string & k, int16_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Int16));
        body.i16(v);
    }
    void add_u32(const std::string & k, uint32_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::UInt32));
        body.u32(v);
    }
    void add_i32(const std::string & k, int32_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Int32));
        body.i32(v);
    }
    void add_f32(const std::string & k, float v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Float32));
        body.f32(v);
    }
    void add_bool(const std::string & k, bool v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Bool));
        body.u8(v ? 1u : 0u);
    }
    void add_u64(const std::string & k, uint64_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::UInt64));
        body.u64(v);
    }
    void add_i64(const std::string & k, int64_t v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Int64));
        body.i64(v);
    }
    void add_f64(const std::string & k, double v) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Float64));
        body.f64(v);
    }
    void begin_array(const std::string & k, uint32_t elem_type, uint64_t len) {
        key(k);
        body.u32(static_cast<uint32_t>(GgufType::Array));
        body.u32(elem_type);
        body.u64(len);
    }
    void add_str_array(const std::string & k, const std::vector<std::string> & vals) {
        begin_array(k, static_cast<uint32_t>(GgufType::String), vals.size());
        for (const auto & s : vals) body.str(s);
    }
    void add_u32_array(const std::string & k, const std::vector<uint32_t> & vals) {
        begin_array(k, static_cast<uint32_t>(GgufType::UInt32), vals.size());
        for (uint32_t v : vals) body.u32(v);
    }
};

std::vector<uint8_t> make_gguf(uint32_t version, const Buf & meta_body, uint64_t meta_count,
                               const Buf & tensor_body, uint64_t tensor_count) {
    Buf out;
    out.raw("GGUF", 4);
    out.u32(version);
    out.u64(tensor_count);
    out.u64(meta_count);
    out.raw(meta_body.b.data(), meta_body.b.size());
    out.raw(tensor_body.b.data(), tensor_body.b.size());
    return out.b;
}

std::vector<uint8_t> raw_header(uint32_t version, uint64_t tensor_count, uint64_t kv_count) {
    Buf out;
    out.raw("GGUF", 4);
    out.u32(version);
    out.u64(tensor_count);
    out.u64(kv_count);
    return out.b;
}

void add_tensor(Buf & t, const std::string & name, const std::vector<int64_t> & dims,
                uint32_t type, uint64_t offset) {
    t.str(name);
    t.u32(static_cast<uint32_t>(dims.size()));
    for (int64_t d : dims) t.i64(d);
    t.u32(type);
    t.u64(offset);
}

void write_nested_array(Buf & b, uint32_t levels) {
    if (levels <= 1) {
        b.u32(static_cast<uint32_t>(GgufType::UInt8)); // element type
        b.u64(1);                                      // element count
        b.u8(5);
    } else {
        b.u32(static_cast<uint32_t>(GgufType::Array)); // element type = array
        b.u64(1);
        write_nested_array(b, levels - 1);
    }
}

void add_nested_array(Meta & m, const std::string & k, uint32_t levels) {
    m.key(k);
    m.body.u32(static_cast<uint32_t>(GgufType::Array));
    write_nested_array(m.body, levels);
}

std::vector<uint8_t> make_valid_fixture(uint32_t version = 3) {
    Meta m;
    m.add_str("general.architecture", "llama");
    m.add_str("general.name", "tiny-llama");
    m.add_u32("general.file_type", 15u);
    m.add_u32("llama.block_count", 4u);
    m.add_u32("llama.embedding_length", 64u);
    m.add_u32("llama.attention.head_count", 4u);
    m.add_u32("llama.attention.head_count_kv", 2u);
    m.add_u32("llama.attention.key_length", 16u);
    m.add_u32("llama.attention.value_length", 16u);
    m.add_u32("llama.context_length", 2048u);
    m.add_u32("llama.vocab_size", 128u);
    m.add_u32("llama.rope.dimension_count", 16u);
    m.add_f32("llama.rope.freq_base", 10000.0f);
    m.add_f32("llama.rope.freq_scale", 0.5f);
    m.add_str("llama.rope.scaling.type", "yarn");
    m.add_u32("llama.attention.sliding_window", 256u);
    m.add_u32("llama.loop_count", 2u);

    // Scalar type coverage.
    m.add_u8("test.u8", 200u);
    m.add_i8("test.i8", -5);
    m.add_u16("test.u16", 65530u);
    m.add_i16("test.i16", -1234);
    m.add_i32("test.i32", -123456);
    m.add_u64("test.u64", 0x1122334455667788ULL);
    m.add_i64("test.i64", -9000000000LL);
    m.add_f64("test.f64", 3.25);
    m.add_bool("test.bool", true);

    // Array coverage (including nested arrays).
    m.add_str_array("test.arr_str", {"a", "b", "c"});
    m.add_u32_array("test.arr_u32", {7u, 8u, 9u});
    add_nested_array(m, "test.nested", 2u);

    Buf tensors;
    add_tensor(tensors, "blk.0.attn_q.weight", {64, 64}, 12u, 0u);
    add_tensor(tensors, "blk.1.ffn_down.weight", {64, 128}, 14u, 4096u);
    return make_gguf(version, m.body, m.count, tensors, 2u);
}

std::vector<uint8_t> make_minimal_gguf(uint32_t version, const std::string & arch) {
    Meta m;
    m.add_str("general.architecture", arch);
    Buf empty;
    return make_gguf(version, m.body, m.count, empty, 0u);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_sha256_status_and_limits() {
    using namespace cyber_llama::gguf_probe;
    CHECK(digest_sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(digest_sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(digest_sha256_hex(std::string("abc")).size() == 64u);

    CHECK(std::string(probe_status_reason(ProbeStatus::Ok)) == "OK");
    CHECK(contains(probe_status_reason(ProbeStatus::BadMagic), "RED:"));
    CHECK(contains(probe_status_reason(ProbeStatus::Truncated), "RED:"));
    CHECK(contains(probe_status_reason(ProbeStatus::FileNotFound), "NODATA:"));
    CHECK(std::string(probe_status_name(ProbeStatus::LimitExceeded)) == "LimitExceeded");

    ProbeLimits lim;
    std::string reason;
    CHECK(validate_probe_limits(lim, &reason));
    CHECK(reason == "OK");

    lim.max_array_depth = 0;
    CHECK(!validate_probe_limits(lim, &reason));
    CHECK(contains(reason, "RED:"));
    lim = ProbeLimits{};
    lim.max_array_depth = kHardMaxArrayDepth + 1;
    CHECK(!validate_probe_limits(lim, &reason));
    lim = ProbeLimits{};
    lim.max_metadata_bytes = 0;
    CHECK(!validate_probe_limits(lim, &reason));
    lim = ProbeLimits{};
    lim.max_probe_bytes = kHardMaxProbeBytes + 1;
    CHECK(!validate_probe_limits(lim, &reason));

    ProbeResult bad = probe_buffer(nullptr, 10, ProbeLimits{});
    CHECK(bad.status == ProbeStatus::InvalidArgument);
    CHECK(bad.reason == "RED:invalid-argument");

    ProbeResult invalid_lim = probe_buffer(nullptr, 0, lim);
    CHECK(invalid_lim.status == ProbeStatus::InvalidArgument);

    std::vector<uint8_t> empty;
    ProbeResult empty_res = probe_buffer(empty);
    CHECK(empty_res.status == ProbeStatus::Truncated);
    CHECK(empty_res.reason == "RED:truncated");
    CHECK(empty_res.metadata.empty());
}

void test_valid_fixture_v3() {
    using namespace cyber_llama::gguf_probe;
    const std::vector<uint8_t> bytes = make_valid_fixture(3);
    ProbeResult r = probe_buffer(bytes);
    CHECK(r.status == ProbeStatus::Ok);
    CHECK(r.reason == "OK");
    CHECK(r.detail.empty());
    CHECK(r.bytes_consumed > 24u);
    CHECK(r.bytes_consumed <= bytes.size());

    const CapabilityDescriptor & d = r.descriptor;
    CHECK(d.architecture.has_value() && *d.architecture == "llama");
    CHECK(d.name.has_value() && *d.name == "tiny-llama");
    CHECK(d.block_count.has_value() && *d.block_count == 4u);
    CHECK(d.embedding_length.has_value() && *d.embedding_length == 64u);
    CHECK(d.head_count.has_value() && *d.head_count == 4u);
    CHECK(d.head_count_kv.has_value() && *d.head_count_kv == 2u);
    CHECK(!d.head_count_kv_per_layer.has_value());
    CHECK(d.head_dim_k.has_value() && *d.head_dim_k == 16u);
    CHECK(d.head_dim_v.has_value() && *d.head_dim_v == 16u);
    CHECK(d.context_length.has_value() && *d.context_length == 2048u);
    CHECK(d.vocab_size.has_value() && *d.vocab_size == 128u);
    CHECK(d.sliding_window.has_value() && *d.sliding_window == 256u);
    CHECK(d.rope_dimension_count.has_value() && *d.rope_dimension_count == 16u);
    CHECK(d.rope_freq_base.has_value() && nearly(*d.rope_freq_base, 10000.0));
    CHECK(d.rope_freq_scale.has_value() && nearly(*d.rope_freq_scale, 0.5));
    CHECK(d.rope_scaling_type.has_value() && *d.rope_scaling_type == "yarn");
    CHECK(d.file_type.has_value() && *d.file_type == 15u);
    CHECK(d.quantization.has_value() && *d.quantization == "Q4_K_M");
    CHECK(d.tensor_count.has_value() && *d.tensor_count == 2u);
    CHECK(d.metadata_kv_count.has_value() && *d.metadata_kv_count == r.metadata.size());
    CHECK(!d.moe.has_value());
    CHECK(!d.recurrent.has_value());

    // Tensor hints (tie 1:1 resolved to lower code deterministically).
    CHECK(d.tensor_type_histogram.size() == 2u);
    CHECK(d.tensor_type_histogram[0].first == 12u && d.tensor_type_histogram[0].second == 1u);
    CHECK(d.tensor_type_histogram[1].first == 14u && d.tensor_type_histogram[1].second == 1u);
    CHECK(d.dominant_tensor_type_code.has_value() && *d.dominant_tensor_type_code == 12u);
    CHECK(d.dominant_tensor_type.has_value() && *d.dominant_tensor_type == "Q4_K");
    CHECK(d.loop_hints.size() == 1u);
    CHECK(d.loop_hints[0].key == "llama.loop_count");
    CHECK(d.loop_hints[0].value == "2");
    CHECK(!d.loop_hints_truncated);

    // Metadata values / scalar types / arrays / nested arrays.
    const MetadataEntry * e_u8 = find_entry(r, "test.u8");
    const MetadataEntry * e_i8 = find_entry(r, "test.i8");
    const MetadataEntry * e_u16 = find_entry(r, "test.u16");
    const MetadataEntry * e_i16 = find_entry(r, "test.i16");
    const MetadataEntry * e_i32 = find_entry(r, "test.i32");
    const MetadataEntry * e_u64 = find_entry(r, "test.u64");
    const MetadataEntry * e_i64 = find_entry(r, "test.i64");
    const MetadataEntry * e_f64 = find_entry(r, "test.f64");
    const MetadataEntry * e_bool = find_entry(r, "test.bool");
    CHECK(e_u8 != nullptr && e_u8->value.type == GgufType::UInt8 && e_u8->value.uint_value == 200u);
    CHECK(e_i8 != nullptr && e_i8->value.type == GgufType::Int8 && e_i8->value.int_value == -5);
    CHECK(e_u16 != nullptr && e_u16->value.uint_value == 65530u);
    CHECK(e_i16 != nullptr && e_i16->value.int_value == -1234);
    CHECK(e_i32 != nullptr && e_i32->value.int_value == -123456);
    CHECK(e_u64 != nullptr && e_u64->value.uint_value == 0x1122334455667788ULL);
    CHECK(e_i64 != nullptr && e_i64->value.int_value == -9000000000LL);
    CHECK(e_f64 != nullptr && nearly(e_f64->value.float_value, 3.25));
    CHECK(e_bool != nullptr && e_bool->value.type == GgufType::Bool && e_bool->value.bool_value);

    const MetadataEntry * arr = find_entry(r, "test.arr_str");
    CHECK(arr != nullptr && arr->value.type == GgufType::Array);
    CHECK(arr != nullptr && arr->value.array_count == 3u);
    CHECK(arr != nullptr && arr->value.array_values.size() == 3u);
    if (arr != nullptr && arr->value.array_values.size() == 3u) {
        CHECK(arr->value.array_values[1].type == GgufType::String);
        CHECK(arr->value.array_values[1].string_value == "b");
    }
    const MetadataEntry * nested = find_entry(r, "test.nested");
    CHECK(nested != nullptr && nested->value.type == GgufType::Array);
    CHECK(nested != nullptr && nested->value.array_count == 1u);
    CHECK(nested != nullptr && nested->value.array_values.size() == 1u);
    if (nested != nullptr && nested->value.array_values.size() == 1u) {
        const auto & inner = nested->value.array_values[0];
        CHECK(inner.type == GgufType::Array);
        CHECK(inner.array_count == 1u);
        CHECK(inner.array_values.size() == 1u);
        if (inner.array_values.size() == 1u) {
            CHECK(inner.array_values[0].type == GgufType::UInt8);
            CHECK(inner.array_values[0].uint_value == 5u);
        }
    }

    // Canonical JSON + digest determinism.
    const std::string json1 = descriptor_canonical_json(d);
    const ProbeResult r2 = probe_buffer(bytes);
    const std::string json2 = descriptor_canonical_json(r2.descriptor);
    CHECK(json1 == json2);
    CHECK(descriptor_sha256(d) == descriptor_sha256(r2.descriptor));
    CHECK(descriptor_sha256(d).size() == 64u);
    CHECK(contains(json1, "\"architecture\":\"llama\""));
    CHECK(contains(json1, "\"block_count\":4"));
    CHECK(contains(json1, "\"quantization\":\"Q4_K_M\""));
    CHECK(contains(json1, "\"moe\":\"NODATA:missing\""));
    CHECK(contains(json1, "\"tensor_type_histogram\":[{\"code\":12,\"count\":1,\"name\":\"Q4_K\"}"));
    CHECK(result_canonical_json(r) == result_canonical_json(r2));
    CHECK(contains(result_canonical_json(r), "\"status\":\"Ok\""));

    CHECK(has_missing(d, "moe"));
    CHECK(has_missing(d, "recurrent"));
    CHECK(!has_missing(d, "architecture"));
    CHECK(!has_missing(d, "block_count"));
}

void test_versions_and_endianness() {
    using namespace cyber_llama::gguf_probe;
    ProbeResult v2 = probe_buffer(make_minimal_gguf(2, "mamba"));
    CHECK(v2.status == ProbeStatus::Ok);
    CHECK(v2.descriptor.architecture.has_value() && *v2.descriptor.architecture == "mamba");

    for (uint32_t bad_ver : {0u, 1u, 4u, 99u, 0x03000000u}) {
        if (bad_ver == 0x03000000u) continue; // covered by big-endian version test below
        ProbeResult bad = probe_buffer(raw_header(bad_ver, 0, 0));
        CHECK(bad.status == ProbeStatus::UnsupportedVersion);
        CHECK(bad.reason == "RED:unsupported-version");
        CHECK(bad.metadata.empty());
    }

    // Bad magic (little-endian bytes not GGUF).
    {
        Buf b;
        b.raw("GGUX", 4);
        b.u32(3);
        b.u64(0);
        b.u64(0);
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::BadMagic);
        CHECK(r.reason == "RED:bad-magic");
    }

    // Big-endian magic "FUGG".
    {
        Buf b;
        b.raw("FUGG", 4);
        b.u32(0x03000000u);
        b.u64(0);
        b.u64(0);
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::ByteOrderNotLittleEndian);
        CHECK(r.reason == "RED:not-little-endian");
    }

    // Little-endian magic, big-endian version bytes 00 00 00 03.
    {
        std::vector<uint8_t> b = {'G', 'G', 'U', 'F', 0, 0, 0, 3,
                                  0, 0, 0, 0, 0, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0};
        ProbeResult r = probe_buffer(b);
        CHECK(r.status == ProbeStatus::ByteOrderNotLittleEndian);
        CHECK(r.reason == "RED:not-little-endian");
    }

    // Big-endian header counts with valid LE magic+version would fail count
    // bounds as truncated/malformed; just ensure no crash and typed rejection.
    {
        std::vector<uint8_t> b = {'G', 'G', 'U', 'F', 3, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 1,
                                  0, 0, 0, 0, 0, 0, 0, 0};
        ProbeResult r = probe_buffer(b);
        CHECK(r.status != ProbeStatus::Ok);
        CHECK(contains(r.reason, "RED:"));
    }
}

void test_truncation_prefixes() {
    using namespace cyber_llama::gguf_probe;
    const std::vector<uint8_t> full = make_valid_fixture(3);
    for (size_t len = 0; len < full.size(); ++len) {
        std::vector<uint8_t> prefix(full.begin(), full.begin() + static_cast<long>(len));
        ProbeResult r = probe_buffer(prefix);
        CHECK_MSG(r.status != ProbeStatus::Ok,
                  "prefix accepted at len=" + std::to_string(len));
        CHECK_MSG(contains(r.reason, "RED:"),
                  "non-RED reason at len=" + std::to_string(len) + ": " + r.reason);
        CHECK(r.metadata.empty());
        CHECK(r.bytes_consumed == 0u);
    }
    ProbeResult ok = probe_buffer(full);
    CHECK(ok.status == ProbeStatus::Ok);
}

void test_malformed_metadata() {
    using namespace cyber_llama::gguf_probe;

    // Invalid metadata type code 13.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 1);
        b.raw(h.data(), h.size());
        b.str("x");
        b.u32(13);
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::UnsupportedType);
        CHECK(r.reason == "RED:unsupported-type");
    }

    // Oversized string length.
    {
        ProbeLimits lim;
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 1);
        b.raw(h.data(), h.size());
        b.str("s");
        b.u32(static_cast<uint32_t>(GgufType::String));
        b.u64(lim.max_string_bytes + 1u);
        ProbeResult r = probe_buffer(b.b, lim);
        CHECK(r.status == ProbeStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }

    // Truncated string value.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 1);
        b.raw(h.data(), h.size());
        b.str("s");
        b.u32(static_cast<uint32_t>(GgufType::String));
        b.u64(100);
        b.raw("hello", 5);
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::Truncated);
        CHECK(r.reason == "RED:truncated");
    }

    // Oversized kv_count vs explicit limit.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 65537);
        b.raw(h.data(), h.size());
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }

    // kv_count claims more entries than remaining bytes.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 2);
        b.raw(h.data(), h.size());
        // no entries at all
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::Truncated);
        CHECK(r.reason == "RED:truncated");
    }

    // Oversized tensor_count.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 262145, 0);
        b.raw(h.data(), h.size());
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::LimitExceeded);
    }

    // Bool value 2.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 1);
        b.raw(h.data(), h.size());
        b.str("flag");
        b.u32(static_cast<uint32_t>(GgufType::Bool));
        b.u8(2);
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::MalformedMetadata);
        CHECK(r.reason == "RED:malformed-metadata");
    }

    // Empty metadata key.
    {
        Buf b;
        const std::vector<uint8_t> h = raw_header(3, 0, 1);
        b.raw(h.data(), h.size());
        b.str("");
        b.u32(static_cast<uint32_t>(GgufType::UInt8));
        b.u8(1);
        ProbeResult r = probe_buffer(b.b);
        CHECK(r.status == ProbeStatus::MalformedMetadata);
    }

    // Invalid general.alignment (0 / non-power-of-two / too large).
    for (uint64_t bad_align : {0ULL, 24ULL, (1ULL << 25)}) {
        Meta m;
        m.add_u32("general.alignment", static_cast<uint32_t>(bad_align));
        Buf empty;
        const std::vector<uint8_t> bytes =
                make_gguf(3, m.body, m.count, empty, 0u);
        ProbeResult r = probe_buffer(bytes);
        CHECK(r.status == ProbeStatus::MalformedMetadata);
        CHECK(r.reason == "RED:malformed-metadata");
    }
    {
        Meta m;
        m.add_u32("general.alignment", 64u);
        Buf empty;
        const std::vector<uint8_t> bytes = make_gguf(3, m.body, m.count, empty, 0u);
        ProbeResult r = probe_buffer(bytes);
        CHECK(r.status == ProbeStatus::Ok);
    }

    // Metadata byte budget exceeded (with consistent smaller limits).
    {
        const std::vector<uint8_t> full = make_valid_fixture(3);
        ProbeLimits lim;
        lim.max_metadata_bytes = 64;
        lim.max_string_bytes = 64;
        lim.max_key_bytes = 64;
        lim.max_tensor_name_bytes = 64;
        ProbeResult r = probe_buffer(full, lim);
        CHECK(r.status == ProbeStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }
}

void test_tensor_info_rejections() {
    using namespace cyber_llama::gguf_probe;
    Buf empty_meta;

    auto probe_single_tensor = [&](Buf tensors, uint64_t count, const ProbeLimits & lim) {
        return probe_buffer(make_gguf(3, empty_meta, 0, tensors, count), lim);
    };

    // Zero n_dims.
    {
        Buf t;
        t.str("w");
        t.u32(0);
        t.u32(0);
        t.u64(0);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::MalformedMetadata);
    }

    // Too many dims.
    {
        Buf t;
        t.str("w");
        t.u32(9);
        for (int i = 0; i < 9; ++i) t.i64(2);
        t.u32(0);
        t.u64(0);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::LimitExceeded);
    }

    // Negative and zero dims.
    for (int64_t bad_dim : {-3LL, 0LL}) {
        Buf t;
        t.str("w");
        t.u32(1);
        t.i64(bad_dim);
        t.u32(0);
        t.u64(0);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::MalformedMetadata);
        CHECK(r.reason == "RED:malformed-metadata");
    }

    // Dimension product overflow.
    {
        Buf t;
        t.str("w");
        t.u32(2);
        t.i64(static_cast<int64_t>(1ULL << 40));
        t.i64(static_cast<int64_t>(1ULL << 40));
        t.u32(0);
        t.u64(0);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::MalformedMetadata);
    }

    // Oversized tensor offset.
    {
        Buf t;
        add_tensor(t, "w", {4, 4}, 0u, std::numeric_limits<uint64_t>::max());
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }

    // Unsupported tensor type code.
    {
        Buf t;
        add_tensor(t, "w", {4, 4}, 9999u, 0u);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::UnsupportedType);
    }

    // Empty tensor name.
    {
        Buf t;
        add_tensor(t, "", {4}, 0u, 0u);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::MalformedMetadata);
    }

    // Truncated tensor info.
    {
        Buf t;
        t.str("w");
        t.u32(2);
        t.i64(4);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::Truncated);
        CHECK(r.reason == "RED:truncated");
    }

    // Valid single tensor with unknown (but bounded) type code: accepted with
    // numeric hint code, typed-missing name.
    {
        Buf t;
        add_tensor(t, "w", {4, 4}, 99u, 128u);
        ProbeResult r = probe_single_tensor(t, 1, ProbeLimits{});
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(r.descriptor.dominant_tensor_type_code.has_value() &&
              *r.descriptor.dominant_tensor_type_code == 99u);
        CHECK(!r.descriptor.dominant_tensor_type.has_value());
        CHECK(contains(descriptor_canonical_json(r.descriptor),
                       "\"dominant_tensor_type\":\"NODATA:missing\""));
    }
}

void test_arrays_depth_and_bounds() {
    using namespace cyber_llama::gguf_probe;

    // Default max depth 8: 8 nested arrays accepted, 9 rejected.
    {
        Meta m;
        add_nested_array(m, "deep8", 8u);
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::Ok);
    }
    {
        Meta m;
        add_nested_array(m, "deep9", 9u);
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }

    // Custom smaller depth limit.
    {
        Meta m;
        add_nested_array(m, "deep2", 2u);
        Buf empty;
        const std::vector<uint8_t> bytes = make_gguf(3, m.body, m.count, empty, 0u);
        ProbeLimits lim;
        lim.max_array_depth = 2;
        CHECK(probe_buffer(bytes, lim).status == ProbeStatus::Ok);
        lim.max_array_depth = 1;
        ProbeResult r = probe_buffer(bytes, lim);
        CHECK(r.status == ProbeStatus::LimitExceeded);
    }

    // Array element count limit.
    {
        Meta m;
        m.begin_array("big", static_cast<uint32_t>(GgufType::UInt8), 100u);
        for (int i = 0; i < 100; ++i) m.body.u8(static_cast<uint8_t>(i));
        Buf empty;
        const std::vector<uint8_t> bytes = make_gguf(3, m.body, m.count, empty, 0u);
        ProbeLimits lim;
        lim.max_array_elements = 10;
        ProbeResult r = probe_buffer(bytes, lim);
        CHECK(r.status == ProbeStatus::LimitExceeded);
        CHECK(r.reason == "RED:limit-exceeded");
    }

    // Stored array prefix is bounded while total count is retained.
    {
        Meta m;
        m.begin_array("ten", static_cast<uint32_t>(GgufType::UInt8), 10u);
        for (int i = 0; i < 10; ++i) m.body.u8(static_cast<uint8_t>(i + 1));
        Buf empty;
        const std::vector<uint8_t> bytes = make_gguf(3, m.body, m.count, empty, 0u);
        ProbeLimits lim;
        lim.max_stored_array_elements = 4;
        ProbeResult r = probe_buffer(bytes, lim);
        CHECK(r.status == ProbeStatus::Ok);
        const MetadataEntry * e = find_entry(r, "ten");
        CHECK(e != nullptr && e->value.array_count == 10u);
        CHECK(e != nullptr && e->value.array_values.size() == 4u);
        if (e != nullptr && e->value.array_values.size() == 4u) {
            CHECK(e->value.array_values[3].uint_value == 4u);
        }
    }

    // Oversized string element inside an array.
    {
        ProbeLimits lim;
        Meta m;
        m.begin_array("longs", static_cast<uint32_t>(GgufType::String), 1u);
        m.body.u64(lim.max_string_bytes + 1u);
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u), lim);
        CHECK(r.status == ProbeStatus::LimitExceeded);
    }

    // Array claims more elements than remain in buffer.
    {
        Meta m;
        m.begin_array("short", static_cast<uint32_t>(GgufType::UInt32), 100u);
        m.body.u32(1);
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::Truncated);
        CHECK(r.reason == "RED:truncated");
    }
}

void test_head_count_kv_array_and_unknown_arch() {
    using namespace cyber_llama::gguf_probe;
    {
        Meta m;
        m.add_str("general.architecture", "acme");
        m.add_u32("acme.block_count", 6u);
        m.add_u32_array("acme.attention.head_count_kv", {4u, 2u, 2u, 4u});
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(r.descriptor.architecture.has_value() && *r.descriptor.architecture == "acme");
        CHECK(r.descriptor.block_count.has_value() && *r.descriptor.block_count == 6u);
        CHECK(!r.descriptor.head_count_kv.has_value());
        CHECK(r.descriptor.head_count_kv_per_layer.has_value());
        if (r.descriptor.head_count_kv_per_layer.has_value()) {
            const auto & v = *r.descriptor.head_count_kv_per_layer;
            CHECK(v.size() == 4u);
            CHECK(v.size() == 4u && v[0] == 4u && v[1] == 2u && v[2] == 2u && v[3] == 4u);
        }
        const std::string json = descriptor_canonical_json(r.descriptor);
        CHECK(contains(json, "\"head_count_kv\":\"NODATA:missing\""));
        CHECK(contains(json, "\"head_count_kv_per_layer\":[4,2,2,4]"));
        CHECK(!has_missing(r.descriptor, "head_count_kv_per_layer"));
        CHECK(has_missing(r.descriptor, "head_count_kv"));
    }

    // Unknown architecture with some hints: success, remaining fields typed missing.
    {
        Meta m;
        m.add_str("general.architecture", "acme_hybrid");
        m.add_str("general.name", "acme tiny");
        m.add_u32("acme_hybrid.block_count", 6u);
        m.add_u32("acme_hybrid.expert_count", 8u);
        m.add_u32("acme_hybrid.expert_used_count", 2u);
        m.add_u32("acme_hybrid.ssm.state_size", 16u);
        m.add_u32("acme_hybrid.ssm.inner_size", 32u);
        m.add_u32("acme_hybrid.loop_count", 3u);
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(r.reason == "OK");
        const CapabilityDescriptor & d = r.descriptor;
        CHECK(d.architecture.has_value() && *d.architecture == "acme_hybrid");
        CHECK(d.name.has_value() && *d.name == "acme tiny");
        CHECK(d.block_count.has_value() && *d.block_count == 6u);
        CHECK(d.expert_count.has_value() && *d.expert_count == 8u);
        CHECK(d.expert_used_count.has_value() && *d.expert_used_count == 2u);
        CHECK(d.moe.has_value() && *d.moe);
        CHECK(d.ssm_state_size.has_value() && *d.ssm_state_size == 16u);
        CHECK(d.ssm_inner_size.has_value() && *d.ssm_inner_size == 32u);
        CHECK(d.recurrent.has_value() && *d.recurrent);
        CHECK(d.loop_hints.size() == 1u);
        CHECK(d.loop_hints[0].key == "acme_hybrid.loop_count");
        CHECK(d.loop_hints[0].value == "3");

        CHECK(!d.embedding_length.has_value());
        CHECK(!d.head_count.has_value());
        CHECK(!d.context_length.has_value());
        CHECK(!d.rope_dimension_count.has_value());
        CHECK(!d.rope_freq_base.has_value());
        CHECK(!d.quantization.has_value());
        CHECK(!d.file_type.has_value());
        CHECK(has_missing(d, "embedding_length"));
        CHECK(has_missing(d, "head_count"));
        CHECK(has_missing(d, "context_length"));
        CHECK(has_missing(d, "rope_dimension_count"));
        CHECK(has_missing(d, "rope_freq_base"));
        CHECK(has_missing(d, "quantization"));
        CHECK(!has_missing(d, "architecture"));
        CHECK(!has_missing(d, "block_count"));
        CHECK(!has_missing(d, "moe"));
        CHECK(!has_missing(d, "recurrent"));

        const std::string json = descriptor_canonical_json(d);
        CHECK(contains(json, "\"architecture\":\"acme_hybrid\""));
        CHECK(contains(json, "\"block_count\":6"));
        CHECK(contains(json, "\"embedding_length\":\"NODATA:missing\""));
        CHECK(contains(json, "\"quantization\":\"NODATA:missing\""));
        CHECK(contains(json, "\"moe\":true"));
        CHECK(contains(json, "\"recurrent\":true"));
    }

    // Completely empty metadata table: still Ok, everything typed missing.
    {
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, empty, 0, empty, 0u));
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(r.descriptor.architecture.has_value() == false);
        CHECK(r.descriptor.block_count.has_value() == false);
        CHECK(has_missing(r.descriptor, "architecture"));
        CHECK(contains(descriptor_canonical_json(r.descriptor),
                       "\"architecture\":\"NODATA:missing\""));
    }

    // Loop hint truncation is explicit and sorted.
    {
        Meta m;
        m.add_str("general.architecture", "acme_loop");
        for (int i = 5; i >= 1; --i) {
            m.add_u32("acme_loop.loop_" + std::to_string(i), static_cast<uint32_t>(i));
        }
        Buf empty;
        const std::vector<uint8_t> bytes = make_gguf(3, m.body, m.count, empty, 0u);
        ProbeLimits lim;
        lim.max_loop_hints = 2;
        ProbeResult r = probe_buffer(bytes, lim);
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(r.descriptor.loop_hints_truncated);
        CHECK(r.descriptor.loop_hints.size() == 2u);
        if (r.descriptor.loop_hints.size() == 2u) {
            CHECK(r.descriptor.loop_hints[0].key == "acme_loop.loop_1");
            CHECK(r.descriptor.loop_hints[1].key == "acme_loop.loop_2");
        }
        CHECK(contains(descriptor_canonical_json(r.descriptor),
                       "\"loop_hints_truncated\":true"));
    }

    // Non-finite float capability field stays typed missing.
    {
        Meta m;
        m.add_str("general.architecture", "acme_nan");
        m.add_f32("acme_nan.rope.freq_base",
                  std::numeric_limits<float>::quiet_NaN());
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(!r.descriptor.rope_freq_base.has_value());
        CHECK(has_missing(r.descriptor, "rope_freq_base"));
    }

    // vocab_size fallback from tokenizer.ggml.tokens array length.
    {
        Meta m;
        m.add_str("general.architecture", "acme_tok");
        m.add_str_array("tokenizer.ggml.tokens", {"a", "b", "c", "d"});
        Buf empty;
        ProbeResult r = probe_buffer(make_gguf(3, m.body, m.count, empty, 0u));
        CHECK(r.status == ProbeStatus::Ok);
        CHECK(r.descriptor.vocab_size.has_value() && *r.descriptor.vocab_size == 4u);
    }
}

void test_fuzz_like_inputs() {
    using namespace cyber_llama::gguf_probe;

    uint64_t state = 0x9e3779b97f4a7c15ULL;
    auto next = [&]() -> uint64_t {
        state ^= state << 13u;
        state ^= state >> 7u;
        state ^= state << 17u;
        return state;
    };

    // Random buffers, some seeded with a valid GGUF header to reach deeper.
    for (int iter = 0; iter < 2000; ++iter) {
        const size_t len = static_cast<size_t>(next() % 300u);
        std::vector<uint8_t> buf(len);
        for (size_t i = 0; i < len; ++i) {
            buf[i] = static_cast<uint8_t>(next() & 0xffu);
        }
        if (iter % 4 == 0 && len >= 24) {
            buf[0] = 'G'; buf[1] = 'G'; buf[2] = 'U'; buf[3] = 'F';
            buf[4] = 3; buf[5] = 0; buf[6] = 0; buf[7] = 0;
            // keep random counts small-ish sometimes to exercise metadata
            if (iter % 8 == 0) {
                for (int i = 8; i < 24; ++i) buf[static_cast<size_t>(i)] = 0;
                buf[23] = static_cast<uint8_t>(next() % 8u); // kv_count low byte
            }
        }
        ProbeResult r = probe_buffer(buf);
        if (r.status == ProbeStatus::Ok) {
            CHECK(r.reason == "OK");
            CHECK(r.bytes_consumed <= static_cast<uint64_t>(len));
            // Canonical output must not crash and must be stable.
            CHECK(descriptor_canonical_json(r.descriptor) ==
                  descriptor_canonical_json(r.descriptor));
        } else {
            CHECK(contains(r.reason, "RED:") || contains(r.reason, "NODATA:"));
            CHECK(r.metadata.empty());
        }
    }

    // Deterministic mutations of the valid fixture.
    const std::vector<uint8_t> full = make_valid_fixture(3);
    for (int iter = 0; iter < 300; ++iter) {
        std::vector<uint8_t> buf = full;
        const int flips = 1 + static_cast<int>(next() % 4u);
        for (int f = 0; f < flips; ++f) {
            const size_t pos = static_cast<size_t>(next() % buf.size());
            buf[pos] = static_cast<uint8_t>(next() & 0xffu);
        }
        if (iter % 10 == 0) {
            buf.resize(static_cast<size_t>(next() % (buf.size() + 1u)));
        }
        ProbeResult r = probe_buffer(buf);
        if (r.status == ProbeStatus::Ok) {
            CHECK(r.bytes_consumed <= static_cast<uint64_t>(buf.size()));
        } else {
            CHECK(contains(r.reason, "RED:") || contains(r.reason, "NODATA:"));
        }
    }
}

void test_file_probe_and_optional_local_gguf() {
    using namespace cyber_llama::gguf_probe;
    const std::vector<uint8_t> full = make_valid_fixture(3);

    // Nonexistent path -> NODATA:file-absent.
    {
        const std::string missing = "/tmp/opencode/r125/missing_r125_" +
                                    std::to_string(static_cast<long long>(::getpid())) +
                                    ".gguf";
        ProbeResult r = probe_file(missing);
        CHECK(r.status == ProbeStatus::FileNotFound);
        CHECK(r.reason == "NODATA:file-absent");
    }
    {
        ProbeResult r = probe_file("");
        CHECK(r.status == ProbeStatus::InvalidArgument);
        CHECK(r.reason == "RED:invalid-argument");
    }

    // Temporary fixture file -> bounded read, same descriptor/digest.
    {
        const std::string path = "/tmp/opencode/r125/probe_test_" +
                                 std::to_string(static_cast<long long>(::getpid())) +
                                 ".gguf";
        std::FILE * f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr);
        if (f != nullptr) {
            const size_t wrote = std::fwrite(full.data(), 1, full.size(), f);
            std::fclose(f);
            CHECK(wrote == full.size());
            ProbeResult r = probe_file(path);
            CHECK(r.status == ProbeStatus::Ok);
            CHECK(r.reason == "OK");
            CHECK(r.file_size_bytes == full.size());
            CHECK(r.source_path == path);
            ProbeResult b = probe_buffer(full);
            CHECK(r.bytes_consumed == b.bytes_consumed);
            CHECK(descriptor_sha256(r.descriptor) == descriptor_sha256(b.descriptor));
            CHECK(descriptor_canonical_json(r.descriptor) ==
                  descriptor_canonical_json(b.descriptor));
            // File probe read cap is honored (bounded memory/no payload load).
            ProbeLimits capped;
            capped.max_probe_bytes = 32;
            capped.max_metadata_bytes = 64;
            capped.max_string_bytes = 64;
            capped.max_key_bytes = 64;
            capped.max_tensor_name_bytes = 64;
            ProbeResult cap_res = probe_file(path, capped);
            CHECK(cap_res.status == ProbeStatus::Truncated);
            CHECK(cap_res.reason == "RED:truncated");
            CHECK(cap_res.file_size_bytes == full.size());
            std::remove(path.c_str());
        }
    }

    // Optional read-only probe of one local GGUF path (env override, then one
    // known local fallback). Absent file -> honest NODATA skip, no failure.
    const char * env_path = std::getenv("CYBER_LLAMA_GGUF_PROBE_PATH");
    std::string local_path;
    bool env_required = false;
    if (env_path != nullptr && env_path[0] != '\0') {
        local_path = env_path;
        env_required = true;
    } else {
        local_path =
                "/home/mike/.lmstudio/models/lmstudio-community/"
                "LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
    }
    ProbeResult local = probe_file(local_path);
    if (local.status == ProbeStatus::FileNotFound) {
        std::printf("  skip local GGUF: NODATA:file-absent (%s)\n", local_path.c_str());
        CHECK(!env_required);
    } else {
        CHECK_MSG(local.status == ProbeStatus::Ok,
                  "local file " + local_path + ": " + local.reason + " " + local.detail);
        if (local.status == ProbeStatus::Ok) {
            CHECK(local.file_size_bytes > 0u);
            CHECK(local.descriptor.architecture.has_value());
            CHECK(local.descriptor.block_count.has_value());
            CHECK(local.descriptor.embedding_length.has_value());
            CHECK(local.descriptor.context_length.has_value());
            ProbeResult again = probe_file(local_path);
            CHECK(again.status == ProbeStatus::Ok);
            CHECK(descriptor_sha256(local.descriptor) ==
                  descriptor_sha256(again.descriptor));
            std::printf("  local GGUF probe: arch=%s block_count=%llu file_bytes=%llu\n",
                        local.descriptor.architecture.has_value()
                                ? local.descriptor.architecture->c_str()
                                : "NODATA:missing",
                        static_cast<unsigned long long>(
                                local.descriptor.block_count.value_or(0)),
                        static_cast<unsigned long long>(local.file_size_bytes));
        }
    }
}

} // namespace

int main() {
    test_sha256_status_and_limits();
    test_valid_fixture_v3();
    test_versions_and_endianness();
    test_truncation_prefixes();
    test_malformed_metadata();
    test_tensor_info_rejections();
    test_arrays_depth_and_bounds();
    test_head_count_kv_array_and_unknown_arch();
    test_fuzz_like_inputs();
    test_file_probe_and_optional_local_gguf();

    std::printf("test_gguf_probe: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
