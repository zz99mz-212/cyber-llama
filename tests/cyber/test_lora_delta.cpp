// Synthetic standalone C++17 unit test for the clean-room deterministic
// LoRA/low-rank weight-delta codec/merge prototype (R171).
// All weights, matrices and adapters below are SYNTHETIC fixtures. Nothing
// here is a live model, trained adapter, accuracy claim or production call
// path. Classical CPU only; no quantum mechanism is exercised.

#include "cyber_llama/lora_delta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::lora_delta;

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
                         file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

const double kTiny = 1.0e-12;

double synth_a(uint32_t k, uint32_t j) {
    return static_cast<double>(static_cast<int>((k * 3u + j * 5u) % 9u) - 4) * 0.25;
}

double synth_b(uint32_t i, uint32_t k) {
    return static_cast<double>(static_cast<int>((i * 7u + k * 2u) % 7u) - 3) * 0.125;
}

std::vector<double> synth_base(uint32_t rows, uint32_t cols) {
    std::vector<double> base(static_cast<size_t>(rows) * cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            const int a = static_cast<int>((i * 11u + j * 13u) % 17u) - 8;
            const double b = static_cast<double>((i + 2u * j) % 3u) * 0.0625;
            base[static_cast<size_t>(i) * cols + j] =
                    static_cast<double>(a) * 0.125 + b;
        }
    }
    return base;
}

Descriptor make_desc(const std::string & id,
                     uint32_t rows,
                     uint32_t cols,
                     uint32_t rank,
                     double scale,
                     int32_t priority = 0,
                     Rights rights = Rights::Allowed) {
    Descriptor d;
    d.adapter_id = id;
    d.adapter_version = 1u;
    d.tensor_name = "blk.1.attn_q.weight";
    d.layer = 1u;
    d.rows = rows;
    d.cols = cols;
    d.rank = rank;
    d.alpha = static_cast<double>(rank) * scale;
    d.scale = scale;
    d.dtype = DType::F32;
    d.rights = rights;
    d.model_id = "synthetic-base-3x4";
    d.provenance = "synthetic-unit-fixture";
    d.priority = priority;
    d.a.resize(static_cast<size_t>(rank) * cols);
    d.b.resize(static_cast<size_t>(rows) * rank);
    for (uint32_t k = 0; k < rank; ++k) {
        for (uint32_t j = 0; j < cols; ++j) {
            d.a[static_cast<size_t>(k) * cols + j] = synth_a(k, j);
        }
    }
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t k = 0; k < rank; ++k) {
            d.b[static_cast<size_t>(i) * rank + k] = synth_b(i, k);
        }
    }
    return d;
}

long double reference_delta(const Descriptor & d, uint32_t i, uint32_t j) {
    long double sum = 0.0L;
    for (uint32_t k = 0; k < d.rank; ++k) {
        sum += static_cast<long double>(d.b[static_cast<size_t>(i) * d.rank + k]) *
               static_cast<long double>(d.a[static_cast<size_t>(k) * d.cols + j]);
    }
    return static_cast<long double>(d.scale) * sum;
}

uint32_t read_u32_le(const std::vector<uint8_t> & bytes, size_t off) {
    return static_cast<uint32_t>(bytes[off]) |
           (static_cast<uint32_t>(bytes[off + 1u]) << 8u) |
           (static_cast<uint32_t>(bytes[off + 2u]) << 16u) |
           (static_cast<uint32_t>(bytes[off + 3u]) << 24u);
}

uint64_t read_u64_le(const std::vector<uint8_t> & bytes, size_t off) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        v |= static_cast<uint64_t>(bytes[off + i]) << (8u * i);
    }
    return v;
}

void write_u32_le(std::vector<uint8_t> & bytes, size_t off, uint32_t v) {
    for (unsigned i = 0; i < 4u; ++i) {
        bytes[off + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

void write_u64_le(std::vector<uint8_t> & bytes, size_t off, uint64_t v) {
    for (unsigned i = 0; i < 8u; ++i) {
        bytes[off + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

void rehash_wire(std::vector<uint8_t> & bytes) {
    const size_t payload_len = static_cast<size_t>(read_u64_le(bytes, 16u));
    uint8_t * payload = bytes.data() + kHeaderBytes;
    write_u32_le(bytes, 12u, crc32_bytes(payload, payload_len));
    uint8_t digest[32];
    sha256_bytes(payload, payload_len, digest);
    std::memcpy(bytes.data() + 24u, digest, 32u);
    write_u32_le(bytes, 56u, 0u);
    write_u32_le(bytes, 56u, crc32_bytes(bytes.data(), kHeaderBytes));
}

void check_success(const Receipt & r, const char * where) {
    CHECK_MSG(r.status == Status::Ok, std::string(where) + ": " +
              status_token(r.status));
    CHECK_MSG(r.token == "OK", where);
    CHECK_MSG(is_sha256_hex(r.digest), where);
    CHECK_MSG(verify_receipt_digest(r), where);
    CHECK_MSG(r.digest == compute_receipt_digest(r), where);
}

// ---------------------------------------------------------------------------

void test_digests_and_f16() {
    std::printf("[SECTION] digests, status tokens, f16 conversion\n");
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    const std::string notice = scope_notice();
    CHECK(notice.find("no quantum") != std::string::npos);
    CHECK(notice.find("synthetic") != std::string::npos);

    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    CHECK(is_sha256_hex(sha256_hex("synthetic")));
    CHECK(!is_sha256_hex("ABC"));
    CHECK(!is_sha256_hex(""));
    CHECK(crc32("123456789") == 0xcbf43926u);
    CHECK(crc32_bytes(nullptr, 0u) == 0u);

    CHECK(std::string(status_token(Status::Ok)) == "OK");
    CHECK(std::string(status_token(Status::NoDataInvalidArgument)) ==
          "NODATA:invalid-argument");
    CHECK(std::string(status_token(Status::NoDataNonFinite)) ==
          "NODATA:non-finite");
    CHECK(std::string(status_token(Status::RedShapeMismatch)) ==
          "RED:shape-mismatch");
    CHECK(std::string(status_token(Status::RedUnauthorized)) ==
          "RED:unauthorized");
    CHECK(std::string(status_token(Status::RedTamper)) == "RED:tamper");
    CHECK(std::string(status_token(Status::RedConflict)) == "RED:conflict");
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataNonFinite));
    CHECK(status_is_red(Status::RedOverflow));
    CHECK(!status_is_red(Status::NoDataEmpty));

    double scale = 0.0;
    CHECK(scale_from_alpha(1.5, 3u, &scale) && std::fabs(scale - 0.5) < 1e-15);
    CHECK(!scale_from_alpha(1.0, 0u, &scale));
    CHECK(!scale_from_alpha(std::numeric_limits<double>::quiet_NaN(), 2u, &scale));

    struct F16Case { double input; double expected; };
    const F16Case exact_cases[] = {
        {0.0, 0.0}, {1.0, 1.0}, {-2.5, -2.5}, {65504.0, 65504.0},
        {0.00006103515625, 0.00006103515625}, // 2^-14
        {0.000000059604644775390625, 0.000000059604644775390625}, // 2^-24
    };
    for (const F16Case & c : exact_cases) {
        bool overflow = true;
        const uint16_t bits = double_to_f16_bits(c.input, &overflow);
        CHECK(!overflow);
        CHECK(f16_bits_to_double(bits) == c.expected);
    }
    CHECK(f16_bits_to_double(double_to_f16_bits(-1.0f)) == -1.0);
    // Construct a real receipt for the deterministic canonical digest check.
    Receipt r;
    r.operation = "synthetic";
    r.status = Status::Ok;
    r.token = status_token(Status::Ok);
    r.canonical_json = canonical_receipt_json(r);
    r.digest = compute_receipt_digest(r);
    CHECK(verify_receipt_digest(r));
    Receipt r2 = r;
    CHECK(r2.canonical_json == r.canonical_json);
    CHECK(r2.digest == r.digest);
    r2.token = "RED:tamper";
    CHECK(!verify_receipt_digest(r2));

    bool overflow = false;
    const uint16_t inf_bits = double_to_f16_bits(65520.0, &overflow);
    CHECK(overflow);
    CHECK(std::isinf(f16_bits_to_double(inf_bits)));
}

void test_validation_and_authorization() {
    std::printf("[SECTION] descriptor validation / unauthorized\n");
    Descriptor d = make_desc("adapter-a", 3u, 4u, 2u, 0.75);
    std::string reason;
    CHECK(validate_descriptor(d, Limits{}, &reason) == Status::Ok);
    CHECK(reason == "OK");

    // Structural validation accepts UnknownQuarantine, operations deny it.
    Descriptor unauth = make_desc("adapter-q", 3u, 4u, 2u, 0.5,
                                  0, Rights::UnknownQuarantine);
    CHECK(validate_descriptor(unauth) == Status::Ok);
    const Status auths[] = {
        compute_delta(unauth).status,
        apply_delta(synth_base(3u, 4u), unauth).status,
        serialize_descriptor(unauth).status,
    };
    for (const Status s : auths) {
        CHECK(s == Status::RedUnauthorized);
    }
    std::vector<Descriptor> unauth_list{unauth};
    CHECK(merge_adapters(synth_base(3u, 4u), unauth_list).status ==
          Status::RedUnauthorized);
    CHECK(compare_merge_quantized_base(synth_base(3u, 4u), unauth_list).status ==
          Status::RedUnauthorized);

    Descriptor bad = d;
    bad.a.pop_back();
    CHECK(validate_descriptor(bad) == Status::RedShapeMismatch);
    bad = d;
    bad.b.push_back(0.0);
    CHECK(validate_descriptor(bad) == Status::RedShapeMismatch);

    bad = d;
    bad.rank = 0u;
    CHECK(validate_descriptor(bad) == Status::RedRankInvalid);
    bad = make_desc("bad-rank", 3u, 4u, 3u, 0.5);
    bad.rank = 5u;
    bad.a.assign(20u, 0.0);
    bad.b.assign(15u, 0.0);
    CHECK(validate_descriptor(bad) == Status::RedRankInvalid);
    Limits small_rank;
    small_rank.max_rank = 1u;
    CHECK(validate_descriptor(d, small_rank) == Status::RedLimitExceeded);

    bad = d;
    bad.rows = 0u;
    CHECK(validate_descriptor(bad) == Status::RedDimensionInvalid);
    bad = d;
    bad.cols = 5000u; // exceeds default max_cols
    CHECK(validate_descriptor(bad) == Status::RedLimitExceeded);

    bad = d;
    bad.scale = std::numeric_limits<double>::quiet_NaN();
    CHECK(validate_descriptor(bad) == Status::NoDataNonFinite);
    bad = d;
    bad.alpha = std::numeric_limits<double>::infinity();
    CHECK(validate_descriptor(bad) == Status::NoDataNonFinite);
    bad = d;
    bad.scale = 2.0e6;
    CHECK(validate_descriptor(bad) == Status::RedOverflow);
    bad = d;
    bad.a[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(validate_descriptor(bad) == Status::NoDataNonFinite);
    bad = d;
    bad.b[1] = std::numeric_limits<double>::infinity();
    CHECK(validate_descriptor(bad) == Status::NoDataNonFinite);
    bad = d;
    bad.a[0] = 1.0e300;
    CHECK(validate_descriptor(bad) == Status::RedOverflow);
    bad = d;
    bad.dtype = DType::F16;
    bad.a[0] = 70000.0;
    CHECK(validate_descriptor(bad) == Status::RedOverflow);
    bad = d;
    bad.dtype = static_cast<DType>(9);
    CHECK(validate_descriptor(bad) == Status::NoDataUnsupportedDtype);
    bad = d;
    bad.rights = static_cast<Rights>(7);
    CHECK(validate_descriptor(bad) == Status::NoDataInvalidArgument);

    bad = d;
    bad.adapter_id.clear();
    CHECK(validate_descriptor(bad) == Status::NoDataEmpty);
    bad = d;
    bad.tensor_name.clear();
    CHECK(validate_descriptor(bad) == Status::NoDataEmpty);
    bad = d;
    bad.provenance.clear();
    CHECK(validate_descriptor(bad) == Status::NoDataEmpty);
    bad = d;
    bad.tensor_name = "bad\nname";
    CHECK(validate_descriptor(bad) == Status::NoDataInvalidArgument);

    Limits bad_limits;
    bad_limits.max_rank = 0u;
    CHECK(validate_limits(bad_limits) == Status::NoDataInvalidArgument);
    bad_limits = Limits{};
    bad_limits.max_abs_scale = 1.0e7;
    CHECK(validate_limits(bad_limits) == Status::NoDataInvalidArgument);

    ApplyResult wrong_base = apply_delta(std::vector<double>(5u, 0.0), d);
    CHECK(wrong_base.status == Status::RedShapeMismatch);
    CHECK(wrong_base.reason == "RED:shape-mismatch");
    std::vector<double> nan_base(12u, 0.0);
    nan_base[3] = std::numeric_limits<double>::quiet_NaN();
    CHECK(apply_delta(nan_base, d).status == Status::NoDataNonFinite);
}

void test_delta_apply_inverse() {
    std::printf("[SECTION] delta forward / apply / inverse (synthetic)\n");
    Descriptor d = make_desc("adapter-fwd", 3u, 4u, 2u, 0.75, 2);
    const Limits limits{};
    const DeltaResult dr = compute_delta(d, limits);
    CHECK(dr.ok());
    CHECK(dr.rows == 3u && dr.cols == 4u && dr.rank == 2u);
    CHECK(dr.delta.size() == 12u);
    CHECK(dr.max_abs_delta > 0.0);
    CHECK(std::isfinite(dr.max_abs_error_bound));
    check_success(dr.receipt, "compute_delta receipt");

    double max_ref_err = 0.0;
    for (uint32_t i = 0; i < d.rows; ++i) {
        for (uint32_t j = 0; j < d.cols; ++j) {
            const size_t idx = static_cast<size_t>(i) * d.cols + j;
            const long double ref = reference_delta(d, i, j);
            const long double err =
                    std::fabs(static_cast<long double>(dr.delta[idx]) - ref);
            CHECK(err <= static_cast<long double>(dr.max_abs_error_bound) +
                         1.0e-18L);
            max_ref_err = std::max(max_ref_err,
                                   static_cast<double>(err));
        }
    }
    CHECK(max_ref_err < 1.0e-12);

    const std::vector<double> base = synth_base(3u, 4u);
    const ApplyResult fwd = apply_delta(base, d, Direction::Add, limits);
    CHECK(fwd.ok());
    CHECK(fwd.direction == Direction::Add);
    CHECK(fwd.weights.size() == base.size());
    CHECK(fwd.error_bounds.delta_abs_bound == dr.max_abs_error_bound);
    CHECK(fwd.error_bounds.operation_abs_bound >= fwd.error_bounds.delta_abs_bound);
    CHECK(std::isfinite(fwd.error_bounds.operation_abs_bound));
    check_success(fwd.receipt, "apply forward receipt");
    for (size_t i = 0; i < base.size(); ++i) {
        CHECK(std::fabs(fwd.weights[i] - (base[i] + dr.delta[i])) == 0.0);
    }

    const ApplyResult inv = apply_inverse(fwd.weights, d, limits);
    CHECK(inv.ok());
    CHECK(inv.direction == Direction::Subtract);
    check_success(inv.receipt, "apply inverse receipt");
    double residual = 0.0;
    for (size_t i = 0; i < base.size(); ++i) {
        residual = std::max(residual, std::fabs(inv.weights[i] - base[i]));
    }
    CHECK(residual < 1.0e-12);
    CHECK(residual <= fwd.error_bounds.operation_abs_bound +
                       inv.error_bounds.operation_abs_bound + 1.0e-15);

    const ApplyResult sub = apply_delta(base, d, Direction::Subtract, limits);
    CHECK(sub.ok());
    for (size_t i = 0; i < base.size(); ++i) {
        CHECK(std::fabs(sub.weights[i] - (base[i] - dr.delta[i])) == 0.0);
    }

    // Determinism of compute/apply/receipts.
    const DeltaResult dr2 = compute_delta(d, limits);
    CHECK(dr2.delta == dr.delta);
    CHECK(dr2.receipt.canonical_json == dr.receipt.canonical_json);
    CHECK(dr2.receipt.digest == dr.receipt.digest);
    const ApplyResult fwd2 = apply_delta(base, d, Direction::Add, limits);
    CHECK(fwd2.weights == fwd.weights);
    CHECK(fwd2.receipt.digest == fwd.receipt.digest);

    // F16 descriptor round-trip (all synthetic values are dyadic and exact).
    Descriptor df = make_desc("adapter-f16", 3u, 4u, 2u, 0.5);
    df.dtype = DType::F16;
    df.provenance = "synthetic-f16-fixture";
    EncodeResult ef = serialize_descriptor(df, limits);
    CHECK(ef.ok());
    DecodeResult decf = deserialize_descriptor(ef.bytes, limits);
    CHECK(decf.ok());
    CHECK(decf.descriptor.dtype == DType::F16);
    CHECK(decf.descriptor.a == df.a);
    CHECK(decf.descriptor.b == df.b);
    const DeltaResult df_delta = compute_delta(decf.descriptor, limits);
    CHECK(df_delta.ok());
    double max_diff = 0.0;
    for (uint32_t i = 0; i < df.rows; ++i) {
        for (uint32_t j = 0; j < df.cols; ++j) {
            const size_t idx = static_cast<size_t>(i) * df.cols + j;
            max_diff = std::max(max_diff,
                                std::fabs(df_delta.delta[idx] -
                                          static_cast<double>(reference_delta(df, i, j))));
        }
    }
    CHECK(max_diff < 1.0e-9);
}

void test_codec_and_tamper() {
    std::printf("[SECTION] canonical codec / tamper / truncation (synthetic)\n");
    const Limits limits{};
    Descriptor d = make_desc("adapter-codec", 3u, 4u, 2u, 0.375, 4);
    d.adapter_version = 7u;
    d.provenance = "synthetic-codec-provenance";

    const EncodeResult e1 = serialize_descriptor(d, limits);
    const EncodeResult e2 = serialize_descriptor(d, limits);
    CHECK(e1.ok());
    CHECK(e2.ok());
    CHECK(e1.bytes == e2.bytes);
    CHECK(e1.payload_sha256 == e2.payload_sha256);
    CHECK(e1.artifact_sha256 == e2.artifact_sha256);
    CHECK(e1.receipt.digest == e2.receipt.digest);
    CHECK(e1.receipt.canonical_json == e2.receipt.canonical_json);
    check_success(e1.receipt, "serialize receipt");

    CHECK(e1.bytes.size() >= kHeaderBytes + 1u);
    CHECK(std::memcmp(e1.bytes.data(), "CLLD", 4u) == 0);
    CHECK(read_u32_le(e1.bytes, 8u) == kHeaderBytes);
    const uint64_t payload_len = read_u64_le(e1.bytes, 16u);
    CHECK(payload_len == e1.bytes.size() - kHeaderBytes);
    CHECK(read_u32_le(e1.bytes, 12u) ==
          crc32_bytes(e1.bytes.data() + kHeaderBytes,
                      static_cast<size_t>(payload_len)));
    CHECK(e1.payload_sha256 ==
          sha256_hex(e1.bytes.data() + kHeaderBytes,
                     static_cast<size_t>(payload_len)));
    CHECK(e1.artifact_sha256 == sha256_hex(e1.bytes.data(), e1.bytes.size()));
    std::vector<uint8_t> hdr_crc = e1.bytes;
    write_u32_le(hdr_crc, 56u, 0u);
    CHECK(read_u32_le(e1.bytes, 56u) ==
          crc32_bytes(hdr_crc.data(), kHeaderBytes));

    DecodeResult decode = deserialize_descriptor(e1.bytes, limits);
    CHECK(decode.ok());
    CHECK(decode.reason == "OK");
    CHECK(decode.payload_sha256 == e1.payload_sha256);
    CHECK(decode.artifact_sha256 == e1.artifact_sha256);
    CHECK(decode.descriptor.adapter_id == d.adapter_id);
    CHECK(decode.descriptor.adapter_version == 7u);
    CHECK(decode.descriptor.tensor_name == d.tensor_name);
    CHECK(decode.descriptor.layer == d.layer);
    CHECK(decode.descriptor.rows == d.rows);
    CHECK(decode.descriptor.cols == d.cols);
    CHECK(decode.descriptor.rank == d.rank);
    CHECK(decode.descriptor.alpha == d.alpha);
    CHECK(decode.descriptor.scale == d.scale);
    CHECK(decode.descriptor.dtype == DType::F32);
    CHECK(decode.descriptor.rights == Rights::Allowed);
    CHECK(decode.descriptor.model_id == d.model_id);
    CHECK(decode.descriptor.provenance == d.provenance);
    CHECK(decode.descriptor.priority == d.priority);
    CHECK(decode.descriptor.a == d.a);
    CHECK(decode.descriptor.b == d.b);
    check_success(decode.receipt, "deserialize receipt");

    // Re-serialization of the decoded descriptor is byte-identical.
    const EncodeResult e3 = serialize_descriptor(decode.descriptor, limits);
    CHECK(e3.ok());
    CHECK(e3.bytes == e1.bytes);
    CHECK(e3.receipt.digest == e1.receipt.digest);

    // Empty and every truncation class.
    CHECK(deserialize_descriptor(std::vector<uint8_t>{}, limits).status ==
          Status::NoDataEmpty);
    CHECK(deserialize_descriptor(nullptr, 0u, limits).status ==
          Status::NoDataEmpty);
    CHECK(deserialize_descriptor(nullptr, 5u, limits).status ==
          Status::NoDataInvalidArgument);
    const size_t cut_points[] = {1u, 7u, kHeaderBytes - 1u, kHeaderBytes,
                                 e1.bytes.size() - 1u};
    for (const size_t cut : cut_points) {
        std::vector<uint8_t> trunc(e1.bytes.begin(),
                                   e1.bytes.begin() +
                                           static_cast<std::ptrdiff_t>(cut));
        const DecodeResult tr = deserialize_descriptor(trunc, limits);
        CHECK_MSG(tr.status == Status::RedTruncated,
                  "cut=" + std::to_string(cut));
    }
    std::vector<uint8_t> trailing = e1.bytes;
    trailing.push_back(0u);
    CHECK(deserialize_descriptor(trailing, limits).status ==
          Status::RedMalformed);

    // Header checksum, payload checksum and SHA are independently checked.
    std::vector<uint8_t> tam = e1.bytes;
    tam.back() ^= 0x01u;
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedTamper);
    tam = e1.bytes;
    tam[56] ^= 0x01u;
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedTamper);
    tam = e1.bytes;
    tam[24] ^= 0x01u; // also breaks header CRC first
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedTamper);

    // Structured header mutations are typed.
    tam = e1.bytes;
    tam[0] = 'X';
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedMalformed);
    tam = e1.bytes;
    tam[4] = 2u; // version 2
    CHECK(deserialize_descriptor(tam, limits).status ==
          Status::RedUnsupportedVersion);
    tam = e1.bytes;
    tam[6] = 1u; // flags
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedMalformed);
    tam = e1.bytes;
    tam[8] = 79u; // header_bytes
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedMalformed);
    tam = e1.bytes;
    tam[60] = 1u; // reserved
    CHECK(deserialize_descriptor(tam, limits).status == Status::RedMalformed);

    // Bounded limits.
    Limits tight = limits;
    tight.max_serialized_bytes = kHeaderBytes;
    CHECK(serialize_descriptor(d, tight).status == Status::RedLimitExceeded);
    Limits small_payload = limits;
    small_payload.max_serialized_bytes = kHeaderBytes + 4u;
    CHECK(deserialize_descriptor(e1.bytes, small_payload).status ==
          Status::RedLimitExceeded);

    // Unauthorized export is refused.
    Descriptor denied = d;
    denied.rights = Rights::Denied;
    CHECK(serialize_descriptor(denied, limits).status ==
          Status::RedUnauthorized);

    // Craft a checksum-valid payload carrying UnknownQuarantine rights: the
    // decoder must still refuse with RED:unauthorized.
    std::vector<uint8_t> crafted = e1.bytes;
    write_u32_le(crafted, kHeaderBytes + 24u, 0u);
    rehash_wire(crafted);
    CHECK(deserialize_descriptor(crafted, limits).status ==
          Status::RedUnauthorized);

    // Craft a valid-checksum frame with non-finite f32 bits in B[0]: still
    // rejected as NODATA:non-finite.
    std::vector<uint8_t> nonfinite = e1.bytes;
    const size_t strings_len =
            4u + std::string("adapter-codec").size() +
            4u + d.tensor_name.size() +
            4u + d.model_id.size() +
            4u + d.provenance.size();
    const size_t b0_off = kHeaderBytes + 48u + strings_len;
    write_u32_le(nonfinite, b0_off, 0x7fc00000u); // quiet NaN f32
    rehash_wire(nonfinite);
    CHECK(deserialize_descriptor(nonfinite, limits).status ==
          Status::NoDataNonFinite);

    // Checksum-valid but structurally invalid payloads get typed refusals.
    std::vector<uint8_t> crafted_rank = e1.bytes;
    write_u32_le(crafted_rank, kHeaderBytes + 16u, 0u); // rank = 0
    rehash_wire(crafted_rank);
    CHECK(deserialize_descriptor(crafted_rank, limits).status ==
          Status::RedRankInvalid);

    std::vector<uint8_t> crafted_dim = e1.bytes;
    write_u32_le(crafted_dim, kHeaderBytes + 8u, 0u); // rows = 0
    rehash_wire(crafted_dim);
    CHECK(deserialize_descriptor(crafted_dim, limits).status ==
          Status::RedDimensionInvalid);

    std::vector<uint8_t> crafted_dtype = e1.bytes;
    write_u32_le(crafted_dtype, kHeaderBytes + 20u, 9u); // unknown dtype
    rehash_wire(crafted_dtype);
    CHECK(deserialize_descriptor(crafted_dtype, limits).status ==
          Status::NoDataUnsupportedDtype);

    std::vector<uint8_t> crafted_tail = e1.bytes;
    crafted_tail.insert(crafted_tail.end(), 4u, 0u);
    write_u64_le(crafted_tail, 16u, payload_len + 4u);
    rehash_wire(crafted_tail);
    CHECK(deserialize_descriptor(crafted_tail, limits).status ==
          Status::RedMalformed);
}

void test_merge_order_and_conflict() {
    std::printf("[SECTION] multi-adapter merge / order / conflict\n");
    const Limits limits{};
    const std::vector<double> base = synth_base(3u, 4u);

    Descriptor a0 = make_desc("adapter-a", 3u, 4u, 2u, 0.5, 5);
    Descriptor a1 = make_desc("adapter-b", 3u, 4u, 2u, -0.25, 5);
    Descriptor a2 = make_desc("adapter-c", 3u, 4u, 2u, 0.75, 1);
    const std::vector<Descriptor> adapters{a0, a1, a2};

    const MergeResult merged = merge_adapters(base, adapters, limits);
    CHECK(merged.ok());
    CHECK(merged.rows == 3u && merged.cols == 4u);
    CHECK(merged.adapter_count == 3u);
    CHECK((merged.applied_order == std::vector<uint32_t>{2u, 0u, 1u}));
    CHECK(merged.delta.size() == 12u);
    CHECK(merged.weights.size() == 12u);
    CHECK(merged.error_bound >= 0.0 && std::isfinite(merged.error_bound));
    CHECK(is_sha256_hex(merged.receipt.order_sha256));
    check_success(merged.receipt, "merge receipt");

    std::vector<double> ref_delta(12u, 0.0);
    for (const uint32_t idx : merged.applied_order) {
        const DeltaResult di = compute_delta(adapters[idx], limits);
        CHECK(di.ok());
        for (size_t e = 0; e < ref_delta.size(); ++e) {
            ref_delta[e] += di.delta[e];
        }
    }
    for (size_t e = 0; e < base.size(); ++e) {
        CHECK(std::fabs(merged.delta[e] - ref_delta[e]) == 0.0);
        CHECK(std::fabs(merged.weights[e] - (base[e] + merged.delta[e])) == 0.0);
    }
    const MergeResult merged2 = merge_adapters(base, adapters, limits);
    CHECK(merged2.weights == merged.weights);
    CHECK(merged2.receipt.canonical_json == merged.receipt.canonical_json);
    CHECK(merged2.receipt.digest == merged.receipt.digest);

    // Equal priorities preserve input order by default.
    Descriptor b0 = make_desc("tie-0", 3u, 4u, 2u, 0.125, 3);
    Descriptor b1 = make_desc("tie-1", 3u, 4u, 2u, 0.25, 3);
    Descriptor b2 = make_desc("tie-2", 3u, 4u, 2u, -0.125, 3);
    const std::vector<Descriptor> ties{b0, b1, b2};
    const MergeResult tie_merge = merge_adapters(base, ties, limits);
    CHECK(tie_merge.ok());
    CHECK((tie_merge.applied_order == std::vector<uint32_t>{0u, 1u, 2u}));
    MergeOptions strict;
    strict.reject_priority_ties = true;
    CHECK(merge_adapters(base, ties, limits, strict).status ==
          Status::RedConflict);

    // Duplicate identity conflict.
    Descriptor dup = a0;
    dup.scale = 0.25;
    const std::vector<Descriptor> dup_list{a0, dup};
    CHECK(merge_adapters(base, dup_list, limits).status ==
          Status::RedConflict);
    // Different model ids conflict.
    Descriptor other_model = a1;
    other_model.model_id = "other-base";
    const std::vector<Descriptor> model_conflict{a0, other_model};
    CHECK(merge_adapters(base, model_conflict, limits).status ==
          Status::RedConflict);
    // Different tensor/layer/shape targets conflict.
    Descriptor other_tensor = a1;
    other_tensor.tensor_name = "blk.1.attn_v.weight";
    CHECK(merge_adapters(base, std::vector<Descriptor>{a0, other_tensor},
                         limits).status == Status::RedConflict);
    Descriptor other_shape = make_desc("adapter-shape", 4u, 3u, 2u, 0.25);
    CHECK(merge_adapters(base, std::vector<Descriptor>{a0, other_shape},
                         limits).status == Status::RedConflict);

    // Base shape/finiteness/limit failures.
    CHECK(merge_adapters(std::vector<double>(5u, 0.0), adapters, limits).status ==
          Status::RedShapeMismatch);
    std::vector<double> nan_base = base;
    nan_base[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(merge_adapters(nan_base, adapters, limits).status ==
          Status::NoDataNonFinite);
    CHECK(merge_adapters(base, std::vector<Descriptor>{}, limits).status ==
          Status::NoDataEmpty);
    Limits one_adapter = limits;
    one_adapter.max_merge_adapters = 1u;
    CHECK(merge_adapters(base, adapters, one_adapter).status ==
          Status::RedLimitExceeded);
    Descriptor bad = a2;
    bad.rights = Rights::Denied;
    CHECK(merge_adapters(base, std::vector<Descriptor>{a0, bad}, limits).status ==
          Status::RedUnauthorized);
    const MergeResult fail1 = merge_adapters(base, dup_list, limits);
    const MergeResult fail2 = merge_adapters(base, dup_list, limits);
    CHECK(fail1.status == Status::RedConflict);
    CHECK(fail1.reason == "RED:conflict");
    CHECK(fail1.receipt.digest == fail2.receipt.digest);
    CHECK(fail1.receipt.token == "RED:conflict");
    CHECK(is_sha256_hex(fail1.receipt.digest));
    CHECK(verify_receipt_digest(fail1.receipt));
    CHECK(fail1.receipt.digest == compute_receipt_digest(fail1.receipt));
}

void test_quantized_base_control() {
    std::printf("[SECTION] quantized-dequantized base control (synthetic)\n");
    const Limits limits{};
    const uint32_t rows = 4u;
    const uint32_t cols = 5u;
    std::vector<double> base(static_cast<size_t>(rows) * cols, 0.0);
    const double row0[5] = {0.123, -0.456, 0.789, -0.234, 0.567};
    const double row2[5] = {1.25, -3.5, 2.75, 0.125, -1.875};
    const double row3[5] = {0.0004, -0.0009, 0.0015, -0.0021, 0.0007};
    for (uint32_t j = 0; j < cols; ++j) {
        base[j] = row0[j];
        base[static_cast<size_t>(2u) * cols + j] = row2[j];
        base[static_cast<size_t>(3u) * cols + j] = row3[j];
    }

    const QuantizedBase q8 = quantize_dequantize_base(base, rows, cols, 8u, true, limits);
    CHECK(q8.ok());
    CHECK(q8.bits == 8u && q8.per_row);
    CHECK(q8.scales.size() == rows);
    CHECK(q8.scales[1] == 0.0);
    CHECK(q8.dequantized.size() == base.size());
    for (uint32_t j = 0; j < cols; ++j) {
        CHECK(q8.dequantized[static_cast<size_t>(1u) * cols + j] == 0.0);
    }
    double max_q8_err = 0.0;
    for (size_t e = 0; e < base.size(); ++e) {
        const double err = std::fabs(q8.dequantized[e] - base[e]);
        CHECK(err <= q8.error_bound);
        max_q8_err = std::max(max_q8_err, err);
    }
    CHECK(max_q8_err == q8.max_abs_error);
    CHECK(q8.max_abs_error > 1.0e-4);
    check_success(q8.receipt, "quantize receipt");

    const QuantizedBase q4 = quantize_dequantize_base(base, rows, cols, 4u, true, limits);
    CHECK(q4.ok());
    CHECK(q4.max_abs_error > q8.max_abs_error);
    for (size_t e = 0; e < base.size(); ++e) {
        CHECK(std::fabs(q4.dequantized[e] - base[e]) <= q4.error_bound);
    }
    const QuantizedBase qt = quantize_dequantize_base(base, rows, cols, 8u, false, limits);
    CHECK(qt.ok());
    CHECK(qt.scales.size() == 1u);
    CHECK(qt.max_abs_error >= q8.max_abs_error);
    for (size_t e = 0; e < base.size(); ++e) {
        CHECK(std::fabs(qt.dequantized[e] - base[e]) <= qt.error_bound);
    }

    CHECK(quantize_dequantize_base(base, rows, cols, 7u).status ==
          Status::NoDataInvalidArgument);
    CHECK(quantize_dequantize_base(base, 0u, cols, 8u).status ==
          Status::RedDimensionInvalid);
    CHECK(quantize_dequantize_base(std::vector<double>(3u, 0.5), rows, cols,
                                   8u).status == Status::RedShapeMismatch);
    std::vector<double> bad_base = base;
    bad_base[2] = std::numeric_limits<double>::quiet_NaN();
    CHECK(quantize_dequantize_base(bad_base, rows, cols, 8u).status ==
          Status::NoDataNonFinite);
    const QuantizedBase q8b = quantize_dequantize_base(base, rows, cols, 8u, true, limits);
    CHECK(q8b.receipt.digest == q8.receipt.digest);
    CHECK(q8b.dequantized == q8.dequantized);

    std::vector<Descriptor> adapters;
    adapters.push_back(make_desc("adapter-q0", rows, cols, 2u, 0.25, 2));
    adapters.push_back(make_desc("adapter-q1", rows, cols, 3u, -0.125, 1));

    const QuantizedComparison cmp = compare_merge_quantized_base(
            base, adapters, 8u, true, limits);
    CHECK(cmp.ok());
    CHECK(cmp.exact_merge.ok());
    CHECK(cmp.quantized_merge.ok());
    CHECK(cmp.quantized_base.ok());
    CHECK(cmp.rows == rows && cmp.cols == cols && cmp.bits == 8u);
    CHECK(cmp.exact_merge_max_abs_error < 1.0e-12);
    CHECK(cmp.base_quantization_max_abs_error > 1.0e-4);
    CHECK(cmp.quantized_merge_max_abs_error > cmp.exact_merge_max_abs_error);
    CHECK(cmp.quantized_worse_than_exact);
    CHECK(std::fabs(cmp.quantized_vs_exact_max_abs_error -
                    cmp.base_quantization_max_abs_error) < 1.0e-12);
    CHECK(cmp.delta_preservation_max_abs_error <=
          1.0e-12);
    CHECK(cmp.delta_preservation_max_abs_error <= cmp.delta_preservation_bound);
    CHECK(cmp.delta_preservation_bound < 1.0e-9);
    CHECK(cmp.receipt.error_bound >=
          cmp.quantized_base.error_bound + cmp.quantized_merge.error_bound -
                  1.0e-18);
    check_success(cmp.receipt, "compare receipt");

    const QuantizedComparison cmp2 = compare_merge_quantized_base(
            base, adapters, 8u, true, limits);
    CHECK(cmp2.receipt.canonical_json == cmp.receipt.canonical_json);
    CHECK(cmp2.receipt.digest == cmp.receipt.digest);
    CHECK(cmp2.quantized_merge.weights == cmp.quantized_merge.weights);

    const QuantizedComparison cmp4 = compare_merge_quantized_base(
            base, adapters, 4u, true, limits);
    CHECK(cmp4.ok());
    CHECK(cmp4.quantized_merge_max_abs_error >
          cmp.quantized_merge_max_abs_error);
    CHECK(cmp4.delta_preservation_max_abs_error < 1.0e-12);
    CHECK(cmp4.delta_preservation_max_abs_error <= cmp4.delta_preservation_bound);

    CHECK(compare_merge_quantized_base(base, adapters, 6u, true, limits).status ==
          Status::NoDataInvalidArgument);
}

} // namespace

int main() {
    std::printf("R171 synthetic lora_delta unit test (classical CPU only)\n");
    test_digests_and_f16();
    test_validation_and_authorization();
    test_delta_apply_inverse();
    test_codec_and_tamper();
    test_merge_order_and_conflict();
    test_quantized_base_control();
    std::printf("R171 RESULT: passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
