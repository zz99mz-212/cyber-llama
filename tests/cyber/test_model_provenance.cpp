// Clean-room C++17 unit suite for cyber_llama::model_provenance (R165).
// Zero external test framework. All byte fixtures are synthetic.
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_model_provenance.cpp
//       src/cyber/model_provenance.cpp
//       -o /tmp/opencode/r165/test_model_provenance

#include "cyber_llama/model_provenance.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::model_provenance;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, const char * file, int line,
           const std::string & msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

bool is_lower_hex_64(const std::string & s) {
    if (s.size() != 64U) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

std::string replace_once(std::string s, const std::string & from,
                         const std::string & to) {
    const size_t pos = s.find(from);
    if (pos != std::string::npos) {
        s.replace(pos, from.size(), to);
    }
    return s;
}

struct TempFile {
    std::string path;

    explicit TempFile(const char * tag) {
        ::mkdir("/tmp/opencode/r165", 0700);
        std::string tmpl = std::string("/tmp/opencode/r165/") + tag + "_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        const int fd = ::mkstemp(buf.data());
        if (fd >= 0) {
            ::close(fd);
            path.assign(buf.data());
        }
    }
    ~TempFile() {
        if (!path.empty()) {
            ::remove(path.c_str());
        }
    }
    TempFile(const TempFile &) = delete;
    TempFile & operator=(const TempFile &) = delete;
};

bool write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const size_t wrote = bytes.empty()
            ? 0U
            : std::fwrite(bytes.data(), 1U, bytes.size(), f);
    const bool flushed = std::fflush(f) == 0;
    std::fclose(f);
    return wrote == bytes.size() && flushed;
}

std::vector<uint8_t> synthetic_bytes(size_t n, uint8_t seed = 11U) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>(
                (static_cast<unsigned>(i) * 37U + seed) & 0xffU);
    }
    return out;
}

std::string sha_of_string(const std::string & s) {
    return sha256_hex(s.data(), s.size());
}

bool build_fixture(const std::string & path,
                   const std::vector<uint8_t> & bytes,
                   const ProvenanceLimits & limits,
                   ModelManifest * out) {
    if (!write_file(path, bytes)) return false;
    FileManifestRequest req;
    req.path = path;
    req.model_name = "synthetic-model";
    req.format = "gguf";
    req.source = "https://example.invalid/model";
    req.license = "apache-2.0";
    req.rights = "public-domain";
    req.notes = "synthetic fixture";
    SegmentDescriptor s0;
    s0.name = "blk.0.weight";
    s0.offset = 0;
    s0.length = 128;
    s0.dtype = "F32";
    s0.quant = "Q4_K_M";
    SegmentDescriptor s1;
    s1.name = "blk.1.weight";
    s1.offset = 128;
    s1.length = 200;
    s1.dtype = "Q4_K";
    s1.quant = "Q4_K_M";
    SegmentDescriptor s2;
    s2.name = "output.weight";
    s2.offset = 400;
    s2.length = 100;
    s2.dtype = "F16";
    s2.quant.clear();
    req.segments = {s0, s1, s2};
    std::string reason;
    const ProvenanceStatus st = build_manifest_from_file(req, limits, out,
                                                         &reason);
    return st == ProvenanceStatus::Ok && reason == "OK";
}

// ---------------------------------------------------------------------------
// SHA-256 streaming and file hashing
// ---------------------------------------------------------------------------

void test_sha256_vectors() {
    CHECK(sha256_hex(std::string_view("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string_view("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string_view(
              "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    std::string million(1000000U, 'a');
    CHECK(sha256_hex(million) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    struct Vec { size_t n; const char * hex; };
    const Vec small[] = {
        {55U, "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"},
        {56U, "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"},
        {63U, "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"},
        {64U, "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"},
        {65U, "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"},
        {127U, "c57e9278af78fa3cab38667bef4ce29d783787a2f731d4e12200270f0c32320a"},
        {128U, "6836cf13bac400e9105071cd6af47084dfacad4e5e302c94bfed24e013afb73e"},
        {129U, "c12cb024a2e5551cca0e08fce8f1c5e314555cc3fef6329ee994a3db752166ae"},
    };
    for (const auto & v : small) {
        const std::string data(v.n, 'a');
        CHECK_MSG(sha256_hex(data) == v.hex,
                  "length " + std::to_string(v.n));
    }
}

void test_streaming_sha256_chunks() {
    const std::string data =
            "synthetic-streaming-sha256-payload-0123456789-abcdefghijklmnopqrstuvwxyz";
    const std::string expected = sha256_hex(data);

    StreamingSha256 h;
    CHECK(h.bytes_updated() == 0U);
    // Split at awkward boundaries including >64-byte block crossings.
    const size_t sizes[] = {1U, 2U, 3U, 0U, 7U, 13U, 31U, 63U, 65U, 100U};
    size_t pos = 0U;
    for (size_t take : sizes) {
        if (pos >= data.size()) break;
        const size_t n = take > data.size() - pos ? data.size() - pos : take;
        h.update(data.data() + pos, n);
        pos += n;
    }
    if (pos < data.size()) {
        h.update(std::string_view(data).substr(pos));
    }
    CHECK(h.bytes_updated() == data.size());
    const std::string first = h.final_hex();
    CHECK(first == expected);
    const std::string second = h.final_hex();
    CHECK(second == expected);

    // Update after finalize is ignored until reset().
    h.update("ignored");
    CHECK(h.final_hex() == expected);

    h.reset();
    CHECK(h.bytes_updated() == 0U);
    h.update(data);
    CHECK(h.final_hex() == expected);
}

void test_file_hash_bounded_streaming() {
    TempFile tf("hash");
    CHECK(!tf.path.empty());
    const std::vector<uint8_t> bytes = synthetic_bytes(4096U, 3U);
    CHECK(write_file(tf.path, bytes));

    ProvenanceLimits lim;
    lim.hash_chunk_bytes = 7U; // force hundreds of bounded reads
    HashResult r;
    ProvenanceStatus st = hash_file(tf.path, lim, &r);
    const std::string expected = sha256_hex(bytes.data(), bytes.size());
    CHECK(st == ProvenanceStatus::Ok);
    CHECK(r.ok());
    CHECK(r.sha256 == expected);
    CHECK(r.bytes_hashed == bytes.size());
    const uint64_t expected_chunks = (bytes.size() + 6U) / 7U;
    CHECK(r.chunks_read == expected_chunks);

    lim.hash_chunk_bytes = 64U * 1024U;
    HashResult r2;
    st = hash_file(tf.path, lim, &r2);
    CHECK(st == ProvenanceStatus::Ok);
    CHECK(r2.sha256 == expected);
    CHECK(r2.chunks_read == 1U);

    // Segment hashing (split range) matches direct slice hash.
    lim.hash_chunk_bytes = 64U;
    HashResult sr;
    st = hash_file_segment(tf.path, 100U, 1500U, lim, &sr);
    CHECK(st == ProvenanceStatus::Ok);
    CHECK(sr.sha256 == sha256_hex(bytes.data() + 100U, 1500U));
    CHECK(sr.bytes_hashed == 1500U);
    CHECK(sr.chunks_read == (1500U + 63U) / 64U);

    // Zero-length hash of empty file.
    const TempFile empty("empty");
    CHECK(!empty.path.empty());
    CHECK(write_file(empty.path, {}));
    HashResult er;
    st = hash_file(empty.path, lim, &er);
    CHECK(st == ProvenanceStatus::Ok);
    CHECK(er.sha256 == sha256_hex(std::string_view("")));
    CHECK(er.bytes_hashed == 0U);
    CHECK(er.chunks_read == 0U);

    uint64_t size = 0;
    std::string reason;
    CHECK(probe_file_size(tf.path, lim, &size, &reason) == ProvenanceStatus::Ok);
    CHECK(size == bytes.size());
    CHECK(reason == "OK");

    // Missing file is typed NODATA, not RED.
    HashResult missing;
    st = hash_file("/tmp/opencode/r165/definitely-not-here-r165.bin", lim,
                   &missing);
    CHECK(st == ProvenanceStatus::FileNotFound);
    CHECK(missing.reason == "NODATA:file-not-found");

    // Segment beyond EOF / overflow / truncation.
    HashResult tr;
    st = hash_file_segment(tf.path, bytes.size() - 1U, 2U, lim, &tr);
    CHECK(st == ProvenanceStatus::TruncatedFile);
    CHECK(tr.reason == "RED:truncated-file");

    HashResult ov;
    st = hash_file_segment(tf.path, UINT64_MAX - 3U, 16U, lim, &ov);
    CHECK(st == ProvenanceStatus::SegmentBounds);
    CHECK(ov.reason == "RED:segment-bounds");

    // Limit enforcement.
    ProvenanceLimits tiny = lim;
    tiny.max_file_bytes = 1024U;
    HashResult lr;
    st = hash_file(tf.path, tiny, &lr);
    CHECK(st == ProvenanceStatus::LimitExceeded);
    CHECK(lr.reason == "RED:limit-exceeded");

    ProvenanceLimits bad = lim;
    bad.hash_chunk_bytes = 0U;
    std::string bad_reason;
    CHECK(!validate_limits(bad, &bad_reason));
    CHECK(bad_reason == "RED:invalid-argument");
    bad = lim;
    bad.hash_chunk_bytes = kHardMaxHashChunkBytes + 1U;
    CHECK(!validate_limits(bad));
    bad = lim;
    bad.max_segments = 0U;
    CHECK(!validate_limits(bad));
    bad = lim;
    bad.max_json_bytes = kHardMaxJsonBytes + 1U;
    CHECK(!validate_limits(bad));
    bad = lim;
    bad.max_cache_entries = 0U;
    CHECK(!validate_limits(bad));

    // Invalid path / null output.
    HashResult nr;
    CHECK(hash_file("", lim, &nr) == ProvenanceStatus::InvalidArgument);
    CHECK(hash_file(tf.path, lim, nullptr) == ProvenanceStatus::InvalidArgument);
}

// ---------------------------------------------------------------------------
// Merkle root
// ---------------------------------------------------------------------------

void test_merkle_root() {
    SegmentDescriptor a;
    a.name = "w0";
    a.offset = 0;
    a.length = 4;
    a.dtype = "F32";
    a.sha256 = sha_of_string("seg0");

    SegmentDescriptor b;
    b.name = "w1";
    b.offset = 4;
    b.length = 8;
    b.dtype = "Q4_K";
    b.quant = "Q4_K_M";
    b.sha256 = sha_of_string("seg1");

    // Independently computed expected values (Python hashlib).
    CHECK(merkle_leaf_hash(a, 0U) ==
          "9460d4bebc8a49fca74d36c67942feb67a70551122f5ab29d8bca85626ff5831");
    CHECK(merkle_leaf_hash(b, 1U) ==
          "d1780cc48b08cb9601f06ecb04f2169ee3b58ee7e3a05f4a19e622adf8399160");

    const std::vector<SegmentDescriptor> segs = {a, b};
    const std::string root1 = manifest_merkle_root(segs);
    const std::string root2 = manifest_merkle_root(segs);
    CHECK(is_lower_hex_64(root1));
    CHECK(root1 == root2);
    CHECK(root1 ==
          "da2d0c12a96c3955910fcdd309465c719916b0373b023b89e05e70a967d0717c");

    // Reordering descriptors changes ordinals and therefore the root.
    const std::vector<SegmentDescriptor> reordered = {b, a};
    const std::string root_reordered = manifest_merkle_root(reordered);
    CHECK(root_reordered != root1);
    CHECK(is_lower_hex_64(root_reordered));

    // Any descriptor field change changes the leaf (and root).
    SegmentDescriptor a2 = a;
    a2.offset = 1;
    CHECK(merkle_leaf_hash(a2, 0U) != merkle_leaf_hash(a, 0U));
    a2 = a;
    a2.length = 5;
    CHECK(merkle_leaf_hash(a2, 0U) != merkle_leaf_hash(a, 0U));
    a2 = a;
    a2.dtype = "F16";
    CHECK(merkle_leaf_hash(a2, 0U) != merkle_leaf_hash(a, 0U));
    a2 = a;
    a2.quant = "Q8_0";
    CHECK(merkle_leaf_hash(a2, 0U) != merkle_leaf_hash(a, 0U));
    a2 = a;
    a2.sha256 = sha_of_string("other");
    CHECK(merkle_leaf_hash(a2, 0U) != merkle_leaf_hash(a, 0U));

    // Sorted leaf-hash root is order-insensitive and matches fixture.
    const std::vector<std::string> leaves = {
        merkle_leaf_hash(a, 0U), merkle_leaf_hash(b, 1U)};
    std::string r_ab;
    std::string r_ba;
    CHECK(merkle_root_from_leaf_hashes(leaves, &r_ab) == ProvenanceStatus::Ok);
    const std::vector<std::string> leaves_swapped = {leaves[1], leaves[0]};
    CHECK(merkle_root_from_leaf_hashes(leaves_swapped, &r_ba) ==
          ProvenanceStatus::Ok);
    CHECK(r_ab == r_ba);
    CHECK(r_ab == root1);

    std::string empty_root;
    CHECK(merkle_root_from_leaf_hashes({}, &empty_root) ==
          ProvenanceStatus::Ok);
    CHECK(empty_root ==
          "8c33b8a3256818b66b76e82cae97f1e2849a7bb7f841e4770a0cacd0a902002c");

    std::string bad_root;
    std::string reason;
    const std::vector<std::string> bad = {"not-a-hash"};
    CHECK(merkle_root_from_leaf_hashes(bad, &bad_root, &reason) ==
          ProvenanceStatus::SegmentHashInvalid);
    CHECK(reason == "RED:segment-hash-invalid");
    CHECK(merkle_root_from_leaf_hashes(leaves, nullptr, &reason) ==
          ProvenanceStatus::InvalidArgument);
}

// ---------------------------------------------------------------------------
// Manifest build / JSON / verification
// ---------------------------------------------------------------------------

void test_manifest_build_and_roundtrip() {
    TempFile tf("manifest");
    CHECK(!tf.path.empty());
    const std::vector<uint8_t> bytes = synthetic_bytes(600U, 11U);
    ProvenanceLimits lim;
    ModelManifest manifest;
    CHECK(build_fixture(tf.path, bytes, lim, &manifest));
    CHECK(manifest.schema == kManifestSchema);
    CHECK(manifest.segments.size() == 3U);
    CHECK(manifest.segments[0].sha256 ==
          sha256_hex(bytes.data(), 128U));
    CHECK(manifest.segments[1].sha256 ==
          sha256_hex(bytes.data() + 128U, 200U));
    CHECK(manifest.segments[2].sha256 ==
          sha256_hex(bytes.data() + 400U, 100U));
    CHECK(manifest.segments[2].quant.empty());
    CHECK(is_lower_hex_64(manifest.merkle_root));
    CHECK(is_lower_hex_64(manifest.manifest_sha256));
    CHECK(manifest.merkle_root == manifest_merkle_root(manifest.segments));
    CHECK(manifest.manifest_sha256 ==
          sha256_hex(manifest_body_json(manifest)));

    const std::string json = manifest_to_json(manifest);
    CHECK(json.find('\n') == std::string::npos);
    CHECK(contains(json, "\"schema\":\"cyber-llama.model-provenance.manifest.v1\""));
    CHECK(contains(json, "\"quant\":\"NODATA:missing\""));
    CHECK(!contains(json, "\"quant\":\"\""));
    CHECK(!contains(manifest_body_json(manifest), "manifest_sha256"));
    CHECK(contains(json, "\"manifest_sha256\":\"" + manifest.manifest_sha256 + "\""));

    // Deterministic rebuild.
    ModelManifest again;
    CHECK(build_fixture(tf.path, bytes, lim, &again));
    CHECK(manifest_to_json(again) == json);

    // Parse + verify roundtrip.
    ModelManifest parsed;
    std::string reason;
    CHECK(manifest_from_json(json, lim, &parsed, &reason) ==
          ProvenanceStatus::Ok);
    CHECK(reason == "OK");
    CHECK(manifest_to_json(parsed) == json);
    CHECK(parsed.manifest_sha256 == manifest.manifest_sha256);
    CHECK(parsed.source == "https://example.invalid/model");
    CHECK(parsed.segments[2].quant.empty());

    VerifyReport report;
    CHECK(verify_manifest(parsed, lim, &report) == ProvenanceStatus::Ok);
    CHECK(report.ok());
    CHECK(report.manifest_valid);
    CHECK(report.digest_valid);
    CHECK(report.merkle_valid);
    CHECK(report.segments_checked == 3U);
    CHECK(!report.file_checked);

    // Verify against the file and via JSON-against-file.
    CHECK(verify_manifest_against_file(parsed, tf.path, lim, &report) ==
          ProvenanceStatus::Ok);
    CHECK(report.ok());
    CHECK(report.file_checked);
    CHECK(report.segments_checked == 3U);
    CHECK(report.bytes_checked == 428U);
    CHECK(verify_manifest_json_against_file(json, tf.path, lim, &report) ==
          ProvenanceStatus::Ok);
    CHECK(report.ok());

    // Notes may contain newline/tab and roundtrip escaped.
    ManifestInput input;
    input.model_name = "notes-model";
    input.format = "gguf";
    input.file_size = manifest.file_size;
    input.source = manifest.source;
    input.license = manifest.license;
    input.rights = manifest.rights;
    input.notes = "line1\nline2\tend";
    input.segments = manifest.segments;
    ModelManifest with_notes;
    CHECK(make_manifest(input, lim, &with_notes, &reason) ==
          ProvenanceStatus::Ok);
    const std::string notes_json = manifest_to_json(with_notes);
    CHECK(contains(notes_json, "line1\\nline2\\tend"));
    ModelManifest notes_parsed;
    CHECK(manifest_from_json(notes_json, lim, &notes_parsed, &reason) ==
          ProvenanceStatus::Ok);
    CHECK(notes_parsed.notes == "line1\nline2\tend");
}

void test_manifest_tamper_and_typed_errors() {
    TempFile tf("tamper");
    CHECK(!tf.path.empty());
    const std::vector<uint8_t> bytes = synthetic_bytes(600U, 17U);
    ProvenanceLimits lim;
    ModelManifest manifest;
    CHECK(build_fixture(tf.path, bytes, lim, &manifest));
    const std::string json = manifest_to_json(manifest);

    // Changed JSON field -> digest mismatch.
    const std::string tampered_json = replace_once(
            json, "\"model_name\":\"synthetic-model\"",
            "\"model_name\":\"synthetic-modeX\"");
    CHECK(tampered_json != json);
    ModelManifest parsed;
    std::string reason;
    CHECK(manifest_from_json(tampered_json, lim, &parsed, &reason) ==
          ProvenanceStatus::ManifestDigestMismatch);
    CHECK(reason == "RED:manifest-digest-mismatch");

    // Truncated JSON -> malformed.
    CHECK(manifest_from_json(json.substr(0U, json.size() - 5U), lim, &parsed,
                             &reason) == ProvenanceStatus::MalformedManifest);
    CHECK(reason == "RED:malformed-manifest");

    // Wrong schema.
    const std::string wrong_schema = replace_once(
            json, kManifestSchema, "cyber-llama.model-provenance.manifest.v0");
    CHECK(manifest_from_json(wrong_schema, lim, &parsed, &reason) ==
          ProvenanceStatus::SchemaMismatch);
    CHECK(reason == "RED:schema-mismatch");

    // Reordered / duplicated segment arrays fail with typed reasons before
    // any digest reseal could hide them.
    ModelManifest reordered = manifest;
    std::swap(reordered.segments[0], reordered.segments[1]);
    CHECK(manifest_from_json(manifest_to_json(reordered), lim, &parsed,
                             &reason) == ProvenanceStatus::ReorderedSegment);
    ModelManifest duplicated = manifest;
    duplicated.segments[1].name = duplicated.segments[0].name;
    CHECK(manifest_from_json(manifest_to_json(duplicated), lim, &parsed,
                             &reason) == ProvenanceStatus::DuplicateSegment);
    CHECK(reason == "RED:duplicate-segment");

    // Oversized JSON.
    ProvenanceLimits small_json = lim;
    small_json.max_json_bytes = 64U;
    CHECK(manifest_from_json(json, small_json, &parsed, &reason) ==
          ProvenanceStatus::LimitExceeded);

    // Tampered struct without resealing -> digest mismatch.
    ModelManifest m2 = manifest;
    m2.source = "https://example.invalid/other";
    VerifyReport report;
    CHECK(verify_manifest(m2, lim, &report) ==
          ProvenanceStatus::ManifestDigestMismatch);
    CHECK(report.reason == "RED:manifest-digest-mismatch");
    CHECK(!report.digest_valid);

    // Tampered merkle with recomputed digest -> merkle mismatch.
    ModelManifest m3 = manifest;
    m3.merkle_root = sha_of_string("bogus-merkle");
    m3.manifest_sha256 = sha256_hex(manifest_body_json(m3));
    CHECK(verify_manifest(m3, lim, &report) ==
          ProvenanceStatus::MerkleMismatch);
    CHECK(report.reason == "RED:merkle-mismatch");

    // Tampered segment hash without resealing -> digest mismatch.
    ModelManifest m4 = manifest;
    m4.segments[1].sha256 = sha_of_string("changed");
    CHECK(verify_manifest(m4, lim, &report) ==
          ProvenanceStatus::ManifestDigestMismatch);

    // Reordered descriptors rejected at build/verify.
    ModelManifest m5 = manifest;
    std::swap(m5.segments[0], m5.segments[1]);
    m5.merkle_root = manifest_merkle_root(m5.segments);
    m5.manifest_sha256 = sha256_hex(manifest_body_json(m5));
    CHECK(verify_manifest(m5, lim, &report) ==
          ProvenanceStatus::ReorderedSegment);
    CHECK(report.reason == "RED:reordered-segment");

    // Duplicate segment name rejected.
    ModelManifest m6 = manifest;
    m6.segments[1].name = m6.segments[0].name;
    m6.merkle_root = manifest_merkle_root(m6.segments);
    m6.manifest_sha256 = sha256_hex(manifest_body_json(m6));
    CHECK(verify_manifest(m6, lim, &report) ==
          ProvenanceStatus::DuplicateSegment);

    // Segment bounds, overflow, zero length, overlap.
    ManifestInput in;
    in.model_name = "bounds-model";
    in.file_size = 100U;
    SegmentDescriptor seg;
    seg.name = "s";
    seg.offset = 90;
    seg.length = 20;
    seg.dtype = "F32";
    seg.sha256 = sha_of_string("s");
    in.segments = {seg};
    ModelManifest out;
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::SegmentBounds);
    CHECK(reason == "RED:segment-bounds");

    in.segments[0].offset = UINT64_MAX - 3U;
    in.segments[0].length = 8U;
    in.file_size = 100U;
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::SegmentBounds);

    in.segments[0].offset = 0U;
    in.segments[0].length = 0U;
    in.file_size = 100U;
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::SegmentBounds);

    SegmentDescriptor a = in.segments[0];
    a.offset = 0;
    a.length = 60;
    a.name = "a";
    a.sha256 = sha_of_string("a");
    SegmentDescriptor b = a;
    b.name = "b";
    b.offset = 40;
    b.length = 60;
    b.sha256 = sha_of_string("b");
    in.file_size = 100U;
    in.segments = {a, b};
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::SegmentOverlap);

    b.offset = 0;
    b.length = 60;
    b.sha256 = a.sha256;
    in.segments = {a, b};
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::DuplicateSegment);

    in.segments = {};
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::EmptySegments);

    // Limits: max_segments / max_json / max_name.
    in.segments = {a, b};
    b.name = "b";
    b.offset = 60;
    b.length = 20;
    ProvenanceLimits one_seg = lim;
    one_seg.max_segments = 1U;
    CHECK(make_manifest(in, one_seg, &out, &reason) ==
          ProvenanceStatus::LimitExceeded);

    ProvenanceLimits small_name = lim;
    small_name.max_name_bytes = 2U;
    CHECK(make_manifest(in, small_name, &out, &reason) ==
          ProvenanceStatus::LimitExceeded);

    // Invalid segment hash format.
    b.sha256 = "NOTHEX";
    in.segments = {a, b};
    CHECK(make_manifest(in, lim, &out, &reason) ==
          ProvenanceStatus::SegmentHashInvalid);

    // seal_manifest recomputes while preserving failure behavior.
    ModelManifest to_seal = manifest;
    to_seal.merkle_root = "stale";
    to_seal.manifest_sha256 = "stale";
    CHECK(seal_manifest(&to_seal, lim, &reason) == ProvenanceStatus::Ok);
    CHECK(to_seal.merkle_root == manifest.merkle_root);
    CHECK(to_seal.manifest_sha256 == manifest.manifest_sha256);
    CHECK(seal_manifest(nullptr, lim, &reason) ==
          ProvenanceStatus::InvalidArgument);
}

void test_secret_rejection() {
    const char * secrets[] = {
        "sk-proj-1234567890abcdef",
        "ghp_1234567890abcdefghij",
        "hf_1234567890abcdefghij",
        "AKIAABCDEFGHIJKLMNOP",
        "Bearer eyJhbGciOiJIUzI1NiJ9",
        "password=hunter2",
        "api_key: xyz1234",
        "https://user:pass@example.invalid/model",
        "-----BEGIN PRIVATE KEY-----\nabc",
        "token=abcd1234",
        "client_secret: 12345678",
    };
    for (const char * s : secrets) {
        CHECK_MSG(contains_secret_material(s), std::string("should reject: ") + s);
    }
    CHECK(!contains_secret_material("https://example.invalid/model"));
    CHECK(!contains_secret_material("apache-2.0"));
    CHECK(!contains_secret_material("synthetic fixture notes"));
    CHECK(!contains_secret_material("token budget 4096"));
    CHECK(!contains_secret_material("task-12345678901234567890"));

    TempFile tf("secret");
    CHECK(!tf.path.empty());
    ModelManifest base;
    ProvenanceLimits lim;
    CHECK(build_fixture(tf.path, synthetic_bytes(600U, 11U), lim, &base));

    // Reject secret in each optional provenance field, without echoing it.
    const char * fields[] = {"source", "license", "rights", "notes"};
    for (const char * field : fields) {
        ManifestInput in;
        in.model_name = base.model_name;
        in.format = base.format;
        in.file_size = base.file_size;
        in.source = base.source;
        in.license = base.license;
        in.rights = base.rights;
        in.notes = base.notes;
        const std::string secret = "AKIAABCDEFGHIJKLMNOP";
        if (std::strcmp(field, "source") == 0) in.source = secret;
        if (std::strcmp(field, "license") == 0) in.license = "password=hunter2";
        if (std::strcmp(field, "rights") == 0) in.rights = "Bearer abcdefgh1234";
        if (std::strcmp(field, "notes") == 0) in.notes = "token=abcd1234";
        in.segments = base.segments;
        ModelManifest out;
        std::string reason;
        CHECK(make_manifest(in, lim, &out, &reason) ==
              ProvenanceStatus::SecretMaterial);
        CHECK(reason == "RED:secret-material");
        CHECK(reason.find(secret) == std::string::npos);
        CHECK(reason.find("hunter2") == std::string::npos);
        CHECK(reason.find("abcdefgh1234") == std::string::npos);
    }

    // Secret in segment name/dtype rejected too.
    ManifestInput in2;
    in2.model_name = base.model_name;
    in2.file_size = base.file_size;
    in2.segments = base.segments;
    in2.segments[0].name = "sk-proj-1234567890abcdef";
    ModelManifest out2;
    std::string reason2;
    CHECK(make_manifest(in2, lim, &out2, &reason2) ==
          ProvenanceStatus::SecretMaterial);

    // Parsing a resealed-looking JSON with secret text is also rejected.
    const std::string json = manifest_to_json(base);
    const std::string poisoned = replace_once(
            json, "https://example.invalid/model", "password=hunter2");
    ModelManifest parsed;
    CHECK(manifest_from_json(poisoned, lim, &parsed, &reason2) ==
          ProvenanceStatus::SecretMaterial);
    CHECK(reason2 == "RED:secret-material");
    CHECK(reason2.find("hunter2") == std::string::npos);
}

void test_file_verification_typed_failures() {
    TempFile tf("verify");
    CHECK(!tf.path.empty());
    const std::vector<uint8_t> bytes = synthetic_bytes(600U, 23U);
    ProvenanceLimits lim;
    ModelManifest manifest;
    CHECK(build_fixture(tf.path, bytes, lim, &manifest));
    VerifyReport report;

    // Changed byte inside a segment (same size) -> changed-segment.
    std::vector<uint8_t> changed = bytes;
    changed[150] ^= 0x01U;
    CHECK(write_file(tf.path, changed));
    CHECK(verify_manifest_against_file(manifest, tf.path, lim, &report) ==
          ProvenanceStatus::ChangedSegment);
    CHECK(report.reason == "RED:changed-segment");
    CHECK(report.first_failure_index == 1U);
    CHECK(report.first_failure_segment == "blk.1.weight");
    CHECK(report.segments_checked == 1U);

    // Restore, then truncate => truncated-file (NODATA not used; RED).
    CHECK(write_file(tf.path, bytes));
    CHECK(verify_manifest_against_file(manifest, tf.path, lim, &report) ==
          ProvenanceStatus::Ok);
    std::vector<uint8_t> truncated(bytes.begin(), bytes.begin() + 500);
    CHECK(write_file(tf.path, truncated));
    CHECK(verify_manifest_against_file(manifest, tf.path, lim, &report) ==
          ProvenanceStatus::TruncatedFile);
    CHECK(report.reason == "RED:truncated-file");

    // Extra bytes => file-size-mismatch.
    std::vector<uint8_t> extended = bytes;
    extended.push_back(0xaaU);
    CHECK(write_file(tf.path, extended));
    CHECK(verify_manifest_against_file(manifest, tf.path, lim, &report) ==
          ProvenanceStatus::FileSizeMismatch);

    // Missing file => typed NODATA:file-not-found.
    CHECK(::remove(tf.path.c_str()) == 0);
    CHECK(verify_manifest_against_file(manifest, tf.path, lim, &report) ==
          ProvenanceStatus::FileNotFound);
    CHECK(report.reason == "NODATA:file-not-found");

    // Truncated range passed directly to hash_file_segment is RED.
    CHECK(write_file(tf.path, truncated));
    HashResult hr;
    CHECK(hash_file_segment(tf.path, 450U, 100U, lim, &hr) ==
          ProvenanceStatus::TruncatedFile);
    CHECK(hr.reason == "RED:truncated-file");
}

void test_detached_segment_verification() {
    TempFile tf("detached");
    CHECK(!tf.path.empty());
    ProvenanceLimits lim;
    ModelManifest manifest;
    CHECK(build_fixture(tf.path, synthetic_bytes(600U, 29U), lim, &manifest));
    const std::vector<SegmentDescriptor> good = manifest.segments;
    VerifyReport report;
    CHECK(verify_segments_against_manifest(manifest, good, lim, &report) ==
          ProvenanceStatus::Ok);
    CHECK(report.ok());
    CHECK(report.segments_checked == 3U);

    // Changed hash/offset/length/dtype/quant -> changed-segment.
    std::vector<SegmentDescriptor> obs = good;
    obs[1].sha256 = sha_of_string("changed");
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::ChangedSegment);
    CHECK(report.reason == "RED:changed-segment");
    CHECK(report.first_failure_index == 1U);

    obs = good;
    obs[1].offset = 129U;
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::ChangedSegment);

    obs = good;
    obs[2].dtype = "F32";
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::ChangedSegment);

    obs = good;
    obs[2].quant = "Q8_0";
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::ChangedSegment);

    // Reordered candidate list.
    obs = good;
    std::swap(obs[0], obs[1]);
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::ReorderedSegment);
    CHECK(report.reason == "RED:reordered-segment");

    // Duplicate observed segment.
    obs = good;
    obs[1] = obs[0];
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::DuplicateSegment);
    CHECK(report.reason == "RED:duplicate-segment");

    // Missing observed segment.
    obs = good;
    obs.pop_back();
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::MissingSegment);
    CHECK(report.reason == "RED:missing-segment");

    // Unexpected extra observed segment.
    obs = good;
    SegmentDescriptor extra = good[0];
    extra.name = "extra.weight";
    obs.push_back(extra);
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::UnexpectedSegment);
    CHECK(report.reason == "RED:unexpected-segment");

    // Observed segment with secret is rejected without echo.
    obs = good;
    obs[0].name = "sk-proj-1234567890abcdef";
    CHECK(verify_segments_against_manifest(manifest, obs, lim, &report) ==
          ProvenanceStatus::SecretMaterial);
    CHECK(report.reason == "RED:secret-material");
}

void test_manifest_store_and_string_cache() {
    TempFile tf("store");
    CHECK(!tf.path.empty());
    const std::vector<uint8_t> bytes = synthetic_bytes(600U, 31U);
    ProvenanceLimits lim;
    ModelManifest base;
    CHECK(build_fixture(tf.path, bytes, lim, &base));

    // Build 3 distinct manifests (different model names / digest).
    ManifestInput in;
    in.file_size = base.file_size;
    in.source = base.source;
    in.license = base.license;
    in.rights = base.rights;
    in.notes = base.notes;
    in.segments = base.segments;
    ModelManifest m1;
    ModelManifest m2;
    ModelManifest m3;
    std::string reason;
    in.model_name = "model-a";
    CHECK(make_manifest(in, lim, &m1, &reason) == ProvenanceStatus::Ok);
    in.model_name = "model-b";
    CHECK(make_manifest(in, lim, &m2, &reason) == ProvenanceStatus::Ok);
    in.model_name = "model-c";
    CHECK(make_manifest(in, lim, &m3, &reason) == ProvenanceStatus::Ok);
    CHECK(m1.manifest_sha256 != m2.manifest_sha256);
    CHECK(m2.manifest_sha256 != m3.manifest_sha256);

    ManifestStore store(lim);
    ModelManifest got;
    CHECK(store.get(m1.manifest_sha256, &got, &reason) ==
          ProvenanceStatus::CacheMiss);
    CHECK(reason == "NODATA:cache-miss");
    CHECK(store.size() == 0U);
    CHECK(store.put(m1, &reason) == ProvenanceStatus::Ok);
    CHECK(store.size() == 1U);
    CHECK(store.contains(m1.manifest_sha256));
    CHECK(!store.contains(m2.manifest_sha256));
    CHECK(store.get(m1.manifest_sha256, &got, &reason) ==
          ProvenanceStatus::Ok);
    CHECK(got.manifest_sha256 == m1.manifest_sha256);
    CHECK(got.model_name == "model-a");

    // Tampered manifest refused; store unchanged.
    ModelManifest bad = m2;
    bad.model_name = "tampered";
    CHECK(store.put(bad, &reason) ==
          ProvenanceStatus::ManifestDigestMismatch);
    CHECK(store.size() == 1U);

    // put_json path.
    CHECK(store.put_json(manifest_to_json(m2), &reason) ==
          ProvenanceStatus::Ok);
    CHECK(store.size() == 2U);
    CHECK(store.keys().size() == 2U);
    CHECK(store.keys()[0] < store.keys()[1]);

    // Bounded FIFO eviction when capacity is 2.
    ProvenanceLimits lim2 = lim;
    lim2.max_cache_entries = 2U;
    ManifestStore fifo(lim2);
    CHECK(fifo.put(m1) == ProvenanceStatus::Ok);
    CHECK(fifo.put(m2) == ProvenanceStatus::Ok);
    CHECK(fifo.put(m3) == ProvenanceStatus::Ok);
    CHECK(fifo.size() == 2U);
    CHECK(!fifo.contains(m1.manifest_sha256));
    CHECK(fifo.contains(m2.manifest_sha256));
    CHECK(fifo.contains(m3.manifest_sha256));
    // Replacing existing entry does not evict or reorder.
    CHECK(fifo.put(m2) == ProvenanceStatus::Ok);
    CHECK(fifo.size() == 2U);
    CHECK(fifo.contains(m2.manifest_sha256));
    CHECK(fifo.contains(m3.manifest_sha256));

    // Serialization deterministic regardless of insertion order.
    ManifestStore sa(lim);
    ManifestStore sb(lim);
    CHECK(sa.put(m1) == ProvenanceStatus::Ok);
    CHECK(sa.put(m2) == ProvenanceStatus::Ok);
    CHECK(sb.put(m2) == ProvenanceStatus::Ok);
    CHECK(sb.put(m1) == ProvenanceStatus::Ok);
    std::string sa_text;
    std::string sb_text;
    CHECK(sa.serialize(&sa_text, &reason) == ProvenanceStatus::Ok);
    CHECK(sb.serialize(&sb_text, &reason) == ProvenanceStatus::Ok);
    CHECK(sa_text == sb_text);
    CHECK(sa_text.find('\n') != std::string::npos);
    CHECK(sa_text.find(manifest_to_json(m1)) != std::string::npos);
    CHECK(sa_text.find(manifest_to_json(m2)) != std::string::npos);

    // Deserialize roundtrip.
    ManifestStore loaded(lim);
    CHECK(loaded.deserialize(sa_text, &reason) == ProvenanceStatus::Ok);
    CHECK(loaded.size() == 2U);
    std::string loaded_text;
    CHECK(loaded.serialize(&loaded_text, &reason) == ProvenanceStatus::Ok);
    CHECK(loaded_text == sa_text);
    CHECK(loaded.get(m2.manifest_sha256, &got, &reason) ==
          ProvenanceStatus::Ok);
    CHECK(got.model_name == "model-b");

    // Duplicate line rejected.
    const std::string dup_text = manifest_to_json(m1) + "\n" +
                                 manifest_to_json(m1);
    ModelManifest marker;
    CHECK(loaded.get(m1.manifest_sha256, &marker, &reason) ==
          ProvenanceStatus::Ok);
    CHECK(loaded.deserialize(dup_text, &reason) ==
          ProvenanceStatus::DuplicateManifest);
    // Fail-closed: previous contents preserved.
    CHECK(loaded.size() == 2U);
    CHECK(loaded.contains(m1.manifest_sha256));

    // Tampered serialization rejected and preserves old contents.
    const std::string tampered_text = replace_once(
            sa_text, "model-a", "model-X");
    CHECK(loaded.deserialize(tampered_text, &reason) ==
          ProvenanceStatus::ManifestDigestMismatch);
    CHECK(loaded.size() == 2U);

    // Over capacity deserialize rejected.
    ManifestStore tiny(lim2);
    const std::string three_lines = manifest_to_json(m1) + "\n" +
                                    manifest_to_json(m2) + "\n" +
                                    manifest_to_json(m3);
    CHECK(tiny.deserialize(three_lines, &reason) ==
          ProvenanceStatus::LimitExceeded);
    CHECK(tiny.size() == 0U);

    // Erase / clear / empty serialization.
    CHECK(loaded.erase(m1.manifest_sha256));
    CHECK(!loaded.erase(m1.manifest_sha256));
    CHECK(loaded.size() == 1U);
    loaded.clear();
    CHECK(loaded.size() == 0U);
    std::string empty_text = "x";
    CHECK(loaded.serialize(&empty_text, &reason) == ProvenanceStatus::Ok);
    CHECK(empty_text.empty());
    CHECK(loaded.deserialize("", &reason) == ProvenanceStatus::Ok);
    CHECK(loaded.size() == 0U);

    // Null output guards.
    CHECK(store.get(m1.manifest_sha256, nullptr, &reason) ==
          ProvenanceStatus::InvalidArgument);
    CHECK(store.serialize(nullptr, &reason) == ProvenanceStatus::InvalidArgument);
}

void test_store_invalid_limits() {
    ProvenanceLimits bad;
    bad.hash_chunk_bytes = 0U;
    ManifestStore store(bad);
    ModelManifest m;
    std::string reason;
    CHECK(store.put(m, &reason) == ProvenanceStatus::InvalidArgument);
    CHECK(reason == "RED:invalid-argument");
    CHECK(store.get(sha_of_string("x"), &m, &reason) ==
          ProvenanceStatus::InvalidArgument);
}

} // namespace

int main() {
    test_sha256_vectors();
    test_streaming_sha256_chunks();
    test_file_hash_bounded_streaming();
    test_merkle_root();
    test_manifest_build_and_roundtrip();
    test_manifest_tamper_and_typed_errors();
    test_secret_rejection();
    test_file_verification_typed_failures();
    test_detached_segment_verification();
    test_manifest_store_and_string_cache();
    test_store_invalid_limits();

    std::printf("test_model_provenance: %d passed, %d failed\n",
                g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
