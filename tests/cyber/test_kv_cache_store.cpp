// Standalone C++17 unit test suite for cyber_llama::kv_cache_store (R197).
// SYNTHETIC test fixtures under /tmp/opencode/r197 only. Classical CPU; no
// quantum claim. Zero external frameworks and no llama/ggml dependency.

#include "cyber_llama/kv_cache_store.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace {

using cyber_llama::kv_cache_store::ArtifactKind;
using cyber_llama::kv_cache_store::Code;
using cyber_llama::kv_cache_store::CompactResult;
using cyber_llama::kv_cache_store::Config;
using cyber_llama::kv_cache_store::crc32_ieee;
using cyber_llama::kv_cache_store::Digest;
using cyber_llama::kv_cache_store::digest_hex;
using cyber_llama::kv_cache_store::EntryInfo;
using cyber_llama::kv_cache_store::FileIo;
using cyber_llama::kv_cache_store::OpenOptions;
using cyber_llama::kv_cache_store::OpenResult;
using cyber_llama::kv_cache_store::Ownership;
using cyber_llama::kv_cache_store::PosixFileIo;
using cyber_llama::kv_cache_store::PutResult;
using cyber_llama::kv_cache_store::Receipt;
using cyber_llama::kv_cache_store::RefResult;
using cyber_llama::kv_cache_store::RebuildResult;
using cyber_llama::kv_cache_store::RecoveryReport;
using cyber_llama::kv_cache_store::sha256;
using cyber_llama::kv_cache_store::sha256_empty;
using cyber_llama::kv_cache_store::SyncMode;
using cyber_llama::kv_cache_store::kIndexFileName;
using cyber_llama::kv_cache_store::kJournalFileName;
using cyber_llama::kv_cache_store::kJournalMagic;
using cyber_llama::kv_cache_store::kIndexMagic;
using cyber_llama::kv_cache_store::kFrameHeaderBytes;
using cyber_llama::kv_cache_store::kIndexHeaderBytes;
using cyber_llama::kv_cache_store::reason_is_nodata;
using cyber_llama::kv_cache_store::reason_is_red;
using cyber_llama::kv_cache_store::Status;
using KVStore = cyber_llama::kv_cache_store::KvCacheStore;

// -----------------------------------------------------------------------------
// Test harness
// -----------------------------------------------------------------------------

struct TestRunner {
    int passed = 0;
    int failed = 0;

    bool check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = std::string()) {
        if (cond) {
            ++passed;
            return true;
        }
        ++failed;
        std::fprintf(stderr, "FAIL %s:%d: %s%s%s\n", file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
        return false;
    }
};

#define CHECK(cond) r.check((cond), #cond, __FILE__, __LINE__)
#define CHECKM(cond, msg) r.check((cond), #cond, __FILE__, __LINE__, (msg))

bool open_ok(TestRunner & r, const OpenResult & op, const char * file, int line,
             const std::string & tag) {
    return r.check(op.status.ok() && op.store != nullptr, "open", file, line,
                   tag + " reason=" + op.status.reason);
}
#define REQUIRE_OPEN(store_expr, op, r, tag)                                   \
    do {                                                                       \
        if (!open_ok((r), (op), __FILE__, __LINE__, (tag))) {                  \
            return;                                                            \
        }                                                                      \
        (store_expr) = std::move((op).store);                                  \
    } while (false)

// -----------------------------------------------------------------------------
// Temp directory and raw file helpers (all fixtures stay under /tmp/opencode/r197)
// -----------------------------------------------------------------------------

void remove_tree(const std::string & dir) {
    DIR * d = ::opendir(dir.c_str());
    if (d != nullptr) {
        struct dirent * ent = nullptr;
        while ((ent = ::readdir(d)) != nullptr) {
            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            std::string child = dir + "/" + ent->d_name;
            struct stat st{};
            if (::lstat(child.c_str(), &st) == 0) {
                if (S_ISDIR(st.st_mode)) {
                    remove_tree(child);
                } else {
                    ::unlink(child.c_str());
                }
            }
        }
        ::closedir(d);
    }
    ::rmdir(dir.c_str());
}

class TempDir {
public:
    TempDir() {
        (void)::mkdir("/tmp/opencode", 0700);
        (void)::mkdir("/tmp/opencode/r197", 0700);
        std::string tmpl = "/tmp/opencode/r197/kvcs_test_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * made = ::mkdtemp(buf.data());
        if (made == nullptr) {
            std::perror("mkdtemp");
            std::exit(2);
        }
        path_ = made;
    }
    ~TempDir() {
        if (!path_.empty()) {
            remove_tree(path_);
        }
    }
    TempDir(const TempDir &) = delete;
    TempDir & operator=(const TempDir &) = delete;
    const std::string & path() const { return path_; }
    std::string file(const std::string & name) const { return path_ + "/" + name; }

private:
    std::string path_;
};

std::vector<uint8_t> slurp(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::vector<uint8_t>();
    }
    const std::streamoff sz = in.tellg();
    if (sz <= 0) {
        return std::vector<uint8_t>();
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(buf.data()), sz);
    if (!in) {
        return std::vector<uint8_t>();
    }
    return buf;
}

bool dump(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char *>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    return static_cast<bool>(out);
}

bool append_raw(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) {
        return false;
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char *>(data.data()),
                  static_cast<std::streamsize>(data.size()));
    }
    return static_cast<bool>(out);
}

bool path_exists(const std::string & path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

std::vector<std::string> list_dir(const std::string & dir) {
    std::vector<std::string> names;
    DIR * d = ::opendir(dir.c_str());
    if (d == nullptr) {
        return names;
    }
    struct dirent * ent = nullptr;
    while ((ent = ::readdir(d)) != nullptr) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        names.push_back(ent->d_name);
    }
    ::closedir(d);
    std::sort(names.begin(), names.end());
    return names;
}

uint16_t rd16(const std::vector<uint8_t> & d, size_t off) {
    return static_cast<uint16_t>(static_cast<uint16_t>(d[off]) |
                                 (static_cast<uint16_t>(d[off + 1]) << 8));
}

uint32_t rd32(const std::vector<uint8_t> & d, size_t off) {
    return static_cast<uint32_t>(d[off]) |
           (static_cast<uint32_t>(d[off + 1]) << 8) |
           (static_cast<uint32_t>(d[off + 2]) << 16) |
           (static_cast<uint32_t>(d[off + 3]) << 24);
}

uint64_t rd64(const std::vector<uint8_t> & d, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(d[off + static_cast<size_t>(i)]) << (8 * i);
    }
    return v;
}

void wr32(std::vector<uint8_t> & d, size_t off, uint32_t v) {
    d[off] = static_cast<uint8_t>(v & 0xffu);
    d[off + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    d[off + 2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    d[off + 3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

void w32arr(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

void recompute_frame_crcs(std::vector<uint8_t> & data, size_t off, size_t total) {
    uint8_t hdr[kFrameHeaderBytes];
    std::memcpy(hdr, data.data() + off, kFrameHeaderBytes);
    w32arr(hdr + 20, 0);
    w32arr(hdr + 60, 0);
    const uint32_t hcrc = crc32_ieee(hdr, kFrameHeaderBytes);
    wr32(data, off + 20, hcrc);
    std::memcpy(hdr, data.data() + off, kFrameHeaderBytes);
    w32arr(hdr + 60, 0);
    std::vector<uint8_t> tmp;
    tmp.insert(tmp.end(), hdr, hdr + kFrameHeaderBytes);
    tmp.insert(tmp.end(), data.begin() + static_cast<std::ptrdiff_t>(off + kFrameHeaderBytes),
               data.begin() + static_cast<std::ptrdiff_t>(off + total));
    const uint32_t rcrc = crc32_ieee(tmp.data(), tmp.size());
    wr32(data, off + 60, rcrc);
}

// -----------------------------------------------------------------------------
// Synthetic fixtures
// -----------------------------------------------------------------------------

Config base_cfg(const std::string & dir) {
    Config c;
    c.root_dir = dir;
    c.max_file_bytes = 1u << 20;
    c.max_payload_bytes = 1u << 18;
    c.quota_bytes = 1u << 20;
    c.session_quota_bytes = 0;
    c.max_blocks = 128;
    c.max_key_bytes = 128;
    c.max_tag_bytes = 64;
    c.max_retained_refs = 1024;
    c.reject_secrets = true;
    c.fsync_on_append = true;
    c.persist_index = true;
    return c;
}

Ownership owner_tag(const std::string & session = "sessA",
                    const std::string & owner = "tenantA",
                    const std::string & rights = "internal") {
    Ownership o;
    o.session = session;
    o.owner = owner;
    o.rights = rights;
    return o;
}

std::vector<uint8_t> make_payload(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t x = seed * 2654435761u + 17u;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        out[i] = static_cast<uint8_t>((x >> 16) & 0xffu);
    }
    return out;
}

std::vector<uint8_t> bytes_of(const std::string & s) {
    return std::vector<uint8_t>(s.begin(), s.end());
}

bool has_tmp_file(const std::string & dir) {
    std::vector<std::string> names = list_dir(dir);
    for (const std::string & n : names) {
        if (n.size() >= 4 && n.compare(n.size() - 4, 4, ".tmp") == 0) {
            return true;
        }
    }
    return false;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

void check_receipt_equal(TestRunner & r, const Receipt & a, const Receipt & b,
                         const std::string & tag) {
    CHECKM(a.state_digest == b.state_digest, tag + " state_digest");
    CHECKM(a.index_digest == b.index_digest, tag + " index_digest");
    CHECKM(a.journal_bytes == b.journal_bytes, tag + " journal_bytes");
    CHECKM(a.frame_count == b.frame_count, tag + " frame_count");
    CHECKM(a.live_blocks == b.live_blocks, tag + " live_blocks");
    CHECKM(a.live_bytes == b.live_bytes, tag + " live_bytes");
    CHECKM(a.last_seq == b.last_seq, tag + " last_seq");
    CHECKM(a.canonical_text == b.canonical_text, tag + " canonical_text");
    CHECKM(a.self_digest == b.self_digest, tag + " self_digest");
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_roundtrip_delete_compact_reopen(TestRunner & r) {
    TempDir dir;
    Config cfg = base_cfg(dir.path());
    OpenResult op = KVStore::open(cfg);
    std::unique_ptr<KVStore> store;
    REQUIRE_OPEN(store, op, r, "roundtrip open");
    CHECKM(op.recovery.index_reason == "NODATA:index-missing",
           "fresh store should report missing index");
    CHECKM(op.recovery.index_rebuilt, "fresh store should write initial index");
    CHECKM(op.recovery.tail_reason == "OK", "fresh tail OK");
    CHECK(path_exists(dir.file(kJournalFileName)));
    CHECK(path_exists(dir.file(kIndexFileName)));

    const Ownership a = owner_tag();
    const std::vector<uint8_t> p1 = make_payload(300, 1);
    const std::vector<uint8_t> p2 = make_payload(500, 2);
    const std::vector<uint8_t> p3 = make_payload(700, 3);
    const std::vector<uint8_t> p2b = make_payload(420, 44);

    PutResult rc = store->put(a, "k/c", ArtifactKind::Codec, p3);
    CHECKM(rc.status.ok(), rc.status.reason);
    CHECK(!rc.replaced);
    CHECK(rc.offset == 0);
    const uint64_t kc_lens = 3 + a.session.size() + a.owner.size() + a.rights.size();
    CHECK(rc.frame_bytes == kFrameHeaderBytes + kc_lens + p3.size());

    PutResult ra = store->put(a, "k/a", ArtifactKind::KvBlock, p1);
    CHECKM(ra.status.ok(), ra.status.reason);
    CHECK(ra.info.payload_bytes == p1.size());
    CHECK(ra.info.payload_crc32 == crc32_ieee(p1.data(), p1.size()));
    CHECK(ra.info.payload_sha256 == sha256(p1.data(), p1.size()));
    CHECK(ra.info.ownership == a);
    CHECK(ra.info.kind == ArtifactKind::KvBlock);

    PutResult rb = store->put(a, "k/b", ArtifactKind::Prefix, p2);
    CHECK(rb.status.ok());

    std::vector<EntryInfo> listed;
    Status ls = store->list(a, listed);
    CHECK(ls.ok());
    CHECK(listed.size() == 3);
    if (listed.size() == 3) {
        CHECK(listed[0].key == "k/a");
        CHECK(listed[1].key == "k/b");
        CHECK(listed[2].key == "k/c");
        CHECK(listed[1].kind == ArtifactKind::Prefix);
    }

    std::vector<uint8_t> got;
    EntryInfo gi;
    Status gs = store->get(a, "k/b", got, &gi);
    CHECK(gs.ok());
    CHECK(got == p2);
    CHECK(gi.refs == 1);
    CHECK(gi.kind == ArtifactKind::Prefix);
    CHECK(store->live_blocks() == 3);

    // Overwrite same key with same ownership.
    const uint64_t live_before_overwrite = store->live_bytes();
    const uint64_t journal_before_overwrite = store->journal_bytes();
    PutResult rbb = store->put(a, "k/b", ArtifactKind::Prefix, p2b);
    CHECK(rbb.status.ok());
    CHECK(rbb.replaced);
    CHECK(store->journal_bytes() > journal_before_overwrite);
    CHECK(store->live_bytes() < live_before_overwrite);
    got.clear();
    CHECK(store->get(a, "k/b", got).ok());
    CHECK(got == p2b);

    // Delete tombstone.
    uint64_t tomb_off = 0;
    Status ds = store->remove(a, "k/a", &tomb_off);
    CHECK(ds.ok());
    CHECK(tomb_off > 0);
    CHECK(store->journal_bytes() > 0);
    got.clear();
    Status gone = store->get(a, "k/a", got);
    CHECK(!gone.ok());
    CHECK(gone.code == Code::NotFound);
    CHECK(gone.reason == "NODATA:not-found");
    CHECK(reason_is_nodata(gone.reason));
    Status gone2 = store->remove(a, "k/a");
    CHECK(!gone2.ok() && gone2.reason == "NODATA:not-found");
    listed.clear();
    CHECK(store->list(a, listed).ok());
    CHECK(listed.size() == 2);

    const std::string state_before = store->state_digest();
    const uint64_t frames_before = store->frame_count();
    const uint64_t bytes_before = store->journal_bytes();
    CHECK(is_hex64(state_before));
    CHECK(store->frame_count() == 5);

    CompactResult cr = store->compact();
    CHECKM(cr.status.ok(), cr.status.reason);
    CHECK(cr.frames_before == frames_before);
    CHECK(cr.frames_after == 2);
    CHECK(cr.bytes_before == bytes_before);
    CHECK(cr.bytes_after < cr.bytes_before);
    CHECK(cr.live_blocks == 2);
    CHECK(cr.bytes_after == store->live_bytes());
    CHECK(cr.state_digest == state_before);
    CHECK(store->state_digest() == state_before);
    CHECK(cr.index_digest == store->index_digest());
    CHECK(is_hex64(cr.index_digest));

    Receipt before_close = store->receipt();
    CHECK(is_hex64(before_close.self_digest));
    CHECK(before_close.live_blocks == 2);
    CHECK(before_close.frame_count == 2);
    CHECK(before_close.last_seq == 2);
    CHECK(store->close().ok());
    CHECK(store->closed());
    store.reset();

    OpenResult op2 = KVStore::open(cfg);
    std::unique_ptr<KVStore> store2;
    REQUIRE_OPEN(store2, op2, r, "roundtrip reopen");
    CHECK(op2.recovery.tail_reason == "OK");
    CHECK(op2.recovery.index_reason == "OK");
    CHECK(!op2.recovery.torn_tail_discarded);
    CHECK(store2->state_digest() == state_before);
    Receipt after_reopen = store2->receipt();
    check_receipt_equal(r, before_close, after_reopen, "reopen receipt");

    got.clear();
    CHECK(store2->get(a, "k/b", got).ok());
    CHECK(got == p2b);
    got.clear();
    CHECK(store2->get(a, "k/c", got).ok());
    CHECK(got == p3);
    got.clear();
    Status g3 = store2->get(a, "k/a", got);
    CHECK(!g3.ok() && g3.reason == "NODATA:not-found");
    listed.clear();
    CHECK(store2->list(a, listed).ok());
    CHECK(listed.size() == 2);
    CHECK(store2->close().ok());
}

void test_frame_layout_checksums_and_tamper(TestRunner & r) {
    // Known primitives.
    {
        const std::vector<uint8_t> abc = bytes_of("abc");
        CHECK(crc32_ieee(bytes_of("123456789").data(), 9) == 0xCBF43926u);
        CHECK(digest_hex(sha256(abc.data(), abc.size())) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        CHECK(digest_hex(sha256_empty()) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(crc32_ieee(nullptr, 0) == 0u);
    }

    // Wire layout + checksum/SHA header fields.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "layout open");
        const Ownership a = owner_tag();
        const std::string key = "layout/key";
        const std::vector<uint8_t> payload = make_payload(257, 9);
        PutResult pr = store->put(a, key, ArtifactKind::Codec, payload);
        CHECK(pr.status.ok());
        CHECK(pr.offset == 0);
        CHECK(store->close().ok());
        store.reset();

        std::vector<uint8_t> j = slurp(dir.file(kJournalFileName));
        CHECK(j.size() == pr.frame_bytes);
        CHECK(j.size() >= kFrameHeaderBytes);
        CHECK(std::memcmp(j.data(), kJournalMagic, 8) == 0);
        CHECK(rd16(j, 8) == 1);
        CHECK(rd16(j, 10) == 1); // Put
        CHECK(rd16(j, 12) == static_cast<uint16_t>(ArtifactKind::Codec));
        CHECK(rd16(j, 14) == 0);
        CHECK(rd32(j, 16) == kFrameHeaderBytes);
        CHECK(rd64(j, 24) == 1);
        CHECK(rd64(j, 32) == payload.size());
        CHECK(rd32(j, 40) == key.size());
        CHECK(rd32(j, 44) == a.session.size());
        CHECK(rd32(j, 48) == a.owner.size());
        CHECK(rd32(j, 52) == a.rights.size());
        CHECK(static_cast<int32_t>(rd32(j, 56)) == 1);
        CHECK(rd32(j, 96) == crc32_ieee(payload.data(), payload.size()));
        Digest payload_sha{};
        std::memcpy(payload_sha.data(), j.data() + 64, 32);
        CHECK(digest_hex(payload_sha) == digest_hex(sha256(payload.data(), payload.size())));
        // Header CRC and record CRC are self-consistent.
        std::vector<uint8_t> copy = j;
        recompute_frame_crcs(copy, 0, copy.size());
        CHECK(rd32(copy, 20) == rd32(j, 20));
        CHECK(rd32(copy, 60) == rd32(j, 60));
    }

    // Payload bit flip -> checksum mismatch RED.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "tamper payload open");
        const Ownership a = owner_tag();
        const std::vector<uint8_t> payload = make_payload(400, 11);
        PutResult pr = store->put(a, "k1", ArtifactKind::KvBlock, payload);
        CHECK(pr.status.ok());
        CHECK(store->close().ok());
        store.reset();
        std::vector<uint8_t> j = slurp(dir.file(kJournalFileName));
        CHECK(j.size() == pr.frame_bytes);
        j[j.size() - 3] ^= 0x01u;
        CHECK(dump(dir.file(kJournalFileName), j));
        OpenResult bad = KVStore::open(cfg);
        CHECK(!bad.status.ok());
        CHECK(bad.store == nullptr);
        CHECK(bad.status.code == Code::CorruptFrame);
        CHECK(bad.status.reason == "RED:checksum-mismatch");
        CHECK(reason_is_red(bad.status.reason));
        CHECK(bad.recovery.corrupt_offset == 0);
        CHECK(bad.recovery.valid_prefix_bytes == 0);
        CHECK(bad.recovery.frames_replayed == 0);
        CHECK(bad.recovery.corruption_reason == "RED:checksum-mismatch");
    }

    // SHA field tamper with recomputed header/record CRCs -> SHA mismatch RED.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "tamper sha open");
        const Ownership a = owner_tag();
        const std::vector<uint8_t> payload = make_payload(200, 12);
        PutResult pr = store->put(a, "k1", ArtifactKind::Prefix, payload);
        CHECK(pr.status.ok());
        CHECK(store->close().ok());
        store.reset();
        std::vector<uint8_t> j = slurp(dir.file(kJournalFileName));
        CHECK(j.size() == pr.frame_bytes);
        j[64] ^= 0x80u;
        recompute_frame_crcs(j, 0, j.size());
        CHECK(dump(dir.file(kJournalFileName), j));
        OpenResult bad = KVStore::open(cfg);
        CHECK(!bad.status.ok());
        CHECK(bad.status.code == Code::CorruptFrame);
        CHECK(bad.status.reason == "RED:sha-mismatch");
        CHECK(bad.recovery.corruption_reason == "RED:sha-mismatch");
    }

    // Magic / version / header CRC corruption.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "tamper magic open");
        const Ownership a = owner_tag();
        CHECK(store->put(a, "k1", ArtifactKind::KvBlock, make_payload(64, 3)).status.ok());
        CHECK(store->close().ok());
        store.reset();
        const std::vector<uint8_t> clean = slurp(dir.file(kJournalFileName));
        const std::string jpath = dir.file(kJournalFileName);

        std::vector<uint8_t> j = clean;
        j[0] = 'X';
        CHECK(dump(jpath, j));
        OpenResult bad = KVStore::open(cfg);
        CHECK(!bad.status.ok() && bad.status.reason == "RED:bad-magic");

        j = clean;
        j[8] = 9;
        CHECK(dump(jpath, j));
        bad = KVStore::open(cfg);
        CHECK(!bad.status.ok() && bad.status.reason == "RED:unsupported-version");

        j = clean;
        j[100] ^= 0x01u; // reserved1 tamper without header CRC update
        CHECK(dump(jpath, j));
        bad = KVStore::open(cfg);
        CHECK(!bad.status.ok() &&
              (bad.status.reason == "RED:header-checksum-mismatch" ||
               bad.status.reason == "RED:invalid-frame"));

        j = clean;
        j[20] ^= 0x01u; // header CRC field flip
        CHECK(dump(jpath, j));
        bad = KVStore::open(cfg);
        CHECK(!bad.status.ok() && bad.status.reason == "RED:header-checksum-mismatch");
    }

    // Corruption after a valid prefix reports the valid prefix and fails closed.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "tamper prefix open");
        const Ownership a = owner_tag();
        PutResult p1 = store->put(a, "one", ArtifactKind::KvBlock, make_payload(111, 1));
        PutResult p2 = store->put(a, "two", ArtifactKind::Prefix, make_payload(222, 2));
        CHECK(p1.status.ok() && p2.status.ok());
        CHECK(store->close().ok());
        store.reset();
        std::vector<uint8_t> j = slurp(dir.file(kJournalFileName));
        CHECK(j.size() == p1.frame_bytes + p2.frame_bytes);
        j[p1.frame_bytes + p2.frame_bytes - 5] ^= 0x04u;
        CHECK(dump(dir.file(kJournalFileName), j));
        OpenResult bad = KVStore::open(cfg);
        CHECK(!bad.status.ok());
        CHECK(bad.status.code == Code::CorruptFrame);
        CHECK(bad.status.reason == "RED:checksum-mismatch");
        CHECK(bad.recovery.frames_replayed == 1);
        CHECK(bad.recovery.valid_prefix_bytes == p1.frame_bytes);
        CHECK(bad.recovery.corrupt_offset == p1.frame_bytes);
        CHECK(bad.recovery.corruption_reason == "RED:checksum-mismatch");
    }
}

void test_torn_truncation_recovery_and_index(TestRunner & r) {
    // Truncated second frame: keep valid prefix, discard torn tail NODATA.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "trunc open");
        const Ownership a = owner_tag();
        PutResult p1 = store->put(a, "first", ArtifactKind::KvBlock, make_payload(180, 5));
        PutResult p2 = store->put(a, "second", ArtifactKind::Codec, make_payload(240, 6));
        CHECK(p1.status.ok() && p2.status.ok());
        const std::string jpath = dir.file(kJournalFileName);
        CHECK(store->close().ok());
        store.reset();

        const std::vector<uint8_t> full = slurp(jpath);
        CHECK(full.size() == p1.frame_bytes + p2.frame_bytes);
        const uint64_t cut = p1.frame_bytes + 60; // middle of second frame header
        CHECK(::truncate(jpath.c_str(), static_cast<off_t>(cut)) == 0);
        CHECK(slurp(jpath).size() == cut);

        // Without repair, open fails typed NODATA:torn-tail and does not mutate.
        OpenOptions no_repair;
        no_repair.repair_torn_tail = false;
        OpenResult fail = KVStore::open(cfg, no_repair);
        CHECK(!fail.status.ok());
        CHECK(fail.status.code == Code::TornTail);
        CHECK(fail.status.reason == "NODATA:torn-tail");
        CHECK(reason_is_nodata(fail.status.reason));
        CHECK(fail.recovery.torn_tail_discarded);
        CHECK(fail.recovery.torn_tail_bytes == 60);
        CHECK(fail.recovery.valid_prefix_bytes == p1.frame_bytes);
        CHECK(slurp(jpath).size() == cut);

        // Default repair keeps valid prefix, truncates tail, reports NODATA tail and
        // rebuilds the stale index (which still described two entries).
        OpenResult rep = KVStore::open(cfg);
        std::unique_ptr<KVStore> repaired;
        REQUIRE_OPEN(repaired, rep, r, "trunc repair open");
        CHECK(rep.recovery.torn_tail_discarded);
        CHECK(rep.recovery.torn_tail_bytes == 60);
        CHECK(rep.recovery.valid_prefix_bytes == p1.frame_bytes);
        CHECK(rep.recovery.frames_replayed == 1);
        CHECK(rep.recovery.tail_reason == "NODATA:torn-tail");
        CHECK(rep.recovery.index_rebuilt);
        CHECK(rep.recovery.index_reason == "RED:index-mismatch" ||
              rep.recovery.index_reason == "RED:index-corrupt");
        CHECK(slurp(jpath).size() == p1.frame_bytes);

        std::vector<uint8_t> got;
        CHECK(repaired->get(a, "first", got).ok());
        CHECK(got == make_payload(180, 5));
        got.clear();
        Status miss = repaired->get(a, "second", got);
        CHECK(!miss.ok() && miss.reason == "NODATA:not-found");
        CHECK(repaired->close().ok());
        repaired.reset();

        OpenResult clean = KVStore::open(cfg);
        std::unique_ptr<KVStore> store2;
        REQUIRE_OPEN(store2, clean, r, "trunc reopen clean");
        CHECK(!clean.recovery.torn_tail_discarded);
        CHECK(clean.recovery.tail_reason == "OK");
        CHECK(clean.recovery.index_reason == "OK");
        CHECK(store2->live_blocks() == 1);
        CHECK(store2->close().ok());
    }

    // Garbage trailing tail shorter than a frame header is torn, not corruption.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "garbage tail open");
        const Ownership a = owner_tag("sessA", "tenantA", "public");
        PutResult p1 = store->put(a, "ok", ArtifactKind::Artifact, make_payload(77, 7));
        CHECK(p1.status.ok());
        const std::string jpath = dir.file(kJournalFileName);
        CHECK(store->close().ok());
        store.reset();
        const std::vector<uint8_t> tail(37, 0xA5u);
        CHECK(append_raw(jpath, tail));
        OpenResult rep = KVStore::open(cfg);
        std::unique_ptr<KVStore> repaired;
        REQUIRE_OPEN(repaired, rep, r, "garbage tail repair");
        CHECK(rep.recovery.torn_tail_discarded);
        CHECK(rep.recovery.torn_tail_bytes == 37);
        CHECK(rep.recovery.valid_prefix_bytes == p1.frame_bytes);
        CHECK(rep.recovery.tail_reason == "NODATA:torn-tail");
        CHECK(slurp(jpath).size() == p1.frame_bytes);
        std::vector<uint8_t> got;
        CHECK(repaired->get(a, "ok", got).ok());
        CHECK(got == make_payload(77, 7));
        CHECK(repaired->close().ok());
    }

    // Index corrupt / missing handling, strict mode and explicit rebuild.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "index open");
        const Ownership a = owner_tag();
        PutResult p1 = store->put(a, "ix/1", ArtifactKind::KvBlock, make_payload(90, 8));
        PutResult p2 = store->put(a, "ix/2", ArtifactKind::Prefix, make_payload(95, 9));
        CHECK(p1.status.ok() && p2.status.ok());
        const std::string ipath = dir.file(kIndexFileName);
        const std::string jpath = dir.file(kJournalFileName);
        const std::string state_expected = store->state_digest();
        const uint64_t frames_expected = store->frame_count();
        CHECK(store->close().ok());
        store.reset();

        // Corrupt index body byte -> default auto-rebuild with typed RED diagnostic.
        std::vector<uint8_t> idx = slurp(ipath);
        CHECK(idx.size() > kIndexHeaderBytes);
        idx[kIndexHeaderBytes + 3] ^= 0x01u;
        CHECK(dump(ipath, idx));
        OpenOptions strict;
        strict.strict_index = true;
        OpenResult strict_fail = KVStore::open(cfg, strict);
        CHECK(!strict_fail.status.ok());
        CHECK(strict_fail.status.code == Code::IndexCorrupt);
        CHECK(strict_fail.status.reason == "RED:index-corrupt");
        CHECK(strict_fail.recovery.index_reason == "RED:index-corrupt");

        OpenResult repaired = KVStore::open(cfg);
        std::unique_ptr<KVStore> store2;
        REQUIRE_OPEN(store2, repaired, r, "index repaired open");
        CHECK(repaired.recovery.index_rebuilt);
        CHECK(repaired.recovery.index_reason == "RED:index-corrupt");
        CHECK(store2->state_digest() == state_expected);
        CHECK(store2->frame_count() == frames_expected);
        std::vector<uint8_t> got;
        CHECK(store2->get(a, "ix/2", got).ok());
        CHECK(got == make_payload(95, 9));

        // Explicit rebuild_index while open after deleting the index file.
        CHECK(::unlink(ipath.c_str()) == 0);
        CHECK(!path_exists(ipath));
        RebuildResult rr = store2->rebuild_index();
        CHECKM(rr.status.ok(), rr.status.reason);
        CHECK(rr.frames_replayed == frames_expected);
        CHECK(rr.live_blocks == 2);
        CHECK(rr.journal_bytes == store2->journal_bytes());
        CHECK(rr.state_digest == state_expected);
        CHECK(path_exists(ipath));
        CHECK(store2->flush_index().ok());
        CHECK(!store2->index_dirty());

        // Missing index: default NODATA:index-missing; strict fails NotFound.
        CHECK(store2->close().ok());
        store2.reset();
        CHECK(::unlink(ipath.c_str()) == 0);
        OpenResult missing_strict = KVStore::open(cfg, strict);
        CHECK(!missing_strict.status.ok());
        CHECK(missing_strict.status.code == Code::NotFound);
        CHECK(missing_strict.status.reason == "NODATA:index-missing");
        CHECK(reason_is_nodata(missing_strict.status.reason));
        OpenResult rebuilt = KVStore::open(cfg);
        std::unique_ptr<KVStore> store3;
        REQUIRE_OPEN(store3, rebuilt, r, "index missing rebuilt");
        CHECK(rebuilt.recovery.index_rebuilt);
        CHECK(rebuilt.recovery.index_reason == "NODATA:index-missing");
        CHECK(store3->state_digest() == state_expected);
        CHECK(path_exists(ipath));
        CHECK(store3->close().ok());
        (void)jpath;
    }
}

// Fault-injecting seam wrapper used to prove atomic writes and torn rollback.
class FaultIo : public PosixFileIo {
public:
    bool fail_atomic = false;
    bool fail_append = false;
    bool partial_append = false;
    bool fail_truncate = false;
    int atomic_calls = 0;
    int append_calls = 0;
    int truncate_calls = 0;
    int last_atomic_len = -1;

    bool append_file(const std::string & path, const uint8_t * data, size_t len,
                     SyncMode sync, std::string & err) override {
        ++append_calls;
        if (fail_append) {
            err = "injected-append-fail";
            return false;
        }
        if (partial_append) {
            const size_t half = len / 2;
            std::string ignored;
            if (half > 0) {
                (void)PosixFileIo::append_file(path, data, half, SyncMode::None, ignored);
            }
            err = "injected-partial-append";
            return false;
        }
        return PosixFileIo::append_file(path, data, len, sync, err);
    }

    bool write_file_atomic(const std::string & path, const uint8_t * data, size_t len,
                           std::string & err) override {
        ++atomic_calls;
        last_atomic_len = static_cast<int>(len);
        if (fail_atomic) {
            err = "injected-atomic-fail";
            return false;
        }
        return PosixFileIo::write_file_atomic(path, data, len, err);
    }

    bool truncate_file(const std::string & path, uint64_t size, std::string & err) override {
        ++truncate_calls;
        if (fail_truncate) {
            err = "injected-truncate-fail";
            return false;
        }
        return PosixFileIo::truncate_file(path, size, err);
    }
};

void test_atomic_seam_fault_injection(TestRunner & r) {
    TempDir dir;
    Config cfg = base_cfg(dir.path());
    FaultIo io;
    OpenResult op = KVStore::open(cfg, OpenOptions(), &io);
    std::unique_ptr<KVStore> store;
    REQUIRE_OPEN(store, op, r, "fault open");
    CHECK(io.atomic_calls >= 1); // initial index written through atomic seam
    CHECK(!has_tmp_file(dir.path()));

    const Ownership a = owner_tag();
    // Failed append before any bytes: typed RED:io-error, state unchanged.
    io.fail_append = true;
    PutResult fail_put = store->put(a, "k/fail", ArtifactKind::KvBlock, make_payload(50, 1));
    CHECK(!fail_put.status.ok());
    CHECK(fail_put.status.code == Code::IoError);
    CHECK(fail_put.status.reason == "RED:io-error");
    CHECK(store->live_blocks() == 0);
    std::vector<uint8_t> got;
    CHECK(store->get(a, "k/fail", got).reason == "NODATA:not-found");
    io.fail_append = false;

    // Partial append then rollback via truncate: no torn bytes committed.
    io.partial_append = true;
    PutResult partial = store->put(a, "k/partial", ArtifactKind::Prefix, make_payload(120, 2));
    CHECK(!partial.status.ok());
    CHECK(partial.status.code == Code::IoError);
    CHECK(io.truncate_calls >= 1);
    CHECK(store->live_blocks() == 0);
    CHECK(slurp(dir.file(kJournalFileName)).empty());
    io.partial_append = false;

    // Normal operation uses append + index atomic seam.
    const int atomics_before = io.atomic_calls;
    PutResult ok1 = store->put(a, "k/one", ArtifactKind::KvBlock, make_payload(160, 3));
    CHECK(ok1.status.ok());
    CHECK(io.atomic_calls > atomics_before);
    PutResult ok2 = store->put(a, "k/two", ArtifactKind::Codec, make_payload(180, 4));
    CHECK(ok2.status.ok());
    CHECK(store->remove(a, "k/one").ok());
    const std::vector<uint8_t> journal_before = slurp(dir.file(kJournalFileName));
    const std::string state_before = store->state_digest();
    const uint64_t bytes_before = store->journal_bytes();

    // Atomic compaction failure leaves the original journal intact.
    io.fail_atomic = true;
    CompactResult fail_compact = store->compact();
    CHECK(!fail_compact.status.ok());
    CHECK(fail_compact.status.code == Code::IoError);
    CHECK(fail_compact.status.reason == "RED:io-error");
    CHECK(slurp(dir.file(kJournalFileName)) == journal_before);
    CHECK(store->state_digest() == state_before);
    CHECK(store->journal_bytes() == bytes_before);
    got.clear();
    CHECK(store->get(a, "k/two", got).ok());
    CHECK(got == make_payload(180, 4));
    io.fail_atomic = false;

    CompactResult compact = store->compact();
    CHECKM(compact.status.ok(), compact.status.reason);
    CHECK(compact.frames_after == 1);
    CHECK(compact.bytes_after < compact.bytes_before);
    CHECK(store->state_digest() == state_before);
    CHECK(!has_tmp_file(dir.path()));

    // Partial append with rollback failure poisons the live store; reopening
    // recovers the valid prefix and discards the torn frame.
    io.partial_append = true;
    io.fail_truncate = true;
    PutResult torn = store->put(a, "k/torn", ArtifactKind::Artifact, make_payload(150, 5));
    CHECK(!torn.status.ok());
    CHECK(torn.status.code == Code::IoError);
    CHECK(store->poisoned());
    Status poisoned_get = store->get(a, "k/two", got);
    CHECK(!poisoned_get.ok() && poisoned_get.reason == "RED:poisoned");
    CHECK(slurp(dir.file(kJournalFileName)).size() > compact.bytes_after);
    io.partial_append = false;
    io.fail_truncate = false;
    store.reset(); // destructor skips flush when poisoned

    FaultIo io2;
    OpenResult rec = KVStore::open(cfg, OpenOptions(), &io2);
    std::unique_ptr<KVStore> recovered;
    REQUIRE_OPEN(recovered, rec, r, "fault reopen recovery");
    CHECK(rec.recovery.torn_tail_discarded);
    CHECK(rec.recovery.tail_reason == "NODATA:torn-tail");
    CHECK(rec.recovery.valid_prefix_bytes == compact.bytes_after);
    CHECK(recovered->state_digest() == state_before);
    got.clear();
    CHECK(recovered->get(a, "k/two", got).ok());
    CHECK(got == make_payload(180, 4));
    CHECK(recovered->live_blocks() == 1);
    CHECK(recovered->close().ok());
}

void test_refcounts_quotas_limits(TestRunner & r) {
    // Refcounts and persistence across reopen/compaction.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        cfg.max_retained_refs = 3;
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "ref open");
        const Ownership a = owner_tag();
        PutResult pr = store->put(a, "ref/key", ArtifactKind::KvBlock, make_payload(64, 21));
        CHECK(pr.status.ok());
        CHECK(pr.info.refs == 1);
        RefResult r1 = store->retain(a, "ref/key", 1);
        CHECK(r1.status.ok() && r1.refs == 2);
        RefResult r2 = store->retain(a, "ref/key", 1);
        CHECK(r2.status.ok() && r2.refs == 3);
        RefResult over = store->retain(a, "ref/key", 1);
        CHECK(!over.status.ok());
        CHECK(over.status.reason == "RED:ref-limit");
        CHECK(over.refs == 0 || over.refs == 3);
        RefResult rel = store->release(a, "ref/key", 1);
        CHECK(rel.status.ok() && rel.refs == 2);
        RefResult under = store->release(a, "ref/key", 3);
        CHECK(!under.status.ok());
        CHECK(under.status.code == Code::RefUnderflow);
        CHECK(under.status.reason == "RED:ref-underflow");
        CHECK(under.refs == 2);
        RefResult zero = store->release(a, "ref/key", 0);
        CHECK(!zero.status.ok() && zero.status.reason == "RED:invalid-argument");
        RefResult tozero = store->release(a, "ref/key", 2);
        CHECK(tozero.status.ok() && tozero.refs == 0);
        EntryInfo ei;
        CHECK(store->info(a, "ref/key", ei).ok() && ei.refs == 0);
        std::vector<uint8_t> got;
        CHECK(store->get(a, "ref/key", got).ok()); // refs 0 still readable
        CHECK(store->close().ok());
        store.reset();

        OpenResult op2 = KVStore::open(cfg);
        std::unique_ptr<KVStore> store2;
        REQUIRE_OPEN(store2, op2, r, "ref reopen");
        CHECK(store2->info(a, "ref/key", ei).ok() && ei.refs == 0);
        RefResult again = store2->retain(a, "ref/key", 3);
        CHECK(again.status.ok() && again.refs == 3);
        CompactResult cr = store2->compact();
        CHECK(cr.status.ok());
        CHECK(store2->info(a, "ref/key", ei).ok() && ei.refs == 3);
        CHECK(store2->close().ok());
        store2.reset();

        OpenResult op3 = KVStore::open(cfg);
        std::unique_ptr<KVStore> store3;
        REQUIRE_OPEN(store3, op3, r, "ref compact reopen");
        CHECK(store3->info(a, "ref/key", ei).ok() && ei.refs == 3);
        CHECK(store3->live_blocks() == 1);
        CHECK(store3->frame_count() == 1);
        CHECK(store3->close().ok());
    }

    // Global quota, max blocks, session quota and payload cap.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        cfg.max_file_bytes = 8192;
        cfg.max_payload_bytes = 1024;
        cfg.quota_bytes = 1200;
        cfg.session_quota_bytes = 0;
        cfg.max_blocks = 2;
        cfg.max_key_bytes = 64;
        cfg.max_tag_bytes = 32;
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "quota open");
        const Ownership a = owner_tag("s1", "tenantA", "internal");
        PutResult pa = store->put(a, "a", ArtifactKind::KvBlock, make_payload(400, 1));
        CHECK(pa.status.ok());
        CHECK(pa.frame_bytes == kFrameHeaderBytes + 1 + 17 + 400);
        PutResult pb = store->put(a, "b", ArtifactKind::KvBlock, make_payload(400, 2));
        CHECK(pb.status.ok());
        CHECK(store->live_blocks() == 2);
        PutResult block_lim = store->put(a, "c", ArtifactKind::KvBlock, make_payload(10, 3));
        CHECK(!block_lim.status.ok());
        CHECK(block_lim.status.reason == "RED:max-blocks-exceeded");
        PutResult over_q = store->put(a, "a", ArtifactKind::KvBlock, make_payload(800, 4));
        CHECK(!over_q.status.ok());
        CHECK(over_q.status.code == Code::QuotaExceeded);
        CHECK(over_q.status.reason == "RED:quota-exceeded");
        // Delete frees active quota and block count.
        CHECK(store->remove(a, "a").ok());
        CHECK(store->live_blocks() == 1);
        PutResult pc = store->put(a, "c", ArtifactKind::KvBlock, make_payload(300, 5));
        CHECK(pc.status.ok());
        CHECK(store->live_blocks() == 2);
        CHECK(store->session_live_bytes("s1") == store->live_bytes());
        PutResult big = store->put(a, "d", ArtifactKind::KvBlock, make_payload(1025, 6));
        CHECK(!big.status.ok());
        CHECK(big.status.reason == "RED:payload-too-large");
        CHECK(store->close().ok());
    }

    // Per-session quota isolation.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        cfg.max_payload_bytes = 1024;
        cfg.quota_bytes = 4096;
        cfg.session_quota_bytes = 760;
        cfg.max_blocks = 16;
        cfg.max_key_bytes = 64;
        cfg.max_tag_bytes = 32;
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "session quota open");
        const Ownership s1 = owner_tag("s1", "tenantA", "internal");
        const Ownership s2 = owner_tag("s2", "tenantA", "internal");
        CHECK(store->put(s1, "s1/a", ArtifactKind::KvBlock, make_payload(400, 1)).status.ok());
        CHECK(store->put(s2, "s2/a", ArtifactKind::KvBlock, make_payload(400, 2)).status.ok());
        CHECK(store->live_blocks() == 2);
        // Session s1 frame for 200 bytes exceeds its own 700-byte quota.
        PutResult over = store->put(s1, "s1/b", ArtifactKind::KvBlock, make_payload(200, 3));
        CHECK(!over.status.ok());
        CHECK(over.status.code == Code::QuotaExceeded);
        CHECK(over.status.reason == "RED:session-quota-exceeded");
        CHECK(store->put(s2, "s2/b", ArtifactKind::KvBlock, make_payload(40, 4)).status.ok());
        CHECK(store->session_live_bytes("s1") > 0 && store->session_live_bytes("s2") > 0);
        CHECK(store->close().ok());
    }

    // Physical journal max-file cap; compact reclaims tombstones.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        cfg.max_file_bytes = 2200;
        cfg.max_payload_bytes = 512;
        cfg.quota_bytes = 4096;
        cfg.max_blocks = 8;
        cfg.max_key_bytes = 32;
        cfg.max_tag_bytes = 32;
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "file limit open");
        const Ownership a = owner_tag("s", "t", "public"); // shorter tags
        PutResult pa = store->put(a, "a", ArtifactKind::KvBlock, make_payload(400, 1));
        CHECK(pa.status.ok());
        PutResult pb = store->put(a, "b", ArtifactKind::KvBlock, make_payload(400, 2));
        CHECK(pb.status.ok());
        CHECK(store->journal_bytes() < cfg.max_file_bytes);
        CHECK(store->remove(a, "a").ok());
        CHECK(store->remove(a, "b").ok());
        const uint64_t after_tombs = store->journal_bytes();
        CHECK(after_tombs > 1200 && after_tombs <= cfg.max_file_bytes);
        // Physical file now has room for one more frame, not two.
        PutResult fit = store->put(a, "c", ArtifactKind::KvBlock, make_payload(400, 3));
        CHECK(fit.status.ok());
        PutResult nofit = store->put(a, "d", ArtifactKind::KvBlock, make_payload(400, 4));
        CHECK(!nofit.status.ok());
        CHECK(nofit.status.code == Code::LimitExceeded);
        CHECK(nofit.status.reason == "RED:file-size-limit");
        // Delete c then compact reclaims tombstone frames and physical space.
        CHECK(store->remove(a, "c").ok());
        CompactResult cr = store->compact();
        CHECK(cr.status.ok());
        CHECK(cr.bytes_after == 0);
        CHECK(cr.frames_after == 0);
        CHECK(store->journal_bytes() == 0);
        CHECK(store->put(a, "d", ArtifactKind::KvBlock, make_payload(400, 4)).status.ok());
        CHECK(store->close().ok());
    }
}

void test_ownership_isolation_and_secrets(TestRunner & r) {
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "ownership open");
        const Ownership a = owner_tag("sessA", "tenantA", "internal");
        const Ownership other_sess = owner_tag("sessB", "tenantA", "internal");
        const Ownership other_owner = owner_tag("sessA", "tenantB", "internal");
        const Ownership other_rights = owner_tag("sessA", "tenantA", "public");
        const Ownership bad_rights = owner_tag("sessA", "tenantA", "UnknownQuarantine");
        const Ownership empty_sess = owner_tag("", "tenantA", "internal");
        const Ownership unicode_rights = owner_tag("sessA", "tenantA", "unknown");
        const std::vector<uint8_t> payload = make_payload(128, 31);
        PutResult pr = store->put(a, "owned/key", ArtifactKind::KvBlock, payload);
        CHECK(pr.status.ok());

        std::vector<uint8_t> got;
        CHECK(store->get(a, "owned/key", got).ok());
        CHECK(got == payload);

        Status s1 = store->get(other_sess, "owned/key", got);
        CHECK(!s1.ok() && s1.code == Code::AccessDenied && s1.reason == "RED:cross-session");
        Status s2 = store->get(other_owner, "owned/key", got);
        CHECK(!s2.ok() && s2.code == Code::AccessDenied && s2.reason == "RED:cross-owner");
        Status s3 = store->get(other_rights, "owned/key", got);
        CHECK(!s3.ok() && s3.code == Code::AccessDenied && s3.reason == "RED:rights-denied");
        CHECK(reason_is_red(s3.reason));

        EntryInfo ei;
        CHECK(store->info(other_sess, "owned/key", ei).reason == "RED:cross-session");
        std::vector<EntryInfo> listed;
        CHECK(store->list(other_sess, listed).ok() && listed.empty());
        CHECK(store->list(a, listed).ok() && listed.size() == 1);
        CHECK(store->retain(other_sess, "owned/key").status.reason == "RED:cross-session");
        CHECK(store->release(other_rights, "owned/key").status.reason == "RED:rights-denied");
        CHECK(store->remove(other_owner, "owned/key").reason == "RED:cross-owner");
        CHECK(store->live_blocks() == 1);

        // A different owner cannot overwrite someone else's key.
        PutResult hijack = store->put(other_sess, "owned/key", ArtifactKind::KvBlock,
                                      make_payload(64, 32));
        CHECK(!hijack.status.ok());
        CHECK(hijack.status.reason == "RED:cross-session");
        got.clear();
        CHECK(store->get(a, "owned/key", got).ok() && got == payload);

        // Default-deny rights validation.
        Status rbad = store->put(bad_rights, "k2", ArtifactKind::KvBlock, make_payload(8, 1)).status;
        CHECK(!rbad.ok() && rbad.code == Code::AccessDenied &&
              rbad.reason == "RED:rights-denied");
        Status runk = store->put(unicode_rights, "k2", ArtifactKind::KvBlock, make_payload(8, 1)).status;
        CHECK(!runk.ok() && runk.reason == "RED:rights-denied");
        Status rempty = store->put(empty_sess, "k2", ArtifactKind::KvBlock, make_payload(8, 1)).status;
        CHECK(!rempty.ok() && rempty.reason == "RED:invalid-ownership");
        Status kbad = store->put(a, "bad key", ArtifactKind::KvBlock, make_payload(8, 1)).status;
        CHECK(!kbad.ok() && kbad.reason == "RED:invalid-key");
        Status kindbad = store->put(a, "k2", static_cast<ArtifactKind>(0),
                                    make_payload(8, 1)).status;
        CHECK(!kindbad.ok() && kindbad.reason == "RED:invalid-kind");

        // Secrets rejection: synthetic patterns only, never real credentials.
        const uint64_t bytes_before = store->journal_bytes();
        const std::string state_before = store->state_digest();
        std::vector<std::string> synthetic;
        synthetic.push_back(std::string("-----BEGIN ") + "PRIVATE KEY-----");
        synthetic.push_back(std::string("AKIA") + "SYNTHETICFAKEKEY");
        synthetic.push_back(std::string("ghp_") + "1234567890abcdefghij");
        synthetic.push_back(std::string("sk-") + "1234567890abcdefghij");
        synthetic.push_back(std::string("Authorization: Bearer ") + "1234567890abcdefghij");
        synthetic.push_back(std::string("password=") + "syntheticvalue123");
        for (size_t i = 0; i < synthetic.size(); ++i) {
            PutResult sec = store->put(a, "secret/" + std::to_string(i), ArtifactKind::Artifact,
                                       bytes_of(synthetic[i]));
            CHECKM(!sec.status.ok(), "synthetic secret should be rejected");
            CHECK(sec.status.code == Code::SecretDetected);
            CHECK(sec.status.reason.compare(0, 20, "RED:secret-detected:") == 0);
        }
        // Secret-like key is also rejected.
        PutResult key_sec = store->put(a, std::string("sk-") + "1234567890abcdefghij",
                                       ArtifactKind::Artifact, make_payload(8, 1));
        CHECK(!key_sec.status.ok() && key_sec.status.reason.compare(0, 20, "RED:secret-detected:") == 0);
        CHECK(store->journal_bytes() == bytes_before);
        CHECK(store->state_digest() == state_before);
        CHECK(store->live_blocks() == 1);
        // Innocuous text/binary still accepted.
        PutResult benign = store->put(a, "benign", ArtifactKind::Artifact,
                                      bytes_of("task-manager skeleton-key normal text"));
        CHECK(benign.status.ok());
        CHECK(store->close().ok());
    }

    // reject_secrets=false opt-out is explicit.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        cfg.reject_secrets = false;
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "secrets opt-out open");
        const Ownership a = owner_tag();
        const std::string s = std::string("AKIA") + "SYNTHETICFAKEKEY";
        PutResult pr = store->put(a, "opaque", ArtifactKind::Codec, bytes_of(s));
        CHECK(pr.status.ok());
        std::vector<uint8_t> got;
        CHECK(store->get(a, "opaque", got).ok() && got == bytes_of(s));
        CHECK(store->close().ok());
    }
}

void test_determinism_digests_and_receipts(TestRunner & r) {
    TempDir d1;
    TempDir d2;
    Config c1 = base_cfg(d1.path());
    Config c2 = base_cfg(d2.path());
    OpenResult o1 = KVStore::open(c1);
    OpenResult o2 = KVStore::open(c2);
    std::unique_ptr<KVStore> s1;
    std::unique_ptr<KVStore> s2;
    REQUIRE_OPEN(s1, o1, r, "det open 1");
    REQUIRE_OPEN(s2, o2, r, "det open 2");
    const Ownership a = owner_tag();
    const std::vector<uint8_t> p1 = make_payload(111, 1);
    const std::vector<uint8_t> p2 = make_payload(222, 2);
    const std::vector<uint8_t> p3 = make_payload(333, 3);

    struct Op {
        int kind; // 0 put, 1 retain, 2 remove, 3 release
        const char * key;
        std::vector<uint8_t> payload;
        ArtifactKind ak;
        uint32_t delta;
    };
    const std::vector<Op> ops = {
        {0, "k/b", p2, ArtifactKind::Prefix, 0},
        {0, "k/a", p1, ArtifactKind::KvBlock, 0},
        {1, "k/a", std::vector<uint8_t>(), ArtifactKind::Artifact, 2},
        {0, "k/c", p3, ArtifactKind::Codec, 0},
        {0, "k/b", p3, ArtifactKind::Prefix, 0},
        {3, "k/a", std::vector<uint8_t>(), ArtifactKind::Artifact, 1},
        {2, "k/c", std::vector<uint8_t>(), ArtifactKind::Artifact, 0},
    };
    for (const Op & op : ops) {
        if (op.kind == 0) {
            PutResult x1 = s1->put(a, op.key, op.ak, op.payload);
            PutResult x2 = s2->put(a, op.key, op.ak, op.payload);
            CHECK(x1.status.ok() && x2.status.ok());
        } else if (op.kind == 1) {
            RefResult x1 = s1->retain(a, op.key, op.delta);
            RefResult x2 = s2->retain(a, op.key, op.delta);
            CHECK(x1.status.ok() && x2.status.ok() && x1.refs == x2.refs);
        } else if (op.kind == 2) {
            Status x1 = s1->remove(a, op.key);
            Status x2 = s2->remove(a, op.key);
            CHECK(x1.ok() && x2.ok());
        } else {
            RefResult x1 = s1->release(a, op.key, op.delta);
            RefResult x2 = s2->release(a, op.key, op.delta);
            CHECK(x1.status.ok() && x2.status.ok() && x1.refs == x2.refs);
        }
        check_receipt_equal(r, s1->receipt(), s2->receipt(), "det step");
    }
    Receipt pre_compact1 = s1->receipt();
    Receipt pre_compact2 = s2->receipt();
    check_receipt_equal(r, pre_compact1, pre_compact2, "det precompact");
    CHECK(is_hex64(pre_compact1.state_digest));
    CHECK(is_hex64(pre_compact1.index_digest));
    CHECK(is_hex64(pre_compact1.self_digest));
    std::vector<EntryInfo> l1;
    std::vector<EntryInfo> l2;
    CHECK(s1->list(a, l1).ok() && s2->list(a, l2).ok());
    CHECK(l1.size() == 2 && l1.size() == l2.size());
    if (l1.size() == 2 && l2.size() == 2) {
        CHECK(l1[0].key == l2[0].key && l1[1].key == l2[1].key);
        CHECK(l1[0].refs == 2 && l2[0].refs == 2);
    }

    // Compacted state converges to identical receipt across independent stores.
    CompactResult cr1 = s1->compact();
    CompactResult cr2 = s2->compact();
    CHECK(cr1.status.ok() && cr2.status.ok());
    CHECK(cr1.state_digest == cr2.state_digest);
    CHECK(cr1.index_digest == cr2.index_digest);
    CHECK(cr1.state_digest == pre_compact1.state_digest);
    Receipt post1 = s1->receipt();
    Receipt post2 = s2->receipt();
    check_receipt_equal(r, post1, post2, "det postcompact");
    CHECK(s1->close().ok() && s2->close().ok());
    s1.reset();
    s2.reset();

    // Reopen retains deterministic receipt.
    OpenResult ro = KVStore::open(c1);
    std::unique_ptr<KVStore> rs;
    REQUIRE_OPEN(rs, ro, r, "det reopen");
    check_receipt_equal(r, post1, rs->receipt(), "det reopen receipt");
    CHECK(rs->close().ok());
    rs.reset();

    // Insertion order independence of logical state digest; index differs until
    // compaction normalises order.
    TempDir da;
    TempDir db;
    Config ca = base_cfg(da.path());
    Config cb = base_cfg(db.path());
    OpenResult oa = KVStore::open(ca);
    OpenResult ob = KVStore::open(cb);
    std::unique_ptr<KVStore> sa;
    std::unique_ptr<KVStore> sb;
    REQUIRE_OPEN(sa, oa, r, "order open a");
    REQUIRE_OPEN(sb, ob, r, "order open b");
    CHECK(sa->put(a, "k/a", ArtifactKind::KvBlock, p1).status.ok());
    CHECK(sa->put(a, "k/b", ArtifactKind::KvBlock, p2).status.ok());
    CHECK(sb->put(a, "k/b", ArtifactKind::KvBlock, p2).status.ok());
    CHECK(sb->put(a, "k/a", ArtifactKind::KvBlock, p1).status.ok());
    CHECK(sa->state_digest() == sb->state_digest());
    CHECK(sa->index_digest() != sb->index_digest());
    CHECK(sa->receipt().self_digest != sb->receipt().self_digest);
    CHECK(sa->compact().status.ok() && sb->compact().status.ok());
    CHECK(sa->state_digest() == sb->state_digest());
    CHECK(sa->index_digest() == sb->index_digest());
    check_receipt_equal(r, sa->receipt(), sb->receipt(), "order compact convergence");
    CHECK(sa->close().ok() && sb->close().ok());
}

void test_bounded_io_config_and_scratch(TestRunner & r) {
    // Invalid configurations fail closed.
    {
        TempDir dir;
        Config c = base_cfg(dir.path());
        c.root_dir.clear();
        CHECK(KVStore::open(c).status.reason == "RED:invalid-config");
        Config c2 = base_cfg(dir.path());
        c2.quota_bytes = 0;
        CHECK(KVStore::open(c2).status.reason == "RED:invalid-config");
        Config c3 = base_cfg(dir.path());
        c3.max_blocks = 0;
        CHECK(KVStore::open(c3).status.reason == "RED:invalid-config");
        Config c4 = base_cfg(dir.path());
        c4.max_file_bytes = (1ull << 31);
        CHECK(KVStore::open(c4).status.reason == "RED:invalid-config");
        Config c5 = base_cfg(dir.path());
        c5.max_file_bytes = 256;
        c5.max_payload_bytes = 512;
        CHECK(KVStore::open(c5).status.reason == "RED:invalid-config");
        Config c6 = base_cfg(dir.path());
        c6.max_key_bytes = static_cast<uint32_t>(cyber_llama::kv_cache_store::kMaxKeyBytesHard + 1);
        CHECK(KVStore::open(c6).status.reason == "RED:invalid-config");
    }

    // PosixFileIo bounded read/range/atomic temp cleanup.
    {
        TempDir dir;
        PosixFileIo io;
        const std::string p = dir.file("atomic.bin");
        std::vector<uint8_t> data(100);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>(i);
        }
        std::string err;
        CHECK(io.write_file_atomic(p, data.data(), data.size(), err));
        CHECK(!path_exists(p + ".tmp"));
        std::vector<uint8_t> out;
        CHECK(io.read_file(p, 100, out, err) && out == data);
        CHECK(!io.read_file(p, 99, out, err));
        CHECK(err == "file-too-large");
        CHECK(io.read_file_range(p, 10, 20, out, err) && out.size() == 20);
        CHECK(out[0] == 10 && out[19] == 29);
        CHECK(!io.read_file_range(p, 95, 20, out, err));
        CHECK(err == "short-read");
        std::vector<uint8_t> replacement(7, 0x5Au);
        CHECK(io.write_file_atomic(p, replacement.data(), replacement.size(), err));
        CHECK(io.read_file(p, 100, out, err) && out == replacement);
        CHECK(!path_exists(p + ".tmp"));
        uint64_t sz = 0;
        CHECK(io.file_size(p, sz, err) && sz == 7);
        bool ex = false;
        CHECK(io.exists(p, ex, err) && ex);
        CHECK(io.remove_file(p, err));
        CHECK(io.exists(p, ex, err) && !ex);
    }

    // Auto-create root directory and keep only journal+index files in it.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path() + "/nested_store");
        OpenResult op = KVStore::open(cfg);
        std::unique_ptr<KVStore> store;
        REQUIRE_OPEN(store, op, r, "auto mkdir open");
        const Ownership a = owner_tag();
        CHECK(store->put(a, "k", ArtifactKind::KvBlock, make_payload(32, 1)).status.ok());
        CHECK(store->close().ok());
        std::vector<std::string> names = list_dir(cfg.root_dir);
        CHECK(names.size() == 2);
        if (names.size() == 2) {
            CHECK(names[0] == kIndexFileName);
            CHECK(names[1] == kJournalFileName);
        }
        CHECK(!has_tmp_file(cfg.root_dir));
    }

    // Oversized journal rejected at open bounded by max_file_bytes.
    {
        TempDir dir;
        Config cfg = base_cfg(dir.path());
        cfg.max_file_bytes = 256;
        cfg.max_payload_bytes = 128;
        cfg.quota_bytes = 256;
        std::vector<uint8_t> zeros(512, 0);
        CHECK(dump(dir.file(kJournalFileName), zeros));
        OpenResult op = KVStore::open(cfg);
        CHECK(!op.status.ok());
        CHECK(op.status.code == Code::LimitExceeded);
        CHECK(op.status.reason == "RED:file-size-limit");
        CHECK(op.store == nullptr);
    }
}

} // namespace

int main() {
    TestRunner r;
    // All fixtures are synthetic, created under /tmp/opencode/r197, and removed
    // on scope exit. No repo build directory or source data is touched.
    test_roundtrip_delete_compact_reopen(r);
    test_frame_layout_checksums_and_tamper(r);
    test_torn_truncation_recovery_and_index(r);
    test_atomic_seam_fault_injection(r);
    test_refcounts_quotas_limits(r);
    test_ownership_isolation_and_secrets(r);
    test_determinism_digests_and_receipts(r);
    test_bounded_io_config_and_scratch(r);

    std::printf("R197 kv_cache_store (synthetic, classical CPU): %d passed, %d failed\n",
                r.passed, r.failed);
    return r.failed == 0 ? 0 : 1;
}
