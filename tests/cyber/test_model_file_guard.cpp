// Standalone C++17 tests for cyber_llama::modelfile::ModelFileGuard.
// Zero external test framework dependencies. Uses real temp files, REAL
// symlinks/FIFOs/sockets and deterministic simulated races through FileOps.

#include "cyber_llama/model_file_guard.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

using cyber_llama::modelfile::AuditReceipt;
using cyber_llama::modelfile::FileOps;
using cyber_llama::modelfile::FileIdentity;
using cyber_llama::modelfile::GuardCode;
using cyber_llama::modelfile::GuardPolicy;
using cyber_llama::modelfile::GuardResult;
using cyber_llama::modelfile::ModelFileGuard;
using cyber_llama::modelfile::PosixFileOps;
using cyber_llama::modelfile::guard_status_reason;
using cyber_llama::modelfile::normalize_path_lexical;
using cyber_llama::modelfile::path_within_root;
using cyber_llama::modelfile::sha256_hex;
using cyber_llama::modelfile::validate_policy;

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

bool write_all_fd(int fd, const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (n == 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

bool write_file(const std::string & path, const std::string & content, mode_t mode) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0) {
        return false;
    }
    const bool ok = write_all_fd(fd, content.data(), content.size());
    (void)::fchmod(fd, mode);
    const bool closed = (::close(fd) == 0);
    return ok && closed;
}

bool rm_rf(const std::string & path) {
    struct stat st;
    if (::lstat(path.c_str(), &st) != 0) {
        return errno == ENOENT;
    }
    if (!S_ISDIR(st.st_mode)) {
        return ::unlink(path.c_str()) == 0;
    }
    DIR * dir = ::opendir(path.c_str());
    if (dir == nullptr) {
        return ::rmdir(path.c_str()) == 0;
    }
    bool ok = true;
    struct dirent * ent = nullptr;
    while ((ent = ::readdir(dir)) != nullptr) {
        if (std::strcmp(ent->d_name, ".") == 0 ||
            std::strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        if (!rm_rf(path + "/" + ent->d_name)) {
            ok = false;
        }
    }
    ::closedir(dir);
    return ::rmdir(path.c_str()) == 0 && ok;
}

GuardPolicy base_policy() {
    GuardPolicy p;
    p.allowed_extensions = {".gguf", ".kv", ".snapshot"};
    p.min_size_bytes = 1;
    p.max_size_bytes = 1024 * 1024;
    p.max_inspect_bytes = 4096;
    p.max_html_sniff_bytes = 64;
    p.max_quarantine_bytes = 4096;
    return p;
}

GuardResult run_guard(const GuardPolicy & p,
                      const std::vector<std::string> & roots,
                      const std::string & path,
                      FileOps * ops = nullptr) {
    ModelFileGuard guard(p, roots, ops);
    return guard.check(path);
}

struct SwapBeforeOpenOps : public PosixFileOps {
    std::string target;
    std::string replacement;
    bool armed = true;

    int open_at_nofollow(int dirfd, const char * name, bool directory,
                         int * out_errno) override {
        if (!directory && armed) {
            armed = false;
            (void)::rename(replacement.c_str(), target.c_str());
        }
        return PosixFileOps::open_at_nofollow(dirfd, name, directory, out_errno);
    }
};

struct AppendAfterReadOps : public PosixFileOps {
    std::string target;
    bool armed = true;

    ssize_t pread_fd(int fd, void * buf, size_t len, uint64_t offset,
                     int * out_errno) override {
        const ssize_t n = PosixFileOps::pread_fd(fd, buf, len, offset, out_errno);
        if (armed && n > 0) {
            armed = false;
            const int afd = ::open(target.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
            if (afd >= 0) {
                const char extra[] = "APPENDED";
                (void)write_all_fd(afd, extra, sizeof(extra) - 1);
                ::close(afd);
            }
        }
        return n;
    }
};

struct TouchAfterReadOps : public PosixFileOps {
    std::string target;
    bool armed = true;

    ssize_t pread_fd(int fd, void * buf, size_t len, uint64_t offset,
                     int * out_errno) override {
        const ssize_t n = PosixFileOps::pread_fd(fd, buf, len, offset, out_errno);
        if (armed && n > 0) {
            armed = false;
            struct stat st;
            std::memset(&st, 0, sizeof(st));
            if (::lstat(target.c_str(), &st) == 0) {
                struct timespec ts[2];
                ts[0].tv_sec = 0;
                ts[0].tv_nsec = UTIME_OMIT;
                ts[1].tv_sec = st.st_mtim.tv_sec + 10;
                ts[1].tv_nsec = st.st_mtim.tv_nsec;
                (void)::utimensat(AT_FDCWD, target.c_str(), ts, 0);
            }
        }
        return n;
    }
};

struct BlockDeviceOps : public PosixFileOps {
    std::string fake;

    int lstat_path(const char * path, struct stat * st, int * out_errno) override {
        if (fake == path) {
            std::memset(st, 0, sizeof(*st));
            st->st_mode = S_IFBLK | 0600;
            st->st_dev = 7;
            st->st_ino = 424242;
            st->st_uid = static_cast<uid_t>(::geteuid());
            st->st_gid = static_cast<gid_t>(::getegid());
            st->st_nlink = 1;
            return 0;
        }
        return PosixFileOps::lstat_path(path, st, out_errno);
    }
};

struct OwnerMismatchOps : public PosixFileOps {
    std::string target;

    int lstat_path(const char * path, struct stat * st, int * out_errno) override {
        const int rc = PosixFileOps::lstat_path(path, st, out_errno);
        if (rc == 0 && target == path) {
            st->st_uid = 424242;
        }
        return rc;
    }

    int fstat_fd(int fd, struct stat * st, int * out_errno) override {
        const int rc = PosixFileOps::fstat_fd(fd, st, out_errno);
        if (rc == 0) {
            st->st_uid = 424242;
        }
        return rc;
    }
};

void test_sha256_and_lexical() {
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    std::string out;
    CHECK(normalize_path_lexical("/a//b/./c/../d", 4096, &out) == GuardCode::Ok);
    CHECK(out == "/a/b/d");
    CHECK(normalize_path_lexical("/", 4096, &out) == GuardCode::Ok);
    CHECK(out == "/");
    CHECK(normalize_path_lexical("relative/path", 4096, &out) == GuardCode::PathNotAbsolute);
    CHECK(normalize_path_lexical("", 4096, &out) == GuardCode::PathEmpty);
    CHECK(normalize_path_lexical("/..", 4096, &out) == GuardCode::PathEscape);
    CHECK(normalize_path_lexical("/a/../../b", 4096, &out) == GuardCode::PathEscape);
    CHECK(normalize_path_lexical("/ab", 3, &out) == GuardCode::Ok);
    CHECK(normalize_path_lexical("/abc", 3, &out) == GuardCode::PathTooLong);
    CHECK(normalize_path_lexical(std::string("/a\0b", 4), 4096, &out) ==
          GuardCode::InvalidArgument);

    CHECK(path_within_root("/root/a", "/root"));
    CHECK(path_within_root("/root", "/root"));
    CHECK(!path_within_root("/root2/a", "/root"));
    CHECK(!path_within_root("/rootX/etc", "/root"));
    CHECK(!path_within_root("/", "/root"));
    CHECK(path_within_root("/anything", "/"));
}

void test_configuration(const std::string & base) {
    const std::string root = base + "/root";
    GuardPolicy p = base_policy();

    {
        ModelFileGuard guard(p, {root}, nullptr);
        CHECK(guard.configured());
        CHECK(guard.config_code() == GuardCode::Ok);
        CHECK(guard.canonical_roots().size() == 1);
        CHECK(guard.canonical_roots()[0] == root);
    }
    {
        GuardPolicy bad = p;
        bad.max_inspect_bytes = 0;
        ModelFileGuard guard(bad, {root}, nullptr);
        CHECK(!guard.configured());
        GuardResult r = guard.check(root + "/model.gguf");
        CHECK(r.code == GuardCode::InvalidPolicy);
        CHECK(r.reason == "RED:invalid-policy");
        CHECK(!r.allowed());
    }
    {
        GuardPolicy bad = p;
        bad.allowed_extensions = {"gguf"};
        ModelFileGuard guard(bad, {root}, nullptr);
        CHECK(!guard.configured());
    }
    {
        GuardPolicy bad = p;
        bad.quarantine_dir = "relative/quarantine";
        ModelFileGuard guard(bad, {root}, nullptr);
        CHECK(!guard.configured());
    }
    {
        ModelFileGuard guard(p, {}, nullptr);
        CHECK(!guard.configured());
        CHECK(guard.config_code() == GuardCode::InvalidPolicy);
    }
    {
        ModelFileGuard guard(p, {"relative/root"}, nullptr);
        CHECK(!guard.configured());
        CHECK(guard.config_code() == GuardCode::RootNotAbsolute);
    }
    {
        ModelFileGuard guard(p, {base + "/does-not-exist"}, nullptr);
        CHECK(!guard.configured());
        CHECK(guard.config_code() == GuardCode::RootNotFound);
        GuardResult r = guard.check(root + "/x.gguf");
        CHECK(r.code == GuardCode::RootNotFound);
        CHECK(r.reason == "NODATA:root-not-found");
    }
    {
        const std::string file_root = base + "/not_a_dir.gguf";
        CHECK(write_file(file_root, "notadir", 0600));
        ModelFileGuard guard(p, {file_root}, nullptr);
        CHECK(!guard.configured());
        CHECK(guard.config_code() == GuardCode::RootNotDirectory);
    }
    {
        const std::string link_root = base + "/root_link";
        CHECK(::symlink(root.c_str(), link_root.c_str()) == 0);
        ModelFileGuard guard(p, {link_root}, nullptr);
        CHECK(guard.configured());
        CHECK(guard.canonical_roots().size() == 1);
        CHECK(guard.canonical_roots()[0] == root);
    }
    {
        GuardPolicy dup = base_policy();
        dup.quarantine_dir = base + "/quarantine";
        ModelFileGuard guard(dup, {root, root}, nullptr);
        CHECK(guard.configured());
        CHECK(guard.canonical_roots().size() == 1);
    }
    {
        std::string reason;
        GuardPolicy bad = base_policy();
        bad.min_size_bytes = 10;
        bad.max_size_bytes = 5;
        CHECK(!validate_policy(bad, &reason));
        CHECK(reason == "RED:invalid-policy");
        CHECK(validate_policy(base_policy(), &reason));
        CHECK(reason == "OK");
    }
}

void test_allowed_and_path_errors(const std::string & base) {
    const std::string root = base + "/root";
    const std::string model = root + "/model.gguf";
    CHECK(write_file(model, "GGUF-model-bytes", 0644));
    GuardPolicy p = base_policy();

    GuardResult ok = run_guard(p, {root}, model);
    CHECK(ok.allowed());
    CHECK(ok.code == GuardCode::Ok);
    CHECK(ok.reason == "OK");
    CHECK(ok.canonical_path == model);
    CHECK(ok.extension == ".gguf");
    CHECK(ok.identity.valid);
    CHECK(ok.identity.size == 16);
    CHECK(ok.bytes_read == 16);
    CHECK(ok.content_sha256_full);
    CHECK(ok.content_sha256 == sha256_hex(std::string("GGUF-model-bytes")));
    CHECK(ok.opened_readonly);
    CHECK(ok.toctou_rechecked);
    CHECK(ok.receipt.allowed);
    CHECK(ok.receipt.status == "OK");
    CHECK(ok.receipt.content_sha256_scope == "full");
    CHECK(contains(ok.receipt_json(), "\"decision\":\"ALLOW\""));
    CHECK(contains(ok.receipt_json(), "\"path_sha256\":\"" + sha256_hex(model) + "\""));

    // Case-insensitive extension.
    const std::string upper = root + "/UPPER.GGUF";
    CHECK(write_file(upper, "upper-model", 0644));
    CHECK(run_guard(p, {root}, upper).allowed());

    // Lexical normalization inside the root.
    const std::string sub = root + "/sub";
    CHECK(::mkdir(sub.c_str(), 0700) == 0);
    const std::string submodel = sub + "/inner.gguf";
    CHECK(write_file(submodel, "inner-model", 0644));
    GuardResult lexical = run_guard(p, {root}, root + "/./sub/../sub//inner.gguf");
    CHECK(lexical.allowed());
    CHECK(lexical.canonical_path == submodel);

    // Traversal outside the allowed root (file exists outside).
    const std::string outside = base + "/outside.gguf";
    CHECK(write_file(outside, "outside-model", 0644));
    GuardResult esc = run_guard(p, {root}, root + "/../outside.gguf");
    CHECK(esc.code == GuardCode::PathEscape);
    CHECK(esc.reason == "RED:path-escape");
    CHECK(!esc.allowed());

    GuardResult esc2 = run_guard(p, {root}, "/../etc/passwd");
    CHECK(esc2.code == GuardCode::PathEscape);

    // Missing path is typed NODATA (no fallback/guess).
    GuardResult missing = run_guard(p, {root}, root + "/missing.gguf");
    CHECK(missing.code == GuardCode::NotFound);
    CHECK(missing.reason == "NODATA:not-found");
    CHECK(contains(missing.receipt_json(), "\"status\":\"NODATA:not-found\""));
    CHECK(contains(missing.receipt_json(), "\"decision\":\"DENY\""));

    GuardResult rel = run_guard(p, {root}, "root/model.gguf");
    CHECK(rel.code == GuardCode::PathNotAbsolute);
    CHECK(rel.reason == "RED:path-not-absolute");
    GuardResult empty = run_guard(p, {root}, "");
    CHECK(empty.code == GuardCode::PathEmpty);
    GuardPolicy shortp = p;
    shortp.max_path_bytes = 16;
    GuardResult too_long = run_guard(shortp, {root}, root + "/model.gguf");
    CHECK(too_long.code == GuardCode::PathTooLong);

    // Directory, FIFO and socket are rejected with specific reasons.
    const std::string dir_gguf = root + "/dir.gguf";
    CHECK(::mkdir(dir_gguf.c_str(), 0700) == 0);
    GuardResult dir = run_guard(p, {root}, dir_gguf);
    CHECK(dir.code == GuardCode::DirectoryRejected);
    CHECK(dir.reason == "RED:directory");

    const std::string fifo_gguf = root + "/pipe.gguf";
    CHECK(::mkfifo(fifo_gguf.c_str(), 0600) == 0);
    GuardResult fifo = run_guard(p, {root}, fifo_gguf);
    CHECK(fifo.code == GuardCode::FifoRejected);
    CHECK(fifo.reason == "RED:fifo");
    CHECK(!fifo.opened_readonly);

    const std::string sock_path = root + "/sock.gguf";
    const int sfd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    CHECK(sfd >= 0);
    struct sockaddr_un addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
    if (sfd >= 0) {
        CHECK(::bind(sfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
    }
    GuardResult sock = run_guard(p, {root}, sock_path);
    CHECK(sock.code == GuardCode::SocketRejected);
    CHECK(sock.reason == "RED:socket");
    if (sfd >= 0) {
        ::close(sfd);
    }

    // Synthetic block device via the FileOps seam.
    const std::string fake_dev = root + "/dev.gguf";
    BlockDeviceOps dev_ops;
    dev_ops.fake = fake_dev;
    GuardResult dev = run_guard(p, {root}, fake_dev, &dev_ops);
    CHECK(dev.code == GuardCode::DeviceRejected);
    CHECK(dev.reason == "RED:device");

    // Real character device (/dev/null) with root "/" is also rejected.
    GuardResult char_dev = run_guard(p, {"/"}, "/dev/null");
    CHECK(char_dev.code == GuardCode::DeviceRejected);
    CHECK(char_dev.reason == "RED:device");
}

void test_symlinks(const std::string & base) {
    const std::string root = base + "/root";
    GuardPolicy p = base_policy();
    const std::string real = root + "/real.gguf";
    CHECK(write_file(real, "symlink-target-model", 0644));

    // Internal symlink: disallowed by default, allowed when policy permits.
    const std::string internal = root + "/internal.gguf";
    CHECK(::symlink(real.c_str(), internal.c_str()) == 0);
    GuardResult disallowed = run_guard(p, {root}, internal);
    CHECK(disallowed.code == GuardCode::SymlinkDisallowed);
    CHECK(disallowed.reason == "RED:symlink-disallowed");
    CHECK(disallowed.symlink_seen);
    CHECK(disallowed.symlink_hops == 1);
    CHECK(disallowed.canonical_path == real);

    GuardPolicy allow = p;
    allow.allow_symlinks = true;
    GuardResult allowed = run_guard(allow, {root}, internal);
    CHECK(allowed.allowed());
    CHECK(allowed.canonical_path == real);
    CHECK(allowed.symlink_seen);
    CHECK(allowed.symlink_hops == 1);

    // Relative internal symlink target.
    const std::string rel_link = root + "/rel.gguf";
    CHECK(::symlink("real.gguf", rel_link.c_str()) == 0);
    GuardResult rel_ok = run_guard(allow, {root}, rel_link);
    CHECK(rel_ok.allowed());
    CHECK(rel_ok.canonical_path == real);

    // Symlink escaping the root (absolute and relative).
    const std::string outside = base + "/outside.gguf";
    CHECK(write_file(outside, "outside-secret-model", 0644));
    const std::string escape_abs = root + "/escape_abs.gguf";
    CHECK(::symlink(outside.c_str(), escape_abs.c_str()) == 0);
    GuardResult esc_abs = run_guard(allow, {root}, escape_abs);
    CHECK(esc_abs.code == GuardCode::SymlinkEscape);
    CHECK(esc_abs.reason == "RED:symlink-escape");

    const std::string escape_rel = root + "/escape_rel.gguf";
    CHECK(::symlink("../outside.gguf", escape_rel.c_str()) == 0);
    GuardResult esc_rel = run_guard(allow, {root}, escape_rel);
    CHECK(esc_rel.code == GuardCode::SymlinkEscape);

    // Symlink loop (a -> b -> a) and self-loop.
    const std::string loop_a = root + "/loop_a.gguf";
    const std::string loop_b = root + "/loop_b.gguf";
    CHECK(::symlink("loop_b.gguf", loop_a.c_str()) == 0);
    CHECK(::symlink("loop_a.gguf", loop_b.c_str()) == 0);
    GuardResult loop = run_guard(allow, {root}, loop_a);
    CHECK(loop.code == GuardCode::SymlinkLoop);
    CHECK(loop.reason == "RED:symlink-loop");

    const std::string self_loop = root + "/self.gguf";
    CHECK(::symlink("self.gguf", self_loop.c_str()) == 0);
    GuardResult self = run_guard(allow, {root}, self_loop);
    CHECK(self.code == GuardCode::SymlinkLoop);

    // Symlink hop limit.
    const std::string h1 = root + "/h1.gguf";
    const std::string h2 = root + "/h2.gguf";
    const std::string h3 = root + "/h3.gguf";
    CHECK(::symlink("h2.gguf", h1.c_str()) == 0);
    CHECK(::symlink("h3.gguf", h2.c_str()) == 0);
    CHECK(::symlink("real.gguf", h3.c_str()) == 0);
    GuardPolicy low_hops = allow;
    low_hops.max_symlink_hops = 2;
    GuardResult capped = run_guard(low_hops, {root}, h1);
    CHECK(capped.code == GuardCode::SymlinkLoop);
    GuardResult within = run_guard(allow, {root}, h1);
    CHECK(within.allowed());
    CHECK(within.symlink_hops == 3);
}

void test_policy_permissions_and_sizes(const std::string & base) {
    const std::string root = base + "/root";
    GuardPolicy p = base_policy();

    // Extension allowlist.
    const std::string txt = root + "/notes.txt";
    CHECK(write_file(txt, "plain-text", 0644));
    GuardResult ext = run_guard(p, {root}, txt);
    CHECK(ext.code == GuardCode::ExtensionNotAllowed);
    CHECK(ext.reason == "RED:extension-not-allowed");

    const std::string noext = root + "/model";
    CHECK(write_file(noext, "no-extension", 0644));
    CHECK(run_guard(p, {root}, noext).code == GuardCode::ExtensionNotAllowed);

    const std::string double_ext = root + "/model.gguf.html";
    CHECK(write_file(double_ext, "<html>error</html>", 0644));
    CHECK(run_guard(p, {root}, double_ext).code == GuardCode::ExtensionNotAllowed);

    // Permissions.
    const std::string unreadable = root + "/unreadable.gguf";
    CHECK(write_file(unreadable, "no-owner-read", 0000));
    GuardResult ur = run_guard(p, {root}, unreadable);
    CHECK(ur.code == GuardCode::NotOwnerReadable);
    CHECK(ur.reason == "RED:not-owner-readable");

    const std::string gw = root + "/group_write.gguf";
    CHECK(write_file(gw, "group-writable", 0664));
    GuardResult gwr = run_guard(p, {root}, gw);
    CHECK(gwr.code == GuardCode::WritableByGroupOrOther);
    CHECK(gwr.reason == "RED:writable-permission");

    const std::string ww = root + "/world_write.gguf";
    CHECK(write_file(ww, "world-writable", 0666));
    CHECK(run_guard(p, {root}, ww).code == GuardCode::WritableByGroupOrOther);

    GuardPolicy relaxed = p;
    relaxed.reject_group_writable = false;
    relaxed.reject_world_writable = false;
    relaxed.require_owner_read = false;
    CHECK(run_guard(relaxed, {root}, gw).allowed());
    CHECK(run_guard(relaxed, {root}, ww).allowed());

    // Synthetic owner mismatch through the seam.
    const std::string owned = root + "/owned.gguf";
    CHECK(write_file(owned, "owned-model", 0644));
    OwnerMismatchOps owner_ops;
    owner_ops.target = owned;
    GuardPolicy owner_p = p;
    owner_p.require_owner_match = true;
    GuardResult owner_r = run_guard(owner_p, {root}, owned, &owner_ops);
    CHECK(owner_r.code == GuardCode::OwnerMismatch);
    CHECK(owner_r.reason == "RED:owner-mismatch");

    // Hardlink cap.
    const std::string hl_target = root + "/hl_target.gguf";
    CHECK(write_file(hl_target, "hardlink-model", 0644));
    const std::string hl_link = root + "/hl_link.gguf";
    CHECK(::link(hl_target.c_str(), hl_link.c_str()) == 0);
    GuardPolicy hl_p = p;
    hl_p.max_hardlinks = 1;
    GuardResult hl = run_guard(hl_p, {root}, hl_target);
    CHECK(hl.code == GuardCode::TooManyHardlinks);
    CHECK(hl.reason == "RED:too-many-hardlinks");
    CHECK(run_guard(p, {root}, hl_target).allowed());

    // Size caps.
    const std::string tiny = root + "/tiny.gguf";
    CHECK(write_file(tiny, "abc", 0644));
    GuardPolicy min_p = p;
    min_p.min_size_bytes = 4;
    GuardResult small = run_guard(min_p, {root}, tiny);
    CHECK(small.code == GuardCode::SizeTooSmall);
    CHECK(small.reason == "RED:size-too-small");

    GuardPolicy max_p = p;
    max_p.max_size_bytes = 4;
    const std::string big = root + "/big.gguf";
    CHECK(write_file(big, "12345678", 0644));
    GuardResult large = run_guard(max_p, {root}, big);
    CHECK(large.code == GuardCode::SizeTooLarge);
    CHECK(large.reason == "RED:size-too-large");

    GuardPolicy exact = p;
    exact.min_size_bytes = 4;
    exact.max_size_bytes = 4;
    const std::string exact_file = root + "/exact.gguf";
    CHECK(write_file(exact_file, "1234", 0644));
    CHECK(run_guard(exact, {root}, exact_file).allowed());

    // Empty file with min 0 allowed (valid typed edge case).
    const std::string empty_file = root + "/empty.gguf";
    CHECK(write_file(empty_file, "", 0644));
    GuardPolicy zero_p = p;
    zero_p.min_size_bytes = 0;
    GuardResult zero = run_guard(zero_p, {root}, empty_file);
    CHECK(zero.allowed());
    CHECK(zero.bytes_read == 0);
    CHECK(zero.content_sha256_full);
    CHECK(zero.content_sha256 == sha256_hex(std::string("")));
}

void test_html_and_bounded_read(const std::string & base) {
    const std::string root = base + "/root";
    GuardPolicy p = base_policy();

    const std::string html = root + "/error.gguf";
    CHECK(write_file(html, "<!DOCTYPE html><html><body>404</body></html>", 0644));
    GuardResult hr = run_guard(p, {root}, html);
    CHECK(hr.code == GuardCode::HtmlDetected);
    CHECK(hr.reason == "RED:html-content");

    const std::string html_ws = root + "/ws.gguf";
    CHECK(write_file(html_ws, "\xEF\xBB\xBF  \r\n\t <HtMl><body>err</body>", 0644));
    CHECK(run_guard(p, {root}, html_ws).code == GuardCode::HtmlDetected);

    // Binary prefix is not HTML.
    const std::string bin = root + "/binary.gguf";
    std::string bin_data;
    bin_data.push_back('\0');
    bin_data.push_back('\x01');
    bin_data.push_back('\x02');
    bin_data += "GGUF";
    CHECK(write_file(bin, bin_data, 0644));
    CHECK(run_guard(p, {root}, bin).allowed());

    // HTML sniff cap: 20 leading spaces, cap 16 => window is all whitespace.
    const std::string capped = root + "/capped.gguf";
    CHECK(write_file(capped, std::string(20, ' ') + "<html>late</html>", 0644));
    GuardPolicy short_sniff = p;
    short_sniff.max_html_sniff_bytes = 16;
    CHECK(run_guard(short_sniff, {root}, capped).allowed());
    GuardPolicy long_sniff = p;
    long_sniff.max_html_sniff_bytes = 64;
    CHECK(run_guard(long_sniff, {root}, capped).code == GuardCode::HtmlDetected);

    // Bounded read + prefix SHA + read-only guarantee.
    std::string payload;
    for (int i = 0; i < 100; ++i) {
        payload.push_back(static_cast<char>('A' + (i % 26)));
    }
    const std::string big = root + "/bounded.gguf";
    CHECK(write_file(big, payload, 0644));
    struct stat before;
    std::memset(&before, 0, sizeof(before));
    CHECK(::lstat(big.c_str(), &before) == 0);
    GuardPolicy cap = p;
    cap.max_inspect_bytes = 16;
    cap.max_html_sniff_bytes = 16;
    GuardResult br = run_guard(cap, {root}, big);
    CHECK(br.allowed());
    CHECK(br.bytes_read == 16);
    CHECK(!br.content_sha256_full);
    CHECK(br.content_sha256 == sha256_hex(payload.substr(0, 16)));
    CHECK(br.receipt.content_sha256_scope == "prefix");
    CHECK(br.receipt.bytes_read == 16);
    struct stat after;
    std::memset(&after, 0, sizeof(after));
    CHECK(::lstat(big.c_str(), &after) == 0);
    CHECK(before.st_size == after.st_size);
    CHECK(before.st_mtim.tv_sec == after.st_mtim.tv_sec);
    CHECK(before.st_mtim.tv_nsec == after.st_mtim.tv_nsec);
    // Content unchanged.
    const int rfd = ::open(big.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK(rfd >= 0);
    if (rfd >= 0) {
        std::string rd(payload.size(), '\0');
        const ssize_t n = ::read(rfd, &rd[0], rd.size());
        ::close(rfd);
        CHECK(n == static_cast<ssize_t>(payload.size()));
        CHECK(rd == payload);
    }
    // Cap larger than file gives full sha.
    GuardPolicy cap_big = p;
    cap_big.max_inspect_bytes = 4096;
    GuardResult fr = run_guard(cap_big, {root}, big);
    CHECK(fr.allowed());
    CHECK(fr.bytes_read == payload.size());
    CHECK(fr.content_sha256_full);
    CHECK(fr.content_sha256 == sha256_hex(payload));
    CHECK(fr.receipt.content_sha256_scope == "full");
}

void test_toctou_and_races(const std::string & base) {
    const std::string root = base + "/root";
    GuardPolicy p = base_policy();

    // Race 1: inode swapped between final lstat and openat.
    const std::string target = root + "/swap.gguf";
    const std::string replacement = root + "/swap.new";
    CHECK(write_file(target, "original-model-bytes", 0644));
    CHECK(write_file(replacement, "replacement-model!!", 0644));
    SwapBeforeOpenOps swap_ops;
    swap_ops.target = target;
    swap_ops.replacement = replacement;
    GuardResult swap_r = run_guard(p, {root}, target, &swap_ops);
    CHECK(swap_r.code == GuardCode::OpenRaceChanged);
    CHECK(swap_r.reason == "RED:open-race-changed");
    CHECK(swap_r.opened_readonly);

    // Race 2: file appended during bounded read (size/mtime change).
    const std::string growing = root + "/growing.gguf";
    CHECK(write_file(growing, "stable-model-bytes", 0644));
    AppendAfterReadOps append_ops;
    append_ops.target = growing;
    GuardResult grow_r = run_guard(p, {root}, growing, &append_ops);
    CHECK(grow_r.code == GuardCode::ChangedDuringRead);
    CHECK(grow_r.reason == "RED:changed-during-read");
    CHECK(grow_r.opened_readonly);
    CHECK(grow_r.toctou_rechecked);

    // Race 3: same size, mtime changed during read.
    const std::string touched = root + "/touched.gguf";
    CHECK(write_file(touched, "same-size-model", 0644));
    TouchAfterReadOps touch_ops;
    touch_ops.target = touched;
    GuardResult touch_r = run_guard(p, {root}, touched, &touch_ops);
    CHECK(touch_r.code == GuardCode::ChangedDuringRead);
    CHECK(touch_r.toctou_rechecked);
}

void test_quarantine_and_receipts(const std::string & base) {
    const std::string root = base + "/root";
    const std::string qdir = base + "/quarantine";
    GuardPolicy p = base_policy();
    p.quarantine_dir = qdir;
    p.max_quarantine_bytes = 256;

    const std::string html = root + "/bad.gguf";
    const std::string content =
        "<!DOCTYPE html><html><body>SECRET-CONTENT-MARKER bad gateway</body></html>";
    CHECK(write_file(html, content, 0644));
    struct stat before;
    std::memset(&before, 0, sizeof(before));
    CHECK(::lstat(html.c_str(), &before) == 0);

    GuardResult r = run_guard(p, {root}, html);
    CHECK(r.code == GuardCode::HtmlDetected);
    CHECK(r.quarantine.attempted);
    CHECK(r.quarantine.stored);
    CHECK(r.quarantine.error.empty());
    CHECK(r.quarantine.bytes == content.size());
    CHECK(!r.quarantine.truncated);
    CHECK(r.quarantine.sha256 == sha256_hex(content));
    CHECK(!r.quarantine.file_name.empty());
    CHECK(!r.quarantine.receipt_name.empty());
    CHECK(r.receipt.quarantine.stored);
    CHECK(contains(r.receipt_json(), "\"decision\":\"DENY\""));
    CHECK(contains(r.receipt_json(), "\"quarantine_stored\":true"));

    struct stat qd;
    std::memset(&qd, 0, sizeof(qd));
    CHECK(::lstat(qdir.c_str(), &qd) == 0);
    CHECK(S_ISDIR(qd.st_mode));
    CHECK((qd.st_mode & 0777) == 0700);

    const std::string data_path = qdir + "/" + r.quarantine.file_name;
    const std::string meta_path = qdir + "/" + r.quarantine.receipt_name;
    struct stat ds;
    std::memset(&ds, 0, sizeof(ds));
    CHECK(::lstat(data_path.c_str(), &ds) == 0);
    CHECK(S_ISREG(ds.st_mode));
    CHECK((ds.st_mode & 0777) == 0600);
    CHECK(static_cast<size_t>(ds.st_size) == content.size());
    std::string qdata(static_cast<size_t>(ds.st_size), '\0');
    const int qfd = ::open(data_path.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK(qfd >= 0);
    if (qfd >= 0) {
        const ssize_t n = ::read(qfd, &qdata[0], qdata.size());
        ::close(qfd);
        CHECK(n == static_cast<ssize_t>(content.size()));
        CHECK(qdata == content);
    }

    struct stat ms;
    std::memset(&ms, 0, sizeof(ms));
    CHECK(::lstat(meta_path.c_str(), &ms) == 0);
    CHECK(S_ISREG(ms.st_mode));
    CHECK((ms.st_mode & 0777) == 0600);
    std::string meta(static_cast<size_t>(ms.st_size), '\0');
    const int mfd = ::open(meta_path.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK(mfd >= 0);
    if (mfd >= 0) {
        const ssize_t n = ::read(mfd, &meta[0], meta.size());
        ::close(mfd);
        CHECK(n == static_cast<ssize_t>(meta.size()));
    }
    CHECK(contains(meta, "\"kind\":\"quarantine-receipt\""));
    CHECK(contains(meta, sha256_hex(html)));
    CHECK(!contains(meta, "bad.gguf"));
    CHECK(!contains(meta, "SECRET-CONTENT-MARKER"));
    CHECK(!contains(r.receipt_json(), "bad.gguf"));
    CHECK(!contains(r.receipt_json(), "SECRET-CONTENT-MARKER"));
    CHECK(!contains(r.receipt_json(), root));

    // Source file untouched.
    struct stat after;
    std::memset(&after, 0, sizeof(after));
    CHECK(::lstat(html.c_str(), &after) == 0);
    CHECK(after.st_size == before.st_size);
    CHECK(after.st_mtim.tv_sec == before.st_mtim.tv_sec);
    CHECK(after.st_mtim.tv_nsec == before.st_mtim.tv_nsec);

    // Truncated quarantine copy respects max_quarantine_bytes.
    GuardPolicy qcap = p;
    qcap.max_quarantine_bytes = 10;
    const std::string html_big = root + "/bad_big.gguf";
    const std::string big_content = "<html>" + std::string(200, 'x');
    CHECK(write_file(html_big, big_content, 0644));
    GuardResult qr = run_guard(qcap, {root}, html_big);
    CHECK(qr.code == GuardCode::HtmlDetected);
    CHECK(qr.quarantine.stored);
    CHECK(qr.quarantine.bytes == 10);
    CHECK(qr.quarantine.truncated);
    CHECK(qr.quarantine.sha256 == sha256_hex(big_content.substr(0, 10)));

    // Extension violation also quarantines; no raw path/content leaks.
    const std::string txt = root + "/bad.txt";
    const std::string txt_content = "EXTSECRET plain text";
    CHECK(write_file(txt, txt_content, 0644));
    GuardResult er = run_guard(p, {root}, txt);
    CHECK(er.code == GuardCode::ExtensionNotAllowed);
    CHECK(er.quarantine.stored);
    CHECK(er.quarantine.sha256 == sha256_hex(txt_content));
    CHECK(!contains(er.receipt_json(), "EXTSECRET"));
}

void test_determinism(const std::string & base) {
    const std::string root = base + "/root";
    GuardPolicy p = base_policy();
    const std::string model = root + "/det.gguf";
    CHECK(write_file(model, "deterministic-model", 0644));

    GuardResult a = run_guard(p, {root}, model);
    GuardResult b = run_guard(p, {root}, model);
    CHECK(a.allowed());
    CHECK(b.allowed());
    CHECK(a.receipt_json() == b.receipt_json());
    CHECK(a.content_sha256 == b.content_sha256);

    // Lexically different paths to the same canonical file yield same receipt.
    GuardResult c = run_guard(p, {root}, root + "/./det.gguf");
    CHECK(c.allowed());
    CHECK(c.receipt_json() == a.receipt_json());

    // Violation receipts deterministic too.
    const std::string html = root + "/det.gguf.html";
    CHECK(write_file(html, "<html>deterministic error</html>", 0644));
    GuardResult v1 = run_guard(p, {root}, html);
    GuardResult v2 = run_guard(p, {root}, html);
    CHECK(v1.code == GuardCode::ExtensionNotAllowed);
    CHECK(v1.receipt_json() == v2.receipt_json());
    CHECK(v1.reason == "RED:extension-not-allowed");

    // Status reason taxonomy helpers.
    CHECK(std::string(guard_status_reason(GuardCode::Ok)) == "OK");
    CHECK(std::string(guard_status_reason(GuardCode::PathEscape)) == "RED:path-escape");
    CHECK(std::string(guard_status_reason(GuardCode::NotFound)) == "NODATA:not-found");
    CHECK(cyber_llama::modelfile::guard_code_is_red(GuardCode::HtmlDetected));
    CHECK(cyber_llama::modelfile::guard_code_is_nodata(GuardCode::NotFound));
    CHECK(!cyber_llama::modelfile::guard_code_is_red(GuardCode::Ok));
}

} // namespace

int main() {
    (void)::mkdir("/tmp/opencode/r238", 0700);
    char tmpl[] = "/tmp/opencode/r238/mfg_test_XXXXXX";
    char * made = ::mkdtemp(tmpl);
    if (made == nullptr) {
        std::fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }
    const std::string base = made;
    const std::string root = base + "/root";
    if (::mkdir(root.c_str(), 0700) != 0) {
        std::fprintf(stderr, "mkdir root failed\n");
        rm_rf(base);
        return 1;
    }

    test_sha256_and_lexical();
    test_configuration(base);
    test_allowed_and_path_errors(base);
    test_symlinks(base);
    test_policy_permissions_and_sizes(base);
    test_html_and_bounded_read(base);
    test_toctou_and_races(base);
    test_quarantine_and_receipts(base);
    test_determinism(base);

    const bool cleanup_ok = rm_rf(base);
    std::printf("model_file_guard tests: %d passed, %d failed (cleanup=%s)\n",
                g_tr.passed, g_tr.failed, cleanup_ok ? "ok" : "failed");
    return g_tr.failed == 0 && cleanup_ok ? 0 : 1;
}
