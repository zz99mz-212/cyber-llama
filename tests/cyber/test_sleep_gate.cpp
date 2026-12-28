// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module sleep_gate; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone unit test for the cyber-llama quiet-hours (sleep-window) policy
// exported by libllama as cyber_llama_check_sleep_window().
//
// No model, context, GPU or network is needed: the function under test is a
// pure policy decision over the local hour plus environment variables. The
// library is dlopen()ed exactly like tests/cyber/test_looped_transformer.cpp, so
// this binary only needs libdl.
//
// Determinism: every case pins CYBER_LLAMA_TEST_HOUR (the policy has hour
// granularity, so "08:59" is hour 8 and "23:30" is hour 23), isolates
// CYBER_LLAMA_DEV_MODE_FILE to a scratch path, and restores all touched
// variables on scope exit.
//
// Usage: test_sleep_gate --lib /path/to/libllama.so
//        CYBER_LLAMA_TEST_LIB=/path/to/libllama.so test_sleep_gate

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

#define CHECK_STR(actual, expected) do { \
    ++g_checks; \
    if (std::strcmp((actual), (expected)) != 0) { \
        ++g_failed; \
        std::printf("FAIL %s:%d: expected \"%s\", got \"%s\"\n", \
                __FILE__, __LINE__, (expected), (actual)); \
    } \
} while (0)

// Save/restore one environment variable; set(nullptr) unsets it.
struct ScopedEnv {
    explicit ScopedEnv(const char * name) : name_(name) {
        const char * cur = std::getenv(name);
        had_ = cur != nullptr;
        if (had_) {
            old_ = cur;
        }
    }
    ~ScopedEnv() {
        if (had_) {
            setenv(name_, old_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    void set(const char * value) {
        if (value == nullptr) {
            unsetenv(name_);
        } else {
            setenv(name_, value, 1);
        }
    }
    const char * name_;
    bool had_ = false;
    std::string old_;
};

using SleepFn = int32_t (*)(int32_t, int32_t, int32_t, int32_t *, int32_t *, char *, size_t);

struct SleepPolicy {
    SleepFn fn = nullptr;

    int32_t call(int32_t start, int32_t end, int32_t force,
            int32_t * hour, int32_t * in_win, char * reason, size_t cap) const {
        if (hour)    { *hour = -123; }
        if (in_win)  { *in_win = -123; }
        if (reason && cap) { reason[0] = '\0'; }
        return fn(start, end, force, hour, in_win, reason, cap);
    }
};

} // namespace

int main(int argc, char ** argv) {
    std::string lib;
    if (const char * env = std::getenv("CYBER_LLAMA_TEST_LIB")) {
        lib = env;
    }
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib = argv[++i];
        } else if (std::strncmp(argv[i], "--lib=", 6) == 0) {
            lib = argv[i] + 6;
        } else {
            std::printf("unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (lib.empty()) {
        lib = "build/bin/libllama.so";
    }

    void * handle = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::printf("NODATA:libllama-unavailable:%s (%s)\n", lib.c_str(), dlerror());
        return 2;
    }

    SleepPolicy policy;
    policy.fn = reinterpret_cast<SleepFn>(dlsym(handle, "cyber_llama_check_sleep_window"));
    if (!policy.fn) {
        std::printf("FAIL: cyber_llama_check_sleep_window not exported by %s\n", lib.c_str());
        dlclose(handle);
        return 1;
    }

    ScopedEnv env_hour("CYBER_LLAMA_TEST_HOUR");
    ScopedEnv env_start("CYBER_LLAMA_SLEEP_START");
    ScopedEnv env_end("CYBER_LLAMA_SLEEP_END");
    ScopedEnv env_allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    ScopedEnv env_dev("CYBER_LLAMA_DEV_MODE");
    ScopedEnv env_dev_file("CYBER_LLAMA_DEV_MODE_FILE");

    env_start.set(nullptr);
    env_end.set(nullptr);
    env_allow.set(nullptr);
    env_dev.set(nullptr);

    const std::string dev_file = "/tmp/opencode/cyber_llama_test_sleep_gate_dev_mode";
    std::remove(dev_file.c_str());
    env_dev_file.set(dev_file.c_str());

    int32_t hr = -1;
    int32_t in_win = 0;
    char reason[128] = {};

    // ------------------------------------------------------------------
    // 1. Default window [21:00, 09:00) local, hour granularity.
    //    "08:59" -> 8 (blocked), "09:00" -> 9 (allowed),
    //    "20:59" -> 20 (allowed), "21:00" -> 21 (blocked), "23:30" -> 23.
    // ------------------------------------------------------------------
    struct Boundary {
        const char * hour;
        int32_t expect_rc;
        int32_t expect_in_win;
        const char * expect_reason;
    };
    const Boundary boundaries[] = {
        { "8",  -7, 1, "NODATA:local-model-forbidden-quiet-hours" }, // 08:59
        { "9",   0, 0, "OK" },                                       // 09:00
        { "20",  0, 0, "OK" },                                       // 20:59
        { "21", -7, 1, "NODATA:local-model-forbidden-quiet-hours" }, // 21:00
        { "23", -7, 1, "NODATA:local-model-forbidden-quiet-hours" }, // 23:30
        { "0",  -7, 1, "NODATA:local-model-forbidden-quiet-hours" }, // midnight wrap
    };
    for (const Boundary & b : boundaries) {
        env_hour.set(b.hour);
        const int32_t rc = policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        CHECK(rc == b.expect_rc);
        CHECK(hr == std::atoi(b.hour));
        CHECK(in_win == b.expect_in_win);
        CHECK_STR(reason, b.expect_reason);
    }

    // ------------------------------------------------------------------
    // 2. Window overrides from the environment (and explicit args win).
    // ------------------------------------------------------------------
    env_hour.set("4");
    env_start.set("2");
    env_end.set("6");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK(hr == 4 && in_win == 1);

    env_hour.set("6");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK(hr == 6 && in_win == 0);

    // Non-wrapping daytime window [9, 21).
    env_start.set("9");
    env_end.set("21");
    env_hour.set("14");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK(hr == 14 && in_win == 1);
    env_hour.set("22");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK(hr == 22 && in_win == 0);

    // start == end disables the window.
    env_start.set("4");
    env_end.set("4");
    env_hour.set("4");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK(hr == 4 && in_win == 0 && std::strcmp(reason, "OK") == 0);

    // An explicitly empty hour variable is treated as unset (defaults apply),
    // while a non-empty malformed value is invalid (section 3 below).
    env_start.set("");
    env_end.set("");
    env_hour.set("14");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK(hr == 14 && in_win == 0);
    env_hour.set("22");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK(hr == 22 && in_win == 1);
    env_start.set(nullptr);
    env_end.set(nullptr);

    // Explicit arguments take precedence over (even invalid) environment.
    env_hour.set("4");
    env_start.set("99");
    env_end.set("99");
    CHECK(policy.call(2, 6, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK(hr == 4 && in_win == 1);
    env_start.set(nullptr);
    env_end.set(nullptr);

    // ------------------------------------------------------------------
    // 3. Invalid sleep env fails closed with a typed reason (no silent
    //    default), even when an override or dev mode is active.
    // ------------------------------------------------------------------
    const char * bad_hours[] = { "99", "24", "abc", "-1", " 5", "5x", "1.5" };
    for (const char * bad : bad_hours) {
        env_hour.set("14"); // would be allowed by the default window
        env_start.set(bad);
        int32_t rc = policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        CHECK(rc == -1);
        CHECK(hr == -1 && in_win == 0);
        CHECK_STR(reason, "NODATA:invalid-sleep-start-hour");
        // Fail closed regardless of override / dev mode.
        CHECK(policy.call(-1, -1, 1, &hr, &in_win, reason, sizeof(reason)) == -1);
        env_dev.set("1");
        CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
        env_dev.set(nullptr);
        env_start.set(nullptr);

        env_end.set(bad);
        rc = policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        CHECK(rc == -1);
        CHECK(hr == -1 && in_win == 0);
        CHECK_STR(reason, "NODATA:invalid-sleep-end-hour");
        env_end.set(nullptr);
    }

    // Invalid CYBER_LLAMA_TEST_HOUR is also fail-closed (never wall clock).
    env_hour.set("25");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-test-hour");
    env_hour.set("noon");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-test-hour");

    // Explicit out-of-range arguments fail closed with typed reasons.
    env_hour.set("14");
    CHECK(policy.call(24, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-sleep-start-hour");
    CHECK(policy.call(-1, 24, 0, &hr, &in_win, reason, sizeof(reason)) == -1);
    CHECK_STR(reason, "NODATA:invalid-sleep-end-hour");

    // ------------------------------------------------------------------
    // 4. Dev-mode precedence: explicit env > on-disk toggle; dev-mode
    //    reason wins over the one-shot override.
    // ------------------------------------------------------------------
    env_hour.set("23");
    {
        std::ofstream f(dev_file, std::ios::trunc);
        f << "ON 2026-01-01T00:00:00Z unit-test\n";
    }
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:dev-mode");

    env_dev.set("0");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    CHECK_STR(reason, "NODATA:local-model-forbidden-quiet-hours");
    env_dev.set(nullptr);

    {
        std::ofstream f(dev_file, std::ios::trunc);
        f << "OFF 2026-01-01T00:05:00Z unit-test\n";
    }
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);

    env_dev.set("yes");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:dev-mode");
    env_dev.set("garbage");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    env_dev.set(nullptr);
    std::remove(dev_file.c_str());

    // One-shot override: explicit force and CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1.
    CHECK(policy.call(-1, -1, 1, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK(hr == 23 && in_win == 1);
    CHECK_STR(reason, "OK:sleep-window-override");

    env_allow.set("1");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:sleep-window-override");
    env_allow.set("0");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    env_allow.set("true"); // strict: only "1" is an override
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == -7);
    env_allow.set(nullptr);

    // Dev mode is reported ahead of the one-shot override.
    env_dev.set("1");
    env_allow.set("1");
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, reason, sizeof(reason)) == 0);
    CHECK_STR(reason, "OK:dev-mode");
    env_dev.set(nullptr);
    env_allow.set(nullptr);

    // ------------------------------------------------------------------
    // 5. REQ-CC-19 hardening: null out pointers and reason truncation.
    // ------------------------------------------------------------------
    env_hour.set("23");
    CHECK(policy.call(-1, -1, 0, nullptr, nullptr, nullptr, 0) == -7);
    CHECK(policy.call(-1, -1, 1, nullptr, nullptr, nullptr, 0) == 0);

    char tiny[4] = { 'x', 'x', 'x', 'x' };
    CHECK(policy.call(-1, -1, 0, &hr, &in_win, tiny, sizeof(tiny)) == -7);
    CHECK(tiny[3] == '\0');
    CHECK(std::strlen(tiny) <= 3);

    // ------------------------------------------------------------------
    // Summary
    // ------------------------------------------------------------------
    std::printf("sleep gate: %d passed, %d failed\n", g_checks - g_failed, g_failed);
    dlclose(handle);
    return g_failed == 0 ? 0 : 1;
}
