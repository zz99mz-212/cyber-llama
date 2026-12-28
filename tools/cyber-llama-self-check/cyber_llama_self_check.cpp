#include "cyber_llama/mps_kv.hpp"
#include "cyber_llama/latent_geometry.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/vulkan_scheduler.hpp"
#include "cyber_llama/multi_hop.hpp"
#include "cyber_llama/hop_compiler.hpp"
#include "cyber_llama/native_reasoner.hpp"
#include "cyber_llama/grammar_guard.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/knowledge_router.hpp"
#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/physics_steer.hpp"
#include "cyber_llama/native_physics.hpp"

// R330 additive module headers. Each include is guarded so an older tree that
// predates a prototype still builds: the matching canary then reports typed
// NODATA:header-absent instead of failing to compile.
#if __has_include("cyber_llama/looped_transformer.hpp")
#include "cyber_llama/looped_transformer.hpp"
#define CYBER_SC_HAVE_LOOPED_TRANSFORMER 1
#else
#define CYBER_SC_HAVE_LOOPED_TRANSFORMER 0
#endif
#if __has_include("cyber_llama/implicit_loop_solver.hpp")
#include "cyber_llama/implicit_loop_solver.hpp"
#define CYBER_SC_HAVE_IMPLICIT_LOOP 1
#else
#define CYBER_SC_HAVE_IMPLICIT_LOOP 0
#endif
#if __has_include("cyber_llama/multi_timescale_loop.hpp")
#include "cyber_llama/multi_timescale_loop.hpp"
#define CYBER_SC_HAVE_MULTI_TIMESCALE 1
#else
#define CYBER_SC_HAVE_MULTI_TIMESCALE 0
#endif
#if __has_include("cyber_llama/latent_loop_search.hpp")
#include "cyber_llama/latent_loop_search.hpp"
#define CYBER_SC_HAVE_LATENT_LOOP_SEARCH 1
#else
#define CYBER_SC_HAVE_LATENT_LOOP_SEARCH 0
#endif
#if __has_include("cyber_llama/kv_attention_runtime.hpp")
#include "cyber_llama/kv_attention_runtime.hpp"
#define CYBER_SC_HAVE_KV_ATTENTION_RUNTIME 1
#else
#define CYBER_SC_HAVE_KV_ATTENTION_RUNTIME 0
#endif
#if __has_include("cyber_llama/kv_rot_entropy_codec.hpp")
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#define CYBER_SC_HAVE_KV_ROT 1
#else
#define CYBER_SC_HAVE_KV_ROT 0
#endif
#if __has_include("cyber_llama/kv_mixed_precision_codec.hpp")
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#define CYBER_SC_HAVE_KV_MP 1
#else
#define CYBER_SC_HAVE_KV_MP 0
#endif
#if __has_include("cyber_llama/kv_lloyd_max_codec.hpp")
#include "cyber_llama/kv_lloyd_max_codec.hpp"
#define CYBER_SC_HAVE_KV_LLOYD 1
#else
#define CYBER_SC_HAVE_KV_LLOYD 0
#endif
#if __has_include("cyber_llama/kv_fp8_codec.hpp")
#include "cyber_llama/kv_fp8_codec.hpp"
#define CYBER_SC_HAVE_KV_FP8 1
#else
#define CYBER_SC_HAVE_KV_FP8 0
#endif

// R368 additive loop-module headers. Guarded like the R330 headers: if a
// prototype header is absent the canary reports NODATA:header-absent. When a
// header is present but the module was not linked into the loaded library,
// the weak symbol checks below report NODATA:not-linked and never leave an
// unresolved symbol in the binary.
#if __has_include("cyber_llama/loop_stability_analyzer.hpp")
#include "cyber_llama/loop_stability_analyzer.hpp"
#define CYBER_SC_HAVE_LOOP_STABILITY 1
#else
#define CYBER_SC_HAVE_LOOP_STABILITY 0
#endif
#if __has_include("cyber_llama/loop_lowrank_modulator.hpp")
#include "cyber_llama/loop_lowrank_modulator.hpp"
#define CYBER_SC_HAVE_LOOP_LOWRANK 1
#else
#define CYBER_SC_HAVE_LOOP_LOWRANK 0
#endif
#if __has_include("cyber_llama/loop_kv_memory_bus.hpp")
#include "cyber_llama/loop_kv_memory_bus.hpp"
#define CYBER_SC_HAVE_LOOP_KV_BUS 1
#else
#define CYBER_SC_HAVE_LOOP_KV_BUS 0
#endif
#if __has_include("cyber_llama/loop_latent_steer.hpp")
#include "cyber_llama/loop_latent_steer.hpp"
#define CYBER_SC_HAVE_LOOP_LATENT_STEER 1
#else
#define CYBER_SC_HAVE_LOOP_LATENT_STEER 0
#endif
#if __has_include("cyber_llama/loop_architecture_benchmark.hpp")
#include "cyber_llama/loop_architecture_benchmark.hpp"
#define CYBER_SC_HAVE_LOOP_ARCH_BENCH 1
#else
#define CYBER_SC_HAVE_LOOP_ARCH_BENCH 0
#endif

#include "cyber_llama_ext.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

// R368 weak declarations: every referenced R313/R320/R321/R324/R328 module
// symbol is weak so an older libllama without the module still links (the
// address is null and the canary reports NODATA:not-linked). Direct calls are
// only made after every required symbol has been checked non-null.
#if CYBER_SC_HAVE_LOOP_STABILITY
namespace cyber_llama {
namespace loop_stability {
const char * execution_class() noexcept __attribute__((weak));
const char * claim() noexcept __attribute__((weak));
const char * scope_note() noexcept __attribute__((weak));
const char * status_reason(Status status) noexcept __attribute__((weak));
bool status_ok(Status status) noexcept __attribute__((weak));
const char * mode_name(RecommendedMode mode) noexcept __attribute__((weak));
AnalyzerConfig default_analyzer_config() __attribute__((weak));
RecommendConfig default_recommend_config() __attribute__((weak));
bool analyzer_config_valid(const AnalyzerConfig & cfg) noexcept __attribute__((weak));
bool recommend_config_valid(const RecommendConfig & cfg) noexcept __attribute__((weak));
Report analyze_and_recommend(const CalibrationInput & input,
                             const AnalyzerConfig & acfg,
                             const RecommendConfig & rcfg) __attribute__((weak));
bool verify_receipt(const Report & report) noexcept __attribute__((weak));
std::string canonical_json(const Report & report) __attribute__((weak));
} // namespace loop_stability
} // namespace cyber_llama
#endif

#if CYBER_SC_HAVE_LOOP_LOWRANK
namespace cyber_llama {
namespace loop_mod {
const char * execution_class() noexcept __attribute__((weak));
const char * claim() noexcept __attribute__((weak));
const char * status_token(Status status) noexcept __attribute__((weak));
bool status_is_ok(Status status) noexcept __attribute__((weak));
bool status_is_nodata(Status status) noexcept __attribute__((weak));
Status validate_config(const Config & config, std::string * reason) __attribute__((weak));
double phase_gate(const Config & config, uint32_t loop_index) noexcept __attribute__((weak));
Status validate_entry(const Config & config, const AdapterEntry & entry,
                      std::string * reason) __attribute__((weak));
double entry_energy(const AdapterEntry & entry, uint32_t dim) noexcept __attribute__((weak));
double entry_operator_norm(const AdapterEntry & entry, uint32_t dim) noexcept __attribute__((weak));
uint64_t entry_param_count(const AdapterEntry & entry) noexcept __attribute__((weak));
bool entry_is_zero_modulation(const AdapterEntry & entry, uint32_t dim) noexcept __attribute__((weak));
bool verify_receipt(const Receipt & receipt) noexcept __attribute__((weak));
BenchResult run_synthetic_task(const BenchConfig & config) __attribute__((weak));
} // namespace loop_mod
} // namespace cyber_llama
#endif

#if CYBER_SC_HAVE_LOOP_KV_BUS
namespace cyber_llama {
namespace loopkv {
bool loop_kv_config_valid(const LoopKvBusConfig & cfg, std::string * reason) noexcept __attribute__((weak));
const char * loop_kv_status_reason(LoopKvStatus status) noexcept __attribute__((weak));
const char * loop_kv_execution_class() noexcept __attribute__((weak));
LoopKvReceipt loop_kv_receipt(const std::vector<uint8_t> & wire,
                              const LoopKvStats & stats) __attribute__((weak));
} // namespace loopkv
} // namespace cyber_llama
extern "C" {
void cyber_sc_loopkv_bus_ctor(void * self)
        __asm__("_ZN11cyber_llama6loopkv15LoopKvMemoryBusC1Ev")
        __attribute__((weak));
void cyber_sc_loopkv_bus_dtor(void * self)
        __asm__("_ZN11cyber_llama6loopkv15LoopKvMemoryBusD1Ev")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStatus cyber_sc_loopkv_bus_configure(
        void * self, const cyber_llama::loopkv::LoopKvBusConfig & cfg)
        __asm__("_ZN11cyber_llama6loopkv15LoopKvMemoryBus9configureERKNS0_15LoopKvBusConfigE")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStatus cyber_sc_loopkv_bus_ingest_base(
        void * self, const cyber_llama::loopkv::LoopKvRowInput * rows, size_t n)
        __asm__("_ZN11cyber_llama6loopkv15LoopKvMemoryBus11ingest_baseEPKNS0_14LoopKvRowInputEm")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStatus cyber_sc_loopkv_bus_ingest_loop_row(
        void * self, const cyber_llama::loopkv::LoopKvRowInput & row)
        __asm__("_ZN11cyber_llama6loopkv15LoopKvMemoryBus15ingest_loop_rowERKNS0_14LoopKvRowInputE")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStatus cyber_sc_loopkv_bus_commit_final_pass(
        void * self, uint32_t loop_index)
        __asm__("_ZN11cyber_llama6loopkv15LoopKvMemoryBus17commit_final_passEj")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStatus cyber_sc_loopkv_bus_restore_row(
        const void * self, const cyber_llama::loopkv::LoopKvRowMeta & meta,
        std::vector<float> & out)
        __asm__("_ZNK11cyber_llama6loopkv15LoopKvMemoryBus11restore_rowERKNS0_13LoopKvRowMetaERSt6vectorIfSaIfEE")
        __attribute__((weak));
bool cyber_sc_loopkv_bus_is_committed(const void * self)
        __asm__("_ZNK11cyber_llama6loopkv15LoopKvMemoryBus12is_committedEv")
        __attribute__((weak));
uint32_t cyber_sc_loopkv_bus_committed_loop(const void * self)
        __asm__("_ZNK11cyber_llama6loopkv15LoopKvMemoryBus14committed_loopEv")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStats cyber_sc_loopkv_bus_stats(const void * self)
        __asm__("_ZNK11cyber_llama6loopkv15LoopKvMemoryBus5statsEv")
        __attribute__((weak));
const char * cyber_sc_loopkv_bus_last_reason(const void * self)
        __asm__("_ZNK11cyber_llama6loopkv15LoopKvMemoryBus18last_status_reasonEv")
        __attribute__((weak));
cyber_llama::loopkv::LoopKvStatus cyber_sc_loopkv_bus_serialize(
        const void * self, std::vector<uint8_t> & wire)
        __asm__("_ZNK11cyber_llama6loopkv15LoopKvMemoryBus9serializeERSt6vectorIhSaIhEE")
        __attribute__((weak));
} // extern "C"
#endif

#if CYBER_SC_HAVE_LOOP_LATENT_STEER
namespace cyber_llama {
namespace loop_steer {
const char * execution_class() noexcept __attribute__((weak));
const char * claim() noexcept __attribute__((weak));
const char * status_reason(Status status) noexcept __attribute__((weak));
bool status_ok(Status status) noexcept __attribute__((weak));
bool status_red(Status status) noexcept __attribute__((weak));
const char * mode_name(Mode mode) noexcept __attribute__((weak));
const char * verdict_name(Verdict verdict) noexcept __attribute__((weak));
Status validate_config(const TaskConfig & cfg) noexcept __attribute__((weak));
const char * config_reason(const TaskConfig & cfg) noexcept __attribute__((weak));
Result run_loop(const TaskConfig & cfg) __attribute__((weak));
ModeComparison compare_modes(const TaskConfig & cfg, Mode reference,
                             Mode candidate) __attribute__((weak));
bool loop_commits_state(int32_t loop_index, int32_t loops) noexcept __attribute__((weak));
bool loop_safe_for_steering(int32_t loop_index, int32_t loops) noexcept __attribute__((weak));
bool verify_receipt(const Result & result) noexcept __attribute__((weak));
} // namespace loop_steer
} // namespace cyber_llama
#endif

#if CYBER_SC_HAVE_LOOP_ARCH_BENCH
namespace cyber_llama {
namespace loop_bench {
const char * execution_class() noexcept __attribute__((weak));
const char * claim() noexcept __attribute__((weak));
const char * boundary_notice() noexcept __attribute__((weak));
const char * status_token(RunStatus status) noexcept __attribute__((weak));
bool status_nodata(RunStatus status) noexcept __attribute__((weak));
bool validate_config(const Config & config, std::string * reason) noexcept __attribute__((weak));
Config default_config() noexcept __attribute__((weak));
Report run_benchmark(const Config & config) __attribute__((weak));
std::string canonical_report_json(const Report & report) __attribute__((weak));
bool verify_report(const Report & report, std::string * error) noexcept __attribute__((weak));
bool is_sha256_hex(std::string_view hex) noexcept __attribute__((weak));
} // namespace loop_bench
} // namespace cyber_llama
#endif

namespace {

constexpr const char * kDefaultModel =
        "/home/mike/.lmstudio/models/lmstudio-community/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";

constexpr const char * kDefaultSweepJsonl =
        "/home/mike/Documents/Github/cyber-harness/reports/receipts/cyber_llama_hpc_sweep.jsonl";

// Minimal FIPS 180-4 SHA-256 (self-contained, zero external deps).
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t * data, size_t len) {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            const size_t need = 64 - buf_len_;
            const size_t take = std::min(need, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len - i >= 64) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_, data + i, buf_len_);
        }
    }

    std::string final_hex() {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) {
                buf_[buf_len_++] = 0u;
            }
            compress(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) {
            buf_[buf_len_++] = 0u;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((total_bits_ >> (i * 8)) & 0xFFu);
        }
        compress(buf_);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int b = 0; b < 4; ++b) {
                const uint8_t byte = static_cast<uint8_t>((h_[i] >> ((3 - b) * 8)) & 0xFFu);
                out[static_cast<size_t>(i * 8 + b * 2)]     = kHex[byte >> 4];
                out[static_cast<size_t>(i * 8 + b * 2 + 1)] = kHex[byte & 0x0Fu];
            }
        }
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bits_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

std::string sha256_hex(const std::string & s) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(s.data()), s.size());
    return h.final_hex();
}

std::string utc_now_iso8601() {
    const std::time_t t = std::time(nullptr);
    std::tm gm{};
    gmtime_r(&t, &gm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &gm);
    return std::string(buf);
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char tmp[8];
                    std::snprintf(tmp, sizeof(tmp), "\\u%04x", static_cast<unsigned>(c));
                    out += tmp;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Seals a compact JSON object string (without receipt_sha256) matching cyber_llama_hpc_sweep.jsonl convention:
// hash(body + "}") and emit body + ",\"receipt_sha256\":\"<hex>\"}".
std::string seal_jsonl_row(const std::string & json_obj_with_closing_brace) {
    if (json_obj_with_closing_brace.empty() || json_obj_with_closing_brace.back() != '}') {
        return json_obj_with_closing_brace;
    }
    const std::string digest = sha256_hex(json_obj_with_closing_brace);
    std::string sealed = json_obj_with_closing_brace.substr(0, json_obj_with_closing_brace.size() - 1);
    sealed += ",\"receipt_sha256\":\"" + digest + "\"}";
    return sealed;
}

bool emit_row(const std::string & sealed_row, const std::string & out_jsonl) {
    std::cout << sealed_row << "\n";
    std::cout.flush();
    if (!out_jsonl.empty()) {
        std::ofstream ofs(out_jsonl, std::ios::app);
        if (!ofs.is_open()) {
            std::cerr << "ERROR: cannot open output JSONL: " << out_jsonl << "\n";
            return false;
        }
        ofs << sealed_row << "\n";
        ofs.flush();
        if (!ofs.good()) {
            std::cerr << "ERROR: failed writing output JSONL: " << out_jsonl << "\n";
            return false;
        }
    }
    return true;
}

std::string fmt_double(double v, int prec = 9) {
    if (!std::isfinite(v)) {
        return "null";
    }
    std::ostringstream oss;
    oss << std::setprecision(prec) << v;
    return oss.str();
}

void silent_log_callback(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

using SteadyClock = std::chrono::steady_clock;

double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

struct Options {
    std::string model_path = kDefaultModel;
    std::string mode = "all";
    std::string out_jsonl;
    std::string label;
    std::string env_tag = "default";
    uint32_t    n_ctx = 8192;
    uint32_t    n_batch = 512;
    uint32_t    n_ubatch = 512;
    uint32_t    n_threads_phys = 8;
    int32_t     k_prefix = 512;
    int32_t     n_decode = 32;
    int32_t     p_single = 4;
    int32_t     kv_unified = 1;
    int32_t     swa_full = 1;
    int32_t     use_q8_kv = 1;
    int32_t     use_flash_attn = 1;
};

std::string get_self_exe_path(const char * argv0) {
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::string(buf);
    }
    return argv0 ? std::string(argv0) : std::string("cyber-llama-self-check");
}

int32_t check_logits_and_argmax(
        const float * logits,
        int32_t       n_vocab,
        int64_t     & non_finite_count,
        llama_token & argmax_tok) {
    if (!logits || n_vocab <= 0) {
        ++non_finite_count;
        argmax_tok = 0;
        return -1;
    }
    float best_v = -std::numeric_limits<float>::infinity();
    llama_token best_i = 0;
    int64_t bad = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            ++bad;
            continue;
        }
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<llama_token>(i);
        }
    }
    non_finite_count += bad;
    argmax_tok = best_i;
    return bad == 0 ? 0 : -2;
}

double max_abs_logit_diff(const float * a, const float * b, int32_t n_vocab) {
    double md = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (!std::isfinite(d)) {
            return std::numeric_limits<double>::infinity();
        }
        if (d > md) {
            md = d;
        }
    }
    return md;
}

std::vector<llama_token> build_prefix_tokens(const llama_vocab * vocab, int32_t k_prefix) {
    const std::string seed =
            "System architecture audit: AMD Ryzen 7 2700X dual 4-core CCX Zen+ processor "
            "paired with AMD Radeon RX 6600 RDNA2 NAVI23 discrete GPU over Mesa RADV Vulkan 1.4. "
            "Verify deterministic shared Zone-A KV prefix reuse, Flash Attention Q8_0 cache packing, "
            "zero-copy sequence forking via llama_memory_seq_cp, continuous batched parallel decoding, "
            "fail-closed integrity checksums, matched controls, and SHA-256 sealed receipts. "
            "Analyze the memory bandwidth roofline, Wave32 subgroup efficiency, cache locality, "
            "and latency scaling across concurrent inference sessions with zero unverified claims. ";

    std::vector<llama_token> base(2048);
    const int32_t n_tok = llama_tokenize(
            vocab, seed.c_str(), static_cast<int32_t>(seed.size()),
            base.data(), static_cast<int32_t>(base.size()), true, false);
    if (n_tok <= 0) {
        std::vector<llama_token> fallback(static_cast<size_t>(k_prefix), llama_vocab_bos(vocab));
        return fallback;
    }
    base.resize(static_cast<size_t>(n_tok));

    std::vector<llama_token> out;
    out.reserve(static_cast<size_t>(k_prefix));
    while (static_cast<int32_t>(out.size()) < k_prefix) {
        const size_t start = out.empty() ? 0u : 1u; // avoid duplicating BOS inside sequence
        for (size_t i = start; i < base.size() && static_cast<int32_t>(out.size()) < k_prefix; ++i) {
            out.push_back(base[i]);
        }
    }
    return out;
}

int32_t prefill_sequence(
        llama_context * ctx,
        llama_seq_id    seq_id,
        const std::vector<llama_token> & tokens,
        uint32_t        n_batch) {
    const int32_t total = static_cast<int32_t>(tokens.size());
    const int32_t step_max = static_cast<int32_t>(std::max<uint32_t>(1u, n_batch));
    llama_batch batch = llama_batch_init(step_max, 0, 1);
    for (int32_t off = 0; off < total; off += step_max) {
        const int32_t chunk = std::min(step_max, total - off);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i]     = tokens[static_cast<size_t>(off + i)];
            batch.pos[i]       = static_cast<llama_pos>(off + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_id;
            batch.logits[i]    = (off + i == total - 1) ? 1 : 0;
        }
        const int32_t rc = llama_decode(ctx, batch);
        if (rc != 0) {
            llama_batch_free(batch);
            return rc < 0 ? rc : (-10 - rc);
        }
    }
    llama_batch_free(batch);
    return 0;
}

bool run_abi_v4_contract(const Options & opts) {
    const int32_t abi = cyber_llama_ext_abi_version();
    const bool abi_ok = (abi == 4);

    // Verify all 16 exported cyber_llama_* symbols are resolvable dynamically.
    static constexpr const char * kSymbols[16] = {
        "cyber_llama_ext_abi_version",
        "cyber_llama_probe_vulkan_vram",
        "cyber_llama_eval_soft_prefix_gpu",
        "cyber_llama_apply_latent_perturbation",
        "cyber_llama_spectral_entropy_logits",
        "cyber_llama_kv_compress_snapshot",
        "cyber_llama_kv_restore_snapshot",
        "cyber_llama_kv_health_telemetry",
        "cyber_llama_sample_basin_escape",
        "cyber_llama_configure_fast_vulkan_params",
        "cyber_llama_probe_cpu_ccx_topology",
        "cyber_llama_apply_ccx_thread_pinning",
        "cyber_llama_configure_hpc_context",
        "cyber_llama_configure_parallel_hpc",
        "cyber_llama_fork_shared_prefix",
        "cyber_llama_batched_parallel_decode"
    };
    int32_t symbols_resolved = 0;
    for (const char * sym : kSymbols) {
        if (::dlsym(RTLD_DEFAULT, sym) != nullptr) {
            ++symbols_resolved;
        }
    }

    uint32_t phys = 0, logical = 0, ccx = 0, l3_kib = 0;
    const int32_t topo_rc = cyber_llama_probe_cpu_ccx_topology(&phys, &logical, &ccx, &l3_kib);

    // Negative / boundary tests for cyber_llama_configure_parallel_hpc.
    llama_context_params cp = llama_context_default_params();
    const bool cfg_null_rej   = cyber_llama_configure_parallel_hpc(nullptr, 8192, 512, 512, 4, 1, 1, 1, 1, 8) < 0;
    const bool cfg_nctx_rej   = cyber_llama_configure_parallel_hpc(&cp, 0, 512, 512, 4, 1, 1, 1, 1, 8) < 0;
    const bool cfg_nb_rej     = cyber_llama_configure_parallel_hpc(&cp, 8192, 0, 0, 4, 1, 1, 1, 1, 8) < 0;
    const bool cfg_ub_rej     = cyber_llama_configure_parallel_hpc(&cp, 8192, 256, 512, 4, 1, 1, 1, 1, 8) < 0;
    const bool cfg_nseq_rej   = cyber_llama_configure_parallel_hpc(&cp, 8192, 512, 512, 0, 1, 1, 1, 1, 8) < 0;
    const bool cfg_thr_rej    = cyber_llama_configure_parallel_hpc(&cp, 8192, 512, 512, 4, 1, 1, 1, 1, 0) < 0;

    // Differential sensitivity on configure_parallel_hpc flags (ON vs OFF).
    const int32_t cfg_on_rc = cyber_llama_configure_parallel_hpc(&cp, 8192, 512, 256, 8, 1, 1, 1, 1, 4);
    const bool cfg_on_ok = (cfg_on_rc == 0) &&
            cp.n_ctx == 8192 && cp.n_batch == 512 && cp.n_ubatch == 256 &&
            cp.n_seq_max == 8 && cp.n_threads == 4 && cp.n_threads_batch == 4 &&
            cp.kv_unified == true && cp.swa_full == true &&
            cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED &&
            cp.offload_kqv == true && cp.op_offload == true &&
            cp.type_k == GGML_TYPE_Q8_0 && cp.type_v == GGML_TYPE_Q8_0;

    const int32_t cfg_off_rc = cyber_llama_configure_parallel_hpc(&cp, 4096, 256, 128, 2, 0, 0, 0, 0, 8);
    const bool cfg_off_ok = (cfg_off_rc == 0) &&
            cp.n_ctx == 4096 && cp.n_batch == 256 && cp.n_ubatch == 128 &&
            cp.n_seq_max == 2 && cp.n_threads == 8 && cp.n_threads_batch == 8 &&
            cp.kv_unified == false && cp.swa_full == false &&
            cp.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED &&
            cp.offload_kqv == true && cp.op_offload == true &&
            cp.type_k == GGML_TYPE_F16 && cp.type_v == GGML_TYPE_F16;

    // Null context checks for fork & batched decode.
    const llama_seq_id dummy_s[2] = {0, 1};
    const llama_token  dummy_t[2] = {1, 2};
    const llama_pos    dummy_p[2] = {0, 0};
    const bool fork_null_rej = cyber_llama_fork_shared_prefix(nullptr, 0, 1, 0, 16) < 0;
    const bool bdec_null_rej = cyber_llama_batched_parallel_decode(nullptr, dummy_s, dummy_t, dummy_p, 2) < 0;

    uint64_t vram_total = 0, vram_free = 0;
    const int32_t vram_rc = cyber_llama_probe_vulkan_vram(&vram_total, &vram_free);

    const bool all_ok = abi_ok && symbols_resolved == 16 && topo_rc == 0 &&
            cfg_null_rej && cfg_nctx_rej && cfg_nb_rej && cfg_ub_rej && cfg_nseq_rej && cfg_thr_rej &&
            cfg_on_ok && cfg_off_ok && fork_null_rej && bdec_null_rej && vram_rc == 0;

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"abi_v4_contract\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"status\":\"" << (all_ok ? "OK" : "FAIL") << "\""
        << ",\"abi_version\":" << abi
        << ",\"exported_symbols_resolved\":" << symbols_resolved
        << ",\"topo_rc\":" << topo_rc
        << ",\"phys_cores\":" << phys
        << ",\"logical_threads\":" << logical
        << ",\"ccx_count\":" << ccx
        << ",\"l3_kib_per_ccx\":" << l3_kib
        << ",\"cfg_null_rejected\":" << (cfg_null_rej ? "true" : "false")
        << ",\"cfg_nctx_zero_rejected\":" << (cfg_nctx_rej ? "true" : "false")
        << ",\"cfg_nbatch_zero_rejected\":" << (cfg_nb_rej ? "true" : "false")
        << ",\"cfg_ubatch_gt_batch_rejected\":" << (cfg_ub_rej ? "true" : "false")
        << ",\"cfg_nseq_zero_rejected\":" << (cfg_nseq_rej ? "true" : "false")
        << ",\"cfg_threads_zero_rejected\":" << (cfg_thr_rej ? "true" : "false")
        << ",\"cfg_differential_on_ok\":" << (cfg_on_ok ? "true" : "false")
        << ",\"cfg_differential_off_ok\":" << (cfg_off_ok ? "true" : "false")
        << ",\"fork_null_rejected\":" << (fork_null_rej ? "true" : "false")
        << ",\"bdec_null_rejected\":" << (bdec_null_rej ? "true" : "false")
        << ",\"vram_probe_rc\":" << vram_rc
        << ",\"vram_total_bytes\":" << vram_total
        << ",\"vram_free_bytes\":" << vram_free
        << ",\"live_model_contract\":\"NODATA:model-not-loaded\""
        << ",\"model_loaded\":false"
        << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << "}";

    if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
        return false;
    }
    return all_ok;
}

bool run_ctx_negative_checks(llama_context * ctx, uint32_t n_seq_max, uint32_t n_batch,
                             bool & out_fork_self_rej,
                             bool & out_fork_oob_rej,
                             bool & out_fork_empty_rej,
                             bool & out_bdec_dup_rej,
                             bool & out_bdec_neg_rej,
                             bool & out_bdec_overbatch_rej) {
    out_fork_self_rej  = cyber_llama_fork_shared_prefix(ctx, 0, 0, 0, 16) < 0;
    out_fork_oob_rej   = cyber_llama_fork_shared_prefix(ctx, 0, static_cast<llama_seq_id>(n_seq_max), 0, 16) < 0;
    out_fork_empty_rej = cyber_llama_fork_shared_prefix(ctx, 0, (n_seq_max > 1 ? 1 : 0), 16, 16) < 0;

    if (n_seq_max >= 2) {
        const llama_seq_id dup_s[2] = {0, 0};
        const llama_token  toks[2]  = {1, 1};
        const llama_pos    pos[2]   = {0, 0};
        out_bdec_dup_rej = cyber_llama_batched_parallel_decode(ctx, dup_s, toks, pos, 2) < 0;
    } else {
        out_bdec_dup_rej = true;
    }
    const llama_seq_id neg_s[1] = {-1};
    const llama_token  tok1[1]  = {1};
    const llama_pos    pos1[1]  = {0};
    out_bdec_neg_rej = cyber_llama_batched_parallel_decode(ctx, neg_s, tok1, pos1, 1) < 0;

    const int32_t over = static_cast<int32_t>(n_batch) + 1;
    std::vector<llama_seq_id> ov_s(static_cast<size_t>(over), 0);
    std::vector<llama_token>  ov_t(static_cast<size_t>(over), 1);
    std::vector<llama_pos>    ov_p(static_cast<size_t>(over), 0);
    out_bdec_overbatch_rej = cyber_llama_batched_parallel_decode(ctx, ov_s.data(), ov_t.data(), ov_p.data(), over) < 0;

    return out_fork_self_rej && out_fork_oob_rej && out_fork_empty_rej &&
           out_bdec_dup_rej && out_bdec_neg_rej && out_bdec_overbatch_rej;
}

struct ParallelRunResult {
    bool        ok = false;
    std::string error;
    double      prefix_prefill_us = 0.0;
    double      fork_total_us = 0.0;
    double      unshared_prefill_total_us = 0.0;
    double      prefill_speedup_vs_unshared = 0.0;
    double      decode_total_ms = 0.0;
    double      agg_decode_tok_s = 0.0;
    double      per_session_tok_s = 0.0;
    double      fork_src_max_logit_diff = 0.0;
    bool        fork_src_argmax_match = true;
    int64_t     nan_inf_count = 0;
    uint32_t    n_ctx_actual = 0;
    uint64_t    state_bytes_seq0 = 0;
    uint64_t    vram_total_bytes = 0;
    uint64_t    vram_free_after_bytes = 0;
    int32_t     flash_attn_active = 0;
    // KV capacity plan (see plan_kv_capacity): n_ctx is a TOTAL context across
    // sequences, so a sweep config can be infeasible even though the GPU is fine.
    uint32_t    n_ctx_requested = 0;
    uint32_t    n_ctx_effective = 0;
    uint32_t    n_ctx_control_effective = 0;
    uint32_t    kv_cells_per_seq = 0;
    uint32_t    kv_main_need_cells = 0;
    uint32_t    kv_control_need_cells = 0;
    bool        n_ctx_autosized = false;
    bool        main_fits_at_requested = true;
    bool        control_fits_at_requested = true;
    std::string unshared_control_status = "not-run";
    std::vector<llama_token> last_tokens;
    bool        neg_checks_ok = false;
    bool        fork_self_rej = false;
    bool        fork_oob_rej = false;
    bool        fork_empty_rej = false;
    bool        bdec_dup_rej = false;
    bool        bdec_neg_rej = false;
    bool        bdec_overbatch_rej = false;
    bool        kvu0_partial_fork_rej = true;
    std::string fork_mode;
};

// -----------------------------------------------------------------------------
// KV capacity planning for the parallel sweeps.
//
// llama semantics: n_ctx is the TOTAL context across sequences, not a per-seq
// budget. With kv_unified there is a single stream of n_ctx cells shared by all
// sequences (llama_context::n_ctx_seq == n_ctx). Without it, n_ctx is split
// across n_seq_max streams: n_ctx_seq = pad256(n_ctx / n_seq_max) cells each
// (src/llama-context.cpp, llama_kv_cache ctor n_stream = unified ? 1 : n_seq_max).
//
// If a stream cannot hold the cells a run will append, llama_decode returns 1
// ("failed to find a memory slot", src/llama-context.cpp) and the extension
// encodes that as -10 - 1 = -11. That is a capacity limit, not a GPU crash:
// the process keeps running and emits the row. The sweeps therefore size each
// context from the workload (n_ctx is a floor) and record requested vs
// effective n_ctx so an infeasible config is never reported as a backend FAIL.
// -----------------------------------------------------------------------------
static uint32_t pad_up_256(uint32_t v) {
    return (v + 255u) & ~255u;
}

// Cells available per stream, matching llama_context init exactly.
static uint32_t kv_cells_per_stream(uint32_t n_ctx, int32_t P, int32_t kv_unified) {
    const uint32_t n_ctx_padded = pad_up_256(n_ctx);
    if (kv_unified) {
        return n_ctx_padded;
    }
    const uint32_t n_seq = static_cast<uint32_t>(std::max(1, P));
    return pad_up_256(n_ctx_padded / n_seq);
}

// Cells the main path appends: shared prefix + decode growth (unified counts
// P new cells per step in the single stream; non-unified grows each stream by
// one cell per step).
static uint32_t kv_main_need_cells(int32_t P, int32_t k_prefix, int32_t n_decode, int32_t kv_unified) {
    const uint32_t p  = static_cast<uint32_t>(std::max(1, P));
    const uint32_t kp = static_cast<uint32_t>(std::max(0, k_prefix));
    const uint32_t nd = static_cast<uint32_t>(std::max(0, n_decode));
    return kv_unified ? (kp + p * nd) : (kp + nd);
}

// Cells the unshared matched control appends: P independent prefixes.
static uint32_t kv_control_need_cells(int32_t P, int32_t k_prefix, int32_t kv_unified) {
    const uint32_t p  = static_cast<uint32_t>(std::max(1, P));
    const uint32_t kp = static_cast<uint32_t>(std::max(0, k_prefix));
    return kv_unified ? (p * kp) : kp;
}

// Smallest n_ctx whose per-stream cells cover need_cells.
static uint32_t kv_min_n_ctx(uint32_t need_cells, int32_t P, int32_t kv_unified) {
    if (kv_unified) {
        return pad_up_256(need_cells);
    }
    return static_cast<uint32_t>(std::max(1, P)) * pad_up_256(need_cells);
}

struct KvCapacityPlan {
    uint32_t n_ctx_requested = 0;
    uint32_t n_ctx_main = 0;
    uint32_t n_ctx_control = 0;
    uint32_t cells_per_seq_main = 0;
    uint32_t cells_per_seq_control = 0;
    uint32_t main_need_cells = 0;
    uint32_t control_need_cells = 0;
    bool     main_fits_at_requested = true;
    bool     control_fits_at_requested = true;
    bool     autosized = false;
    bool     main_fits = false;
    bool     control_fits = false;
};

static KvCapacityPlan plan_kv_capacity(
        uint32_t n_ctx_requested,
        int32_t  P,
        int32_t  k_prefix,
        int32_t  n_decode,
        int32_t  kv_unified) {
    KvCapacityPlan plan;
    plan.n_ctx_requested       = n_ctx_requested;
    plan.main_need_cells       = kv_main_need_cells(P, k_prefix, n_decode, kv_unified);
    plan.control_need_cells    = kv_control_need_cells(P, k_prefix, kv_unified);
    plan.main_fits_at_requested =
            kv_cells_per_stream(n_ctx_requested, P, kv_unified) >= plan.main_need_cells;
    plan.control_fits_at_requested =
            kv_cells_per_stream(n_ctx_requested, P, kv_unified) >= plan.control_need_cells;
    plan.n_ctx_main    = std::max(n_ctx_requested, kv_min_n_ctx(plan.main_need_cells, P, kv_unified));
    plan.n_ctx_control = std::max(plan.n_ctx_main,  kv_min_n_ctx(plan.control_need_cells, P, kv_unified));
    plan.cells_per_seq_main    = kv_cells_per_stream(plan.n_ctx_main, P, kv_unified);
    plan.cells_per_seq_control = kv_cells_per_stream(plan.n_ctx_control, P, kv_unified);
    plan.main_fits    = plan.cells_per_seq_main >= plan.main_need_cells;
    plan.control_fits = plan.cells_per_seq_control >= plan.control_need_cells;
    plan.autosized    = (plan.n_ctx_main != n_ctx_requested) ||
                        (plan.n_ctx_control != n_ctx_requested);
    return plan;
}

// Human-readable note for the extension's -10-rc encoding of llama_decode
// return codes. -11 == rc 1 == no KV slot (the only non-zero positive code).
static const char * decode_rc_note(int32_t rc) {
    return rc == -11 ? " (kv_no_slot: llama_decode returned 1)" : "";
}

ParallelRunResult run_parallel_benchmark(
        llama_model * model,
        const std::vector<llama_token> & prefix_tokens,
        int32_t P,
        const Options & opts,
        bool run_unshared_control,
        bool run_neg_checks) {
    ParallelRunResult res;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t k_prefix = static_cast<int32_t>(prefix_tokens.size());

    // 1. Forked Zone-A prefix + continuous batched parallel decode.
    // Size both contexts from the workload: n_ctx is a floor, never a silent
    // capacity trap. The plan is recorded in the row.
    const KvCapacityPlan plan = plan_kv_capacity(
            opts.n_ctx, P, k_prefix, opts.n_decode, opts.kv_unified);
    res.n_ctx_requested          = plan.n_ctx_requested;
    res.n_ctx_effective          = plan.n_ctx_main;
    res.n_ctx_control_effective  = plan.n_ctx_control;
    res.kv_cells_per_seq         = plan.cells_per_seq_main;
    res.kv_main_need_cells       = plan.main_need_cells;
    res.kv_control_need_cells    = plan.control_need_cells;
    res.n_ctx_autosized          = plan.autosized;
    res.main_fits_at_requested   = plan.main_fits_at_requested;
    res.control_fits_at_requested = plan.control_fits_at_requested;
    if (!plan.main_fits) {
        res.error = "NODATA:kv-capacity-main:need=" + std::to_string(plan.main_need_cells) +
                    ":cells=" + std::to_string(plan.cells_per_seq_main);
        return res;
    }

    llama_context_params cparams = llama_context_default_params();
    const int32_t cfg_rc = cyber_llama_configure_parallel_hpc(
            &cparams,
            plan.n_ctx_main,
            opts.n_batch,
            opts.n_ubatch,
            static_cast<uint32_t>(P),
            opts.use_q8_kv,
            opts.use_flash_attn,
            opts.kv_unified,
            opts.swa_full,
            opts.n_threads_phys);
    if (cfg_rc != 0) {
        res.error = "configure_parallel_hpc_failed:" + std::to_string(cfg_rc);
        return res;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        res.error = "llama_init_from_model_failed";
        return res;
    }

    // Capture capacity/VRAM/FA telemetry up front so a later decode failure
    // still reports the real context instead of zeroed defaults.
    cyber_llama_kv_health_telemetry(
            ctx,
            &res.n_ctx_actual,
            &res.state_bytes_seq0,
            &res.vram_total_bytes,
            &res.vram_free_after_bytes,
            &res.flash_attn_active);

    if (run_neg_checks) {
        res.neg_checks_ok = run_ctx_negative_checks(
                ctx, static_cast<uint32_t>(P), opts.n_batch,
                res.fork_self_rej, res.fork_oob_rej, res.fork_empty_rej,
                res.bdec_dup_rej, res.bdec_neg_rej, res.bdec_overbatch_rej);
    } else {
        res.neg_checks_ok = true;
    }

    // Prefill shared Zone-A prefix on seq 0.
    const auto t_pf0 = SteadyClock::now();
    const int32_t pf_rc = prefill_sequence(ctx, 0, prefix_tokens, opts.n_batch);
    const auto t_pf1 = SteadyClock::now();
    if (pf_rc != 0) {
        res.error = "prefill_seq0_failed:" + std::to_string(pf_rc);
        llama_free(ctx);
        return res;
    }
    res.prefix_prefill_us = elapsed_us(t_pf0, t_pf1);

    llama_token seed_tok = 0;
    check_logits_and_argmax(llama_get_logits_ith(ctx, -1), n_vocab, res.nan_inf_count, seed_tok);

    // Zero-copy Zone-A prefix fork for seq 1..P-1.
    // When kv_unified=0, llama_kv_cache::seq_cp only supports full-buffer cross-stream copy
    // (p0=0, p1=-1); verify partial fork fails closed (-5) instead of aborting.
    const bool use_full_fork = (opts.kv_unified == 0);
    res.fork_mode = use_full_fork ? "cross_stream_full" : "zero_copy_partial";
    if (use_full_fork && P > 1) {
        const int32_t partial_rc = cyber_llama_fork_shared_prefix(ctx, 0, 1, 0, k_prefix);
        res.kvu0_partial_fork_rej = (partial_rc == -5);
    }

    const llama_pos fork_p1 = use_full_fork ? static_cast<llama_pos>(-1) : static_cast<llama_pos>(k_prefix);
    const auto t_fk0 = SteadyClock::now();
    for (int32_t s = 1; s < P; ++s) {
        const int32_t fk_rc = cyber_llama_fork_shared_prefix(ctx, 0, static_cast<llama_seq_id>(s), 0, fork_p1);
        if (fk_rc != 0) {
            res.error = "fork_failed_seq_" + std::to_string(s) + ":" + std::to_string(fk_rc);
            llama_free(ctx);
            return res;
        }
    }
    const auto t_fk1 = SteadyClock::now();
    res.fork_total_us = (P > 1) ? elapsed_us(t_fk0, t_fk1) : 0.0;

    // Continuous batched parallel decode: P sessions x n_decode steps.
    std::vector<llama_seq_id> seq_ids(static_cast<size_t>(P));
    std::vector<llama_token>  cur_tokens(static_cast<size_t>(P), seed_tok);
    std::vector<llama_pos>    cur_pos(static_cast<size_t>(P), static_cast<llama_pos>(k_prefix));
    for (int32_t s = 0; s < P; ++s) {
        seq_ids[static_cast<size_t>(s)] = static_cast<llama_seq_id>(s);
    }

    std::vector<float> ref_step0_logits;
    llama_token ref_step0_tok = 0;

    const auto t_dec0 = SteadyClock::now();
    for (int32_t step = 0; step < opts.n_decode; ++step) {
        const int32_t rc = cyber_llama_batched_parallel_decode(
                ctx, seq_ids.data(), cur_tokens.data(), cur_pos.data(), P);
        if (rc != 0) {
            res.error = "batched_decode_failed_step_" + std::to_string(step) + ":" +
                        std::to_string(rc) + decode_rc_note(rc);
            llama_free(ctx);
            return res;
        }

        for (int32_t s = 0; s < P; ++s) {
            const float * logits = llama_get_logits_ith(ctx, s);
            llama_token next_tok = 0;
            check_logits_and_argmax(logits, n_vocab, res.nan_inf_count, next_tok);

            if (step == 0 && logits) {
                if (s == 0) {
                    ref_step0_logits.assign(logits, logits + n_vocab);
                    ref_step0_tok = next_tok;
                } else if (!ref_step0_logits.empty()) {
                    const double d = max_abs_logit_diff(ref_step0_logits.data(), logits, n_vocab);
                    if (d > res.fork_src_max_logit_diff) {
                        res.fork_src_max_logit_diff = d;
                    }
                    if (next_tok != ref_step0_tok) {
                        res.fork_src_argmax_match = false;
                    }
                }
            }

            cur_tokens[static_cast<size_t>(s)] = next_tok;
            cur_pos[static_cast<size_t>(s)] += 1;
        }
    }
    const auto t_dec1 = SteadyClock::now();

    res.decode_total_ms   = elapsed_us(t_dec0, t_dec1) / 1000.0;
    const double total_s  = std::max(1e-9, res.decode_total_ms / 1000.0);
    const double tot_tok  = static_cast<double>(P) * static_cast<double>(opts.n_decode);
    res.agg_decode_tok_s  = tot_tok / total_s;
    res.per_session_tok_s = static_cast<double>(opts.n_decode) / total_s;
    res.last_tokens       = cur_tokens;

    cyber_llama_kv_health_telemetry(
            ctx,
            &res.n_ctx_actual,
            &res.state_bytes_seq0,
            &res.vram_total_bytes,
            &res.vram_free_after_bytes,
            &res.flash_attn_active);

    llama_free(ctx);

    // 2. Matched control: unshared independent prefill for all P sessions (no fork_shared_prefix).
    // The control materializes P independent prefixes, so it needs its own (larger) n_ctx.
    if (run_unshared_control) {
        if (!plan.control_fits) {
            res.unshared_control_status = "NODATA:kv-capacity-unshared-control";
        } else {
            llama_context_params cparams_ctl = llama_context_default_params();
            const int32_t cfg_ctl_rc = cyber_llama_configure_parallel_hpc(
                    &cparams_ctl,
                    plan.n_ctx_control,
                    opts.n_batch,
                    opts.n_ubatch,
                    static_cast<uint32_t>(P),
                    opts.use_q8_kv,
                    opts.use_flash_attn,
                    opts.kv_unified,
                    opts.swa_full,
                    opts.n_threads_phys);
            llama_context * uctx = (cfg_ctl_rc == 0) ? llama_init_from_model(model, cparams_ctl) : nullptr;
            if (!uctx) {
                res.unshared_control_status = "FAIL:unshared-control-init";
                res.error = "unshared_control_init_failed";
                return res;
            }
            res.unshared_control_status = "OK";
            const auto t_u0 = SteadyClock::now();
            for (int32_t s = 0; s < P; ++s) {
                const int32_t rc = prefill_sequence(uctx, static_cast<llama_seq_id>(s), prefix_tokens, opts.n_batch);
                if (rc != 0) {
                    res.unshared_control_status = "FAIL:unshared-prefill";
                    res.error = "unshared_prefill_failed_seq_" + std::to_string(s) + ":" +
                                std::to_string(rc) + decode_rc_note(rc);
                    llama_free(uctx);
                    return res;
                }
            }
            const auto t_u1 = SteadyClock::now();
            res.unshared_prefill_total_us = elapsed_us(t_u0, t_u1);
            const double forked_total_us = res.prefix_prefill_us + res.fork_total_us;
            res.prefill_speedup_vs_unshared =
                    (forked_total_us > 0.0) ? (res.unshared_prefill_total_us / forked_total_us) : 0.0;
            llama_free(uctx);
        }
    }

    res.ok = (res.nan_inf_count == 0) && res.neg_checks_ok && res.kvu0_partial_fork_rej;
    if (!res.ok && res.error.empty()) {
        if (res.nan_inf_count > 0) {
            res.error = "non_finite_logits:" + std::to_string(res.nan_inf_count);
        } else if (!res.kvu0_partial_fork_rej) {
            res.error = "kvu0_partial_fork_not_rejected";
        } else {
            res.error = "ctx_negative_checks_failed";
        }
    }
    return res;
}

std::string tokens_json_array(const std::vector<llama_token> & toks) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0) oss << ",";
        oss << toks[i];
    }
    oss << "]";
    return oss.str();
}

std::string format_sweep_row(
        const std::string & sweep_name,
        const std::string & config_name,
        const std::string & env_tag,
        int32_t P,
        const Options & opts,
        const ParallelRunResult & r) {
    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"" << json_escape(sweep_name) << "\""
        << ",\"config\":\"" << json_escape(config_name) << "\""
        << ",\"env_tag\":\"" << json_escape(env_tag) << "\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"status\":\"" << (r.ok ? "OK" : "FAIL") << "\""
        << ",\"parallel_sessions\":" << P
        << ",\"n_ctx\":" << opts.n_ctx
        << ",\"n_ctx_actual\":" << r.n_ctx_actual
        << ",\"n_ctx_effective\":" << r.n_ctx_effective
        << ",\"n_ctx_control_effective\":" << r.n_ctx_control_effective
        << ",\"n_ctx_autosized\":" << (r.n_ctx_autosized ? "true" : "false")
        << ",\"kv_cells_per_seq\":" << r.kv_cells_per_seq
        << ",\"kv_main_need_cells\":" << r.kv_main_need_cells
        << ",\"kv_control_need_cells\":" << r.kv_control_need_cells
        << ",\"main_fits_at_requested\":" << (r.main_fits_at_requested ? "true" : "false")
        << ",\"control_fits_at_requested\":" << (r.control_fits_at_requested ? "true" : "false")
        << ",\"unshared_control_status\":\"" << json_escape(r.unshared_control_status) << "\""
        << ",\"n_batch\":" << opts.n_batch
        << ",\"n_ubatch\":" << opts.n_ubatch
        << ",\"k_prefix\":" << opts.k_prefix
        << ",\"n_decode\":" << opts.n_decode
        << ",\"kv_type\":\"" << (opts.use_q8_kv ? "q8_0" : "f16") << "\""
        << ",\"flash_attn\":" << opts.use_flash_attn
        << ",\"flash_attn_active\":" << r.flash_attn_active
        << ",\"kv_unified\":" << opts.kv_unified
        << ",\"swa_full\":" << opts.swa_full
        << ",\"fork_mode\":\"" << json_escape(r.fork_mode) << "\""
        << ",\"kvu0_partial_fork_rejected\":" << (r.kvu0_partial_fork_rej ? "true" : "false")
        << ",\"n_threads\":" << opts.n_threads_phys
        << ",\"prefix_prefill_us\":" << fmt_double(r.prefix_prefill_us)
        << ",\"fork_total_us\":" << fmt_double(r.fork_total_us)
        << ",\"unshared_prefill_total_us\":" << fmt_double(r.unshared_prefill_total_us)
        << ",\"prefill_speedup_vs_unshared\":" << fmt_double(r.prefill_speedup_vs_unshared)
        << ",\"decode_total_ms\":" << fmt_double(r.decode_total_ms)
        << ",\"agg_decode_tok_s\":" << fmt_double(r.agg_decode_tok_s)
        << ",\"per_session_tok_s\":" << fmt_double(r.per_session_tok_s)
        << ",\"fork_src_max_logit_diff\":" << fmt_double(r.fork_src_max_logit_diff)
        << ",\"fork_src_argmax_match\":" << (r.fork_src_argmax_match ? "true" : "false")
        << ",\"nan_inf_count\":" << r.nan_inf_count
        << ",\"kv_state_bytes_seq0\":" << r.state_bytes_seq0
        << ",\"vram_total_bytes\":" << r.vram_total_bytes
        << ",\"vram_free_after_bytes\":" << r.vram_free_after_bytes
        << ",\"last_tokens\":" << tokens_json_array(r.last_tokens)
        << ",\"neg_checks_ok\":" << (r.neg_checks_ok ? "true" : "false")
        << ",\"error\":\"" << json_escape(r.error) << "\""
        << "}";
    return seal_jsonl_row(oss.str());
}

int spawn_sweep_f_child(
        const std::string & self_exe,
        const Options & opts,
        const std::string & label,
        const std::string & env_tag,
        int32_t kv_unified,
        const std::vector<std::pair<std::string, std::string>> & vk_env) {
    pid_t pid = ::fork();
    if (pid < 0) {
        std::cerr << "ERROR: fork() failed for " << label << "\n";
        return -1;
    }
    if (pid == 0) {
        // Clear any inherited Vulkan knobs before applying exact child env.
        ::unsetenv("GGML_VK_DISABLE_FUSION");
        ::unsetenv("GGML_VK_ENABLE_MEMORY_PRIORITY");
        ::unsetenv("GGML_VK_ASYNC_USE_TRANSFER_QUEUE");
        ::setenv("GGML_VK_VISIBLE_DEVICES", "0", 1);
        for (const auto & kv : vk_env) {
            ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }

        const std::string n_ctx_s = std::to_string(opts.n_ctx);
        const std::string k_pref_s = std::to_string(opts.k_prefix);
        const std::string n_dec_s = std::to_string(opts.n_decode);
        const std::string kvu_s = std::to_string(kv_unified);
        std::vector<const char *> args = {
            self_exe.c_str(),
            "--mode", "sweep-f-single",
            "--model", opts.model_path.c_str(),
            "--label", label.c_str(),
            "--env-tag", env_tag.c_str(),
            "--kv-unified", kvu_s.c_str(),
            "--p", "4",
            "--n-ctx", n_ctx_s.c_str(),
            "--k-prefix", k_pref_s.c_str(),
            "--n-decode", n_dec_s.c_str(),
        };
        if (!opts.out_jsonl.empty()) {
            args.push_back("--out-jsonl");
            args.push_back(opts.out_jsonl.c_str());
        }
        args.push_back(nullptr);
        ::execv(self_exe.c_str(), const_cast<char * const *>(args.data()));
        std::perror("execv");
        ::_exit(127);
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {}
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::cerr << "ERROR: child " << label << " exited with status " << status << "\n";
        return -1;
    }
    return 0;
}

// =============================================================================
// ABI v5 Self-Check & Receipt Emitters (Sweeps G, H, I)
// =============================================================================

int32_t prompt_lookup_draft_tokens(
        const std::vector<llama_token> & history,
        int32_t                          min_ngram,
        int32_t                          max_ngram,
        int32_t                          max_draft,
        std::vector<llama_token>       & out_draft) {
    out_draft.clear();
    const int32_t n = static_cast<int32_t>(history.size());
    if (n <= min_ngram || max_draft <= 0) {
        return 0;
    }

    int32_t best_len = 0;
    int32_t best_end = -1;
    for (int32_t i = 1; i < n; ++i) {
        int32_t match = 0;
        while (i + match < n &&
               match < max_ngram &&
               history[static_cast<size_t>(n - 1 - match)] ==
                   history[static_cast<size_t>(n - 1 - (i + match))]) {
            ++match;
        }
        if (match >= min_ngram && match > best_len) {
            best_len = match;
            best_end = n - 1 - i;
            if (best_len == max_ngram) {
                break;
            }
        }
    }
    if (best_end < 0 || best_end + 1 >= n) {
        return 0;
    }
    const int32_t start = best_end + 1;
    const int32_t emit = std::min(n - start, max_draft);
    out_draft.assign(history.begin() + start, history.begin() + start + emit);
    return emit;
}

int32_t decode_one_token(
        llama_context * ctx,
        llama_seq_id    seq_id,
        llama_token     tok,
        llama_pos       pos) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens     = 1;
    batch.token[0]     = tok;
    batch.pos[0]       = pos;
    batch.n_seq_id[0]  = 1;
    batch.seq_id[0][0] = seq_id;
    batch.logits[0]    = 1;
    const int32_t rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc;
}

bool run_abi_v5_contract(const Options & opts, bool & out_abi_ok) {
    const int32_t abi = cyber_llama_ext_abi_version();
    out_abi_ok = (abi == 5);

    static constexpr const char * kV5Symbols[7] = {
        "cyber_llama_kv_compress_ckv2",
        "cyber_llama_kv_restore_ckv2",
        "cyber_llama_speculative_verify_step",
        "cyber_llama_parallel_tree_search",
        "cyber_llama_latent_think_loop",
        "cyber_llama_wilson_plaquette_score",
        "cyber_llama_sample_basin_escape_v2"
    };

    int32_t v5_symbols_resolved = 0;
    for (const char * sym : kV5Symbols) {
        if (::dlsym(RTLD_DEFAULT, sym) != nullptr) {
            ++v5_symbols_resolved;
        }
    }

    // Fail-closed null / invalid-arg checks across all 7 v5 entry points.
    const bool neg_ckv2_comp =
            cyber_llama_kv_compress_ckv2(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr) < 0;
    const bool neg_ckv2_rest =
            cyber_llama_kv_restore_ckv2(nullptr, 0, nullptr, 0) < 0;
    const bool neg_spec =
            cyber_llama_speculative_verify_step(nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr) < 0;
    const bool neg_tree =
            cyber_llama_parallel_tree_search(nullptr, 0, 0, nullptr, 0, 0, nullptr, nullptr, nullptr, nullptr) < 0;
    const bool neg_latent =
            cyber_llama_latent_think_loop(nullptr, nullptr, 0, 0, 0, 0, 0, 0.0, nullptr, nullptr) < 0;
    const bool neg_wilson_null =
            cyber_llama_wilson_plaquette_score(nullptr, nullptr, nullptr, nullptr, 4, nullptr, nullptr) < 0;
    const float q_dummy[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    double wt = 0.0, wd = 0.0;
    const bool neg_wilson_badn =
            cyber_llama_wilson_plaquette_score(q_dummy, q_dummy, q_dummy, q_dummy, 3, &wt, &wd) < 0;
    const bool neg_basin =
            cyber_llama_sample_basin_escape_v2(
                    nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
                    0.0, 0.0, 0.0, nullptr, nullptr, nullptr, nullptr, nullptr) < 0;

    const bool all_neg_checks_ok =
            neg_ckv2_comp && neg_ckv2_rest && neg_spec && neg_tree &&
            neg_latent && neg_wilson_null && neg_wilson_badn && neg_basin;

    const bool all_ok = out_abi_ok && (v5_symbols_resolved == 7) && all_neg_checks_ok;

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"abi_v5_contract\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"abi_version\":" << abi
        << ",\"v5_symbols_resolved\":" << v5_symbols_resolved
        << ",\"all_neg_checks_ok\":" << (all_neg_checks_ok ? "true" : "false")
        << ",\"live_model_contract\":\"NODATA:model-not-loaded\""
        << ",\"model_loaded\":false"
        << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << ",\"status\":\"" << (all_ok ? "OK" : "FAIL") << "\""
        << "}";

    if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
        return false;
    }
    return all_ok;
}

bool run_sweep_g_ckv2_vs_ckv1(llama_model * model, const Options & opts) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t k_prompt = 512;
    const std::vector<llama_token> prompt = build_prefix_tokens(vocab, k_prompt);

    llama_context_params cparams = llama_context_default_params();
    if (cyber_llama_configure_parallel_hpc(
                &cparams, opts.n_ctx, opts.n_batch, opts.n_ubatch, 8u,
                opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) != 0) {
        std::cerr << "ERROR: configure_parallel_hpc failed in Sweep G\n";
        return false;
    }

    llama_context * ctx0 = llama_init_from_model(model, cparams);
    if (!ctx0) {
        std::cerr << "ERROR: llama_init_from_model failed for Sweep G baseline\n";
        return false;
    }

    if (prefill_sequence(ctx0, 0, prompt, opts.n_batch) != 0) {
        std::cerr << "ERROR: prefill failed in Sweep G\n";
        llama_free(ctx0);
        return false;
    }

    int64_t bad_logits = 0;
    llama_token seed_tok = 0;
    check_logits_and_argmax(llama_get_logits_ith(ctx0, -1), n_vocab, bad_logits, seed_tok);

    // CKV1 size-probe + timed compress.
    size_t ckv1_comp_sz = 0, ckv1_raw_sz = 0;
    double ckv1_ratio = 0.0;
    const int32_t ckv1_probe_rc = cyber_llama_kv_compress_snapshot(
            ctx0, 0, nullptr, 0, &ckv1_comp_sz, &ckv1_raw_sz, &ckv1_ratio);
    std::vector<uint8_t> ckv1_buf(ckv1_comp_sz);
    int32_t ckv1_comp_rc = -1;
    double ckv1_compress_ms = 0.0;
    if (ckv1_probe_rc == 0 && ckv1_comp_sz > 0) {
        const auto t0 = SteadyClock::now();
        ckv1_comp_rc = cyber_llama_kv_compress_snapshot(
                ctx0, 0, ckv1_buf.data(), ckv1_buf.size(), &ckv1_comp_sz, &ckv1_raw_sz, &ckv1_ratio);
        const auto t1 = SteadyClock::now();
        ckv1_compress_ms = elapsed_us(t0, t1) / 1000.0;
        ckv1_buf.resize(ckv1_comp_sz);
    }

    // CKV2 size-probe + timed compress.
    size_t ckv2_comp_sz = 0, ckv2_raw_sz = 0;
    double ckv2_ratio = 0.0;
    uint32_t ckv2_flags = 0;
    const int32_t ckv2_probe_rc = cyber_llama_kv_compress_ckv2(
            ctx0, 0, nullptr, 0, &ckv2_comp_sz, &ckv2_raw_sz, &ckv2_ratio, &ckv2_flags);
    std::vector<uint8_t> ckv2_buf(ckv2_comp_sz);
    int32_t ckv2_comp_rc = -1;
    double ckv2_compress_ms = 0.0;
    if (ckv2_probe_rc == 0 && ckv2_comp_sz > 0) {
        const auto t0 = SteadyClock::now();
        ckv2_comp_rc = cyber_llama_kv_compress_ckv2(
                ctx0, 0, ckv2_buf.data(), ckv2_buf.size(),
                &ckv2_comp_sz, &ckv2_raw_sz, &ckv2_ratio, &ckv2_flags);
        const auto t1 = SteadyClock::now();
        ckv2_compress_ms = elapsed_us(t0, t1) / 1000.0;
        ckv2_buf.resize(ckv2_comp_sz);
    }

    // Baseline 1-token decode after the 512-token prefill.
    std::vector<float> ref_logits;
    const int32_t base_dec_rc = decode_one_token(ctx0, 0, seed_tok, static_cast<llama_pos>(k_prompt));
    if (base_dec_rc == 0) {
        const float * l = llama_get_logits_ith(ctx0, -1);
        if (l) {
            ref_logits.assign(l, l + n_vocab);
        }
    }
    llama_free(ctx0);

    bool all_ok = true;

    // Row 1: CKV1 restore + single-bit tamper test in a fresh context.
    {
        bool tamper_rejected = false;
        int32_t rest_rc = -1;
        double restore_ms = 0.0;
        double max_diff = std::numeric_limits<double>::infinity();

        llama_context * ctx1 = llama_init_from_model(model, cparams);
        if (ctx1 && ckv1_comp_rc == 0 && !ckv1_buf.empty()) {
            std::vector<uint8_t> tampered = ckv1_buf;
            tampered[tampered.size() / 2] ^= 0x01u;
            tamper_rejected = (cyber_llama_kv_restore_snapshot(
                    ctx1, 0, tampered.data(), tampered.size()) < 0);

            const auto t0 = SteadyClock::now();
            rest_rc = cyber_llama_kv_restore_snapshot(
                    ctx1, 0, ckv1_buf.data(), ckv1_buf.size());
            const auto t1 = SteadyClock::now();
            restore_ms = elapsed_us(t0, t1) / 1000.0;

            if (rest_rc == 0 && !ref_logits.empty() &&
                decode_one_token(ctx1, 0, seed_tok, static_cast<llama_pos>(k_prompt)) == 0) {
                const float * l = llama_get_logits_ith(ctx1, -1);
                if (l) {
                    max_diff = max_abs_logit_diff(ref_logits.data(), l, n_vocab);
                }
            }
        }
        if (ctx1) {
            llama_free(ctx1);
        }

        const bool ok = (bad_logits == 0) && (base_dec_rc == 0) &&
                (ckv1_probe_rc == 0) && (ckv1_comp_rc == 0) && (rest_rc == 0) &&
                tamper_rejected && (ckv1_raw_sz > 0) && (ckv1_comp_sz > 0) &&
                std::isfinite(max_diff) && (max_diff == 0.0);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"G_ckv2_vs_ckv1\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"codec\":\"CKV1\""
            << ",\"raw_bytes\":" << ckv1_raw_sz
            << ",\"compressed_bytes\":" << ckv1_comp_sz
            << ",\"compression_ratio\":" << fmt_double(ckv1_ratio)
            << ",\"codec_flags\":0"
            << ",\"compress_ms\":" << fmt_double(ckv1_compress_ms)
            << ",\"restore_ms\":" << fmt_double(restore_ms)
            << ",\"restore_max_diff\":" << fmt_double(max_diff)
            << ",\"tamper_rejected\":" << (tamper_rejected ? "true" : "false")
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    // Row 2: CKV2 restore + single-bit tamper test in a fresh context.
    {
        bool tamper_rejected = false;
        int32_t rest_rc = -1;
        double restore_ms = 0.0;
        double max_diff = std::numeric_limits<double>::infinity();

        llama_context * ctx2 = llama_init_from_model(model, cparams);
        if (ctx2 && ckv2_comp_rc == 0 && !ckv2_buf.empty()) {
            std::vector<uint8_t> tampered = ckv2_buf;
            tampered[tampered.size() / 2] ^= 0x01u;
            tamper_rejected = (cyber_llama_kv_restore_ckv2(
                    ctx2, 0, tampered.data(), tampered.size()) < 0);

            const auto t0 = SteadyClock::now();
            rest_rc = cyber_llama_kv_restore_ckv2(
                    ctx2, 0, ckv2_buf.data(), ckv2_buf.size());
            const auto t1 = SteadyClock::now();
            restore_ms = elapsed_us(t0, t1) / 1000.0;

            if (rest_rc == 0 && !ref_logits.empty() &&
                decode_one_token(ctx2, 0, seed_tok, static_cast<llama_pos>(k_prompt)) == 0) {
                const float * l = llama_get_logits_ith(ctx2, -1);
                if (l) {
                    max_diff = max_abs_logit_diff(ref_logits.data(), l, n_vocab);
                }
            }
        }
        if (ctx2) {
            llama_free(ctx2);
        }

        const bool ok = (bad_logits == 0) && (base_dec_rc == 0) &&
                (ckv2_probe_rc == 0) && (ckv2_comp_rc == 0) && (rest_rc == 0) &&
                tamper_rejected && (ckv2_raw_sz > 0) && (ckv2_comp_sz > 0) &&
                std::isfinite(max_diff) && (max_diff == 0.0);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"G_ckv2_vs_ckv1\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"codec\":\"CKV2\""
            << ",\"raw_bytes\":" << ckv2_raw_sz
            << ",\"compressed_bytes\":" << ckv2_comp_sz
            << ",\"compression_ratio\":" << fmt_double(ckv2_ratio)
            << ",\"codec_flags\":" << ckv2_flags
            << ",\"compress_ms\":" << fmt_double(ckv2_compress_ms)
            << ",\"restore_ms\":" << fmt_double(restore_ms)
            << ",\"restore_max_diff\":" << fmt_double(max_diff)
            << ",\"tamper_rejected\":" << (tamper_rejected ? "true" : "false")
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    return all_ok;
}

bool run_sweep_h_beyond_ar(llama_model * model, const Options & opts) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cparams = llama_context_default_params();
    if (cyber_llama_configure_parallel_hpc(
                &cparams, opts.n_ctx, opts.n_batch, opts.n_ubatch, 8u,
                opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) != 0) {
        std::cerr << "ERROR: configure_parallel_hpc failed in Sweep H\n";
        return false;
    }

    bool all_ok = true;

    // Row 1: speculative_verify (exact greedy equivalence vs sequential AR).
    {
        const std::string pattern = " 1 2 3 4 5 6 7 8";
        std::vector<llama_token> block(64);
        int32_t n_block = llama_tokenize(
                vocab, pattern.c_str(), static_cast<int32_t>(pattern.size()),
                block.data(), static_cast<int32_t>(block.size()), false, false);
        if (n_block <= 0) {
            block.assign(8, llama_vocab_bos(vocab));
            n_block = 8;
        } else {
            block.resize(static_cast<size_t>(n_block));
        }
        while (block.size() < 8u) {
            block.push_back(block[block.size() % static_cast<size_t>(n_block)]);
        }

        // Repeat block 4 times + 2-token suffix so prompt-lookup matches prior repetition.
        std::vector<llama_token> history;
        history.push_back(llama_vocab_bos(vocab));
        for (int rep = 0; rep < 4; ++rep) {
            history.insert(history.end(), block.begin(), block.end());
        }
        history.push_back(block[0]);
        history.push_back(block[1]);

        std::vector<llama_token> looked_up;
        prompt_lookup_draft_tokens(history, 2, 5, 4, looked_up);
        if (looked_up.size() < 4u) {
            looked_up.assign(block.begin() + 2, block.begin() + 6);
        }

        std::vector<llama_token> prefix_before_anchor(history.begin(), history.end() - 1);
        const llama_pos pos_start = static_cast<llama_pos>(prefix_before_anchor.size());

        std::vector<llama_token> draft_tokens;
        draft_tokens.reserve(5);
        draft_tokens.push_back(history.back()); // anchor at pos_start
        for (size_t i = 0; i < 4u; ++i) {
            draft_tokens.push_back(looked_up[i]);
        }
        const int32_t n_draft = static_cast<int32_t>(draft_tokens.size());

        std::vector<llama_token> accepted(static_cast<size_t>(n_draft - 1), -1);
        int32_t n_accepted = 0;
        llama_token bonus_tok = -1;
        int32_t spec_rc = -1;
        double spec_us = 0.0;

        if (llama_context * ctx_spec = llama_init_from_model(model, cparams)) {
            if (prefill_sequence(ctx_spec, 0, prefix_before_anchor, opts.n_batch) == 0) {
                const auto t0 = SteadyClock::now();
                spec_rc = cyber_llama_speculative_verify_step(
                        ctx_spec, 0, pos_start, draft_tokens.data(), n_draft,
                        accepted.data(), &n_accepted, &bonus_tok);
                const auto t1 = SteadyClock::now();
                spec_us = elapsed_us(t0, t1);
            }
            llama_free(ctx_spec);
        }

        int32_t ar_rc = -1;
        double ar_us = 0.0;
        bool all_match_ar = false;
        if (spec_rc == 0) {
            if (llama_context * ctx_ar = llama_init_from_model(model, cparams)) {
                if (prefill_sequence(ctx_ar, 0, prefix_before_anchor, opts.n_batch) == 0) {
                    all_match_ar = true;
                    ar_rc = 0;
                    llama_token cur_tok = draft_tokens[0];
                    int64_t bad = 0;
                    const auto t0 = SteadyClock::now();
                    for (int32_t step = 0; step <= n_accepted; ++step) {
                        const int32_t drc = decode_one_token(
                                ctx_ar, 0, cur_tok, pos_start + static_cast<llama_pos>(step));
                        if (drc != 0) {
                            ar_rc = drc;
                            all_match_ar = false;
                            break;
                        }
                        llama_token greedy = -1;
                        if (check_logits_and_argmax(llama_get_logits_ith(ctx_ar, -1), n_vocab, bad, greedy) != 0) {
                            ar_rc = -6;
                            all_match_ar = false;
                            break;
                        }
                        if (step < n_accepted) {
                            if (greedy != accepted[static_cast<size_t>(step)]) {
                                all_match_ar = false;
                            }
                        } else if (greedy != bonus_tok) {
                            all_match_ar = false;
                        }
                        cur_tok = greedy;
                    }
                    const auto t1 = SteadyClock::now();
                    ar_us = elapsed_us(t0, t1);
                }
                llama_free(ctx_ar);
            }
        }

        const double acceptance_rate = (n_draft > 1)
                ? (static_cast<double>(n_accepted) / static_cast<double>(n_draft - 1))
                : 0.0;
        const double speedup_vs_ar = (spec_us > 0.0) ? (ar_us / spec_us) : 0.0;
        const bool ok = (spec_rc == 0) && (ar_rc == 0) && all_match_ar && (n_draft == 5);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"H_beyond_ar_speculative_and_tree\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"speculative_verify\""
            << ",\"n_draft\":" << n_draft
            << ",\"n_accepted\":" << n_accepted
            << ",\"acceptance_rate\":" << fmt_double(acceptance_rate)
            << ",\"spec_us\":" << fmt_double(spec_us)
            << ",\"ar_us\":" << fmt_double(ar_us)
            << ",\"speedup_vs_ar\":" << fmt_double(speedup_vs_ar)
            << ",\"all_match_ar\":" << (all_match_ar ? "true" : "false")
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    // Row 2: parallel_tree_search (4 branches x depth 4 vs depth=0 control).
    {
        const int32_t k_prefix = 128;
        const int32_t n_branches = 4;
        const int32_t depth = 4;
        const std::vector<llama_token> prefix = build_prefix_tokens(vocab, k_prefix);

        int32_t ctrl_rc = -1, tree_rc = -1;
        int32_t ctrl_best = -1, ctrl_n_best = -1;
        double baseline_score = 0.0;
        int32_t best_branch = -1, n_best_tokens = 0;
        double branch_scores[n_branches] = {};
        llama_token best_tokens[depth] = {};
        double tree_ms = 0.0;
        int64_t nan_inf_count = 0;

        if (llama_context * ctx_tree = llama_init_from_model(model, cparams)) {
            if (prefill_sequence(ctx_tree, 0, prefix, opts.n_batch) == 0) {
                llama_token branch_roots[n_branches] = {0, 1, 2, 3};
                if (const float * l = llama_get_logits_ith(ctx_tree, -1)) {
                    std::vector<std::pair<float, llama_token>> top;
                    top.reserve(static_cast<size_t>(n_vocab));
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        if (std::isfinite(l[v])) {
                            top.emplace_back(l[v], static_cast<llama_token>(v));
                        }
                    }
                    if (top.size() >= static_cast<size_t>(n_branches)) {
                        std::partial_sort(
                                top.begin(), top.begin() + n_branches, top.end(),
                                [](const auto & a, const auto & b) { return a.first > b.first; });
                        for (int32_t b = 0; b < n_branches; ++b) {
                            branch_roots[b] = top[static_cast<size_t>(b)].second;
                        }
                    }
                }

                // Matched control: n_branches=1, depth=0.
                ctrl_rc = cyber_llama_parallel_tree_search(
                        ctx_tree, 0, k_prefix, branch_roots, 1, 0,
                        &ctrl_best, &baseline_score, nullptr, &ctrl_n_best);

                const auto t0 = SteadyClock::now();
                tree_rc = cyber_llama_parallel_tree_search(
                        ctx_tree, 0, k_prefix, branch_roots, n_branches, depth,
                        &best_branch, branch_scores, best_tokens, &n_best_tokens);
                const auto t1 = SteadyClock::now();
                tree_ms = elapsed_us(t0, t1) / 1000.0;
            }
            llama_free(ctx_tree);
        }

        if (!std::isfinite(baseline_score)) {
            ++nan_inf_count;
        }
        for (int32_t b = 0; b < n_branches; ++b) {
            if (!std::isfinite(branch_scores[b])) {
                ++nan_inf_count;
            }
        }
        const double best_branch_score =
                (best_branch >= 0 && best_branch < n_branches)
                        ? branch_scores[best_branch]
                        : std::numeric_limits<double>::quiet_NaN();
        if (!std::isfinite(best_branch_score)) {
            ++nan_inf_count;
        }

        const bool ok = (ctrl_rc == 0) && (tree_rc == 0) && (nan_inf_count == 0) &&
                (ctrl_n_best == 0) && (n_best_tokens == depth) &&
                (best_branch >= 0 && best_branch < n_branches);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"H_beyond_ar_speculative_and_tree\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"parallel_tree_search\""
            << ",\"n_branches\":" << n_branches
            << ",\"depth\":" << depth
            << ",\"best_branch\":" << best_branch
            << ",\"best_branch_score\":" << fmt_double(best_branch_score)
            << ",\"baseline_score\":" << fmt_double(baseline_score)
            << ",\"tree_ms\":" << fmt_double(tree_ms)
            << ",\"nan_inf_count\":" << nan_inf_count
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    // Row 3: latent_think_loop (max_steps=3 vs max_steps=0 control).
    {
        const int32_t n_embd = llama_model_n_embd(model);
        const int32_t max_steps = 3;
        const double target_rms = 0.05;
        std::vector<float> init_delta(static_cast<size_t>(std::max<int32_t>(0, n_embd)), 0.0f);
        for (size_t i = 0; i < init_delta.size(); ++i) {
            init_delta[i] = static_cast<float>(0.2 * std::sin(static_cast<double>(i) * 0.13 + 0.37));
        }

        int32_t ctrl_rc = -1, lat_rc = -1;
        double ctrl_rho = -1.0, contraction_rho = 0.0;
        int32_t ctrl_steps_taken = -1, steps_taken = 0;

        if (n_embd > 0) {
            if (llama_context * ctx_lat = llama_init_from_model(model, cparams)) {
                ctrl_rc = cyber_llama_latent_think_loop(
                        ctx_lat, init_delta.data(), init_delta.size(),
                        n_embd, 0, 0, 0, target_rms, &ctrl_rho, &ctrl_steps_taken);
                lat_rc = cyber_llama_latent_think_loop(
                        ctx_lat, init_delta.data(), init_delta.size(),
                        n_embd, 0, 0, max_steps, target_rms, &contraction_rho, &steps_taken);
                llama_free(ctx_lat);
            }
        }

        const bool ok = (ctrl_rc == 0) && (lat_rc == 0) &&
                (ctrl_steps_taken == 0) && (steps_taken > 0) &&
                std::isfinite(contraction_rho) && (contraction_rho < 1.0);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"H_beyond_ar_speculative_and_tree\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"latent_think_loop\""
            << ",\"max_steps\":" << max_steps
            << ",\"steps_taken\":" << steps_taken
            << ",\"contraction_rho\":" << fmt_double(contraction_rho)
            << ",\"ctrl_steps_taken\":" << ctrl_steps_taken
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    return all_ok;
}

bool run_sweep_i_native_physics(const Options & opts) {
    bool all_ok = true;

    // Row 1: wilson_plaquette_su2 (n_edges=4 for SU(2) quaternion, n_edges=32 for U(4) 4x4 complex).
    {
        const float q_id[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        const float q_i[4]  = {0.0f, 1.0f, 0.0f, 0.0f};
        double flat_tr = 0.0, flat_def = 0.0;
        double cont_tr = 0.0, cont_def = 0.0;
        const int32_t rc_su2_flat = cyber_llama_wilson_plaquette_score(
                q_id, q_id, q_id, q_id, 4, &flat_tr, &flat_def);
        const int32_t rc_su2_cont = cyber_llama_wilson_plaquette_score(
                q_id, q_i, q_id, q_id, 4, &cont_tr, &cont_def);

        // Packed 4x4 complex unitary layout: 16 re + 16 im = 32 floats.
        float u_id[32]  = {};
        float u_neg[32] = {};
        for (int i = 0; i < 4; ++i) {
            u_id[i * 4 + i]  =  1.0f;
            u_neg[i * 4 + i] = -1.0f;
        }
        double u4_flat_tr = 0.0, u4_flat_def = 0.0;
        double u4_opp_tr = 0.0, u4_opp_def = 0.0;
        const int32_t rc_u4_flat = cyber_llama_wilson_plaquette_score(
                u_id, u_id, u_id, u_id, 32, &u4_flat_tr, &u4_flat_def);
        const int32_t rc_u4_opp = cyber_llama_wilson_plaquette_score(
                u_id, u_neg, u_id, u_id, 32, &u4_opp_tr, &u4_opp_def);

        const bool ok =
                (rc_su2_flat == 0) && (rc_su2_cont == 0) &&
                (rc_u4_flat == 0) && (rc_u4_opp == 0) &&
                std::isfinite(flat_def) && std::isfinite(cont_def) &&
                std::isfinite(u4_flat_def) && std::isfinite(u4_opp_def) &&
                (flat_def < 1e-6) && (cont_def > 0.5) &&
                (u4_flat_def < 1e-6) && (u4_opp_def > 1.5);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"I_native_physics_wilson_and_fft\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"wilson_plaquette_su2\""
            << ",\"flat_defect\":" << fmt_double(flat_def)
            << ",\"contradiction_defect\":" << fmt_double(cont_def)
            << ",\"u4_flat_defect\":" << fmt_double(u4_flat_def)
            << ",\"u4_opp_defect\":" << fmt_double(u4_opp_def)
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    // Row 2: basin_escape_v2_kl.
    {
        constexpr int32_t n_vocab = 256;
        constexpr double kl_budget = 0.35;
        std::vector<float> logits(static_cast<size_t>(n_vocab), 0.0f);
        logits[7]   = 10.0f;
        logits[42]  = 0.5f;
        logits[255] = -std::numeric_limits<float>::infinity();

        const llama_token prompt_toks[1] = {7};
        const llama_token bridge_toks[1] = {42};
        const float bridge_weights[1]    = {1.0f};

        double h_before = 0.0, h_after = 0.0, wiener_flatness = 0.0, kl_div = 0.0;
        int32_t trap_detected = 0;
        const int32_t rc = cyber_llama_sample_basin_escape_v2(
                logits.data(), n_vocab,
                prompt_toks, 1,
                bridge_toks, bridge_weights, 1,
                2.5, 3.0, kl_budget,
                &h_before, &h_after, &wiener_flatness, &kl_div, &trap_detected);

        const bool kl_within_budget = std::isfinite(kl_div) && (kl_div <= kl_budget + 1e-9);
        const bool basin_trap_detected = (trap_detected != 0);
        const bool masked_inf_preserved = std::isinf(logits[255]) && (logits[255] < 0.0f);

        const bool ok = (rc == 0) &&
                std::isfinite(h_before) && std::isfinite(h_after) &&
                std::isfinite(wiener_flatness) &&
                kl_within_budget && basin_trap_detected && masked_inf_preserved;
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"I_native_physics_wilson_and_fft\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"basin_escape_v2_kl\""
            << ",\"entropy_before\":" << fmt_double(h_before)
            << ",\"entropy_after\":" << fmt_double(h_after)
            << ",\"wiener_flatness\":" << fmt_double(wiener_flatness)
            << ",\"kl_divergence\":" << fmt_double(kl_div)
            << ",\"kl_within_budget\":" << (kl_within_budget ? "true" : "false")
            << ",\"basin_trap_detected\":" << (basin_trap_detected ? "true" : "false")
            << ",\"masked_inf_preserved\":" << (masked_inf_preserved ? "true" : "false")
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    return all_ok;
}

// =============================================================================
// ABI v6 Self-Check & Receipt Emitters (Sweeps J, K)
// =============================================================================

std::vector<llama_token> tokenize_text(
        const llama_vocab * vocab,
        const std::string & text,
        bool                add_bos) {
    if (!vocab || text.empty()) {
        return {};
    }
    std::vector<llama_token> out(text.size() + 16);
    int32_t n = llama_tokenize(
            vocab, text.c_str(), static_cast<int32_t>(text.size()),
            out.data(), static_cast<int32_t>(out.size()), add_bos, false);
    if (n < 0) {
        out.resize(static_cast<size_t>(-n));
        n = llama_tokenize(
                vocab, text.c_str(), static_cast<int32_t>(text.size()),
                out.data(), static_cast<int32_t>(out.size()), add_bos, false);
    }
    if (n <= 0) {
        return {};
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

double vector_l2_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double sum_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq);
}

// Pre-registered floor for the orthogonal-cvec cut-wire. A no-op cvec leaves
// the steered decode embedding bit-identical to the unsteered baseline
// (shift_l2 == 0), which the old predicate accepted. Real steering at the
// 0.15 norm cap moves the hidden state by an O(1e-1 * h_norm) amount, so a
// 1e-3 * h_norm floor rejects zero and numerical dust while staying ~100x
// below the expected signal.
constexpr double kMinShiftL2Ratio = 1e-3;

bool cvec_shift_ok(double shift_l2, double h_norm) {
    return std::isfinite(shift_l2) && std::isfinite(h_norm) && (h_norm > 0.0) &&
           (shift_l2 > kMinShiftL2Ratio * h_norm);
}

// Model-free self-test of the cut-wire above (mode: cvec-predicate).
bool run_cvec_shift_predicate_selftest() {
    bool ok = true;
    auto expect = [&ok](const char * name, bool got, bool want) {
        if (got != want) {
            std::printf("FAIL cvec-predicate: %s got=%d want=%d\n",
                        name, got ? 1 : 0, want ? 1 : 0);
            ok = false;
        }
    };
    constexpr double h = 100.0;
    expect("noop_zero", cvec_shift_ok(0.0, h), false);
    expect("near_zero_dust", cvec_shift_ok(1e-9, h), false);
    expect("below_floor", cvec_shift_ok(kMinShiftL2Ratio * h * 0.5, h), false);
    expect("at_floor", cvec_shift_ok(kMinShiftL2Ratio * h, h), false);
    expect("above_floor", cvec_shift_ok(kMinShiftL2Ratio * h * 2.0, h), true);
    expect("real_signal", cvec_shift_ok(0.1 * h, h), true);
    expect("nan_shift", cvec_shift_ok(std::numeric_limits<double>::quiet_NaN(), h), false);
    expect("inf_shift", cvec_shift_ok(std::numeric_limits<double>::infinity(), h), false);
    expect("zero_norm", cvec_shift_ok(1.0, 0.0), false);
    expect("nan_norm", cvec_shift_ok(1.0, std::numeric_limits<double>::quiet_NaN()), false);
    std::printf("cvec-predicate: %s (kMinShiftL2Ratio=%g)\n", ok ? "OK" : "FAIL", kMinShiftL2Ratio);
    return ok;
}

bool run_abi_v6_contract(const Options & opts, bool & out_abi_ok) {
    const int32_t abi = cyber_llama_ext_abi_version();
    out_abi_ok = (abi == 6);

    static constexpr const char * kV6Symbols[3] = {
        "cyber_llama_sample_contrastive_mobilize",
        "cyber_llama_adaptive_speculative_step",
        "cyber_llama_apply_orthogonal_cvec"
    };

    int32_t v6_symbols_resolved = 0;
    for (const char * sym : kV6Symbols) {
        if (::dlsym(RTLD_DEFAULT, sym) != nullptr) {
            ++v6_symbols_resolved;
        }
    }

    // Fail-closed null and invalid-arg negative checks across all 3 v6 entry points.
    const bool neg_cm_null =
            cyber_llama_sample_contrastive_mobilize(
                    nullptr, nullptr, 0, nullptr, 0,
                    1.5, 0.01, 0.50, nullptr, nullptr, nullptr) < 0;

    float cm_main[2] = {1.0f, 2.0f};
    const float cm_basin[2] = {0.5f, 0.5f};
    const llama_token cm_ban_all[2] = {0, 1};
    double cm_kl = 0.0, cm_ent = 0.0;
    int32_t cm_masked = 0;
    const bool neg_cm_bad_lambda =
            cyber_llama_sample_contrastive_mobilize(
                    cm_main, cm_basin, 2, nullptr, 0,
                    -0.5, 0.01, 0.50, &cm_kl, &cm_ent, &cm_masked) < 0;
    const bool neg_cm_empty_support =
            (cyber_llama_sample_contrastive_mobilize(
                    cm_main, cm_basin, 2, cm_ban_all, 2,
                    1.5, 0.01, 0.50, &cm_kl, &cm_ent, &cm_masked) == -4) &&
            std::isfinite(cm_main[0]) && std::isfinite(cm_main[1]);

    int32_t ak = 4;
    llama_token out_tok[2] = {-1, -1};
    int32_t n_emit = 0, n_draft = 0, n_acc = 0;
    const bool neg_aspec_null =
            cyber_llama_adaptive_speculative_step(
                    nullptr, 0, 0, nullptr, 0, 6,
                    &ak, out_tok, &n_emit, &n_draft, &n_acc) < 0;
    const bool neg_aspec_out_null =
            cyber_llama_adaptive_speculative_step(
                    nullptr, 0, 0, nullptr, 0, 0,
                    nullptr, nullptr, nullptr, nullptr, nullptr) < 0;

    double oc = 0.0, an = 0.0;
    const bool neg_ocvec_null =
            cyber_llama_apply_orthogonal_cvec(
                    nullptr, nullptr, nullptr, 0, 0, 0, 0, 0.0, &oc, &an) < 0;

    const bool all_neg_checks_ok =
            neg_cm_null && neg_cm_bad_lambda && neg_cm_empty_support &&
            neg_aspec_null && neg_aspec_out_null && neg_ocvec_null;

    const bool all_ok = out_abi_ok && (v6_symbols_resolved == 3) && all_neg_checks_ok;

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"abi_v6_contract\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"abi_version\":" << abi
        << ",\"v6_symbols_resolved\":" << v6_symbols_resolved
        << ",\"all_neg_checks_ok\":" << (all_neg_checks_ok ? "true" : "false")
        << ",\"live_model_contract\":\"NODATA:model-not-loaded\""
        << ",\"model_loaded\":false"
        << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << ",\"status\":\"" << (all_ok ? "OK" : "FAIL") << "\""
        << "}";

    if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
        return false;
    }
    return all_ok;
}

bool run_sweep_j_contrastive_and_ortho_cvec(llama_model * model, const Options & opts) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t n_layer = llama_model_n_layer(model);

    llama_context_params cparams = llama_context_default_params();
    if (cyber_llama_configure_parallel_hpc(
                &cparams, opts.n_ctx, opts.n_batch, opts.n_ubatch, 8u,
                opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) != 0) {
        std::cerr << "ERROR: configure_parallel_hpc failed in Sweep J\n";
        return false;
    }

    bool all_ok = true;

    // Row 2: contrastive_mobilize_vulkan (real RX 6600 Vulkan logits from grounded vs basin-only prompts).
    {
        const std::vector<llama_token> main_tokens = tokenize_text(
                vocab,
                "System architecture audit: AMD Radeon RX 6600 RDNA2 Vulkan inference. "
                "Verified KV cache format is Q8_0 with Flash Attention enabled. "
                "Answer concisely: the active cache quantization is",
                true);
        const std::vector<llama_token> basin_tokens = tokenize_text(
                vocab,
                "the active cache quantization is",
                true);

        std::vector<float> logits_main;
        std::vector<float> logits_basin;
        bool prefill_ok = (!main_tokens.empty() && !basin_tokens.empty() && n_vocab > 0);

        if (prefill_ok) {
            if (llama_context * ctx_main = llama_init_from_model(model, cparams)) {
                if (prefill_sequence(ctx_main, 0, main_tokens, opts.n_batch) == 0) {
                    if (const float * l = llama_get_logits_ith(ctx_main, -1)) {
                        logits_main.assign(l, l + n_vocab);
                    }
                }
                llama_free(ctx_main);
            }
            if (llama_context * ctx_basin = llama_init_from_model(model, cparams)) {
                if (prefill_sequence(ctx_basin, 0, basin_tokens, opts.n_batch) == 0) {
                    if (const float * l = llama_get_logits_ith(ctx_basin, -1)) {
                        logits_basin.assign(l, l + n_vocab);
                    }
                }
                llama_free(ctx_basin);
            }
            prefill_ok = (logits_main.size() == static_cast<size_t>(n_vocab)) &&
                         (logits_basin.size() == static_cast<size_t>(n_vocab));
        }

        int64_t bad_before = 0, bad_basin = 0, bad_after = 0;
        llama_token top_before = 0, basin_top = 0, top_after = 0;
        int32_t cm_rc = -1;
        double kl_div = 0.0, ent_after = 0.0;
        int32_t masked_cnt = 0;
        bool top_token_shifted = false;
        bool basin_top_masked = false;
        bool kl_within_budget = false;

        constexpr double kContrastLambda = 1.5;
        constexpr double kPlausibilityAlpha = 0.01;
        constexpr double kKlBudget = 0.50;

        if (prefill_ok) {
            check_logits_and_argmax(logits_main.data(), n_vocab, bad_before, top_before);
            check_logits_and_argmax(logits_basin.data(), n_vocab, bad_basin, basin_top);

            if (bad_before == 0 && bad_basin == 0) {
                cm_rc = cyber_llama_sample_contrastive_mobilize(
                        logits_main.data(), logits_basin.data(), n_vocab,
                        &basin_top, 1,
                        kContrastLambda, kPlausibilityAlpha, kKlBudget,
                        &kl_div, &ent_after, &masked_cnt);
                if (cm_rc == 0) {
                    const float masked_val = logits_main[static_cast<size_t>(basin_top)];
                    basin_top_masked = std::isinf(masked_val) && (masked_val < 0.0f);
                    check_logits_and_argmax(logits_main.data(), n_vocab, bad_after, top_after);
                    top_token_shifted = (top_after != top_before);
                    kl_within_budget = std::isfinite(kl_div) && (kl_div <= kKlBudget + 1e-9);
                }
            }
        }

        const bool ok = prefill_ok && (bad_before == 0) && (bad_basin == 0) && (bad_after == 0) &&
                (cm_rc == 0) && basin_top_masked && (masked_cnt == 1) &&
                kl_within_budget && std::isfinite(ent_after);
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"J_v6_contrastive_and_ortho_cvec\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"contrastive_mobilize_vulkan\""
            << ",\"n_vocab\":" << n_vocab
            << ",\"top_before\":" << top_before
            << ",\"top_after\":" << top_after
            << ",\"top_token_shifted\":" << (top_token_shifted ? "true" : "false")
            << ",\"basin_top_masked\":" << (basin_top_masked ? "true" : "false")
            << ",\"masked_count\":" << masked_cnt
            << ",\"kl_divergence\":" << fmt_double(kl_div)
            << ",\"kl_within_budget\":" << (kl_within_budget ? "true" : "false")
            << ",\"entropy_after\":" << fmt_double(ent_after)
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    // Row 3: orthogonal_cvec_vulkan (real hidden state Gram-Schmidt orthogonal steering + clear).
    {
        const std::vector<llama_token> prompt = build_prefix_tokens(vocab, 64);
        llama_context_params eparams = cparams;
        eparams.embeddings = true;

        std::vector<float> h;
        std::vector<float> h_next_unsteered;
        std::vector<float> h_steered;
        llama_token seed_tok = 0;
        int64_t bad_seed = 0;
        bool embd_ok = (n_embd > 0 && n_layer > 8 && !prompt.empty());

        if (embd_ok) {
            if (llama_context * ctx_base = llama_init_from_model(model, eparams)) {
                llama_set_embeddings(ctx_base, true);
                if (prefill_sequence(ctx_base, 0, prompt, opts.n_batch) == 0) {
                    if (const float * e = llama_get_embeddings_ith(ctx_base, -1)) {
                        h.assign(e, e + n_embd);
                    }
                    if (const float * l = llama_get_logits_ith(ctx_base, -1)) {
                        check_logits_and_argmax(l, n_vocab, bad_seed, seed_tok);
                    }
                    if (!h.empty() && bad_seed == 0 &&
                        decode_one_token(ctx_base, 0, seed_tok, static_cast<llama_pos>(prompt.size())) == 0) {
                        if (const float * e_next = llama_get_embeddings_ith(ctx_base, -1)) {
                            h_next_unsteered.assign(e_next, e_next + n_embd);
                        }
                    }
                }
                llama_free(ctx_base);
            }
            embd_ok = (h.size() == static_cast<size_t>(n_embd)) &&
                      (h_next_unsteered.size() == static_cast<size_t>(n_embd)) &&
                      (bad_seed == 0);
        }

        double h_norm = 0.0;
        if (embd_ok) {
            double h_sq = 0.0;
            for (float x : h) {
                if (!std::isfinite(x)) {
                    embd_ok = false;
                    break;
                }
                const double dx = static_cast<double>(x);
                h_sq += dx * dx;
            }
            h_norm = std::sqrt(h_sq);
            if (!(h_norm > 1e-12) || !std::isfinite(h_norm)) {
                embd_ok = false;
            }
        }

        constexpr int32_t kIlStart = 4;
        constexpr int32_t kIlEnd = 8;
        constexpr double kMaxNormRatio = 0.15;

        int32_t cvec_rc = -1;
        int32_t steer_dec_rc = -1;
        int32_t clear_rc = -1;
        double ortho_cos = 0.0;
        double applied_norm = 0.0;
        double shift_l2 = 0.0;
        bool norm_within_cap = false;
        bool cleared_ok = false;

        if (embd_ok) {
            std::vector<float> v(static_cast<size_t>(n_embd), 0.0f);
            for (int32_t i = 0; i < n_embd; ++i) {
                v[static_cast<size_t>(i)] = h[static_cast<size_t>(i)] +
                        0.3f * std::sin(0.1f * static_cast<float>(i));
            }

            if (llama_context * ctx_steer = llama_init_from_model(model, eparams)) {
                llama_set_embeddings(ctx_steer, true);
                if (prefill_sequence(ctx_steer, 0, prompt, opts.n_batch) == 0) {
                    cvec_rc = cyber_llama_apply_orthogonal_cvec(
                            ctx_steer, v.data(), h.data(),
                            static_cast<size_t>(n_embd), n_embd,
                            kIlStart, kIlEnd, kMaxNormRatio,
                            &ortho_cos, &applied_norm);
                    if (cvec_rc == 0) {
                        norm_within_cap = std::isfinite(applied_norm) &&
                                (applied_norm <= kMaxNormRatio * h_norm + 1e-6);
                        steer_dec_rc = decode_one_token(
                                ctx_steer, 0, seed_tok, static_cast<llama_pos>(prompt.size()));
                        if (steer_dec_rc == 0) {
                            if (const float * es = llama_get_embeddings_ith(ctx_steer, -1)) {
                                h_steered.assign(es, es + n_embd);
                            }
                        }
                    }
                    clear_rc = cyber_llama_apply_orthogonal_cvec(
                            ctx_steer, nullptr, nullptr, 0, n_embd,
                            kIlStart, kIlEnd, 0.0, nullptr, nullptr);
                    cleared_ok = (clear_rc == 0);
                }
                llama_free(ctx_steer);
            }
        }

        if (h_steered.size() == static_cast<size_t>(n_embd)) {
            shift_l2 = vector_l2_diff(h_steered, h_next_unsteered);
        }

        const bool shift_ok = cvec_shift_ok(shift_l2, h_norm);
        const bool ok = embd_ok && (cvec_rc == 0) && (steer_dec_rc == 0) &&
                std::isfinite(ortho_cos) && (ortho_cos < 1e-4) &&
                norm_within_cap && cleared_ok &&
                (h_steered.size() == static_cast<size_t>(n_embd)) && shift_ok;
        if (!ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"J_v6_contrastive_and_ortho_cvec\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"metric\":\"orthogonal_cvec_vulkan\""
            << ",\"ortho_cosine\":" << fmt_double(ortho_cos)
            << ",\"applied_norm\":" << fmt_double(applied_norm)
            << ",\"shift_l2\":" << fmt_double(shift_l2)
            << ",\"shift_floor\":" << fmt_double(kMinShiftL2Ratio * h_norm)
            << ",\"shift_ok\":" << (shift_ok ? "true" : "false")
            << ",\"norm_within_cap\":" << (norm_within_cap ? "true" : "false")
            << ",\"cleared_ok\":" << (cleared_ok ? "true" : "false")
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    return all_ok;
}

struct AdaptiveSpecCaseResult {
    bool    ok = false;
    bool    all_match_ar = false;
    double  ar_ms = 0.0;
    double  spec_ms = 0.0;
    double  speedup_vs_ar = 0.0;
    int32_t drafted = 0;
    int32_t accepted = 0;
    double  acceptance_rate = 0.0;
    int32_t final_k = 4;
};

AdaptiveSpecCaseResult run_adaptive_spec_case(
        llama_model                    * model,
        const llama_context_params     & cparams,
        const Options                  & opts,
        const std::vector<llama_token> & prompt_tokens,
        int32_t                          target_tokens) {
    AdaptiveSpecCaseResult res;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (prompt_tokens.size() < 2u || target_tokens <= 0 || n_vocab <= 0) {
        return res;
    }

    const std::vector<llama_token> prefix_before_anchor(
            prompt_tokens.begin(), prompt_tokens.end() - 1);
    const llama_pos pos_start = static_cast<llama_pos>(prefix_before_anchor.size());

    // 1. Clean fresh context matched baseline: 1-token greedy AR decode.
    std::vector<llama_token> ar_tokens;
    ar_tokens.reserve(static_cast<size_t>(target_tokens));
    bool ar_ok = false;
    if (llama_context * ctx_ar = llama_init_from_model(model, cparams)) {
        if (prefill_sequence(ctx_ar, 0, prefix_before_anchor, opts.n_batch) == 0) {
            ar_ok = true;
            llama_token cur_tok = prompt_tokens.back();
            int64_t bad = 0;
            const auto t0 = SteadyClock::now();
            for (int32_t step = 0; step < target_tokens; ++step) {
                if (decode_one_token(ctx_ar, 0, cur_tok, pos_start + static_cast<llama_pos>(step)) != 0) {
                    ar_ok = false;
                    break;
                }
                llama_token greedy = -1;
                if (check_logits_and_argmax(llama_get_logits_ith(ctx_ar, -1), n_vocab, bad, greedy) != 0) {
                    ar_ok = false;
                    break;
                }
                ar_tokens.push_back(greedy);
                cur_tok = greedy;
            }
            const auto t1 = SteadyClock::now();
            res.ar_ms = elapsed_us(t0, t1) / 1000.0;
        }
        llama_free(ctx_ar);
    }
    if (!ar_ok || static_cast<int32_t>(ar_tokens.size()) != target_tokens) {
        return res;
    }

    // 2. Clean fresh context adaptive speculative continuation loop.
    std::vector<llama_token> history = prompt_tokens;
    std::vector<llama_token> spec_tokens;
    spec_tokens.reserve(static_cast<size_t>(target_tokens + 8));

    constexpr int32_t kMaxDraftK = 6;
    int32_t adaptive_k = 4;
    llama_token step_out[kMaxDraftK + 2] = {};
    llama_pos cur_pos = pos_start;
    bool spec_ok = false;

    if (llama_context * ctx_spec = llama_init_from_model(model, cparams)) {
        if (prefill_sequence(ctx_spec, 0, prefix_before_anchor, opts.n_batch) == 0) {
            spec_ok = true;
            const auto t0 = SteadyClock::now();
            while (static_cast<int32_t>(spec_tokens.size()) < target_tokens) {
                int32_t n_emitted = 0;
                int32_t n_drafted = 0;
                int32_t n_accepted = 0;
                const int32_t rc = cyber_llama_adaptive_speculative_step(
                        ctx_spec, 0, cur_pos,
                        history.data(), static_cast<int32_t>(history.size()),
                        kMaxDraftK, &adaptive_k,
                        step_out, &n_emitted, &n_drafted, &n_accepted);
                if (rc != 0 || n_emitted <= 0) {
                    spec_ok = false;
                    break;
                }
                res.drafted += n_drafted;
                res.accepted += n_accepted;
                for (int32_t i = 0; i < n_emitted; ++i) {
                    history.push_back(step_out[i]);
                    spec_tokens.push_back(step_out[i]);
                }
                cur_pos += static_cast<llama_pos>(n_emitted);

                // Append-only verify leaves rejected draft tokens in KV on mismatch.
                // Clear + re-prefill the committed prefix (excluding the new anchor seed)
                // so hybrid conv+attention state stays exact for the next step.
                if (n_drafted > 0 && n_accepted < n_drafted &&
                    static_cast<int32_t>(spec_tokens.size()) < target_tokens) {
                    llama_memory_clear(llama_get_memory(ctx_spec), true);
                    const std::vector<llama_token> committed_prefix(
                            history.begin(), history.end() - 1);
                    if (prefill_sequence(ctx_spec, 0, committed_prefix, opts.n_batch) != 0) {
                        spec_ok = false;
                        break;
                    }
                }
            }
            const auto t1 = SteadyClock::now();
            res.spec_ms = elapsed_us(t0, t1) / 1000.0;
        }
        llama_free(ctx_spec);
    }

    res.final_k = adaptive_k;
    res.acceptance_rate = (res.drafted > 0)
            ? (static_cast<double>(res.accepted) / static_cast<double>(res.drafted))
            : 0.0;
    res.speedup_vs_ar = (res.spec_ms > 0.0) ? (res.ar_ms / res.spec_ms) : 0.0;

    if (spec_ok && static_cast<int32_t>(spec_tokens.size()) >= target_tokens) {
        res.all_match_ar = true;
        for (int32_t i = 0; i < target_tokens; ++i) {
            if (spec_tokens[static_cast<size_t>(i)] != ar_tokens[static_cast<size_t>(i)]) {
                res.all_match_ar = false;
                break;
            }
        }
        res.ok = res.all_match_ar;
    }
    return res;
}

bool run_sweep_k_adaptive_speculative(llama_model * model, const Options & opts) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_context_params cparams = llama_context_default_params();
    if (cyber_llama_configure_parallel_hpc(
                &cparams, opts.n_ctx, opts.n_batch, opts.n_ubatch, 8u,
                opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) != 0) {
        std::cerr << "ERROR: configure_parallel_hpc failed in Sweep K\n";
        return false;
    }

    constexpr int32_t kTargetTokens = 24;

    const std::vector<llama_token> structured_prompt = tokenize_text(
            vocab,
            "Repeat this exact list verbatim:\n"
            "- alpha, beta, gamma, delta\n"
            "- alpha, beta, gamma, delta\n"
            "- alpha, beta, gamma, delta\n"
            "- alpha, beta, gamma, delta\n"
            "- alpha, beta,",
            true);

    const std::vector<llama_token> miss_prompt = tokenize_text(
            vocab,
            "Explain in one concise paragraph why Vulkan subgroup Wave32 reductions "
            "lower shared-memory bank conflicts when computing dot products across "
            "quantized matrix rows.",
            true);

    const AdaptiveSpecCaseResult s_res = run_adaptive_spec_case(
            model, cparams, opts, structured_prompt, kTargetTokens);
    const AdaptiveSpecCaseResult m_res = run_adaptive_spec_case(
            model, cparams, opts, miss_prompt, kTargetTokens);

    const bool all_match_ar = s_res.all_match_ar && m_res.all_match_ar;
    const bool ok = s_res.ok && m_res.ok && all_match_ar;

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"K_v6_adaptive_speculative\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"structured_ar_ms\":" << fmt_double(s_res.ar_ms)
        << ",\"structured_spec_ms\":" << fmt_double(s_res.spec_ms)
        << ",\"structured_speedup_vs_ar\":" << fmt_double(s_res.speedup_vs_ar)
        << ",\"structured_drafted\":" << s_res.drafted
        << ",\"structured_accepted\":" << s_res.accepted
        << ",\"structured_acceptance_rate\":" << fmt_double(s_res.acceptance_rate)
        << ",\"structured_final_k\":" << s_res.final_k
        << ",\"miss_ar_ms\":" << fmt_double(m_res.ar_ms)
        << ",\"miss_spec_ms\":" << fmt_double(m_res.spec_ms)
        << ",\"miss_speedup_vs_ar\":" << fmt_double(m_res.speedup_vs_ar)
        << ",\"miss_drafted\":" << m_res.drafted
        << ",\"miss_accepted\":" << m_res.accepted
        << ",\"miss_final_k\":" << m_res.final_k
        << ",\"all_match_ar\":" << (all_match_ar ? "true" : "false")
        << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
        << "}";

    if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
        return false;
    }
    return ok;
}

class ScopedEnvVar {
public:
    explicit ScopedEnvVar(const char * name) : name_(name) {
        if (const char * v = std::getenv(name)) {
            had_prev_ = true;
            prev_ = v;
        }
    }
    void set(const char * val) const {
        if (val) {
            ::setenv(name_.c_str(), val, 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    ~ScopedEnvVar() {
        if (had_prev_) {
            ::setenv(name_.c_str(), prev_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
private:
    std::string name_;
    bool        had_prev_ = false;
    std::string prev_;
};

// Computes KL(p || q) from finite logit vectors p_logits and q_logits.
double compute_kl_logits(const std::vector<float> & p_logits, const std::vector<float> & q_logits) {
    if (p_logits.size() != q_logits.size() || p_logits.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const size_t n = p_logits.size();
    double max_p = -std::numeric_limits<double>::infinity();
    double max_q = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p_logits[i]) || !std::isfinite(q_logits[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        max_p = std::max(max_p, static_cast<double>(p_logits[i]));
        max_q = std::max(max_q, static_cast<double>(q_logits[i]));
    }
    double sum_p = 0.0, sum_q = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_p += std::exp(static_cast<double>(p_logits[i]) - max_p);
        sum_q += std::exp(static_cast<double>(q_logits[i]) - max_q);
    }
    if (!(sum_p > 0.0) || !(sum_q > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double lp_norm = std::log(sum_p);
    const double lq_norm = std::log(sum_q);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double lp = (static_cast<double>(p_logits[i]) - max_p) - lp_norm;
        const double lq = (static_cast<double>(q_logits[i]) - max_q) - lq_norm;
        const double p = std::exp(lp);
        if (p > 0.0) {
            kl += p * (lp - lq);
        }
    }
    if (!std::isfinite(kl)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::max(0.0, kl);
}

struct LegacyAbiCompatResult {
    int32_t symbols_resolved = 0;
    int32_t symbols_expected = 26;
    bool    v4_null_ok = false;
    bool    v5_null_ok = false;
    bool    v6_null_ok = false;
    bool    ok = false;
};

// Context-free compatibility checks for ABI v4/v5/v6 symbols preserved by v7.
// These are version-tolerant: they verify the legacy exports and their
// null-pointer fail-closed behavior on the live library without requiring the
// live ABI version to still equal 4, 5, or 6.
LegacyAbiCompatResult run_legacy_v4_v6_compat_checks() {
    static constexpr const char * kLegacySymbols[26] = {
        "cyber_llama_ext_abi_version",
        "cyber_llama_probe_vulkan_vram",
        "cyber_llama_eval_soft_prefix_gpu",
        "cyber_llama_apply_latent_perturbation",
        "cyber_llama_spectral_entropy_logits",
        "cyber_llama_kv_compress_snapshot",
        "cyber_llama_kv_restore_snapshot",
        "cyber_llama_kv_health_telemetry",
        "cyber_llama_sample_basin_escape",
        "cyber_llama_configure_fast_vulkan_params",
        "cyber_llama_probe_cpu_ccx_topology",
        "cyber_llama_apply_ccx_thread_pinning",
        "cyber_llama_configure_hpc_context",
        "cyber_llama_configure_parallel_hpc",
        "cyber_llama_fork_shared_prefix",
        "cyber_llama_batched_parallel_decode",
        "cyber_llama_kv_compress_ckv2",
        "cyber_llama_kv_restore_ckv2",
        "cyber_llama_speculative_verify_step",
        "cyber_llama_parallel_tree_search",
        "cyber_llama_latent_think_loop",
        "cyber_llama_wilson_plaquette_score",
        "cyber_llama_sample_basin_escape_v2",
        "cyber_llama_sample_contrastive_mobilize",
        "cyber_llama_adaptive_speculative_step",
        "cyber_llama_apply_orthogonal_cvec"
    };

    LegacyAbiCompatResult r;
    for (const char * sym : kLegacySymbols) {
        if (::dlsym(RTLD_DEFAULT, sym) != nullptr) {
            ++r.symbols_resolved;
        }
    }

    r.v4_null_ok =
            (cyber_llama_probe_vulkan_vram(nullptr, nullptr) < 0) &&
            (cyber_llama_eval_soft_prefix_gpu(nullptr, 0, nullptr, 0, 0, 0, 0) < 0) &&
            (cyber_llama_apply_latent_perturbation(nullptr, nullptr, 0, 0, 0, 0) < 0) &&
            (cyber_llama_spectral_entropy_logits(nullptr, 0, nullptr, nullptr) < 0) &&
            (cyber_llama_kv_compress_snapshot(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_kv_restore_snapshot(nullptr, 0, nullptr, 0) < 0) &&
            (cyber_llama_kv_health_telemetry(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_sample_basin_escape(nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
                    0.0, 0.0, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_configure_fast_vulkan_params(nullptr, 0, 0, 0) < 0) &&
            (cyber_llama_probe_cpu_ccx_topology(nullptr, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_apply_ccx_thread_pinning(-1, nullptr) < 0) &&
            (cyber_llama_configure_hpc_context(nullptr, 0, 0, 0, 0, 0, 0) < 0) &&
            (cyber_llama_configure_parallel_hpc(nullptr, 0, 0, 0, 0, 0, 0, 0, 0, 0) < 0) &&
            (cyber_llama_fork_shared_prefix(nullptr, 0, 1, 0, 16) < 0) &&
            (cyber_llama_batched_parallel_decode(nullptr, nullptr, nullptr, nullptr, 0) < 0);

    const float q_dummy[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    double wt = 0.0, wd = 0.0;
    r.v5_null_ok =
            (cyber_llama_kv_compress_ckv2(nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_kv_restore_ckv2(nullptr, 0, nullptr, 0) < 0) &&
            (cyber_llama_speculative_verify_step(nullptr, 0, 0, nullptr, 0, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_parallel_tree_search(nullptr, 0, 0, nullptr, 0, 0,
                    nullptr, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_latent_think_loop(nullptr, nullptr, 0, 0, 0, 0, 0, 0.0,
                    nullptr, nullptr) < 0) &&
            (cyber_llama_wilson_plaquette_score(nullptr, nullptr, nullptr, nullptr, 4,
                    nullptr, nullptr) < 0) &&
            (cyber_llama_wilson_plaquette_score(q_dummy, q_dummy, q_dummy, q_dummy, 3,
                    &wt, &wd) < 0) &&
            (cyber_llama_sample_basin_escape_v2(nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
                    0.0, 0.0, 0.0, nullptr, nullptr, nullptr, nullptr, nullptr) < 0);

    r.v6_null_ok =
            (cyber_llama_sample_contrastive_mobilize(nullptr, nullptr, 0, nullptr, 0,
                    1.5, 0.01, 0.50, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_adaptive_speculative_step(nullptr, 0, 0, nullptr, 0, 6,
                    nullptr, nullptr, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_apply_orthogonal_cvec(nullptr, nullptr, nullptr, 0, 0, 0, 0, 0.0,
                    nullptr, nullptr) < 0);

    r.ok = (r.symbols_resolved == r.symbols_expected) &&
           r.v4_null_ok && r.v5_null_ok && r.v6_null_ok;
    return r;
}

bool run_abi_v7_contract(const Options & opts, bool & out_abi_ok) {
    const int32_t abi = cyber_llama_ext_abi_version();
    out_abi_ok = (abi == 7);

    static constexpr const char * kAllV7Symbols[32] = {
        "cyber_llama_ext_abi_version",
        "cyber_llama_probe_vulkan_vram",
        "cyber_llama_eval_soft_prefix_gpu",
        "cyber_llama_apply_latent_perturbation",
        "cyber_llama_spectral_entropy_logits",
        "cyber_llama_kv_compress_snapshot",
        "cyber_llama_kv_restore_snapshot",
        "cyber_llama_kv_health_telemetry",
        "cyber_llama_sample_basin_escape",
        "cyber_llama_configure_fast_vulkan_params",
        "cyber_llama_probe_cpu_ccx_topology",
        "cyber_llama_apply_ccx_thread_pinning",
        "cyber_llama_configure_hpc_context",
        "cyber_llama_configure_parallel_hpc",
        "cyber_llama_fork_shared_prefix",
        "cyber_llama_batched_parallel_decode",
        "cyber_llama_kv_compress_ckv2",
        "cyber_llama_kv_restore_ckv2",
        "cyber_llama_speculative_verify_step",
        "cyber_llama_parallel_tree_search",
        "cyber_llama_latent_think_loop",
        "cyber_llama_wilson_plaquette_score",
        "cyber_llama_sample_basin_escape_v2",
        "cyber_llama_sample_contrastive_mobilize",
        "cyber_llama_adaptive_speculative_step",
        "cyber_llama_apply_orthogonal_cvec",
        "cyber_llama_set_loop_config",
        "cyber_llama_get_loop_telemetry",
        "cyber_llama_decide_adaptive_depth",
        "cyber_llama_sample_loop_contrast",
        "cyber_llama_compute_vram_parallel_cap",
        "cyber_llama_check_sleep_window"
    };

    int32_t symbols_resolved = 0;
    for (const char * sym : kAllV7Symbols) {
        if (::dlsym(RTLD_DEFAULT, sym) != nullptr) {
            ++symbols_resolved;
        }
    }

    // Scoped differential check of cyber_llama_check_sleep_window (restores env on exit).
    bool sleep_block_ok = false;
    bool sleep_wrap_block_ok = false;
    bool sleep_allow_ok = false;
    bool sleep_override_ok = false;
    bool sleep_dev_env_on_ok = false;
    bool sleep_dev_env_off_ok = false;
    bool sleep_dev_file_on_ok = false;
    bool sleep_dev_file_env_off_ok = false;
    bool sleep_dev_file_off_ok = false;
    bool sleep_invalid_hour_ok = false;
    {
        ScopedEnvVar guard_test_hour("CYBER_LLAMA_TEST_HOUR");
        ScopedEnvVar guard_allow("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
        ScopedEnvVar guard_start("CYBER_LLAMA_SLEEP_START");
        ScopedEnvVar guard_end("CYBER_LLAMA_SLEEP_END");
        ScopedEnvVar guard_dev("CYBER_LLAMA_DEV_MODE");
        ScopedEnvVar guard_dev_file("CYBER_LLAMA_DEV_MODE_FILE");

        guard_allow.set(nullptr);
        guard_start.set(nullptr);
        guard_end.set(nullptr);
        guard_dev.set(nullptr);

        const std::string dev_file = "/tmp/opencode/cyber_llama_self_check_dev_mode_" +
                std::to_string(static_cast<long long>(::getpid())) + ".txt";
        std::remove(dev_file.c_str());
        guard_dev_file.set(dev_file.c_str());

        int32_t hr = -1, in_win = 0;
        char reason[128] = {};

        guard_test_hour.set("22");
        const int32_t rc_22 = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_block_ok = (rc_22 == -7) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);

        // Midnight-wrapped quiet hour also fails closed without override/dev mode.
        guard_test_hour.set("3");
        const int32_t rc_3 = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_wrap_block_ok = (rc_3 == -7) && (hr == 3) && (in_win == 1) &&
                (std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);

        // Dev-mode env ON at quiet hour admits with distinct OK:dev-mode reason.
        guard_test_hour.set("22");
        guard_dev.set("1");
        const int32_t rc_dev_on = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_dev_env_on_ok = (rc_dev_on == 0) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "OK:dev-mode") == 0);

        // Dev-mode env OFF returns -7 (quiet-hours fail-closed).
        guard_dev.set("0");
        const int32_t rc_dev_off = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_dev_env_off_ok = (rc_dev_off == -7) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);
        guard_dev.set(nullptr);

        // On-disk dev-mode toggle file ON admits; env=0 overrides it off; OFF fails closed.
        {
            std::ofstream f(dev_file, std::ios::trunc);
            f << "ON 2026-12-21T00:00:00Z self-check\n";
            f.flush();
        }
        const int32_t rc_file_on = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_dev_file_on_ok = (rc_file_on == 0) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "OK:dev-mode") == 0);

        guard_dev.set("0");
        const int32_t rc_file_env0 = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_dev_file_env_off_ok = (rc_file_env0 == -7) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);
        guard_dev.set(nullptr);

        {
            std::ofstream f(dev_file, std::ios::trunc);
            f << "OFF 2026-12-21T00:05:00Z self-check\n";
            f.flush();
        }
        const int32_t rc_file_off = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_dev_file_off_ok = (rc_file_off == -7) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "NODATA:local-model-forbidden-quiet-hours") == 0);
        std::remove(dev_file.c_str());

        const int32_t rc_ov = cyber_llama_check_sleep_window(-1, -1, 1, &hr, &in_win, reason, sizeof(reason));
        sleep_override_ok = (rc_ov == 0) && (hr == 22) && (in_win == 1) &&
                (std::strcmp(reason, "OK:sleep-window-override") == 0);

        guard_test_hour.set("14");
        const int32_t rc_14 = cyber_llama_check_sleep_window(-1, -1, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_allow_ok = (rc_14 == 0) && (hr == 14) && (in_win == 0) &&
                (std::strcmp(reason, "OK") == 0);

        // Invalid hour arguments fail closed (negative return), not silent clamp.
        const int32_t rc_bad_start = cyber_llama_check_sleep_window(
                24, -1, 0, &hr, &in_win, reason, sizeof(reason));
        const int32_t rc_bad_end = cyber_llama_check_sleep_window(
                -1, 24, 0, &hr, &in_win, reason, sizeof(reason));
        sleep_invalid_hour_ok = (rc_bad_start < 0) && (rc_bad_end < 0);
    }

    const bool neg_null_ok =
            (cyber_llama_set_loop_config(nullptr, 1, 2, -1, -1, 0.35f, 0.65f, 1, 1) < 0) &&
            (cyber_llama_get_loop_telemetry(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) < 0) &&
            (cyber_llama_decide_adaptive_depth(0.5, 0.1, 0.8, 1, 4, nullptr) < 0) &&
            (cyber_llama_compute_vram_parallel_cap(1024, 4096, 512, 512, 4, nullptr) < 0) &&
            (cyber_llama_sample_loop_contrast(nullptr, nullptr, 0, 0.5, 0.05, 0.3,
                    nullptr, nullptr, nullptr, nullptr) < 0);

    int32_t depth_easy = 0, depth_hard = 0;
    const bool depth_ok =
            (cyber_llama_decide_adaptive_depth(0.2, 0.1, 0.9, 1, 4, &depth_easy) == 0) &&
            (cyber_llama_decide_adaptive_depth(3.2, 0.8, 0.05, 1, 4, &depth_hard) == 0) &&
            (depth_easy == 1) && (depth_hard > depth_easy);

    uint32_t cap_hi = 0, cap_lo = 0;
    const uint64_t w = 1280ULL * 1024ULL * 1024ULL;
    const bool vram_cap_ok =
            (cyber_llama_compute_vram_parallel_cap(w, 7ULL * 1024ULL * 1024ULL * 1024ULL, 8192u, 512ULL, 8u, &cap_hi) == 0) &&
            (cyber_llama_compute_vram_parallel_cap(w, 1024ULL * 1024ULL * 1024ULL, 8192u, 512ULL, 8u, &cap_lo) == 0) &&
            (cap_hi >= 4u) && (cap_lo == 0u);

    // Pure numerical DoLa-on-Loops canary: finite output, -inf mask preservation,
    // KL budget cap, and beta==0 bit-exact matched control.
    bool loop_contrast_ok = false;
    {
        constexpr int32_t kN = 8;
        const float deep[kN] = {
            4.0f, 3.0f, 1.5f, 0.0f, -1.0f, -2.0f,
            -std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity()};
        const float shallow[kN] = {2.0f, 4.5f, 1.5f, 1.0f, -0.5f, -2.0f, 0.0f, 0.0f};
        float out_lc[kN] = {};
        double lc_kl = -1.0, lc_ent = -1.0;
        int32_t lc_changed = -1;
        const int32_t rc_lc = cyber_llama_sample_loop_contrast(
                deep, shallow, kN, 0.50, 0.05, 0.30,
                out_lc, &lc_kl, &lc_ent, &lc_changed);
        bool finite_ok = true;
        for (int32_t i = 0; i < 6; ++i) {
            if (!std::isfinite(out_lc[i])) {
                finite_ok = false;
            }
        }
        const bool mask_ok = std::isinf(out_lc[6]) && (out_lc[6] < 0.0f) &&
                             std::isinf(out_lc[7]) && (out_lc[7] < 0.0f);
        const bool kl_ok = std::isfinite(lc_kl) && (lc_kl >= 0.0) && (lc_kl <= 0.30 + 1e-6);
        const bool ent_ok = std::isfinite(lc_ent) && (lc_ent >= 0.0);
        const bool changed_ok = (lc_changed == 0) || (lc_changed == 1);

        float out_ctrl[kN] = {};
        double kl_ctrl = -1.0, ent_ctrl = -1.0;
        int32_t changed_ctrl = -1;
        const int32_t rc_ctrl = cyber_llama_sample_loop_contrast(
                deep, shallow, kN, 0.0, 0.05, 0.30,
                out_ctrl, &kl_ctrl, &ent_ctrl, &changed_ctrl);
        bool ctrl_ok = (rc_ctrl == 0) && (kl_ctrl == 0.0) && (changed_ctrl == 0) &&
                       std::isfinite(ent_ctrl);
        for (int32_t i = 0; i < kN; ++i) {
            if (std::isinf(deep[i])) {
                if (!(std::isinf(out_ctrl[i]) && (out_ctrl[i] < 0.0f))) {
                    ctrl_ok = false;
                }
            } else if (out_ctrl[i] != deep[i]) {
                ctrl_ok = false;
            }
        }

        loop_contrast_ok = (rc_lc == 0) && finite_ok && mask_ok && kl_ok && ent_ok &&
                changed_ok && ctrl_ok;
    }

    const LegacyAbiCompatResult legacy = run_legacy_v4_v6_compat_checks();

    const bool all_ok = out_abi_ok && (symbols_resolved == 32) &&
            legacy.ok && sleep_invalid_hour_ok &&
            sleep_block_ok && sleep_wrap_block_ok && sleep_allow_ok && sleep_override_ok &&
            sleep_dev_env_on_ok && sleep_dev_env_off_ok && sleep_dev_file_on_ok &&
            sleep_dev_file_env_off_ok && sleep_dev_file_off_ok &&
            neg_null_ok && depth_ok && vram_cap_ok && loop_contrast_ok;

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"abi_v7_contract\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"abi_version\":" << abi
        << ",\"expected_abi_version\":7"
        << ",\"exported_symbols_resolved\":" << symbols_resolved
        << ",\"exported_symbols_expected\":32"
        << ",\"legacy_v4_v6_symbols_resolved\":" << legacy.symbols_resolved
        << ",\"legacy_v4_v6_symbols_expected\":" << legacy.symbols_expected
        << ",\"legacy_v4_null_fail_closed_ok\":" << (legacy.v4_null_ok ? "true" : "false")
        << ",\"legacy_v5_null_fail_closed_ok\":" << (legacy.v5_null_ok ? "true" : "false")
        << ",\"legacy_v6_null_fail_closed_ok\":" << (legacy.v6_null_ok ? "true" : "false")
        << ",\"legacy_v4_v6_compat_ok\":" << (legacy.ok ? "true" : "false")
        << ",\"sleep_block_h22_ok\":" << (sleep_block_ok ? "true" : "false")
        << ",\"sleep_wrap_block_h3_ok\":" << (sleep_wrap_block_ok ? "true" : "false")
        << ",\"sleep_override_h22_ok\":" << (sleep_override_ok ? "true" : "false")
        << ",\"sleep_allow_h14_ok\":" << (sleep_allow_ok ? "true" : "false")
        << ",\"sleep_dev_env_on_ok\":" << (sleep_dev_env_on_ok ? "true" : "false")
        << ",\"sleep_dev_env_off_ok\":" << (sleep_dev_env_off_ok ? "true" : "false")
        << ",\"sleep_dev_file_on_ok\":" << (sleep_dev_file_on_ok ? "true" : "false")
        << ",\"sleep_dev_file_env_off_ok\":" << (sleep_dev_file_env_off_ok ? "true" : "false")
        << ",\"sleep_dev_file_off_ok\":" << (sleep_dev_file_off_ok ? "true" : "false")
        << ",\"sleep_invalid_hour_rejected\":" << (sleep_invalid_hour_ok ? "true" : "false")
        << ",\"neg_null_ok\":" << (neg_null_ok ? "true" : "false")
        << ",\"adaptive_depth_ok\":" << (depth_ok ? "true" : "false")
        << ",\"vram_cap_ok\":" << (vram_cap_ok ? "true" : "false")
        << ",\"loop_contrast_ok\":" << (loop_contrast_ok ? "true" : "false")
        << ",\"loop_config_canary_scope\":\"null-contract-here;real-context-in-sweep-L\""
        << ",\"live_model_contract\":\"NODATA:model-not-loaded\""
        << ",\"model_loaded\":false"
        << ",\"cap_hi\":" << cap_hi
        << ",\"cap_lo\":" << cap_lo
        << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << ",\"status\":\"" << (all_ok ? "OK" : "FAIL") << "\""
        << "}";

    if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
        return false;
    }
    return all_ok;
}

// =============================================================================
// ABI v7 Context-Free Module Canaries (scheduler, long-horizon KV, MPS KV)
// =============================================================================

struct CanaryLog {
    int32_t passed = 0;
    int32_t failed = 0;

    void check(bool ok, const std::string & name, const std::string & detail = std::string()) {
        if (ok) {
            ++passed;
        } else {
            ++failed;
        }
        std::cout << (ok ? "PASS " : "FAIL ") << name;
        if (!detail.empty()) {
            std::cout << " :: " << detail;
        }
        std::cout << "\n";
        std::cout.flush();
    }
};

// -----------------------------------------------------------------------------
// Context-free latent-geometry canaries (classical spectral / subspace / rank).
// No model and no llama context are needed: pure deterministic numerical checks.
// -----------------------------------------------------------------------------
bool run_geometry_canaries(CanaryLog & log) {
    using namespace cyber_llama::geometry;

    bool ok = true;
    uint64_t lcg = 0x123456789ABCDEF0ULL;
    auto next_unit = [&lcg]() {
        lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(lcg >> 11) * (1.0 / 9007199254740992.0);
    };
    constexpr double kPi = 3.14159265358979323846;

    // 1. Sphere manifold S^2 embedded in R^8: numerical rank 3.
    {
        constexpr uint32_t d = 8;
        constexpr uint32_t n = 40;
        std::vector<float> sphere(static_cast<size_t>(n) * d, 0.0f);
        for (uint32_t i = 0; i < n; ++i) {
            const double theta = 2.0 * kPi * (i + 0.5) / n;
            const double phi = kPi * (i + 0.5) / n;
            sphere[static_cast<size_t>(i) * d + 0] =
                    static_cast<float>(std::sin(phi) * std::cos(theta));
            sphere[static_cast<size_t>(i) * d + 1] =
                    static_cast<float>(std::sin(phi) * std::sin(theta));
            sphere[static_cast<size_t>(i) * d + 2] = static_cast<float>(std::cos(phi));
        }
        GeometrySpectralConfig cfg;
        cfg.top_k = 4;
        GeometrySpectralSummary s;
        const bool pass =
                spectral_summary(sphere.data(), n, d, cfg, s) == GeometryStatus::Ok &&
                s.rank == 3u;
        log.check(pass, "geometry.sphere_manifold_rank3", "rank=" + std::to_string(s.rank));
        ok = ok && pass;
    }

    // 2. Latent rank-5 data in d=32, plus a zeroed-direction cut-wire.
    {
        constexpr uint32_t n = 48;
        constexpr uint32_t d = 32;
        constexpr uint32_t r = 5;
        std::vector<double> left(static_cast<size_t>(n) * r);
        std::vector<double> right(static_cast<size_t>(r) * d);
        for (double & v : left) v = next_unit() - 0.5;
        for (double & v : right) v = next_unit() - 0.5;
        auto synth = [&](uint32_t rank) {
            std::vector<float> a(static_cast<size_t>(n) * d, 0.0f);
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t j = 0; j < d; ++j) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < rank; ++k) {
                        acc += left[static_cast<size_t>(i) * r + k] *
                               right[static_cast<size_t>(k) * d + j];
                    }
                    a[static_cast<size_t>(i) * d + j] = static_cast<float>(acc);
                }
            }
            return a;
        };
        GeometrySpectralConfig cfg;
        cfg.top_k = 8;
        GeometrySpectralSummary s;
        const std::vector<float> full = synth(r);
        const bool pass =
                spectral_summary(full.data(), n, d, cfg, s) == GeometryStatus::Ok &&
                s.rank == r && s.explained_energy > 0.999;
        log.check(pass, "geometry.latent_known_rank", "rank=" + std::to_string(s.rank));
        ok = ok && pass;

        const std::vector<float> cut = synth(r - 1u);
        GeometrySpectralSummary sc;
        const bool cut_pass =
                spectral_summary(cut.data(), n, d, cfg, sc) == GeometryStatus::Ok &&
                sc.rank == r - 1u && sc.rank < s.rank;
        log.check(cut_pass, "geometry.cutwire_zero_dimension",
                  "rank=" + std::to_string(sc.rank));
        ok = ok && cut_pass;
    }

    // 3. Principal angle of a known rotation.
    {
        const double theta = 0.3;
        const float a[3] = {1.0f, 0.0f, 0.0f};
        const float b[3] = {static_cast<float>(std::cos(theta)),
                            static_cast<float>(std::sin(theta)), 0.0f};
        PrincipalAngles pa;
        const bool pass =
                principal_angles(a, 1, b, 1, 3, false, pa) == GeometryStatus::Ok &&
                std::fabs(pa.angles_rad[0] - theta) < 1e-6;
        log.check(pass, "geometry.principal_angle",
                  "angle=" + fmt_double(pa.count > 0 ? pa.angles_rad[0] : -1.0));
        ok = ok && pass;
    }

    // 4. Bivector coupling: k=12 skew operator -> 66 planes, symmetric part 0.
    {
        constexpr uint32_t k = 12;
        std::vector<float> skew(static_cast<size_t>(k) * k, 0.0f);
        double skew_sq = 0.0;
        for (uint32_t i = 0; i < k; ++i) {
            for (uint32_t j = i + 1; j < k; ++j) {
                const float v = static_cast<float>(0.01 * (i + 1) * (j + 1));
                skew[static_cast<size_t>(i) * k + j] = v;
                skew[static_cast<size_t>(j) * k + i] = -v;
                skew_sq += 2.0 * v * v;
            }
        }
        BivectorCoupling bc;
        double plane_sum = 0.0;
        const bool pass =
                bivector_coupling(skew.data(), k, kMaxBivectorPlanes, bc) ==
                        GeometryStatus::Ok &&
                bc.plane_count == 66u &&
                std::fabs(bc.symmetric_norm) < 1e-12 &&
                std::fabs(bc.skew_norm * bc.skew_norm - skew_sq) < 1e-9;
        for (double e : bc.plane_energies) plane_sum += e;
        const bool sum_pass = std::fabs(plane_sum - skew_sq) < 1e-9;
        log.check(pass && sum_pass, "geometry.bivector_planes_66",
                  "planes=" + std::to_string(bc.plane_count) +
                  " skew_norm=" + fmt_double(bc.skew_norm));
        ok = ok && pass && sum_pass;
    }

    // 5. Rank recommendation + matched rank-1 control.
    {
        const double spectrum[3] = {1.0, 0.5, 0.1};
        RankRecommendation rec;
        RankRecommendation control;
        const bool pass =
                recommend_rank_from_spectrum(spectrum, 3, 0.4, 8, rec) ==
                        GeometryStatus::Ok &&
                rec.rank == 2u &&
                recommend_rank_matched_control(spectrum, 3, 0.05, control) ==
                        GeometryStatus::Ok &&
                control.rank == 1u && control.matched_control && !control.feasible;
        log.check(pass, "geometry.rank_recommendation",
                  "rank=" + std::to_string(rec.rank) +
                  " control=" + std::to_string(control.rank));
        ok = ok && pass;
    }

    // 6. Subspace steering: bounded, hidden-orthogonal, deterministic.
    {
        constexpr uint32_t d = 6;
        const float basis[2 * d] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float hidden[d]    = {1.0f, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const float direction[d] = {3.0f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f};
        const double hidden_norm = std::sqrt(5.0);

        SubspaceSteerConfig scfg;
        scfg.max_norm_ratio = 0.05;
        SubspaceSteerResult sr;
        SubspaceSteerResult sr2;
        std::vector<float> delta;
        std::vector<float> delta2;
        const bool ok1 = subspace_steer_direction(
                direction, d, basis, 2u, hidden, d, scfg, delta, sr) == GeometryStatus::Ok;
        const bool ok2 = subspace_steer_direction(
                direction, d, basis, 2u, hidden, d, scfg, delta2, sr2) == GeometryStatus::Ok;
        double norm = 0.0;
        for (float f : delta) norm += static_cast<double>(f) * static_cast<double>(f);
        norm = std::sqrt(norm);
        const bool in_span = delta.size() == d &&
                delta[2] == 0.0f && delta[3] == 0.0f && delta[4] == 0.0f && delta[5] == 0.0f;
        const bool pass = ok1 && ok2 && delta == delta2 && sr.effective_rank == 2u &&
                sr.clamped && norm > 0.0 && norm <= 0.05 * hidden_norm + 1e-9 &&
                sr.max_hidden_cosine < 1e-6 && in_span &&
                std::fabs(sr.residual_fraction - std::sqrt(0.5)) < 1e-6;
        log.check(pass, "geometry.subspace_steer_bounded",
                  "rank=" + std::to_string(sr.effective_rank) +
                  " norm=" + fmt_double(norm) +
                  " ratio=" + fmt_double(sr.norm_ratio) +
                  " hidden_cos=" + fmt_double(sr.max_hidden_cosine));
        ok = ok && pass;

        // Matched controls and typed cut-wires.
        SubspaceSteerConfig off_cfg = scfg;
        off_cfg.enabled = false;
        SubspaceSteerResult off_res;
        std::vector<float> off_delta;
        bool off_zero = true;
        const bool off_ok = subspace_steer_direction(
                direction, d, basis, 2u, hidden, d, off_cfg, off_delta, off_res) ==
                GeometryStatus::Ok && off_res.disabled;
        for (float f : off_delta) off_zero = off_zero && (f == 0.0f);

        const float orthogonal_dir[d] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        SubspaceSteerResult zero_res;
        std::vector<float> zero_delta;
        const bool zero_proj_ok = subspace_steer_direction(
                orthogonal_dir, d, basis, 2u, hidden, d, scfg, zero_delta, zero_res) ==
                GeometryStatus::Ok && zero_res.zero_projection;

        const float zero_dir[d] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        SubspaceSteerResult deg_res;
        std::vector<float> deg_delta;
        const bool zero_dir_rej = subspace_steer_direction(
                zero_dir, d, basis, 2u, hidden, d, scfg, deg_delta, deg_res) ==
                GeometryStatus::Degenerate;

        float nan_dir[d] = {3.0f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f};
        nan_dir[0] = std::numeric_limits<float>::quiet_NaN();
        SubspaceSteerResult nan_res;
        std::vector<float> nan_delta;
        const bool nan_rej = subspace_steer_direction(
                nan_dir, d, basis, 2u, hidden, d, scfg, nan_delta, nan_res) ==
                GeometryStatus::NonFiniteInput;

        const float dup_basis[2 * d] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                       1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        SubspaceSteerResult dup_res;
        std::vector<float> dup_delta;
        const bool dup_ok = subspace_steer_direction(
                direction, d, dup_basis, 2u, hidden, d, scfg, dup_delta, dup_res) ==
                GeometryStatus::Ok && dup_res.effective_rank == 1u;

        const bool controls = off_ok && off_zero && zero_proj_ok && zero_dir_rej &&
                nan_rej && dup_ok;
        log.check(controls, "geometry.subspace_steer_controls",
                  std::string("disabled=") + (off_ok ? "noop" : "bad") +
                  " zero_proj=" + (zero_proj_ok ? "noop" : "bad") +
                  " zero_dir=" + (zero_dir_rej ? "NODATA:degenerate" : "bad") +
                  " nan=" + (nan_rej ? "NODATA:non-finite-input" : "bad") +
                  " dup_rank=" + std::to_string(dup_res.effective_rank));
        ok = ok && controls;
    }

    return ok;
}

bool run_geometry_mode(const Options & opts) {
    CanaryLog log;
    const bool ok = run_geometry_canaries(log);

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"v7_geometry_canaries\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"checks_passed\":" << log.passed
        << ",\"checks_failed\":" << log.failed
        << ",\"execution_class\":\"" << cyber_llama::geometry::geometry_execution_class() << "\""
        << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
        << "}";
    const bool emit_ok = emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl);
    log.check(emit_ok, "geometry.receipt_emit",
              opts.out_jsonl.empty() ? "stdout" : opts.out_jsonl);
    const bool final_ok = ok && emit_ok;
    std::cout << (final_ok ? "PASS " : "FAIL ") << "geometry.summary"
              << " :: passed=" << log.passed << " failed=" << log.failed << "\n";
    std::cout.flush();
    return final_ok;
}

// =============================================================================
// Looped-transformer modes 0-2 baseline + mode 3 accelerated fixed point (R330)
// =============================================================================
//
// Mode 3 is opt-in and scalar-verifiable without a model: the same reference
// functions the graph uses are pinned here against exact hand cases, the commit
// plan, and the bounded KV-memory telemetry. Modes 0-2 are re-checked as the
// unchanged baseline (enum values, names, evaluation counts, commit positions)
// so an accidental mode-3 edit that shifts them is caught.

struct LoopModeSummary {
    bool        modes_0_2_ok = false;
    bool        mode3_ok = false;
    std::string mode3_status = "NODATA:not-run";
    int32_t     mode3_plan_steps = 0;
    int32_t     mode3_commits = 0;
    // R368 additive: Mode 4 explicit RK4 residual integrator.
    bool        mode4_ok = false;
    std::string mode4_status = "NODATA:not-run";
    int32_t     mode4_plan_steps = 0;
    int32_t     mode4_commits = 0;
    double      kv_ratio = 0.0;
    bool        kv_within_budget = false;
};

bool run_loop_mode_canaries(CanaryLog & log, LoopModeSummary * summary) {
#if !CYBER_SC_HAVE_LOOPED_TRANSFORMER
    log.check(true, "loop.mode3", "status=NODATA:header-absent");
    log.check(true, "loop.mode4", "status=NODATA:header-absent");
    if (summary != nullptr) {
        summary->mode3_status = "NODATA:header-absent";
        summary->mode4_status = "NODATA:header-absent";
    }
    return true;
#else
    using namespace cyber_llama::loop;
    LoopModeSummary out;

    // ---- Baseline: modes 0-2 keep their pinned v7 semantics. ----------------
    bool baseline_ok = true;
    {
        const bool enums =
                static_cast<int32_t>(LoopMode::OFF) == 0 &&
                static_cast<int32_t>(LoopMode::ANCHORED_BANACH_CORE) == 1 &&
                static_cast<int32_t>(LoopMode::HEUN_RK2_MIDPOINT) == 2 &&
                static_cast<int32_t>(LoopMode::ACCELERATED_FIXED_POINT) == 3;
        const bool names =
                std::string(loop_mode_name(LoopMode::OFF)) == "OFF" &&
                std::string(loop_mode_name(LoopMode::ANCHORED_BANACH_CORE)) ==
                        "ANCHORED_BANACH_CORE" &&
                std::string(loop_mode_name(LoopMode::HEUN_RK2_MIDPOINT)) ==
                        "HEUN_RK2_MIDPOINT" &&
                std::string(loop_mode_name(static_cast<LoopMode>(9))) == "UNKNOWN";
        const bool counts =
                core_evaluations_per_step(0) == 0 &&
                core_evaluations_per_step(1) == 1 &&
                core_evaluations_per_step(2) == 2 &&
                core_evaluations_per_step(99) == 0 &&
                total_core_evaluations(0, 5) == 1 &&
                total_core_evaluations(1, 5) == 5 &&
                total_core_evaluations(2, 5) == 10 &&
                total_core_evaluations(2, 1) == 1;
        const bool validation =
                validate_loop_config(0, 3, -1, -1, 0.35f, 0.65f, 16, false).ok() &&
                validate_loop_config(1, 3, -1, -1, 0.35f, 0.65f, 16, true).ok() &&
                validate_loop_config(2, 3, -1, -1, 0.35f, 0.65f, 16, true).ok();

        LoopCommitStep plan[32];
        const int32_t n0 = loop_commit_plan(0, 5, plan, 32);
        const bool plan0 = n0 == 1 && plan[0].commit_state && plan[0].final_pass &&
                plan[0].pass == 0 && plan[0].stage == 0;
        const int32_t n1 = loop_commit_plan(1, 5, plan, 32);
        int32_t c1 = 0;
        bool shape1 = n1 == 5;
        for (int32_t i = 0; i < n1; ++i) {
            c1 += plan[i].commit_state ? 1 : 0;
            shape1 = shape1 && plan[i].stage == 0 &&
                    plan[i].final_pass == (i == n1 - 1);
        }
        const bool last1_commit = n1 > 0 && plan[n1 - 1].commit_state;
        const int32_t n2 = loop_commit_plan(2, 5, plan, 32);
        int32_t c2 = 0;
        bool shape2 = n2 == 10;
        for (int32_t i = 0; i < n2; ++i) {
            c2 += plan[i].commit_state ? 1 : 0;
            shape2 = shape2 && plan[i].stage == (i % 2) &&
                    plan[i].final_pass == (i >= n2 - 2);
        }
        const bool plans = plan0 && shape1 && c1 == 1 && last1_commit &&
                shape2 && c2 == 1 && plan[n2 - 1].commit_state && plan[n2 - 1].stage == 1;
        baseline_ok = enums && names && counts && validation && plans;
        log.check(baseline_ok, "loop.modes_0_2_preserved",
                  std::string("enums=") + (enums ? "ok" : "bad") +
                  " names=" + (names ? "ok" : "bad") +
                  " counts=" + (counts ? "ok" : "bad") +
                  " validation=" + (validation ? "ok" : "bad") +
                  " plans=" + (plans ? "ok" : "bad"));
    }

    bool mode3_ok = true;

    // ---- Mode 3 enum / name / validation / evaluation telemetry. ------------
    {
        const bool identity =
                static_cast<int32_t>(LoopMode::ACCELERATED_FIXED_POINT) == 3 &&
                std::string(loop_mode_name(LoopMode::ACCELERATED_FIXED_POINT)) ==
                        "ACCELERATED_FIXED_POINT";
        const auto valid = validate_loop_config(3, 3, -1, -1, 0.35f, 0.65f, 16, true);
        const bool valid_ok = valid.ok() && valid.bounds.valid &&
                valid.bounds.start == 4 && valid.bounds.end == 12;
        const auto bad_mode = validate_loop_config(99, 3, -1, -1, 0.35f, 0.65f, 16, true);
        const bool bad_mode_ok = !bad_mode.ok() &&
                bad_mode.error == LoopConfigError::INVALID_MODE &&
                std::string(loop_config_error_reason(bad_mode.error)) ==
                        "NODATA:loop-invalid-mode";
        const auto bad_arch = validate_loop_config(3, 3, -1, -1, 0.35f, 0.65f, 16, false);
        const bool bad_arch_ok = !bad_arch.ok() &&
                bad_arch.error == LoopConfigError::UNSUPPORTED_ARCH &&
                std::string(loop_config_error_reason(bad_arch.error)) ==
                        "NODATA:loop-unsupported-arch";
        const bool counts =
                core_evaluations_per_step(3) == 1 &&
                total_core_evaluations(3, 1) == 1 &&
                total_core_evaluations(3, 3) == 3 &&
                total_core_evaluations(3, 8) == 8 &&
                total_core_evaluations(3, 99) == 8; // n_loops clamps to [1, 8]
        const bool pass_alpha_ok =
                std::fabs(pass_alpha(0.5f, 0.9f, 1) - 0.5f) < 1e-6f &&
                std::fabs(pass_alpha(0.5f, 0.9f, 2) - 0.45f) < 1e-6f &&
                pass_alpha(2.0f, 0.9f, 1) == 1.0f &&
                pass_alpha(0.0f, 0.9f, 4) == 0.01f;
        const bool ok = identity && valid_ok && bad_mode_ok && bad_arch_ok &&
                counts && pass_alpha_ok;
        mode3_ok = mode3_ok && ok;
        log.check(ok, "loop.mode3_validation_telemetry",
                  std::string("name=") +
                  (identity ? "ACCELERATED_FIXED_POINT" : "bad") +
                  " bounds=[" + std::to_string(valid.bounds.start) + "," +
                  std::to_string(valid.bounds.end) + ")" +
                  " total(n=8)=" + std::to_string(total_core_evaluations(3, 8)) +
                  " bad_mode=" + loop_config_error_reason(bad_mode.error) +
                  " bad_arch=" + loop_config_error_reason(bad_arch.error));
    }

    // ---- Mode 3 final-pass-only commit plan + shadow commit. ----------------
    {
        bool ok = !loop_should_commit_state(3, 3, 0, 0) &&
                !loop_should_commit_state(3, 3, 1, 0) &&
                loop_should_commit_state(3, 3, 2, 0) &&
                loop_should_commit_state(3, 3, 2, 1) && // stage is ignored for mode 3
                !loop_should_commit_state(3, 3, 3, 0);
        LoopCommitStep plan[32];
        const int32_t n = loop_commit_plan(3, 3, plan, 32);
        int32_t commits = 0;
        ok = ok && n == 3;
        for (int32_t i = 0; i < n; ++i) {
            commits += plan[i].commit_state ? 1 : 0;
            ok = ok && plan[i].stage == 0 &&
                    plan[i].final_pass == (i == n - 1);
        }
        ok = ok && commits == 1 && plan[2].commit_state;
        ok = ok && loop_commit_plan(3, 3, plan, 2) == 0 &&
                loop_commit_plan(9, 3, plan, 32) == 0 &&
                loop_commit_plan(3, 3, nullptr, 32) == 0;

        const float init[3] = {1.0f, 2.0f, 3.0f};
        const float evals[6] = {10.0f, 11.0f, 12.0f, 20.0f, 21.0f, 22.0f};
        float committed[3] = {0.0f, 0.0f, 0.0f};
        float shadow[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ok = ok && simulate_shadow_state_commit(
                        init, evals, 2, 3, committed, shadow) == LoopStateStatus::OK &&
                committed[0] == 20.0f && committed[1] == 1.0f && committed[2] == 2.0f &&
                shadow[0] == 10.0f && shadow[3] == 20.0f &&
                simulate_shadow_state_commit(
                        nullptr, evals, 2, 3, committed, shadow) ==
                        LoopStateStatus::INVALID_ARGS;
        out.mode3_plan_steps = n;
        out.mode3_commits = commits;
        mode3_ok = mode3_ok && ok;
        log.check(ok, "loop.mode3_commit_plan",
                  "steps=" + std::to_string(n) + " commits=" + std::to_string(commits) +
                  " final_pass_only=true shadow_last_only=" +
                  (committed[0] == 20.0f ? "true" : "false"));
    }

    // ---- Mode 3 scalar heavy-ball update: hand cases + typed reset. ---------
    {
        bool ok = true;
        const AcceleratedFixedPointStep fix =
                accelerated_fixed_point_update(1.5f, 0.0f, 1.5f, 0.35f, 0.65f, 1.5f, 0.0f);
        ok = ok && fix.h_next == 1.5f && fix.v_next == 0.0f && !fix.reset;

        const AcceleratedFixedPointStep s1 =
                accelerated_fixed_point_update(1.0f, 0.0f, 0.8f, 0.5f, 0.5f, 1.0f, 0.0f);
        ok = ok && std::fabs(s1.v_next - (-0.1f)) < 1e-6f &&
                std::fabs(s1.h_next - 0.9f) < 1e-6f && !s1.reset;
        const AcceleratedFixedPointStep s2 =
                accelerated_fixed_point_update(s1.h_next, s1.v_next, 0.8f, 0.5f, 0.5f, 1.0f, 0.0f);
        ok = ok && std::fabs(s2.v_next - (-0.1f)) < 1e-6f &&
                std::fabs(s2.h_next - 0.8f) < 1e-6f;

        const AcceleratedFixedPointStep inertia =
                accelerated_fixed_point_update(0.0f, 2.0f, 0.0f, 1.0f, 0.5f, 0.0f, 0.0f);
        ok = ok && std::fabs(inertia.v_next - 1.0f) < 1e-6f &&
                std::fabs(inertia.h_next - 1.0f) < 1e-6f;
        const AcceleratedFixedPointStep clipped =
                accelerated_fixed_point_update(0.0f, 100.0f, 1.0f, 1.0f, 1.0f, 0.0f, 3.0f);
        ok = ok && clipped.v_next == 3.0f && clipped.h_next == 3.0f;

        const float nan = std::numeric_limits<float>::quiet_NaN();
        const AcceleratedFixedPointStep bad_eval =
                accelerated_fixed_point_update(2.0f, 0.0f, nan, 0.5f, 0.5f, 5.0f, 0.0f);
        ok = ok && bad_eval.reset && bad_eval.h_next == 5.0f && bad_eval.v_next == 0.0f;
        const AcceleratedFixedPointStep bad_h =
                accelerated_fixed_point_update(nan, 0.0f, 1.0f, 0.5f, 0.5f, 5.0f, 0.0f);
        ok = ok && bad_h.reset && bad_h.h_next == 5.0f && bad_h.v_next == 0.0f;

        const AcceleratedFixedPointStep det_a =
                accelerated_fixed_point_update(0.7f, -0.2f, 0.4f, 0.3f, 0.8f, 0.7f, 2.0f);
        const AcceleratedFixedPointStep det_b =
                accelerated_fixed_point_update(0.7f, -0.2f, 0.4f, 0.3f, 0.8f, 0.7f, 2.0f);
        ok = ok && det_a.h_next == det_b.h_next && det_a.v_next == det_b.v_next &&
                det_a.reset == det_b.reset;

        const bool momentum_ok =
                std::fabs(accelerated_momentum(0.65f) - 0.65f) < 1e-6f &&
                accelerated_momentum(1.0f) == 0.9f &&
                accelerated_momentum(9.0f) == 0.9f &&
                accelerated_momentum(-1.0f) == 0.0f &&
                accelerated_momentum(nan) == 0.0f;
        mode3_ok = mode3_ok && ok && momentum_ok;
        log.check(ok && momentum_ok, "loop.mode3_scalar_update",
                  std::string("hand_v=") + fmt_double(s1.v_next) +
                  " hand_h=" + fmt_double(s1.h_next) +
                  " clamped_v=" + fmt_double(clipped.v_next) +
                  " reset=" + loop_state_status_reason(LoopStateStatus::NON_FINITE_STATE) +
                  " momentum_max=" + fmt_double(accelerated_momentum(9.0f)));
    }

    // ---- Mode 3 row reference: fixed point, trust region, typed failures. --
    {
        bool ok = true;
        const float anchor[4] = {1.0f, -2.0f, 3.0f, -4.0f};
        const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ok = ok && accelerated_fixed_point_step(
                        anchor, anchor, zero, anchor, 4, 0.35f, 0.65f, true,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_out, v_out) == LoopStateStatus::OK &&
                std::memcmp(h_out, anchor, sizeof(anchor)) == 0;
        for (float v : v_out) {
            ok = ok && v == 0.0f;
        }

        const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        const float huge_v[4] = {1e30f, 1e30f, 1e30f, 1e30f};
        ok = ok && accelerated_fixed_point_step(
                        anchor, ones, huge_v, ones, 4, 1.0f, 0.9f, false,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_out, v_out) == LoopStateStatus::OK;
        for (int32_t i = 0; i < 4; ++i) {
            ok = ok && std::isfinite(v_out[i]) && std::fabs(v_out[i]) < 5.0f;
        }

        const float h_mid[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        const float eval_big[4] = {4.0f, 4.0f, 4.0f, 4.0f};
        const float anchor_pm[4] = {1.0f, -1.0f, 1.0f, -1.0f};
        float h_on[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_on[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h_off[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_off[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float h_again[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v_again[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ok = ok && accelerated_fixed_point_step(
                        anchor_pm, h_mid, zero, eval_big, 4, 0.5f, 0.65f, true,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_on, v_on) == LoopStateStatus::OK &&
                accelerated_fixed_point_step(
                        anchor_pm, h_mid, zero, eval_big, 4, 0.5f, 0.65f, false,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_off, v_off) == LoopStateStatus::OK &&
                std::fabs(h_on[0] - h_off[0]) > 1e-3f &&
                accelerated_fixed_point_step(
                        anchor_pm, h_mid, zero, eval_big, 4, 0.5f, 0.65f, true,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_again, v_again) == LoopStateStatus::OK &&
                std::memcmp(h_on, h_again, sizeof(h_on)) == 0 &&
                std::memcmp(v_on, v_again, sizeof(v_on)) == 0;

        const float eval_nan[4] = {1.0f, 2.0f,
                                   std::numeric_limits<float>::quiet_NaN(), 4.0f};
        float h_reset[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
        float v_reset[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
        ok = ok && accelerated_fixed_point_step(
                        anchor, ones, zero, eval_nan, 4, 0.5f, 0.65f, true,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_reset, v_reset) ==
                        LoopStateStatus::NON_FINITE_STATE &&
                std::memcmp(h_reset, anchor, sizeof(anchor)) == 0;
        for (float v : v_reset) {
            ok = ok && v == 0.0f;
        }
        ok = ok && accelerated_fixed_point_step(
                        nullptr, ones, zero, ones, 4, 0.5f, 0.65f, true,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_out, v_out) ==
                        LoopStateStatus::INVALID_ARGS &&
                accelerated_fixed_point_step(
                        anchor, ones, zero, ones, 0, 0.5f, 0.65f, true,
                        1e-6f, 0.5f, 2.0f, 2.0f, h_out, v_out) ==
                        LoopStateStatus::INVALID_ARGS &&
                std::string(loop_state_status_reason(LoopStateStatus::INVALID_ARGS)) ==
                        "NODATA:invalid-args" &&
                std::string(loop_state_status_reason(LoopStateStatus::NON_FINITE_STATE)) ==
                        "NODATA:loop-state-non-finite";

        mode3_ok = mode3_ok && ok;
        log.check(ok, "loop.mode3_row_reference",
                  std::string("fixed_point_exact=true norm_match_delta=") +
                  fmt_double(std::fabs(h_on[0] - h_off[0])) +
                  " trust_region_v=" + fmt_double(v_out[0]) +
                  " nonfinite=" + loop_state_status_reason(
                          LoopStateStatus::NON_FINITE_STATE));
    }

    // ---- Mode 3 acceleration at equal core evaluations vs mode 1. ----------
    {
        auto run_mode1 = [](float c, float b, float a0, float g, int n) {
            float h = 0.0f;
            const float anchor = 0.0f;
            for (int p = 0; p < n; ++p) {
                const float a = pass_alpha(a0, g, p + 1);
                const float h_in = (p == 0) ? h : (1.0f - a) * anchor + a * h;
                h = c * h_in + b;
            }
            return h;
        };
        auto run_mode3 = [](float c, float b, float a0, float g, int n) {
            const float anchor[1] = {0.0f};
            float h[1] = {0.0f};
            float v[1] = {0.0f};
            const float mu = accelerated_momentum(g);
            for (int p = 0; p < n; ++p) {
                const float a = pass_alpha(a0, g, p + 1);
                const float eval[1] = {c * h[0] + b};
                float h_out[1] = {0.0f};
                float v_out[1] = {0.0f};
                if (accelerated_fixed_point_step(
                            anchor, h, v, eval, 1, a, mu, false, 1e-6f, 0.5f,
                            2.0f, 2.0f, h_out, v_out) != LoopStateStatus::OK) {
                    return std::numeric_limits<float>::quiet_NaN();
                }
                h[0] = h_out[0];
                v[0] = v_out[0];
            }
            return h[0];
        };
        const float star = 0.1f / (1.0f - 0.9f);
        const float e1 = std::fabs(run_mode1(0.9f, 0.1f, 0.5f, 0.9f, 8) - star);
        const float e3 = std::fabs(run_mode3(0.9f, 0.1f, 0.5f, 0.9f, 8) - star);
        const bool ok = std::isfinite(e1) && std::isfinite(e3) && e3 < e1 &&
                run_mode3(0.9f, 0.1f, 0.5f, 0.9f, 8) ==
                        run_mode3(0.9f, 0.1f, 0.5f, 0.9f, 8);
        mode3_ok = mode3_ok && ok;
        log.check(ok, "loop.mode3_acceleration_vs_mode1",
                  "equal_evals=8 mode1_err=" + fmt_double(e1) +
                  " mode3_err=" + fmt_double(e3) + " deterministic=true");
    }

    // ---- Bounded loop KV memory telemetry. ---------------------------------
    {
        const LoopKvBudget at_boundary = evaluate_loop_kv_budget(1000u, 1250u);
        const LoopKvBudget over = evaluate_loop_kv_budget(1000u, 1300u);
        const LoopKvBudget zero = evaluate_loop_kv_budget(0u, 0u);
        const LoopKvBudget bad = evaluate_loop_kv_budget(1000u, 1000u, -1.0);
        const bool ok =
                at_boundary.within_budget &&
                at_boundary.status == LoopStateStatus::OK &&
                at_boundary.ratio == 1.25 &&
                std::string(at_boundary.reason) == "OK" &&
                !over.within_budget &&
                over.status == LoopStateStatus::KV_BUDGET_EXCEEDED &&
                std::string(over.reason) == "RED:kv-budget-exceeded" &&
                zero.within_budget && zero.ratio == 1.0 &&
                !bad.within_budget && bad.status == LoopStateStatus::INVALID_ARGS &&
                std::string(bad.reason) == "NODATA:kv-max-ratio-invalid" &&
                modelled_looped_kv_bytes(1000u, 4, true) == 1000u &&
                modelled_looped_kv_bytes(1000u, 4, false) == 4000u &&
                modelled_looped_kv_bytes(1000u, 99, false) == 8000u &&
                modelled_looped_kv_bytes(0u, 4, false) == 0u;
        out.kv_ratio = at_boundary.ratio;
        out.kv_within_budget = at_boundary.within_budget;
        mode3_ok = mode3_ok && ok;
        log.check(ok, "loop.mode3_kv_telemetry",
                  "ratio=" + fmt_double(at_boundary.ratio) +
                  " boundary=within" +
                  " over=" + over.reason +
                  " invalid=" + bad.reason +
                  " shared=" + std::to_string(modelled_looped_kv_bytes(1000u, 4, true)) +
                  " unshared=" + std::to_string(modelled_looped_kv_bytes(1000u, 4, false)));
    }

    bool mode4_ok = true;

    // ---- Mode 4 enum / name / validation / evaluation telemetry. ----------
    {
        const bool identity =
                static_cast<int32_t>(LoopMode::RK4_RESIDUAL) == 4 &&
                std::string(loop_mode_name(LoopMode::RK4_RESIDUAL)) ==
                        "RK4_RESIDUAL" &&
                kRk4Stages == 4 && kRk4FinalStage == 3;
        const auto valid = validate_loop_config(4, 3, -1, -1, 0.35f, 0.65f, 16, true);
        const bool valid_ok = valid.ok() && valid.bounds.valid &&
                valid.bounds.start == 4 && valid.bounds.end == 12;
        bool range_ok = true;
        for (int32_t mode = 0; mode <= 4; ++mode) {
            range_ok = range_ok &&
                    validate_loop_config(mode, 3, -1, -1, 0.35f, 0.65f, 16, true).ok();
        }
        const auto bad5 = validate_loop_config(5, 3, -1, -1, 0.35f, 0.65f, 16, true);
        const bool bad5_ok = !bad5.ok() &&
                bad5.error == LoopConfigError::INVALID_MODE &&
                std::string(loop_config_error_reason(bad5.error)) ==
                        "NODATA:loop-invalid-mode";
        const auto neg = validate_loop_config(-1, 3, -1, -1, 0.35f, 0.65f, 16, true);
        const bool neg_ok = !neg.ok() && neg.error == LoopConfigError::INVALID_MODE;
        const auto bad_arch =
                validate_loop_config(4, 3, -1, -1, 0.35f, 0.65f, 16, false);
        const bool bad_arch_ok = !bad_arch.ok() &&
                bad_arch.error == LoopConfigError::UNSUPPORTED_ARCH &&
                std::string(loop_config_error_reason(bad_arch.error)) ==
                        "NODATA:loop-unsupported-arch";
        const bool counts =
                core_evaluations_per_step(4) == 4 &&
                total_core_evaluations(4, -4) == 1 &&
                total_core_evaluations(4, 0) == 1 &&
                total_core_evaluations(4, 1) == 1 &&
                total_core_evaluations(4, 2) == 8 &&
                total_core_evaluations(4, 3) == 12 &&
                total_core_evaluations(4, 8) == 32 &&
                total_core_evaluations(4, 99) == 32 &&
                core_evaluations_per_step(5) == 0;
        const bool ok = identity && valid_ok && range_ok && bad5_ok && neg_ok &&
                bad_arch_ok && counts;
        mode4_ok = mode4_ok && ok;
        log.check(ok, "loop.mode4_validation_telemetry",
                  std::string("name=") + (identity ? "RK4_RESIDUAL" : "bad") +
                  " bounds=[" + std::to_string(valid.bounds.start) + "," +
                  std::to_string(valid.bounds.end) + ")" +
                  " range_0_4=" + (range_ok ? "ok" : "bad") +
                  " mode5=" + loop_config_error_reason(bad5.error) +
                  " total(n=8)=" + std::to_string(total_core_evaluations(4, 8)));
    }

    // ---- Mode 4 final-pass final-stage-only commit plan. -------------------
    {
        bool ok = !loop_should_commit_state(4, 3, 0, 0) &&
                !loop_should_commit_state(4, 3, 0, 3) &&
                !loop_should_commit_state(4, 3, 1, 3) &&
                !loop_should_commit_state(4, 3, 2, 0) &&
                !loop_should_commit_state(4, 3, 2, 2) &&
                loop_should_commit_state(4, 3, 2, 3) &&
                !loop_should_commit_state(4, 3, 2, 4) &&
                !loop_should_commit_state(4, 3, 3, 3) &&
                !loop_should_commit_state(4, 1, 0, 0) &&
                loop_should_commit_state(4, 1, 0, 3) &&
                !loop_should_commit_state(5, 3, 2, 3);

        LoopCommitStep plan[40];
        const int32_t n = loop_commit_plan(4, 3, plan, 40);
        int32_t commits = 0;
        ok = ok && n == 12;
        for (int32_t i = 0; i < n; ++i) {
            commits += plan[i].commit_state ? 1 : 0;
            ok = ok && plan[i].pass == (i / 4) &&
                    plan[i].stage == (i % 4) &&
                    plan[i].final_pass == (i / 4 == 2);
        }
        ok = ok && commits == 1 && plan[11].commit_state &&
                plan[11].pass == 2 && plan[11].stage == 3 &&
                plan[11].final_pass;

        const int32_t n1 = loop_commit_plan(4, 1, plan, 40);
        int32_t commits1 = 0;
        ok = ok && n1 == 4;
        for (int32_t i = 0; i < n1; ++i) {
            commits1 += plan[i].commit_state ? 1 : 0;
            ok = ok && plan[i].stage == i && plan[i].pass == 0 &&
                    plan[i].final_pass;
        }
        ok = ok && commits1 == 1 && plan[3].commit_state;

        const int32_t n8 = loop_commit_plan(4, 8, plan, 40);
        int32_t commits8 = 0;
        ok = ok && n8 == 32;
        for (int32_t i = 0; i < n8; ++i) {
            commits8 += plan[i].commit_state ? 1 : 0;
            ok = ok && plan[i].pass == (i / 4) && plan[i].stage == (i % 4) &&
                    plan[i].final_pass == (i / 4 == 7);
        }
        ok = ok && commits8 == 1 && plan[31].commit_state &&
                plan[31].pass == 7 && plan[31].stage == 3;

        LoopCommitStep sentinel;
        sentinel.pass = -123;
        plan[0] = sentinel;
        ok = ok && loop_commit_plan(4, 3, plan, 11) == 0 &&
                plan[0].pass == -123 &&
                loop_commit_plan(4, 3, nullptr, 40) == 0 &&
                loop_commit_plan(5, 3, plan, 40) == 0 &&
                loop_commit_plan(4, 99, plan, 40) == 32 &&
                plan[31].commit_state && plan[31].pass == 7;
        out.mode4_plan_steps = n;
        out.mode4_commits = commits;
        mode4_ok = mode4_ok && ok;
        log.check(ok, "loop.mode4_commit_plan",
                  "steps=" + std::to_string(n) + " commits=" + std::to_string(commits) +
                  " final_pass_stage3_only=true" +
                  " n1_steps=" + std::to_string(n1) +
                  " n8_steps=" + std::to_string(n8));
    }

    // ---- Mode 4 scalar RK4 weights/update: exactness + convergence. --------
    {
        bool ok = true;
        for (float ap : {0.01f, 0.35f, 0.5f, 0.65f, 1.0f}) {
            const Rk4ResidualStepWeights w = rk4_residual_weights(ap);
            ok = ok && std::fabs(w.s - ap) < 1e-6f &&
                    std::fabs(w.k_weight1 - ap / 6.0f) < 1e-6f &&
                    std::fabs(w.k_weight2 - ap / 3.0f) < 1e-6f &&
                    std::fabs(w.k_weight3 - ap / 3.0f) < 1e-6f &&
                    std::fabs(w.k_weight4 - ap / 6.0f) < 1e-6f &&
                    std::fabs(w.k_weight1 + w.k_weight2 + w.k_weight3 +
                              w.k_weight4 - ap) < 1e-6f &&
                    w.out_weight_h >= 0.0f && w.out_weight_h <= 1.0f &&
                    w.out_weight_h >= 0.375f &&
                    w.out_weight_eval1 >= 0.0f && w.out_weight_eval1 <= 0.25f &&
                    w.out_weight_eval2 >= 0.0f && w.out_weight_eval2 <= 0.25f &&
                    w.out_weight_eval3 >= 0.0f && w.out_weight_eval3 <= 0.25f &&
                    w.out_weight_eval4 >= 0.0f && w.out_weight_eval4 <= 0.25f &&
                    std::fabs(w.out_weight_h + w.out_weight_eval1 +
                              w.out_weight_eval2 + w.out_weight_eval3 +
                              w.out_weight_eval4 - 1.0f) < 1e-5f &&
                    w.stage3_weight_h > 0.0f && w.stage3_weight_h <= 1.0f &&
                    w.stage3_weight_eval1 <= 0.0f &&
                    w.stage3_weight_eval1 >= -0.25f &&
                    w.stage3_weight_eval2 >= 0.0f &&
                    w.stage3_weight_eval2 <= 0.5f &&
                    w.stage4_weight_h > 0.0f && w.stage4_weight_h <= 1.0f &&
                    w.stage4_weight_eval1 >= 0.0f &&
                    w.stage4_weight_eval1 <= 0.25f &&
                    w.stage4_weight_eval2 <= 0.0f &&
                    w.stage4_weight_eval2 >= -0.5f &&
                    w.stage4_weight_eval3 >= 0.0f &&
                    w.stage4_weight_eval3 <= 1.0f;
        }
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        ok = ok && rk4_residual_weights(nan).s == 0.01f &&
                rk4_residual_weights(-1.0f).s == 0.01f &&
                rk4_residual_weights(2.0f).s == 1.0f &&
                rk4_residual_weights(inf).s == 0.01f;

        for (float ap : {0.01f, 0.35f, 0.5f, 0.65f, 1.0f}) {
            ok = ok && rk4_residual_update(1.5f, 1.5f, 1.5f, 1.5f, 1.5f, ap) == 1.5f;
            const Rk4ResidualScalarStep fp =
                    rk4_residual_scalar_update(1.5f, -9.0f, 1.5f, 1.5f, 1.5f,
                                               1.5f, ap);
            ok = ok && !fp.reset && fp.status == LoopStateStatus::OK &&
                    fp.h_next == 1.5f;
        }

        // Constant residual: dh/ds = c with F(h) = h + c is integrated exactly.
        for (float s : {0.01f, 0.35f, 0.7f, 1.0f}) {
            const float h = -0.25f;
            const float c = 1.75f;
            const float f1 = h + c;
            const float h2 = h + 0.5f * s * (f1 - h);
            const float f2 = h2 + c;
            const float h3 = h + 0.5f * s * (f2 - h2);
            const float f3 = h3 + c;
            const float h4 = h + s * (f3 - h3);
            const float f4 = h4 + c;
            const float got = rk4_residual_update(h, f1, f2, f3, f4, s);
            ok = ok && std::fabs(got - (h + s * c)) < 1e-5f;
        }

        // Cubic residual: Simpson quadrature is exact for degree <= 3.
        {
            const double s = 0.7;
            const double h = 0.3;
            auto p = [](double u) {
                return 1.0 + 2.0 * u + 3.0 * u * u + 4.0 * u * u * u;
            };
            const double e1 = h + p(0.0);
            const double h2 = h + 0.5 * s * (e1 - h);
            const double e2 = h2 + p(0.5 * s);
            const double h3 = h + 0.5 * s * (e2 - h2);
            const double e3 = h3 + p(0.5 * s);
            const double h4 = h + s * (e3 - h3);
            const double e4 = h4 + p(s);
            const float got = rk4_residual_update(
                    static_cast<float>(h), static_cast<float>(e1),
                    static_cast<float>(e2), static_cast<float>(e3),
                    static_cast<float>(e4), static_cast<float>(s));
            const double exact = h + s + s * s + s * s * s + s * s * s * s;
            ok = ok && std::fabs(static_cast<double>(got) - exact) < 1e-5;
        }

        // Contractive ODE dh/ds = -h (F = 0): fourth-order convergence versus
        // two-eval Heun RK2 and single-eval Banach.
        auto integrate_rk4 = [](int n_steps) {
            const float dt = 1.0f / static_cast<float>(n_steps);
            float h = 1.0f;
            for (int i = 0; i < n_steps; ++i) {
                h = rk4_residual_update(h, 0.0f, 0.0f, 0.0f, 0.0f, dt);
            }
            return h;
        };
        auto integrate_heun = [](int n_steps) {
            const float dt = 1.0f / static_cast<float>(n_steps);
            float h = 1.0f;
            for (int i = 0; i < n_steps; ++i) {
                h = heun_rk2_midpoint_update(h, 0.0f, 0.0f, dt);
            }
            return h;
        };
        const double exact_e = std::exp(-1.0);
        const double err2 = std::fabs(integrate_rk4(2) - exact_e);
        const double err4 = std::fabs(integrate_rk4(4) - exact_e);
        const double err8 = std::fabs(integrate_rk4(8) - exact_e);
        const double err32 = std::fabs(integrate_rk4(32) - exact_e);
        const double heun32 = std::fabs(integrate_heun(32) - exact_e);
        const double ratio1 = err4 / err8;
        const double ratio2 = err2 / err4;
        const bool convergence_ok =
                err2 > 0.0 && err4 > 0.0 && err8 > 0.0 && err32 > 0.0 &&
                ratio1 > 12.0 && ratio1 < 20.0 &&
                ratio2 > 12.0 && ratio2 < 25.0 &&
                heun32 > 0.0 && err32 < heun32 * 0.05 &&
                err32 < exact_e * 1e-2 &&
                integrate_rk4(8) == integrate_rk4(8);

        const float s = 0.5f;
        const float rk4_one = rk4_residual_update(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, s);
        const float heun_one = heun_rk2_midpoint_update(1.0f, 0.0f, 0.0f, s);
        const float banach_one = 1.0f - s;
        const double exact_half = std::exp(-0.5);
        const bool cutwire_ok =
                std::fabs(rk4_one - heun_one) > 1e-3f &&
                std::fabs(rk4_one - banach_one) > 1e-3f &&
                std::fabs(static_cast<double>(rk4_one) - exact_half) <
                        std::fabs(static_cast<double>(heun_one) - exact_half) &&
                std::fabs(static_cast<double>(rk4_one) - exact_half) <
                        std::fabs(static_cast<double>(banach_one) - exact_half);
        ok = ok && convergence_ok && cutwire_ok;
        mode4_ok = mode4_ok && ok;
        log.check(ok, "loop.mode4_scalar_rk4",
                  "order_ratio=" + fmt_double(ratio1) +
                  " order_ratio2=" + fmt_double(ratio2) +
                  " err32=" + fmt_double(err32) +
                  " heun32=" + fmt_double(heun32) +
                  " vs_heun=" + (cutwire_ok ? "win" : "bad") +
                  " deterministic=true");
    }

    // ---- Mode 4 guards: non-finite fail-closed and typed reset. -----------
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        bool ok = rk4_residual_update(2.0f, nan, 1.0f, 1.0f, 1.0f, 0.5f) == 2.0f &&
                rk4_residual_update(2.0f, 1.0f, nan, 1.0f, 1.0f, 0.5f) == 2.0f &&
                rk4_residual_update(2.0f, 1.0f, 1.0f, inf, 1.0f, 0.5f) == 2.0f &&
                rk4_residual_update(2.0f, 1.0f, 1.0f, 1.0f, nan, 0.5f) == 2.0f &&
                rk4_residual_update(2.0f, 1.0f, 1.0f, 1.0f, 1.0f, nan) == 2.0f &&
                rk4_residual_update(2.0f, 1.0f, 1.0f, 1.0f, 1.0f, inf) == 2.0f &&
                std::isnan(rk4_residual_update(nan, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f));

        const Rk4ResidualScalarStep bad_eval =
                rk4_residual_scalar_update(2.0f, 7.0f, 1.0f, 1.0f, nan, 1.0f, 0.5f);
        const Rk4ResidualScalarStep bad_inf =
                rk4_residual_scalar_update(2.0f, 7.0f, 1.0f, 1.0f, 1.0f, inf, 0.5f);
        const Rk4ResidualScalarStep bad_h =
                rk4_residual_scalar_update(nan, 7.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.5f);
        const Rk4ResidualScalarStep bad_anchor =
                rk4_residual_scalar_update(2.0f, nan, 1.0f, 1.0f, 1.0f, nan, 0.5f);
        const Rk4ResidualScalarStep bad_all =
                rk4_residual_scalar_update(nan, nan, 1.0f, 1.0f, 1.0f, nan, 0.5f);
        const Rk4ResidualScalarStep bad_alpha =
                rk4_residual_scalar_update(1.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.0f, nan);
        ok = ok &&
                bad_eval.reset && bad_eval.status == LoopStateStatus::NON_FINITE_STATE &&
                bad_eval.h_next == 7.0f &&
                bad_inf.reset && bad_inf.status == LoopStateStatus::NON_FINITE_STATE &&
                bad_inf.h_next == 7.0f &&
                bad_h.reset && bad_h.status == LoopStateStatus::NON_FINITE_STATE &&
                bad_h.h_next == 7.0f &&
                bad_anchor.reset &&
                bad_anchor.status == LoopStateStatus::NON_FINITE_STATE &&
                bad_anchor.h_next == 2.0f &&
                bad_all.reset && bad_all.status == LoopStateStatus::NON_FINITE_STATE &&
                bad_all.h_next == 0.0f &&
                !bad_alpha.reset && bad_alpha.status == LoopStateStatus::OK &&
                std::isfinite(bad_alpha.h_next) &&
                std::fabs(bad_alpha.h_next -
                          rk4_residual_update(1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                              0.01f)) < 1e-6f &&
                std::string(loop_state_status_reason(
                        LoopStateStatus::NON_FINITE_STATE)) ==
                        "NODATA:loop-state-non-finite" &&
                std::string(loop_state_status_reason(
                        LoopStateStatus::INVALID_ARGS)) == "NODATA:invalid-args";
        mode4_ok = mode4_ok && ok;
        log.check(ok, "loop.mode4_guards_nonfinite",
                  std::string("eval_reset=") + loop_state_status_reason(
                          bad_eval.status) +
                  " anchor_reset=" + fmt_double(bad_eval.h_next) +
                  " all_reset_h=" + fmt_double(bad_all.h_next) +
                  " alpha_clamped=" + fmt_double(bad_alpha.h_next));
    }

    // ---- Mode 4 bounded KV telemetry (1.25 hard ratio). --------------------
    {
        using namespace cyber_llama::loop;
        const LoopKvBudget boundary = evaluate_loop_kv_budget(4000u, 5000u);
        const LoopKvBudget over = evaluate_loop_kv_budget(4000u, 5200u);
        const LoopKvBudget zero = evaluate_loop_kv_budget(0u, 0u);
        const LoopKvBudget bad = evaluate_loop_kv_budget(4000u, 4000u, -1.0);
        const bool ok = boundary.within_budget &&
                boundary.status == LoopStateStatus::OK &&
                boundary.ratio == kLoopKvMaxRatio &&
                std::string(boundary.reason) == "OK" &&
                !over.within_budget &&
                over.status == LoopStateStatus::KV_BUDGET_EXCEEDED &&
                std::string(over.reason) == "RED:kv-budget-exceeded" &&
                zero.within_budget && zero.ratio == 1.0 &&
                !bad.within_budget && bad.status == LoopStateStatus::INVALID_ARGS &&
                std::string(bad.reason) == "NODATA:kv-max-ratio-invalid" &&
                modelled_looped_kv_bytes(1000u, 4, true) == 1000u &&
                modelled_looped_kv_bytes(1000u, 4, false) == 4000u &&
                modelled_looped_kv_bytes(1000u, 99, false) == 8000u;
        mode4_ok = mode4_ok && ok;
        log.check(ok, "loop.mode4_kv_telemetry",
                  "ratio=" + fmt_double(boundary.ratio) +
                  " boundary=within" +
                  " over=" + over.reason +
                  " invalid=" + bad.reason +
                  " shared=" + std::to_string(modelled_looped_kv_bytes(1000u, 4, true)) +
                  " unshared=" + std::to_string(modelled_looped_kv_bytes(1000u, 4, false)));
    }

    out.modes_0_2_ok = baseline_ok;
    out.mode3_ok = mode3_ok;
    out.mode3_status = mode3_ok ? "OBSERVED" : "FAIL";
    out.mode4_ok = mode4_ok;
    out.mode4_status = mode4_ok ? "OBSERVED" : "FAIL";
    if (summary != nullptr) {
        *summary = out;
    }
    return baseline_ok && mode3_ok && mode4_ok;
#endif
}

// =============================================================================
// Latest loop-module canaries (R368, additive)
// =============================================================================
//
// Optional canaries for the R313/R320/R321/R324/R328 loop prototypes. Each
// header is __has_include-guarded and each referenced symbol is weak: a tree
// without the header reports NODATA:header-absent; a build where the header
// exists but the module is not linked into libllama reports NODATA:not-linked
// and never leaves an unresolved symbol. Fixtures are deterministic and
// synthetic; no model, GPU or network is used.

bool loop_sha256_hex_ok(const std::string & s) {
    if (s.size() != 64u) {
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

template <typename FnPtr>
bool loop_sym_present(FnPtr fn) {
    return fn != nullptr;
}

struct LoopExtraSummary {
    bool        stability_ok = false;
    bool        lowrank_ok = false;
    bool        kv_bus_ok = false;
    bool        latent_steer_ok = false;
    bool        arch_bench_ok = false;
    std::string stability_status = "NODATA:not-run";
    std::string lowrank_status = "NODATA:not-run";
    std::string kv_bus_status = "NODATA:not-run";
    std::string latent_steer_status = "NODATA:not-run";
    std::string arch_bench_status = "NODATA:not-run";
    uint32_t    observed = 0;
    uint32_t    nodata = 0;
};

bool loop_extra_arm_ok(bool observed_ok, const std::string & status) {
    return observed_ok || status.rfind("NODATA:", 0) == 0;
}

bool run_loop_extra_module_canaries(CanaryLog & log, LoopExtraSummary * summary) {
    LoopExtraSummary out;

    // -------------------------------------------------------------------------
    // 1. loop_stability_analyzer (R320)
    // -------------------------------------------------------------------------
#if !CYBER_SC_HAVE_LOOP_STABILITY
    out.stability_status = "NODATA:header-absent";
    ++out.nodata;
    log.check(true, "loop.stability_analyzer", "status=NODATA:header-absent");
#else
    {
        using namespace cyber_llama::loop_stability;
        const bool linked =
                loop_sym_present(&execution_class) &&
                loop_sym_present(&claim) &&
                loop_sym_present(&scope_note) &&
                loop_sym_present(&status_reason) &&
                loop_sym_present(&status_ok) &&
                loop_sym_present(&mode_name) &&
                loop_sym_present(&default_analyzer_config) &&
                loop_sym_present(&default_recommend_config) &&
                loop_sym_present(&analyzer_config_valid) &&
                loop_sym_present(&recommend_config_valid) &&
                loop_sym_present(&analyze_and_recommend) &&
                loop_sym_present(&verify_receipt) &&
                loop_sym_present(&canonical_json);
        if (!linked) {
            out.stability_status = "NODATA:not-linked";
            ++out.nodata;
            log.check(true, "loop.stability_analyzer", "status=NODATA:not-linked");
        } else {
            const bool meta_ok =
                    std::string(execution_class()) == "classical-cpu-deterministic" &&
                    std::string(claim()).find("no quantum") != std::string::npos &&
                    std::string(scope_note()).find("SYNTHETIC") != std::string::npos &&
                    std::string(status_reason(Status::Ok)) == "OK:analyzed" &&
                    status_ok(Status::Ok) &&
                    std::string(mode_name(RecommendedMode::Rk4Residual)) ==
                            "rk4-residual";
            AnalyzerConfig ac = default_analyzer_config();
            RecommendConfig rc = default_recommend_config();
            AnalyzerConfig bad_ac = ac;
            bad_ac.min_steps = 1;
            const bool cfg_ok = analyzer_config_valid(ac) &&
                    recommend_config_valid(rc) && !analyzer_config_valid(bad_ac);

            // 150-degree synthetic rotation trace: the shipped RK4 mode is the
            // deterministic equal-budget recommendation (verified in R320 tests).
            std::vector<double> hh;
            std::vector<double> ff;
            hh.reserve(48u);
            ff.reserve(48u);
            const double q = 0.8;
            const double pi = 3.14159265358979323846;
            const double theta = 5.0 * pi / 6.0;
            const double c = std::cos(theta);
            const double sn = std::sin(theta);
            double x0 = 1.0;
            double x1 = 0.0;
            for (int32_t k = 0; k < 24; ++k) {
                hh.push_back(x0);
                hh.push_back(x1);
                const double y0 = q * (c * x0 - sn * x1);
                const double y1 = q * (sn * x0 + c * x1);
                ff.push_back(y0);
                ff.push_back(y1);
                x0 = y0;
                x1 = y1;
            }
            CalibrationInput input;
            input.trace.dim = 2;
            input.trace.n_samples = 24;
            input.trace.h = hh.data();
            input.trace.f = ff.data();
            input.trace.n_rows = 1;
            ac.max_steps = 64;
            ac.target_tol = 1e-6;
            rc.eval_budget = 8;
            rc.target_tol = 1e-6;
            rc.allow_graph_change = false;

            const Report r1 = analyze_and_recommend(input, ac, rc);
            const Report r2 = analyze_and_recommend(input, ac, rc);
            Report tampered = r1;
            if (!tampered.receipt_sha256.empty()) {
                tampered.receipt_sha256[0] =
                        (tampered.receipt_sha256[0] == '0') ? '1' : '0';
            }
            const bool ok = meta_ok && cfg_ok &&
                    r1.analysis.status == Status::Ok &&
                    r1.analysis.samples_used > 0 &&
                    r1.recommendation.status == Status::Ok &&
                    r1.recommendation.mode == RecommendedMode::Rk4Residual &&
                    r1.recommendation.looped_transformer_mode == 4 &&
                    r1.recommendation.mode_name == "rk4-residual" &&
                    r1.recommendation.safe &&
                    r1.recommendation.params.core_evaluations_per_step == 4 &&
                    r1.recommendation.estimated_evaluation_cost == 8 &&
                    r1.recommendation.estimated_evaluation_cost <= rc.eval_budget &&
                    verify_receipt(r1) && verify_receipt(r2) &&
                    canonical_json(r1) == canonical_json(r2) &&
                    r1.receipt_sha256 == r2.receipt_sha256 &&
                    loop_sha256_hex_ok(r1.receipt_sha256) &&
                    !verify_receipt(tampered);
            out.stability_ok = ok;
            out.stability_status = ok ? "OBSERVED" : "FAIL";
            ++out.observed;
            log.check(ok, "loop.stability_analyzer",
                      std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                      " mode=" + r1.recommendation.mode_name +
                      " looped_mode=" +
                      std::to_string(r1.recommendation.looped_transformer_mode) +
                      " cost=" +
                      std::to_string(r1.recommendation.estimated_evaluation_cost) +
                      " receipt_ok=" + (verify_receipt(r1) ? "true" : "false"));
        }
    }
#endif

    // -------------------------------------------------------------------------
    // 2. loop_lowrank_modulator (R324)
    // -------------------------------------------------------------------------
#if !CYBER_SC_HAVE_LOOP_LOWRANK
    out.lowrank_status = "NODATA:header-absent";
    ++out.nodata;
    log.check(true, "loop.lowrank_modulator", "status=NODATA:header-absent");
#else
    {
        using namespace cyber_llama::loop_mod;
        const bool linked =
                loop_sym_present(&execution_class) &&
                loop_sym_present(&claim) &&
                loop_sym_present(&status_token) &&
                loop_sym_present(&status_is_ok) &&
                loop_sym_present(&status_is_nodata) &&
                loop_sym_present(&validate_config) &&
                loop_sym_present(&phase_gate) &&
                loop_sym_present(&validate_entry) &&
                loop_sym_present(&entry_energy) &&
                loop_sym_present(&entry_operator_norm) &&
                loop_sym_present(&entry_param_count) &&
                loop_sym_present(&entry_is_zero_modulation) &&
                loop_sym_present(&verify_receipt) &&
                loop_sym_present(&run_synthetic_task);
        if (!linked) {
            out.lowrank_status = "NODATA:not-linked";
            ++out.nodata;
            log.check(true, "loop.lowrank_modulator", "status=NODATA:not-linked");
        } else {
            Config cfg;
            cfg.dim = 4;
            cfg.n_loops = 2;
            cfg.rank_cap = 1;
            cfg.max_entries = 4;
            cfg.schedule = ScheduleMode::PerLoop;
            cfg.rights = Rights::Allowed;
            std::string why;
            const bool meta_ok =
                    std::string(execution_class()) == "classical-cpu-deterministic" &&
                    std::string(claim()).find("no quantum") != std::string::npos &&
                    std::string(status_token(Status::RedUnauthorized)) ==
                            "RED:unauthorized" &&
                    std::string(status_token(Status::NoDataEmpty)) ==
                            "NODATA:empty" &&
                    status_is_ok(Status::Ok) &&
                    status_is_nodata(Status::NoDataEmpty);
            const bool cfg_ok = validate_config(cfg, &why) == Status::Ok &&
                    phase_gate(cfg, 0u) == 1.0;

            AdapterEntry entry;
            entry.loop_index = 0;
            entry.kind = ModulationKind::LowRank;
            entry.rank = 1;
            entry.priority = 0;
            entry.a = {1.0, 0.0, 0.0, 0.0};
            entry.b = {2.0, 0.0, 0.0, 0.0};
            AdapterEntry zero = entry;
            zero.a.assign(4u, 0.0);
            zero.b.assign(4u, 0.0);
            AdapterEntry bad = entry;
            bad.rank = 2;
            std::string bad_why;
            const bool entry_ok =
                    validate_entry(cfg, entry, &why) == Status::Ok &&
                    entry_param_count(entry) == 8u &&
                    std::fabs(entry_energy(entry, 4) - 5.0) < 1e-12 &&
                    std::fabs(entry_operator_norm(entry, 4) - 2.0) < 1e-12 &&
                    !entry_is_zero_modulation(entry, 4) &&
                    entry_is_zero_modulation(zero, 4) &&
                    entry_energy(zero, 4) == 0.0 &&
                    validate_entry(cfg, bad, &bad_why) == Status::RedRankCap;
            Config defaults;
            const bool rights_ok =
                    defaults.rights == Rights::UnknownQuarantine;

            BenchConfig bc;
            bc.task = SyntheticTask::AlternatingStages;
            bc.mode = BenchMode::PerLoopAdapter;
            bc.dim = 4;
            bc.n_loops = 2;
            bc.rank_cap = 1;
            bc.train_samples = 8;
            bc.eval_samples = 4;
            bc.seed = 0x9e3779b97f4a7c15ULL;
            const BenchResult b1 = run_synthetic_task(bc);
            const BenchResult b2 = run_synthetic_task(bc);
            const bool bench_ok = b1.ok() && b1.status == Status::Ok &&
                    b1.guards_ok && b1.dim == 4 && b1.n_loops == 2 &&
                    b1.bank_entries >= 1u && b1.param_count > 0u &&
                    b1.effective_bytes_f32 == b1.param_count * 4u &&
                    std::isfinite(b1.eval_mse) &&
                    std::isfinite(b1.train_mse) &&
                    verify_receipt(b1.receipt) &&
                    b1.receipt.digest == b2.receipt.digest &&
                    b1.wire_bytes == b2.wire_bytes &&
                    b1.eval_mse == b2.eval_mse &&
                    b1.train_mse == b2.train_mse;
            BenchConfig bad_bc = bc;
            bad_bc.dim = 3;
            const BenchResult bb = run_synthetic_task(bad_bc);
            const bool bad_ok =
                    bb.status == Status::NoDataInvalidConfig &&
                    status_is_nodata(bb.status) &&
                    verify_receipt(bb.receipt);
            const bool ok = meta_ok && cfg_ok && entry_ok && rights_ok &&
                    bench_ok && bad_ok;
            out.lowrank_ok = ok;
            out.lowrank_status = ok ? "OBSERVED" : "FAIL";
            ++out.observed;
            log.check(ok, "loop.lowrank_modulator",
                      std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                      " bank_entries=" + std::to_string(b1.bank_entries) +
                      " params=" + std::to_string(b1.param_count) +
                      " wire=" + std::to_string(b1.wire_bytes) +
                      " receipt_ok=" + (verify_receipt(b1.receipt) ? "true" : "false"));
        }
    }
#endif

    // -------------------------------------------------------------------------
    // 3. loop_kv_memory_bus (R313)
    // -------------------------------------------------------------------------
#if !CYBER_SC_HAVE_LOOP_KV_BUS
    out.kv_bus_status = "NODATA:header-absent";
    ++out.nodata;
    log.check(true, "loop.kv_memory_bus", "status=NODATA:header-absent");
#else
    {
        using namespace cyber_llama::loopkv;
        const bool linked =
                loop_sym_present(&loop_kv_config_valid) &&
                loop_sym_present(&loop_kv_status_reason) &&
                loop_sym_present(&loop_kv_execution_class) &&
                loop_sym_present(&loop_kv_receipt) &&
                loop_sym_present(&cyber_sc_loopkv_bus_ctor) &&
                loop_sym_present(&cyber_sc_loopkv_bus_dtor) &&
                loop_sym_present(&cyber_sc_loopkv_bus_configure) &&
                loop_sym_present(&cyber_sc_loopkv_bus_ingest_base) &&
                loop_sym_present(&cyber_sc_loopkv_bus_ingest_loop_row) &&
                loop_sym_present(&cyber_sc_loopkv_bus_commit_final_pass) &&
                loop_sym_present(&cyber_sc_loopkv_bus_restore_row) &&
                loop_sym_present(&cyber_sc_loopkv_bus_is_committed) &&
                loop_sym_present(&cyber_sc_loopkv_bus_committed_loop) &&
                loop_sym_present(&cyber_sc_loopkv_bus_stats) &&
                loop_sym_present(&cyber_sc_loopkv_bus_last_reason) &&
                loop_sym_present(&cyber_sc_loopkv_bus_serialize);
        if (!linked) {
            out.kv_bus_status = "NODATA:not-linked";
            ++out.nodata;
            log.check(true, "loop.kv_memory_bus", "status=NODATA:not-linked");
        } else {
            alignas(LoopKvMemoryBus) unsigned char storage[sizeof(LoopKvMemoryBus)];
            cyber_sc_loopkv_bus_ctor(storage);

            LoopKvBusConfig cfg;
            cfg.head_dim = 128;
            cfg.n_loops = 3;
            cfg.rows_per_pass = 2;
            cfg.codec = LoopKvCodec::Lossless;
            cfg.max_ratio = kLoopKvMaxRatio;
            cfg.row_error_budget = 0.05;
            std::string why;
            bool ok = loop_kv_config_valid(cfg, &why) && why == "OK";
            LoopKvBusConfig bad_cfg = cfg;
            bad_cfg.max_ratio = 1.2500001;
            ok = ok && !loop_kv_config_valid(bad_cfg, &why) &&
                    why.rfind("NODATA:", 0) == 0;
            ok = ok &&
                    std::string(loop_kv_status_reason(LoopKvStatus::Ok)) == "OK" &&
                    std::string(loop_kv_status_reason(LoopKvStatus::OverBudget)) ==
                            "RED:kv-budget-exceeded" &&
                    std::string(loop_kv_execution_class()) ==
                            "CLASSICAL_CPU_NO_QUANTUM";

            auto make_row = [](uint32_t loop, uint32_t head, bool final_pass,
                               float bias) {
                LoopKvRowInput row;
                row.meta.loop_index = loop;
                row.meta.hop_index = 0;
                row.meta.layer = 0;
                row.meta.head = head;
                row.meta.kind = LoopKvRowKind::Key;
                row.meta.token_start = 0;
                row.meta.token_len = 1;
                row.meta.final_pass = final_pass;
                row.data.resize(128u);
                for (size_t i = 0; i < row.data.size(); ++i) {
                    const float x = 0.05f * static_cast<float>(i) +
                            0.3f * static_cast<float>(head) + bias;
                    row.data[i] = std::sin(x);
                }
                return row;
            };
            const std::vector<LoopKvRowInput> base = {
                    make_row(0, 0, false, 0.0f), make_row(0, 1, false, 0.0f)};
            const std::vector<LoopKvRowInput> shadow = {
                    make_row(1, 0, false, 0.0f), make_row(1, 1, false, 0.0f)};
            const std::vector<LoopKvRowInput> finalp = {
                    make_row(2, 0, true, 0.01f), make_row(2, 1, true, 0.01f)};

            ok = ok && cyber_sc_loopkv_bus_configure(storage, cfg) ==
                    LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_ingest_base(storage, base.data(),
                                                    base.size()) ==
                            LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_ingest_base(storage, base.data(), 1u) ==
                            LoopKvStatus::DuplicateRow;
            LoopKvRowInput bad_meta = shadow[0];
            bad_meta.meta.final_pass = true;
            ok = ok && cyber_sc_loopkv_bus_ingest_loop_row(storage, bad_meta) ==
                    LoopKvStatus::MetadataMismatch;
            ok = ok && cyber_sc_loopkv_bus_ingest_loop_row(storage, shadow[0]) ==
                    LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_ingest_loop_row(storage, shadow[1]) ==
                            LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_ingest_loop_row(storage, finalp[0]) ==
                            LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_ingest_loop_row(storage, finalp[1]) ==
                            LoopKvStatus::Ok;

            const LoopKvStats st1 = cyber_sc_loopkv_bus_stats(storage);
            const bool stats_ok = st1.status == LoopKvStatus::Ok &&
                    st1.base_rows == 2u && st1.shadow_rows == 2u &&
                    st1.staged_rows == 2u && st1.shared_rows == 2u &&
                    st1.base_bytes > 0u && st1.shadow_bytes > 0u &&
                    st1.kv_bytes_base == st1.base_bytes &&
                    st1.kv_bytes_looped == st1.base_bytes + st1.shadow_bytes &&
                    st1.ratio <= kLoopKvMaxRatio && st1.within_budget &&
                    st1.max_row_rel_error <= cfg.row_error_budget + 1e-12 &&
                    !st1.committed && st1.committed_loop == kLoopKvNoLoop;
            ok = ok && stats_ok;

            std::vector<float> got;
            ok = ok && cyber_sc_loopkv_bus_restore_row(storage, finalp[0].meta,
                                                       got) == LoopKvStatus::Ok &&
                    got.size() == finalp[0].data.size() &&
                    std::memcmp(got.data(), finalp[0].data.data(),
                                got.size() * sizeof(float)) == 0;

            std::vector<uint8_t> w1;
            std::vector<uint8_t> w2;
            ok = ok && cyber_sc_loopkv_bus_serialize(storage, w1) ==
                    LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_serialize(storage, w2) ==
                            LoopKvStatus::Ok &&
                    !w1.empty() && w1 == w2 &&
                    w1.size() >= kLoopKvHeaderBytes + kLoopKvTrailerBytes &&
                    w1[0] == 'K' && w1[1] == 'V' && w1[2] == 'M' && w1[3] == 'B';
            const LoopKvReceipt rec1 = loop_kv_receipt(w1, st1);
            const LoopKvReceipt rec2 = loop_kv_receipt(w1, st1);
            ok = ok && !rec1.canonical.empty() &&
                    rec1.canonical == rec2.canonical &&
                    rec1.receipt_sha256 == rec2.receipt_sha256 &&
                    loop_sha256_hex_ok(rec1.receipt_sha256) &&
                    rec1.within_budget;

            ok = ok && cyber_sc_loopkv_bus_commit_final_pass(storage, 1u) ==
                    LoopKvStatus::NotFinalPass &&
                    std::string(cyber_sc_loopkv_bus_last_reason(storage)) ==
                            "RED:kv-not-final-pass" &&
                    !cyber_sc_loopkv_bus_is_committed(storage);
            ok = ok && cyber_sc_loopkv_bus_commit_final_pass(storage, 2u) ==
                    LoopKvStatus::Ok &&
                    cyber_sc_loopkv_bus_is_committed(storage) &&
                    cyber_sc_loopkv_bus_committed_loop(storage) == 2u &&
                    cyber_sc_loopkv_bus_commit_final_pass(storage, 2u) ==
                            LoopKvStatus::AlreadyCommitted;
            const LoopKvStats st2 = cyber_sc_loopkv_bus_stats(storage);
            const uint32_t committed_loop_snapshot =
                    cyber_sc_loopkv_bus_committed_loop(storage);
            LoopKvRowMeta base_meta = finalp[0].meta;
            base_meta.loop_index = 0;
            base_meta.final_pass = false;
            std::vector<float> got_committed;
            const bool commit_ok = st2.committed && st2.shadow_rows == 0u &&
                    st2.staged_rows == 0u && st2.ratio == 1.0 &&
                    st2.kv_bytes_looped == st2.base_bytes &&
                    cyber_sc_loopkv_bus_restore_row(storage, base_meta,
                                                    got_committed) ==
                            LoopKvStatus::Ok &&
                    got_committed.size() == finalp[0].data.size() &&
                    std::memcmp(got_committed.data(), finalp[0].data.data(),
                                got_committed.size() * sizeof(float)) == 0;
            ok = ok && commit_ok;
            cyber_sc_loopkv_bus_dtor(storage);

            out.kv_bus_ok = ok;
            out.kv_bus_status = ok ? "OBSERVED" : "FAIL";
            ++out.observed;
            log.check(ok, "loop.kv_memory_bus",
                      std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                      " ratio=" + fmt_double(st1.ratio, 6) +
                      " shadow_rows=" + std::to_string(st1.shadow_rows) +
                      " staged_rows=" + std::to_string(st1.staged_rows) +
                      " committed_loop=" + std::to_string(committed_loop_snapshot) +
                      " wire_bytes=" + std::to_string(w1.size()));
        }
    }
#endif

    // -------------------------------------------------------------------------
    // 4. loop_latent_steer (R321)
    // -------------------------------------------------------------------------
#if !CYBER_SC_HAVE_LOOP_LATENT_STEER
    out.latent_steer_status = "NODATA:header-absent";
    ++out.nodata;
    log.check(true, "loop.latent_steer", "status=NODATA:header-absent");
#else
    {
        using namespace cyber_llama::loop_steer;
        const bool linked =
                loop_sym_present(&execution_class) &&
                loop_sym_present(&claim) &&
                loop_sym_present(&status_reason) &&
                loop_sym_present(&status_ok) &&
                loop_sym_present(&status_red) &&
                loop_sym_present(&mode_name) &&
                loop_sym_present(&verdict_name) &&
                loop_sym_present(&validate_config) &&
                loop_sym_present(&config_reason) &&
                loop_sym_present(&run_loop) &&
                loop_sym_present(&compare_modes) &&
                loop_sym_present(&loop_commits_state) &&
                loop_sym_present(&loop_safe_for_steering) &&
                loop_sym_present(&verify_receipt);
        if (!linked) {
            out.latent_steer_status = "NODATA:not-linked";
            ++out.nodata;
            log.check(true, "loop.latent_steer", "status=NODATA:not-linked");
        } else {
            const std::vector<double> truth = {0.8, -0.6, 0.4, 0.2,
                                               -0.3, 0.5, 0.1, -0.2};
            auto make_claim = [](uint64_t key, double value, double confidence) {
                EvidenceClaim claim;
                claim.key = key;
                claim.value = value;
                claim.confidence = confidence;
                claim.content_sha256 = 0xabc000ULL + key * 7ULL;
                claim.claimed_sha256 = claim.content_sha256;
                return claim;
            };
            TaskConfig cfg;
            cfg.dim = 8;
            cfg.loops = 12;
            cfg.alpha = 0.5;
            cfg.tol = 0.4;
            cfg.constraint_tol = 1e-3;
            cfg.goal.target = truth;
            cfg.evidence = {make_claim(0, truth[0] + 0.05, 0.9),
                            make_claim(2, truth[2] - 0.05, 0.9),
                            make_claim(4, truth[4] + 0.05, 0.9),
                            make_claim(6, truth[6] - 0.05, 0.9)};
            cfg.verifier_present = true;
            cfg.verifier_score = 0.8;
            cfg.trust_radius = 0.5;
            cfg.trust_decay = 0.97;
            cfg.momentum = 0.5;
            cfg.warmup = 1;
            cfg.require_evidence = true;

            const bool meta_ok =
                    std::string(execution_class()) == "classical-cpu-deterministic" &&
                    std::string(claim()).find("no quantum") != std::string::npos &&
                    std::string(claim()).find("no consciousness") !=
                            std::string::npos &&
                    std::string(status_reason(Status::Ok)) == "OK" &&
                    status_ok(Status::Ok) && status_red(Status::RedUnsafeCommit) &&
                    std::string(mode_name(Mode::Steered)) == "steered" &&
                    std::string(verdict_name(Verdict::Improved)) == "improved";
            const bool cfg_ok = validate_config(cfg) == Status::Ok &&
                    std::string(config_reason(cfg)) == "OK";

            const Result r1 = run_loop(cfg);
            const Result r2 = run_loop(cfg);
            Result tampered = r1;
            if (!tampered.receipt_sha256.empty()) {
                tampered.receipt_sha256[0] =
                        (tampered.receipt_sha256[0] == '0') ? '1' : '0';
            }
            const bool run_ok = r1.status == Status::Ok &&
                    r1.stats.commits == 1 &&
                    r1.commit_loops.size() == 1u &&
                    r1.commit_loops[0] == cfg.loops - 1 &&
                    r1.stats.post_commit_mutations == 0 &&
                    r1.h == r1.persistent && r1.steering_applied &&
                    verify_receipt(r1) && verify_receipt(r2) &&
                    loop_sha256_hex_ok(r1.receipt_sha256) &&
                    r1.receipt_sha256 == r2.receipt_sha256 &&
                    r1.h == r2.h && !verify_receipt(tampered);

            const ModeComparison cmp =
                    compare_modes(cfg, Mode::PlainLoop, Mode::Steered);
            const bool cmp_ok = cmp.verdict == Verdict::Improved &&
                    cmp.success_improved && cmp.candidate_not_worse &&
                    cmp.candidate_result.stats.success &&
                    !cmp.reference_result.stats.success &&
                    cmp.candidate_result.stats.final_residual <
                            cmp.reference_result.stats.final_residual &&
                    verify_receipt(cmp.candidate_result);
            const bool commit_rules_ok =
                    loop_commits_state(cfg.loops - 1, cfg.loops) &&
                    !loop_commits_state(0, cfg.loops) &&
                    !loop_commits_state(cfg.loops, cfg.loops) &&
                    !loop_commits_state(-1, cfg.loops) &&
                    loop_safe_for_steering(0, cfg.loops) &&
                    loop_safe_for_steering(cfg.loops - 1, cfg.loops) &&
                    !loop_safe_for_steering(cfg.loops, cfg.loops);

            TaskConfig unsafe = cfg;
            unsafe.commit_at_final_only = false;
            const Result ru = run_loop(unsafe);
            const bool unsafe_ok = ru.status == Status::RedUnsafeCommit &&
                    ru.stats.commits == 0 && ru.commit_loops.empty() &&
                    !ru.steering_applied && verify_receipt(ru);
            TaskConfig bad_cfg = cfg;
            bad_cfg.loops = 0;
            const Result rb = run_loop(bad_cfg);
            const bool bad_ok =
                    validate_config(bad_cfg) == Status::NoDataInvalidConfig &&
                    std::string(config_reason(bad_cfg)).rfind("NODATA:", 0) == 0 &&
                    rb.status == Status::NoDataInvalidConfig &&
                    verify_receipt(rb);
            const bool ok = meta_ok && cfg_ok && run_ok && cmp_ok &&
                    commit_rules_ok && unsafe_ok && bad_ok;
            out.latent_steer_ok = ok;
            out.latent_steer_status = ok ? "OBSERVED" : "FAIL";
            ++out.observed;
            log.check(ok, "loop.latent_steer",
                      std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                      " commits=" + std::to_string(r1.stats.commits) +
                      " verdict=" + verdict_name(cmp.verdict) +
                      " residual_delta=" + fmt_double(cmp.residual_delta) +
                      " unsafe=" + status_reason(ru.status));
        }
    }
#endif

    // -------------------------------------------------------------------------
    // 5. loop_architecture_benchmark (R328)
    // -------------------------------------------------------------------------
#if !CYBER_SC_HAVE_LOOP_ARCH_BENCH
    out.arch_bench_status = "NODATA:header-absent";
    ++out.nodata;
    log.check(true, "loop.architecture_benchmark", "status=NODATA:header-absent");
#else
    {
        using namespace cyber_llama::loop_bench;
        const bool linked =
                loop_sym_present(&execution_class) &&
                loop_sym_present(&claim) &&
                loop_sym_present(&boundary_notice) &&
                loop_sym_present(&status_token) &&
                loop_sym_present(&status_nodata) &&
                loop_sym_present(&validate_config) &&
                loop_sym_present(&default_config) &&
                loop_sym_present(&run_benchmark) &&
                loop_sym_present(&canonical_report_json) &&
                loop_sym_present(&verify_report) &&
                loop_sym_present(&is_sha256_hex);
        if (!linked) {
            out.arch_bench_status = "NODATA:not-linked";
            ++out.nodata;
            log.check(true, "loop.architecture_benchmark", "status=NODATA:not-linked");
        } else {
            const bool meta_ok =
                    std::string(execution_class()) == "classical-cpu-deterministic" &&
                    std::string(claim()).find("no quantum") != std::string::npos &&
                    std::string(boundary_notice()).find("SYNTHETIC") !=
                            std::string::npos &&
                    std::string(status_token(RunStatus::Ok)) == "OK" &&
                    std::string(status_token(RunStatus::RedDiverged)) ==
                            "RED:diverged" &&
                    status_nodata(RunStatus::NoDataUnavailable);
            Config cfg = default_config();
            cfg.dim = 8u;
            cfg.eval_budget = 64u;
            cfg.max_loops = 64u;
            cfg.determinism_check = true;
            cfg.tasks = {TaskFamily::Contraction, TaskFamily::DivergentTrap};
            cfg.arms = {Mechanism::PlainFixedCount, Mechanism::BanachDamped,
                        Mechanism::HeunRk2};
            std::string why;
            const bool cfg_ok = validate_config(cfg, &why);
            const Report r1 = run_benchmark(cfg);
            const Report r2 = run_benchmark(cfg);
            std::string err1;
            std::string err2;
            const bool verify1 = verify_report(r1, &err1);
            const bool verify2 = verify_report(r2, &err2);
            bool runs_ok = true;
            for (const RunRecord & run : r1.runs) {
                runs_ok = runs_ok &&
                        run.arm_evaluations <= cfg.eval_budget &&
                        run.dim == cfg.dim &&
                        run.reason == std::string(status_token(run.status)) &&
                        !run.task_name.empty() && !run.arm_name.empty();
            }
            Report tampered = r1;
            ++tampered.solved_runs;
            std::string err3;
            const bool tamper_rejected = !verify_report(tampered, &err3);
            Config bad_cfg = cfg;
            bad_cfg.dim = 3u;
            std::string bad_why;
            const bool bad_validate = !validate_config(bad_cfg, &bad_why) &&
                    !bad_why.empty();
            const Report rb = run_benchmark(bad_cfg);
            std::string err4;
            const bool bad_ok = bad_validate &&
                    rb.status == RunStatus::NoDataInvalidConfig &&
                    status_nodata(rb.status) &&
                    rb.reason == std::string(status_token(rb.status)) &&
                    verify_report(rb, &err4);
            const bool ok = meta_ok && cfg_ok &&
                    r1.status == RunStatus::Ok && r1.reason == "OK" &&
                    r1.synthetic && r1.deterministic &&
                    r1.execution_class == "classical-cpu-deterministic" &&
                    r1.resolved_tasks.size() == 2u &&
                    r1.resolved_arms.size() == 3u &&
                    r1.runs.size() == 6u && r1.families.size() == 2u &&
                    r1.ok_runs + r1.nodata_runs + r1.red_runs ==
                            r1.runs.size() &&
                    r1.solved_runs <= r1.runs.size() &&
                    verify1 && verify2 && err1.empty() && err2.empty() &&
                    runs_ok && tamper_rejected && bad_ok &&
                    is_sha256_hex(r1.receipt_sha256) &&
                    canonical_report_json(r1) == canonical_report_json(r2) &&
                    r1.receipt_sha256 == r2.receipt_sha256;
            out.arch_bench_ok = ok;
            out.arch_bench_status = ok ? "OBSERVED" : "FAIL";
            ++out.observed;
            log.check(ok, "loop.architecture_benchmark",
                      std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                      " runs=" + std::to_string(r1.runs.size()) +
                      " ok_runs=" + std::to_string(r1.ok_runs) +
                      " solved=" + std::to_string(r1.solved_runs) +
                      " tamper_rejected=" + (tamper_rejected ? "true" : "false"));
        }
    }
#endif

    if (summary != nullptr) {
        *summary = out;
    }
    return loop_extra_arm_ok(out.stability_ok, out.stability_status) &&
            loop_extra_arm_ok(out.lowrank_ok, out.lowrank_status) &&
            loop_extra_arm_ok(out.kv_bus_ok, out.kv_bus_status) &&
            loop_extra_arm_ok(out.latent_steer_ok, out.latent_steer_status) &&
            loop_extra_arm_ok(out.arch_bench_ok, out.arch_bench_status);
}

// =============================================================================
// Next-generation / KV prototype module canaries (R212, additive)
// =============================================================================
//
// Exercises only prototypes compiled into libllama by src/CMakeLists.txt.
// Deterministic synthetic fixtures, no model/GPU/network. Each module check is
// typed OBSERVED on success and carries typed NODATA/RED negatives. Prototypes
// that are present on disk but not built into libllama (e.g. KVEC
// kv_error_compensation) are reported as NODATA in the receipt, never green.

bool is_sha256_hex_r212(const std::string & s) {
    if (s.size() != 64u) {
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

struct R212ReasonerEvidenceCtx {
    std::vector<std::pair<std::string, cyber_llama::reasoner::EvidenceSpan>> entries;
    int calls = 0;
};

cyber_llama::reasoner::EvidenceResult r212_reasoner_evidence_cb(
        void * raw, const cyber_llama::reasoner::EvidenceRequest & req) {
    using namespace cyber_llama::reasoner;
    auto * ctx = static_cast<R212ReasonerEvidenceCtx *>(raw);
    ctx->calls++;
    EvidenceResult out;
    out.ok = false;
    out.reason = "NODATA:not-found";
    for (const auto & entry : ctx->entries) {
        if (entry.first == req.claim) {
            out.spans.push_back(entry.second);
            out.ok = true;
            out.reason.clear();
        }
    }
    return out;
}

struct R212ReasonerVerifyCtx {
    std::string verifier_id = "verifier-r212";
    std::vector<std::pair<std::string, std::string>> supported;
    int calls = 0;
};

cyber_llama::reasoner::VerifyResponse r212_reasoner_verify_cb(
        void * raw, const cyber_llama::reasoner::VerifyRequest & req) {
    using namespace cyber_llama::reasoner;
    auto * ctx = static_cast<R212ReasonerVerifyCtx *>(raw);
    ctx->calls++;
    VerifyResponse out;
    out.verifier_id = ctx->verifier_id;
    for (const auto & pair : ctx->supported) {
        if (pair.first == req.claim && pair.second == req.evidence.anchor) {
            out.verdict = TruthVerdict::Supported;
            out.cited_anchor = req.evidence.anchor;
            return out;
        }
    }
    out.verdict = TruthVerdict::Unknown;
    return out;
}

struct R212ReasonerJudgeCtx {
    std::string judge_id = "judge-r212";
    int calls = 0;
    cyber_llama::reasoner::JudgeRequest last;
};

cyber_llama::reasoner::JudgeResponse r212_reasoner_judge_cb(
        void * raw, const cyber_llama::reasoner::JudgeRequest & req) {
    using namespace cyber_llama::reasoner;
    auto * ctx = static_cast<R212ReasonerJudgeCtx *>(raw);
    ctx->calls++;
    ctx->last = req;
    JudgeResponse out;
    out.judge_id = ctx->judge_id;
    out.verdict = JudgeVerdict::Approved;
    out.reason = "synthetic-judge";
    return out;
}

struct NextgenSummary {
    bool multi_hop_ok = false;
    bool hop_compiler_ok = false;
    bool native_reasoner_ok = false;
    bool grammar_guard_ok = false;
    bool kvql_ok = false;
    bool knowledge_router_ok = false;
    bool dynamic_arch_ok = false;
    bool physics_steer_ok = false;
    // R330 additive: loop-solver / multi-timescale / latent-search modules.
    bool implicit_loop_ok = false;
    bool multi_timescale_ok = false;
    bool latent_loop_search_ok = false;
    std::string implicit_loop_status = "NODATA:not-run";
    std::string multi_timescale_status = "NODATA:not-run";
    std::string latent_loop_search_status = "NODATA:not-run";
    uint32_t extra_observed = 0;
    uint32_t extra_nodata = 0;
    // R368 additive: latest loop modules (R313/R320/R321/R324/R328).
    LoopExtraSummary loop_extras;
};

bool run_nextgen_module_canaries(CanaryLog & log, NextgenSummary * summary) {
    NextgenSummary out;

    // -------------------------------------------------------------------------
    // 1. cyber_llama::multi_hop (latent carry + guards + sealed receipt)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::multi_hop;
        LatentWorkspace input;
        input.data = {0.4, -0.7, 0.2, 0.9};

        MultiHopConfig cfg;
        cfg.schedule.hops.resize(2u);
        for (int h = 0; h < 2; ++h) {
            LayerWindow w;
            w.first_layer = h * 2;
            w.last_layer_exclusive = (h + 1) * 2;
            if (h == 0) {
                w.gated_kv = true;
            } else {
                w.shared_kv = true;
            }
            cfg.schedule.hops[static_cast<size_t>(h)].push_back(w);
        }
        cfg.halt.max_hops = 2;
        cfg.halt.min_hops = 1;
        cfg.guards.enforce_norm = true;
        cfg.guards.min_norm = 0.0;
        cfg.guards.max_norm = 1.0e6;
        cfg.guards.enforce_contraction = true;
        cfg.guards.max_contraction = 1.0;
        cfg.guards.contraction_slack = 1.0e-6;
        cfg.kv_budget.base_kv_bytes = 1000;
        cfg.kv_budget.shared_kv_bytes = 100;
        cfg.kv_budget.gated_kv_bytes = 100;
        cfg.kv_max_ratio = kDefaultKvMaxRatio;

        auto toy_executor = [](const LatentWorkspace & in,
                               const std::vector<LayerWindow> & windows,
                               int32_t, LatentWorkspace & out_state,
                               double * out_contraction) -> Status {
            if (windows.empty() || in.data.empty()) {
                return Status::LayerWindowInvalid;
            }
            const size_t d = in.data.size();
            out_state.data.resize(d);
            for (size_t i = 0; i < d; ++i) {
                const double v = 0.5 * in.data[i]
                        + 0.3 * in.data[(i + 1u) % d]
                        + 0.1 * in.data[(i + 2u) % d];
                out_state.data[i] = std::tanh(v);
            }
            if (out_contraction != nullptr) {
                *out_contraction = 0.9;
            }
            return Status::Ok;
        };

        const MultiHopReceipt r1 = run_multi_hop(input, cfg, toy_executor);
        const MultiHopReceipt r2 = run_multi_hop(input, cfg, toy_executor);

        LatentWorkspace bad = input;
        bad.data[1] = std::numeric_limits<double>::infinity();
        const MultiHopReceipt rb = run_multi_hop(bad, cfg, toy_executor);

        const bool ok = r1.status == Status::Ok && r1.hops_executed == 2 &&
                r1.telemetry.size() == 2u && r1.final_norm > 0.0 &&
                is_sha256_hex_r212(r1.receipt_sha256) &&
                is_sha256_hex_r212(r1.telemetry_sha256) &&
                r2.status == Status::Ok &&
                r1.receipt_sha256 == r2.receipt_sha256 &&
                rb.status == Status::NonFinite &&
                std::string(status_reason(rb.status)) == "NODATA:non-finite";
        out.multi_hop_ok = ok;
        log.check(ok, "nextgen.multi_hop_latent_carry",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " hops=" + std::to_string(r1.hops_executed) +
                  " receipt_sha256=" + r1.receipt_sha256 +
                  " control=" + status_reason(rb.status));
    }

    // -------------------------------------------------------------------------
    // 2. cyber_llama::hop_compiler (plan compile + receipt + KV cap negative)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::hop_compiler;
        ModelDescriptor d;
        d.name = "llama-r212-synth";
        d.family = ArchFamily::Llama;
        d.family_tag = "llama";
        d.n_layer = 32u;
        d.n_embd = 4096u;
        d.context_budget = 4096u;
        d.shared_kv_capable = true;
        d.gated_kv_capable = true;

        CompileRequest req;
        req.target_hops = 4u;
        req.min_hops = 1u;
        req.max_hops = 4u;
        req.kv_mode = KvPolicyMode::Auto;
        req.kv_max_ratio = kMaxKvRatio;
        req.base_kv_bytes = 1000u;
        req.gated_kv_bytes_per_hop = 125u;
        req.shared_kv_bytes = 0u;
        req.fallback_to_single_hop = false;

        const HopPlanReceipt r1 = compile_hop_plan(d, req);
        const HopPlanReceipt r2 = compile_hop_plan(d, req);

        CompileRequest over = req;
        over.kv_mode = KvPolicyMode::RequireGated;
        const HopPlanReceipt ro = compile_hop_plan(d, over);

        const bool ok = r1.status == Status::Ok && r1.ok() &&
                r1.hop_count == 4u && r1.core_begin == 8u &&
                r1.core_end == 24u && verify_receipt(r1) &&
                is_sha256_hex_r212(r1.digest) &&
                r1.digest == r2.digest &&
                ro.status == Status::KvBudgetExceeded &&
                std::string(ro.reason) == "RED:kv-budget-exceeded" &&
                reason_is_red(ro.status) && verify_receipt(ro);
        out.hop_compiler_ok = ok;
        log.check(ok, "nextgen.hop_compiler_plan",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " hops=" + std::to_string(r1.hop_count) +
                  " core=[" + std::to_string(r1.core_begin) + "," +
                  std::to_string(r1.core_end) + ")" +
                  " digest=" + r1.digest +
                  " cap_control=" + ro.reason);
    }

    // -------------------------------------------------------------------------
    // 3. cyber_llama::reasoner (native deterministic reasoning graph)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::reasoner;
        auto make_rule = [](const std::string & id, const std::string & prem,
                            const std::string & concl) {
            InferenceRule r;
            r.id = id;
            r.premises.push_back(prem);
            r.conclusion = concl;
            r.source = "rules";
            r.anchor = "rules#" + id;
            return r;
        };
        auto run_case = [&](bool with_evidence, ReasoningResult & out_result,
                            int & judge_calls) {
            ReasonerRequest req;
            req.question = with_evidence ? "synthetic multi-hop"
                                         : "synthetic insufficient";
            req.goal_claim = with_evidence ? "C" : "P";
            std::string why;
            req.graph.seal(&why);
            if (with_evidence) {
                req.rules.push_back(make_rule("r1", "A", "B"));
                req.rules.push_back(make_rule("r2", "B", "C"));
            }

            R212ReasonerEvidenceCtx ev;
            if (with_evidence) {
                EvidenceSpan sp;
                sp.text = "synthetic evidence A";
                sp.source = "kb";
                sp.anchor = "kb#1";
                ev.entries.push_back({"A", sp});
            }
            R212ReasonerVerifyCtx vc;
            if (with_evidence) {
                vc.supported.push_back({"A", "kb#1"});
            }
            R212ReasonerJudgeCtx jc;

            req.callbacks.fetch_evidence = &r212_reasoner_evidence_cb;
            req.callbacks.fetch_ctx = &ev;
            req.callbacks.verify = &r212_reasoner_verify_cb;
            req.callbacks.verify_ctx = &vc;
            req.callbacks.judge = &r212_reasoner_judge_cb;
            req.callbacks.judge_ctx = &jc;

            out_result = run_reasoner(req);
            judge_calls = jc.calls;
        };

        ReasoningResult ok_res;
        int ok_judge_calls = 0;
        run_case(true, ok_res, ok_judge_calls);
        ReasoningResult ok_res2;
        int ok2_judge_calls = 0;
        run_case(true, ok_res2, ok2_judge_calls);

        ReasoningResult nd_res;
        int nd_judge_calls = -1;
        run_case(false, nd_res, nd_judge_calls);

        bool citations_ok = false;
        for (const std::string & c : ok_res.answer.citations) {
            if (c == "kb#1") {
                citations_ok = true;
            }
        }
        const bool ok = ok_res.status == RunStatus::Ok &&
                ok_res.reason == "OK:verified" &&
                ok_res.answer.epistemic == EpistemicClass::Verified &&
                ok_res.answer.verified && ok_res.answer.judge_approved &&
                ok_res.answer.statement == "C" && citations_ok &&
                ok_res.metrics.rules_fired == 2u &&
                ok_judge_calls == 1 && ok_res.graph.verify_integrity() &&
                ok_res2.status == RunStatus::Ok &&
                ok_res2.trace_digest == ok_res.trace_digest &&
                ok_res2.graph.seal_digest == ok_res.graph.seal_digest &&
                nd_res.status == RunStatus::NoData &&
                nd_res.reason == "NODATA:insufficient-evidence" &&
                nd_res.answer.text == "NODATA:insufficient-evidence" &&
                !nd_res.answer.verified && nd_judge_calls == 0;
        out.native_reasoner_ok = ok;
        log.check(ok, "nextgen.native_reasoner_verified_chain",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " trace_digest=" + ok_res.trace_digest +
                  " rules_fired=" + std::to_string(ok_res.metrics.rules_fired) +
                  " evidence_absent=" + nd_res.reason);
    }

    // -------------------------------------------------------------------------
    // 4. cyber_llama::grammar_guard (schema-constrained decode state machine)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::grammar_guard;
        Schema obj = Schema::object();
        obj.add_field("name", Schema::string(), true);
        obj.add_field("age", Schema::integer(), false);

        const std::string prefix = "{\"name\":\"ada\",\"age\":";
        GrammarGuard ga(obj);
        GrammarGuard gb(obj);
        const Result fa = ga.feed(prefix);
        const Result fb1 = gb.feed("{\"name\"");
        const Result fb2 = gb.feed(":\"ada\",\"age\":");
        const bool chunk_ok = fa.ok() && fb1.ok() && fb2.ok() &&
                ga.state_sha256() == gb.state_sha256() &&
                is_sha256_hex_r212(ga.state_sha256());
        const Result ca = ga.feed("36}");
        const Result cb = gb.feed("36}");
        const Result fa_done = ga.finish();
        const Result fb_done = gb.finish();
        const bool accept_ok = chunk_ok && ca.ok() && cb.ok() &&
                fa_done.ok() && fb_done.ok() && ga.complete() && gb.complete();

        GrammarGuard gc(obj);
        const Result mismatch = gc.feed("{\"age\":1}");
        GrammarGuard gd(obj);
        const Result trunc_feed = gd.feed("{\"name\":\"ada\"");
        const Result trunc = gd.finish();
        const bool reject_ok = mismatch.status == Status::SchemaMismatch &&
                std::string(mismatch.reason) == "RED:schema-mismatch" &&
                trunc_feed.ok() && trunc.status == Status::Truncated &&
                std::string(trunc.reason) == "NODATA:truncated-input" &&
                status_is_nodata(trunc.status);

        const bool ok = accept_ok && reject_ok;
        out.grammar_guard_ok = ok;
        log.check(ok, "nextgen.grammar_guard_schema_decode",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " state_sha256=" + ga.state_sha256() +
                  " mismatch=" + mismatch.reason +
                  " truncated=" + trunc.reason);
    }

    // -------------------------------------------------------------------------
    // 5. cyber_llama::kvquant (KVQL compression ladder + tamper fail-closed)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::kvquant;
        std::vector<float> data(256u);
        uint64_t lcg = 0x0DDC0FFEE1234567ULL;
        auto next_unit = [&lcg]() {
            lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<double>(lcg >> 11) * (1.0 / 9007199254740992.0);
        };
        for (float & v : data) {
            v = static_cast<float>(-1.0 + 2.0 * next_unit());
        }
        data[data.size() / 3u] = 50.0f; // heavy outlier exercises rotation

        KvQuantConfig cfg;
        cfg.block_size = 32u;
        cfg.bits = 4u;
        cfg.mode = KvQuantMode::Symmetric;
        cfg.rotate = true;
        cfg.lossless_raw = false;

        std::vector<uint8_t> wire1;
        std::vector<uint8_t> wire2;
        KvQuantStats st1;
        KvQuantStats st2;
        const KvQuantStatus e1 = kv_quant_encode(
                data.data(), data.size(), cfg, wire1, &st1);
        const KvQuantStatus e2 = kv_quant_encode(
                data.data(), data.size(), cfg, wire2, &st2);
        std::vector<float> back;
        KvQuantStats dst;
        const KvQuantStatus d1 = kv_quant_decode(
                wire1.data(), wire1.size(), back, &dst);

        double se = 0.0, sr = 0.0;
        if (back.size() == data.size()) {
            for (size_t i = 0; i < data.size(); ++i) {
                const double diff = static_cast<double>(data[i]) -
                                    static_cast<double>(back[i]);
                se += diff * diff;
                sr += static_cast<double>(data[i]) * static_cast<double>(data[i]);
            }
        }
        const double rel = std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);

        const KvQuantReceipt rcpt = kv_quant_receipt(wire1, st1);
        const std::string digest_hex = kv_quant_digest_hex(rcpt.digest);
        const std::string canonical = kv_quant_receipt_canonical(rcpt);

        const uint8_t ladder[3] = {8u, 2u, 4u};
        uint8_t bits_out = 99u;
        const KvQuantStatus sel = kv_quant_select_bits(
                data.data(), data.size(), cfg, ladder, 3u, 1.0, bits_out);
        uint8_t bits_bad = 99u;
        const KvQuantStatus sel_bad = kv_quant_select_bits(
                data.data(), data.size(), cfg, ladder, 3u, 1e-9, bits_bad);

        std::vector<uint8_t> tampered = wire1;
        tampered.back() ^= 0x01u;
        std::vector<float> junk;
        const KvQuantStatus bad_checksum = kv_quant_decode(
                tampered.data(), tampered.size(), junk);
        tampered = wire1;
        tampered[0] = 'X';
        const KvQuantStatus bad_magic = kv_quant_decode(
                tampered.data(), tampered.size(), junk);
        const KvQuantStatus bad_trunc = kv_quant_decode(
                wire1.data(), wire1.size() - 1u, junk);

        const bool ok = kv_quant_config_valid(cfg) && e1 == KvQuantStatus::Ok &&
                e2 == KvQuantStatus::Ok && d1 == KvQuantStatus::Ok &&
                wire1 == wire2 && back.size() == data.size() &&
                st1.bits_used == 4u && st1.rotated &&
                st1.wire_bytes == static_cast<uint64_t>(wire1.size()) &&
                st1.raw_bytes == data.size() * sizeof(float) &&
                wire1.size() < st1.raw_bytes &&
                std::isfinite(rel) && rel <= 0.30 &&
                std::fabs(rel - st1.rel_frobenius_error) < 1e-6 &&
                is_sha256_hex_r212(digest_hex) &&
                canonical.rfind("kvq-receipt/v1", 0) == 0u &&
                sel == KvQuantStatus::Ok && bits_out == 2u &&
                sel_bad == KvQuantStatus::ErrorBudgetUnsatisfiable &&
                bits_bad == 0u &&
                bad_checksum == KvQuantStatus::ChecksumMismatch &&
                bad_magic == KvQuantStatus::BadMagic &&
                bad_trunc == KvQuantStatus::TruncatedWire;
        out.kvql_ok = ok;
        log.check(ok, "nextgen.kvql_codec_roundtrip_tamper",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " codec=KVQL bits=" + std::to_string(st1.bits_used) +
                  " wire=" + std::to_string(wire1.size()) +
                  "/" + std::to_string(st1.raw_bytes) +
                  " rel_err=" + fmt_double(rel) +
                  " digest=" + digest_hex +
                  " tamper=" + kv_quant_status_reason(bad_checksum));
    }

    // -------------------------------------------------------------------------
    // 6. cyber_llama::knowledge (grounded router + citation + steering plan)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::knowledge;
        EvidenceCandidate c;
        c.id = "ev-r212-1";
        c.claim_key = "aurora_port";
        c.claim_value = "8443";
        c.text = "The synthetic Aurora Protocol listens on port 8443.";
        c.title = "synthetic aurora_port";
        c.source = SourceKind::Web;
        c.source_uri = "https://synthetic.example/aurora";
        c.rights = Rights::Permissive;
        c.confidence = 0.9;
        c.score_hint = 1;
        c.content_sha256 = sha256_hex(c.text);

        AdapterSpec spec;
        spec.kind = AdapterKind::Local;
        spec.name = "synthetic-local";
        spec.fn = [c](const AdapterRequest &) {
            AdapterResult ar;
            ar.candidates.push_back(c);
            return ar;
        };

        RouteRequest req;
        req.query_text = "What port does the synthetic Aurora Protocol use?";
        req.adapters.push_back(spec);
        req.config.now_ns = 1000000u;
        const RoutingResult routed = route_knowledge(req);

        AnswerRequest areq;
        areq.question = req.query_text;
        areq.claims.push_back({"aurora_port", "synthetic Aurora port", "8443"});
        const ComposedAnswer ans = compose_grounded_answer(areq, routed);

        std::string bad_cit = ans.citations.empty() ? std::string() : ans.citations[0];
        const size_t pos = bad_cit.find("synthetic.example");
        if (pos != std::string::npos) {
            bad_cit.replace(pos, 17u, "evil.example");
        }
        const bool cit_tamper_rejected = !ans.citations.empty() &&
                !validate_citation(bad_cit, c).valid;

        SteeringPlanConfig spcfg;
        spcfg.n_layer = 8u;
        spcfg.il_start = 1u;
        spcfg.il_end = 3u;
        spcfg.basis_count = 4u;
        spcfg.max_norm_ratio = 0.2;
        spcfg.target_claim_key = "aurora_port";
        const SteeringPlan plan = build_steering_plan(routed, spcfg);
        SteeringPlanConfig missing_cfg = spcfg;
        missing_cfg.target_claim_key = "missing_key";
        const SteeringPlan missing_plan = build_steering_plan(routed, missing_cfg);

        const bool ok = routed.stats.accepted == 1u &&
                routed.records.size() == 1u &&
                routed.records[0].disposition == EvidenceDisposition::Accepted &&
                validate_citation(routed.records[0].citation, c).valid &&
                is_sha256_hex_r212(routed.digest) &&
                ans.overall == EpistemicClass::Fact && ans.grounded &&
                ans.claims.size() == 1u && ans.claims[0].value == "8443" &&
                ans.text.find("FACT") != std::string::npos &&
                ans.text.find(c.source_uri) != std::string::npos &&
                is_sha256_hex_r212(ans.digest) && cit_tamper_rejected &&
                plan.valid && plan.plan_only && !plan.mutates_model &&
                plan.host_seam == "host.apply_subspace_cvec" &&
                plan.max_norm_ratio == 0.15 &&
                is_sha256_hex_r212(plan.direction_sha256) &&
                !missing_plan.valid &&
                missing_plan.nodata == "NODATA:no-grounded-evidence";
        out.knowledge_router_ok = ok;
        log.check(ok, "nextgen.knowledge_router_grounded",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " accepted=" + std::to_string(routed.stats.accepted) +
                  " digest=" + routed.digest +
                  " missing=" + missing_plan.nodata);
    }

    // -------------------------------------------------------------------------
    // 7. cyber_llama::dynarch (registry probe + capability negotiation)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::dynarch;
        const DynamicArchRegistry & reg = DynamicArchRegistry::builtin();

        ArchDescriptor d;
        d.name = "llama-r212-synth";
        d.type = ArchType::Llama;
        d.type_name = "llama";
        d.n_layers = 32u;
        d.d_model = 4096u;
        d.n_heads = 32u;
        d.n_kv_heads = 8u;
        d.context_length = 8192u;
        d.quantization = "q4_k_m";
        d.kv_shared_policy = KvSharedPolicy::Separate;

        const ArchProbeResult p = reg.probe(d);
        CapabilityRequest req;
        req.required_context = 4096u;
        req.required_loops = 1u;
        const CapabilityNegotiation n_ok = reg.negotiate(d, req);
        req.required_loops = 2u;
        const CapabilityNegotiation n_loop = reg.negotiate(d, req);

        ArchDescriptor bad = d;
        bad.n_layers = 0u;
        const ArchProbeResult pb = reg.probe(bad);

        ArchDescriptor lfm;
        lfm.name = "lfm2-r212-synth";
        lfm.type = ArchType::Lfm2;
        lfm.type_name = "lfm2";
        lfm.n_layers = 16u;
        lfm.d_model = 2048u;
        lfm.n_heads = 16u;
        lfm.n_kv_heads = 4u;
        lfm.context_length = 32768u;
        lfm.quantization = "q8_0";
        const ArchProbeResult pl = reg.probe(lfm);

        const bool ok = p.status == ArchStatus::Ok && p.reason == "OK" &&
                p.known_family && !p.generic_fallback &&
                p.capabilities.type == ArchType::Llama &&
                p.capabilities.n_layers == 32u &&
                p.capabilities.head_dim == 128u &&
                p.capabilities.resolved_family == "llama" &&
                p.capabilities.kv_shared_policy == KvSharedPolicy::Separate &&
                n_ok.status == ArchStatus::Ok &&
                n_ok.effective_context == 4096u &&
                n_ok.effective_loops == 1u &&
                n_loop.status == ArchStatus::UnsupportedLoop &&
                n_loop.reason == "NODATA:unsupported-loop" &&
                pb.status == ArchStatus::InvalidDescriptor &&
                pb.reason == "NODATA:invalid-layer-count" &&
                pl.status == ArchStatus::Ok && pl.known_family &&
                pl.capabilities.type == ArchType::Lfm2 &&
                pl.capabilities.loop_supported &&
                pl.capabilities.native_loop_arch &&
                pl.capabilities.hop_support &&
                pl.capabilities.max_loop_hops == 8u &&
                pl.capabilities.loopable_layer_count == 8u &&
                pl.capabilities.kv_shared_policy == KvSharedPolicy::Shared;
        out.dynamic_arch_ok = ok;
        log.check(ok, "nextgen.dynamic_arch_probe_negotiate",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " family=" + p.capabilities.resolved_family +
                  " lfm2_loops=" + std::to_string(pl.capabilities.max_loop_hops) +
                  " loop_control=" + n_loop.reason +
                  " bad=" + pb.reason);
    }

    // -------------------------------------------------------------------------
    // 8. cyber_llama::steer (physics steering + Wilson gate + GHRR evidence)
    // -------------------------------------------------------------------------
    {
        using namespace cyber_llama::steer;
        constexpr uint32_t kRows = 8u, kCols = 8u;
        const size_t kN = static_cast<size_t>(kRows) * kCols;
        std::vector<float> steering(kN);
        std::vector<float> evidence(kN);
        for (size_t i = 0; i < kN; ++i) {
            steering[i] = static_cast<float>(std::sin(0.37 * static_cast<double>(i)) +
                                             0.25 * std::cos(0.11 * static_cast<double>(i)));
            evidence[i] = static_cast<float>(std::sin(0.4 * static_cast<double>(i)));
        }
        RelaxConfig rcfg;
        rcfg.rows = kRows;
        rcfg.cols = kCols;
        rcfg.coupling = 0.3f;
        rcfg.step = 0.2f;
        rcfg.max_iters = 64u;

        std::vector<float> phi1 = steering;
        std::vector<float> phi2 = steering;
        RelaxReport rep1, rep2;
        const Status rs1 = relax_steering_vector(phi1, evidence, rcfg, &rep1);
        const Status rs2 = relax_steering_vector(phi2, evidence, rcfg, &rep2);
        std::vector<float> phi_noop = steering;
        RelaxConfig noop = rcfg;
        noop.max_iters = 0u;
        RelaxReport rep_noop;
        const Status rs_noop = relax_steering_vector(phi_noop, evidence, noop, &rep_noop);

        const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
        const float ab[4] = {1.1f, -0.6f, 0.3f, 0.9f};
        const float ac[4] = {-0.5f, 0.4f, 2.0f, 0.1f};
        const auto A = cyber_llama::physics::ghrr_from_angles(aa, 0.85f);
        const auto B = cyber_llama::physics::ghrr_from_angles(ab, 0.75f);
        const auto C = cyber_llama::physics::ghrr_from_angles(ac, 0.65f);
        const auto D = cyber_llama::physics::ghrr_bind(
                cyber_llama::physics::ghrr_bind(A, B),
                cyber_llama::physics::ghrr_dagger(C));
        PlaquetteVerdict pv_ok, pv_bad;
        const Status ps_ok = gate_plaquette_loop(A, B, C, D, 0.05, &pv_ok);
        const Status ps_bad = gate_plaquette_loop(A, B, C, A, 0.05, &pv_bad);

        std::vector<float> zero(kN, 0.0f);
        SpectralGuard sg;
        const Status ss = guard_spectral_basin(zero, 0.08, 0.98, &sg);

        const auto value = cyber_llama::physics::ghrr_from_angles(aa, 0.6f);
        EvidenceRecord rec;
        const Status eb = bind_evidence(0xCAFEBABEULL, value, &rec);
        double residual = std::numeric_limits<double>::infinity();
        const Status ev_ok = verify_evidence(rec, value, 1e-4, &residual);
        rec.bound.re[3] += 0.5f;
        const Status ev_bad = verify_evidence(rec, value, 1e-4, nullptr);

        const bool ok = rs1 == Status::Ok && rep1.status == Status::Ok &&
                std::isfinite(rep1.energy_before) &&
                std::isfinite(rep1.energy_after) &&
                rep1.energy_after <= rep1.energy_before + 1e-6 &&
                rep1.energy_non_increasing && rep1.norm_bounded &&
                rep1.contracting && rep1.iters_run > 0u &&
                rs2 == Status::Ok && phi1 == phi2 &&
                rep1.energy_after == rep2.energy_after &&
                rs_noop == Status::Ok && rep_noop.iters_run == 0u &&
                phi_noop == steering &&
                ps_ok == Status::Ok && pv_ok.consistent &&
                pv_ok.contradiction_defect < 0.05 &&
                ps_bad == Status::RedInconsistent && !pv_bad.consistent &&
                std::string(status_tag(ps_bad)) == "RED:inconsistent" &&
                ss == Status::NoDataUncertain && sg.collapsed &&
                std::string(status_tag(ss)) == "NODATA:uncertain" &&
                eb == Status::Ok && ev_ok == Status::Ok && residual < 1e-4 &&
                ev_bad == Status::Tampered &&
                std::string(status_tag(ev_bad)) == "RED:tampered";
        out.physics_steer_ok = ok;
        log.check(ok, "nextgen.physics_steer_ghrr_wilson",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " relax_iters=" + std::to_string(rep1.iters_run) +
                  " defect=" + fmt_double(pv_ok.contradiction_defect) +
                  " uncertain=" + status_tag(ss) +
                  " tamper=" + status_tag(ev_bad));
    }

    // -------------------------------------------------------------------------
    // 9. cyber_llama::implicit_loop (R308 fixed-point / ODE loop solver)
    // -------------------------------------------------------------------------
#if CYBER_SC_HAVE_IMPLICIT_LOOP
    {
        using namespace cyber_llama::implicit_loop;
        auto op_contract = [](double h, void *) { return 0.5 * h + 1.0; }; // h* = 2
        auto op_bad = [](double, void *) {
            return std::numeric_limits<double>::quiet_NaN();
        };
        Config cfg = default_config(Mode::Banach);
        cfg.max_iters = 128;
        cfg.tol = 1e-10;
        const Result r1 = solve_scalar(op_contract, nullptr, 0.0, cfg);
        const Result r2 = solve_scalar(op_contract, nullptr, 0.0, cfg);
        Config bad_cfg = cfg;
        bad_cfg.max_iters = 0;
        const Result rb = solve_scalar(op_contract, nullptr, 0.0, bad_cfg);
        const Result rn = solve_scalar(op_bad, nullptr, 0.0, cfg);
        Config unsanitized = cfg;
        unsanitized.anderson_memory = 99;
        const Config sanitized = sanitize_config(unsanitized);
        const WiringSuggestion wiring = suggest_wiring(Mode::Anderson, 3);

        bool h_finite = r1.h.size() == 1u && std::isfinite(r1.h[0]);
        const bool ok = h_finite && std::fabs(r1.h[0] - 2.0) < 1e-6 &&
                r1.status == Status::Converged &&
                std::string(status_reason(r1.status)) == "OK:converged" &&
                status_ok(r1.status) && r1.stats.evaluations > 0 &&
                r1.stats.certificate_valid && verify_certificate(r1) &&
                is_sha256_hex_r212(r1.certificate_sha256) &&
                r1.certificate_sha256 == r2.certificate_sha256 &&
                rb.status == Status::NoDataInvalidConfig &&
                std::string(status_reason(rb.status)) == "NODATA:invalid-config" &&
                !config_valid(bad_cfg) &&
                rn.status == Status::NoDataNonFinite &&
                std::string(status_reason(rn.status)) == "NODATA:non-finite" &&
                verify_certificate(rn) &&
                sanitized.anderson_memory == 8 &&
                std::string(execution_class()) == "classical-cpu-deterministic" &&
                std::string(claim()).find("no quantum") != std::string::npos &&
                wiring.loop_mode == SuggestedLoopMode::FutureImplicit &&
                wiring.requires_graph_change;
        out.implicit_loop_ok = ok;
        out.implicit_loop_status = ok ? "OBSERVED" : "FAIL";
        ++out.extra_observed;
        log.check(ok, "nextgen.implicit_loop_solver",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " h=" + fmt_double(h_finite ? r1.h[0] : -1.0) +
                  " evals=" + std::to_string(r1.stats.evaluations) +
                  " certificate=" + r1.certificate_sha256 +
                  " invalid=" + status_reason(rb.status) +
                  " nonfinite=" + status_reason(rn.status));
    }
#else
    {
        out.implicit_loop_status = "NODATA:header-absent";
        ++out.extra_nodata;
        log.check(true, "nextgen.implicit_loop_solver", "status=NODATA:header-absent");
    }
#endif

    // -------------------------------------------------------------------------
    // 10. cyber_llama::mtl (R310 multi-timescale latent-memory loop)
    // -------------------------------------------------------------------------
#if CYBER_SC_HAVE_MULTI_TIMESCALE
    {
        using namespace cyber_llama::mtl;
        Config cfg;
        cfg.dim = 8u;
        cfg.n_loops = 2u;
        cfg.inner_passes = 1u;
        cfg.n_adapters = 2u;
        cfg.phase_harmonics = 1u;
        cfg.token_period = 2u;
        std::vector<std::vector<double>> tokens;
        for (uint32_t t = 0; t < 2u; ++t) {
            std::vector<double> tok = pattern_vector(8u, 7u, t);
            for (double & value : tok) {
                value *= 0.1;
            }
            tokens.push_back(tok);
        }
        std::string why;
        const bool cfg_ok = validate_config(cfg, &why) == Status::Ok;
        const RunResult r1 = run_sequence(cfg, tokens);
        const RunResult r2 = run_sequence(cfg, tokens);
        Config bad_cfg = cfg;
        bad_cfg.dim = 7u;
        std::string bad_why;
        const Status bad_status = validate_config(bad_cfg, &bad_why);
        const RunResult empty = run_sequence(cfg, {});
        Receipt tampered = r1.receipt;
        if (!tampered.sha256.empty()) {
            tampered.sha256[0] = (tampered.sha256[0] == '0') ? '1' : '0';
        }
        const std::string notice(boundary_notice());
        const bool ok = cfg_ok &&
                r1.status == Status::Ok &&
                std::string(status_tag(r1.status)) == "OK" &&
                r1.receipt.ok() && verify_receipt(r1.receipt) &&
                verify_receipt(r2.receipt) &&
                is_sha256_hex_r212(r1.receipt.sha256) &&
                r1.receipt.sha256 == r2.receipt.sha256 &&
                r1.output.size() == 8u && r1.read.size() == 4u &&
                r1.receipt.work_units > 0u && r1.receipt.loops_run > 0u &&
                r1.receipt.inner_passes_run > 0u &&
                r1.receipt.memory_writes > 0u && r1.receipt.memory_reads > 0u &&
                bad_status != Status::Ok &&
                empty.status == Status::NoData &&
                std::string(status_tag(empty.status)) == "NODATA:empty-sequence" &&
                !verify_receipt(tampered) &&
                notice.find("no time-crystal") != std::string::npos &&
                notice.find("SYNTHETIC") != std::string::npos;
        out.multi_timescale_ok = ok;
        out.multi_timescale_status = ok ? "OBSERVED" : "FAIL";
        ++out.extra_observed;
        log.check(ok, "nextgen.multi_timescale_loop",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " receipt=" + r1.receipt.sha256 +
                  " work=" + std::to_string(r1.receipt.work_units) +
                  " writes=" + std::to_string(r1.receipt.memory_writes) +
                  " reads=" + std::to_string(r1.receipt.memory_reads) +
                  " empty=" + status_tag(empty.status) +
                  " bad_config=" + status_tag(bad_status));
    }
#else
    {
        out.multi_timescale_status = "NODATA:header-absent";
        ++out.extra_nodata;
        log.check(true, "nextgen.multi_timescale_loop", "status=NODATA:header-absent");
    }
#endif

    // -------------------------------------------------------------------------
    // 11. cyber_llama::latent_loop_search (R312 deterministic loop search)
    // -------------------------------------------------------------------------
#if CYBER_SC_HAVE_LATENT_LOOP_SEARCH
    {
        using namespace cyber_llama::latent_loop_search;
        const Environment env = make_synthetic_environment(SyntheticTask::Unimodal, 0u, 8u);
        Config cfg;
        cfg.beam_width = 6u;
        cfg.perturb_per_parent = 2u;
        cfg.recombination_top_k = 3u;
        cfg.max_evaluations = 2000u;
        cfg.max_loops = 12u;
        cfg.fixed_depth = 6u;
        std::string why;
        const bool cfg_ok = validate_config(cfg, &why);
        const bool env_ok = validate_environment(env, &why);
        const Receipt r1 = run(env, cfg);
        const Receipt r2 = run(env, cfg);
        std::string verify_error;
        const bool verified = verify_receipt(r1, env, cfg, &verify_error);
        Receipt tampered = r1;
        if (!tampered.receipt_sha256.empty()) {
            tampered.receipt_sha256[0] =
                    (tampered.receipt_sha256[0] == 'a') ? 'b' : 'a';
        }
        Config require_verifier = cfg;
        require_verifier.require_verifier = true;
        const Receipt missing = run(env, require_verifier);
        Config control_cfg = cfg;
        control_cfg.method = Method::BanachSingle;
        const Receipt control = run(env, control_cfg);
        std::string control_error;
        const bool ok = cfg_ok && env_ok &&
                status_is_ok(r1.status) &&
                std::string(status_token(r1.status)) == "OK" &&
                r1.solved && r1.has_final_state &&
                is_sha256_hex(r1.receipt_sha256) &&
                is_sha256_hex(r1.signature) &&
                r1.receipt_sha256 == r2.receipt_sha256 &&
                r1.signature == r2.signature &&
                verified && verify_error.empty() &&
                !verify_receipt(tampered) &&
                std::string(r1.signature_scheme) ==
                        "deterministic-sha256-domain-separated-integrity-v1" &&
                missing.status == Status::NoDataMissingVerifier &&
                std::string(status_token(missing.status)) == "NODATA:missing-verifier" &&
                !missing.has_final_state &&
                control.method == Method::BanachSingle &&
                std::string(control.method_name) == "banach_single" &&
                verify_receipt(control, env, control_cfg, &control_error);
        out.latent_loop_search_ok = ok;
        out.latent_loop_search_status = ok ? "OBSERVED" : "FAIL";
        ++out.extra_observed;
        log.check(ok, "nextgen.latent_loop_search",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " solved=" + (r1.solved ? "true" : "false") +
                  " receipt=" + r1.receipt_sha256 +
                  " control=" + control.method_name +
                  " missing=" + status_token(missing.status));
    }
#else
    {
        out.latent_loop_search_status = "NODATA:header-absent";
        ++out.extra_nodata;
        log.check(true, "nextgen.latent_loop_search", "status=NODATA:header-absent");
    }
#endif

    // R368 additive: latest loop-module canaries (optional weak-linked).
    const bool loop_extras_ok = run_loop_extra_module_canaries(log, &out.loop_extras);

    if (summary != nullptr) {
        *summary = out;
    }
    auto arm_ok = [](bool observed_ok, const std::string & status) {
        return observed_ok || status.rfind("NODATA:", 0) == 0;
    };
    return out.multi_hop_ok && out.hop_compiler_ok &&
            out.native_reasoner_ok && out.grammar_guard_ok &&
            out.kvql_ok && out.knowledge_router_ok &&
            out.dynamic_arch_ok && out.physics_steer_ok &&
            arm_ok(out.implicit_loop_ok, out.implicit_loop_status) &&
            arm_ok(out.multi_timescale_ok, out.multi_timescale_status) &&
            arm_ok(out.latent_loop_search_ok, out.latent_loop_search_status) &&
            loop_extras_ok;
}

// =============================================================================
// KV compression policy canaries (R269, additive)
// =============================================================================
//
// Deterministic synthetic tokens x dim float blocks through the shipped
// long_horizon_kv policy seam. Every compiled arm reports encode/decode,
// roundtrip/exactness, measured error/ratio and tamper/truncation rejection.
// Arms absent from the loaded library are reported as typed NODATA, never green.

struct KvArmObservation {
    std::string name;
    std::string policy;
    std::string status = "NODATA:not-run";
    bool observed = false;
    bool ok = false;
    bool lossless = false;
    double ratio = 0.0;
    double rel_error = 0.0;
    double max_abs = 0.0;
    size_t raw_bytes = 0;
    size_t wire_bytes = 0;
};

struct KvPolicySummary {
    bool ok = false;
    bool names_ok = false;
    bool invalid_config_ok = false;
    bool abi_ok = false;
    size_t observed = 0;
    size_t nodata = 0;
    std::vector<KvArmObservation> arms;
};

struct KvArmSpec {
    const char * name;
    cyber_llama::horizon::KvCodecPolicy policy;
    const char * symbol;
};

bool kv_symbols_dynamic() {
    static const bool dynamic =
            ::dlsym(RTLD_DEFAULT, "cyber_llama_ext_abi_version") != nullptr;
    return dynamic;
}

bool kv_arm_symbol_available(const char * mangled) {
    if (!kv_symbols_dynamic()) {
        // Static/non-exported build: direct seam linkage already succeeded.
        return true;
    }
    return mangled != nullptr && ::dlsym(RTLD_DEFAULT, mangled) != nullptr;
}

const KvArmSpec & kv_arm_spec(size_t index) {
    using P = cyber_llama::horizon::KvCodecPolicy;
    static const KvArmSpec kSpecs[] = {
            {"lossless", P::Ckv2Lossless,
             "_ZN11cyber_llama2kv19ckv2_compress_bytesEPKhmRSt6vectorIhSaIhEEPjPd"},
            {"ckv2", P::Ckv2Lossless,
             "_ZN11cyber_llama2kv19ckv2_compress_bytesEPKhmRSt6vectorIhSaIhEEPjPd"},
            {"mps", P::MpsLowRank,
             "_ZN11cyber_llama3mps15mps_kv_compressEPKfjjRKNS0_11MpsKvConfigERSt6vectorIhSaIhEEPNS0_10MpsKvStatsE"},
            {"kvec", P::KvErrorCompensated,
             "_ZN11cyber_llama4kvec12kv_ec_encodeEPKfmRKNS0_10KvEcConfigERSt6vectorIhSaIhEEPNS0_9KvEcStatsE"},
            {"kvql", P::KvQuantLadder,
             "_ZN11cyber_llama7kvquant15kv_quant_encodeEPKfmRKNS0_13KvQuantConfigERSt6vectorIhSaIhEEPNS0_12KvQuantStatsE"},
            {"astr", P::AstrSpectralTensor,
             "_ZN11cyber_llama4astr16astr_kv_compressEPKfjjS2_RKNS0_10AstrConfigERSt6vectorIhSaIhEEPNS0_9AstrStatsE"},
            {"shard", P::ShardKv,
             "_ZN11cyber_llama7shardkv15shard_kv_encodeEPKfjjS2_RKNS0_13ShardKvConfigERSt6vectorIhSaIhEEPNS0_12ShardKvStatsE"},
            {"composed", P::ComposedStack,
             "_ZN11cyber_llama7kvstack17kv_stack_compressEPKfjjRKNS0_11StackConfigERSt6vectorIhSaIhEEPNS0_10StackStatsE"},
            {"kv_rot_entropy", P::KvRotEntropy,
             "_ZN11cyber_llama8kvrotent13kv_rot_encodeEPKfjjRKNS0_11KvRotConfigERSt6vectorIhSaIhEEPNS0_10KvRotStatsE"},
            {"kv_mixed_precision", P::KvMixedPrecision,
             "_ZN11cyber_llama4kvmp12kv_mp_encodeEPKfmRKNS0_10KvMpConfigERSt6vectorIhSaIhEEPNS0_9KvMpStatsE"},
    };
    return kSpecs[index];
}

size_t kv_arm_count() { return 10u; }

std::vector<uint8_t> make_kv_synthetic_block(uint32_t tokens, uint32_t dim) {
    std::vector<float> values(static_cast<size_t>(tokens) * dim);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const double tf = static_cast<double>(t + 1u);
            const double df = static_cast<double>(d + 1u);
            const double v = 1.20 * std::sin(0.21 * tf) * std::cos(0.13 * df) +
                             0.60 * std::cos(0.11 * tf) * std::sin(0.17 * df) +
                             0.03 * std::sin(0.37 * tf + 0.29 * df);
            values[static_cast<size_t>(t) * dim + d] = static_cast<float>(v);
        }
    }
    std::vector<uint8_t> raw(values.size() * sizeof(float));
    std::memcpy(raw.data(), values.data(), raw.size());
    return raw;
}

double kv_bytes_rel_error(const std::vector<uint8_t> & a,
                          const std::vector<uint8_t> & b,
                          double * out_max_abs) {
    if (out_max_abs != nullptr) {
        *out_max_abs = std::numeric_limits<double>::infinity();
    }
    if (a.size() != b.size() || (a.size() % sizeof(float)) != 0u) {
        return std::numeric_limits<double>::infinity();
    }
    const size_t n = a.size() / sizeof(float);
    const float * fa = reinterpret_cast<const float *>(a.data());
    const float * fb = reinterpret_cast<const float *>(b.data());
    double ref = 0.0;
    double err = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(fa[i]) || !std::isfinite(fb[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double diff = static_cast<double>(fa[i]) - static_cast<double>(fb[i]);
        ref += static_cast<double>(fa[i]) * static_cast<double>(fa[i]);
        err += diff * diff;
        max_abs = std::max(max_abs, std::fabs(diff));
    }
    if (out_max_abs != nullptr) {
        *out_max_abs = max_abs;
    }
    if (ref <= 0.0) {
        return err <= 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::sqrt(err / ref);
}

void configure_kv_arm(const KvArmSpec & spec,
                      cyber_llama::horizon::KvCodecPolicyConfig & cfg) {
    using P = cyber_llama::horizon::KvCodecPolicy;
    cfg = cyber_llama::horizon::KvCodecPolicyConfig{};
    cfg.codec = spec.policy;
    cfg.min_compression_ratio = 1.05;
    cfg.max_relative_error = 0.05;
    cfg.min_tokens = 1u;
    cfg.min_dim = 1u;
    cfg.fallback_to_ckv2 = false;
    if (spec.policy == P::Ckv2Lossless) {
        cfg.min_compression_ratio = 1.0;
        return;
    }
    if (spec.policy == P::MpsLowRank) {
        cfg.mps.max_rank = 8u;
        cfg.mps.max_rel_error = 0.05;
        cfg.mps.power_iters = 24u;
        cfg.mps.lossless_fallback = false;
    } else if (spec.policy == P::KvErrorCompensated) {
        cfg.kvec.block_size = 32u;
        cfg.kvec.bits = 8u;
        cfg.kvec.lossless_raw = false;
        cfg.kvec.auto_fallback = true;
    } else if (spec.policy == P::KvQuantLadder) {
        cfg.kvquant.block_size = 32u;
        cfg.kvquant.bits = 8u;
        cfg.kvquant.rotate = true;
        cfg.kvquant.lossless_raw = false;
    } else if (spec.policy == P::AstrSpectralTensor) {
        cfg.astr.max_rank = 8u;
        cfg.astr.min_rank = 0u;
        cfg.astr.max_rel_error = 0.05;
        cfg.astr.enforce_error_budget = true;
        cfg.astr.lossless_fallback = true;
        cfg.astr.force_lossless = false;
    } else if (spec.policy == P::ShardKv) {
        cfg.shardkv.max_rank = 8u;
        cfg.shardkv.group_size = 32u;
        cfg.shardkv.target_residual_bits = 4.0;
        cfg.shardkv.use_qjl = false;
        cfg.shardkv.qjl_projections = 0u;
        cfg.shardkv.allow_lossless_fallback = true;
        cfg.shardkv.max_rel_error = 0.05;
    } else if (spec.policy == P::ComposedStack) {
        cfg.stack.max_rel_error = 0.05;
        cfg.stack.lossless_fallback = true;
        cfg.stack.max_candidates = 128u;
        cfg.stack.max_rank = 8u;
    } else if (spec.policy == P::KvRotEntropy) {
        cfg.kvrot.block_size = 32u;
        cfg.kvrot.bits = 8u;
        cfg.kvrot.quant_mode = cyber_llama::kvrotent::KvRotQuantMode::Symmetric;
        cfg.kvrot.bit_mode = cyber_llama::kvrotent::KvRotBitMode::Fixed;
        cfg.kvrot.rotate = true;
        cfg.kvrot.scale_format = cyber_llama::kvrotent::KvRotScaleFormat::Auto;
        cfg.kvrot.allow_entropy = true;
        cfg.kvrot.allow_outlier_split = true;
        cfg.kvrot.allow_raw_fallback = true;
        cfg.kvrot.lossless_raw = false;
    } else if (spec.policy == P::KvMixedPrecision) {
        cfg.kvmp.tile_size = 64u;
        cfg.kvmp.row_width = 0u;
        cfg.kvmp.rotate = true;
        cfg.kvmp.allow_entropy = true;
        cfg.kvmp.allow_raw_tiles = true;
        cfg.kvmp.allow_raw_fallback = true;
        cfg.kvmp.max_rel_error = 0.05;
        cfg.kvmp.max_tile_rel_error = 0.0;
        cfg.kvmp.max_abs_error = 0.0;
    }
}

bool run_kv_policy_canaries(CanaryLog & log, KvPolicySummary * summary) {
    using namespace cyber_llama::horizon;
    KvPolicySummary out;
    out.arms.reserve(kv_arm_count());
    constexpr uint32_t kTokens = 16u;
    constexpr uint32_t kDim = 32u;
    const std::vector<uint8_t> raw = make_kv_synthetic_block(kTokens, kDim);

    // Policy names are stable typed tokens and all profile codec names map.
    {
        const char * expected_names[] = {
                "ckv2-lossless", "mps-lowrank", "kvec-error-compensated",
                "kvql-quant-ladder", "astr-spectral-tensor", "shard-kv",
                "composed-stack", "kv-rot-entropy", "kv-mixed-precision"};
        bool names_ok = true;
        for (size_t i = 0; i < 9u; ++i) {
            const auto & spec = kv_arm_spec(i + 1u);
            const char * actual = kv_codec_policy_name(spec.policy);
            if (actual == nullptr || std::string(actual) != expected_names[i]) {
                names_ok = false;
            }
        }
        out.names_ok = names_ok &&
                std::string(kv_codec_policy_name(KvCodecPolicy::Ckv2Lossless)) ==
                        "ckv2-lossless";
        log.check(out.names_ok, "kv.policy_names",
                  std::string("arms=") + std::to_string(kv_arm_count()) +
                  " names=" + (out.names_ok ? "OBSERVED" : "FAIL"));
    }

    // Invalid config fails closed with a typed NODATA reason.
    {
        KvCodecPolicyConfig bad;
        bad.codec = KvCodecPolicy::MpsLowRank;
        bad.mps.max_rank = 0u;
        const KvCodecStatus st = validate_kv_codec_policy(bad);
        out.invalid_config_ok = st != KvCodecStatus::Ok;
        const char * reason = kv_codec_status_reason(st);
        out.invalid_config_ok = out.invalid_config_ok && reason != nullptr &&
                std::string(reason).rfind("NODATA:", 0u) == 0u;
        log.check(out.invalid_config_ok, "kv.invalid_config_rejected",
                  std::string("status=") + (reason ? reason : "null"));
    }

    // ABI version unchanged (C ABI v7; no symbols added by this mode).
    {
        const int32_t abi = cyber_llama_ext_abi_version();
        out.abi_ok = abi == 7;
        log.check(out.abi_ok, "kv.abi_version_unchanged",
                  "abi_version=" + std::to_string(abi));
    }

    for (size_t i = 0; i < kv_arm_count(); ++i) {
        const KvArmSpec & spec = kv_arm_spec(i);
        KvArmObservation arm;
        arm.name = spec.name;
        arm.policy = kv_codec_policy_name(spec.policy);
        arm.raw_bytes = raw.size();

        if (!kv_arm_symbol_available(spec.symbol)) {
            arm.status = std::string("NODATA:unbuilt-kv-") + spec.name;
            ++out.nodata;
            log.check(true, std::string("kv.") + spec.name + ".availability",
                      "status=" + arm.status);
            out.arms.push_back(arm);
            continue;
        }

        KvCodecPolicyConfig cfg;
        configure_kv_arm(spec, cfg);
        std::vector<uint8_t> wire;
        KvCodecBlockStats enc_stats{};
        const KvCodecStatus enc = compress_kv_block_policy(
                cfg, raw.data(), raw.size(), kTokens, wire, &enc_stats);
        const bool encode_ok = enc == KvCodecStatus::Ok && !wire.empty() &&
                enc_stats.requested_codec == spec.policy &&
                enc_stats.codec == spec.policy &&
                enc_stats.raw_bytes == raw.size() &&
                enc_stats.wire_bytes == wire.size();
        arm.raw_bytes = enc_stats.raw_bytes != 0u ? enc_stats.raw_bytes : raw.size();
        arm.wire_bytes = wire.size();
        arm.ratio = enc_stats.compression_ratio;
        arm.lossless = enc_stats.lossless;
        arm.rel_error = enc_stats.rel_frobenius_error;
        arm.max_abs = enc_stats.max_abs_error;
        log.check(encode_ok, std::string("kv.") + spec.name + ".encode",
                  std::string("status=") +
                  kv_codec_status_reason(enc == KvCodecStatus::Ok ? KvCodecStatus::Ok : enc) +
                  " bytes=" + std::to_string(arm.raw_bytes) + "->" +
                  std::to_string(arm.wire_bytes) +
                  " ratio=" + fmt_double(arm.ratio, 6) +
                  " lossless=" + (arm.lossless ? "true" : "false"));

        bool roundtrip_ok = false;
        std::string roundtrip_detail;
        if (encode_ok) {
            std::vector<uint8_t> decoded;
            KvCodecBlockStats dec_stats{};
            const KvCodecStatus dec = restore_kv_block_policy(
                    wire.data(), wire.size(), decoded, &dec_stats);
            double max_abs = 0.0;
            const double rel_err = kv_bytes_rel_error(raw, decoded, &max_abs);
            const bool exact = decoded == raw;
            const bool lossless_expected = spec.policy == KvCodecPolicy::Ckv2Lossless;
            if (lossless_expected) {
                roundtrip_ok = dec == KvCodecStatus::Ok && exact &&
                        dec_stats.lossless && dec_stats.codec == spec.policy;
            } else {
                roundtrip_ok = dec == KvCodecStatus::Ok && decoded.size() == raw.size() &&
                        dec_stats.codec == spec.policy &&
                        dec_stats.lossless == arm.lossless &&
                        (arm.lossless ? exact : std::isfinite(rel_err) &&
                         rel_err <= cfg.max_relative_error + 1.0e-9 &&
                         std::isfinite(arm.rel_error) &&
                         arm.rel_error <= cfg.max_relative_error + 1.0e-9);
            }
            arm.rel_error = rel_err;
            arm.max_abs = max_abs;
            roundtrip_detail = std::string("status=") +
                    kv_codec_status_reason(dec == KvCodecStatus::Ok ? KvCodecStatus::Ok : dec) +
                    " exact=" + (exact ? "true" : "false") +
                    " lossless=" + (arm.lossless ? "true" : "false") +
                    " rel_frob=" + fmt_double(arm.rel_error, 9) +
                    " max_abs=" + fmt_double(arm.max_abs, 9) +
                    " ratio=" + fmt_double(arm.ratio, 6);
        } else {
            roundtrip_detail = "NODATA:encode-failed";
        }
        log.check(roundtrip_ok, std::string("kv.") + spec.name + ".roundtrip",
                  roundtrip_detail);

        bool tamper_ok = false;
        std::string tamper_detail = "NODATA:encode-failed";
        if (encode_ok && wire.size() > 1u) {
            std::vector<uint8_t> tampered = wire;
            const size_t idx = tampered.size() - 1u;
            tampered[idx] ^= 0x01u;
            std::vector<uint8_t> junk;
            const KvCodecStatus tst = restore_kv_block_policy(
                    tampered.data(), tampered.size(), junk, nullptr);
            const bool tamper_rejected = tst != KvCodecStatus::Ok && junk.empty();

            std::vector<uint8_t> trunc;
            const KvCodecStatus trst = restore_kv_block_policy(
                    wire.data(), wire.size() - 1u, trunc, nullptr);
            const bool trunc_rejected = trst != KvCodecStatus::Ok && trunc.empty();

            std::vector<uint8_t> empty_out;
            const KvCodecStatus erst = restore_kv_block_policy(
                    nullptr, 0u, empty_out, nullptr);
            const bool empty_rejected = erst != KvCodecStatus::Ok && empty_out.empty();

            tamper_ok = tamper_rejected && trunc_rejected && empty_rejected;
            tamper_detail = std::string("tamper=") + kv_codec_status_reason(tst) +
                    " trunc=" + kv_codec_status_reason(trst) +
                    " empty=" + kv_codec_status_reason(erst);
        }
        log.check(tamper_ok, std::string("kv.") + spec.name + ".tamper_reject",
                  tamper_detail);

        arm.ok = encode_ok && roundtrip_ok && tamper_ok;
        arm.observed = true;
        arm.status = arm.ok ? "OBSERVED" : "FAIL";
        ++out.observed;
        out.arms.push_back(arm);
    }

    // Unbuilt arms are typed NODATA and do not fail the mode; observed arms
    // must all pass and at least one compiled arm must have been exercised.
    out.ok = out.names_ok && out.invalid_config_ok && out.abi_ok &&
            out.observed > 0u &&
            out.observed + out.nodata == kv_arm_count();
    for (const auto & arm : out.arms) {
        if (!arm.ok && arm.observed) {
            out.ok = false;
        }
    }
    if (summary != nullptr) {
        *summary = out;
    }
    return out.ok;
}

// =============================================================================
// R330 direct KV codec / attention-runtime canaries (additive)
// =============================================================================
//
// The R269 policy arms above exercise the horizon seam. These canaries call the
// completed codec and runtime modules directly with deterministic synthetic
// matrices: encode/decode roundtrip, measured error, determinism, typed tamper/
// truncation rejection and invalid-config fail-closed. They are reported
// separately from the 10 policy arms so the existing arm counts keep their
// exact meaning. A module whose header is absent is typed NODATA, never green.

struct KvExtraSummary {
    bool kvrt_ok = false;
    bool kvrot_ok = false;
    bool kvmp_ok = false;
    bool lloyd_ok = false;
    bool fp8_ok = false;
    std::string kvrt_status = "NODATA:not-run";
    std::string kvrot_status = "NODATA:not-run";
    std::string kvmp_status = "NODATA:not-run";
    std::string lloyd_status = "NODATA:not-run";
    std::string fp8_status = "NODATA:not-run";
    uint32_t kvrt_catalog_size = 0;
    uint32_t kvrt_codecs_exercised = 0;
    uint32_t observed = 0;
    uint32_t nodata = 0;
};

bool run_kv_extra_codec_canaries(CanaryLog & log, KvExtraSummary * summary) {
    KvExtraSummary out;

    auto make_block = [](size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            const double x = static_cast<double>(i);
            v[i] = static_cast<float>(1.2 * std::sin(0.21 * x) +
                                      0.6 * std::cos(0.11 * x) +
                                      0.03 * std::sin(0.37 * x));
        }
        return v;
    };
    auto rel_fro = [](const std::vector<float> & a, const std::vector<float> & b) {
        if (a.size() != b.size() || a.empty()) {
            return std::numeric_limits<double>::infinity();
        }
        double err = 0.0;
        double ref = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            err += d * d;
            ref += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        }
        return std::sqrt(err / (ref > 0.0 ? ref : 1.0));
    };

#if CYBER_SC_HAVE_KV_ROT
    {
        using namespace cyber_llama::kvrotent;
        KvRotConfig cfg;
        cfg.block_size = 32u;
        cfg.bits = 8u;
        cfg.quant_mode = KvRotQuantMode::Symmetric;
        cfg.bit_mode = KvRotBitMode::Fixed;
        cfg.rotate = true;
        const std::vector<float> data = make_block(8u * 32u);
        std::vector<uint8_t> w1;
        std::vector<uint8_t> w2;
        KvRotStats s1;
        KvRotStats s2;
        const KvRotStatus e1 = kv_rot_encode(data.data(), 8u, 32u, cfg, w1, &s1);
        const KvRotStatus e2 = kv_rot_encode(data.data(), 8u, 32u, cfg, w2, &s2);
        std::vector<float> back;
        uint32_t rows = 0u;
        uint32_t width = 0u;
        KvRotStats ds;
        const KvRotStatus d1 = kv_rot_decode(
                w1.data(), w1.size(), back, &rows, &width, &ds);
        const double measured = rel_fro(data, back);
        std::vector<uint8_t> tampered = w1;
        tampered[tampered.size() / 2u] ^= 0xffu;
        std::vector<float> junk;
        const KvRotStatus tamper = kv_rot_decode(
                tampered.data(), tampered.size(), junk);
        const KvRotStatus trunc = kv_rot_decode(
                w1.data(), w1.size() - 1u, junk);
        KvRotConfig bad_cfg = cfg;
        bad_cfg.bits = 9u;
        std::string bad_why;
        const bool bad_cfg_rejected = !kv_rot_config_valid(bad_cfg, &bad_why);
        const KvRotReceipt receipt = kv_rot_receipt(w1, s1);
        const bool ok = e1 == KvRotStatus::Ok && e2 == KvRotStatus::Ok &&
                d1 == KvRotStatus::Ok && w1 == w2 &&
                rows == 8u && width == 32u && back.size() == data.size() &&
                std::isfinite(measured) && measured <= 0.05 &&
                std::fabs(measured - s1.rel_frobenius_error) < 1e-6 &&
                s1.raw_bytes == data.size() * sizeof(float) &&
                s1.wire_bytes == w1.size() && s1.wire_bytes < s1.raw_bytes &&
                s1.compression_ratio > 1.0 &&
                tamper == KvRotStatus::ChecksumMismatch &&
                trunc == KvRotStatus::TruncatedWire &&
                bad_cfg_rejected && kv_rot_config_valid(cfg) &&
                is_sha256_hex_r212(receipt.receipt_sha256) &&
                receipt.canonical.rfind("kvrot-receipt/v1", 0) == 0u;
        out.kvrot_ok = ok;
        out.kvrot_status = ok ? "OBSERVED" : "FAIL";
        ++out.observed;
        log.check(ok, "kv.codec_kvrot_roundtrip_tamper",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " wire=" + std::to_string(w1.size()) + "/" +
                  std::to_string(s1.raw_bytes) +
                  " rel=" + fmt_double(measured) +
                  " tamper=" + kv_rot_status_reason(tamper) +
                  " trunc=" + kv_rot_status_reason(trunc));
    }
#else
    {
        out.kvrot_status = "NODATA:header-absent";
        ++out.nodata;
        log.check(true, "kv.codec_kvrot_roundtrip_tamper", "status=NODATA:header-absent");
    }
#endif

#if CYBER_SC_HAVE_KV_MP
    {
        using namespace cyber_llama::kvmp;
        KvMpConfig cfg;
        cfg.tile_size = 64u;
        cfg.row_width = 0u;
        cfg.rotate = true;
        cfg.max_rel_error = 0.02;
        const std::vector<float> data = make_block(256u);
        std::vector<uint8_t> w1;
        std::vector<uint8_t> w2;
        KvMpStats s1;
        KvMpStats s2;
        const KvMpStatus e1 = kv_mp_encode(data.data(), data.size(), cfg, w1, &s1);
        const KvMpStatus e2 = kv_mp_encode(data.data(), data.size(), cfg, w2, &s2);
        std::vector<float> back;
        KvMpStats ds;
        const KvMpStatus d1 = kv_mp_decode(w1.data(), w1.size(), back, &ds);
        const double measured = rel_fro(data, back);
        std::vector<uint8_t> tampered = w1;
        tampered[tampered.size() / 2u] ^= 0xffu;
        std::vector<float> junk;
        const KvMpStatus tamper = kv_mp_decode(tampered.data(), tampered.size(), junk);
        const KvMpStatus trunc = kv_mp_decode(w1.data(), w1.size() - 1u, junk);
        KvMpConfig bad_cfg = cfg;
        bad_cfg.tile_size = 7u;
        std::string bad_why;
        const bool ok = e1 == KvMpStatus::Ok && e2 == KvMpStatus::Ok &&
                d1 == KvMpStatus::Ok && w1 == w2 && back.size() == data.size() &&
                std::isfinite(measured) && measured <= cfg.max_rel_error + 1e-9 &&
                std::fabs(measured - s1.rel_frobenius_error) < 1e-6 &&
                s1.raw_bytes == data.size() * sizeof(float) &&
                s1.wire_bytes == w1.size() && s1.tiles > 0u &&
                tamper == KvMpStatus::ChecksumMismatch &&
                trunc == KvMpStatus::TruncatedWire &&
                !kv_mp_config_valid(bad_cfg, &bad_why) &&
                kv_mp_config_valid(cfg) &&
                std::string(kv_mp_status_reason(KvMpStatus::InvalidConfig)) ==
                        "NODATA:invalid-config";
        out.kvmp_ok = ok;
        out.kvmp_status = ok ? "OBSERVED" : "FAIL";
        ++out.observed;
        log.check(ok, "kv.codec_kvmp_roundtrip_tamper",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " wire=" + std::to_string(w1.size()) + "/" +
                  std::to_string(s1.raw_bytes) +
                  " rel=" + fmt_double(measured) +
                  " tiles=" + std::to_string(s1.tiles) +
                  " tamper=" + kv_mp_status_reason(tamper) +
                  " trunc=" + kv_mp_status_reason(trunc));
    }
#else
    {
        out.kvmp_status = "NODATA:header-absent";
        ++out.nodata;
        log.check(true, "kv.codec_kvmp_roundtrip_tamper", "status=NODATA:header-absent");
    }
#endif

#if CYBER_SC_HAVE_KV_LLOYD
    {
        using namespace cyber_llama::kvlloyd;
        LloydConfig cfg;
        cfg.row_width = 128u;
        cfg.levels = 16u;
        cfg.max_iters = 16u;
        cfg.init = LloydInit::Gaussian;
        cfg.scope = LloydScope::PerRow;
        cfg.rotate = false;
        cfg.exact_fallback = true;
        const std::vector<float> data = make_block(1024u);
        std::vector<uint8_t> w1;
        std::vector<uint8_t> w2;
        LloydStats s1;
        LloydStats s2;
        const LloydStatus e1 = lloyd_encode(data.data(), data.size(), cfg, w1, &s1);
        const LloydStatus e2 = lloyd_encode(data.data(), data.size(), cfg, w2, &s2);
        std::vector<float> back;
        LloydStats ds;
        const LloydStatus d1 = lloyd_decode(w1.data(), w1.size(), back, &ds);
        const double measured = rel_fro(data, back);
        std::vector<uint8_t> tampered = w1;
        tampered[tampered.size() / 2u] ^= 0xffu;
        std::vector<float> junk;
        const LloydStatus tamper = lloyd_decode(tampered.data(), tampered.size(), junk);
        const LloydStatus trunc = lloyd_decode(w1.data(), w1.size() - 1u, junk);
        LloydConfig bad_cfg = cfg;
        bad_cfg.levels = 1u;
        std::string bad_why;
        const bool ok = e1 == LloydStatus::Ok && e2 == LloydStatus::Ok &&
                d1 == LloydStatus::Ok && w1 == w2 && back.size() == data.size() &&
                std::isfinite(measured) && measured <= 0.2 &&
                std::fabs(measured - s1.rel_frobenius_error) < 1e-6 &&
                s1.bits == lloyd_bits_for_levels(cfg.levels) &&
                s1.rows == 8u && s1.wire_bytes == w1.size() &&
                tamper == LloydStatus::ChecksumMismatch &&
                trunc == LloydStatus::TruncatedWire &&
                !lloyd_config_valid(bad_cfg, &bad_why) &&
                lloyd_config_valid(cfg);
        out.lloyd_ok = ok;
        out.lloyd_status = ok ? "OBSERVED" : "FAIL";
        ++out.observed;
        log.check(ok, "kv.codec_lloyd_max_roundtrip_tamper",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " wire=" + std::to_string(w1.size()) + "/" +
                  std::to_string(s1.raw_bytes) +
                  " rel=" + fmt_double(measured) +
                  " bits=" + std::to_string(s1.bits) +
                  " tamper=" + lloyd_status_reason(tamper) +
                  " trunc=" + lloyd_status_reason(trunc));
    }
#else
    {
        out.lloyd_status = "NODATA:header-absent";
        ++out.nodata;
        log.check(true, "kv.codec_lloyd_max_roundtrip_tamper", "status=NODATA:header-absent");
    }
#endif

#if CYBER_SC_HAVE_KV_FP8
    {
        using namespace cyber_llama::kvfp8;
        uint8_t code = 0u;
        bool saturated = false;
        const KvFp8Status s_ok = kv_fp8_encode_scalar(
                KvFp8Format::E4M3, 1.0, KvFp8Rounding::NearestEven,
                KvFp8Overflow::ClampMaxFinite, code, saturated);
        const uint8_t code_one = code;
        const KvFp8Status s_neg = kv_fp8_encode_scalar(
                KvFp8Format::E4M3, -1.0, KvFp8Rounding::NearestEven,
                KvFp8Overflow::ClampMaxFinite, code, saturated);
        const uint8_t code_neg = code;
        const KvFp8Status s_max = kv_fp8_encode_scalar(
                KvFp8Format::E4M3, 448.0, KvFp8Rounding::NearestEven,
                KvFp8Overflow::ClampMaxFinite, code, saturated);
        const uint8_t code_max = code;
        const KvFp8Status s_over = kv_fp8_encode_scalar(
                KvFp8Format::E4M3, 1.0e9, KvFp8Rounding::NearestEven,
                KvFp8Overflow::ErrorOnOverflow, code, saturated);
        double decoded = -1.0;
        const bool dec_ok = kv_fp8_decode_scalar(KvFp8Format::E4M3, code_one, decoded);
        double sentinel_value = 99.0;
        const bool sentinel_rejected = !kv_fp8_decode_scalar(
                KvFp8Format::E4M3, 0x7fu, sentinel_value) && sentinel_value == 99.0;

        KvFp8Config cfg;
        cfg.block_size = 32u;
        cfg.rotate = true;
        cfg.max_rel_error = 0.05;
        const std::vector<float> data = make_block(256u);
        std::vector<uint8_t> w1;
        std::vector<uint8_t> w2;
        KvFp8Stats st1;
        KvFp8Stats st2;
        const KvFp8Status e1 = kv_fp8_encode(data.data(), data.size(), cfg, w1, &st1);
        const KvFp8Status e2 = kv_fp8_encode(data.data(), data.size(), cfg, w2, &st2);
        std::vector<float> back;
        KvFp8Stats ds;
        const KvFp8Status d1 = kv_fp8_decode(w1.data(), w1.size(), back, &ds);
        const double measured = rel_fro(data, back);
        std::vector<uint8_t> tampered = w1;
        tampered[tampered.size() / 2u] ^= 0xffu;
        std::vector<float> junk;
        const KvFp8Status tamper = kv_fp8_decode(tampered.data(), tampered.size(), junk);
        const KvFp8Status trunc = kv_fp8_decode(w1.data(), w1.size() - 1u, junk);
        KvFp8Config bad_cfg = cfg;
        bad_cfg.block_size = 7u;
        std::string bad_why;
        const bool ok = s_ok == KvFp8Status::Ok && code_one == 0x38u &&
                s_neg == KvFp8Status::Ok && code_neg == 0xB8u &&
                s_max == KvFp8Status::Ok && code_max == 0x7Eu &&
                s_over == KvFp8Status::Overflow &&
                std::string(kv_fp8_status_reason(s_over)) == "NODATA:overflow" &&
                dec_ok && decoded == 1.0 && sentinel_rejected &&
                kv_fp8_is_sentinel(KvFp8Format::E4M3, 0x7fu) &&
                kv_fp8_max_finite(KvFp8Format::E4M3) == 448.0 &&
                std::string(kv_fp8_execution_class()) == "CLASSICAL_CPU_NO_QUANTUM" &&
                e1 == KvFp8Status::Ok && e2 == KvFp8Status::Ok &&
                d1 == KvFp8Status::Ok && w1 == w2 && back.size() == data.size() &&
                std::isfinite(measured) && measured <= cfg.max_rel_error + 1e-9 &&
                std::fabs(measured - st1.rel_frobenius_error) < 1e-6 &&
                st1.blocks > 0u && st1.wire_bytes == w1.size() &&
                tamper == KvFp8Status::ChecksumMismatch &&
                trunc == KvFp8Status::TruncatedWire &&
                !kv_fp8_config_valid(bad_cfg, &bad_why) && kv_fp8_config_valid(cfg);
        out.fp8_ok = ok;
        out.fp8_status = ok ? "OBSERVED" : "FAIL";
        ++out.observed;
        log.check(ok, "kv.codec_fp8_scalar_block",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " scalar_one_code=" + std::to_string(static_cast<unsigned>(code_one)) +
                  " block_rel=" + fmt_double(measured) +
                  " blocks=" + std::to_string(st1.blocks) +
                  " overflow=" + kv_fp8_status_reason(s_over) +
                  " tamper=" + kv_fp8_status_reason(tamper));
    }
#else
    {
        out.fp8_status = "NODATA:header-absent";
        ++out.nodata;
        log.check(true, "kv.codec_fp8_scalar_block", "status=NODATA:header-absent");
    }
#endif

#if CYBER_SC_HAVE_KV_ATTENTION_RUNTIME
    {
        using namespace cyber_llama::kvrt;
        const std::string version(module_version());
        const std::string scope(scope_note());
        const auto & catalog = codec_catalog();
        const std::vector<std::string> defaults = default_codec_ids();
        const CodecSpec * identity = find_codec("identity_fp32");
        const bool catalog_ok = catalog.size() >= 10u &&
                identity != nullptr && identity->lossless &&
                find_codec("kvql_rot8") != nullptr &&
                find_codec("no-such-codec") == nullptr &&
                defaults.size() == catalog.size();

        RuntimeConfig cfg;
        cfg.constraints.byte_budget = 1u << 20;
        std::string why;
        const bool cfg_ok = validate_config(cfg, &why) == StatusCode::Ok;
        RuntimeConfig bad_cfg = cfg;
        bad_cfg.tokens_per_page = 0u;
        const bool shape_rejected = validate_config(bad_cfg, &why) ==
                StatusCode::Rejected && why == "page-shape";
        bad_cfg = cfg;
        bad_cfg.deletion_free = false;
        const bool deletion_rejected = validate_config(bad_cfg, &why) ==
                StatusCode::Rejected && why == "deletion-free-required";

        const uint32_t T = 32u;
        const uint32_t D = 8u;
        const std::vector<float> mat = make_block(static_cast<size_t>(T) * D);
        std::vector<uint8_t> identity_wire;
        double identity_rel = -1.0;
        bool identity_lossless = false;
        const StatusCode identity_enc = encode_matrix(
                "identity_fp32", mat.data(), T, D, identity_wire,
                &identity_rel, &identity_lossless);
        std::vector<float> identity_dec;
        const StatusCode identity_dec_status = decode_matrix(
                "identity_fp32", identity_wire.data(), identity_wire.size(),
                T, D, identity_dec);

        std::vector<uint8_t> kvql_wire;
        double kvql_rel = -1.0;
        bool kvql_lossless = true;
        const StatusCode kvql_enc = encode_matrix(
                "kvql_rot8", mat.data(), T, D, kvql_wire, &kvql_rel, &kvql_lossless);
        std::vector<float> kvql_dec;
        const StatusCode kvql_dec_status = decode_matrix(
                "kvql_rot8", kvql_wire.data(), kvql_wire.size(), T, D, kvql_dec);
        const double kvql_measured = rel_fro(mat, kvql_dec);
        std::vector<uint8_t> tampered = kvql_wire;
        if (!tampered.empty()) {
            tampered[tampered.size() / 2u] ^= 0xffu;
        }
        std::vector<float> junk;
        const bool kvql_tamper_rejected = decode_matrix(
                "kvql_rot8", tampered.data(), tampered.size(), T, D, junk) !=
                StatusCode::Ok;

        cyber_llama::kvae::SyntheticAttentionSpec spec;
        spec.pattern = cyber_llama::kvae::AttentionPattern::Clustered;
        spec.layers = 1u;
        spec.heads = 2u;
        spec.tokens = 32u;
        spec.queries = 2u;
        spec.dim = 8u;
        const auto input = cyber_llama::kvae::make_synthetic_attention_input(spec);
        const RuntimePlan plan = plan_attention(input, cfg);
        RuntimeConfig bad_plan_cfg = cfg;
        bad_plan_cfg.deletion_free = false;
        const RuntimePlan bad_plan = plan_attention(input, bad_plan_cfg);

        const bool ok = version.rfind("R292", 0) == 0u &&
                scope.find("no-quantum") != std::string::npos &&
                make_ok().token() == "OBSERVED" &&
                make_nodata("x").token() == "NODATA:x" &&
                make_rejected("y").token() == "RED:y" &&
                catalog_ok && cfg_ok && shape_rejected && deletion_rejected &&
                config_canonical(cfg).rfind("kvrt/v1", 0) == 0u &&
                identity_enc == StatusCode::Ok && identity_lossless &&
                identity_rel == 0.0 &&
                identity_wire.size() == static_cast<size_t>(T) * D * sizeof(float) &&
                identity_dec_status == StatusCode::Ok && identity_dec == mat &&
                kvql_enc == StatusCode::Ok && !kvql_lossless &&
                std::isfinite(kvql_rel) && kvql_rel > 0.0 &&
                std::fabs(kvql_measured - kvql_rel) < 1e-12 &&
                kvql_dec_status == StatusCode::Ok && kvql_tamper_rejected &&
                plan.status.ok() && plan.token == "OBSERVED" &&
                plan.units == 2u && plan.assignments.size() == plan.units &&
                !plan.controls.empty() &&
                is_sha256_hex_r212(plan.plan_sha256) &&
                verify_plan_receipt(plan) &&
                plan_integrity_status(plan) == StatusCode::Ok &&
                !bad_plan.status.ok() &&
                bad_plan.token == "RED:deletion-free-required";
        out.kvrt_ok = ok;
        out.kvrt_status = ok ? "OBSERVED" : "FAIL";
        out.kvrt_catalog_size = static_cast<uint32_t>(catalog.size());
        out.kvrt_codecs_exercised = 2u;
        ++out.observed;
        log.check(ok, "kv.kvrt_attention_runtime_plan_codecs",
                  std::string("status=") + (ok ? "OBSERVED" : "FAIL") +
                  " catalog=" + std::to_string(catalog.size()) +
                  " codecs=2" +
                  " plan_units=" + std::to_string(plan.units) +
                  " plan_sha=" + plan.plan_sha256 +
                  " kvql_rel=" + fmt_double(kvql_rel) +
                  " bad_plan=" + bad_plan.token);
    }
#else
    {
        out.kvrt_status = "NODATA:header-absent";
        ++out.nodata;
        log.check(true, "kv.kvrt_attention_runtime_plan_codecs", "status=NODATA:header-absent");
    }
#endif

    if (summary != nullptr) {
        *summary = out;
    }
    auto arm_ok = [](bool observed_ok, const std::string & status) {
        return observed_ok || status.rfind("NODATA:", 0) == 0;
    };
    return arm_ok(out.kvrt_ok, out.kvrt_status) &&
            arm_ok(out.kvrot_ok, out.kvrot_status) &&
            arm_ok(out.kvmp_ok, out.kvmp_status) &&
            arm_ok(out.lloyd_ok, out.lloyd_status) &&
            arm_ok(out.fp8_ok, out.fp8_status);
}

bool run_kv_mode(const Options & opts) {
    CanaryLog log;
    KvPolicySummary summary;
    KvExtraSummary extra;
    const bool policy_ok = run_kv_policy_canaries(log, &summary);
    const bool extra_ok = run_kv_extra_codec_canaries(log, &extra);
    const bool ok = policy_ok && extra_ok;
    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"v7_kv_policy_canaries\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"checks_passed\":" << log.passed
        << ",\"checks_failed\":" << log.failed
        << ",\"execution_class\":\"classical-cpu-deterministic\""
        << ",\"abi_version\":" << cyber_llama_ext_abi_version()
        << ",\"arms_total\":" << kv_arm_count()
        << ",\"arms_observed\":" << summary.observed
        << ",\"arms_nodata\":" << summary.nodata
        << ",\"kv_policy_ok\":" << (summary.ok ? "true" : "false")
        << ",\"kvrt_status\":\"" << json_escape(extra.kvrt_status) << "\""
        << ",\"kvrt_catalog_size\":" << extra.kvrt_catalog_size
        << ",\"kvrt_codecs_exercised\":" << extra.kvrt_codecs_exercised
        << ",\"codec_kvrot_status\":\"" << json_escape(extra.kvrot_status) << "\""
        << ",\"codec_kvmp_status\":\"" << json_escape(extra.kvmp_status) << "\""
        << ",\"codec_lloyd_status\":\"" << json_escape(extra.lloyd_status) << "\""
        << ",\"codec_fp8_status\":\"" << json_escape(extra.fp8_status) << "\""
        << ",\"kv_extra_observed\":" << extra.observed
        << ",\"kv_extra_nodata\":" << extra.nodata
        << ",\"kv_extra_ok\":" << (extra_ok ? "true" : "false");
    for (const auto & arm : summary.arms) {
        oss << ",\"" << arm.name << "_status\":\"" << json_escape(arm.status) << "\""
            << ",\"" << arm.name << "_ratio\":" << fmt_double(arm.ratio, 6)
            << ",\"" << arm.name << "_rel_error\":" << fmt_double(arm.rel_error, 9)
            << ",\"" << arm.name << "_max_abs\":" << fmt_double(arm.max_abs, 9)
            << ",\"" << arm.name << "_lossless\":" << (arm.lossless ? "true" : "false");
    }
    oss << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
        << "}";
    const bool emit_ok = emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl);
    log.check(emit_ok, "kv.receipt_emit",
              opts.out_jsonl.empty() ? "stdout" : opts.out_jsonl);
    const bool final_ok = ok && emit_ok;
    std::cout << (final_ok ? "PASS " : "FAIL ") << "kv.summary"
              << " :: passed=" << log.passed << " failed=" << log.failed << "\n";
    std::cout.flush();
    return final_ok;
}

bool run_v7_module_canaries(const Options & opts) {
    CanaryLog log;

    // -------------------------------------------------------------------------
    // 1. cyber_llama::sched::VulkanContinuousScheduler (deterministic plan_tick)
    // -------------------------------------------------------------------------
    bool scheduler_ok = true;
    {
        using cyber_llama::sched::SchedulerConfig;
        using cyber_llama::sched::VulkanContinuousScheduler;
        constexpr uint64_t kKiB = 1024ULL;
        constexpr uint64_t kMiB = 1024ULL * kKiB;
        constexpr uint64_t kGiB = 1024ULL * kMiB;

        SchedulerConfig cfg;
        cfg.max_parallel_sessions   = 8u;
        cfg.chunk_prefill_tokens    = 128u;
        cfg.vram_headroom_bytes     = 512ULL * kMiB;
        cfg.vram_usable_fraction    = 0.88;
        cfg.quiet_start_hour        = 21u;
        cfg.quiet_end_hour          = 9u;
        cfg.force_allow_quiet_hours = false;
        cfg.kv_bytes_per_token      = 512ULL;

        // Isolate from any host dev-mode env/file state.
        ScopedEnvVar guard_dev("CYBER_LLAMA_DEV_MODE");
        ScopedEnvVar guard_file("CYBER_LLAMA_DEV_MODE_FILE");
        const std::string absent_file = "/tmp/opencode/cyber_llama_self_check_sched_absent_" +
                std::to_string(static_cast<long long>(::getpid())) + ".txt";
        std::remove(absent_file.c_str());
        guard_dev.set(nullptr);
        guard_file.set(absent_file.c_str());

        auto enqueue_workload = [](VulkanContinuousScheduler & s) -> bool {
            std::string err;
            const bool a = s.enqueue({1u, "prefixA", 64u, 64u, 8u, 0u, true, false, false}, &err);
            err.clear();
            const bool b = s.enqueue({2u, "prefixA", 1000u, 0u, 2u, 0u, false, false, false}, &err);
            err.clear();
            const bool dup = s.enqueue({1u, "prefixA", 64u, 64u, 8u, 0u, true, false, false}, &err);
            err.clear();
            const bool zero = s.enqueue({0u, "prefixA", 64u, 64u, 8u, 0u, true, false, false}, &err);
            return a && b && !dup && !zero;
        };

        const uint64_t weights = 1ULL * kGiB;
        const uint64_t vram    = 8ULL * kGiB;
        const uint32_t ctx_len = 4096u;

        VulkanContinuousScheduler sched(cfg);
        const bool enq_ok = enqueue_workload(sched);
        log.check(enq_ok, "scheduler.enqueue_valid_and_fail_closed",
                  enq_ok ? "accepted valid; rejected dup req_id and req_id=0"
                         : "enqueue validation failed");
        scheduler_ok = scheduler_ok && enq_ok;

        const auto p_q3 = sched.plan_tick(weights, vram, ctx_len, 3u);
        const bool quiet_3 = !p_q3.admitted &&
                (p_q3.refusal_reason == "NODATA:local-model-forbidden-quiet-hours") &&
                (p_q3.effective_parallel_cap == 0u) && p_q3.active_decode_ids.empty();
        const auto p_q21 = sched.plan_tick(weights, vram, ctx_len, 21u);
        const bool quiet_21 = !p_q21.admitted &&
                (p_q21.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");
        log.check(quiet_3 && quiet_21, "scheduler.quiet_hours_refused",
                  "hour3=" + p_q3.refusal_reason + " hour21=" + p_q21.refusal_reason);
        scheduler_ok = scheduler_ok && quiet_3 && quiet_21;

        const auto p_day = sched.plan_tick(weights, vram, ctx_len, 14u);
        const uint32_t expected_cap = sched.compute_parallel_cap(weights, vram, ctx_len);
        const bool day_ok = p_day.admitted && p_day.refusal_reason.empty() &&
                (p_day.effective_parallel_cap == expected_cap) &&
                (p_day.effective_parallel_cap == 8u) &&
                (p_day.chosen_prefix_hash == "prefixA") &&
                (p_day.active_decode_ids.size() == 1u) &&
                (p_day.active_decode_ids[0] == 1u) &&
                (p_day.prefill_chunk_req_id == 2u) &&
                (p_day.prefill_chunk_tokens == 128u);

        VulkanContinuousScheduler sched_b(cfg);
        const bool enq_b = enqueue_workload(sched_b);
        const auto p_day_b = sched_b.plan_tick(weights, vram, ctx_len, 14u);
        const bool deterministic = enq_b &&
                (p_day.admitted == p_day_b.admitted) &&
                (p_day.effective_parallel_cap == p_day_b.effective_parallel_cap) &&
                (p_day.chosen_prefix_hash == p_day_b.chosen_prefix_hash) &&
                (p_day.active_decode_ids == p_day_b.active_decode_ids) &&
                (p_day.prefill_chunk_req_id == p_day_b.prefill_chunk_req_id) &&
                (p_day.prefill_chunk_tokens == p_day_b.prefill_chunk_tokens) &&
                (p_day.queued_count == p_day_b.queued_count) &&
                (p_day.completed_count == p_day_b.completed_count);
        log.check(day_ok && deterministic, "scheduler.plan_tick_deterministic",
                  "cap=" + std::to_string(p_day.effective_parallel_cap) +
                  " prefill=" + std::to_string(p_day.prefill_chunk_tokens) +
                  " decode=" + std::to_string(p_day.active_decode_ids.size()));
        scheduler_ok = scheduler_ok && day_ok && deterministic;

        const uint32_t cap_zero = sched.compute_parallel_cap(weights, 512ULL * kMiB, ctx_len);
        const uint32_t cap_big  = sched.compute_parallel_cap(weights, vram, ctx_len);
        const auto p_vram = sched.plan_tick(weights, 512ULL * kMiB, ctx_len, 14u);
        const bool vram_ok = (cap_zero == 0u) && (cap_big == 8u) &&
                !p_vram.admitted && (p_vram.refusal_reason == "NODATA:vram-exhausted") &&
                (p_vram.effective_parallel_cap == 0u);
        log.check(vram_ok, "scheduler.vram_cap_refusal",
                  "cap_hi=" + std::to_string(cap_big) + " cap_low=" + std::to_string(cap_zero) +
                  " refusal=" + p_vram.refusal_reason);
        scheduler_ok = scheduler_ok && vram_ok;

        VulkanContinuousScheduler sched_dev(cfg);
        const bool enq_dev = enqueue_workload(sched_dev);
        guard_dev.set("1");
        const auto p_dev = sched_dev.plan_tick(weights, vram, ctx_len, 3u);
        guard_dev.set("0");
        const auto p_dev_off = sched_dev.plan_tick(weights, vram, ctx_len, 3u);
        guard_dev.set(nullptr);
        const bool dev_ok = enq_dev && p_dev.admitted && p_dev.refusal_reason.empty() &&
                (p_dev.effective_parallel_cap == cap_big) &&
                !p_dev_off.admitted &&
                (p_dev_off.refusal_reason == "NODATA:local-model-forbidden-quiet-hours");
        log.check(dev_ok, "scheduler.dev_mode_env_toggle",
                  "env=1 admitted=" + std::string(p_dev.admitted ? "true" : "false") +
                  " env=0 refusal=" + p_dev_off.refusal_reason);
        scheduler_ok = scheduler_ok && dev_ok;
    }

    // -------------------------------------------------------------------------
    // 2. cyber_llama::horizon (context-free CVK2 spill/restore + shadow AIMD)
    // -------------------------------------------------------------------------
    bool horizon_ok = true;
    {
        using cyber_llama::horizon::MultiTurnKvRing;
        using cyber_llama::horizon::MultiTurnKvStats;
        using cyber_llama::horizon::ShadowSpeculativeState;
        using cyber_llama::horizon::TurnEntry;

        auto make_blob = [](uint32_t tag, size_t n_bytes) -> std::vector<uint8_t> {
            std::vector<uint8_t> b(n_bytes, 0u);
            uint64_t x = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(tag) * 0x51A7C0DEULL);
            for (size_t i = 0; i < n_bytes; ++i) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                if ((i % 17u) == 0u) {
                    b[i] = static_cast<uint8_t>(tag + i);
                } else if ((x % 5u) == 0u) {
                    b[i] = static_cast<uint8_t>(x & 0x03u);
                }
            }
            return b;
        };

        MultiTurnKvRing ring;
        const bool uninit_rej = (ring.append_turn(1u, 16u, false) < 0);
        std::vector<uint8_t> tmp;
        const bool uninit_restore_rej = (ring.restore_turn(1u, tmp) < 0);

        bool ring_ok = uninit_rej && uninit_restore_rej && (ring.init(256u, 384u) == 0);
        const std::vector<uint8_t> blob0 = make_blob(0u, 512u);
        const std::vector<uint8_t> blob1 = make_blob(1u, 512u);
        const std::vector<uint8_t> blob2 = make_blob(2u, 512u);
        const std::vector<uint8_t> blob3 = make_blob(3u, 512u);

        ring_ok = ring_ok && (ring.append_turn(999u, 0u, false, blob0) < 0);
        ring_ok = ring_ok && (ring.append_turn(0u, 64u, false, blob0) == 0);
        ring_ok = ring_ok && (ring.append_turn(1u, 64u, true, blob1) == 0);
        ring_ok = ring_ok && (ring.append_turn(2u, 64u, false, blob2) == 0);
        // hot = 256 + 192 = 448 > 384 -> spills oldest unpinned (turn 0).
        const std::vector<uint32_t> sp1 = ring.spill_cold_if_needed();
        // hot = 384; append turn 3 -> 448 -> spills turn 2 (turn 1 pinned).
        ring_ok = ring_ok && (ring.append_turn(3u, 64u, false, blob3) == 0);
        const std::vector<uint32_t> sp2 = ring.spill_cold_if_needed();
        ring_ok = ring_ok && (ring.append_turn(0u, 16u, false, blob0) < 0); // duplicate

        const TurnEntry * e0 = ring.find_turn(0u);
        const TurnEntry * e1 = ring.find_turn(1u);
        const TurnEntry * e2 = ring.find_turn(2u);
        const TurnEntry * e3 = ring.find_turn(3u);
        const bool spill_shape_ok =
                (sp1.size() == 1u) && (sp1[0] == 0u) &&
                (sp2.size() == 1u) && (sp2[0] == 2u) &&
                (e0 && e0->is_cold && !e0->cold_ckv2.empty()) &&
                (e1 && e1->pinned && !e1->is_cold) &&
                (e2 && e2->is_cold && !e2->cold_ckv2.empty()) &&
                (e3 && !e3->pinned && !e3->is_cold);
        ring_ok = ring_ok && spill_shape_ok;

        const MultiTurnKvStats st = ring.stats();
        ring_ok = ring_ok && (st.zone_a_tokens == 256u) &&
                (st.hot_tokens <= 384u) && (st.hot_tokens == 384u) &&
                (st.cold_turns == 2u) && (st.pinned_turns == 1u) &&
                (st.total_turns_seen == 4u) && (st.cold_bytes > 0u) &&
                (st.cold_bytes < 2u * 512u) &&
                st.zone_a_intact && st.all_pinned_intact;
        log.check(ring_ok, "horizon.ring_spill_restore_stats",
                  "spilled=" + std::to_string(sp1.size() + sp2.size()) +
                  " cold_turns=" + std::to_string(st.cold_turns) +
                  " hot_tokens=" + std::to_string(st.hot_tokens) +
                  " cold_bytes=" + std::to_string(st.cold_bytes));

        const std::vector<uint8_t> * expected[4] = {&blob0, &blob1, &blob2, &blob3};
        bool restore_ok = true;
        for (uint32_t id = 0u; id < 4u; ++id) {
            std::vector<uint8_t> restored;
            const int32_t prc = ring.restore_turn(id, restored);
            if (prc != 0 || restored != *expected[id]) {
                restore_ok = false;
            }
        }
        std::vector<uint8_t> missing;
        restore_ok = restore_ok && (ring.restore_turn(9999u, missing) < 0);
        log.check(restore_ok, "horizon.ring_restore_byte_exact",
                  "all 4 turns incl. cold + pinned matched; missing rejected");

        bool tamper_ok = false;
        TurnEntry * victim = ring.find_turn_mut(0u);
        if (victim && victim->cold_ckv2.size() > 4u) {
            const size_t off = victim->cold_ckv2.size() / 2u;
            victim->cold_ckv2[off] ^= 0x01u;
            std::vector<uint8_t> bad;
            const bool wire_rej = (ring.restore_turn(0u, bad) < 0) && bad.empty();
            victim->cold_ckv2[off] ^= 0x01u;

            const std::string saved_sha = victim->raw_sha256;
            if (!victim->raw_sha256.empty()) {
                victim->raw_sha256[0] = (victim->raw_sha256[0] == '0') ? '1' : '0';
            }
            std::vector<uint8_t> bad2;
            const bool sha_rej = (ring.restore_turn(0u, bad2) < 0) && bad2.empty();
            victim->raw_sha256 = saved_sha;

            std::vector<uint8_t> good;
            const bool recovered = (ring.restore_turn(0u, good) == 0) && (good == blob0);
            tamper_ok = wire_rej && sha_rej && recovered;
        }
        log.check(tamper_ok, "horizon.ring_tamper_rejected_and_recovered",
                  tamper_ok ? "wire and raw_sha256 tamper rejected; original restored"
                            : "tamper rejection failed");
        horizon_ok = horizon_ok && ring_ok && restore_ok && tamper_ok;

        // Plan 47 L6: rank-adaptive MPS policy through the KV codec seam.
        {
            using cyber_llama::horizon::KvCodecBlockStats;
            using cyber_llama::horizon::KvCodecPolicy;
            using cyber_llama::horizon::KvCodecPolicyConfig;
            using cyber_llama::horizon::KvCodecStatus;
            using cyber_llama::mps::MpsRankPolicyStatus;

            constexpr uint32_t kTok = 16u;
            constexpr uint32_t kDim = 12u;
            uint64_t lcg2 = 0xA5A5F00D12345678ULL;
            auto next_f = [&lcg2]() {
                lcg2 = lcg2 * 6364136223846793005ULL + 1442695040888963407ULL;
                const double u =
                        static_cast<double>(lcg2 >> 11) * (1.0 / 9007199254740992.0);
                return static_cast<float>(-1.0 + 2.0 * u);
            };
            std::vector<float> lr(static_cast<size_t>(kTok) * 3u);
            std::vector<float> rr(static_cast<size_t>(3u) * kDim);
            for (float & v : lr) v = next_f();
            for (float & v : rr) v = next_f();
            const float sv[3] = {5.0f, 3.0f, 1.5f};
            std::vector<float> block(static_cast<size_t>(kTok) * kDim, 0.0f);
            for (uint32_t i = 0; i < kTok; ++i) {
                for (uint32_t j = 0; j < kDim; ++j) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < 3u; ++k) {
                        s += static_cast<double>(lr[static_cast<size_t>(i) * 3u + k]) *
                             static_cast<double>(sv[k]) *
                             static_cast<double>(rr[static_cast<size_t>(k) * kDim + j]);
                    }
                    block[static_cast<size_t>(i) * kDim + j] = static_cast<float>(s);
                }
            }
            std::vector<uint8_t> raw(block.size() * sizeof(float));
            std::memcpy(raw.data(), block.data(), raw.size());

            KvCodecPolicyConfig pc;
            pc.codec = KvCodecPolicy::MpsLowRank;
            pc.mps.max_rank = 8u;
            pc.mps.max_rel_error = 1e-2;
            pc.mps.power_iters = 48u;
            pc.mps.lossless_fallback = false;
            pc.min_compression_ratio = 1.0;
            pc.fallback_to_ckv2 = false;
            pc.rank_adaptive = true;
            pc.rank_policy.max_rank = 4u;
            pc.rank_policy.max_rel_error = 0.05;
            pc.rank_policy.max_rank_ratio = 0.5;

            std::vector<uint8_t> wire;
            KvCodecBlockStats st;
            const KvCodecStatus crc = cyber_llama::horizon::compress_kv_block_policy(
                    pc, raw.data(), raw.size(), kTok, wire, &st);

            std::vector<uint8_t> back;
            KvCodecBlockStats rst;
            const KvCodecStatus rrc = cyber_llama::horizon::restore_kv_block_policy(
                    wire.data(), wire.size(), back, &rst);

            double err_num = 0.0;
            double err_den = 0.0;
            bool same_shape = back.size() == raw.size();
            if (same_shape) {
                std::vector<float> restored(block.size());
                std::memcpy(restored.data(), back.data(), back.size());
                for (size_t i = 0; i < block.size(); ++i) {
                    const double d = static_cast<double>(restored[i]) -
                                     static_cast<double>(block[i]);
                    err_num += d * d;
                    err_den += static_cast<double>(block[i]) * static_cast<double>(block[i]);
                }
            }
            const double rel = std::sqrt(err_num) / std::max(std::sqrt(err_den), 1e-30);
            const bool round_ok = crc == KvCodecStatus::Ok && rrc == KvCodecStatus::Ok &&
                    st.rank_adaptive && st.rank_policy_status == MpsRankPolicyStatus::Ok &&
                    st.rank_cap <= 4u && st.rank_used >= 1u && st.rank_used <= st.rank_cap &&
                    same_shape && rel <= pc.rank_policy.max_rel_error + 1e-3 &&
                    st.wire_bytes < raw.size();

            // Fallback control: impossible ratio falls back to lossless CKV2.
            KvCodecPolicyConfig fb = pc;
            fb.min_compression_ratio = 1.0e6;
            fb.fallback_to_ckv2 = true;
            std::vector<uint8_t> fb_wire;
            KvCodecBlockStats fb_st;
            const KvCodecStatus frc = cyber_llama::horizon::compress_kv_block_policy(
                    fb, raw.data(), raw.size(), kTok, fb_wire, &fb_st);
            std::vector<uint8_t> fb_back;
            const bool fb_ok = frc == KvCodecStatus::Ok && fb_st.fallback_used &&
                    fb_st.codec == KvCodecPolicy::Ckv2Lossless &&
                    cyber_llama::horizon::restore_kv_block_policy(
                            fb_wire.data(), fb_wire.size(), fb_back) == KvCodecStatus::Ok &&
                    fb_back == raw;

            // Insufficient rank-policy data is a typed NODATA, not a guess.
            KvCodecPolicyConfig bad = pc;
            bad.rank_policy.max_rank = 32u;
            bad.rank_policy.min_rank = 20u;
            std::vector<uint8_t> bad_wire;
            KvCodecBlockStats bad_st;
            const KvCodecStatus brc = cyber_llama::horizon::compress_kv_block_policy(
                    bad, raw.data(), raw.size(), kTok, bad_wire, &bad_st);
            const bool bad_ok = brc == KvCodecStatus::RankPolicyNoData &&
                    bad_wire.empty() &&
                    bad_st.rank_policy_status == MpsRankPolicyStatus::InsufficientTokens;

            log.check(round_ok && fb_ok && bad_ok, "horizon.rank_adaptive_ckv_hook",
                      "rank=" + std::to_string(st.rank_used) +
                      " cap=" + std::to_string(st.rank_cap) +
                      " rel_err=" + fmt_double(rel) +
                      " wire=" + std::to_string(st.wire_bytes) +
                      "/" + std::to_string(raw.size()) +
                      " fallback=" + (fb_ok ? "ckv2-lossless" : "bad") +
                      " nodata=" + (bad_ok ? "rank-policy-insufficient-tokens" : "bad"));
            horizon_ok = horizon_ok && round_ok && fb_ok && bad_ok;
        }

        ShadowSpeculativeState sh;
        llama_token dummy_tok = 0;
        int32_t dummy_emitted = -1;
        const bool sh_uninit_rej =
                (sh.fork_work_from_shadow(nullptr) < 0) &&
                (sh.step(nullptr, nullptr, 0, &dummy_tok, &dummy_emitted) < 0);
        const bool sh_bad_init =
                (sh.init(0, 0, 16, 6) < 0) && (sh.init(-1, 1, 16, 6) < 0) &&
                (sh.init(0, -1, 16, 6) < 0) && (sh.init(0, 1, -5, 6) < 0) &&
                (sh.init(0, 1, 16, 0) < 0) && (sh.init(0, 1, 16, 17) < 0);
        const bool sh_init = (sh.init(0, 1, 128, 6) == 0) && sh.initialized &&
                (sh.committed_pos == 128) && (sh.max_draft_k == 6) && (sh.adaptive_k == 2);
        sh.record_step_outcome(2, 2, 3);
        const bool sh_grow = (sh.adaptive_k == 3) && (sh.committed_pos == 131) &&
                (sh.rollbacks == 0u) && (sh.prefix_reprefills_avoided == 0u);
        sh.record_step_outcome(4, 2, 3);
        const bool sh_half = (sh.adaptive_k == 4) && (sh.committed_pos == 134) &&
                (sh.rollbacks == 1u) && (sh.prefix_reprefills_avoided == 1u);
        sh.record_step_outcome(4, 4, 5);
        sh.record_step_outcome(5, 5, 6);
        sh.record_step_outcome(6, 6, 7);
        const bool sh_cap = (sh.adaptive_k == 6);
        sh.record_step_outcome(6, 1, 2);
        const bool sh_backoff = (sh.adaptive_k == 3) && (sh.rollbacks == 2u);
        sh.record_step_outcome(3, 0, 1);
        sh.record_step_outcome(2, 0, 1);
        const bool sh_floor = (sh.adaptive_k == 1) && (sh.rollbacks == 4u);
        sh.record_step_outcome(0, 0, 1);
        const bool sh_totals = (sh.adaptive_k == 1) && (sh.rollbacks == 4u) &&
                (sh.total_drafted == 32u) && (sh.total_accepted == 20u) &&
                (sh.total_emitted == 29u) && (sh.committed_pos == 157);
        const bool shadow_ok = sh_uninit_rej && sh_bad_init && sh_init && sh_grow &&
                sh_half && sh_cap && sh_backoff && sh_floor && sh_totals;
        log.check(shadow_ok, "horizon.shadow_speculative_aimd",
                  "k=1 drafted=32 accepted=20 emitted=29 rollbacks=4 committed_pos=157");
        horizon_ok = horizon_ok && shadow_ok;
    }

    // -------------------------------------------------------------------------
    // 3. cyber_llama::mps (low-rank compress/decompress roundtrip + tamper)
    // -------------------------------------------------------------------------
    bool mps_ok = true;
    {
        using cyber_llama::mps::MpsKvConfig;
        using cyber_llama::mps::MpsKvStats;
        const uint32_t tokens = 16u;
        const uint32_t dim    = 12u;
        const uint32_t rank   = 3u;

        uint64_t lcg = 0x123456789ABCDEF0ULL;
        auto next_val = [&]() -> float {
            lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
            const double u = static_cast<double>(lcg >> 11) * (1.0 / 9007199254740992.0);
            return static_cast<float>(-1.0 + 2.0 * u);
        };

        std::vector<float> left(static_cast<size_t>(tokens * rank));
        std::vector<float> right(static_cast<size_t>(rank * dim));
        std::vector<float> a(static_cast<size_t>(tokens * dim), 0.0f);
        for (float & v : left)  { v = next_val(); }
        for (float & v : right) { v = next_val(); }
        const float svals[3] = {6.0f, 4.0f, 2.5f};
        for (uint32_t i = 0; i < tokens; ++i) {
            for (uint32_t j = 0; j < dim; ++j) {
                double s = 0.0;
                for (uint32_t k = 0; k < rank; ++k) {
                    s += static_cast<double>(left[i * rank + k]) * svals[k] *
                         static_cast<double>(right[k * dim + j]);
                }
                a[i * dim + j] = static_cast<float>(s);
            }
        }

        auto frob_err = [](const std::vector<float> & x, const std::vector<float> & y) -> double {
            if (x.size() != y.size()) {
                return std::numeric_limits<double>::infinity();
            }
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < x.size(); ++i) {
                const double d = static_cast<double>(x[i]) - static_cast<double>(y[i]);
                num += d * d;
                den += static_cast<double>(x[i]) * static_cast<double>(x[i]);
            }
            return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
        };

        MpsKvConfig cfg;
        cfg.max_rank          = 4u;
        cfg.max_rel_error     = 1e-3;
        cfg.power_iters       = 48u;
        cfg.seed              = 0xCAFEBABE12345678ULL;
        cfg.lossless_fallback = false;

        const bool cfg_ok = cyber_llama::mps::mps_kv_config_valid(cfg) &&
                (std::strcmp(cyber_llama::mps::mps_kv_execution_class(),
                             "CLASSICAL-ANALOG:tt-svd-kv") == 0);

        std::vector<uint8_t> wire, wire2;
        MpsKvStats st, st2;
        const int32_t c1 = cyber_llama::mps::mps_kv_compress(
                a.data(), tokens, dim, cfg, wire, &st);
        const int32_t c2 = cyber_llama::mps::mps_kv_compress(
                a.data(), tokens, dim, cfg, wire2, &st2);

        std::vector<float> out;
        uint32_t ot = 0u, od = 0u;
        MpsKvStats dst;
        const int32_t drc = (c1 == 0)
                ? cyber_llama::mps::mps_kv_decompress(
                        wire.data(), wire.size(), out, &ot, &od, &dst)
                : -1;
        const double actual_err = (drc == 0)
                ? frob_err(a, out)
                : std::numeric_limits<double>::infinity();
        const bool roundtrip_ok = (c1 == 0) && (drc == 0) &&
                (ot == tokens) && (od == dim) && (out.size() == a.size()) &&
                st.bound_ok && !st.lossless &&
                (st.rank_used >= 1u) && (st.rank_used <= cfg.max_rank) &&
                std::isfinite(st.rel_frobenius_error) &&
                (st.rel_frobenius_error <= cfg.max_rel_error + 1e-12) &&
                std::isfinite(actual_err) &&
                (actual_err <= cfg.max_rel_error + 1e-12) &&
                (std::fabs(actual_err - st.rel_frobenius_error) < 1e-4) &&
                dst.bound_ok && (dst.tokens == tokens) && (dst.dim == dim);
        log.check(cfg_ok && roundtrip_ok, "mps_kv.roundtrip_lowrank_bound",
                  "rank_used=" + std::to_string(st.rank_used) +
                  " rel_err=" + fmt_double(st.rel_frobenius_error) +
                  " actual_err=" + fmt_double(actual_err) +
                  " wire_bytes=" + std::to_string(wire.size()));
        mps_ok = mps_ok && cfg_ok && roundtrip_ok;

        const bool det_ok = (c1 == 0) && (c2 == 0) && (wire == wire2) &&
                (st.rank_used == st2.rank_used) &&
                (st.rel_frobenius_error == st2.rel_frobenius_error);
        log.check(det_ok, "mps_kv.deterministic",
                  "wire_bytes=" + std::to_string(wire.size()) +
                  " identical=" + std::string(wire == wire2 ? "true" : "false"));

        bool tamper_ok = false;
        if (c1 == 0 && wire.size() > 32u) {
            std::vector<float> bad;
            std::vector<uint8_t> t = wire;
            t[t.size() - 5u] ^= 0x01u;
            const bool payload_rej = (cyber_llama::mps::mps_kv_decompress(
                    t.data(), t.size(), bad, nullptr, nullptr, nullptr) < 0) && bad.empty();
            t = wire;
            t[0] = static_cast<uint8_t>('X');
            const bool magic_rej = (cyber_llama::mps::mps_kv_decompress(
                    t.data(), t.size(), bad, nullptr, nullptr, nullptr) < 0) && bad.empty();
            const bool trunc_rej = (cyber_llama::mps::mps_kv_decompress(
                    wire.data(), wire.size() - 1u, bad, nullptr, nullptr, nullptr) < 0) && bad.empty();
            t = wire;
            t.push_back(0u);
            const bool trailing_rej = (cyber_llama::mps::mps_kv_decompress(
                    t.data(), t.size(), bad, nullptr, nullptr, nullptr) < 0) && bad.empty();
            tamper_ok = payload_rej && magic_rej && trunc_rej && trailing_rej;
        }
        log.check(tamper_ok, "mps_kv.tamper_rejected",
                  "payload flip, bad magic, truncation, trailing byte all rejected");

        MpsKvConfig tight = cfg;
        tight.max_rank = 1u;
        tight.max_rel_error = 1e-3;
        tight.lossless_fallback = false;
        std::vector<uint8_t> bad_wire;
        MpsKvStats bad_st;
        const int32_t tc = cyber_llama::mps::mps_kv_compress(
                a.data(), tokens, dim, tight, bad_wire, &bad_st);
        const bool bound_fail_ok = (tc < 0) && bad_wire.empty() && !bad_st.bound_ok;
        log.check(bound_fail_ok, "mps_kv.bound_fail_closed",
                  "rc=" + std::to_string(tc) +
                  " rel_err=" + fmt_double(bad_st.rel_frobenius_error));
        mps_ok = mps_ok && det_ok && tamper_ok && bound_fail_ok;

        // Plan 47 L6: rank-adaptive policy decisions.
        {
            using cyber_llama::mps::MpsRankDecision;
            using cyber_llama::mps::MpsRankPolicyConfig;
            using cyber_llama::mps::MpsRankPolicyStatus;

            MpsRankPolicyConfig p;
            p.min_rank = 1u;
            p.max_rank = 4u;
            p.max_rel_error = 0.2;
            p.max_rank_ratio = 1.0;

            const double spec[3] = {6.0, 4.0, 2.5};
            const MpsRankDecision dec =
                    cyber_llama::mps::mps_choose_rank_from_spectrum(spec, 3u, p);
            // energies 36,16,6.25 (total 58.25): r=2 discards 10.7% > 4%, r=3 = 0.
            const bool spec_ok = dec.status == MpsRankPolicyStatus::Ok &&
                    dec.rank == 3u && dec.error_certified &&
                    dec.rank <= p.max_rank && dec.predicted_rel_error <= p.max_rel_error;

            MpsRankPolicyConfig tight = p;
            tight.max_rank = 2u;
            const MpsRankDecision dec_tight =
                    cyber_llama::mps::mps_choose_rank_from_spectrum(spec, 3u, tight);
            const bool tight_ok = dec_tight.status == MpsRankPolicyStatus::RankUnachievable &&
                    std::string(cyber_llama::mps::mps_rank_policy_reason(dec_tight.status)) ==
                            "NODATA:rank-policy-unachievable";

            MpsRankPolicyConfig geom = p;
            geom.max_rank = 8u;
            geom.effective_dim = 2.3;
            const MpsRankDecision dec_geom =
                    cyber_llama::mps::mps_choose_rank_from_effective_dim(2.3, geom);
            const bool geom_ok = dec_geom.status == MpsRankPolicyStatus::Ok &&
                    dec_geom.rank == 3u && !dec_geom.error_certified;

            MpsRankPolicyConfig tok = p;
            tok.max_rank = 8u;
            tok.max_rank_ratio = 0.5;
            tok.tokens = 16u;
            tok.dim = 12u;
            const MpsRankDecision dec_tok =
                    cyber_llama::mps::mps_choose_rank_from_tokens(16u, 12u, tok);
            const bool tok_ok = dec_tok.status == MpsRankPolicyStatus::Ok &&
                    dec_tok.rank == 6u && dec_tok.rank_cap == 6u;

            MpsRankPolicyConfig small = tok;
            small.max_rank = 32u;
            small.min_rank = 20u;
            const MpsRankDecision dec_small =
                    cyber_llama::mps::mps_choose_rank_from_tokens(16u, 12u, small);
            const bool small_ok = dec_small.status == MpsRankPolicyStatus::InsufficientTokens &&
                    std::string(cyber_llama::mps::mps_rank_policy_reason(dec_small.status)) ==
                            "NODATA:rank-policy-insufficient-tokens";

            const MpsRankDecision dec_empty =
                    cyber_llama::mps::mps_choose_rank_from_spectrum(nullptr, 0u, p);
            const double zero_spec[2] = {0.0, 0.0};
            const MpsRankDecision dec_zero =
                    cyber_llama::mps::mps_choose_rank_from_spectrum(zero_spec, 2u, p);
            const bool edge_ok = dec_empty.status == MpsRankPolicyStatus::NoSpectrum &&
                    dec_zero.status == MpsRankPolicyStatus::Degenerate;

            const bool policy_ok = spec_ok && tight_ok && geom_ok && tok_ok &&
                    small_ok && edge_ok;
            log.check(policy_ok, "mps_kv.rank_adaptive_policy",
                      "spectrum_rank=" + std::to_string(dec.rank) +
                      " tight=" + cyber_llama::mps::mps_rank_policy_reason(dec_tight.status) +
                      " geom_rank=" + std::to_string(dec_geom.rank) +
                      " token_rank=" + std::to_string(dec_tok.rank) +
                      " small=" + cyber_llama::mps::mps_rank_policy_reason(dec_small.status));
            mps_ok = mps_ok && policy_ok;
        }
    }

    LoopModeSummary loop_modes;
    const bool loop_ok = run_loop_mode_canaries(log, &loop_modes);
    NextgenSummary nextgen;
    const bool nextgen_ok = run_nextgen_module_canaries(log, &nextgen);
    KvPolicySummary kv_policy;
    const bool kv_policy_ok = run_kv_policy_canaries(log, &kv_policy);
    KvExtraSummary kv_extra;
    const bool kv_extra_ok = run_kv_extra_codec_canaries(log, &kv_extra);
    const bool geometry_ok = run_geometry_canaries(log);
    const bool modules_ok = scheduler_ok && horizon_ok && mps_ok && nextgen_ok &&
            kv_policy_ok && kv_extra_ok && loop_ok && geometry_ok &&
            (log.failed == 0);

    std::ostringstream oss;
    oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
        << ",\"sweep\":\"v7_context_free_modules\""
        << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
        << ",\"checks_passed\":" << log.passed
        << ",\"checks_failed\":" << log.failed
        << ",\"scheduler_ok\":" << (scheduler_ok ? "true" : "false")
        << ",\"horizon_ok\":" << (horizon_ok ? "true" : "false")
        << ",\"mps_ok\":" << (mps_ok ? "true" : "false")
        << ",\"nextgen_ok\":" << (nextgen_ok ? "true" : "false")
        << ",\"kv_policy_ok\":" << (kv_policy_ok ? "true" : "false")
        << ",\"kv_arms_observed\":" << kv_policy.observed
        << ",\"kv_arms_nodata\":" << kv_policy.nodata
        << ",\"kv_extra_ok\":" << (kv_extra_ok ? "true" : "false")
        << ",\"kv_extra_observed\":" << kv_extra.observed
        << ",\"kv_extra_nodata\":" << kv_extra.nodata
        << ",\"kvrt_status\":\"" << json_escape(kv_extra.kvrt_status) << "\""
        << ",\"nextgen_extra_observed\":" << nextgen.extra_observed
        << ",\"nextgen_extra_nodata\":" << nextgen.extra_nodata
        << ",\"loop_modes_0_2_ok\":" << (loop_modes.modes_0_2_ok ? "true" : "false")
        << ",\"loop_mode3_ok\":" << (loop_modes.mode3_ok ? "true" : "false")
        << ",\"loop_mode3_status\":\"" << json_escape(loop_modes.mode3_status) << "\""
        << ",\"loop_mode3_plan_steps\":" << loop_modes.mode3_plan_steps
        << ",\"loop_mode3_commits\":" << loop_modes.mode3_commits
        << ",\"loop_mode4_ok\":" << (loop_modes.mode4_ok ? "true" : "false")
        << ",\"loop_mode4_status\":\"" << json_escape(loop_modes.mode4_status) << "\""
        << ",\"loop_mode4_plan_steps\":" << loop_modes.mode4_plan_steps
        << ",\"loop_mode4_commits\":" << loop_modes.mode4_commits
        << ",\"loop_kv_ratio\":" << fmt_double(loop_modes.kv_ratio, 6)
        << ",\"loop_kv_within_budget\":"
        << (loop_modes.kv_within_budget ? "true" : "false")
        << ",\"loop_stability_ok\":"
        << (nextgen.loop_extras.stability_ok ? "true" : "false")
        << ",\"loop_stability_status\":\""
        << json_escape(nextgen.loop_extras.stability_status) << "\""
        << ",\"loop_lowrank_ok\":"
        << (nextgen.loop_extras.lowrank_ok ? "true" : "false")
        << ",\"loop_lowrank_status\":\""
        << json_escape(nextgen.loop_extras.lowrank_status) << "\""
        << ",\"loop_kv_bus_ok\":"
        << (nextgen.loop_extras.kv_bus_ok ? "true" : "false")
        << ",\"loop_kv_bus_status\":\""
        << json_escape(nextgen.loop_extras.kv_bus_status) << "\""
        << ",\"loop_latent_steer_ok\":"
        << (nextgen.loop_extras.latent_steer_ok ? "true" : "false")
        << ",\"loop_latent_steer_status\":\""
        << json_escape(nextgen.loop_extras.latent_steer_status) << "\""
        << ",\"loop_arch_bench_ok\":"
        << (nextgen.loop_extras.arch_bench_ok ? "true" : "false")
        << ",\"loop_arch_bench_status\":\""
        << json_escape(nextgen.loop_extras.arch_bench_status) << "\""
        << ",\"loop_extra_modules_observed\":"
        << nextgen.loop_extras.observed
        << ",\"loop_extra_modules_nodata\":"
        << nextgen.loop_extras.nodata
        << ",\"geometry_ok\":" << (geometry_ok ? "true" : "false")
        << ",\"model\":\"" << json_escape(opts.model_path) << "\""
        << ",\"status\":\"" << (modules_ok ? "OK" : "FAIL") << "\""
        << "}";
    const bool emit_ok = emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl);
    log.check(emit_ok, "v7_modules.receipt_emit", opts.out_jsonl.empty() ? "stdout" : opts.out_jsonl);
    const bool final_ok = modules_ok && emit_ok;
    std::cout << (final_ok ? "PASS " : "FAIL ") << "v7_modules.summary"
              << " :: passed=" << log.passed << " failed=" << log.failed << "\n";
    std::cout.flush();
    return final_ok;
}

bool run_sweep_l_looped_transformer_vulkan(llama_model * model, const Options & opts) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const std::vector<llama_token> prompt = tokenize_text(
            vocab,
            "Architecture verification: AMD Radeon RX 6600 Vulkan looped transformer "
            "dynamic core pass execution with zero KV cache growth. Explain in one sentence:",
            true);
    if (prompt.empty() || n_vocab <= 0) {
        std::cerr << "ERROR: empty prompt or invalid vocab in Sweep L\n";
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    if (cyber_llama_configure_parallel_hpc(
                &cparams, opts.n_ctx, opts.n_batch, opts.n_ubatch, 1u,
                opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) != 0) {
        std::cerr << "ERROR: configure_parallel_hpc failed in Sweep L\n";
        return false;
    }

    struct LoopRun {
        bool               ok = false;
        int32_t            mode = 0;
        int32_t            n_loops = 1;
        int32_t            native_supported = 0;
        uint64_t           core_passes = 0;
        uint64_t           kv_bytes = 0;
        int64_t            bad_logits = 0;
        llama_token        top_tok = 0;
        double             prefill_ms = 0.0;
        std::vector<float> logits;
    };

    auto exec_loop_run = [&](bool call_set_cfg, int32_t mode, int32_t n_loops) -> LoopRun {
        LoopRun r;
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            return r;
        }
        if (call_set_cfg) {
            if (cyber_llama_set_loop_config(ctx, mode, n_loops, -1, -1, 0.35f, 0.65f, 1, 1) != 0) {
                llama_free(ctx);
                return r;
            }
        }
        const auto t0 = SteadyClock::now();
        const int32_t pf_rc = prefill_sequence(ctx, 0, prompt, opts.n_batch);
        const auto t1 = SteadyClock::now();
        if (pf_rc != 0) {
            llama_free(ctx);
            return r;
        }
        r.prefill_ms = elapsed_us(t0, t1) / 1000.0;

        const float * lptr = llama_get_logits_ith(ctx, -1);
        if (lptr) {
            r.logits.assign(lptr, lptr + n_vocab);
            check_logits_and_argmax(r.logits.data(), n_vocab, r.bad_logits, r.top_tok);
        } else {
            r.bad_logits = 1;
        }

        cyber_llama_get_loop_telemetry(
                ctx, &r.mode, &r.n_loops, nullptr, nullptr,
                &r.native_supported, &r.core_passes);
        cyber_llama_kv_health_telemetry(
                ctx, nullptr, &r.kv_bytes, nullptr, nullptr, nullptr);
        llama_free(ctx);
        r.ok = (r.bad_logits == 0) && (r.logits.size() == static_cast<size_t>(n_vocab));
        return r;
    };

    const LoopRun base_def = exec_loop_run(false, 0, 1);
    const LoopRun k1_off   = exec_loop_run(true,  0, 1);
    const LoopRun banach2  = exec_loop_run(true,  1, 2);
    const LoopRun banach3  = exec_loop_run(true,  1, 3);
    const LoopRun rk2_2    = exec_loop_run(true,  2, 2);

    const double max_diff_k1_vs_def =
            (base_def.ok && k1_off.ok)
            ? max_abs_logit_diff(base_def.logits.data(), k1_off.logits.data(), n_vocab)
            : std::numeric_limits<double>::infinity();
    const bool k1_bit_exact = (max_diff_k1_vs_def == 0.0);

    bool all_ok = base_def.ok && k1_off.ok && k1_bit_exact;

    auto emit_case_row = [&](const char * label, const LoopRun & run, bool require_kl_pos, bool check_k3_growth) {
        const double kl_1_to_k = (k1_off.ok && run.ok)
                ? compute_kl_logits(run.logits, k1_off.logits)
                : std::numeric_limits<double>::quiet_NaN();
        const bool kv_zero_bloat = (k1_off.kv_bytes > 0u) && (run.kv_bytes == k1_off.kv_bytes);
        const bool passes_ok = check_k3_growth ? (run.core_passes > k1_off.core_passes) : (run.core_passes >= k1_off.core_passes);
        const bool kl_ok = require_kl_pos
                ? (std::isfinite(kl_1_to_k) && kl_1_to_k > 0.0)
                : (std::isfinite(kl_1_to_k) && kl_1_to_k == 0.0);
        const bool row_ok = run.ok && (run.native_supported == 1) && kv_zero_bloat && passes_ok && kl_ok;
        if (!row_ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"L_looped_transformer_vulkan\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"config\":\"" << label << "\""
            << ",\"mode\":" << run.mode
            << ",\"n_loops\":" << run.n_loops
            << ",\"native_supported\":" << run.native_supported
            << ",\"core_passes\":" << run.core_passes
            << ",\"kv_bytes\":" << run.kv_bytes
            << ",\"kv_bytes_k1\":" << k1_off.kv_bytes
            << ",\"kv_zero_bloat\":" << (kv_zero_bloat ? "true" : "false")
            << ",\"max_logit_diff_vs_default\":" << (std::strcmp(label, "k1_off") == 0 ? fmt_double(max_diff_k1_vs_def) : "null")
            << ",\"kl_1_to_k\":" << fmt_double(kl_1_to_k)
            << ",\"top_tok\":" << run.top_tok
            << ",\"bad_logits\":" << run.bad_logits
            << ",\"prefill_ms\":" << fmt_double(run.prefill_ms)
            << ",\"status\":\"" << (row_ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    };

    emit_case_row("k1_off",   k1_off,  false, false);
    emit_case_row("banach_k2", banach2, true,  true);
    emit_case_row("banach_k3", banach3, true,  true);
    emit_case_row("rk2_k2",    rk2_2,   true,  true);

    // Cross-pass DoLa-on-Loops contrastive mobilization between K=3 (deep) and K=1 (shallow).
    {
        constexpr double kContrastBeta = 0.50;
        constexpr double kPlausAlpha   = 0.05;
        constexpr double kKlMax        = 0.35;

        std::vector<float> out_logits(static_cast<size_t>(n_vocab), 0.0f);
        double kl_out = 0.0;
        double ent_after = 0.0;
        int32_t top_changed = 0;
        int64_t bad_out = 0;
        llama_token top_after = 0;

        int32_t rc = -1;
        if (banach3.ok && k1_off.ok) {
            rc = cyber_llama_sample_loop_contrast(
                    banach3.logits.data(), k1_off.logits.data(), n_vocab,
                    kContrastBeta, kPlausAlpha, kKlMax,
                    out_logits.data(), &kl_out, &ent_after, &top_changed);
            if (rc == 0) {
                check_logits_and_argmax(out_logits.data(), n_vocab, bad_out, top_after);
            }
        }
        const bool contrast_ok = (rc == 0) && (bad_out == 0) &&
                std::isfinite(kl_out) && (kl_out <= kKlMax + 1e-6) &&
                std::isfinite(ent_after);
        if (!contrast_ok) {
            all_ok = false;
        }

        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"L_looped_transformer_vulkan\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"config\":\"dola_on_loops_k3_vs_k1\""
            << ",\"rc\":" << rc
            << ",\"kl_out\":" << fmt_double(kl_out)
            << ",\"kl_max\":" << fmt_double(kKlMax)
            << ",\"entropy_after\":" << fmt_double(ent_after)
            << ",\"top_changed\":" << top_changed
            << ",\"top_after\":" << top_after
            << ",\"bad_logits\":" << bad_out
            << ",\"status\":\"" << (contrast_ok ? "OK" : "FAIL") << "\""
            << "}";
        if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
            all_ok = false;
        }
    }

    return all_ok;
}

// Pure, model-free canary for the KV capacity planner used by the parallel
// sweeps. Pinned to the two FAIL rows in receipt a7bd1ea4 (P8 unified and P4
// non-unified at n_ctx 2048) plus their feasible controls.
bool run_kv_capacity_selftest() {
    struct Case {
        const char * name;
        uint32_t     requested;
        int32_t      P;
        int32_t      k_prefix;
        int32_t      n_decode;
        int32_t      kv_unified;
        bool         main_fits_at_requested;
        bool         control_fits_at_requested;
        uint32_t     n_ctx_main;
        uint32_t     n_ctx_control;
        uint32_t     cells_main;
    };
    static const Case cases[] = {
        // Receipt a7bd1ea4 regressions: capacity-infeasible at the requested 2048.
        {"receipt-p8-kvu1-2048", 2048, 8, 512, 16, 1, true,  false, 2048, 4096, 2048},
        {"receipt-p4-kvu0-2048", 2048, 4, 512, 16, 0, false, true,  3072, 3072, 768},
        // Same workloads with enough context fit both paths.
        {"p8-kvu1-4096",        4096, 8, 512, 16, 1, true,  true,  4096, 4096, 4096},
        {"p4-kvu0-4096",        4096, 4, 512, 16, 0, true,  true,  4096, 4096, 1024},
        // Smaller prefixes fit the original 2048 context.
        {"p4-kvu0-2048-kp256",  2048, 4, 256, 16, 0, true,  true,  2048, 2048, 512},
        {"p8-kvu1-2048-kp128",  2048, 8, 128, 16, 1, true,  true,  2048, 2048, 2048},
        // Degenerate P=1: one stream, no fork pressure.
        {"p1-kvu1-2048",        2048, 1, 512, 16, 1, true,  true,  2048, 2048, 2048},
    };
    bool all_ok = true;
    for (const Case & c : cases) {
        const KvCapacityPlan plan = plan_kv_capacity(
                c.requested, c.P, c.k_prefix, c.n_decode, c.kv_unified);
        const bool ok =
                plan.main_fits_at_requested    == c.main_fits_at_requested &&
                plan.control_fits_at_requested == c.control_fits_at_requested &&
                plan.n_ctx_main                == c.n_ctx_main &&
                plan.n_ctx_control             == c.n_ctx_control &&
                plan.cells_per_seq_main        == c.cells_main &&
                plan.main_fits && plan.control_fits;
        all_ok = all_ok && ok;
        std::cout << (ok ? "PASS " : "FAIL ") << c.name
                  << " requested=" << c.requested
                  << " P=" << c.P
                  << " kp=" << c.k_prefix
                  << " nd=" << c.n_decode
                  << " kvu=" << c.kv_unified
                  << " main_at_req=" << (plan.main_fits_at_requested ? 1 : 0)
                  << " ctl_at_req=" << (plan.control_fits_at_requested ? 1 : 0)
                  << " n_ctx_main=" << plan.n_ctx_main
                  << " n_ctx_ctl=" << plan.n_ctx_control
                  << " cells_main=" << plan.cells_per_seq_main
                  << "\n";
    }
    const bool pad_ok = pad_up_256(0) == 0 && pad_up_256(1) == 256 &&
                        pad_up_256(256) == 256 && pad_up_256(257) == 512;
    all_ok = all_ok && pad_ok;
    std::cout << (pad_ok ? "PASS " : "FAIL ") << "pad_up_256\n";
    return all_ok;
}

bool parse_args(int argc, char ** argv, Options & opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char * name) -> const char * {
            if (i + 1 >= argc) {
                std::cerr << "ERROR: missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--model") {
            const char * v = need("--model"); if (!v) return false; opts.model_path = v;
        } else if (arg == "--mode") {
            const char * v = need("--mode"); if (!v) return false; opts.mode = v;
        } else if (arg == "--out-jsonl" || arg == "--out" || arg == "--append-receipt") {
            const char * v = need(arg.c_str()); if (!v) return false; opts.out_jsonl = v;
        } else if (arg == "--label") {
            const char * v = need("--label"); if (!v) return false; opts.label = v;
        } else if (arg == "--env-tag") {
            const char * v = need("--env-tag"); if (!v) return false; opts.env_tag = v;
        } else if (arg == "--n-ctx") {
            const char * v = need("--n-ctx"); if (!v) return false; opts.n_ctx = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
        } else if (arg == "--k-prefix") {
            const char * v = need("--k-prefix"); if (!v) return false; opts.k_prefix = static_cast<int32_t>(std::strtol(v, nullptr, 10));
        } else if (arg == "--n-decode") {
            const char * v = need("--n-decode"); if (!v) return false; opts.n_decode = static_cast<int32_t>(std::strtol(v, nullptr, 10));
        } else if (arg == "--p") {
            const char * v = need("--p"); if (!v) return false; opts.p_single = static_cast<int32_t>(std::strtol(v, nullptr, 10));
        } else if (arg == "--kv-unified") {
            const char * v = need("--kv-unified"); if (!v) return false; opts.kv_unified = static_cast<int32_t>(std::strtol(v, nullptr, 10));
        } else {
            std::cerr << "ERROR: unknown argument: " << arg << "\n";
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    Options opts;
    if (!parse_args(argc, argv, opts)) {
        return 2;
    }

    // Model-free capacity canary: no backend init, no GPU, no model needed.
    if (opts.mode == "kv-capacity") {
        return run_kv_capacity_selftest() ? 0 : 1;
    }

    // Enforce Vulkan GPU0 unless caller is running a specific child.
    if (std::getenv("GGML_VK_VISIBLE_DEVICES") == nullptr) {
        ::setenv("GGML_VK_VISIBLE_DEVICES", "0", 1);
    }

    llama_log_set(silent_log_callback, nullptr);
    llama_backend_init();

    bool all_ok = true;

    if (opts.mode == "cvec-predicate") {
        all_ok = run_cvec_shift_predicate_selftest();
        llama_backend_free();
        return all_ok ? 0 : 1;
    }

    if (opts.mode == "v5") {
        if (opts.out_jsonl.empty()) {
            opts.out_jsonl = kDefaultSweepJsonl;
        }

        bool abi_v5_ok = false;
        if (!run_abi_v5_contract(opts, abi_v5_ok)) {
            all_ok = false;
        }

        if (abi_v5_ok) {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = 99;
            llama_model * model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
            if (!model) {
                std::cerr << "ERROR: failed to load model: " << opts.model_path << "\n";
                llama_backend_free();
                return 3;
            }

            // One-shot untimed Vulkan pipeline warmup matching Sweep E.
            {
                const llama_vocab * vocab = llama_model_get_vocab(model);
                const std::vector<llama_token> wprefix = build_prefix_tokens(vocab, 16);
                llama_context_params wp = llama_context_default_params();
                if (cyber_llama_configure_parallel_hpc(
                            &wp, opts.n_ctx, opts.n_batch, opts.n_ubatch, 1u,
                            opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) == 0) {
                    if (llama_context * wctx = llama_init_from_model(model, wp)) {
                        prefill_sequence(wctx, 0, wprefix, opts.n_batch);
                        llama_free(wctx);
                    }
                }
            }

            if (!run_sweep_g_ckv2_vs_ckv1(model, opts)) {
                all_ok = false;
            }
            if (!run_sweep_h_beyond_ar(model, opts)) {
                all_ok = false;
            }
            llama_model_free(model);

            if (!run_sweep_i_native_physics(opts)) {
                all_ok = false;
            }
        }
    }

    if (opts.mode == "v6") {
        if (opts.out_jsonl.empty()) {
            opts.out_jsonl = kDefaultSweepJsonl;
        }

        bool abi_v6_ok = false;
        if (!run_abi_v6_contract(opts, abi_v6_ok)) {
            all_ok = false;
        }

        if (abi_v6_ok) {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = 99;
            llama_model * model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
            if (!model) {
                std::cerr << "ERROR: failed to load model: " << opts.model_path << "\n";
                llama_backend_free();
                return 3;
            }

            // One-shot untimed Vulkan pipeline warmup matching Sweeps E/v5.
            {
                const llama_vocab * vocab = llama_model_get_vocab(model);
                const std::vector<llama_token> wprefix = build_prefix_tokens(vocab, 16);
                llama_context_params wp = llama_context_default_params();
                if (cyber_llama_configure_parallel_hpc(
                            &wp, opts.n_ctx, opts.n_batch, opts.n_ubatch, 1u,
                            opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) == 0) {
                    if (llama_context * wctx = llama_init_from_model(model, wp)) {
                        prefill_sequence(wctx, 0, wprefix, opts.n_batch);
                        llama_free(wctx);
                    }
                }
            }

            if (!run_sweep_j_contrastive_and_ortho_cvec(model, opts)) {
                all_ok = false;
            }
            if (!run_sweep_k_adaptive_speculative(model, opts)) {
                all_ok = false;
            }
            llama_model_free(model);
        }
    }

    // ABI-7-compatible J-sweep path. mode v6 refuses whenever the live ABI is
    // not exactly 6, but the cvec/contrastive entry points are additive v6
    // symbols that ABI 7 still exports. This mode runs the same Sweep J code
    // path on the live ABI, or records a typed NODATA row instead of exiting.
    if (opts.mode == "cvec") {
        if (opts.out_jsonl.empty()) {
            opts.out_jsonl = kDefaultSweepJsonl;
        }
        const int32_t live_abi = cyber_llama_ext_abi_version();
        const bool syms_ok =
                (::dlsym(RTLD_DEFAULT, "cyber_llama_apply_orthogonal_cvec") != nullptr) &&
                (::dlsym(RTLD_DEFAULT, "cyber_llama_sample_contrastive_mobilize") != nullptr);
        if (live_abi < 6 || !syms_ok) {
            std::ostringstream oss;
            oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
                << ",\"sweep\":\"J_v6_contrastive_and_ortho_cvec\""
                << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
                << ",\"metric\":\"orthogonal_cvec_vulkan\""
                << ",\"abi_version\":" << live_abi
                << ",\"v6_symbols_resolved\":" << (syms_ok ? "true" : "false")
                << ",\"reason\":\"NODATA:cvec-abi-gate\""
                << ",\"model\":\"" << json_escape(opts.model_path) << "\""
                << ",\"status\":\"FAIL\""
                << "}";
            if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
                all_ok = false;
            }
            all_ok = false;
        } else {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = 99;
            llama_model * model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
            if (!model) {
                std::cerr << "ERROR: failed to load model: " << opts.model_path << "\n";
                llama_backend_free();
                return 3;
            }

            // One-shot untimed Vulkan pipeline warmup matching Sweeps E/v5/v6.
            {
                const llama_vocab * vocab = llama_model_get_vocab(model);
                const std::vector<llama_token> wprefix = build_prefix_tokens(vocab, 16);
                llama_context_params wp = llama_context_default_params();
                if (cyber_llama_configure_parallel_hpc(
                            &wp, opts.n_ctx, opts.n_batch, opts.n_ubatch, 1u,
                            opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) == 0) {
                    if (llama_context * wctx = llama_init_from_model(model, wp)) {
                        prefill_sequence(wctx, 0, wprefix, opts.n_batch);
                        llama_free(wctx);
                    }
                }
            }

            if (!run_sweep_j_contrastive_and_ortho_cvec(model, opts)) {
                all_ok = false;
            }
            llama_model_free(model);
        }
    }

    if (opts.mode == "v7") {
        if (opts.out_jsonl.empty()) {
            opts.out_jsonl = kDefaultSweepJsonl;
        }

        bool abi_v7_ok = false;
        if (!run_abi_v7_contract(opts, abi_v7_ok)) {
            all_ok = false;
        }

        if (!run_v7_module_canaries(opts)) {
            all_ok = false;
        }

        if (abi_v7_ok) {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = 99;
            llama_model * model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
            if (!model) {
                std::cerr << "ERROR: failed to load model: " << opts.model_path << "\n";
                llama_backend_free();
                return 3;
            }

            // One-shot untimed Vulkan pipeline warmup matching Sweeps E/v5/v6.
            {
                const llama_vocab * vocab = llama_model_get_vocab(model);
                const std::vector<llama_token> wprefix = build_prefix_tokens(vocab, 16);
                llama_context_params wp = llama_context_default_params();
                if (cyber_llama_configure_parallel_hpc(
                            &wp, opts.n_ctx, opts.n_batch, opts.n_ubatch, 1u,
                            opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) == 0) {
                    if (llama_context * wctx = llama_init_from_model(model, wp)) {
                        prefill_sequence(wctx, 0, wprefix, opts.n_batch);
                        llama_free(wctx);
                    }
                }
            }

            if (!run_sweep_l_looped_transformer_vulkan(model, opts)) {
                all_ok = false;
            }
            llama_model_free(model);
        }
    }

    if (opts.mode == "all" || opts.mode == "contract") {
        // Compile/export ABI contract is selected truthfully from the live ABI
        // version and never requires a loaded model. Model-dependent live
        // checks remain typed NODATA:model-not-loaded in the contract row.
        const int32_t live_abi = cyber_llama_ext_abi_version();
        if (live_abi == 7) {
            bool abi_v7_ok = false;
            if (!run_abi_v7_contract(opts, abi_v7_ok)) {
                all_ok = false;
            }
        } else if (live_abi == 6) {
            bool abi_v6_ok = false;
            if (!run_abi_v6_contract(opts, abi_v6_ok)) {
                all_ok = false;
            }
        } else if (live_abi == 5) {
            bool abi_v5_ok = false;
            if (!run_abi_v5_contract(opts, abi_v5_ok)) {
                all_ok = false;
            }
        } else if (live_abi == 4) {
            if (!run_abi_v4_contract(opts)) {
                all_ok = false;
            }
        } else {
            std::ostringstream oss;
            oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
                << ",\"sweep\":\"abi_contract\""
                << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
                << ",\"abi_version\":" << live_abi
                << ",\"expected_abi_version\":7"
                << ",\"live_model_contract\":\"NODATA:model-not-loaded\""
                << ",\"model_loaded\":false"
                << ",\"reason\":\"NODATA:abi-version-unsupported\""
                << ",\"model\":\"" << json_escape(opts.model_path) << "\""
                << ",\"status\":\"FAIL\""
                << "}";
            if (!emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl)) {
                all_ok = false;
            }
            all_ok = false;
        }
    }

    if (opts.mode == "all" || opts.mode == "modules") {
        if (!run_v7_module_canaries(opts)) {
            all_ok = false;
        }
    }

    if (opts.mode == "geometry") {
        if (!run_geometry_mode(opts)) {
            all_ok = false;
        }
    }

    if (opts.mode == "kv") {
        if (!run_kv_mode(opts)) {
            all_ok = false;
        }
    }

    if (opts.mode == "nextgen") {
        CanaryLog log;
        NextgenSummary ng;
        const bool ok = run_nextgen_module_canaries(log, &ng);
        const bool kvec_built = kv_arm_symbol_available(kv_arm_spec(3u).symbol);
        std::ostringstream oss;
        oss << "{\"suite\":\"cyber_llama_hpc_sweep\""
            << ",\"sweep\":\"v7_nextgen_modules\""
            << ",\"timestamp_utc\":\"" << utc_now_iso8601() << "\""
            << ",\"checks_passed\":" << log.passed
            << ",\"checks_failed\":" << log.failed
            << ",\"multi_hop_status\":\"" << (ng.multi_hop_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"hop_compiler_status\":\"" << (ng.hop_compiler_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"native_reasoner_status\":\"" << (ng.native_reasoner_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"grammar_guard_status\":\"" << (ng.grammar_guard_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"kvql_status\":\"" << (ng.kvql_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"kvec_status\":\"" << (kvec_built ? "OBSERVED" : "NODATA:unbuilt-kv-kvec") << "\""
            << ",\"knowledge_router_status\":\"" << (ng.knowledge_router_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"dynamic_arch_status\":\"" << (ng.dynamic_arch_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"physics_steer_status\":\"" << (ng.physics_steer_ok ? "OBSERVED" : "FAIL") << "\""
            << ",\"implicit_loop_status\":\"" << json_escape(ng.implicit_loop_status) << "\""
            << ",\"multi_timescale_status\":\"" << json_escape(ng.multi_timescale_status) << "\""
            << ",\"latent_loop_search_status\":\"" << json_escape(ng.latent_loop_search_status) << "\""
            << ",\"loop_stability_ok\":"
            << (ng.loop_extras.stability_ok ? "true" : "false")
            << ",\"loop_stability_status\":\""
            << json_escape(ng.loop_extras.stability_status) << "\""
            << ",\"loop_lowrank_ok\":"
            << (ng.loop_extras.lowrank_ok ? "true" : "false")
            << ",\"loop_lowrank_status\":\""
            << json_escape(ng.loop_extras.lowrank_status) << "\""
            << ",\"loop_kv_bus_ok\":"
            << (ng.loop_extras.kv_bus_ok ? "true" : "false")
            << ",\"loop_kv_bus_status\":\""
            << json_escape(ng.loop_extras.kv_bus_status) << "\""
            << ",\"loop_latent_steer_ok\":"
            << (ng.loop_extras.latent_steer_ok ? "true" : "false")
            << ",\"loop_latent_steer_status\":\""
            << json_escape(ng.loop_extras.latent_steer_status) << "\""
            << ",\"loop_arch_bench_ok\":"
            << (ng.loop_extras.arch_bench_ok ? "true" : "false")
            << ",\"loop_arch_bench_status\":\""
            << json_escape(ng.loop_extras.arch_bench_status) << "\""
            << ",\"loop_extra_modules_observed\":" << ng.loop_extras.observed
            << ",\"loop_extra_modules_nodata\":" << ng.loop_extras.nodata
            << ",\"extra_modules_observed\":" << ng.extra_observed
            << ",\"extra_modules_nodata\":" << ng.extra_nodata
            << ",\"model\":\"" << json_escape(opts.model_path) << "\""
            << ",\"status\":\"" << (ok ? "OK" : "FAIL") << "\""
            << "}";
        const bool emit_ok = emit_row(seal_jsonl_row(oss.str()), opts.out_jsonl);
        log.check(emit_ok, "nextgen.receipt_emit",
                  opts.out_jsonl.empty() ? "stdout" : opts.out_jsonl);
        const bool final_ok = ok && emit_ok;
        std::cout << (final_ok ? "PASS " : "FAIL ") << "v7_nextgen.summary"
                  << " :: passed=" << log.passed << " failed=" << log.failed << "\n";
        std::cout.flush();
        if (!final_ok) {
            all_ok = false;
        }
    }

    if (opts.mode == "all" || opts.mode == "sweep-e" || opts.mode == "sweep-f-single") {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 99;
        llama_model * model = llama_model_load_from_file(opts.model_path.c_str(), mparams);
        if (!model) {
            std::cerr << "ERROR: failed to load model: " << opts.model_path << "\n";
            llama_backend_free();
            return 3;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const std::vector<llama_token> prefix_tokens = build_prefix_tokens(vocab, opts.k_prefix);

        // One-shot untimed Vulkan pipeline warmup so P=1 is not skewed by cold shader compilation.
        {
            llama_context_params wp = llama_context_default_params();
            if (cyber_llama_configure_parallel_hpc(
                        &wp, opts.n_ctx, opts.n_batch, opts.n_ubatch, 1u,
                        opts.use_q8_kv, opts.use_flash_attn, 1, opts.swa_full, opts.n_threads_phys) == 0) {
                if (llama_context * wctx = llama_init_from_model(model, wp)) {
                    std::vector<llama_token> wtoks(
                            prefix_tokens.begin(),
                            prefix_tokens.begin() + std::min<size_t>(16u, prefix_tokens.size()));
                    prefill_sequence(wctx, 0, wtoks, opts.n_batch);
                    llama_free(wctx);
                }
            }
        }

        if (opts.mode == "all" || opts.mode == "sweep-e") {
            static constexpr int32_t kPs[4] = {1, 2, 4, 8};
            for (int idx = 0; idx < 4; ++idx) {
                const int32_t P = kPs[idx];
                const bool do_neg = (P == 4);
                const ParallelRunResult r = run_parallel_benchmark(
                        model, prefix_tokens, P, opts, /*run_unshared_control=*/true, do_neg);
                const std::string cfg = "P" + std::to_string(P) + "_q8_0_fa1_kvu1_swafull1";
                if (!emit_row(format_sweep_row("E_parallel_sessions", cfg, "default", P, opts, r), opts.out_jsonl)) {
                    all_ok = false;
                }
                if (!r.ok) {
                    all_ok = false;
                }
            }
        } else if (opts.mode == "sweep-f-single") {
            const ParallelRunResult r = run_parallel_benchmark(
                    model, prefix_tokens, opts.p_single, opts, /*run_unshared_control=*/true, /*run_neg_checks=*/false);
            const std::string cfg = opts.label.empty()
                    ? ("P" + std::to_string(opts.p_single) + "_kvu" + std::to_string(opts.kv_unified))
                    : opts.label;
            if (!emit_row(format_sweep_row("F_matched_controls", cfg, opts.env_tag, opts.p_single, opts, r), opts.out_jsonl)) {
                all_ok = false;
            }
            if (!r.ok) {
                all_ok = false;
            }
        }

        llama_model_free(model);
    }

    llama_backend_free();

    // Run Sweep F matched controls as fresh child processes so Vulkan env knobs take effect cleanly.
    if (opts.mode == "all") {
        const std::string self_exe = get_self_exe_path(argv[0]);
        if (spawn_sweep_f_child(self_exe, opts, "P4_fused_default_kvu1", "vk_default", 1, {}) != 0) {
            all_ok = false;
        }
        if (spawn_sweep_f_child(self_exe, opts, "P4_fused_default_kvu0", "vk_default", 0, {}) != 0) {
            all_ok = false;
        }
        if (spawn_sweep_f_child(self_exe, opts, "P4_disable_fusion_kvu1", "GGML_VK_DISABLE_FUSION=1", 1,
                {{"GGML_VK_DISABLE_FUSION", "1"}}) != 0) {
            all_ok = false;
        }
        if (spawn_sweep_f_child(self_exe, opts, "P4_memprio_async_tq_kvu1",
                "GGML_VK_ENABLE_MEMORY_PRIORITY=1 GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1", 1,
                {{"GGML_VK_ENABLE_MEMORY_PRIORITY", "1"}, {"GGML_VK_ASYNC_USE_TRANSFER_QUEUE", "1"}}) != 0) {
            all_ok = false;
        }
    }

    return all_ok ? 0 : 1;
}
