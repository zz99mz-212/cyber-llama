// Clean-room deterministic CPU sampling policy pipeline prototype (R149).
// Classical CPU numerical code only; no llama/ggml/server dependencies and no
// quantum algorithm or speedup claim. See sampling_policy.hpp for contract.

#include "cyber_llama/sampling_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <utility>

namespace cyber_llama {
namespace sampling_policy {

namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

uint32_t rotr32(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t total = 0;
    uint8_t  buf[64];
    size_t   buf_len = 0;

    void init() noexcept {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total = 0;
        buf_len = 0;
    }

    void transform(const uint8_t block[64]) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const void * data, size_t len) noexcept {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                transform(buf);
                buf_len = 0;
            }
        }
    }

    std::string final_hex() noexcept {
        const uint64_t bits = total * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0x00u;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>(bits >> (56 - i * 8));
        }
        update(len_be, 8);

        static const char * hex = "0123456789abcdef";
        std::string out;
        out.resize(64);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte =
                    static_cast<uint8_t>(state[i] >> (24 - j * 8));
                out[i * 8 + j * 2 + 0] = hex[byte >> 4];
                out[i * 8 + j * 2 + 1] = hex[byte & 0x0fu];
            }
        }
        return out;
    }
};

std::string sha256_string(const std::string & text) {
    Sha256Ctx ctx;
    ctx.init();
    if (!text.empty()) {
        ctx.update(text.data(), text.size());
    }
    return ctx.final_hex();
}

void append_u32_le(Sha256Ctx & ctx, uint32_t v) noexcept {
    uint8_t b[4];
    b[0] = static_cast<uint8_t>(v & 0xffu);
    b[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    b[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    b[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
    ctx.update(b, 4);
}

void append_u64_le(Sha256Ctx & ctx, uint64_t v) noexcept {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) {
        b[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffu);
    }
    ctx.update(b, 8);
}

uint32_t float_bits(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

uint64_t double_bits(double d) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

std::string hex_u64(uint64_t v) {
    static const char * hex = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 0; i < 16; ++i) {
        out[15 - i] = hex[v & 0x0fu];
        v >>= 4;
    }
    return out;
}

void append_kv_hex(std::string & out, const char * key, uint64_t v) {
    out += key;
    out += '=';
    out += hex_u64(v);
    out += ';';
}

void append_kv_int(std::string & out, const char * key, int64_t v) {
    out += key;
    out += '=';
    out += std::to_string(v);
    out += ';';
}

void append_kv_double(std::string & out, const char * key, double v) {
    out += key;
    out += '=';
    out += hex_u64(double_bits(v));
    out += ';';
}

void append_kv_string(std::string & out, const char * key,
                      const std::string & v) {
    out += key;
    out += '=';
    out += std::to_string(v.size());
    out += ':';
    out += v;
    out += ';';
}

void hash_domain(Sha256Ctx & ctx, const char * domain) noexcept {
    ctx.update(domain, std::strlen(domain));
}

std::string digest_logits(const float * logits, int32_t n_vocab) {
    Sha256Ctx ctx;
    ctx.init();
    hash_domain(ctx, "sampling-policy-input-v1;");
    append_u32_le(ctx, static_cast<uint32_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) {
        append_u32_le(ctx, float_bits(logits[i]));
    }
    return ctx.final_hex();
}

std::string digest_history(const HistoryView & history) {
    Sha256Ctx ctx;
    ctx.init();
    hash_domain(ctx, "sampling-policy-history-v1;");
    append_u32_le(ctx, static_cast<uint32_t>(history.n_tokens));
    for (int32_t i = 0; i < history.n_tokens; ++i) {
        append_u32_le(ctx, static_cast<uint32_t>(history.tokens[i]));
    }
    return ctx.final_hex();
}

std::string digest_mask(const TokenMask & mask) {
    Sha256Ctx ctx;
    ctx.init();
    hash_domain(ctx, "sampling-policy-grammar-mask-v1;");
    append_u64_le(ctx, static_cast<uint64_t>(mask.size()));
    append_u32_le(ctx, static_cast<uint32_t>(mask.words().size()));
    for (uint64_t word : mask.words()) {
        append_u64_le(ctx, word);
    }
    return ctx.final_hex();
}

uint64_t fnv_mix(uint64_t h, uint8_t byte) noexcept {
    h ^= byte;
    h *= 1099511628211ull;
    return h;
}

uint64_t fnv_u64(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h = fnv_mix(h, static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    return h;
}

uint64_t fnv_double(uint64_t h, double d) noexcept {
    return fnv_u64(h, double_bits(d));
}

int32_t count_support(const std::vector<double> & z) noexcept {
    int32_t count = 0;
    for (double v : z) {
        if (std::isfinite(v)) {
            ++count;
        }
    }
    return count;
}

struct SplitMix64 {
    uint64_t state;

    explicit SplitMix64(uint64_t seed) noexcept
        : state(seed) {}

    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    // Uniform strictly inside (0, 1), 52-bit resolution. The midpoint
    // offset and 52-bit grid keep every result strictly below 1.0 in IEEE
    // double (a 53-bit grid can round the top point up to exactly 1.0).
    double uniform_open() noexcept {
        const uint64_t r = next() >> 12; // 0 .. 2^52-1
        return (static_cast<double>(r) + 0.5) *
               (1.0 / 4503599627370496.0); // 2^52
    }
};

PolicyStatus compute_probs(const std::vector<double> & z,
                           std::vector<double> & probs,
                           double * out_max_prob,
                           double * out_entropy) {
    const int32_t n = static_cast<int32_t>(z.size());
    probs.assign(static_cast<size_t>(n), 0.0);

    double max_z = kNegInf;
    for (int32_t i = 0; i < n; ++i) {
        if (std::isfinite(z[static_cast<size_t>(i)]) &&
            z[static_cast<size_t>(i)] > max_z) {
            max_z = z[static_cast<size_t>(i)];
        }
    }
    if (!std::isfinite(max_z)) {
        return PolicyStatus::EmptySupport;
    }

    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double v = z[static_cast<size_t>(i)];
        if (std::isfinite(v)) {
            const double e = std::exp(v - max_z);
            if (!std::isfinite(e)) {
                return PolicyStatus::NumericOverflow;
            }
            probs[static_cast<size_t>(i)] = e;
            sum += e;
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return PolicyStatus::NumericOverflow;
    }

    const double inv_sum = 1.0 / sum;
    double max_prob = 0.0;
    double entropy = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double & p = probs[static_cast<size_t>(i)];
        if (p > 0.0) {
            p *= inv_sum;
            if (!std::isfinite(p)) {
                return PolicyStatus::NumericOverflow;
            }
            if (p > max_prob) {
                max_prob = p;
            }
            entropy -= p * std::log(p);
        }
    }
    if (!std::isfinite(max_prob) || !std::isfinite(entropy)) {
        return PolicyStatus::NumericOverflow;
    }
    if (entropy < 0.0) {
        entropy = 0.0;
    }
    if (out_max_prob != nullptr) {
        *out_max_prob = max_prob;
    }
    if (out_entropy != nullptr) {
        *out_entropy = entropy;
    }
    return PolicyStatus::Ok;
}

} // namespace

const char * status_text(PolicyStatus status) noexcept {
    switch (status) {
        case PolicyStatus::Ok: return "OK";
        case PolicyStatus::InvalidConfig: return "RED:invalid-config";
        case PolicyStatus::InvalidLogits: return "RED:invalid-logits";
        case PolicyStatus::LogitNaN: return "RED:logit-nan";
        case PolicyStatus::LogitPosInf: return "RED:logit-posinf";
        case PolicyStatus::EmptySupport: return "NODATA:empty-support";
        case PolicyStatus::MaskSizeMismatch: return "RED:mask-size-mismatch";
        case PolicyStatus::HistoryInvalid: return "RED:invalid-history";
        case PolicyStatus::NumericOverflow: return "RED:numeric-overflow";
        case PolicyStatus::LimitExceeded: return "RED:limit-exceeded";
        case PolicyStatus::TamperDetected: return "RED:tamper-detected";
    }
    return "RED:unknown-status";
}

bool status_is_nodata(PolicyStatus status) noexcept {
    const char * text = status_text(status);
    return std::strncmp(text, "NODATA:", 7) == 0;
}

bool status_is_red(PolicyStatus status) noexcept {
    const char * text = status_text(status);
    return std::strncmp(text, "RED:", 4) == 0;
}

// ---- TokenMask --------------------------------------------------------------

TokenMask::TokenMask(size_t n, bool allow_all) {
    reset(n, allow_all);
}

void TokenMask::clear_extra_bits() noexcept {
    if (words_.empty()) {
        return;
    }
    const size_t rem = size_ % 64u;
    if (rem != 0u) {
        const uint64_t keep = (uint64_t{1} << rem) - 1u;
        words_.back() &= keep;
    }
}

void TokenMask::reset(size_t n, bool allow_all) {
    size_ = n;
    const size_t nwords = (n + 63u) / 64u;
    words_.assign(nwords, allow_all ? ~uint64_t{0} : uint64_t{0});
    clear_extra_bits();
}

void TokenMask::set_all(bool allow_all) noexcept {
    const uint64_t fill = allow_all ? ~uint64_t{0} : uint64_t{0};
    std::fill(words_.begin(), words_.end(), fill);
    clear_extra_bits();
}

void TokenMask::set(size_t index, bool allowed) noexcept {
    if (index >= size_) {
        return;
    }
    const uint64_t bit = uint64_t{1} << (index % 64u);
    uint64_t & word = words_[index / 64u];
    if (allowed) {
        word |= bit;
    } else {
        word &= ~bit;
    }
}

bool TokenMask::get(size_t index) const noexcept {
    if (index >= size_) {
        return false;
    }
    return ((words_[index / 64u] >> (index % 64u)) & 1u) != 0u;
}

bool TokenMask::any() const noexcept {
    for (uint64_t word : words_) {
        if (word != 0) {
            return true;
        }
    }
    return false;
}

// ---- config / trace / receipt ----------------------------------------------

PolicyStatus validate_config(const PolicyConfig & c) noexcept {
    if (!std::isfinite(c.temperature) || c.temperature < 0.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (c.top_k < 0 || c.top_k > kMaxVocab) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.top_p) || c.top_p <= 0.0 || c.top_p > 1.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.min_p) || c.min_p < 0.0 || c.min_p > 1.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.typical_p) || c.typical_p < 0.0 ||
        c.typical_p > 1.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.repetition_penalty) ||
        c.repetition_penalty <= 0.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.frequency_penalty) || c.frequency_penalty < 0.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.presence_penalty) || c.presence_penalty < 0.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (c.history_window < 0 || c.history_window > kMaxHistory) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.dry_multiplier) || c.dry_multiplier < 0.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (!std::isfinite(c.dry_base) || c.dry_base <= 1.0) {
        return PolicyStatus::InvalidConfig;
    }
    if (c.dry_allowed_length < 1 ||
        c.dry_allowed_length > kMaxDryOrder) {
        return PolicyStatus::InvalidConfig;
    }
    if (c.dry_window < 0 || c.dry_window > kMaxHistory) {
        return PolicyStatus::InvalidConfig;
    }
    const int32_t mode = static_cast<int32_t>(c.draw_mode);
    if (mode != static_cast<int32_t>(DrawMode::GumbelMax) &&
        mode != static_cast<int32_t>(DrawMode::InverseCdf)) {
        return PolicyStatus::InvalidConfig;
    }
    return PolicyStatus::Ok;
}

uint64_t config_digest(const PolicyConfig & c) noexcept {
    uint64_t h = 14695981039346656037ull;
    h = fnv_double(h, c.temperature);
    h = fnv_u64(h, static_cast<uint64_t>(static_cast<uint32_t>(c.top_k)));
    h = fnv_double(h, c.top_p);
    h = fnv_double(h, c.min_p);
    h = fnv_double(h, c.typical_p);
    h = fnv_double(h, c.repetition_penalty);
    h = fnv_double(h, c.frequency_penalty);
    h = fnv_double(h, c.presence_penalty);
    h = fnv_u64(h, static_cast<uint64_t>(
                       static_cast<uint32_t>(c.history_window)));
    h = fnv_double(h, c.dry_multiplier);
    h = fnv_double(h, c.dry_base);
    h = fnv_u64(h, static_cast<uint64_t>(
                       static_cast<uint32_t>(c.dry_allowed_length)));
    h = fnv_u64(h, static_cast<uint64_t>(
                       static_cast<uint32_t>(c.dry_window)));
    h = fnv_u64(h, c.seed);
    h = fnv_mix(h, static_cast<uint8_t>(c.draw_mode));
    h = fnv_mix(h, c.greedy ? 1u : 0u);
    return h;
}

std::string SampleTrace::serialize() const {
    std::string out;
    out.reserve(512 + stages.size() * 96);
    out += "sampling-trace-v1;";
    append_kv_int(out, "version", static_cast<int64_t>(version));
    append_kv_int(out, "status", static_cast<int64_t>(status));
    append_kv_string(out, "reason", reason);
    append_kv_hex(out, "config_digest", config_digest);
    append_kv_hex(out, "seed", seed);
    append_kv_int(out, "draw_mode", draw_mode);
    append_kv_int(out, "n_vocab", n_vocab);
    append_kv_int(out, "token", token);
    append_kv_double(out, "probability", probability);
    append_kv_double(out, "entropy", entropy);
    append_kv_double(out, "uniform", uniform);
    append_kv_int(out, "rng_draws", rng_draws);
    append_kv_int(out, "support_initial", support_initial);
    append_kv_int(out, "support_final", support_final);
    append_kv_string(out, "input_sha256", input_sha256);
    append_kv_string(out, "history_sha256", history_sha256);
    append_kv_string(out, "grammar_mask_sha256", grammar_mask_sha256);
    append_kv_int(out, "n_stages", static_cast<int64_t>(stages.size()));
    for (const StageTrace & stage : stages) {
        append_kv_string(out, "stage", stage.name);
        out += "enabled=";
        out += stage.enabled ? '1' : '0';
        out += ';';
        append_kv_int(out, "before", stage.support_before);
        append_kv_int(out, "after", stage.support_after);
        append_kv_int(out, "aux", stage.aux);
    }
    return out;
}

std::string SampleTrace::sha256() const {
    return sha256_string(serialize());
}

SampleReceipt issue_receipt(const SampleTrace & trace) {
    SampleReceipt receipt;
    receipt.version = trace.version;
    receipt.trace_sha256 = trace.sha256();
    receipt.receipt_sha256 =
        sha256_string(std::string("sampling-receipt-v1;trace=") +
                      receipt.trace_sha256 + ";");
    return receipt;
}

PolicyStatus verify_receipt(const SampleTrace & trace,
                            const SampleReceipt & receipt) {
    if (trace.version != kPolicyVersion ||
        receipt.version != kPolicyVersion ||
        receipt.version != trace.version) {
        return PolicyStatus::TamperDetected;
    }
    if (receipt.trace_sha256 != trace.sha256()) {
        return PolicyStatus::TamperDetected;
    }
    const std::string expected =
        sha256_string(std::string("sampling-receipt-v1;trace=") +
                      receipt.trace_sha256 + ";");
    if (expected != receipt.receipt_sha256) {
        return PolicyStatus::TamperDetected;
    }
    return PolicyStatus::Ok;
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256Ctx ctx;
    ctx.init();
    if (data != nullptr && len > 0) {
        ctx.update(data, len);
    }
    return ctx.final_hex();
}

std::string sha256_hex(const std::string & text) {
    return sha256_string(text);
}

// ---- pipeline ---------------------------------------------------------------

namespace {

struct PipeState {
    SampleResult * out = nullptr;
    PolicyStatus   last_status = PolicyStatus::Ok;
};

PolicyStatus finalize_error(PipeState & st, PolicyStatus status,
                            int32_t support_final) {
    SampleResult & out = *st.out;
    out.status = status;
    out.reason = status_text(status);
    out.token = -1;
    out.probability = 0.0;
    out.entropy = 0.0;
    out.trace.status = status;
    out.trace.reason = out.reason;
    out.trace.token = -1;
    out.trace.probability = 0.0;
    out.trace.entropy = 0.0;
    out.trace.uniform = 0.0;
    out.trace.rng_draws = 0;
    out.trace.support_final = support_final;
    out.receipt = issue_receipt(out.trace);
    st.last_status = status;
    return status;
}

void record_stage(SampleTrace & trace, const char * name, bool enabled,
                  int32_t before, int32_t after, int32_t aux = 0) {
    StageTrace stage;
    stage.name = name;
    stage.enabled = enabled;
    stage.support_before = before;
    stage.support_after = after;
    stage.aux = aux;
    trace.stages.push_back(std::move(stage));
}

int32_t history_start(const HistoryView & history, int32_t window) noexcept {
    if (window <= 0 || window >= history.n_tokens) {
        return 0;
    }
    return history.n_tokens - window;
}

PolicyStatus apply_penalties(const PolicyConfig & config,
                             const HistoryView & history,
                             std::vector<double> & z) {
    const int32_t start = history_start(history, config.history_window);
    std::unordered_map<int32_t, int32_t> counts;
    counts.reserve(static_cast<size_t>(history.n_tokens - start) * 2u + 1u);
    for (int32_t i = start; i < history.n_tokens; ++i) {
        const int32_t tok = history.tokens[i];
        ++counts[tok];
    }

    if (config.repetition_penalty != 1.0) {
        for (const auto & entry : counts) {
            const int32_t tok = entry.first;
            double & v = z[static_cast<size_t>(tok)];
            if (!std::isfinite(v)) {
                continue;
            }
            const double nv = (v > 0.0)
                                  ? (v / config.repetition_penalty)
                                  : (v * config.repetition_penalty);
            if (!std::isfinite(nv)) {
                return PolicyStatus::NumericOverflow;
            }
            v = nv;
        }
    }

    if (config.frequency_penalty > 0.0) {
        for (const auto & entry : counts) {
            const int32_t tok = entry.first;
            double & v = z[static_cast<size_t>(tok)];
            if (!std::isfinite(v)) {
                continue;
            }
            const double delta =
                config.frequency_penalty * static_cast<double>(entry.second);
            if (!std::isfinite(delta)) {
                return PolicyStatus::NumericOverflow;
            }
            const double nv = v - delta;
            if (!std::isfinite(nv)) {
                return PolicyStatus::NumericOverflow;
            }
            v = nv;
        }
    }

    if (config.presence_penalty > 0.0) {
        for (const auto & entry : counts) {
            const int32_t tok = entry.first;
            double & v = z[static_cast<size_t>(tok)];
            if (!std::isfinite(v)) {
                continue;
            }
            const double nv = v - config.presence_penalty;
            if (!std::isfinite(nv)) {
                return PolicyStatus::NumericOverflow;
            }
            v = nv;
        }
    }
    return PolicyStatus::Ok;
}

PolicyStatus apply_dry(const PolicyConfig & config,
                       const HistoryView & history,
                       std::vector<double> & z,
                       int32_t * out_match_len) {
    if (out_match_len != nullptr) {
        *out_match_len = 0;
    }
    if (config.dry_multiplier <= 0.0 || history.n_tokens <= 0) {
        return PolicyStatus::Ok;
    }
    const int32_t scan_window =
        config.dry_window > 0 ? config.dry_window : kMaxDryScan;
    const int32_t start = history_start(history, scan_window);
    const int32_t seg_len = history.n_tokens - start;
    if (seg_len <= config.dry_allowed_length) {
        return PolicyStatus::Ok;
    }
    const int32_t * seg = history.tokens + start;

    int32_t best_len = 0;
    std::vector<int32_t> continuations;
    const int32_t max_len = std::min(seg_len - 1, kMaxDryOrder);
    for (int32_t len = max_len; len >= config.dry_allowed_length; --len) {
        const int32_t suffix_start = seg_len - len;
        continuations.clear();
        for (int32_t p = 0; p < suffix_start; ++p) {
            bool match = true;
            for (int32_t k = 0; k < len; ++k) {
                if (seg[p + k] != seg[suffix_start + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                continuations.push_back(seg[p + len]);
            }
        }
        if (!continuations.empty()) {
            best_len = len;
            break;
        }
    }
    if (best_len == 0) {
        return PolicyStatus::Ok;
    }

    const double factor =
        std::pow(config.dry_base,
                 static_cast<double>(best_len - config.dry_allowed_length));
    const double penalty = config.dry_multiplier * factor;
    if (!std::isfinite(factor) || !std::isfinite(penalty)) {
        return PolicyStatus::NumericOverflow;
    }

    std::sort(continuations.begin(), continuations.end());
    continuations.erase(
        std::unique(continuations.begin(), continuations.end()),
        continuations.end());
    for (int32_t tok : continuations) {
        double & v = z[static_cast<size_t>(tok)];
        if (!std::isfinite(v)) {
            continue;
        }
        const double nv = v - penalty;
        if (!std::isfinite(nv)) {
            return PolicyStatus::NumericOverflow;
        }
        v = nv;
    }
    if (out_match_len != nullptr) {
        *out_match_len = best_len;
    }
    return PolicyStatus::Ok;
}

} // namespace

PolicyStatus sample_logits(const PolicyConfig & config,
                           const float * logits,
                           int32_t n_vocab,
                           const HistoryView & history,
                           const TokenMask * grammar_mask,
                           SampleResult * out_result) {
    SampleResult local;
    SampleResult & out = out_result != nullptr ? *out_result : local;
    out = SampleResult();
    out.trace.version = kPolicyVersion;
    out.trace.config_digest = config_digest(config);
    out.trace.seed = config.seed;
    out.trace.draw_mode = static_cast<int32_t>(config.draw_mode);
    out.trace.n_vocab = n_vocab > 0 ? n_vocab : 0;

    PipeState st;
    st.out = &out;

    const PolicyStatus cfg_status = validate_config(config);
    if (cfg_status != PolicyStatus::Ok) {
        return finalize_error(st, cfg_status, 0);
    }

    if (logits == nullptr || n_vocab <= 0) {
        return finalize_error(st, PolicyStatus::InvalidLogits, 0);
    }
    if (n_vocab > kMaxVocab) {
        return finalize_error(st, PolicyStatus::LimitExceeded, 0);
    }

    out.trace.input_sha256 = digest_logits(logits, n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) {
            return finalize_error(st, PolicyStatus::LogitNaN, 0);
        }
        if (std::isinf(v) && v > 0.0f) {
            return finalize_error(st, PolicyStatus::LogitPosInf, 0);
        }
    }

    if (history.n_tokens < 0) {
        return finalize_error(st, PolicyStatus::HistoryInvalid, 0);
    }
    if (history.n_tokens > kMaxHistory) {
        return finalize_error(st, PolicyStatus::LimitExceeded, 0);
    }
    if (history.n_tokens > 0 && history.tokens == nullptr) {
        return finalize_error(st, PolicyStatus::HistoryInvalid, 0);
    }
    for (int32_t i = 0; i < history.n_tokens; ++i) {
        const int32_t tok = history.tokens[i];
        if (tok < 0 || tok >= n_vocab) {
            return finalize_error(st, PolicyStatus::HistoryInvalid, 0);
        }
    }
    out.trace.history_sha256 = digest_history(history);

    if (grammar_mask != nullptr) {
        if (grammar_mask->size() != static_cast<size_t>(n_vocab)) {
            return finalize_error(st, PolicyStatus::MaskSizeMismatch, 0);
        }
        out.trace.grammar_mask_sha256 = digest_mask(*grammar_mask);
    } else {
        out.trace.grammar_mask_sha256 = "none";
    }

    std::vector<double> z(static_cast<size_t>(n_vocab), kNegInf);
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isinf(v) && v < 0.0f) {
            z[static_cast<size_t>(i)] = kNegInf;
        } else {
            z[static_cast<size_t>(i)] = static_cast<double>(v);
        }
    }

    out.trace.support_initial = count_support(z);
    if (out.trace.support_initial == 0) {
        return finalize_error(st, PolicyStatus::EmptySupport, 0);
    }

    // Grammar mask.
    {
        const int32_t before = count_support(z);
        if (grammar_mask != nullptr) {
            for (int32_t i = 0; i < n_vocab; ++i) {
                double & v = z[static_cast<size_t>(i)];
                if (std::isfinite(v) &&
                    !grammar_mask->get(static_cast<size_t>(i))) {
                    v = kNegInf;
                }
            }
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "grammar_mask", grammar_mask != nullptr,
                     before, after);
        if (after == 0) {
            return finalize_error(st, PolicyStatus::EmptySupport, 0);
        }
    }

    // History penalties.
    {
        int32_t before = count_support(z);
        PolicyStatus s = apply_penalties(config, history, z);
        if (s != PolicyStatus::Ok) {
            record_stage(out.trace, "penalties", true, before,
                         count_support(z));
            return finalize_error(st, s, count_support(z));
        }
        int32_t after = count_support(z);
        record_stage(out.trace, "repetition",
                     config.repetition_penalty != 1.0 &&
                         history.n_tokens > 0,
                     before, after);
        before = after;
        record_stage(out.trace, "frequency",
                     config.frequency_penalty > 0.0 &&
                         history.n_tokens > 0,
                     before, after);
        record_stage(out.trace, "presence",
                     config.presence_penalty > 0.0 &&
                         history.n_tokens > 0,
                     before, after);
        int32_t match_len = 0;
        s = apply_dry(config, history, z, &match_len);
        after = count_support(z);
        record_stage(out.trace, "dry",
                     config.dry_multiplier > 0.0 &&
                         history.n_tokens > 0,
                     before, after, match_len);
        if (s != PolicyStatus::Ok) {
            return finalize_error(st, s, after);
        }
    }

    const bool is_greedy = config.greedy || config.temperature == 0.0;
    if (is_greedy) {
        const int32_t before = count_support(z);
        int32_t best = -1;
        double best_v = kNegInf;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double v = z[static_cast<size_t>(i)];
            if (!std::isfinite(v)) {
                continue;
            }
            if (best < 0 || v > best_v) {
                best = i;
                best_v = v;
            }
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "greedy", true, before, after, best);
        if (best < 0) {
            return finalize_error(st, PolicyStatus::EmptySupport, after);
        }
        out.status = PolicyStatus::Ok;
        out.reason = status_text(PolicyStatus::Ok);
        out.token = best;
        out.probability = 1.0;
        out.entropy = 0.0;
        out.trace.status = PolicyStatus::Ok;
        out.trace.reason = out.reason;
        out.trace.token = best;
        out.trace.probability = 1.0;
        out.trace.entropy = 0.0;
        out.trace.uniform = 0.0;
        out.trace.rng_draws = 0;
        out.trace.support_final = after;
        out.receipt = issue_receipt(out.trace);
        return PolicyStatus::Ok;
    }

    // Temperature scaling (temp > 0 here).
    {
        const int32_t before = count_support(z);
        for (int32_t i = 0; i < n_vocab; ++i) {
            double & v = z[static_cast<size_t>(i)];
            if (!std::isfinite(v)) {
                continue;
            }
            const double nv = v / config.temperature;
            if (!std::isfinite(nv)) {
                return finalize_error(st, PolicyStatus::NumericOverflow,
                                      before);
            }
            v = nv;
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "temperature",
                     config.temperature != 1.0, before, after);
    }

    std::vector<double> probs;
    std::vector<int32_t> order;
    order.reserve(static_cast<size_t>(count_support(z)));

    // Top-k.
    {
        const int32_t before = count_support(z);
        if (config.top_k > 0 && config.top_k < before) {
            order.clear();
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (std::isfinite(z[static_cast<size_t>(i)])) {
                    order.push_back(i);
                }
            }
            std::sort(order.begin(), order.end(),
                      [&z](int32_t a, int32_t b) {
                          const double va = z[static_cast<size_t>(a)];
                          const double vb = z[static_cast<size_t>(b)];
                          if (va != vb) {
                              return va > vb;
                          }
                          return a < b;
                      });
            for (size_t i = static_cast<size_t>(config.top_k);
                 i < order.size(); ++i) {
                z[static_cast<size_t>(order[i])] = kNegInf;
            }
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "top_k", config.top_k > 0, before, after);
    }

    // Top-p (nucleus).
    {
        const int32_t before = count_support(z);
        if (config.top_p < 1.0) {
            double max_prob = 0.0;
            double entropy = 0.0;
            PolicyStatus s = compute_probs(z, probs, &max_prob, &entropy);
            if (s != PolicyStatus::Ok) {
                return finalize_error(st, s, before);
            }
            order.clear();
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (std::isfinite(z[static_cast<size_t>(i)])) {
                    order.push_back(i);
                }
            }
            std::sort(order.begin(), order.end(),
                      [&z](int32_t a, int32_t b) {
                          const double va = z[static_cast<size_t>(a)];
                          const double vb = z[static_cast<size_t>(b)];
                          if (va != vb) {
                              return va > vb;
                          }
                          return a < b;
                      });
            size_t keep = 0;
            double cumulative = 0.0;
            while (keep < order.size()) {
                cumulative += probs[static_cast<size_t>(order[keep])];
                ++keep;
                if (cumulative >= config.top_p) {
                    break;
                }
            }
            if (keep == 0 && !order.empty()) {
                keep = 1;
            }
            for (size_t i = keep; i < order.size(); ++i) {
                z[static_cast<size_t>(order[i])] = kNegInf;
            }
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "top_p", config.top_p < 1.0, before, after);
    }

    // Min-p.
    {
        const int32_t before = count_support(z);
        if (config.min_p > 0.0) {
            double max_prob = 0.0;
            double entropy = 0.0;
            PolicyStatus s = compute_probs(z, probs, &max_prob, &entropy);
            if (s != PolicyStatus::Ok) {
                return finalize_error(st, s, before);
            }
            const double threshold = config.min_p * max_prob;
            if (!std::isfinite(threshold)) {
                return finalize_error(st, PolicyStatus::NumericOverflow,
                                      before);
            }
            for (int32_t i = 0; i < n_vocab; ++i) {
                double & v = z[static_cast<size_t>(i)];
                if (!std::isfinite(v)) {
                    continue;
                }
                if (probs[static_cast<size_t>(i)] < threshold) {
                    v = kNegInf;
                }
            }
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "min_p", config.min_p > 0.0, before, after);
    }

    // Typical sampling.
    {
        const int32_t before = count_support(z);
        if (config.typical_p < 1.0) {
            double max_prob = 0.0;
            double entropy = 0.0;
            PolicyStatus s = compute_probs(z, probs, &max_prob, &entropy);
            if (s != PolicyStatus::Ok) {
                return finalize_error(st, s, before);
            }
            struct TypicalCand {
                int32_t idx;
                double  metric;
            };
            std::vector<TypicalCand> cands;
            cands.reserve(static_cast<size_t>(before));
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (!std::isfinite(z[static_cast<size_t>(i)])) {
                    continue;
                }
                const double p = probs[static_cast<size_t>(i)];
                const double metric =
                    (p > 0.0)
                        ? std::fabs(-std::log(p) - entropy)
                        : std::numeric_limits<double>::infinity();
                if (std::isnan(metric)) {
                    return finalize_error(st, PolicyStatus::NumericOverflow,
                                          before);
                }
                cands.push_back(TypicalCand{i, metric});
            }
            std::sort(cands.begin(), cands.end(),
                      [](const TypicalCand & a, const TypicalCand & b) {
                          if (a.metric < b.metric) {
                              return true;
                          }
                          if (b.metric < a.metric) {
                              return false;
                          }
                          return a.idx < b.idx;
                      });
            size_t keep = 0;
            double cumulative = 0.0;
            while (keep < cands.size()) {
                cumulative +=
                    probs[static_cast<size_t>(cands[keep].idx)];
                ++keep;
                if (cumulative >= config.typical_p) {
                    break;
                }
            }
            if (keep == 0 && !cands.empty()) {
                keep = 1;
            }
            for (size_t i = keep; i < cands.size(); ++i) {
                z[static_cast<size_t>(cands[i].idx)] = kNegInf;
            }
        }
        const int32_t after = count_support(z);
        record_stage(out.trace, "typical", config.typical_p < 1.0, before,
                     after);
    }

    const int32_t final_support = count_support(z);
    if (final_support == 0) {
        return finalize_error(st, PolicyStatus::EmptySupport, 0);
    }

    double final_max_prob = 0.0;
    double final_entropy = 0.0;
    PolicyStatus ps =
        compute_probs(z, probs, &final_max_prob, &final_entropy);
    if (ps != PolicyStatus::Ok) {
        return finalize_error(st, ps, final_support);
    }

    SplitMix64 rng(config.seed);
    int32_t chosen = -1;
    double chosen_prob = 0.0;
    double chosen_uniform = 0.0;
    int32_t draws = 0;

    if (config.draw_mode == DrawMode::GumbelMax) {
        double best_score = kNegInf;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double v = z[static_cast<size_t>(i)];
            if (!std::isfinite(v)) {
                continue;
            }
            const double u = rng.uniform_open();
            ++draws;
            const double g = -std::log(-std::log(u));
            const double score = v + g;
            if (!std::isfinite(g) || !std::isfinite(score)) {
                return finalize_error(st, PolicyStatus::NumericOverflow,
                                      final_support);
            }
            if (chosen < 0 || score > best_score) {
                chosen = i;
                best_score = score;
                chosen_uniform = u;
            }
        }
    } else {
        const double u = rng.uniform_open();
        draws = 1;
        double cumulative = 0.0;
        int32_t last_positive = -1;
        for (int32_t i = 0; i < n_vocab; ++i) {
            if (std::isfinite(z[static_cast<size_t>(i)]) &&
                probs[static_cast<size_t>(i)] > 0.0) {
                last_positive = i;
            }
        }
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double p = probs[static_cast<size_t>(i)];
            if (!std::isfinite(z[static_cast<size_t>(i)]) || !(p > 0.0)) {
                continue;
            }
            cumulative += p;
            if (u < cumulative || i == last_positive) {
                chosen = i;
                chosen_uniform = u;
                break;
            }
        }
    }

    if (chosen < 0 || chosen >= n_vocab) {
        return finalize_error(st, PolicyStatus::NumericOverflow,
                              final_support);
    }
    chosen_prob = probs[static_cast<size_t>(chosen)];
    if (!std::isfinite(chosen_prob) || !std::isfinite(final_entropy)) {
        return finalize_error(st, PolicyStatus::NumericOverflow,
                              final_support);
    }

    out.status = PolicyStatus::Ok;
    out.reason = status_text(PolicyStatus::Ok);
    out.token = chosen;
    out.probability = chosen_prob;
    out.entropy = final_entropy;
    out.trace.status = PolicyStatus::Ok;
    out.trace.reason = out.reason;
    out.trace.token = chosen;
    out.trace.probability = chosen_prob;
    out.trace.entropy = final_entropy;
    out.trace.uniform = chosen_uniform;
    out.trace.rng_draws = draws;
    out.trace.support_final = final_support;
    out.receipt = issue_receipt(out.trace);
    return PolicyStatus::Ok;
}

SamplingPolicy::SamplingPolicy() {
    (void)configure(PolicyConfig());
}

SamplingPolicy::SamplingPolicy(const PolicyConfig & config) {
    (void)configure(config);
}

PolicyStatus SamplingPolicy::configure(const PolicyConfig & config) noexcept {
    config_ = config;
    digest_ = config_digest(config);
    const PolicyStatus status = validate_config(config);
    valid_ = status == PolicyStatus::Ok;
    return status;
}

PolicyStatus SamplingPolicy::sample(const float * logits,
                                    int32_t n_vocab,
                                    const HistoryView & history,
                                    const TokenMask * grammar_mask,
                                    SampleResult * out_result) const {
    return sample_logits(config_, logits, n_vocab, history, grammar_mask,
                         out_result);
}

} // namespace sampling_policy
} // namespace cyber_llama
