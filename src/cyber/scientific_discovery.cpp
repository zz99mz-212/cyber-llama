// cyber-llama deterministic scientific / invariant discovery engine (R137).
// Clean-room C++17 prototype: classical CPU only, no quantum or physical claim.
// See include/cyber_llama/scientific_discovery.hpp for the contract.

#include "cyber_llama/scientific_discovery.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace scientific_discovery {

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (self-contained; standard FIPS 180-4 construction)
// -----------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

class Sha256 {
public:
    Sha256() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        total_ += len;
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - buf_len_, len);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::string hex_digest() {
        const uint64_t bits = total_ * 8u;
        const uint8_t pad = 0x80u;
        update(&pad, 1);
        const uint8_t zero = 0u;
        while (buf_len_ != 56u) {
            update(&zero, 1);
        }
        uint8_t len_bytes[8];
        for (uint32_t i = 0; i < 8u; ++i) {
            len_bytes[i] = static_cast<uint8_t>((bits >> (56u - 8u * i)) & 0xffu);
        }
        update(len_bytes, 8);
        static const char * kHex = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t w : h_) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(w >> shift) & 0xfu]);
            }
        }
        return out;
    }

private:
    void compress(const uint8_t * p) {
        uint32_t w[64];
        for (uint32_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(p[4u * i]) << 24u) |
                   (static_cast<uint32_t>(p[4u * i + 1u]) << 16u) |
                   (static_cast<uint32_t>(p[4u * i + 2u]) << 8u) |
                   static_cast<uint32_t>(p[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7) ^ rotr32(w[i - 15u], 18) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17) ^ rotr32(w[i - 2u], 19) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (uint32_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + kSha256K[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8];
    uint64_t total_ = 0;
    uint8_t  buf_[64] = {};
    size_t   buf_len_ = 0;
};

// -----------------------------------------------------------------------------
// Exact integer helpers
// -----------------------------------------------------------------------------

constexpr uint64_t kPowCap = 1000000000000000000ULL; // 1e18 e-value saturation

bool fits_i64(__int128 x) {
    return x >= static_cast<__int128>(std::numeric_limits<int64_t>::min()) &&
           x <= static_cast<__int128>(std::numeric_limits<int64_t>::max());
}

uint64_t pow_saturated(uint64_t base, uint32_t exp, uint64_t cap) {
    if (base <= 1u) {
        return 1u;
    }
    unsigned __int128 acc = 1u;
    for (uint32_t i = 0; i < exp; ++i) {
        acc *= base;
        if (acc >= cap) {
            return cap;
        }
    }
    return static_cast<uint64_t>(acc);
}

// p * 1e6 as an integer, given the saturated e-value.
uint32_t p_ppm_from_e(uint64_t e_value) {
    if (e_value >= 1000000u) {
        return 0u;
    }
    if (e_value == 0u) {
        return 1000000u;
    }
    return static_cast<uint32_t>(1000000u / e_value);
}

uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

// Deterministic 64-bit seed from a hex digest prefix (never std::hash, whose
// result is implementation-defined).
uint64_t hex_prefix_u64(std::string_view hex) {
    uint64_t out = 0;
    for (size_t i = 0; i < hex.size() && i < 16u; ++i) {
        const char c = hex[i];
        uint64_t digit = 0;
        if (c >= '0' && c <= '9') {
            digit = static_cast<uint64_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            digit = static_cast<uint64_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            digit = static_cast<uint64_t>(c - 'A' + 10);
        }
        out = (out << 4u) | digit;
    }
    return out;
}

// -----------------------------------------------------------------------------
// Observation sequence
// -----------------------------------------------------------------------------

struct Seq {
    std::vector<int64_t>     value;
    std::vector<std::string> symbol;

    uint32_t size() const { return static_cast<uint32_t>(value.size()); }

    bool has_symbols() const {
        for (const auto & s : symbol) {
            if (!s.empty()) {
                return true;
            }
        }
        return false;
    }
};

struct Candidate {
    HypothesisKind      kind;
    std::vector<int64_t> params;
    uint32_t            free_parameters;
    uint32_t            start;
};

std::string params_text(const std::vector<int64_t> & params) {
    std::string out = "[";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i != 0) {
            out += ',';
        }
        out += std::to_string(params[i]);
    }
    out += ']';
    return out;
}

// Exact expected value for value-producing families at index i (i >= start).
bool expected_at(const Candidate & c, const Seq & s, uint32_t i, int64_t & out) {
    const int64_t * p = c.params.data();
    switch (c.kind) {
        case HypothesisKind::Constant:
            out = p[0];
            return true;
        case HypothesisKind::Arithmetic: {
            const __int128 x = static_cast<__int128>(p[0]) +
                               static_cast<__int128>(p[1]) * static_cast<__int128>(i);
            if (!fits_i64(x)) {
                return false;
            }
            out = static_cast<int64_t>(x);
            return true;
        }
        case HypothesisKind::Geometric: {
            __int128 x = p[0];
            for (uint32_t k = 0; k < i; ++k) {
                x *= p[1];
                if (!fits_i64(x)) {
                    return false;
                }
            }
            out = static_cast<int64_t>(x);
            return true;
        }
        case HypothesisKind::Polynomial2: {
            const __int128 ii = static_cast<__int128>(i);
            const __int128 x = static_cast<__int128>(p[0]) +
                               static_cast<__int128>(p[1]) * ii +
                               static_cast<__int128>(p[2]) * (ii * (ii - 1) / 2);
            if (!fits_i64(x)) {
                return false;
            }
            out = static_cast<int64_t>(x);
            return true;
        }
        case HypothesisKind::Periodic: {
            const uint32_t period = static_cast<uint32_t>(p[0]);
            if (i < period) {
                return false;
            }
            out = s.value[i - period];
            return true;
        }
        case HypothesisKind::Parity:
            return false; // parity constrains only the residue class
        case HypothesisKind::LinearRecurrence: {
            if (i < 2u) {
                return false;
            }
            const __int128 x = static_cast<__int128>(p[0]) * static_cast<__int128>(s.value[i - 1u]) +
                               static_cast<__int128>(p[1]) * static_cast<__int128>(s.value[i - 2u]);
            if (!fits_i64(x)) {
                return false;
            }
            out = static_cast<int64_t>(x);
            return true;
        }
    }
    return false;
}

bool matches_at(const Candidate & c, const Seq & s, uint32_t i, int64_t & expected) {
    switch (c.kind) {
        case HypothesisKind::Parity: {
            const uint32_t q = static_cast<uint32_t>(c.params[0]);
            expected = s.value[i - q];
            const uint64_t a = static_cast<uint64_t>(s.value[i]) & 1u;
            const uint64_t b = static_cast<uint64_t>(s.value[i - q]) & 1u;
            return a == b;
        }
        case HypothesisKind::Periodic: {
            const uint32_t period = static_cast<uint32_t>(c.params[0]);
            expected = s.value[i - period];
            if (s.value[i] != s.value[i - period]) {
                return false;
            }
            if (s.has_symbols() && s.symbol[i] != s.symbol[i - period]) {
                return false;
            }
            return true;
        }
        case HypothesisKind::Constant: {
            expected = c.params[0];
            if (s.value[i] != c.params[0]) {
                return false;
            }
            if (s.has_symbols() && s.symbol[i] != s.symbol[0]) {
                return false;
            }
            return true;
        }
        default:
            if (!expected_at(c, s, i, expected)) {
                return false;
            }
            return expected == s.value[i];
    }
}

struct Evaluation {
    bool     train_fit = false;
    bool     witnessed = false;
    Witness  witness;
    uint32_t support = 0;
};

Evaluation evaluate(const Candidate & c, const Seq & s, uint32_t train) {
    Evaluation ev;
    for (uint32_t i = c.start; i < s.size(); ++i) {
        int64_t expected = 0;
        if (!matches_at(c, s, i, expected)) {
            ev.witnessed = true;
            ev.witness.index = i;
            ev.witness.expected = expected;
            ev.witness.actual = s.value[i];
            break;
        }
        ++ev.support;
    }
    ev.train_fit = !ev.witnessed || ev.witness.index >= train;
    return ev;
}

// Deterministic candidate enumeration. Order is part of the contract.
void generate_candidates(const Seq & s, uint32_t train, const Config & cfg,
                         std::vector<Candidate> & out) {
    const uint32_t n = s.size();
    out.push_back(Candidate{HypothesisKind::Constant, {s.value[0]}, 1u, 1u});

    if (train >= 2u) {
        const __int128 d = static_cast<__int128>(s.value[1]) - s.value[0];
        if (fits_i64(d)) {
            out.push_back(Candidate{HypothesisKind::Arithmetic,
                                    {s.value[0], static_cast<int64_t>(d)}, 2u, 1u});
        }
        if (s.value[0] != 0 && s.value[1] % s.value[0] == 0) {
            out.push_back(Candidate{HypothesisKind::Geometric,
                                    {s.value[0], s.value[1] / s.value[0]}, 2u, 1u});
        }
    }

    if (train >= 3u) {
        const __int128 d1 = static_cast<__int128>(s.value[1]) - s.value[0];
        const __int128 d2 = static_cast<__int128>(s.value[2]) -
                            2 * static_cast<__int128>(s.value[1]) + s.value[0];
        if (fits_i64(d1) && fits_i64(d2)) {
            out.push_back(Candidate{HypothesisKind::Polynomial2,
                                    {s.value[0], static_cast<int64_t>(d1),
                                     static_cast<int64_t>(d2)}, 3u, 3u});
        }
    }

    const uint32_t max_p = std::min<uint32_t>(cfg.max_period, std::min<uint32_t>(train - 1u, n - 1u));
    for (uint32_t p = 1; p <= max_p; ++p) {
        out.push_back(Candidate{HypothesisKind::Periodic, {static_cast<int64_t>(p)},
                                p, p});
    }
    const uint32_t max_q = std::min<uint32_t>(2u, std::min<uint32_t>(train - 1u, n - 1u));
    for (uint32_t q = 1; q <= max_q; ++q) {
        out.push_back(Candidate{HypothesisKind::Parity, {static_cast<int64_t>(q)},
                                q, q});
    }

    if (cfg.max_order >= 2u && train >= 4u) {
        const __int128 v0 = s.value[0], v1 = s.value[1], v2 = s.value[2], v3 = s.value[3];
        const __int128 det = v1 * v1 - v0 * v2;
        if (det != 0) {
            const __int128 np = v2 * v1 - v0 * v3;
            const __int128 nq = v1 * v3 - v2 * v2;
            if (np % det == 0 && nq % det == 0) {
                const __int128 pp = np / det;
                const __int128 qq = nq / det;
                if (fits_i64(pp) && fits_i64(qq)) {
                    out.push_back(Candidate{HypothesisKind::LinearRecurrence,
                                            {static_cast<int64_t>(pp), static_cast<int64_t>(qq)},
                                            4u, 2u});
                }
            }
        }
    }
}

std::string describe(const Candidate & c) {
    const std::vector<int64_t> & p = c.params;
    switch (c.kind) {
        case HypothesisKind::Constant:
            return "constant: a_n = " + std::to_string(p[0]);
        case HypothesisKind::Arithmetic:
            return "arithmetic: a_n = " + std::to_string(p[0]) + " + " +
                   std::to_string(p[1]) + "n";
        case HypothesisKind::Geometric:
            return "geometric: a_n = " + std::to_string(p[0]) + " * " +
                   std::to_string(p[1]) + "^n";
        case HypothesisKind::Polynomial2:
            return "polynomial2: a_n = " + std::to_string(p[0]) + " + " +
                   std::to_string(p[1]) + "n + " + std::to_string(p[2]) + "n(n-1)/2";
        case HypothesisKind::Periodic:
            return "periodic: a_n = a_{n-" + std::to_string(p[0]) + "}";
        case HypothesisKind::Parity:
            return "parity: a_n == a_{n-" + std::to_string(p[0]) + "} (mod 2)";
        case HypothesisKind::LinearRecurrence:
            return "linear_recurrence: a_n = " + std::to_string(p[0]) +
                   "*a_{n-1} + " + std::to_string(p[1]) + "*a_{n-2}";
    }
    return "unknown";
}

// Width of the null value space: numeric range width, or the symbol alphabet
// size when symbolic labels carry more spread. Clamped to the e-value cap.
uint64_t value_width(const Seq & s) {
    uint64_t width = 1;
    if (!s.value.empty()) {
        const int64_t lo = *std::min_element(s.value.begin(), s.value.end());
        const int64_t hi = *std::max_element(s.value.begin(), s.value.end());
        const __int128 span = static_cast<__int128>(hi) - static_cast<__int128>(lo) + 1;
        width = span > static_cast<__int128>(kPowCap) ? kPowCap : static_cast<uint64_t>(span);
    }
    std::vector<std::string> seen;
    for (const auto & sym : s.symbol) {
        if (!sym.empty() &&
            std::find(seen.begin(), seen.end(), sym) == seen.end()) {
            seen.push_back(sym);
        }
    }
    width = std::max<uint64_t>(width, static_cast<uint64_t>(seen.size()));
    return std::max<uint64_t>(width, 1u);
}

// Extrapolate three steps beyond the observed domain (for deduplication).
bool extrapolate(const Hypothesis & h, const Seq & s, uint32_t step, int64_t & out) {
    const uint32_t n = s.size();
    const uint32_t idx = n + step - 1u;
    const std::vector<int64_t> & p = h.params;
    switch (h.kind) {
        case HypothesisKind::Constant:
            out = p[0];
            return true;
        case HypothesisKind::Arithmetic: {
            const __int128 x = static_cast<__int128>(p[0]) +
                               static_cast<__int128>(p[1]) * static_cast<__int128>(idx);
            if (!fits_i64(x)) return false;
            out = static_cast<int64_t>(x);
            return true;
        }
        case HypothesisKind::Geometric: {
            __int128 x = p[0];
            for (uint32_t k = 0; k < idx; ++k) {
                x *= p[1];
                if (!fits_i64(x)) return false;
            }
            out = static_cast<int64_t>(x);
            return true;
        }
        case HypothesisKind::Polynomial2: {
            const __int128 ii = static_cast<__int128>(idx);
            const __int128 x = static_cast<__int128>(p[0]) +
                               static_cast<__int128>(p[1]) * ii +
                               static_cast<__int128>(p[2]) * (ii * (ii - 1) / 2);
            if (!fits_i64(x)) return false;
            out = static_cast<int64_t>(x);
            return true;
        }
        case HypothesisKind::Periodic: {
            const uint32_t period = static_cast<uint32_t>(p[0]);
            if (period == 0 || idx % period >= n) return false;
            out = s.value[idx % period];
            return true;
        }
        case HypothesisKind::Parity:
            return false;
        case HypothesisKind::LinearRecurrence: {
            if (n < 2u) return false;
            int64_t prev2 = s.value[n - 2u];
            int64_t prev1 = s.value[n - 1u];
            for (uint32_t k = 0; k < step; ++k) {
                const __int128 x = static_cast<__int128>(p[0]) * prev1 +
                                   static_cast<__int128>(p[1]) * prev2;
                if (!fits_i64(x)) return false;
                prev2 = prev1;
                prev1 = static_cast<int64_t>(x);
            }
            out = prev1;
            return true;
        }
    }
    return false;
}

std::string signature(const Hypothesis & h, const Seq & s) {
    if (h.kind == HypothesisKind::Parity) {
        return "parity:q=" + std::to_string(h.params[0]);
    }
    std::string sig = "f";
    for (uint32_t step = 1; step <= 3u; ++step) {
        int64_t x = 0;
        if (!extrapolate(h, s, step, x)) {
            return sig + ":overflow:" + params_text(h.params);
        }
        sig += ':';
        sig += std::to_string(x);
    }
    return sig;
}

bool hypothesis_order(const Hypothesis & a, const Hypothesis & b) {
    const uint32_t ra = simplicity_rank(a.kind);
    const uint32_t rb = simplicity_rank(b.kind);
    if (ra != rb) return ra < rb;
    if (a.params != b.params) return a.params < b.params;
    return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
}

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char raw : text) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    static const char * kHex = "0123456789abcdef";
                    out += "\\u00";
                    out += kHex[(ch >> 4u) & 0xfu];
                    out += kHex[ch & 0xfu];
                } else {
                    out += raw;
                }
        }
    }
    return out;
}

std::string alpha_ppm_text(double alpha) {
    const long long ppm = static_cast<long long>(alpha * 1e6 + 0.5);
    return std::to_string(ppm < 0 ? 0 : ppm);
}

std::string config_text(const Config & c) {
    return "cyber-llama/scientific-discovery/config/v1|min_train=" +
           std::to_string(c.min_train) + "|holdout=" + std::to_string(c.holdout) +
           "|max_period=" + std::to_string(c.max_period) +
           "|max_order=" + std::to_string(c.max_order) +
           "|max_nodes=" + std::to_string(c.max_nodes) +
           "|alpha_ppm=" + alpha_ppm_text(c.alpha) +
           "|seed=" + std::to_string(c.seed) +
           "|matched_control=" + (c.matched_control ? "1" : "0") +
           "|control_replicates=" + std::to_string(c.control_replicates);
}

Control run_matched_control(const Seq & s, uint32_t train, const Config & cfg,
                            uint64_t data_hash) {
    Control ctl;
    ctl.enabled = true;
    ctl.replicates = cfg.control_replicates;
    std::vector<uint32_t> idx(s.size());
    for (uint32_t i = 0; i < s.size(); ++i) {
        idx[i] = i;
    }
    for (uint32_t r = 0; r < cfg.control_replicates; ++r) {
        uint64_t state = cfg.seed ^ data_hash ^ (0x9E3779B97F4A7C15ULL * (r + 1u));
        for (uint32_t i = s.size(); i > 1u; --i) {
            const uint32_t j = static_cast<uint32_t>(splitmix64(state) % i);
            std::swap(idx[i - 1u], idx[j]);
        }
        Seq shuffled;
        shuffled.value.reserve(s.size());
        shuffled.symbol.reserve(s.size());
        for (uint32_t i = 0; i < s.size(); ++i) {
            shuffled.value.push_back(s.value[idx[i]]);
            shuffled.symbol.push_back(s.symbol[idx[i]]);
        }
        std::vector<Candidate> candidates;
        generate_candidates(shuffled, train, cfg, candidates);
        bool seen[kHypothesisKindCount] = {};
        uint32_t nodes = 0;
        for (const Candidate & c : candidates) {
            if (nodes >= cfg.max_nodes) {
                break;
            }
            ++nodes;
            const Evaluation ev = evaluate(c, shuffled, train);
            if (!ev.witnessed) {
                const size_t k = static_cast<size_t>(c.kind);
                if (!seen[k]) {
                    seen[k] = true;
                    ctl.per_kind[k] += 1u;
                    ctl.false_discoveries += 1u;
                }
            }
        }
    }
    ctl.clean = ctl.false_discoveries == 0;
    return ctl;
}

std::string hypothesis_json(const Hypothesis & h) {
    std::string j = "{\"kind\":\"";
    j += hypothesis_kind_name(h.kind);
    j += "\",\"params\":";
    j += params_text(h.params);
    j += ",\"support\":" + std::to_string(h.support);
    j += ",\"free_parameters\":" + std::to_string(h.free_parameters);
    j += ",\"constraints\":" + std::to_string(h.constraints);
    j += ",\"status\":\"";
    j += evidence_status_name(h.status);
    j += "\",\"e_value\":" + std::to_string(h.e_value);
    j += ",\"p_ppm\":" + std::to_string(h.p_ppm);
    j += ",\"witnesses\":[";
    for (size_t i = 0; i < h.witnesses.size(); ++i) {
        if (i != 0) j += ',';
        j += "{\"index\":" + std::to_string(h.witnesses[i].index);
        j += ",\"expected\":" + std::to_string(h.witnesses[i].expected);
        j += ",\"actual\":" + std::to_string(h.witnesses[i].actual);
        j += '}';
    }
    j += "],\"description\":\"";
    j += json_escape(h.description);
    j += "\"}";
    return j;
}

std::string canonical_json(const Result & r, const Config & c) {
    std::string j = "{\"schema\":\"cyber-llama/scientific-discovery/v1\"";
    j += ",\"producer\":\"";
    j += kProducerId;
    j += "\",\"execution_class\":\"";
    j += execution_class();
    j += "\",\"status\":\"";
    j += json_escape(discovery_status_reason(r.status));
    j += "\",\"seed\":" + std::to_string(r.seed);
    j += ",\"preregistered\":";
    j += r.preregistered ? "true" : "false";
    j += ",\"preregistration_hash\":\"" + r.preregistration_hash + "\"";
    j += ",\"data_sha256\":\"" + r.data_sha256 + "\"";
    j += ",\"config_sha256\":\"" + r.config_sha256 + "\"";
    j += ",\"alpha_ppm\":" + alpha_ppm_text(c.alpha);
    j += ",\"observations\":" + std::to_string(r.observations);
    j += ",\"train\":" + std::to_string(r.train_size);
    j += ",\"holdout\":" + std::to_string(r.holdout_size);
    j += ",\"nodes_evaluated\":" + std::to_string(r.nodes_evaluated);
    j += ",\"node_budget\":" + std::to_string(r.node_budget);
    j += ",\"best\":" + std::to_string(r.best);

    j += ",\"certificate\":{\"scope\":\"";
    j += json_escape(r.certificate.scope);
    j += "\",\"holds_on_domain\":";
    j += r.certificate.holds_on_domain ? "true" : "false";
    j += ",\"unbounded_claim\":";
    j += r.certificate.unbounded_claim ? "true" : "false";
    j += ",\"validated_indices\":[";
    for (size_t i = 0; i < r.certificate.validated_indices.size(); ++i) {
        if (i != 0) j += ',';
        j += std::to_string(r.certificate.validated_indices[i]);
    }
    j += "],\"refuted_indices\":[";
    for (size_t i = 0; i < r.certificate.refuted_indices.size(); ++i) {
        if (i != 0) j += ',';
        j += std::to_string(r.certificate.refuted_indices[i]);
    }
    j += "],\"claim\":\"";
    j += json_escape(r.certificate.claim);
    j += "\"}";

    j += ",\"control\":{\"enabled\":";
    j += r.control.enabled ? "true" : "false";
    j += ",\"replicates\":" + std::to_string(r.control.replicates);
    j += ",\"false_discoveries\":" + std::to_string(r.control.false_discoveries);
    j += ",\"clean\":";
    j += r.control.clean ? "true" : "false";
    j += ",\"per_kind\":{";
    for (uint32_t k = 0; k < kHypothesisKindCount; ++k) {
        if (k != 0) j += ',';
        j += '"';
        j += hypothesis_kind_name(static_cast<HypothesisKind>(k));
        j += "\":" + std::to_string(r.control.per_kind[k]);
    }
    j += "}}";

    j += ",\"hypotheses\":[";
    for (size_t i = 0; i < r.hypotheses.size(); ++i) {
        if (i != 0) j += ',';
        j += hypothesis_json(r.hypotheses[i]);
    }
    j += "],\"notes\":[";
    for (size_t i = 0; i < r.notes.size(); ++i) {
        if (i != 0) j += ',';
        j += '"';
        j += json_escape(r.notes[i]);
        j += '"';
    }
    j += "]}";
    return j;
}

void finalize(Result & r, const Config & c) {
    r.receipt.canonical_json = canonical_json(r, c);
    r.receipt.sha256 = sha256_hex(r.receipt.canonical_json);
}

} // namespace

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) {
    Sha256 hasher;
    hasher.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return hasher.hex_digest();
}

const char * execution_class() {
    return "classical-cpu-deterministic";
}

const char * discovery_status_reason(DiscoveryStatus status) {
    switch (status) {
        case DiscoveryStatus::Ok:               return "OK";
        case DiscoveryStatus::InvalidArgument:  return "ERROR:invalid-argument";
        case DiscoveryStatus::InsufficientData: return "NODATA:insufficient-data";
        case DiscoveryStatus::Ambiguous:        return "NODATA:ambiguous";
        case DiscoveryStatus::Tampered:         return "NODATA:tampered";
        case DiscoveryStatus::BudgetExhausted:  return "NODATA:budget-exhausted";
        case DiscoveryStatus::NoInvariant:      return "NODATA:no-invariant";
        case DiscoveryStatus::Refuted:          return "RED:all-candidates-refuted";
    }
    return "ERROR:unknown-status";
}

const char * hypothesis_kind_name(HypothesisKind kind) {
    switch (kind) {
        case HypothesisKind::Constant:         return "constant";
        case HypothesisKind::Arithmetic:       return "arithmetic";
        case HypothesisKind::Geometric:        return "geometric";
        case HypothesisKind::Polynomial2:      return "polynomial2";
        case HypothesisKind::Periodic:         return "periodic";
        case HypothesisKind::Parity:           return "parity";
        case HypothesisKind::LinearRecurrence: return "linear_recurrence";
    }
    return "unknown";
}

uint32_t simplicity_rank(HypothesisKind kind) {
    switch (kind) {
        case HypothesisKind::Constant:         return 0u;
        case HypothesisKind::Arithmetic:       return 1u;
        case HypothesisKind::Geometric:        return 1u;
        case HypothesisKind::Periodic:         return 2u;
        case HypothesisKind::Polynomial2:      return 2u;
        case HypothesisKind::LinearRecurrence: return 3u;
        case HypothesisKind::Parity:           return 4u;
    }
    return 4u;
}

const char * evidence_status_name(EvidenceStatus status) {
    switch (status) {
        case EvidenceStatus::Model:            return "MODEL";
        case EvidenceStatus::ProvenRestricted: return "PROVEN_RESTRICTED";
        case EvidenceStatus::RejectedFdr:      return "REJECTED_FDR";
        case EvidenceStatus::Refuted:          return "REFUTED";
    }
    return "UNKNOWN";
}

bool verify_receipt(const Receipt & receipt) {
    if (receipt.sha256.empty() || receipt.canonical_json.empty()) {
        return false;
    }
    return sha256_hex(receipt.canonical_json) == receipt.sha256;
}

Result discover(const std::vector<Observation> & observations, const Config & config) {
    Result r;
    r.seed = config.seed;
    r.node_budget = config.max_nodes;
    r.observations = static_cast<uint32_t>(observations.size());
    r.preregistered = !config.preregistration.empty();

    Seq s;
    s.value.reserve(observations.size());
    s.symbol.reserve(observations.size());
    std::string data_text = "cyber-llama/scientific-discovery/data/v1\n";
    for (const Observation & o : observations) {
        s.value.push_back(o.value);
        s.symbol.push_back(o.symbol);
        data_text += std::to_string(o.value);
        data_text += ':';
        data_text += o.symbol;
        data_text += '\n';
    }

    r.data_sha256 = sha256_hex(data_text);
    r.config_sha256 = sha256_hex(config_text(config));
    r.preregistration_hash = sha256_hex(
        "cyber-llama/scientific-discovery/prereg/v1|seed=" + std::to_string(config.seed) +
        "|config=" + r.config_sha256 + "|data=" + r.data_sha256 +
        "|prereg=" + config.preregistration);

    const bool config_ok =
        observations.size() <= kMaxObservations &&
        config.min_train >= 2u && config.min_train <= kMaxObservations &&
        config.holdout <= kMaxObservations &&
        config.max_period >= 1u && config.max_period <= kMaxPeriod &&
        config.max_order >= 1u && config.max_order <= 2u &&
        config.max_nodes >= 1u && config.max_nodes <= kMaxNodes &&
        config.control_replicates <= kMaxControlReplicates &&
        config.alpha >= 1e-6 && config.alpha <= 0.5 &&
        !observations.empty();

    if (!config_ok) {
        r.status = DiscoveryStatus::InvalidArgument;
        r.notes.push_back("invalid-argument");
        finalize(r, config);
        return r;
    }

    if (!config.expected_data_sha256.empty() &&
        config.expected_data_sha256 != r.data_sha256) {
        r.status = DiscoveryStatus::Tampered;
        r.notes.push_back("tamper:expected-data-sha256-mismatch");
        finalize(r, config);
        return r;
    }

    const uint32_t n = s.size();
    if (n < config.min_train + config.holdout) {
        r.status = DiscoveryStatus::InsufficientData;
        r.notes.push_back("insufficient-observations");
        finalize(r, config);
        return r;
    }

    const uint32_t train = n - config.holdout;
    r.train_size = train;
    r.holdout_size = config.holdout;

    std::vector<Candidate> candidates;
    generate_candidates(s, train, config, candidates);

    std::vector<Hypothesis> found;
    bool budget_exhausted = false;
    uint32_t nodes = 0;
    for (const Candidate & c : candidates) {
        if (nodes >= config.max_nodes) {
            budget_exhausted = true;
            break;
        }
        ++nodes;
        const Evaluation ev = evaluate(c, s, train);
        if (!ev.train_fit) {
            continue;
        }
        Hypothesis h;
        h.kind = c.kind;
        h.params = c.params;
        h.support = ev.support;
        h.free_parameters = c.free_parameters;
        h.description = describe(c);
        if (ev.witnessed) {
            h.status = EvidenceStatus::Refuted;
            h.witnesses.push_back(ev.witness);
        } else if (config.holdout == 0u) {
            h.status = EvidenceStatus::Model;
        } else {
            h.status = EvidenceStatus::ProvenRestricted; // pending guard
        }
        found.push_back(h);
    }
    r.nodes_evaluated = nodes;

    if (!budget_exhausted && config.matched_control && config.holdout > 0u &&
        config.control_replicates > 0u) {
        r.control = run_matched_control(s, train, config, hex_prefix_u64(r.data_sha256));
    }

    std::sort(found.begin(), found.end(), hypothesis_order);

    std::vector<Hypothesis> kept;
    std::vector<std::string> signatures;
    for (const Hypothesis & h : found) {
        const std::string sig =
            (h.status == EvidenceStatus::Refuted ? "R:" : "A:") + signature(h, s);
        if (std::find(signatures.begin(), signatures.end(), sig) != signatures.end()) {
            continue;
        }
        signatures.push_back(sig);
        kept.push_back(h);
    }

    const uint64_t width = value_width(s);
    const uint64_t reject_threshold =
        static_cast<uint64_t>(std::ceil(static_cast<double>(kept.size()) / config.alpha));
    for (Hypothesis & h : kept) {
        if (h.status == EvidenceStatus::Refuted) {
            continue;
        }
        h.constraints = h.support > h.free_parameters
                            ? h.support - h.free_parameters
                            : 0u;
        h.e_value = pow_saturated(width, h.constraints, kPowCap);
        h.p_ppm = p_ppm_from_e(h.e_value);
        if (h.status == EvidenceStatus::ProvenRestricted) {
            const bool significant = h.constraints > 0u &&
                                     h.e_value >= reject_threshold;
            const bool control_clean =
                !r.control.enabled ||
                r.control.per_kind[static_cast<size_t>(h.kind)] == 0u;
            if (!significant || !control_clean) {
                h.status = EvidenceStatus::RejectedFdr;
            }
        }
    }

    r.hypotheses = std::move(kept);

    for (size_t i = 0; i < r.hypotheses.size(); ++i) {
        if (r.hypotheses[i].status == EvidenceStatus::ProvenRestricted) {
            r.best = static_cast<int32_t>(i);
            break;
        }
    }
    if (r.best < 0) {
        const EvidenceStatus fallback[] = {EvidenceStatus::Model,
                                           EvidenceStatus::RejectedFdr,
                                           EvidenceStatus::Refuted};
        for (const EvidenceStatus want : fallback) {
            for (size_t i = 0; i < r.hypotheses.size(); ++i) {
                if (r.hypotheses[i].status == want) {
                    r.best = static_cast<int32_t>(i);
                    break;
                }
            }
            if (r.best >= 0) {
                break;
            }
        }
    }

    bool any_refuted = false;
    bool any_rejected = false;
    bool any_accepted = false;
    for (const Hypothesis & h : r.hypotheses) {
        if (h.status == EvidenceStatus::Refuted) {
            any_refuted = true;
        } else if (h.status == EvidenceStatus::RejectedFdr) {
            any_rejected = true;
        } else if (h.status == EvidenceStatus::ProvenRestricted ||
                   h.status == EvidenceStatus::Model) {
            any_accepted = true;
        }
    }
    uint32_t fitting_kinds = 0;
    {
        bool kind_seen[kHypothesisKindCount] = {};
        for (const Hypothesis & h : r.hypotheses) {
            const size_t k = static_cast<size_t>(h.kind);
            if (!kind_seen[k]) {
                kind_seen[k] = true;
                ++fitting_kinds;
            }
        }
    }

    if (budget_exhausted) {
        r.status = DiscoveryStatus::BudgetExhausted;
    } else if (config.holdout == 0u && fitting_kinds >= 2u) {
        r.status = DiscoveryStatus::Ambiguous;
    } else if (any_accepted) {
        r.status = DiscoveryStatus::Ok;
    } else if (any_rejected) {
        r.status = DiscoveryStatus::NoInvariant;
    } else if (any_refuted) {
        r.status = DiscoveryStatus::Refuted;
    } else {
        r.status = DiscoveryStatus::NoInvariant;
    }

    // Finite-domain certificate for the best hypothesis.
    if (r.best >= 0) {
        const Hypothesis & h = r.hypotheses[static_cast<size_t>(r.best)];
        if (h.status == EvidenceStatus::ProvenRestricted) {
            r.certificate.validated_indices.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                r.certificate.validated_indices[i] = i;
            }
            r.certificate.holds_on_domain = true;
            r.certificate.claim = "PROVEN_RESTRICTED:finite-observed-domain[n=" +
                std::to_string(n) + ";family=" + hypothesis_kind_name(h.kind) +
                ";params=" + params_text(h.params) + ";unbounded-claim=false]";
        } else if (h.status == EvidenceStatus::Model) {
            r.certificate.validated_indices.resize(train);
            for (uint32_t i = 0; i < train; ++i) {
                r.certificate.validated_indices[i] = i;
            }
            r.certificate.holds_on_domain = true;
            r.certificate.claim = "MODEL:training-domain-only[train=" +
                std::to_string(train) + ";family=" + hypothesis_kind_name(h.kind) +
                ";params=" + params_text(h.params) + ";unbounded-claim=false]";
        } else if (h.status == EvidenceStatus::RejectedFdr) {
            r.certificate.validated_indices.resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                r.certificate.validated_indices[i] = i;
            }
            r.certificate.holds_on_domain = true;
            r.certificate.claim = "REJECTED_FDR:finite-observed-domain[n=" +
                std::to_string(n) + ";family=" + hypothesis_kind_name(h.kind) +
                ";params=" + params_text(h.params) + ";guard=multiplicity-or-matched-control]";
        } else {
            for (const Witness & w : h.witnesses) {
                r.certificate.refuted_indices.push_back(w.index);
            }
            r.certificate.holds_on_domain = false;
            r.certificate.claim = "REFUTED:held-out-witness[" +
                std::to_string(r.certificate.refuted_indices.empty()
                                   ? 0u
                                   : r.certificate.refuted_indices[0]) +
                ";family=" + hypothesis_kind_name(h.kind) +
                ";params=" + params_text(h.params) + "]";
        }
    } else {
        r.certificate.holds_on_domain = false;
        r.certificate.claim = discovery_status_reason(r.status);
    }

    r.notes.push_back("classical-cpu-only");
    r.notes.push_back("no-quantum-claim");
    r.notes.push_back("no-physical-spacetime-claim");
    r.notes.push_back("finite-domain-certificates-only");
    r.notes.push_back(r.preregistered ? "preregistered" : "unregistered");
    if (config.holdout == 0u) {
        r.notes.push_back("held-out-absent");
        r.notes.push_back("matched-control-skipped:held-out-absent");
    }
    if (budget_exhausted) {
        r.notes.push_back("budget-exhausted");
        r.notes.push_back("matched-control-skipped:budget-exhausted");
    }
    if (r.status == DiscoveryStatus::Ambiguous) {
        r.notes.push_back("multiple-families-fit-without-holdout");
    }
    if (r.control.enabled && !r.control.clean) {
        r.notes.push_back("matched-control-false-discovery");
    }
    if (any_rejected) {
        r.notes.push_back("multiplicity-guard-rejected");
    }

    finalize(r, config);
    return r;
}

} // namespace scientific_discovery
} // namespace cyber_llama
