#include "cyber_llama/working_memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace working_memory {

namespace {

constexpr double kTiny = 1e-12;

StatusInfo ok_status() {
    return StatusInfo{Status::Ok, ""};
}

StatusInfo fail(Status status, const char * reason) {
    return StatusInfo{status, std::string(reason)};
}

StatusInfo fail(Status status, const std::string & reason) {
    return StatusInfo{status, reason};
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
    }

    void update(const void * data, std::size_t len) noexcept {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_len_ += static_cast<uint64_t>(len);
        while (len > 0) {
            const std::size_t take = std::min(len, sizeof(buffer_) - buffer_len_);
            if (take > 0) {
                std::memcpy(buffer_ + buffer_len_, p, take);
                buffer_len_ += take;
                p += take;
                len -= take;
            }
            if (buffer_len_ == sizeof(buffer_)) {
                transform(buffer_);
                buffer_len_ = 0;
            }
        }
    }

    void finish(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_len_ * 8u;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0x00u;
        while (buffer_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = state_[i];
            out[4 * i + 0] = static_cast<uint8_t>((v >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((v >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((v >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(v & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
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
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t total_len_ = 0;
    uint8_t  buffer_[64];
    std::size_t buffer_len_ = 0;
};

std::string sha256_raw(std::string_view data) {
    Sha256 h;
    h.update(data.data(), data.size());
    uint8_t out[32];
    h.finish(out);
    return std::string(reinterpret_cast<const char *>(out), sizeof(out));
}

std::string to_hex(const uint8_t * data, std::size_t len) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (std::size_t i = 0; i < len; ++i) {
        out[2 * i] = digits[(data[i] >> 4) & 0x0fu];
        out[2 * i + 1] = digits[data[i] & 0x0fu];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Canonical little-endian encoding helpers
// ---------------------------------------------------------------------------

void put_u8(std::string & out, uint8_t v) {
    out.push_back(static_cast<char>(v));
}

void put_u32(std::string & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xffu));
    }
}

void put_u64(std::string & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xffu));
    }
}

void put_f32(std::string & out, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32(out, bits);
}

void put_f64(std::string & out, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u64(out, bits);
}

void put_string(std::string & out, const std::string & s) {
    put_u32(out, static_cast<uint32_t>(s.size()));
    out.append(s);
}

struct Reader {
    const char * data = nullptr;
    std::size_t size = 0;
    std::size_t pos = 0;
    bool ok = true;

    bool need(std::size_t n) noexcept {
        if (!ok || n > size - pos) {
            ok = false;
            return false;
        }
        return true;
    }

    uint8_t u8() noexcept {
        if (!need(1)) {
            return 0;
        }
        return static_cast<uint8_t>(data[pos++]);
    }

    uint32_t u32() noexcept {
        if (!need(4)) {
            return 0;
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<uint32_t>(static_cast<uint8_t>(data[pos++])) << (8 * i);
        }
        return v;
    }

    uint64_t u64() noexcept {
        if (!need(8)) {
            return 0;
        }
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(static_cast<uint8_t>(data[pos++])) << (8 * i);
        }
        return v;
    }

    float f32() noexcept {
        const uint32_t bits = u32();
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    double f64() noexcept {
        const uint64_t bits = u64();
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    std::string str(std::size_t max_len) {
        const uint32_t n = u32();
        if (!ok || n > max_len) {
            ok = false;
            return {};
        }
        if (!need(n)) {
            return {};
        }
        std::string s(data + pos, n);
        pos += n;
        return s;
    }
};

void write_config_fields(std::string & out, const Config & c) {
    put_u32(out, c.dim);
    put_u32(out, c.max_slots);
    put_u64(out, c.max_bytes);
    put_u32(out, c.sketch_rank);
    put_u32(out, c.max_summary_bytes);
    put_u32(out, c.max_key_bytes);
    put_u32(out, c.max_provenance_bytes);
    put_u32(out, c.max_parents);
    put_u32(out, c.max_pinned);
    put_u32(out, c.max_spill_pointers);
    put_f64(out, c.keyframe_salience);
    put_f64(out, c.merge_similarity);
    put_f64(out, c.age_decay);
    put_u64(out, c.projection_seed);
    put_u8(out, c.enable_consolidation ? 1u : 0u);
    put_u8(out, c.enable_keyframes ? 1u : 0u);
}

Config read_config_fields(Reader & r) {
    Config c;
    c.dim = r.u32();
    c.max_slots = r.u32();
    c.max_bytes = r.u64();
    c.sketch_rank = r.u32();
    c.max_summary_bytes = r.u32();
    c.max_key_bytes = r.u32();
    c.max_provenance_bytes = r.u32();
    c.max_parents = r.u32();
    c.max_pinned = r.u32();
    c.max_spill_pointers = r.u32();
    c.keyframe_salience = r.f64();
    c.merge_similarity = r.f64();
    c.age_decay = r.f64();
    c.projection_seed = r.u64();
    c.enable_consolidation = r.u8() != 0;
    c.enable_keyframes = r.u8() != 0;
    return c;
}

void put_spill(std::string & out, const SpillPointer & sp) {
    put_u64(out, sp.generation);
    put_u64(out, sp.source_id);
    put_u64(out, sp.stream_tick);
    put_u64(out, sp.byte_offset);
    put_u64(out, sp.exact_bytes);
    put_u64(out, sp.content_fingerprint);
}

SpillPointer read_spill(Reader & r) {
    SpillPointer sp;
    sp.generation = r.u64();
    sp.source_id = r.u64();
    sp.stream_tick = r.u64();
    sp.byte_offset = r.u64();
    sp.exact_bytes = r.u64();
    sp.content_fingerprint = r.u64();
    return sp;
}

void write_slot_fields(std::string & out, const Slot & s) {
    put_u64(out, s.id);
    put_u64(out, s.created_tick);
    put_u64(out, s.last_touch_tick);
    put_u64(out, s.generation);
    put_u64(out, s.access_count);
    put_u64(out, s.merge_count);
    put_f64(out, s.salience);
    put_f64(out, s.source_weight);
    put_f64(out, s.recon_sq_error);
    put_f64(out, s.cumulative_loss_sq_error);
    put_f64(out, s.relative_recon_error);
    put_u8(out, s.pinned ? 1u : 0u);
    put_u8(out, s.evidence ? 1u : 0u);
    put_u8(out, s.keyframe ? 1u : 0u);
    put_u8(out, static_cast<uint8_t>(s.encoding));
    put_u32(out, s.rank);
    put_f32(out, s.scale);
    put_string(out, s.key);
    put_string(out, s.summary);
    put_string(out, s.provenance);
    put_u32(out, static_cast<uint32_t>(s.codes.size()));
    for (int8_t c : s.codes) {
        out.push_back(static_cast<char>(static_cast<uint8_t>(c)));
    }
    put_u32(out, static_cast<uint32_t>(s.anchor.size()));
    for (float v : s.anchor) {
        put_f32(out, v);
    }
    put_u32(out, static_cast<uint32_t>(s.parents.size()));
    for (uint64_t p : s.parents) {
        put_u64(out, p);
    }
    put_spill(out, s.spill);
}

bool read_slot_fields(Reader & r, const Config & cfg, Slot & s) {
    s.id = r.u64();
    s.created_tick = r.u64();
    s.last_touch_tick = r.u64();
    s.generation = r.u64();
    s.access_count = r.u64();
    s.merge_count = r.u64();
    s.salience = r.f64();
    s.source_weight = r.f64();
    s.recon_sq_error = r.f64();
    s.cumulative_loss_sq_error = r.f64();
    s.relative_recon_error = r.f64();
    s.pinned = r.u8() != 0;
    s.evidence = r.u8() != 0;
    s.keyframe = r.u8() != 0;
    s.encoding = static_cast<Encoding>(r.u8());
    s.rank = r.u32();
    s.scale = r.f32();
    s.key = r.str(cfg.max_key_bytes);
    s.summary = r.str(cfg.max_summary_bytes);
    s.provenance = r.str(cfg.max_provenance_bytes);
    const uint32_t n_codes = r.u32();
    if (!r.ok || n_codes > cfg.dim) {
        r.ok = false;
        return false;
    }
    s.codes.resize(n_codes);
    for (uint32_t i = 0; i < n_codes; ++i) {
        s.codes[i] = static_cast<int8_t>(r.u8());
    }
    const uint32_t n_anchor = r.u32();
    if (!r.ok || n_anchor > cfg.dim) {
        r.ok = false;
        return false;
    }
    s.anchor.resize(n_anchor);
    for (uint32_t i = 0; i < n_anchor; ++i) {
        s.anchor[i] = r.f32();
    }
    const uint32_t n_parents = r.u32();
    if (!r.ok || n_parents > cfg.max_parents) {
        r.ok = false;
        return false;
    }
    s.parents.resize(n_parents);
    for (uint32_t i = 0; i < n_parents; ++i) {
        s.parents[i] = r.u64();
    }
    s.spill = read_spill(r);
    return r.ok;
}

// ---------------------------------------------------------------------------
// Low-rank projection, quantization, encoding/decoding
// ---------------------------------------------------------------------------

uint32_t gcd_u32(uint32_t a, uint32_t b) noexcept {
    while (b != 0) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// Deterministic orthonormal low-rank projection: seeded permutation of DCT-II
// basis rows with per-row sign flips. Rows are exactly orthonormal, so
// P * P^T = I and P^T P is idempotent on the sketch subspace (consolidated
// state does not drift when re-encoded).
struct ProjectionPlan {
    uint32_t dim = 0;
    uint32_t rank = 0;
    std::vector<uint32_t> freq;
    std::vector<double> sign;
    std::vector<double> row_norm;
};

ProjectionPlan make_projection_plan(const Config & cfg, uint32_t rank) {
    ProjectionPlan plan;
    plan.dim = cfg.dim;
    plan.rank = rank;
    plan.freq.resize(rank);
    plan.sign.resize(rank);
    plan.row_norm.resize(rank);
    const uint64_t h = splitmix64(cfg.projection_seed ^
                                  (static_cast<uint64_t>(cfg.dim) << 32) ^
                                  static_cast<uint64_t>(rank));
    const uint32_t offset = static_cast<uint32_t>(h % cfg.dim);
    uint32_t stride = static_cast<uint32_t>((h >> 32) % cfg.dim);
    if (stride == 0) {
        stride = 1;
    }
    while (gcd_u32(stride, cfg.dim) != 1u) {
        ++stride;
        if (stride >= cfg.dim) {
            stride = 1;
        }
    }
    for (uint32_t row = 0; row < rank; ++row) {
        plan.freq[row] = (offset + row * stride) % cfg.dim;
        const uint64_t sh = splitmix64(cfg.projection_seed ^
                                       (static_cast<uint64_t>(row) + 1u) *
                                           0x9e3779b97f4a7c15ULL);
        plan.sign[row] = (sh & 1ULL) ? 1.0 : -1.0;
        plan.row_norm[row] =
            (plan.freq[row] == 0u)
                ? std::sqrt(1.0 / static_cast<double>(cfg.dim))
                : std::sqrt(2.0 / static_cast<double>(cfg.dim));
    }
    return plan;
}

double projection_basis(const ProjectionPlan & plan, uint32_t row, uint32_t col) {
    constexpr double kPi = 3.14159265358979323846;
    const double f = static_cast<double>(plan.freq[row]);
    const double c = (plan.freq[row] == 0u)
                         ? 1.0
                         : std::cos(kPi * f *
                                    (static_cast<double>(col) + 0.5) /
                                    static_cast<double>(plan.dim));
    return plan.sign[row] * plan.row_norm[row] * c;
}

int8_t quantize_symmetric(double value, double scale) {
    if (scale <= 0.0) {
        return 0;
    }
    double q = value / scale;
    long qi = std::lround(q);
    if (qi > 127) {
        qi = 127;
    } else if (qi < -127) {
        qi = -127;
    }
    return static_cast<int8_t>(qi);
}

struct EncodedInternal {
    Encoding encoding = Encoding::LowRank;
    uint32_t rank = 0;
    float scale = 1.0f;
    std::vector<int8_t> codes;
    std::vector<float> anchor;
    double recon_sq_error = 0.0;
    double relative_recon_error = 0.0;
};

EncodedInternal encode_latent(const Config & cfg, const std::vector<float> & x,
                              Encoding encoding, uint32_t rank) {
    EncodedInternal e;
    e.encoding = encoding;
    std::vector<float> recon(x.size(), 0.0f);

    if (encoding == Encoding::AnchorFloat) {
        e.rank = 0;
        e.scale = 1.0f;
        e.anchor = x;
        recon = x;
    } else if (encoding == Encoding::KeyframeInt8) {
        e.rank = 0;
        double maxabs = 0.0;
        for (float v : x) {
            maxabs = std::max(maxabs, std::fabs(static_cast<double>(v)));
        }
        const double scale_raw = maxabs > 0.0 ? maxabs / 127.0 : 0.0;
        e.scale = static_cast<float>(scale_raw);
        const double scale = static_cast<double>(e.scale);
        e.codes.resize(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) {
            const int8_t q = quantize_symmetric(static_cast<double>(x[i]), scale);
            e.codes[i] = q;
            recon[i] = static_cast<float>(static_cast<double>(q) * scale);
        }
    } else {
        const uint32_t r = std::max<uint32_t>(1u, std::min<uint32_t>(rank, cfg.dim));
        e.rank = r;
        const ProjectionPlan plan = make_projection_plan(cfg, r);
        std::vector<double> y(r, 0.0);
        double maxabs = 0.0;
        for (uint32_t row = 0; row < r; ++row) {
            double sum = 0.0;
            for (uint32_t col = 0; col < cfg.dim; ++col) {
                sum += projection_basis(plan, row, col) *
                       static_cast<double>(x[col]);
            }
            y[row] = sum;
            maxabs = std::max(maxabs, std::fabs(sum));
        }
        const double scale_raw = maxabs > 0.0 ? maxabs / 127.0 : 0.0;
        e.scale = static_cast<float>(scale_raw);
        const double scale = static_cast<double>(e.scale);
        e.codes.resize(r);
        std::vector<double> yq(r, 0.0);
        for (uint32_t row = 0; row < r; ++row) {
            const int8_t q = quantize_symmetric(y[row], scale);
            e.codes[row] = q;
            yq[row] = static_cast<double>(q) * scale;
        }
        for (uint32_t col = 0; col < cfg.dim; ++col) {
            double sum = 0.0;
            for (uint32_t row = 0; row < r; ++row) {
                sum += projection_basis(plan, row, col) * yq[row];
            }
            recon[col] = static_cast<float>(sum);
        }
    }

    double err = 0.0;
    double norm_sq = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double d = static_cast<double>(x[i]) - static_cast<double>(recon[i]);
        err += d * d;
        norm_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    if (!std::isfinite(err) || err < 0.0) {
        err = 0.0;
    }
    e.recon_sq_error = err;
    if (norm_sq > 0.0 && std::isfinite(norm_sq)) {
        const double rel = std::sqrt(err / norm_sq);
        e.relative_recon_error = std::isfinite(rel) ? rel : 0.0;
    } else {
        e.relative_recon_error = err > 0.0 ? 1.0 : 0.0;
    }
    return e;
}

void apply_encoding(Slot & slot, const Config & cfg, const std::vector<float> & x,
                    Encoding encoding) {
    const uint32_t rank = encoding == Encoding::LowRank ? cfg.sketch_rank : 0u;
    const EncodedInternal enc = encode_latent(cfg, x, encoding, rank);
    slot.encoding = enc.encoding;
    slot.rank = enc.rank;
    slot.scale = enc.scale;
    slot.codes = enc.codes;
    slot.anchor = enc.anchor;
    slot.keyframe = encoding == Encoding::KeyframeInt8;
    slot.recon_sq_error = enc.recon_sq_error;
    slot.relative_recon_error = enc.relative_recon_error;
}

bool is_protected(const Slot & s) noexcept {
    return s.pinned || s.evidence;
}

double slot_priority(const Slot & s, uint64_t now_tick, const Config & cfg) {
    const uint64_t age = now_tick > s.created_tick ? now_tick - s.created_tick : 0;
    const uint64_t idle = now_tick > s.last_touch_tick ? now_tick - s.last_touch_tick : 0;
    const double eff = s.salience * std::exp(-cfg.age_decay * static_cast<double>(age));
    const double recency = 1.0 / (1.0 + 0.02 * static_cast<double>(idle));
    const double attention =
        1.0 + 0.05 * static_cast<double>(std::min<uint64_t>(s.access_count, 20u));
    return 0.82 * eff * attention + 0.18 * recency;
}

void append_spill_ring(std::vector<SpillPointer> & log, const SpillPointer & ptr,
                       uint32_t max_count) {
    if (max_count == 0) {
        return;
    }
    if (log.size() >= max_count) {
        log.erase(log.begin());
    }
    log.push_back(ptr);
}

Slot merge_slot_pair(const Slot & a, const Slot & b, const Config & cfg) {
    const std::vector<float> xa = decode_slot(a, cfg);
    const std::vector<float> xb = decode_slot(b, cfg);
    const double wa = std::max(a.source_weight, 0.01);
    const double wb = std::max(b.source_weight, 0.01);
    const double wsum = wa + wb;

    std::vector<float> x_new(cfg.dim, 0.0f);
    for (uint32_t i = 0; i < cfg.dim; ++i) {
        x_new[i] = static_cast<float>(
            (wa * static_cast<double>(xa[i]) + wb * static_cast<double>(xb[i])) / wsum);
    }

    Slot m;
    m.id = a.id;
    m.created_tick = std::min(a.created_tick, b.created_tick);
    m.last_touch_tick = std::max(a.last_touch_tick, b.last_touch_tick);
    m.generation = std::max(a.generation, b.generation) + 1u;
    m.access_count = a.access_count + b.access_count;
    m.merge_count = a.merge_count + b.merge_count;
    m.salience = std::min(1.0, std::max(a.salience, b.salience) + 0.01);
    m.source_weight = wsum;
    m.pinned = false;
    m.evidence = false;
    const bool keep_keyframe =
        a.keyframe || b.keyframe ||
        (cfg.enable_keyframes && m.salience >= cfg.keyframe_salience);
    const Encoding enc = keep_keyframe ? Encoding::KeyframeInt8 : Encoding::LowRank;

    const bool a_dominant = a.salience > b.salience ||
                            (a.salience == b.salience && a.id <= b.id);
    const Slot & dominant = a_dominant ? a : b;
    m.key = dominant.key;
    m.provenance = dominant.provenance;
    if (a.summary.empty()) {
        m.summary = b.summary;
    } else if (b.summary.empty() || a.summary == b.summary) {
        m.summary = a.summary;
    } else {
        std::string combined = a.summary + " | " + b.summary;
        if (combined.size() > cfg.max_summary_bytes) {
            combined.resize(cfg.max_summary_bytes);
        }
        m.summary = std::move(combined);
    }

    m.parents = a.parents;
    m.parents.push_back(b.id);
    for (uint64_t p : b.parents) {
        m.parents.push_back(p);
    }
    if (m.parents.size() > cfg.max_parents) {
        m.parents.erase(m.parents.begin(),
                        m.parents.begin() +
                            static_cast<std::ptrdiff_t>(m.parents.size() - cfg.max_parents));
    }

    const SpillPointer & chosen_spill =
        (b.spill.stream_tick > a.spill.stream_tick ||
         (b.spill.stream_tick == a.spill.stream_tick &&
          b.spill.source_id > a.spill.source_id))
            ? b.spill
            : a.spill;
    m.spill = chosen_spill;
    m.spill.generation = m.generation;

    apply_encoding(m, cfg, x_new, enc);
    const double disp_a = vec_sq_error(xa, x_new);
    const double disp_b = vec_sq_error(xb, x_new);
    const double merge_disp = (wa * disp_a + wb * disp_b) / wsum;
    m.cumulative_loss_sq_error = a.cumulative_loss_sq_error +
                                 b.cumulative_loss_sq_error + merge_disp +
                                 m.recon_sq_error;
    seal_slot(m);
    return m;
}

int find_similar_slot(const std::vector<Slot> & slots, const Slot & candidate,
                      const Config & cfg, double threshold, int skip_idx,
                      double * out_cos) {
    const std::vector<float> xc = decode_slot(candidate, cfg);
    int best = -1;
    double best_cos = -2.0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (static_cast<int>(i) == skip_idx || is_protected(slots[i])) {
            continue;
        }
        const std::vector<float> xs = decode_slot(slots[i], cfg);
        const double c = vec_cosine(xs, xc);
        if (c >= threshold &&
            (best < 0 || c > best_cos ||
             (c == best_cos && slots[i].id < slots[static_cast<std::size_t>(best)].id))) {
            best = static_cast<int>(i);
            best_cos = c;
        }
    }
    if (out_cos != nullptr) {
        *out_cos = best >= 0 ? best_cos : 0.0;
    }
    return best;
}

uint64_t collection_bytes(const std::vector<Slot> & slots,
                          const std::vector<SpillPointer> & log) noexcept {
    uint64_t total = static_cast<uint64_t>(log.size()) * kSpillPointerBytes;
    for (const Slot & s : slots) {
        total += slot_bytes(s);
    }
    return total;
}

uint64_t count_protected(const std::vector<Slot> & slots) noexcept {
    uint64_t n = 0;
    for (const Slot & s : slots) {
        if (is_protected(s)) {
            ++n;
        }
    }
    return n;
}

std::string query_receipt(const Query & q, const std::string & state_receipt,
                          const std::vector<Retrieved> & hits) {
    std::string out = "CYLWM-QRY1";
    put_u32(out, static_cast<uint32_t>(q.latent.size()));
    for (float v : q.latent) {
        put_f32(out, v);
    }
    put_u32(out, q.top_k);
    put_u64(out, q.now_tick);
    put_f64(out, q.min_similarity);
    put_u8(out, q.pinned_only ? 1u : 0u);
    put_u8(out, q.include_protected ? 1u : 0u);
    put_string(out, state_receipt);
    put_u32(out, static_cast<uint32_t>(hits.size()));
    for (const Retrieved & h : hits) {
        put_u64(out, h.id);
        put_f64(out, h.score);
        put_f64(out, h.similarity);
        put_f64(out, h.effective_salience);
        put_u32(out, static_cast<uint32_t>(h.reconstruction.size()));
        for (float v : h.reconstruction) {
            put_f32(out, v);
        }
    }
    return sha256_hex(out);
}

std::string reconstruct_receipt(const std::string & state_receipt, uint64_t id,
                                const std::vector<float> & latent,
                                const ReconstructResult & result) {
    std::string out = "CYLWM-REC1";
    put_string(out, state_receipt);
    put_u64(out, id);
    put_f64(out, result.recon_sq_error);
    put_f64(out, result.relative_recon_error);
    put_u8(out, static_cast<uint8_t>(result.encoding));
    put_u32(out, static_cast<uint32_t>(latent.size()));
    for (float v : latent) {
        put_f32(out, v);
    }
    return sha256_hex(out);
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / hashing / vector helpers
// -----------------------------------------------------------------------------

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::NoData: return "nodata";
        case Status::Missing: return "missing";
        case Status::Invalid: return "invalid";
        case Status::NonFinite: return "nonfinite";
        case Status::ShapeMismatch: return "shape-mismatch";
        case Status::BudgetExceeded: return "budget-exceeded";
        case Status::Tampered: return "tampered";
    }
    return "unknown";
}

std::string typed_status(Status status, const std::string & reason) {
    if (status == Status::Ok) {
        return "OK";
    }
    const std::string detail = reason.empty() ? status_name(status) : reason;
    if (status == Status::NoData || status == Status::Missing) {
        return "NODATA:" + detail;
    }
    if (status == Status::Tampered) {
        return "RED:tamper" + (reason.empty() ? std::string() : ":" + detail);
    }
    return "RED:" + detail;
}

std::string StatusInfo::typed() const {
    return typed_status(status, reason);
}

std::string sha256_hex(std::string_view data) {
    const std::string raw = sha256_raw(data);
    return to_hex(reinterpret_cast<const uint8_t *>(raw.data()), raw.size());
}

double vec_norm_sq(const std::vector<float> & v) noexcept {
    double sum = 0.0;
    for (float x : v) {
        sum += static_cast<double>(x) * static_cast<double>(x);
    }
    return sum;
}

double vec_dot(const std::vector<float> & a, const std::vector<float> & b) noexcept {
    if (a.size() != b.size()) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

double vec_cosine(const std::vector<float> & a, const std::vector<float> & b) noexcept {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    const double na = vec_norm_sq(a);
    const double nb = vec_norm_sq(b);
    if (!(na > 0.0) || !(nb > 0.0)) {
        return 0.0;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        return 0.0;
    }
    double c = vec_dot(a, b) / denom;
    if (!std::isfinite(c)) {
        return 0.0;
    }
    if (c > 1.0) {
        c = 1.0;
    } else if (c < -1.0) {
        c = -1.0;
    }
    return c;
}

bool vec_all_finite(const std::vector<float> & v) noexcept {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

double vec_sq_error(const std::vector<float> & a, const std::vector<float> & b) noexcept {
    if (a.size() != b.size()) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

uint64_t vector_fingerprint(const std::vector<float> & v) noexcept {
    std::string canonical;
    canonical.reserve(4 + v.size() * 4);
    put_u32(canonical, static_cast<uint32_t>(v.size()));
    for (float x : v) {
        put_f32(canonical, x);
    }
    const std::string raw = sha256_raw(canonical);
    uint64_t fp = 0;
    for (int i = 0; i < 8; ++i) {
        fp |= static_cast<uint64_t>(static_cast<uint8_t>(raw[static_cast<std::size_t>(i)]))
              << (8 * i);
    }
    return fp;
}

// -----------------------------------------------------------------------------
// Config validation and canonical config
// -----------------------------------------------------------------------------

StatusInfo validate_config(const Config & c) {
    if (c.dim == 0 || c.dim > 4096) {
        return fail(Status::Invalid, "config-dim");
    }
    if (c.max_slots == 0 || c.max_slots > 4096) {
        return fail(Status::Invalid, "config-max-slots");
    }
    if (c.max_bytes == 0) {
        return fail(Status::Invalid, "config-max-bytes");
    }
    if (c.sketch_rank == 0 || c.sketch_rank > c.dim) {
        return fail(Status::Invalid, "config-sketch-rank");
    }
    if (c.max_summary_bytes > 4096) {
        return fail(Status::Invalid, "config-max-summary-bytes");
    }
    if (c.max_key_bytes == 0 || c.max_key_bytes > 4096) {
        return fail(Status::Invalid, "config-max-key-bytes");
    }
    if (c.max_provenance_bytes > 4096) {
        return fail(Status::Invalid, "config-max-provenance-bytes");
    }
    if (c.max_parents > 64) {
        return fail(Status::Invalid, "config-max-parents");
    }
    if (c.max_pinned > c.max_slots) {
        return fail(Status::Invalid, "config-max-pinned");
    }
    if (c.max_spill_pointers == 0 || c.max_spill_pointers > 1024) {
        return fail(Status::Invalid, "config-max-spill-pointers");
    }
    if (!std::isfinite(c.keyframe_salience) || c.keyframe_salience < 0.0 ||
        c.keyframe_salience > 1.0) {
        return fail(Status::Invalid, "config-keyframe-salience");
    }
    if (!std::isfinite(c.merge_similarity) || c.merge_similarity < 0.0 ||
        c.merge_similarity > 1.0) {
        return fail(Status::Invalid, "config-merge-similarity");
    }
    if (!std::isfinite(c.age_decay) || c.age_decay < 0.0 || c.age_decay > 1.0) {
        return fail(Status::Invalid, "config-age-decay");
    }
    return ok_status();
}

std::string canonical_config_bytes(const Config & c) {
    std::string out = "CYLWM-CFG1";
    write_config_fields(out, c);
    return out;
}

// -----------------------------------------------------------------------------
// Slots, encodings and receipts
// -----------------------------------------------------------------------------

const char * encoding_name(Encoding encoding) noexcept {
    switch (encoding) {
        case Encoding::LowRank: return "low-rank";
        case Encoding::KeyframeInt8: return "keyframe-int8";
        case Encoding::AnchorFloat: return "anchor-float";
    }
    return "unknown";
}

uint64_t slot_bytes(const Slot & s) noexcept {
    return kSlotBaseBytes + kContentHashBytes +
           static_cast<uint64_t>(s.key.size()) +
           static_cast<uint64_t>(s.summary.size()) +
           static_cast<uint64_t>(s.provenance.size()) +
           static_cast<uint64_t>(s.parents.size()) * 8u +
           static_cast<uint64_t>(s.codes.size()) +
           static_cast<uint64_t>(s.anchor.size()) * 4u;
}

uint64_t exact_record_bytes(const std::vector<float> & latent,
                            const std::string & key,
                            const std::string & summary,
                            const std::string & provenance) noexcept {
    return kSlotBaseBytes + kContentHashBytes +
           static_cast<uint64_t>(key.size()) +
           static_cast<uint64_t>(summary.size()) +
           static_cast<uint64_t>(provenance.size()) +
           static_cast<uint64_t>(latent.size()) * 4u;
}

std::string canonical_slot_bytes(const Slot & slot) {
    std::string out;
    out.reserve(256 + slot.codes.size() + slot.anchor.size() * 4 +
                slot.parents.size() * 8 + slot.key.size() + slot.summary.size());
    write_slot_fields(out, slot);
    return out;
}

std::string slot_receipt(const Slot & slot) {
    return sha256_hex(canonical_slot_bytes(slot));
}

void seal_slot(Slot & slot) {
    slot.content_hash = slot_receipt(slot);
}

StatusInfo verify_slot(const Slot & s, const Config & c) {
    const StatusInfo cs = validate_config(c);
    if (!cs.ok()) {
        return cs;
    }
    if (s.content_hash != slot_receipt(s)) {
        return fail(Status::Tampered, "slot-hash");
    }
    if (s.id == 0) {
        return fail(Status::Invalid, "slot-id");
    }
    if (s.key.empty() || s.key.size() > c.max_key_bytes) {
        return fail(Status::Invalid, "slot-key");
    }
    if (s.summary.size() > c.max_summary_bytes) {
        return fail(Status::Invalid, "slot-summary");
    }
    if (s.provenance.size() > c.max_provenance_bytes) {
        return fail(Status::Invalid, "slot-provenance");
    }
    if (!std::isfinite(s.salience) || s.salience < 0.0 || s.salience > 1.0) {
        return fail(Status::NonFinite, "slot-salience");
    }
    if (!std::isfinite(s.source_weight) || s.source_weight <= 0.0) {
        return fail(Status::NonFinite, "slot-weight");
    }
    if (!std::isfinite(s.recon_sq_error) || s.recon_sq_error < 0.0 ||
        !std::isfinite(s.cumulative_loss_sq_error) ||
        s.cumulative_loss_sq_error < 0.0 ||
        !std::isfinite(s.relative_recon_error) || s.relative_recon_error < 0.0) {
        return fail(Status::NonFinite, "slot-error-account");
    }
    if (s.cumulative_loss_sq_error + 1e-9 < s.recon_sq_error) {
        return fail(Status::Invalid, "slot-error-account");
    }
    if (!std::isfinite(s.scale) || s.scale < 0.0f) {
        return fail(Status::NonFinite, "slot-scale");
    }
    if (s.parents.size() > c.max_parents) {
        return fail(Status::Invalid, "slot-parents");
    }
    if (!s.spill.valid() || s.spill.exact_bytes != static_cast<uint64_t>(c.dim) * 4u ||
        s.spill.generation > s.generation) {
        return fail(Status::Invalid, "slot-spill");
    }
    if (s.access_count == 0 || s.merge_count == 0) {
        return fail(Status::Invalid, "slot-counters");
    }

    const uint8_t enc = static_cast<uint8_t>(s.encoding);
    if (enc > static_cast<uint8_t>(Encoding::AnchorFloat)) {
        return fail(Status::Invalid, "slot-encoding");
    }
    if ((s.pinned || s.evidence) &&
        (s.encoding != Encoding::AnchorFloat || s.keyframe)) {
        return fail(Status::Invalid, "slot-protected-encoding");
    }
    if (s.encoding == Encoding::LowRank) {
        if (s.keyframe || s.pinned || s.evidence) {
            return fail(Status::Invalid, "slot-lowrank-flags");
        }
        if (s.rank == 0 || s.rank > c.dim || s.codes.size() != s.rank ||
            !s.anchor.empty()) {
            return fail(Status::ShapeMismatch, "slot-lowrank-shape");
        }
    } else if (s.encoding == Encoding::KeyframeInt8) {
        if (!s.keyframe || s.pinned || s.evidence || s.rank != 0 ||
            s.codes.size() != c.dim || !s.anchor.empty()) {
            return fail(Status::ShapeMismatch, "slot-keyframe-shape");
        }
    } else {
        if (s.keyframe || s.rank != 0 || !s.codes.empty() ||
            s.anchor.size() != c.dim) {
            return fail(Status::ShapeMismatch, "slot-anchor-shape");
        }
        if (!vec_all_finite(s.anchor)) {
            return fail(Status::NonFinite, "slot-anchor-nonfinite");
        }
    }
    return ok_status();
}

std::vector<float> decode_slot(const Slot & slot, const Config & config) {
    const uint32_t dim = config.dim;
    std::vector<float> out(dim, 0.0f);
    if (!std::isfinite(slot.scale)) {
        return out;
    }
    if (slot.encoding == Encoding::AnchorFloat) {
        if (slot.anchor.size() == dim) {
            out = slot.anchor;
        }
        return out;
    }
    if (slot.encoding == Encoding::KeyframeInt8) {
        if (slot.codes.size() != dim) {
            return out;
        }
        const double scale = static_cast<double>(slot.scale);
        for (uint32_t i = 0; i < dim; ++i) {
            out[i] = static_cast<float>(static_cast<double>(slot.codes[i]) * scale);
        }
        return out;
    }
    if (slot.encoding == Encoding::LowRank) {
        if (slot.rank == 0 || slot.rank > dim || slot.codes.size() != slot.rank) {
            return out;
        }
        const double scale = static_cast<double>(slot.scale);
        const ProjectionPlan plan = make_projection_plan(config, slot.rank);
        for (uint32_t col = 0; col < dim; ++col) {
            double sum = 0.0;
            for (uint32_t row = 0; row < slot.rank; ++row) {
                const double c = static_cast<double>(slot.codes[row]) * scale;
                sum += projection_basis(plan, row, col) * c;
            }
            out[col] = static_cast<float>(sum);
        }
        return out;
    }
    return out;
}

// -----------------------------------------------------------------------------
// WorkingMemory
// -----------------------------------------------------------------------------

WorkingMemory::WorkingMemory() {
    init(Config{});
}

WorkingMemory::WorkingMemory(const Config & config) {
    init(config);
}

StatusInfo WorkingMemory::init(const Config & config) {
    config_ = config;
    config_status_ = validate_config(config_);
    slots_.clear();
    spill_log_.clear();
    next_id_ = 1;
    revision_ = 0;
    total_admitted_ = 0;
    total_merged_ = 0;
    total_evicted_ = 0;
    total_consolidated_ = 0;
    if (!config_status_.ok()) {
        config_ok_ = false;
        return config_status_;
    }
    config_ok_ = true;
    return ok_status();
}

StatusInfo WorkingMemory::reset() {
    if (!config_ok_) {
        return config_status_;
    }
    slots_.clear();
    spill_log_.clear();
    next_id_ = 1;
    revision_ = 0;
    total_admitted_ = 0;
    total_merged_ = 0;
    total_evicted_ = 0;
    total_consolidated_ = 0;
    return ok_status();
}

StatusInfo WorkingMemory::config_status() const {
    if (!config_ok_) {
        return config_status_;
    }
    return ok_status();
}

StatusInfo WorkingMemory::verify_integrity() const {
    if (!config_ok_) {
        return config_status_;
    }
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        const StatusInfo si = verify_slot(slots_[i], config_);
        if (!si.ok()) {
            return si;
        }
        if (slots_[i].id >= next_id_) {
            return fail(Status::Tampered, "state-id");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (slots_[j].id == slots_[i].id) {
                return fail(Status::Tampered, "state-duplicate-id");
            }
        }
    }
    if (slots_.size() > config_.max_slots) {
        return fail(Status::BudgetExceeded, "state-over-slots");
    }
    if (spill_log_.size() > config_.max_spill_pointers) {
        return fail(Status::Tampered, "state-spill-log");
    }
    for (const SpillPointer & sp : spill_log_) {
        if (!sp.valid() ||
            sp.exact_bytes != static_cast<uint64_t>(config_.dim) * 4u) {
            return fail(Status::Tampered, "state-spill-pointer");
        }
    }
    if (bytes_used() > config_.max_bytes) {
        return fail(Status::BudgetExceeded, "state-over-budget");
    }
    return ok_status();
}

StatusInfo WorkingMemory::admit(const StateInput & input, AdmitResult * out) {
    AdmitResult result;
    if (!config_ok_) {
        result.status = config_status_;
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    StatusInfo integrity = verify_integrity();
    if (!integrity.ok()) {
        result.status = integrity;
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (input.latent.size() != config_.dim) {
        result.status = fail(Status::ShapeMismatch, "shape-mismatch");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (!vec_all_finite(input.latent)) {
        result.status = fail(Status::NonFinite, "nonfinite-latent");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    const double input_norm_sq = vec_norm_sq(input.latent);
    if (!std::isfinite(input_norm_sq)) {
        result.status = fail(Status::NonFinite, "latent-norm-overflow");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (!std::isfinite(input.salience)) {
        result.status = fail(Status::NonFinite, "nonfinite-salience");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (input.salience < 0.0 || input.salience > 1.0) {
        result.status = fail(Status::Invalid, "salience-range");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (input.key.empty() || input.key.size() > config_.max_key_bytes) {
        result.status = fail(Status::Invalid, "key-bounds");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (input.summary.size() > config_.max_summary_bytes) {
        result.status = fail(Status::Invalid, "summary-bounds");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (input.provenance.size() > config_.max_provenance_bytes) {
        result.status = fail(Status::Invalid, "provenance-bounds");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }

    const bool protected_input = input.pinned || input.evidence;
    const uint64_t new_id = next_id_;

    Slot candidate;
    candidate.id = new_id;
    candidate.created_tick = input.stream_tick;
    candidate.last_touch_tick = input.stream_tick;
    candidate.generation = 0;
    candidate.access_count = 1;
    candidate.merge_count = 1;
    candidate.salience = input.salience;
    candidate.source_weight = std::max(0.01, input.salience);
    candidate.pinned = input.pinned;
    candidate.evidence = input.evidence;
    candidate.key = input.key;
    candidate.summary = input.summary;
    candidate.provenance = input.provenance;
    candidate.spill.generation = 0;
    candidate.spill.source_id = new_id;
    candidate.spill.stream_tick = input.stream_tick;
    candidate.spill.byte_offset = input.has_external_offset
                                      ? input.external_byte_offset
                                      : (new_id - 1u) * static_cast<uint64_t>(config_.dim) * 4u;
    candidate.spill.exact_bytes = static_cast<uint64_t>(config_.dim) * 4u;
    candidate.spill.content_fingerprint = vector_fingerprint(input.latent);

    Encoding desired = Encoding::LowRank;
    if (protected_input) {
        desired = Encoding::AnchorFloat;
    } else if (config_.enable_keyframes &&
               input.salience >= config_.keyframe_salience) {
        desired = Encoding::KeyframeInt8;
    }
    apply_encoding(candidate, config_, input.latent, desired);
    candidate.cumulative_loss_sq_error = candidate.recon_sq_error;
    seal_slot(candidate);

    if (protected_input &&
        count_protected(slots_) >= static_cast<uint64_t>(config_.max_pinned)) {
        result.status = fail(Status::BudgetExceeded, "pin-quota");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }

    std::vector<Slot> working = slots_;
    std::vector<SpillPointer> log = spill_log_;
    std::vector<SpillPointer> overflow;
    uint32_t evicted = 0;
    uint32_t consolidated = 0;
    bool merged = false;
    std::size_t result_index = 0;

    bool placed = false;
    if (!protected_input && config_.enable_consolidation) {
        double sim = 0.0;
        const int idx = find_similar_slot(working, candidate, config_,
                                          config_.merge_similarity, -1, &sim);
        if (idx >= 0) {
            const std::size_t si = static_cast<std::size_t>(idx);
            const Slot old = working[si];
            Slot merged_slot = merge_slot_pair(old, candidate, config_);
            working[si] = std::move(merged_slot);
            append_spill_ring(log, old.spill, config_.max_spill_pointers);
            overflow.push_back(old.spill);
            merged = true;
            result_index = si;
            placed = true;
        }
    }
    if (!placed) {
        working.push_back(candidate);
        result_index = working.size() - 1;
    }

    // Enforce hard capacity/budget while never evicting pinned/evidence slots
    // and never evicting the just-admitted result. First try consolidation of
    // existing similar unprotected pairs to free slots before lossy eviction.
    StatusInfo pressure_status = ok_status();
    for (;;) {
        const bool over_slots = working.size() > config_.max_slots;
        const bool over_bytes =
            collection_bytes(working, log) > config_.max_bytes;
        if (!over_slots && !over_bytes) {
            break;
        }

        bool did_consolidate = false;
        if (config_.enable_consolidation) {
            int best_i = -1;
            int best_j = -1;
            double best_cos = -2.0;
            for (std::size_t i = 0; i < working.size(); ++i) {
                if (i == result_index || is_protected(working[i])) {
                    continue;
                }
                const std::vector<float> xi = decode_slot(working[i], config_);
                for (std::size_t j = i + 1; j < working.size(); ++j) {
                    if (j == result_index || is_protected(working[j])) {
                        continue;
                    }
                    const double c =
                        vec_cosine(xi, decode_slot(working[j], config_));
                    if (c < config_.merge_similarity) {
                        continue;
                    }
                    if (best_i < 0 || c > best_cos ||
                        (c == best_cos &&
                         working[i].id < working[static_cast<std::size_t>(best_i)].id)) {
                        best_i = static_cast<int>(i);
                        best_j = static_cast<int>(j);
                        best_cos = c;
                    }
                }
            }
            if (best_i >= 0 && best_j >= 0) {
                std::size_t si = static_cast<std::size_t>(best_i);
                std::size_t sj = static_cast<std::size_t>(best_j);
                const Slot & a = working[si];
                const Slot & b = working[sj];
                const bool a_survives =
                    a.salience > b.salience ||
                    (a.salience == b.salience && a.id <= b.id);
                if (!a_survives) {
                    std::swap(si, sj);
                }
                const Slot survivor = working[si];
                const Slot absorbed = working[sj];
                Slot merged_slot = merge_slot_pair(survivor, absorbed, config_);
                append_spill_ring(log, absorbed.spill, config_.max_spill_pointers);
                overflow.push_back(absorbed.spill);
                working[si] = std::move(merged_slot);
                working.erase(working.begin() +
                              static_cast<std::ptrdiff_t>(sj));
                if (sj < result_index) {
                    --result_index;
                }
                ++consolidated;
                did_consolidate = true;
            }
        }
        if (did_consolidate) {
            continue;
        }

        uint64_t now = 0;
        for (const Slot & s : working) {
            now = std::max(now, s.last_touch_tick);
        }
        int victim = -1;
        double victim_prio = 0.0;
        for (std::size_t i = 0; i < working.size(); ++i) {
            if (i == result_index || is_protected(working[i])) {
                continue;
            }
            const double p = slot_priority(working[i], now, config_);
            if (victim < 0 || p < victim_prio ||
                (p == victim_prio &&
                 (working[i].last_touch_tick <
                      working[static_cast<std::size_t>(victim)].last_touch_tick ||
                  (working[i].last_touch_tick ==
                       working[static_cast<std::size_t>(victim)].last_touch_tick &&
                   working[i].id >
                       working[static_cast<std::size_t>(victim)].id)))) {
                victim = static_cast<int>(i);
                victim_prio = p;
            }
        }
        if (victim < 0) {
            pressure_status = fail(Status::BudgetExceeded,
                                   over_bytes ? "byte-budget" : "slot-budget");
            break;
        }
        const std::size_t vi = static_cast<std::size_t>(victim);
        append_spill_ring(log, working[vi].spill, config_.max_spill_pointers);
        overflow.push_back(working[vi].spill);
        working.erase(working.begin() + static_cast<std::ptrdiff_t>(vi));
        if (vi < result_index) {
            --result_index;
        }
        ++evicted;
    }

    if (!pressure_status.ok()) {
        result.status = pressure_status;
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (working.size() > config_.max_slots ||
        collection_bytes(working, log) > config_.max_bytes) {
        result.status = fail(Status::BudgetExceeded, "byte-budget");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }
    if (result_index >= working.size()) {
        result.status = fail(Status::Invalid, "internal-result-index");
        if (out != nullptr) {
            *out = result;
        }
        return result.status;
    }

    slots_ = std::move(working);
    spill_log_ = std::move(log);
    ++next_id_;
    ++revision_;
    ++total_admitted_;
    if (merged) {
        ++total_merged_;
    }
    total_evicted_ += evicted;
    total_consolidated_ += consolidated;

    const Slot & stored = slots_[result_index];
    result.status = ok_status();
    result.id = stored.id;
    result.merged = merged;
    result.merged_into = merged ? stored.id : 0;
    result.encoding = stored.encoding;
    result.slot_bytes = slot_bytes(stored);
    result.bytes_used = bytes_used();
    result.evicted_count = evicted;
    result.consolidated_count = consolidated;
    result.overflow_spills = std::move(overflow);
    result.receipt_sha256 = receipt_sha256();
    if (out != nullptr) {
        *out = result;
    }
    return result.status;
}

QueryResult WorkingMemory::query(const Query & q) const {
    QueryResult result;
    if (!config_ok_) {
        result.status = config_status_;
        return result;
    }
    StatusInfo integrity = verify_integrity();
    if (!integrity.ok()) {
        result.status = integrity;
        return result;
    }
    if (q.latent.size() != config_.dim) {
        result.status = fail(Status::ShapeMismatch, "shape-mismatch");
        return result;
    }
    if (!vec_all_finite(q.latent)) {
        result.status = fail(Status::NonFinite, "nonfinite-query");
        return result;
    }
    if (q.top_k == 0) {
        result.status = fail(Status::Invalid, "query-top-k");
        return result;
    }
    if (!std::isfinite(q.min_similarity)) {
        result.status = fail(Status::NonFinite, "nonfinite-query");
        return result;
    }
    const double q_norm = vec_norm_sq(q.latent);
    if (!std::isfinite(q_norm)) {
        result.status = fail(Status::NonFinite, "query-norm-overflow");
        return result;
    }
    if (!(q_norm > 0.0)) {
        result.status = fail(Status::Invalid, "zero-query");
        return result;
    }
    if (slots_.empty()) {
        result.status = fail(Status::NoData, "empty-memory");
        result.receipt_sha256 =
            query_receipt(q, receipt_sha256(), result.hits);
        result.bytes_used = bytes_used();
        return result;
    }

    for (const Slot & s : slots_) {
        const bool prot = is_protected(s);
        if (q.pinned_only && !prot) {
            continue;
        }
        if (!q.include_protected && prot) {
            continue;
        }
        const std::vector<float> recon = decode_slot(s, config_);
        const double sim = vec_cosine(q.latent, recon);
        if (sim < q.min_similarity) {
            continue;
        }
        const uint64_t age =
            q.now_tick > s.created_tick ? q.now_tick - s.created_tick : 0;
        const uint64_t idle =
            q.now_tick > s.last_touch_tick ? q.now_tick - s.last_touch_tick : 0;
        const double eff_sal =
            s.salience * std::exp(-config_.age_decay * static_cast<double>(age));
        const double recency = 1.0 / (1.0 + 0.02 * static_cast<double>(idle));
        const double score = 0.78 * sim + 0.17 * eff_sal + 0.05 * recency;

        Retrieved hit;
        hit.id = s.id;
        hit.similarity = sim;
        hit.score = score;
        hit.salience = s.salience;
        hit.age = static_cast<double>(age);
        hit.effective_salience = eff_sal;
        hit.encoding = s.encoding;
        hit.pinned = s.pinned;
        hit.evidence = s.evidence;
        hit.keyframe = s.keyframe;
        hit.key = s.key;
        hit.summary = s.summary;
        hit.spill = s.spill;
        hit.reconstruction = recon;
        hit.recon_sq_error = s.recon_sq_error;
        hit.relative_recon_error = s.relative_recon_error;
        hit.cumulative_loss_sq_error = s.cumulative_loss_sq_error;
        result.hits.push_back(std::move(hit));
    }

    std::sort(result.hits.begin(), result.hits.end(),
              [](const Retrieved & a, const Retrieved & b) {
                  if (a.score != b.score) {
                      return a.score > b.score;
                  }
                  return a.id < b.id;
              });
    if (result.hits.size() > q.top_k) {
        result.hits.resize(q.top_k);
    }
    if (result.hits.empty()) {
        result.status = fail(Status::NoData, "no-match");
    } else {
        result.status = ok_status();
    }
    result.receipt_sha256 =
        query_receipt(q, receipt_sha256(), result.hits);
    result.bytes_used = bytes_used();
    return result;
}

ReconstructResult WorkingMemory::reconstruct(uint64_t id) const {
    ReconstructResult result;
    if (!config_ok_) {
        result.status = config_status_;
        return result;
    }
    StatusInfo integrity = verify_integrity();
    if (!integrity.ok()) {
        result.status = integrity;
        return result;
    }
    const Slot * found = nullptr;
    for (const Slot & s : slots_) {
        if (s.id == id) {
            found = &s;
            break;
        }
    }
    if (found == nullptr) {
        result.status = fail(Status::Missing, "missing-id");
        return result;
    }
    result.status = ok_status();
    result.id = id;
    result.latent = decode_slot(*found, config_);
    result.recon_sq_error = found->recon_sq_error;
    result.relative_recon_error = found->relative_recon_error;
    result.cumulative_loss_sq_error = found->cumulative_loss_sq_error;
    result.encoding = found->encoding;
    result.spill = found->spill;
    result.receipt_sha256 =
        reconstruct_receipt(receipt_sha256(), id, result.latent, result);
    return result;
}

StatusInfo WorkingMemory::evict(uint64_t id, SpillPointer * out_spill) {
    if (!config_ok_) {
        return config_status_;
    }
    StatusInfo integrity = verify_integrity();
    if (!integrity.ok()) {
        return integrity;
    }
    std::size_t idx = slots_.size();
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].id == id) {
            idx = i;
            break;
        }
    }
    if (idx == slots_.size()) {
        return fail(Status::Missing, "missing-id");
    }
    if (is_protected(slots_[idx])) {
        return fail(Status::Invalid, "protected-slot");
    }
    const SpillPointer sp = slots_[idx].spill;
    std::vector<Slot> working = slots_;
    std::vector<SpillPointer> log = spill_log_;
    append_spill_ring(log, sp, config_.max_spill_pointers);
    working.erase(working.begin() + static_cast<std::ptrdiff_t>(idx));
    if (collection_bytes(working, log) > config_.max_bytes) {
        return fail(Status::BudgetExceeded, "byte-budget");
    }
    slots_ = std::move(working);
    spill_log_ = std::move(log);
    ++revision_;
    ++total_evicted_;
    if (out_spill != nullptr) {
        *out_spill = sp;
    }
    return ok_status();
}

ConsolidateResult WorkingMemory::consolidate_once() {
    ConsolidateResult result;
    if (!config_ok_) {
        result.status = config_status_;
        return result;
    }
    StatusInfo integrity = verify_integrity();
    if (!integrity.ok()) {
        result.status = integrity;
        return result;
    }
    if (slots_.size() < 2) {
        result.status = fail(Status::NoData, "insufficient-slots");
        return result;
    }
    int best_i = -1;
    int best_j = -1;
    double best_cos = -2.0;
    for (std::size_t i = 0; i < slots_.size(); ++i) {
        if (is_protected(slots_[i])) {
            continue;
        }
        const std::vector<float> xi = decode_slot(slots_[i], config_);
        for (std::size_t j = i + 1; j < slots_.size(); ++j) {
            if (is_protected(slots_[j])) {
                continue;
            }
            const double c = vec_cosine(xi, decode_slot(slots_[j], config_));
            if (c < config_.merge_similarity) {
                continue;
            }
            if (best_i < 0 || c > best_cos ||
                (c == best_cos &&
                 slots_[i].id < slots_[static_cast<std::size_t>(best_i)].id)) {
                best_i = static_cast<int>(i);
                best_j = static_cast<int>(j);
                best_cos = c;
            }
        }
    }
    if (best_i < 0 || best_j < 0) {
        result.status = fail(Status::NoData, "no-similar-pair");
        return result;
    }
    std::size_t si = static_cast<std::size_t>(best_i);
    std::size_t sj = static_cast<std::size_t>(best_j);
    const Slot & a = slots_[si];
    const Slot & b = slots_[sj];
    const bool a_survives =
        a.salience > b.salience ||
        (a.salience == b.salience && a.id <= b.id);
    if (!a_survives) {
        std::swap(si, sj);
    }
    const Slot survivor = slots_[si];
    const Slot absorbed = slots_[sj];
    Slot merged_slot = merge_slot_pair(survivor, absorbed, config_);
    std::vector<Slot> working = slots_;
    std::vector<SpillPointer> log = spill_log_;
    append_spill_ring(log, absorbed.spill, config_.max_spill_pointers);
    working[si] = std::move(merged_slot);
    working.erase(working.begin() + static_cast<std::ptrdiff_t>(sj));
    if (collection_bytes(working, log) > config_.max_bytes) {
        result.status = fail(Status::BudgetExceeded, "byte-budget");
        return result;
    }
    slots_ = std::move(working);
    spill_log_ = std::move(log);
    ++revision_;
    ++total_consolidated_;
    result.status = ok_status();
    result.merged_count = 1;
    result.similarity = best_cos;
    result.kept_id = survivor.id;
    result.absorbed_id = absorbed.id;
    result.absorbed_spill = absorbed.spill;
    result.receipt_sha256 = receipt_sha256();
    return result;
}

bool WorkingMemory::find_slot(uint64_t id, Slot * out) const {
    for (const Slot & s : slots_) {
        if (s.id == id) {
            if (out != nullptr) {
                *out = s;
            }
            return true;
        }
    }
    return false;
}

uint64_t WorkingMemory::bytes_used() const noexcept {
    uint64_t total =
        static_cast<uint64_t>(spill_log_.size()) * kSpillPointerBytes;
    for (const Slot & s : slots_) {
        total += slot_bytes(s);
    }
    return total;
}

uint32_t WorkingMemory::slot_count() const noexcept {
    return static_cast<uint32_t>(slots_.size());
}

Stats WorkingMemory::stats() const {
    Stats st;
    st.slot_count = static_cast<uint64_t>(slots_.size());
    st.bytes_used = bytes_used();
    st.max_bytes = config_.max_bytes;
    st.max_slots = config_.max_slots;
    st.total_admitted = total_admitted_;
    st.total_merged = total_merged_;
    st.total_evicted = total_evicted_;
    st.total_consolidated = total_consolidated_;
    st.spill_log_count = static_cast<uint64_t>(spill_log_.size());
    st.revision = revision_;
    for (const Slot & s : slots_) {
        switch (s.encoding) {
            case Encoding::LowRank: ++st.low_rank_slots; break;
            case Encoding::KeyframeInt8: ++st.keyframe_slots; break;
            case Encoding::AnchorFloat: ++st.anchor_slots; break;
        }
        if (is_protected(s)) {
            ++st.protected_slots;
        }
        st.total_recon_sq_error += s.recon_sq_error;
        st.total_cumulative_loss_sq_error += s.cumulative_loss_sq_error;
        st.max_relative_recon_error =
            std::max(st.max_relative_recon_error, s.relative_recon_error);
    }
    return st;
}

std::string WorkingMemory::receipt_sha256() const {
    std::string out = "CYLWM-STATE1";
    write_config_fields(out, config_);
    put_u64(out, next_id_);
    put_u64(out, revision_);
    put_u64(out, total_admitted_);
    put_u64(out, total_merged_);
    put_u64(out, total_evicted_);
    put_u64(out, total_consolidated_);
    put_u32(out, static_cast<uint32_t>(slots_.size()));
    for (const Slot & s : slots_) {
        write_slot_fields(out, s);
        put_string(out, s.content_hash);
    }
    put_u32(out, static_cast<uint32_t>(spill_log_.size()));
    for (const SpillPointer & sp : spill_log_) {
        put_spill(out, sp);
    }
    return sha256_hex(out);
}

std::string WorkingMemory::serialize_state() const {
    std::string payload;
    payload.append("CYLWM001", 8);
    write_config_fields(payload, config_);
    put_u64(payload, next_id_);
    put_u64(payload, revision_);
    put_u64(payload, total_admitted_);
    put_u64(payload, total_merged_);
    put_u64(payload, total_evicted_);
    put_u64(payload, total_consolidated_);
    put_u32(payload, static_cast<uint32_t>(slots_.size()));
    for (const Slot & s : slots_) {
        write_slot_fields(payload, s);
        put_string(payload, s.content_hash);
    }
    put_u32(payload, static_cast<uint32_t>(spill_log_.size()));
    for (const SpillPointer & sp : spill_log_) {
        put_spill(payload, sp);
    }
    const std::string digest = sha256_raw(payload);
    payload.append(digest);
    return payload;
}

StatusInfo WorkingMemory::deserialize_state(std::string_view bytes) {
    if (bytes.size() < 8 + 32) {
        return fail(Status::Invalid, "snapshot-short");
    }
    const std::size_t payload_size = bytes.size() - 32;
    const std::string_view payload = bytes.substr(0, payload_size);
    const std::string_view stored_digest = bytes.substr(payload_size);
    const std::string computed_digest = sha256_raw(payload);
    if (computed_digest.size() != stored_digest.size() ||
        std::memcmp(computed_digest.data(), stored_digest.data(),
                    computed_digest.size()) != 0) {
        return fail(Status::Tampered, "snapshot-sha");
    }

    Reader r;
    r.data = payload.data();
    r.size = payload.size();
    if (!r.need(8) || std::memcmp(r.data, "CYLWM001", 8) != 0) {
        return fail(Status::Invalid, "snapshot-magic");
    }
    r.pos += 8;
    Config cfg = read_config_fields(r);
    if (!r.ok) {
        return fail(Status::Invalid, "snapshot-truncated");
    }
    const StatusInfo cs = validate_config(cfg);
    if (!cs.ok()) {
        return fail(Status::Invalid, "snapshot-" + cs.reason);
    }
    const uint64_t next_id = r.u64();
    const uint64_t revision = r.u64();
    const uint64_t total_admitted = r.u64();
    const uint64_t total_merged = r.u64();
    const uint64_t total_evicted = r.u64();
    const uint64_t total_consolidated = r.u64();
    const uint32_t n_slots = r.u32();
    if (!r.ok || n_slots > cfg.max_slots) {
        return fail(Status::Invalid, "snapshot-slots");
    }
    std::vector<Slot> slots;
    slots.reserve(n_slots);
    for (uint32_t i = 0; i < n_slots; ++i) {
        Slot s;
        if (!read_slot_fields(r, cfg, s)) {
            return fail(Status::Invalid, "snapshot-slot-parse");
        }
        s.content_hash = r.str(64);
        if (!r.ok) {
            return fail(Status::Invalid, "snapshot-slot-parse");
        }
        if (s.content_hash != slot_receipt(s)) {
            return fail(Status::Tampered, "slot-hash");
        }
        const StatusInfo vs = verify_slot(s, cfg);
        if (!vs.ok()) {
            return vs;
        }
        if (s.id == 0 || s.id >= next_id) {
            return fail(Status::Tampered, "snapshot-id");
        }
        for (const Slot & prev : slots) {
            if (prev.id == s.id) {
                return fail(Status::Tampered, "snapshot-duplicate-id");
            }
        }
        slots.push_back(std::move(s));
    }
    const uint32_t n_log = r.u32();
    if (!r.ok || n_log > cfg.max_spill_pointers) {
        return fail(Status::Invalid, "snapshot-spill-log");
    }
    std::vector<SpillPointer> log;
    log.reserve(n_log);
    for (uint32_t i = 0; i < n_log; ++i) {
        SpillPointer sp = read_spill(r);
        if (!r.ok) {
            return fail(Status::Invalid, "snapshot-spill-parse");
        }
        if (!sp.valid() ||
            sp.exact_bytes != static_cast<uint64_t>(cfg.dim) * 4u) {
            return fail(Status::Tampered, "snapshot-spill-pointer");
        }
        log.push_back(sp);
    }
    if (!r.ok || r.pos != r.size) {
        return fail(Status::Invalid, "snapshot-trailing");
    }
    if (next_id == 0) {
        return fail(Status::Tampered, "snapshot-counters");
    }
    if (collection_bytes(slots, log) > cfg.max_bytes) {
        return fail(Status::BudgetExceeded, "snapshot-over-budget");
    }

    WorkingMemory temp(cfg);
    temp.slots_ = std::move(slots);
    temp.spill_log_ = std::move(log);
    temp.next_id_ = next_id;
    temp.revision_ = revision;
    temp.total_admitted_ = total_admitted;
    temp.total_merged_ = total_merged;
    temp.total_evicted_ = total_evicted;
    temp.total_consolidated_ = total_consolidated;
    const StatusInfo vi = temp.verify_integrity();
    if (!vi.ok()) {
        return vi;
    }
    *this = std::move(temp);
    return ok_status();
}

} // namespace working_memory
} // namespace cyber_llama
