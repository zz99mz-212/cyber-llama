// Clean-room deterministic selective-SSM / linear-attention scan kernels.
// See include/cyber_llama/ssm_kernel.hpp for the contract.
// Classical scalar CPU arithmetic only; C++17 standard library.

#include "cyber_llama/ssm_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cyber_llama {
namespace ssm_kernel {

namespace {

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4) for canonical receipts and output digests.
// ---------------------------------------------------------------------------
const char * const kHexDigits = "0123456789abcdef";

std::string to_hex(const uint8_t * data, std::size_t len) {
    std::string out;
    out.resize(len * 2);
    for (std::size_t i = 0; i < len; ++i) {
        out[2 * i]     = kHexDigits[data[i] >> 4];
        out[2 * i + 1] = kHexDigits[data[i] & 0x0fu];
    }
    return out;
}

struct Sha256 {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t block[64] = {0};
    std::size_t fill = 0;

    Sha256() {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, unsigned n) {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t * p) {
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
            const int j = 4 * i;
            w[i] = (static_cast<uint32_t>(p[j]) << 24) |
                   (static_cast<uint32_t>(p[j + 1]) << 16) |
                   (static_cast<uint32_t>(p[j + 2]) << 8) |
                   static_cast<uint32_t>(p[j + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    void update(const void * data, std::size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total += static_cast<uint64_t>(len);
        while (len > 0) {
            const std::size_t take = std::min(len, sizeof(block) - fill);
            std::memcpy(block + fill, p, take);
            fill += take;
            p += take;
            len -= take;
            if (fill == sizeof(block)) {
                compress(block);
                fill = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t bits = total * 8u;
        uint8_t pad[72] = {0};
        pad[0] = 0x80u;
        const std::size_t padlen = (fill < 56) ? (56 - fill) : (120 - fill);
        update(pad, padlen);
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) {
            lenbuf[7 - i] =
                static_cast<uint8_t>((bits >> (8 * static_cast<unsigned>(i))) & 0xffu);
        }
        update(lenbuf, sizeof(lenbuf));
        uint8_t out[32];
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
        return to_hex(out, sizeof(out));
    }
};

// ---------------------------------------------------------------------------
// Guards / helpers
// ---------------------------------------------------------------------------
bool finite_f32(float v) noexcept {
    return std::isfinite(v);
}

double clamp_decay(double a) noexcept {
    if (a < static_cast<double>(kMinDecay)) return static_cast<double>(kMinDecay);
    if (a > static_cast<double>(kMaxDecay)) return static_cast<double>(kMaxDecay);
    return a;
}

double decay_at(const float * a, std::size_t idx, DecayPolicy policy) noexcept {
    const double v = static_cast<double>(a[idx]);
    return policy == DecayPolicy::Clamp ? clamp_decay(v) : v;
}

bool magnitude_ok(double v) noexcept {
    return std::isfinite(v) && std::fabs(v) <= kMaxStateMagnitude;
}

bool ranges_overlap(const void * p, uint64_t p_count, const void * q,
                    uint64_t q_count) noexcept {
    if (p == nullptr || q == nullptr || p_count == 0 || q_count == 0) return false;
    const uintptr_t ps = reinterpret_cast<uintptr_t>(p);
    const uintptr_t qs = reinterpret_cast<uintptr_t>(q);
    const uint64_t pb = p_count * sizeof(float);
    const uint64_t qb = q_count * sizeof(float);
    return ps < qs + qb && qs < ps + pb;
}

struct Ctx {
    uint32_t seq_len = 0;
    uint32_t dim = 0;
    uint32_t chunk_size = 0;
    const ScanInputs * in = nullptr;
    ScanOptions options;
    double max_abs_state = 0.0;
    double max_abs_output = 0.0;
};

ScanStatus emit_dot(const Ctx & ctx, ScanOutputs & out, uint32_t t,
                    const std::vector<double> & h) {
    const std::size_t base = std::size_t(t) * ctx.dim;
    double acc = 0.0;
    for (uint32_t j = 0; j < ctx.dim; ++j) {
        acc += static_cast<double>(ctx.in->c[base + j]) * h[j];
    }
    if (!std::isfinite(acc)) return ScanStatus::OutputNonFinite;
    if (std::fabs(acc) > kMaxStateMagnitude) return ScanStatus::Overflow;
    out.y[t] = static_cast<float>(acc);
    return ScanStatus::Ok;
}

ScanStatus emit_elementwise(const Ctx & ctx, ScanOutputs & out, uint32_t t,
                            const std::vector<double> & h,
                            double & max_out) {
    const std::size_t base = std::size_t(t) * ctx.dim;
    for (uint32_t j = 0; j < ctx.dim; ++j) {
        const double v = static_cast<double>(ctx.in->c[base + j]) * h[j];
        if (!std::isfinite(v)) return ScanStatus::OutputNonFinite;
        if (std::fabs(v) > kMaxStateMagnitude) return ScanStatus::Overflow;
        max_out = std::max(max_out, std::fabs(v));
        out.y[base + j] = static_cast<float>(v);
    }
    return ScanStatus::Ok;
}

// Direct recurrence. final_state receives h_{T-1}.
ScanStatus run_sequential(Ctx & ctx, ScanOutputs & out,
                          std::vector<double> & final_state) {
    const uint32_t T = ctx.seq_len;
    const uint32_t H = ctx.dim;
    const ScanInputs & in = *ctx.in;
    const DecayPolicy policy = ctx.options.decay_policy;

    std::vector<double> h(H, 0.0);
    if (in.h0 != nullptr) {
        for (uint32_t j = 0; j < H; ++j) h[j] = static_cast<double>(in.h0[j]);
    }

    for (uint32_t t = 0; t < T; ++t) {
        const std::size_t base = std::size_t(t) * H;
        for (uint32_t j = 0; j < H; ++j) {
            const double a = decay_at(in.a, base + j, policy);
            h[j] = a * h[j] + static_cast<double>(in.b[base + j]) *
                                  static_cast<double>(in.x[base + j]);
            if (!magnitude_ok(h[j])) return ScanStatus::Overflow;
            ctx.max_abs_state = std::max(ctx.max_abs_state, std::fabs(h[j]));
        }
        ScanStatus st = ScanStatus::Ok;
        if (ctx.options.output_mode == OutputMode::Dot) {
            st = emit_dot(ctx, out, t, h);
            if (st == ScanStatus::Ok) {
                ctx.max_abs_output =
                    std::max(ctx.max_abs_output, std::fabs(static_cast<double>(out.y[t])));
            }
        } else {
            st = emit_elementwise(ctx, out, t, h, ctx.max_abs_output);
        }
        if (st != ScanStatus::Ok) return st;
    }
    final_state = h;
    return ScanStatus::Ok;
}

// Chunked associative scan: local prefix pairs -> forward chunk composition ->
// per-timestep reconstruction h_t = P_t * h0_chunk + S_t.
ScanStatus run_chunked(Ctx & ctx, ScanOutputs & out,
                       std::vector<double> & final_state) {
    const uint32_t T = ctx.seq_len;
    const uint32_t H = ctx.dim;
    const uint32_t chunk = ctx.chunk_size;
    const uint32_t n_chunks = (T + chunk - 1) / chunk;
    const ScanInputs & in = *ctx.in;
    const DecayPolicy policy = ctx.options.decay_policy;

    std::vector<double> sum_p(std::size_t(n_chunks) * H, 1.0);
    std::vector<double> sum_s(std::size_t(n_chunks) * H, 0.0);
    std::vector<double> start(std::size_t(n_chunks) * H, 0.0);

    // Pass 1: each chunk's (prod a, local state from zero) is independent of
    // the incoming state, so chunks are embarrassingly parallel.
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint32_t t0 = c * chunk;
        const uint32_t t1 = std::min(T, t0 + chunk);
        for (uint32_t j = 0; j < H; ++j) {
            double p = 1.0;
            double s = 0.0;
            for (uint32_t t = t0; t < t1; ++t) {
                const std::size_t idx = std::size_t(t) * H + j;
                const double a = decay_at(in.a, idx, policy);
                p *= a;
                s = a * s + static_cast<double>(in.b[idx]) *
                                static_cast<double>(in.x[idx]);
            }
            if (!magnitude_ok(s)) return ScanStatus::Overflow;
            const std::size_t off = std::size_t(c) * H + j;
            sum_p[off] = p;
            sum_s[off] = s;
        }
    }

    // Pass 2: compose chunk summaries forward to get each chunk's start state
    // (the associative prefix), and the final state h_{T-1}.
    final_state.assign(H, 0.0);
    for (uint32_t j = 0; j < H; ++j) {
        double h = in.h0 != nullptr ? static_cast<double>(in.h0[j]) : 0.0;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            const std::size_t off = std::size_t(c) * H + j;
            start[off] = h;
            h = sum_p[off] * h + sum_s[off];
            if (!magnitude_ok(h)) return ScanStatus::Overflow;
        }
        final_state[j] = h;
    }

    // Pass 3: reconstruct every h_t from its chunk start and emit outputs.
    std::vector<double> p(H, 1.0);
    std::vector<double> s(H, 0.0);
    std::vector<double> h(H, 0.0);
    for (uint32_t c = 0; c < n_chunks; ++c) {
        std::fill(p.begin(), p.end(), 1.0);
        std::fill(s.begin(), s.end(), 0.0);
        const uint32_t t0 = c * chunk;
        const uint32_t t1 = std::min(T, t0 + chunk);
        const double * h0c = &start[std::size_t(c) * H];
        for (uint32_t t = t0; t < t1; ++t) {
            const std::size_t base = std::size_t(t) * H;
            for (uint32_t j = 0; j < H; ++j) {
                const double a = decay_at(in.a, base + j, policy);
                p[j] *= a;
                s[j] = a * s[j] + static_cast<double>(in.b[base + j]) *
                                      static_cast<double>(in.x[base + j]);
                h[j] = p[j] * h0c[j] + s[j];
                if (!magnitude_ok(h[j])) return ScanStatus::Overflow;
                ctx.max_abs_state = std::max(ctx.max_abs_state, std::fabs(h[j]));
            }
            ScanStatus st = ScanStatus::Ok;
            if (ctx.options.output_mode == OutputMode::Dot) {
                st = emit_dot(ctx, out, t, h);
                if (st == ScanStatus::Ok) {
                    ctx.max_abs_output = std::max(
                        ctx.max_abs_output, std::fabs(static_cast<double>(out.y[t])));
                }
            } else {
                st = emit_elementwise(ctx, out, t, h, ctx.max_abs_output);
            }
            if (st != ScanStatus::Ok) return st;
        }
    }
    return ScanStatus::Ok;
}

ScanStatus validate(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                    const ScanOptions & options, const ScanOutputs & out,
                    uint64_t & elems, uint64_t & y_elems) {
    if (in.a == nullptr || in.b == nullptr || in.x == nullptr ||
        in.c == nullptr || out.y == nullptr) {
        return ScanStatus::NullPointer;
    }
    if (seq_len == 0) return ScanStatus::EmptySequence;
    if (dim == 0) return ScanStatus::InvalidArgument;
    if (seq_len > kMaxSeqLen || dim > kMaxDim) return ScanStatus::DimensionTooLarge;

    elems = static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(dim);
    if (elems > kMaxElements) return ScanStatus::DimensionTooLarge;

    switch (options.output_mode) {
        case OutputMode::Dot:
            y_elems = seq_len;
            break;
        case OutputMode::Elementwise:
            y_elems = elems;
            break;
        default:
            return ScanStatus::UnsupportedMode;
    }
    if (out.y_capacity < y_elems) return ScanStatus::BufferTooSmall;

    if (options.mode == ScanMode::Chunked) {
        if (options.chunk_size == 0 || options.chunk_size > kMaxChunkSize) {
            return ScanStatus::InvalidChunkSize;
        }
    } else if (options.mode != ScanMode::Sequential) {
        return ScanStatus::UnsupportedMode;
    }

    // y must not alias any input or the final-state buffer.
    if (ranges_overlap(out.y, y_elems, in.a, elems) ||
        ranges_overlap(out.y, y_elems, in.b, elems) ||
        ranges_overlap(out.y, y_elems, in.x, elems) ||
        ranges_overlap(out.y, y_elems, in.c, elems) ||
        ranges_overlap(out.y, y_elems, in.h0, dim) ||
        ranges_overlap(out.y, y_elems, out.h_final, dim)) {
        return ScanStatus::OverlappingBuffers;
    }
    // h_final may alias h0 (consumed first) but not the time-varying inputs.
    if (ranges_overlap(out.h_final, dim, in.a, elems) ||
        ranges_overlap(out.h_final, dim, in.b, elems) ||
        ranges_overlap(out.h_final, dim, in.x, elems) ||
        ranges_overlap(out.h_final, dim, in.c, elems)) {
        return ScanStatus::OverlappingBuffers;
    }

    for (uint64_t i = 0; i < elems; ++i) {
        if (!finite_f32(in.a[i]) || !finite_f32(in.b[i]) ||
            !finite_f32(in.x[i]) || !finite_f32(in.c[i])) {
            return ScanStatus::NonFiniteInput;
        }
    }
    if (in.h0 != nullptr) {
        for (uint32_t j = 0; j < dim; ++j) {
            if (!finite_f32(in.h0[j])) return ScanStatus::NonFiniteInput;
            if (std::fabs(static_cast<double>(in.h0[j])) > kMaxStateMagnitude) {
                return ScanStatus::Overflow;
            }
        }
    }

    if (options.decay_policy == DecayPolicy::Strict) {
        for (uint64_t i = 0; i < elems; ++i) {
            const float a = in.a[i];
            if (a < kMinDecay || a > kMaxDecay) return ScanStatus::DecayOutOfRange;
        }
    } else if (options.decay_policy != DecayPolicy::Clamp) {
        return ScanStatus::UnsupportedMode;
    }
    return ScanStatus::Ok;
}

std::string output_digest(const float * y, uint64_t y_elems, const float * h_final,
                         uint32_t dim) {
    Sha256 sha;
    const uint8_t marker = h_final != nullptr ? 1u : 0u;
    sha.update(&marker, 1);
    sha.update(y, static_cast<std::size_t>(y_elems) * sizeof(float));
    if (h_final != nullptr) {
        sha.update(h_final, static_cast<std::size_t>(dim) * sizeof(float));
    }
    return sha.final_hex();
}

} // namespace

// -----------------------------------------------------------------------------
// Public names / status helpers
// -----------------------------------------------------------------------------
const char * scan_status_reason(ScanStatus status) noexcept {
    switch (status) {
        case ScanStatus::Ok:                 return "OK";
        case ScanStatus::NullPointer:        return "NODATA:invalid-argument";
        case ScanStatus::InvalidArgument:    return "NODATA:invalid-argument";
        case ScanStatus::EmptySequence:      return "NODATA:empty-sequence";
        case ScanStatus::UnsupportedMode:    return "NODATA:unsupported-mode";
        case ScanStatus::ShapeMismatch:      return "RED:shape-mismatch";
        case ScanStatus::DimensionTooLarge:  return "RED:dimension-too-large";
        case ScanStatus::InvalidChunkSize:   return "RED:invalid-chunk-size";
        case ScanStatus::BufferTooSmall:     return "RED:buffer-too-small";
        case ScanStatus::OverlappingBuffers: return "RED:overlapping-buffers";
        case ScanStatus::NonFiniteInput:     return "RED:non-finite-input";
        case ScanStatus::DecayOutOfRange:    return "RED:decay-out-of-range";
        case ScanStatus::Overflow:           return "RED:overflow";
        case ScanStatus::OutputNonFinite:    return "RED:output-non-finite";
        case ScanStatus::AllocationFailed:   return "RED:allocation-failed";
    }
    return "RED:unknown-status";
}

bool scan_status_ok(ScanStatus status) noexcept {
    return status == ScanStatus::Ok;
}

bool scan_status_is_nodata(ScanStatus status) noexcept {
    switch (status) {
        case ScanStatus::NullPointer:
        case ScanStatus::InvalidArgument:
        case ScanStatus::EmptySequence:
        case ScanStatus::UnsupportedMode:
            return true;
        default:
            return false;
    }
}

const char * scan_mode_name(ScanMode mode) noexcept {
    switch (mode) {
        case ScanMode::Sequential: return "sequential";
        case ScanMode::Chunked:    return "chunked";
    }
    return "invalid";
}

const char * decay_policy_name(DecayPolicy policy) noexcept {
    switch (policy) {
        case DecayPolicy::Strict: return "strict";
        case DecayPolicy::Clamp:  return "clamp";
    }
    return "invalid";
}

const char * output_mode_name(OutputMode mode) noexcept {
    switch (mode) {
        case OutputMode::Dot:         return "dot";
        case OutputMode::Elementwise: return "elementwise";
    }
    return "invalid";
}

std::string sha256_hex(const void * data, std::size_t len) {
    Sha256 sha;
    if (data != nullptr && len > 0) sha.update(data, len);
    return sha.final_hex();
}

std::string receipt_canonical(const ScanReceipt & r) {
    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "ssm_receipt:v1;status=%s;mode=%s;decay=%s;output=%s;scalar=%d;"
        "T=%u;H=%u;chunk=%u;steps=%llu;elems=%llu;flops=%llu;clamped=%llu;"
        "max_state=%.17g;max_out=%.17g;out_sha=%s",
        scan_status_reason(r.status), scan_mode_name(r.mode),
        decay_policy_name(r.decay_policy), output_mode_name(r.output_mode),
        r.scalar_kernel ? 1 : 0, r.seq_len, r.dim, r.chunk_size,
        static_cast<unsigned long long>(r.steps),
        static_cast<unsigned long long>(r.state_elements),
        static_cast<unsigned long long>(r.flops),
        static_cast<unsigned long long>(r.clamped_decays), r.max_abs_state,
        r.max_abs_output, r.output_digest.c_str());
    return std::string(buf);
}

std::string receipt_digest(const ScanReceipt & receipt) {
    const std::string canonical = receipt_canonical(receipt);
    return sha256_hex(canonical.data(), canonical.size());
}

// -----------------------------------------------------------------------------
// Scan entry points
// -----------------------------------------------------------------------------
ScanStatus ssm_scan(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                    const ScanOptions & options, ScanOutputs & out,
                    ScanReceipt * receipt) {
    ScanReceipt rec;
    rec.mode = options.mode;
    rec.decay_policy = options.decay_policy;
    rec.output_mode = options.output_mode;
    rec.seq_len = seq_len;
    rec.dim = dim;
    rec.chunk_size = options.mode == ScanMode::Chunked ? options.chunk_size : 0;
    rec.steps = seq_len;

    uint64_t elems = 0;
    uint64_t y_elems = 0;
    ScanStatus status = validate(in, seq_len, dim, options, out, elems, y_elems);

    if (status == ScanStatus::Ok) {
        rec.state_elements = elems;
        rec.flops = (options.output_mode == OutputMode::Dot ? 6ull : 5ull) * elems;
        if (options.decay_policy == DecayPolicy::Clamp) {
            for (uint64_t i = 0; i < elems; ++i) {
                const float a = in.a[i];
                if (a < kMinDecay || a > kMaxDecay) ++rec.clamped_decays;
            }
        }

        Ctx ctx;
        ctx.seq_len = seq_len;
        ctx.dim = dim;
        ctx.chunk_size = options.chunk_size;
        ctx.in = &in;
        ctx.options = options;

        std::vector<double> final_state(dim, 0.0);
        status = options.mode == ScanMode::Sequential
                     ? run_sequential(ctx, out, final_state)
                     : run_chunked(ctx, out, final_state);

        if (status == ScanStatus::Ok) {
            rec.max_abs_state = ctx.max_abs_state;
            rec.max_abs_output = ctx.max_abs_output;
            if (out.h_final != nullptr) {
                for (uint32_t j = 0; j < dim; ++j) {
                    const float v = static_cast<float>(final_state[j]);
                    if (!std::isfinite(v)) {
                        status = ScanStatus::OutputNonFinite;
                        break;
                    }
                    out.h_final[j] = v;
                }
            }
            if (status == ScanStatus::Ok) {
                rec.output_digest = output_digest(out.y, y_elems, out.h_final, dim);
            }
        }
    }

    rec.status = status;
    rec.digest = receipt_digest(rec);
    if (receipt != nullptr) *receipt = rec;
    return status;
}

ScanStatus ssm_scan_sequential(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                               const ScanOptions & options, ScanOutputs & out,
                               ScanReceipt * receipt) {
    ScanOptions local = options;
    local.mode = ScanMode::Sequential;
    return ssm_scan(in, seq_len, dim, local, out, receipt);
}

ScanStatus ssm_scan_chunked(const ScanInputs & in, uint32_t seq_len, uint32_t dim,
                            const ScanOptions & options, ScanOutputs & out,
                            ScanReceipt * receipt) {
    ScanOptions local = options;
    local.mode = ScanMode::Chunked;
    return ssm_scan(in, seq_len, dim, local, out, receipt);
}

} // namespace ssm_kernel
} // namespace cyber_llama
