// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module weight_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// cyber-llama deterministic weight-tensor codec prototype (clean-room, R164).
// Classical scalar CPU arithmetic only. No quantum claim. Test data is synthetic.

#include "cyber_llama/weight_codec.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace weight_codec {

static_assert(sizeof(float) == 4, "weight_codec requires 32-bit IEEE float");
static_assert(sizeof(uint32_t) == 4, "weight_codec requires 32-bit uint32_t");

namespace {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

Status fail(Status status, std::string * reason) {
    if (reason != nullptr) {
        *reason = status_token(status);
    }
    return status;
}

bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return true;
    }
    *out = a + b;
    return false;
}

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t * out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return true;
    }
    *out = a * b;
    return false;
}

uint64_t block_count(uint64_t elements, uint32_t block_size) noexcept {
    return (elements + block_size - 1u) / block_size;
}

uint64_t packed_bytes(uint64_t elements, uint32_t bits) noexcept {
    return bits == 4u ? (elements + 1u) / 2u : elements;
}

bool valid_bits(uint32_t bits) noexcept { return bits == 4u || bits == 8u; }

bool valid_scheme(QuantScheme scheme) noexcept {
    return scheme == QuantScheme::Symmetric ||
           scheme == QuantScheme::Asymmetric;
}

uint32_t symmetric_qmax(uint32_t bits) noexcept { return bits == 4u ? 7u : 127u; }
uint32_t asymmetric_qmax(uint32_t bits) noexcept { return bits == 4u ? 15u : 255u; }

Status validate_data(const TensorDesc & desc, const float * data, size_t count,
                     std::string * reason) {
    const Status status = validate_tensor_desc(desc, reason);
    if (status != Status::Ok) {
        return status;
    }
    const uint64_t elements = element_count(desc);
    if (elements != 0 && data == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (static_cast<uint64_t>(count) != elements) {
        return fail(Status::NoDataInvalidShape, reason);
    }
    for (uint64_t i = 0; i < elements; ++i) {
        if (!std::isfinite(data[i])) {
            return fail(Status::NoDataNonFinite, reason);
        }
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// CRC32 (IEEE) and little-endian access
// ---------------------------------------------------------------------------

uint32_t crc32_bytes(const uint8_t * data, size_t size) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int k = 0; k < 8; ++k) {
            crc = (crc & 1u) != 0u ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return ~crc;
}

uint16_t get_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t get_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t get_u64(const uint8_t * p) noexcept {
    return static_cast<uint64_t>(get_u32(p)) |
           (static_cast<uint64_t>(get_u32(p + 4)) << 32u);
}

void put_u16(uint8_t * p, uint16_t value) noexcept {
    p[0] = static_cast<uint8_t>(value & 0xFFu);
    p[1] = static_cast<uint8_t>((value >> 8u) & 0xFFu);
}

void put_u32(uint8_t * p, uint32_t value) noexcept {
    p[0] = static_cast<uint8_t>(value & 0xFFu);
    p[1] = static_cast<uint8_t>((value >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((value >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((value >> 24u) & 0xFFu);
}

void put_u64(uint8_t * p, uint64_t value) noexcept {
    put_u32(p, static_cast<uint32_t>(value & 0xFFFFFFFFu));
    put_u32(p + 4, static_cast<uint32_t>((value >> 32u) & 0xFFFFFFFFu));
}

void append_u32(std::vector<uint8_t> & out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24u) & 0xFFu));
}

uint32_t float_bits(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(uint32_t bits) noexcept {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, self-contained)
// ---------------------------------------------------------------------------

uint32_t rotr32(uint32_t value, unsigned shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

std::string sha256_hex_impl(std::string_view data) {
    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

    std::vector<uint8_t> message(data.begin(), data.end());
    const uint64_t bit_length = static_cast<uint64_t>(message.size()) * 8u;
    message.push_back(0x80u);
    while (message.size() % 64u != 56u) {
        message.push_back(0u);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        message.push_back(static_cast<uint8_t>(
            (bit_length >> static_cast<unsigned>(shift)) & 0xFFu));
    }

    std::array<uint32_t, 64> w{};
    for (size_t offset = 0; offset < message.size(); offset += 64u) {
        for (size_t i = 0; i < 16u; ++i) {
            const size_t at = offset + i * 4u;
            w[i] = (static_cast<uint32_t>(message[at]) << 24u) |
                   (static_cast<uint32_t>(message[at + 1u]) << 16u) |
                   (static_cast<uint32_t>(message[at + 2u]) << 8u) |
                   static_cast<uint32_t>(message[at + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr32(w[i - 15u], 7u) ^
                                rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr32(w[i - 2u], 17u) ^
                                rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = h[0];
        uint32_t b = h[1];
        uint32_t c = h[2];
        uint32_t d = h[3];
        uint32_t e = h[4];
        uint32_t f = h[5];
        uint32_t g = h[6];
        uint32_t hh = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t s1 =
                rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = hh + s1 + ch + kRound[i] + w[i];
            const uint32_t s0 =
                rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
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

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64u);
    for (uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            out.push_back(kHex[(word >> static_cast<unsigned>(shift)) & 0xFu]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Canonical JSON helpers
// ---------------------------------------------------------------------------

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8u);
    for (char raw : text) {
        const unsigned char ch = static_cast<unsigned char>(raw);
        switch (ch) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (ch < 0x20u) {
                static constexpr char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(ch >> 4u) & 0xFu]);
                out.push_back(kHex[ch & 0xFu]);
            } else {
                out.push_back(raw);
            }
            break;
        }
    }
    return out;
}

std::string status_class(Status status) noexcept {
    if (status_is_ok(status)) {
        return "OK";
    }
    if (status_is_red(status)) {
        return "RED";
    }
    return "NODATA";
}

// ---------------------------------------------------------------------------
// Quantized container validation
// ---------------------------------------------------------------------------

Status validate_quant_structure(const QuantizedTensor & tensor,
                                uint64_t * elements_out,
                                std::string * reason) {
    const Status status = validate_tensor_desc(tensor.desc, reason);
    if (status != Status::Ok) {
        return status;
    }
    if (!valid_bits(tensor.bits) || !valid_scheme(tensor.scheme) ||
        tensor.block_size == 0u ||
        tensor.block_size > kHardMaxBlockSize) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const uint64_t elements = element_count(tensor.desc);
    const uint64_t blocks = block_count(elements, tensor.block_size);
    if (blocks > kHardMaxBlocks ||
        static_cast<uint64_t>(tensor.num_blocks) != blocks) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    if (static_cast<uint64_t>(tensor.scales.size()) != blocks) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const uint64_t zero_count =
        tensor.scheme == QuantScheme::Asymmetric ? blocks : 0u;
    if (static_cast<uint64_t>(tensor.zeros.size()) != zero_count) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    if (static_cast<uint64_t>(tensor.packed.size()) !=
        packed_bytes(elements, tensor.bits)) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    for (float scale : tensor.scales) {
        if (!std::isfinite(scale) || scale < 0.0f) {
            return fail(Status::NoDataInvalidHeader, reason);
        }
    }
    const int qmax = static_cast<int>(
        tensor.scheme == QuantScheme::Asymmetric
            ? asymmetric_qmax(tensor.bits)
            : symmetric_qmax(tensor.bits));
    for (int32_t zero : tensor.zeros) {
        if (zero < 0 || zero > qmax) {
            return fail(Status::NoDataInvalidHeader, reason);
        }
    }
    if (elements_out != nullptr) {
        *elements_out = elements;
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Jacobi eigen decomposition (deterministic cyclic sweeps)
// ---------------------------------------------------------------------------

void jacobi_eigen(std::vector<double> a, uint32_t n, uint32_t max_sweeps,
                  double tolerance, std::vector<double> * eigenvalues,
                  std::vector<double> * eigenvectors, uint32_t * sweeps_used,
                  bool * converged) {
    std::vector<double> v(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        v[static_cast<size_t>(i) * n + i] = 1.0;
    }
    uint32_t sweeps = 0;
    bool done = (n <= 1u);
    if (n > 1u) {
        for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
            bool rotated = false;
            for (uint32_t p = 0; p + 1u < n; ++p) {
                for (uint32_t q = p + 1u; q < n; ++q) {
                    const size_t pp = static_cast<size_t>(p) * n + p;
                    const size_t qq = static_cast<size_t>(q) * n + q;
                    const size_t pq = static_cast<size_t>(p) * n + q;
                    const double apq = a[pq];
                    if (apq == 0.0) {
                        continue;
                    }
                    const double app = a[pp];
                    const double aqq = a[qq];
                    const double threshold =
                        tolerance * std::sqrt(std::fabs(app * aqq));
                    if (std::fabs(apq) <= threshold) {
                        continue;
                    }
                    rotated = true;
                    const double theta = (aqq - app) / (2.0 * apq);
                    const double sign = theta >= 0.0 ? 1.0 : -1.0;
                    const double t =
                        sign / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                    const double c = 1.0 / std::sqrt(t * t + 1.0);
                    const double s = t * c;
                    // Columns p,q.
                    for (uint32_t k = 0; k < n; ++k) {
                        const size_t kp = static_cast<size_t>(k) * n + p;
                        const size_t kq = static_cast<size_t>(k) * n + q;
                        const double akp = a[kp];
                        const double akq = a[kq];
                        a[kp] = c * akp - s * akq;
                        a[kq] = s * akp + c * akq;
                    }
                    // Rows p,q.
                    for (uint32_t k = 0; k < n; ++k) {
                        const size_t pk = static_cast<size_t>(p) * n + k;
                        const size_t qk = static_cast<size_t>(q) * n + k;
                        const double apk = a[pk];
                        const double aqk = a[qk];
                        a[pk] = c * apk - s * aqk;
                        a[qk] = s * apk + c * aqk;
                    }
                    // Accumulate eigenvectors.
                    for (uint32_t k = 0; k < n; ++k) {
                        const size_t kp = static_cast<size_t>(k) * n + p;
                        const size_t kq = static_cast<size_t>(k) * n + q;
                        const double vkp = v[kp];
                        const double vkq = v[kq];
                        v[kp] = c * vkp - s * vkq;
                        v[kq] = s * vkp + c * vkq;
                    }
                }
            }
            ++sweeps;
            if (!rotated) {
                done = true;
                break;
            }
        }
    }

    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&a, n](uint32_t x, uint32_t y) {
        const double ex = std::max(0.0, a[static_cast<size_t>(x) * n + x]);
        const double ey = std::max(0.0, a[static_cast<size_t>(y) * n + y]);
        if (ex != ey) {
            return ex > ey;
        }
        return x < y;
    });

    eigenvalues->assign(n, 0.0);
    eigenvectors->assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t src = order[c];
        (*eigenvalues)[c] = std::max(0.0, a[static_cast<size_t>(src) * n + src]);
        for (uint32_t i = 0; i < n; ++i) {
            (*eigenvectors)[static_cast<size_t>(i) * n + c] =
                v[static_cast<size_t>(i) * n + src];
        }
    }
    if (sweeps_used != nullptr) {
        *sweeps_used = sweeps;
    }
    if (converged != nullptr) {
        *converged = done;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public: identity and status
// ---------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "SYNTHETIC prototype; classical scalar CPU arithmetic only; no "
           "quantum, plasma or physical-spacetime claim.";
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "Ok";
    case Status::RedErrorBudget:
        return "RedErrorBudget";
    case Status::NoDataEmptyTensor:
        return "NoDataEmptyTensor";
    case Status::NoDataInvalidShape:
        return "NoDataInvalidShape";
    case Status::NoDataShapeOverflow:
        return "NoDataShapeOverflow";
    case Status::NoDataUnsupportedDtype:
        return "NoDataUnsupportedDtype";
    case Status::NoDataNonFinite:
        return "NoDataNonFinite";
    case Status::NoDataInvalidConfig:
        return "NoDataInvalidConfig";
    case Status::NoDataInvalidHeader:
        return "NoDataInvalidHeader";
    case Status::NoDataChecksumMismatch:
        return "NoDataChecksumMismatch";
    case Status::NoDataTruncated:
        return "NoDataTruncated";
    case Status::NoDataOverflow:
        return "NoDataOverflow";
    case Status::NoDataRankOutOfRange:
        return "NoDataRankOutOfRange";
    case Status::NoDataNullBuffer:
        return "NoDataNullBuffer";
    }
    return "NoDataInvalidConfig";
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "OK";
    case Status::RedErrorBudget:
        return "RED:error-budget";
    case Status::NoDataEmptyTensor:
        return "NODATA:empty-tensor";
    case Status::NoDataInvalidShape:
        return "NODATA:invalid-shape";
    case Status::NoDataShapeOverflow:
        return "NODATA:shape-overflow";
    case Status::NoDataUnsupportedDtype:
        return "NODATA:unsupported-dtype";
    case Status::NoDataNonFinite:
        return "NODATA:non-finite";
    case Status::NoDataInvalidConfig:
        return "NODATA:invalid-config";
    case Status::NoDataInvalidHeader:
        return "NODATA:invalid-header";
    case Status::NoDataChecksumMismatch:
        return "NODATA:checksum-mismatch";
    case Status::NoDataTruncated:
        return "NODATA:truncated";
    case Status::NoDataOverflow:
        return "NODATA:overflow";
    case Status::NoDataRankOutOfRange:
        return "NODATA:rank-out-of-range";
    case Status::NoDataNullBuffer:
        return "NODATA:null-buffer";
    }
    return "NODATA:invalid-config";
}

bool status_is_ok(Status status) noexcept { return status == Status::Ok; }
bool status_is_red(Status status) noexcept {
    return status == Status::RedErrorBudget;
}
bool status_is_nodata(Status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}

// ---------------------------------------------------------------------------
// Public: tensor descriptor
// ---------------------------------------------------------------------------

const char * dtype_name(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32:
        return "f32";
    case DType::F16:
        return "f16";
    case DType::BF16:
        return "bf16";
    }
    return "unknown";
}

uint32_t dtype_element_size(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32:
        return 4u;
    case DType::F16:
        return 2u;
    case DType::BF16:
        return 2u;
    }
    return 0u;
}

uint64_t element_count(const TensorDesc & desc) noexcept {
    if (desc.rows == 0u || desc.cols == 0u) {
        return 0u;
    }
    const uint64_t rows = desc.rows;
    const uint64_t cols = desc.cols;
    if (rows > std::numeric_limits<uint64_t>::max() / cols) {
        return std::numeric_limits<uint64_t>::max();
    }
    return rows * cols;
}

Status validate_tensor_desc(const TensorDesc & desc, std::string * reason) {
    if (desc.rows == 0u || desc.cols == 0u) {
        return fail(Status::NoDataEmptyTensor, reason);
    }
    if (!desc.row_major) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    if (desc.dtype != DType::F32) {
        return fail(Status::NoDataUnsupportedDtype, reason);
    }
    const uint64_t elements = element_count(desc);
    if (elements == 0u || elements > kHardMaxElements) {
        return fail(Status::NoDataShapeOverflow, reason);
    }
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Public: block quantization
// ---------------------------------------------------------------------------

const char * scheme_name(QuantScheme scheme) noexcept {
    switch (scheme) {
    case QuantScheme::Symmetric:
        return "symmetric";
    case QuantScheme::Asymmetric:
        return "asymmetric";
    }
    return "unknown";
}

Status quantize(const TensorDesc & desc, const float * data, size_t count,
                const BlockQuantConfig & config, QuantizedTensor * out,
                std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    const Status data_status = validate_data(desc, data, count, reason);
    if (data_status != Status::Ok) {
        return data_status;
    }
    if (!valid_bits(config.bits) || !valid_scheme(config.scheme) ||
        config.block_size == 0u || config.block_size > kHardMaxBlockSize) {
        return fail(Status::NoDataInvalidConfig, reason);
    }

    const uint64_t elements = element_count(desc);
    const uint64_t blocks64 = block_count(elements, config.block_size);
    if (blocks64 == 0u || blocks64 > kHardMaxBlocks) {
        return fail(Status::NoDataShapeOverflow, reason);
    }
    const uint64_t payload64 = packed_bytes(elements, config.bits);
    if (payload64 > kHardMaxEncodedBytes) {
        return fail(Status::NoDataShapeOverflow, reason);
    }

    const uint32_t blocks = static_cast<uint32_t>(blocks64);
    const bool asymmetric = config.scheme == QuantScheme::Asymmetric;
    const uint32_t qmax = asymmetric ? asymmetric_qmax(config.bits)
                                    : symmetric_qmax(config.bits);

    out->desc = desc;
    out->bits = config.bits;
    out->scheme = config.scheme;
    out->block_size = config.block_size;
    out->num_blocks = blocks;
    out->scales.assign(blocks, 0.0f);
    out->zeros.assign(asymmetric ? blocks : 0u, 0);
    out->packed.assign(static_cast<size_t>(payload64), 0u);

    for (uint32_t b = 0; b < blocks; ++b) {
        const uint64_t begin = static_cast<uint64_t>(b) * config.block_size;
        const uint64_t end = std::min(elements, begin + config.block_size);
        float min_value = data[begin];
        float max_value = data[begin];
        for (uint64_t i = begin + 1u; i < end; ++i) {
            min_value = std::min(min_value, data[i]);
            max_value = std::max(max_value, data[i]);
        }

        float scale = 0.0f;
        int32_t zero = 0;
        if (asymmetric) {
            const double lo = static_cast<double>(min_value);
            const double hi = static_cast<double>(max_value);
            const double range = hi - lo;
            if (!std::isfinite(range)) {
                return fail(Status::NoDataOverflow, reason);
            }
            if (range == 0.0) {
                if (hi == 0.0) {
                    scale = 0.0f;
                    zero = 0;
                } else {
                    scale = static_cast<float>(std::fabs(hi) /
                                               static_cast<double>(qmax));
                    zero = hi > 0.0 ? 0 : static_cast<int32_t>(qmax);
                }
            } else {
                const double raw_scale = range / static_cast<double>(qmax);
                if (!(raw_scale > 0.0) || !std::isfinite(raw_scale) ||
                    raw_scale > static_cast<double>(FLT_MAX)) {
                    return fail(Status::NoDataOverflow, reason);
                }
                scale = static_cast<float>(raw_scale);
                double z = std::round(-lo / raw_scale);
                z = std::max(0.0, std::min(static_cast<double>(qmax), z));
                zero = static_cast<int32_t>(z);
                const double low_extent = -static_cast<double>(zero) * raw_scale;
                const double high_extent =
                    static_cast<double>(qmax - zero) * raw_scale;
                if (low_extent < -static_cast<double>(FLT_MAX) ||
                    high_extent > static_cast<double>(FLT_MAX)) {
                    return fail(Status::NoDataOverflow, reason);
                }
            }
        } else {
            const double max_abs = std::max(std::fabs(static_cast<double>(min_value)),
                                            std::fabs(static_cast<double>(max_value)));
            if (!std::isfinite(max_abs)) {
                return fail(Status::NoDataOverflow, reason);
            }
            scale = max_abs == 0.0
                        ? 0.0f
                        : static_cast<float>(max_abs /
                                             static_cast<double>(qmax));
            if (!std::isfinite(scale)) {
                return fail(Status::NoDataOverflow, reason);
            }
        }

        out->scales[b] = scale;
        if (asymmetric) {
            out->zeros[b] = zero;
        }

        for (uint64_t i = begin; i < end; ++i) {
            uint8_t code = 0u;
            if (scale == 0.0f) {
                code = asymmetric
                           ? static_cast<uint8_t>(zero)
                           : (config.bits == 8u ? 0u : 8u);
            } else {
                const double scaled =
                    std::round(static_cast<double>(data[i]) /
                               static_cast<double>(scale));
                if (asymmetric) {
                    double q = scaled + static_cast<double>(zero);
                    q = std::max(0.0, std::min(static_cast<double>(qmax), q));
                    code = static_cast<uint8_t>(q);
                } else {
                    double q = std::max(-static_cast<double>(qmax),
                                        std::min(static_cast<double>(qmax), scaled));
                    const int qi = static_cast<int>(q);
                    if (config.bits == 8u) {
                        code = static_cast<uint8_t>(static_cast<int8_t>(qi));
                    } else {
                        code = static_cast<uint8_t>(qi + 8);
                    }
                }
            }
            const size_t index = static_cast<size_t>(i);
            if (config.bits == 8u) {
                out->packed[index] = code;
            } else {
                const size_t byte = index / 2u;
                if ((index % 2u) == 0u) {
                    out->packed[byte] =
                        static_cast<uint8_t>((out->packed[byte] & 0xF0u) |
                                             (code & 0x0Fu));
                } else {
                    out->packed[byte] =
                        static_cast<uint8_t>((out->packed[byte] & 0x0Fu) |
                                             (static_cast<uint8_t>(code & 0x0Fu)
                                              << 4u));
                }
            }
        }
    }
    return Status::Ok;
}

Status dequantize(const QuantizedTensor & tensor, std::vector<float> * out,
                  std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    uint64_t elements = 0;
    const Status status = validate_quant_structure(tensor, &elements, reason);
    if (status != Status::Ok) {
        return status;
    }
    out->assign(static_cast<size_t>(elements), 0.0f);
    const bool asymmetric = tensor.scheme == QuantScheme::Asymmetric;
    for (uint64_t i = 0; i < elements; ++i) {
        const uint32_t block = static_cast<uint32_t>(i / tensor.block_size);
        const float scale = tensor.scales[block];
        const int32_t zero = asymmetric ? tensor.zeros[block] : 0;
        int value = 0;
        if (tensor.bits == 8u) {
            if (asymmetric) {
                value = static_cast<int>(tensor.packed[static_cast<size_t>(i)]) -
                        static_cast<int>(zero);
            } else {
                value = static_cast<int>(
                    static_cast<int8_t>(tensor.packed[static_cast<size_t>(i)]));
            }
        } else {
            const uint8_t byte = tensor.packed[static_cast<size_t>(i / 2u)];
            const uint32_t nibble =
                (static_cast<uint32_t>(byte) >> ((i % 2u) * 4u)) & 0xFu;
            if (asymmetric) {
                value = static_cast<int>(nibble) - static_cast<int>(zero);
            } else {
                value = static_cast<int>(nibble) - 8;
            }
        }
        const double dequantized =
            static_cast<double>(value) * static_cast<double>(scale);
        if (!std::isfinite(dequantized) ||
            std::fabs(dequantized) > static_cast<double>(FLT_MAX)) {
            return fail(Status::NoDataOverflow, reason);
        }
        (*out)[static_cast<size_t>(i)] = static_cast<float>(dequantized);
    }
    return Status::Ok;
}

uint64_t quantized_encoded_bytes(const QuantizedTensor & tensor) noexcept {
    if (validate_quant_structure(tensor, nullptr, nullptr) != Status::Ok) {
        return 0u;
    }
    uint64_t total = kHeaderBytes;
    uint64_t scales = 0;
    uint64_t zeros = 0;
    if (mul_overflow_u64(static_cast<uint64_t>(tensor.scales.size()), 4u,
                         &scales) ||
        mul_overflow_u64(static_cast<uint64_t>(tensor.zeros.size()), 4u,
                         &zeros) ||
        add_overflow_u64(total, scales, &total) ||
        add_overflow_u64(total, zeros, &total) ||
        add_overflow_u64(total, static_cast<uint64_t>(tensor.packed.size()),
                         &total)) {
        return 0u;
    }
    return total;
}

MemoryReport quantized_memory(const QuantizedTensor & tensor) noexcept {
    MemoryReport report;
    const uint64_t elements = element_count(tensor.desc);
    report.raw_bytes = elements * 4u;
    report.compressed_bytes = quantized_encoded_bytes(tensor);
    if (report.raw_bytes != 0u) {
        report.ratio = static_cast<double>(report.compressed_bytes) /
                       static_cast<double>(report.raw_bytes);
        report.bits_per_weight =
            static_cast<double>(report.compressed_bytes) * 8.0 /
            static_cast<double>(elements);
    }
    return report;
}

Status serialize_quantized(const QuantizedTensor & tensor,
                           std::vector<uint8_t> * out,
                           std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    const Status status = validate_quant_structure(tensor, nullptr, reason);
    if (status != Status::Ok) {
        return status;
    }

    std::vector<uint8_t> data;
    const uint64_t total = quantized_encoded_bytes(tensor);
    if (total == 0u) {
        return fail(Status::NoDataShapeOverflow, reason);
    }
    data.reserve(static_cast<size_t>(total - kHeaderBytes));
    for (float scale : tensor.scales) {
        append_u32(data, float_bits(scale));
    }
    for (int32_t zero : tensor.zeros) {
        append_u32(data, static_cast<uint32_t>(zero));
    }
    data.insert(data.end(), tensor.packed.begin(), tensor.packed.end());

    std::array<uint8_t, kHeaderBytes> header{};
    header[0] = 'C';
    header[1] = 'Y';
    header[2] = 'W';
    header[3] = 'C';
    put_u16(header.data() + 4, static_cast<uint16_t>(kSchemaVersion));
    put_u16(header.data() + 6, 1u); // codec kind: block quantization
    put_u16(header.data() + 8, static_cast<uint16_t>(tensor.desc.dtype));
    put_u16(header.data() + 10, static_cast<uint16_t>(tensor.bits));
    put_u16(header.data() + 12, static_cast<uint16_t>(tensor.scheme));
    put_u16(header.data() + 14, tensor.desc.row_major ? 1u : 0u);
    put_u32(header.data() + 16, tensor.desc.rows);
    put_u32(header.data() + 20, tensor.desc.cols);
    put_u32(header.data() + 24, tensor.block_size);
    put_u32(header.data() + 28, tensor.num_blocks);
    put_u64(header.data() + 32, static_cast<uint64_t>(tensor.packed.size()));
    put_u64(header.data() + 40, static_cast<uint64_t>(tensor.scales.size()) * 4u);
    put_u64(header.data() + 48, static_cast<uint64_t>(tensor.zeros.size()) * 4u);
    put_u32(header.data() + 56,
            crc32_bytes(header.data(), static_cast<size_t>(56)));
    put_u32(header.data() + 60,
            crc32_bytes(data.data(), data.size()));

    out->clear();
    out->reserve(static_cast<size_t>(total));
    out->insert(out->end(), header.begin(), header.end());
    out->insert(out->end(), data.begin(), data.end());
    return Status::Ok;
}

Status parse_quantized(const uint8_t * bytes, size_t size,
                       QuantizedTensor * out, std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (bytes == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (size < kHeaderBytes) {
        return fail(Status::NoDataTruncated, reason);
    }
    if (bytes[0] != 'C' || bytes[1] != 'Y' || bytes[2] != 'W' ||
        bytes[3] != 'C') {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    if (get_u16(bytes + 4) != kSchemaVersion || get_u16(bytes + 6) != 1u) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const uint16_t flags = get_u16(bytes + 14);
    if ((flags & 1u) == 0u || (flags & ~static_cast<uint16_t>(1u)) != 0u) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const uint16_t dtype_raw = get_u16(bytes + 8);
    const uint16_t bits_raw = get_u16(bytes + 10);
    const uint16_t scheme_raw = get_u16(bytes + 12);
    const uint32_t rows = get_u32(bytes + 16);
    const uint32_t cols = get_u32(bytes + 20);
    const uint32_t block_size = get_u32(bytes + 24);
    const uint32_t num_blocks = get_u32(bytes + 28);
    const uint64_t payload_bytes = get_u64(bytes + 32);
    const uint64_t scales_bytes = get_u64(bytes + 40);
    const uint64_t zeros_bytes = get_u64(bytes + 48);
    const uint32_t header_crc = get_u32(bytes + 56);
    const uint32_t data_crc = get_u32(bytes + 60);

    uint64_t expected = kHeaderBytes;
    if (add_overflow_u64(expected, scales_bytes, &expected) ||
        add_overflow_u64(expected, zeros_bytes, &expected) ||
        add_overflow_u64(expected, payload_bytes, &expected) ||
        expected > kHardMaxEncodedBytes) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    if (static_cast<uint64_t>(size) < expected) {
        return fail(Status::NoDataTruncated, reason);
    }
    if (static_cast<uint64_t>(size) > expected) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    if (crc32_bytes(bytes, static_cast<size_t>(56)) != header_crc) {
        return fail(Status::NoDataChecksumMismatch, reason);
    }
    if (crc32_bytes(bytes + kHeaderBytes,
                    static_cast<size_t>(expected - kHeaderBytes)) !=
        data_crc) {
        return fail(Status::NoDataChecksumMismatch, reason);
    }

    TensorDesc desc;
    desc.rows = rows;
    desc.cols = cols;
    desc.row_major = true;
    desc.dtype = static_cast<DType>(dtype_raw);
    const Status desc_status = validate_tensor_desc(desc, reason);
    if (desc_status != Status::Ok) {
        return desc_status;
    }
    if (!valid_bits(bits_raw) || !valid_scheme(static_cast<QuantScheme>(scheme_raw)) ||
        block_size == 0u || block_size > kHardMaxBlockSize) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    const uint64_t elements = element_count(desc);
    const uint64_t blocks = block_count(elements, block_size);
    if (blocks > kHardMaxBlocks || static_cast<uint64_t>(num_blocks) != blocks ||
        scales_bytes != blocks * 4u ||
        zeros_bytes !=
            (static_cast<QuantScheme>(scheme_raw) == QuantScheme::Asymmetric
                 ? blocks * 4u
                 : 0u) ||
        payload_bytes != packed_bytes(elements, bits_raw)) {
        return fail(Status::NoDataInvalidHeader, reason);
    }

    QuantizedTensor parsed;
    parsed.desc = desc;
    parsed.bits = bits_raw;
    parsed.scheme = static_cast<QuantScheme>(scheme_raw);
    parsed.block_size = block_size;
    parsed.num_blocks = num_blocks;
    parsed.scales.assign(static_cast<size_t>(blocks), 0.0f);
    parsed.zeros.assign(
        parsed.scheme == QuantScheme::Asymmetric ? static_cast<size_t>(blocks)
                                                : 0u,
        0);
    parsed.packed.assign(static_cast<size_t>(payload_bytes), 0u);

    size_t offset = kHeaderBytes;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        parsed.scales[b] = bits_float(get_u32(bytes + offset));
        offset += 4u;
    }
    const uint32_t qmax =
        parsed.scheme == QuantScheme::Asymmetric
            ? asymmetric_qmax(parsed.bits)
            : symmetric_qmax(parsed.bits);
    for (uint32_t b = 0; b < parsed.zeros.size(); ++b) {
        const uint32_t raw = get_u32(bytes + offset);
        offset += 4u;
        if (raw > qmax) {
            return fail(Status::NoDataInvalidHeader, reason);
        }
        parsed.zeros[b] = static_cast<int32_t>(raw);
    }
    if (payload_bytes != 0u) {
        std::memcpy(parsed.packed.data(), bytes + offset,
                    static_cast<size_t>(payload_bytes));
    }

    const Status structure =
        validate_quant_structure(parsed, nullptr, reason);
    if (structure != Status::Ok) {
        return structure;
    }
    *out = std::move(parsed);
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Public: error metrics
// ---------------------------------------------------------------------------

Status compute_error_metrics(const float * reference, const float * approx,
                             size_t count, ErrorMetrics * out,
                             std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (count != 0u && (reference == nullptr || approx == nullptr)) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    double ref_sq = 0.0;
    double err_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(reference[i]) || !std::isfinite(approx[i])) {
            return fail(Status::NoDataNonFinite, reason);
        }
        const double r = static_cast<double>(reference[i]);
        const double d = static_cast<double>(approx[i]) - r;
        ref_sq += r * r;
        err_sq += d * d;
        abs_sum += std::fabs(d);
        max_abs = std::max(max_abs, std::fabs(d));
    }
    ErrorMetrics metrics;
    metrics.compared = count;
    metrics.relative_frobenius =
        ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq)
                     : (err_sq == 0.0 ? 0.0 : 1.0);
    metrics.rmse = count != 0u ? std::sqrt(err_sq / static_cast<double>(count)) : 0.0;
    metrics.mae = count != 0u ? abs_sum / static_cast<double>(count) : 0.0;
    metrics.max_abs = max_abs;
    metrics.finite = std::isfinite(metrics.relative_frobenius) &&
                     std::isfinite(metrics.rmse) &&
                     std::isfinite(metrics.mae) && std::isfinite(metrics.max_abs);
    if (!metrics.finite) {
        return fail(Status::NoDataOverflow, reason);
    }
    *out = metrics;
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Public: low-rank approximation
// ---------------------------------------------------------------------------

Status select_rank(const std::vector<double> & singular_values,
                   uint32_t max_rank, double error_budget, uint32_t * rank,
                   double * relative_frobenius_error,
                   std::string * reason) {
    if (rank == nullptr || relative_frobenius_error == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    if (max_rank == 0u ||
        static_cast<uint64_t>(max_rank) > singular_values.size()) {
        return fail(Status::NoDataRankOutOfRange, reason);
    }
    if (!std::isfinite(error_budget) || error_budget < 0.0 ||
        error_budget > 1.0) {
        return fail(Status::NoDataInvalidConfig, reason);
    }
    double total = 0.0;
    for (double value : singular_values) {
        if (!std::isfinite(value)) {
            return fail(Status::NoDataNonFinite, reason);
        }
        if (value < 0.0) {
            return fail(Status::NoDataInvalidConfig, reason);
        }
        total += value * value;
    }
    double remaining = total;
    for (uint32_t r = 0; r <= max_rank; ++r) {
        const double error =
            total > 0.0 ? std::sqrt(std::max(0.0, remaining) / total) : 0.0;
        if (error <= error_budget) {
            *rank = r;
            *relative_frobenius_error = error;
            return Status::Ok;
        }
        if (r < max_rank) {
            remaining -= singular_values[r] * singular_values[r];
            remaining = std::max(0.0, remaining);
        }
    }
    *rank = max_rank;
    *relative_frobenius_error =
        total > 0.0 ? std::sqrt(std::max(0.0, remaining) / total) : 0.0;
    return fail(Status::RedErrorBudget, reason);
}

Status low_rank_approximate(const TensorDesc & desc, const float * data,
                            size_t count, const LowRankConfig & config,
                            LowRankApprox * out, std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    LowRankApprox result;
    result.desc = desc;
    result.max_rank_requested = config.max_rank;
    result.error_budget = config.error_budget;

    const Status data_status = validate_data(desc, data, count, reason);
    if (data_status != Status::Ok) {
        result.status = data_status;
        result.reason = status_token(data_status);
        *out = std::move(result);
        return data_status;
    }
    if (config.max_rank == 0u || config.max_rank > kHardMaxRank) {
        const Status status = fail(Status::NoDataInvalidConfig, reason);
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    if (!std::isfinite(config.error_budget) || config.error_budget < 0.0 ||
        config.error_budget > 1.0 || config.max_sweeps == 0u ||
        config.max_sweeps > 200u || !std::isfinite(config.jacobi_tolerance) ||
        config.jacobi_tolerance <= 0.0) {
        const Status status = fail(Status::NoDataInvalidConfig, reason);
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }

    const uint32_t rows = desc.rows;
    const uint32_t cols = desc.cols;
    const uint32_t k = std::min(rows, cols);
    if (k > kHardMaxRank) {
        const Status status = fail(Status::NoDataRankOutOfRange, reason);
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    const uint32_t max_rank = std::min(config.max_rank, k);

    // Gram matrix of the smaller dimension: A^T A when rows >= cols, else A A^T.
    std::vector<double> gram(static_cast<size_t>(k) * k, 0.0);
    if (rows >= cols) {
        for (uint32_t i = 0; i < rows; ++i) {
            const float * row = data + static_cast<size_t>(i) * cols;
            for (uint32_t j1 = 0; j1 < cols; ++j1) {
                const double a1 = row[j1];
                if (a1 == 0.0) {
                    continue;
                }
                for (uint32_t j2 = j1; j2 < cols; ++j2) {
                    gram[static_cast<size_t>(j1) * k + j2] += a1 * row[j2];
                }
            }
        }
        for (uint32_t j1 = 0; j1 < cols; ++j1) {
            for (uint32_t j2 = 0; j2 < j1; ++j2) {
                gram[static_cast<size_t>(j1) * k + j2] =
                    gram[static_cast<size_t>(j2) * k + j1];
            }
        }
    } else {
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i1 = 0; i1 < rows; ++i1) {
                const double a1 = data[static_cast<size_t>(i1) * cols + j];
                if (a1 == 0.0) {
                    continue;
                }
                for (uint32_t i2 = i1; i2 < rows; ++i2) {
                    gram[static_cast<size_t>(i1) * k + i2] +=
                        a1 * data[static_cast<size_t>(i2) * cols + j];
                }
            }
        }
        for (uint32_t i1 = 0; i1 < rows; ++i1) {
            for (uint32_t i2 = 0; i2 < i1; ++i2) {
                gram[static_cast<size_t>(i1) * k + i2] =
                    gram[static_cast<size_t>(i2) * k + i1];
            }
        }
    }

    std::vector<double> eigenvalues;
    std::vector<double> eigenvectors;
    uint32_t sweeps = 0;
    bool converged = false;
    jacobi_eigen(gram, k, config.max_sweeps, config.jacobi_tolerance,
                 &eigenvalues, &eigenvectors, &sweeps, &converged);

    std::vector<double> singular_values(k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        singular_values[i] = std::sqrt(std::max(0.0, eigenvalues[i]));
    }
    uint32_t rank = 0;
    double selected_error = 0.0;
    const Status rank_status =
        select_rank(singular_values, max_rank, config.error_budget, &rank,
                    &selected_error, reason);

    result.rank = rank;
    result.singular_values = singular_values;
    result.sweeps_used = sweeps;
    result.converged = converged;
    result.status = rank_status;
    result.reason = status_token(rank_status);
    result.budget_met = rank_status == Status::Ok;
    result.u.assign(static_cast<size_t>(rows) * rank, 0.0f);
    result.vt.assign(static_cast<size_t>(rank) * cols, 0.0f);

    for (uint32_t c = 0; c < rank; ++c) {
        const double sigma = singular_values[c];
        if (!(sigma > 0.0)) {
            continue;
        }
        if (rows >= cols) {
            for (uint32_t j = 0; j < cols; ++j) {
                result.vt[static_cast<size_t>(c) * cols + j] =
                    static_cast<float>(eigenvectors[static_cast<size_t>(j) * k + c]);
            }
            for (uint32_t i = 0; i < rows; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < cols; ++j) {
                    acc += static_cast<double>(data[static_cast<size_t>(i) * cols + j]) *
                           eigenvectors[static_cast<size_t>(j) * k + c];
                }
                result.u[static_cast<size_t>(i) * rank + c] =
                    static_cast<float>(acc / sigma);
            }
        } else {
            for (uint32_t i = 0; i < rows; ++i) {
                result.u[static_cast<size_t>(i) * rank + c] =
                    static_cast<float>(eigenvectors[static_cast<size_t>(i) * k + c]);
            }
            for (uint32_t j = 0; j < cols; ++j) {
                double acc = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    acc += static_cast<double>(data[static_cast<size_t>(i) * cols + j]) *
                           eigenvectors[static_cast<size_t>(i) * k + c];
                }
                result.vt[static_cast<size_t>(c) * cols + j] =
                    static_cast<float>(acc / sigma);
            }
        }

        // Deterministic sign convention: largest-magnitude component positive.
        uint32_t pivot = 0;
        double pivot_mag = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double mag = std::fabs(
                static_cast<double>(result.u[static_cast<size_t>(i) * rank + c]));
            if (mag > pivot_mag) {
                pivot_mag = mag;
                pivot = i;
            }
        }
        double sign_value =
            static_cast<double>(result.u[static_cast<size_t>(pivot) * rank + c]);
        if (pivot_mag == 0.0) {
            for (uint32_t j = 0; j < cols; ++j) {
                const double mag = std::fabs(
                    static_cast<double>(result.vt[static_cast<size_t>(c) * cols + j]));
                if (mag > pivot_mag) {
                    pivot_mag = mag;
                    sign_value =
                        static_cast<double>(result.vt[static_cast<size_t>(c) * cols + j]);
                }
            }
        }
        if (sign_value < 0.0) {
            for (uint32_t i = 0; i < rows; ++i) {
                result.u[static_cast<size_t>(i) * rank + c] =
                    -result.u[static_cast<size_t>(i) * rank + c];
            }
            for (uint32_t j = 0; j < cols; ++j) {
                result.vt[static_cast<size_t>(c) * cols + j] =
                    -result.vt[static_cast<size_t>(c) * cols + j];
            }
        }
    }

    std::vector<float> reconstruction;
    const Status reconstruction_status =
        reconstruct_low_rank(result, &reconstruction, reason);
    if (reconstruction_status != Status::Ok) {
        result.status = reconstruction_status;
        result.reason = status_token(reconstruction_status);
        *out = std::move(result);
        return reconstruction_status;
    }
    const Status metrics_status =
        compute_error_metrics(data, reconstruction.data(), count,
                              &result.metrics, reason);
    if (metrics_status != Status::Ok) {
        result.status = metrics_status;
        result.reason = status_token(metrics_status);
        *out = std::move(result);
        return metrics_status;
    }
    *out = std::move(result);
    return rank_status;
}

Status reconstruct_low_rank(const LowRankApprox & approx,
                            std::vector<float> * out,
                            std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    const Status status = validate_tensor_desc(approx.desc, reason);
    if (status != Status::Ok) {
        return status;
    }
    const uint64_t rows = approx.desc.rows;
    const uint64_t cols = approx.desc.cols;
    const uint64_t elements = rows * cols;
    const uint64_t rank = approx.rank;
    if (rank > std::min(rows, cols)) {
        return fail(Status::NoDataRankOutOfRange, reason);
    }
    if (approx.u.size() != static_cast<size_t>(rows * rank) ||
        approx.vt.size() != static_cast<size_t>(rank * cols) ||
        approx.singular_values.size() < rank) {
        return fail(Status::NoDataInvalidHeader, reason);
    }
    for (uint64_t c = 0; c < rank; ++c) {
        const double sigma = approx.singular_values[static_cast<size_t>(c)];
        if (!std::isfinite(sigma) || sigma < 0.0) {
            return fail(Status::NoDataInvalidHeader, reason);
        }
    }
    out->assign(static_cast<size_t>(elements), 0.0f);
    for (uint64_t i = 0; i < rows; ++i) {
        for (uint64_t j = 0; j < cols; ++j) {
            double acc = 0.0;
            for (uint64_t c = 0; c < rank; ++c) {
                acc += static_cast<double>(
                           approx.u[static_cast<size_t>(i * rank + c)]) *
                       approx.singular_values[static_cast<size_t>(c)] *
                       static_cast<double>(
                           approx.vt[static_cast<size_t>(c * cols + j)]);
            }
            if (!std::isfinite(acc) ||
                std::fabs(acc) > static_cast<double>(FLT_MAX)) {
                return fail(Status::NoDataOverflow, reason);
            }
            (*out)[static_cast<size_t>(i * cols + j)] = static_cast<float>(acc);
        }
    }
    return Status::Ok;
}

MemoryReport low_rank_memory(const LowRankApprox & approx) noexcept {
    MemoryReport report;
    const uint64_t elements = element_count(approx.desc);
    report.raw_bytes = elements * 4u;
    const uint64_t rank = approx.rank;
    uint64_t factor_elements = 0;
    if (rank <= std::min<uint64_t>(approx.desc.rows, approx.desc.cols) &&
        !mul_overflow_u64(rank,
                          static_cast<uint64_t>(approx.desc.rows) +
                              approx.desc.cols + 1u,
                          &factor_elements) &&
        !mul_overflow_u64(factor_elements, 4u, &factor_elements)) {
        report.compressed_bytes = kHeaderBytes + factor_elements;
    }
    if (report.raw_bytes != 0u) {
        report.ratio = static_cast<double>(report.compressed_bytes) /
                       static_cast<double>(report.raw_bytes);
        report.bits_per_weight =
            static_cast<double>(report.compressed_bytes) * 8.0 /
            static_cast<double>(elements);
    }
    return report;
}

// ---------------------------------------------------------------------------
// Public: comparison
// ---------------------------------------------------------------------------

Status compare_low_rank_plus_quant_vs_baseline(
    const TensorDesc & desc, const float * data, size_t count,
    const BlockQuantConfig & baseline_config, const LowRankConfig & low_rank_config,
    CodecComparison * out, std::string * reason) {
    if (out == nullptr) {
        return fail(Status::NoDataNullBuffer, reason);
    }
    CodecComparison result;
    const Status data_status = validate_data(desc, data, count, reason);
    if (data_status != Status::Ok) {
        result.status = data_status;
        result.reason = status_token(data_status);
        *out = std::move(result);
        return data_status;
    }

    // Baseline: direct block quantization of the full matrix.
    Status status = quantize(desc, data, count, baseline_config,
                             &result.baseline_quantized, reason);
    if (status != Status::Ok) {
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    std::vector<float> baseline_reconstruction;
    status = dequantize(result.baseline_quantized, &baseline_reconstruction,
                        reason);
    if (status != Status::Ok) {
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    status = compute_error_metrics(data, baseline_reconstruction.data(), count,
                                   &result.baseline_error, reason);
    if (status != Status::Ok) {
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    result.baseline_memory = quantized_memory(result.baseline_quantized);

    // Rank-r part with deterministic rank/error selection.
    status = low_rank_approximate(desc, data, count, low_rank_config,
                                  &result.low_rank, reason);
    if (status != Status::Ok && status != Status::RedErrorBudget) {
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    const Status rank_status = status;
    const uint32_t rows = desc.rows;
    const uint32_t cols = desc.cols;
    const uint32_t rank = result.low_rank.rank;

    std::vector<float> hybrid_reconstruction(static_cast<size_t>(rows) * cols,
                                            0.0f);
    uint64_t hybrid_bytes = 8u; // rank/layout index for the factor pair.
    if (rank != 0u) {
        // Fold singular values into U so only two quantized factors remain.
        std::vector<float> u_folded(static_cast<size_t>(rows) * rank, 0.0f);
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t c = 0; c < rank; ++c) {
                const double value =
                    static_cast<double>(
                        result.low_rank.u[static_cast<size_t>(i) * rank + c]) *
                    result.low_rank.singular_values[c];
                if (!std::isfinite(value) ||
                    std::fabs(value) > static_cast<double>(FLT_MAX)) {
                    result.status = Status::NoDataOverflow;
                    result.reason = status_token(Status::NoDataOverflow);
                    *out = std::move(result);
                    return Status::NoDataOverflow;
                }
                u_folded[static_cast<size_t>(i) * rank + c] =
                    static_cast<float>(value);
            }
        }
        const TensorDesc u_desc{rows, rank, DType::F32, true};
        const TensorDesc vt_desc{rank, cols, DType::F32, true};
        status = quantize(u_desc, u_folded.data(), u_folded.size(),
                          baseline_config, &result.factor_u_quantized, reason);
        if (status != Status::Ok) {
            result.status = status;
            result.reason = status_token(status);
            *out = std::move(result);
            return status;
        }
        status = quantize(vt_desc, result.low_rank.vt.data(),
                          result.low_rank.vt.size(), baseline_config,
                          &result.factor_vt_quantized, reason);
        if (status != Status::Ok) {
            result.status = status;
            result.reason = status_token(status);
            *out = std::move(result);
            return status;
        }
        std::vector<float> u_dequantized;
        std::vector<float> vt_dequantized;
        status = dequantize(result.factor_u_quantized, &u_dequantized, reason);
        if (status != Status::Ok) {
            result.status = status;
            result.reason = status_token(status);
            *out = std::move(result);
            return status;
        }
        status =
            dequantize(result.factor_vt_quantized, &vt_dequantized, reason);
        if (status != Status::Ok) {
            result.status = status;
            result.reason = status_token(status);
            *out = std::move(result);
            return status;
        }
        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t j = 0; j < cols; ++j) {
                double acc = 0.0;
                for (uint32_t c = 0; c < rank; ++c) {
                    acc += static_cast<double>(
                               u_dequantized[static_cast<size_t>(i) * rank + c]) *
                           static_cast<double>(
                               vt_dequantized[static_cast<size_t>(c) * cols + j]);
                }
                if (!std::isfinite(acc) ||
                    std::fabs(acc) > static_cast<double>(FLT_MAX)) {
                    result.status = Status::NoDataOverflow;
                    result.reason = status_token(Status::NoDataOverflow);
                    *out = std::move(result);
                    return Status::NoDataOverflow;
                }
                hybrid_reconstruction[static_cast<size_t>(i) * cols + j] =
                    static_cast<float>(acc);
            }
        }
        hybrid_bytes += quantized_memory(result.factor_u_quantized).compressed_bytes;
        hybrid_bytes +=
            quantized_memory(result.factor_vt_quantized).compressed_bytes;
    }

    status = compute_error_metrics(data, hybrid_reconstruction.data(), count,
                                   &result.hybrid_error, reason);
    if (status != Status::Ok) {
        result.status = status;
        result.reason = status_token(status);
        *out = std::move(result);
        return status;
    }
    result.hybrid_memory.raw_bytes = static_cast<uint64_t>(rows) * cols * 4u;
    result.hybrid_memory.compressed_bytes = hybrid_bytes;
    if (result.hybrid_memory.raw_bytes != 0u) {
        result.hybrid_memory.ratio =
            static_cast<double>(hybrid_bytes) /
            static_cast<double>(result.hybrid_memory.raw_bytes);
        result.hybrid_memory.bits_per_weight =
            static_cast<double>(hybrid_bytes) * 8.0 /
            static_cast<double>(result.hybrid_memory.raw_bytes / 4u);
    }
    result.hybrid_beats_baseline_error =
        result.hybrid_error.relative_frobenius <=
        result.baseline_error.relative_frobenius + 1.0e-12;
    result.hybrid_beats_baseline_memory =
        result.hybrid_memory.compressed_bytes <=
        result.baseline_memory.compressed_bytes;
    result.status = rank_status;
    result.reason = status_token(rank_status);
    *out = std::move(result);
    return rank_status;
}

// ---------------------------------------------------------------------------
// Public: receipts
// ---------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) { return sha256_hex_impl(data); }

std::string tensor_sha256(const TensorDesc & desc, const float * data,
                          size_t count) {
    std::string preimage;
    preimage.reserve(96u + count * 4u);
    preimage += "cyber_llama.weight_codec.tensor.v1\n";
    preimage += dtype_name(desc.dtype);
    preimage += '\n';
    preimage += std::to_string(desc.rows);
    preimage += 'x';
    preimage += std::to_string(desc.cols);
    preimage += desc.row_major ? "\nrow-major\n" : "\ncol-major\n";
    const size_t usable = data == nullptr ? 0u : count;
    for (size_t i = 0; i < usable; ++i) {
        const uint32_t bits = float_bits(data[i]);
        preimage.push_back(static_cast<char>(bits & 0xFFu));
        preimage.push_back(static_cast<char>((bits >> 8u) & 0xFFu));
        preimage.push_back(static_cast<char>((bits >> 16u) & 0xFFu));
        preimage.push_back(static_cast<char>((bits >> 24u) & 0xFFu));
    }
    return sha256_hex(preimage);
}

std::string canonical_receipt_json(const Receipt & receipt) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17);
    os << '{';
    os << "\"schema_version\":" << receipt.schema_version;
    os << ",\"synthetic\":" << (receipt.synthetic ? "true" : "false");
    os << ",\"execution_class\":\"" << json_escape(receipt.execution_class)
       << '"';
    os << ",\"operation\":\"" << json_escape(receipt.operation) << '"';
    os << ",\"dtype\":\"" << dtype_name(receipt.desc.dtype) << '"';
    os << ",\"rows\":" << receipt.desc.rows;
    os << ",\"cols\":" << receipt.desc.cols;
    os << ",\"layout\":\""
       << (receipt.desc.row_major ? "row-major" : "col-major") << '"';
    os << ",\"status\":\"" << status_class(receipt.status) << '"';
    os << ",\"reason\":\"" << json_escape(receipt.reason) << '"';
    os << ",\"bits\":" << receipt.bits;
    os << ",\"scheme\":\"" << scheme_name(receipt.scheme) << '"';
    os << ",\"block_size\":" << receipt.block_size;
    os << ",\"rank\":" << receipt.rank;
    os << ",\"sweeps\":" << receipt.sweeps;
    os << ",\"compared\":" << receipt.compared;
    os << ",\"relative_frobenius\":" << receipt.relative_frobenius;
    os << ",\"rmse\":" << receipt.rmse;
    os << ",\"mae\":" << receipt.mae;
    os << ",\"max_abs\":" << receipt.max_abs;
    os << ",\"raw_bytes\":" << receipt.raw_bytes;
    os << ",\"compressed_bytes\":" << receipt.compressed_bytes;
    os << ",\"memory_ratio\":" << receipt.memory_ratio;
    os << ",\"bits_per_weight\":" << receipt.bits_per_weight;
    os << ",\"control_relative_frobenius\":"
       << receipt.control_relative_frobenius;
    os << ",\"control_compressed_bytes\":" << receipt.control_compressed_bytes;
    os << ",\"input_sha256\":\"" << json_escape(receipt.input_sha256) << '"';
    os << '}';
    return os.str();
}

std::string compute_receipt_sha256(const Receipt & receipt) {
    return sha256_hex(canonical_receipt_json(receipt));
}

bool verify_receipt(const Receipt & receipt, std::string * error) {
    auto reject = [error](const char * message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (receipt.schema_version != kSchemaVersion) {
        return reject("receipt schema version mismatch");
    }
    if (receipt.reason != status_token(receipt.status)) {
        return reject("receipt reason does not match status");
    }
    if (receipt.input_sha256.size() != 64u) {
        return reject("receipt input digest is not 64 hex characters");
    }
    for (char ch : receipt.input_sha256) {
        const bool hex = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
        if (!hex) {
            return reject("receipt input digest is not lowercase hex");
        }
    }
    const double numbers[] = {
        receipt.relative_frobenius, receipt.rmse,   receipt.mae,
        receipt.max_abs,           receipt.memory_ratio,
        receipt.bits_per_weight,   receipt.control_relative_frobenius,
    };
    for (double value : numbers) {
        if (!std::isfinite(value)) {
            return reject("receipt contains a non-finite number");
        }
    }
    if (receipt.receipt_sha256.size() != 64u) {
        return reject("receipt digest is not 64 hex characters");
    }
    if (receipt.receipt_sha256 != compute_receipt_sha256(receipt)) {
        return reject("receipt digest mismatch");
    }
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

Receipt build_quant_receipt(const TensorDesc & desc, const float * data,
                            size_t count, const BlockQuantConfig & config,
                            const QuantizedTensor & quantized,
                            const std::vector<float> & dequantized) {
    Receipt receipt;
    receipt.operation = "quantize-roundtrip";
    receipt.desc = desc;
    receipt.status = Status::Ok;
    receipt.reason = status_token(Status::Ok);
    receipt.bits = config.bits;
    receipt.scheme = config.scheme;
    receipt.block_size = config.block_size;
    if (dequantized.size() == count && count != 0u) {
        ErrorMetrics metrics;
        if (compute_error_metrics(data, dequantized.data(), count, &metrics,
                                  nullptr) == Status::Ok) {
            receipt.compared = metrics.compared;
            receipt.relative_frobenius = metrics.relative_frobenius;
            receipt.rmse = metrics.rmse;
            receipt.mae = metrics.mae;
            receipt.max_abs = metrics.max_abs;
        }
    }
    const MemoryReport memory = quantized_memory(quantized);
    receipt.raw_bytes = memory.raw_bytes;
    receipt.compressed_bytes = memory.compressed_bytes;
    receipt.memory_ratio = memory.ratio;
    receipt.bits_per_weight = memory.bits_per_weight;
    receipt.input_sha256 = tensor_sha256(desc, data, count);
    receipt.receipt_sha256 = compute_receipt_sha256(receipt);
    return receipt;
}

Receipt build_low_rank_receipt(const TensorDesc & desc, const float * data,
                              size_t count, const LowRankConfig & config,
                              const LowRankApprox & approx) {
    (void)config;
    Receipt receipt;
    receipt.operation = "low-rank-approx";
    receipt.desc = desc;
    receipt.status = approx.status;
    receipt.reason = status_token(approx.status);
    receipt.rank = approx.rank;
    receipt.sweeps = approx.sweeps_used;
    receipt.compared = approx.metrics.compared;
    receipt.relative_frobenius = approx.metrics.relative_frobenius;
    receipt.rmse = approx.metrics.rmse;
    receipt.mae = approx.metrics.mae;
    receipt.max_abs = approx.metrics.max_abs;
    const MemoryReport memory = low_rank_memory(approx);
    receipt.raw_bytes = memory.raw_bytes;
    receipt.compressed_bytes = memory.compressed_bytes;
    receipt.memory_ratio = memory.ratio;
    receipt.bits_per_weight = memory.bits_per_weight;
    receipt.input_sha256 = tensor_sha256(desc, data, count);
    receipt.receipt_sha256 = compute_receipt_sha256(receipt);
    return receipt;
}

Receipt build_comparison_receipt(const TensorDesc & desc, const float * data,
                                 size_t count,
                                 const BlockQuantConfig & baseline_config,
                                 const LowRankConfig & low_rank_config,
                                 const CodecComparison & comparison) {
    (void)low_rank_config;
    Receipt receipt;
    receipt.operation = "int8-plus-rank-vs-baseline";
    receipt.desc = desc;
    receipt.status = comparison.status;
    receipt.reason = status_token(comparison.status);
    receipt.bits = baseline_config.bits;
    receipt.scheme = baseline_config.scheme;
    receipt.block_size = baseline_config.block_size;
    receipt.rank = comparison.low_rank.rank;
    receipt.sweeps = comparison.low_rank.sweeps_used;
    receipt.compared = comparison.hybrid_error.compared;
    receipt.relative_frobenius = comparison.hybrid_error.relative_frobenius;
    receipt.rmse = comparison.hybrid_error.rmse;
    receipt.mae = comparison.hybrid_error.mae;
    receipt.max_abs = comparison.hybrid_error.max_abs;
    receipt.raw_bytes = comparison.hybrid_memory.raw_bytes;
    receipt.compressed_bytes = comparison.hybrid_memory.compressed_bytes;
    receipt.memory_ratio = comparison.hybrid_memory.ratio;
    receipt.bits_per_weight = comparison.hybrid_memory.bits_per_weight;
    receipt.control_relative_frobenius =
        comparison.baseline_error.relative_frobenius;
    receipt.control_compressed_bytes = comparison.baseline_memory.compressed_bytes;
    receipt.input_sha256 = tensor_sha256(desc, data, count);
    receipt.receipt_sha256 = compute_receipt_sha256(receipt);
    return receipt;
}

} // namespace weight_codec
} // namespace cyber_llama
