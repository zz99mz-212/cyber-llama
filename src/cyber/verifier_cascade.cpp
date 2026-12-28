// Clean-room deterministic verifier / judge cascade (R152 prototype).
// Classical CPU scalar arithmetic only; no quantum algorithm or speedup claim.
// See include/cyber_llama/verifier_cascade.hpp for the full contract.

#include "cyber_llama/verifier_cascade.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace verifier_cascade {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kEps = 1.0e-12;

bool finite(double v) noexcept { return std::isfinite(v); }

void set_detail(std::string * detail, const char * token) {
    if (detail != nullptr) *detail = token;
}

// ---- self-contained SHA-256 (FIPS 180-4), lowercase hex ---------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0u;
        if (buffer_len_ > 0u) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0u; i < 8u; ++i) {
            len_be[7u - i] = static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0u; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4u * i + 1u] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4u * i + 2u] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buffer_len_ = 0u;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    static uint32_t load_be32(const uint8_t * p) noexcept {
        return (static_cast<uint32_t>(p[0]) << 24) |
               (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8) |
               static_cast<uint32_t>(p[3]);
    }

    void transform(const uint8_t block[64]) {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (size_t i = 0u; i < 16u; ++i) {
            w[i] = load_be32(block + 4u * i);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];
        for (size_t i = 0u; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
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
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

std::string to_hex(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0u; i < 32u; ++i) {
        out[2u * i] = kHex[(digest[i] >> 4) & 0x0fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

// ---- Clopper-Pearson via regularized incomplete beta ------------------------

double betacf(double a, double b, double x) {
    constexpr int kMaxIter = 300;
    constexpr double kEps = 3.0e-14;
    constexpr double kFpMin = 1.0e-300;
    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::fabs(d) < kFpMin) d = kFpMin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= kMaxIter; ++m) {
        const int m2 = 2 * m;
        const double aa = static_cast<double>(m) *
                          (b - static_cast<double>(m)) * x /
                          ((qam + static_cast<double>(m2)) *
                           (a + static_cast<double>(m2)));
        d = 1.0 + aa * d;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        h *= d * c;
        const double bb =
            -(a + static_cast<double>(m)) *
            (qab + static_cast<double>(m)) * x /
            ((a + static_cast<double>(m2)) *
             (qap + static_cast<double>(m2)));
        d = 1.0 + bb * d;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = 1.0 + bb / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) break;
    }
    return h;
}

double reg_incomplete_beta(double a, double b, double x) {
    if (!(x > 0.0)) return 0.0;
    if (!(x < 1.0)) return 1.0;
    const double log_bt = std::lgamma(a + b) - std::lgamma(a) -
                          std::lgamma(b) + a * std::log(x) +
                          b * std::log(1.0 - x);
    const double bt = std::exp(log_bt);
    if (!finite(bt)) return x < 0.5 ? 0.0 : 1.0;
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

// ---- canonical JSON helpers -------------------------------------------------

std::string json_escape(std::string_view in) {
    std::string out;
    out.reserve(in.size() + 2u);
    for (const char ch : in) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        switch (ch) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (uc < 0x20u) {
                static const char kHex[] = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(uc >> 4) & 0x0fu]);
                out.push_back(kHex[uc & 0x0fu]);
            } else {
                out.push_back(ch);
            }
            break;
        }
    }
    return out;
}

std::string json_string(std::string_view in) {
    return std::string("\"") + json_escape(in) + "\"";
}

std::string json_number(double v) {
    if (!finite(v)) return "null";
    if (v == 0.0) return "0"; // also normalizes -0.0
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17) << v;
    return os.str();
}

std::string json_bool(bool b) { return b ? "true" : "false"; }

std::string json_u32(uint32_t v) { return std::to_string(v); }

} // namespace

// ---- public labels ----------------------------------------------------------

const char * verifier_cascade_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * verifier_cascade_claim() noexcept {
    return "classical CPU scalar verifier cascade prototype; no quantum algorithm or speedup claim";
}

std::string sha256_hex(std::string_view data) {
    Sha256 hasher;
    hasher.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    uint8_t digest[32];
    hasher.final(digest);
    return to_hex(digest);
}

std::string sha256_hex(const void * data, size_t len) {
    Sha256 hasher;
    hasher.update(static_cast<const uint8_t *>(data), len);
    uint8_t digest[32];
    hasher.final(digest);
    return to_hex(digest);
}

bool is_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64u) return false;
    for (const char ch : hex) {
        const bool digit = ch >= '0' && ch <= '9';
        const bool lower = ch >= 'a' && ch <= 'f';
        if (!digit && !lower) return false;
    }
    return true;
}

double clopper_pearson_lower(uint32_t successes, uint32_t trials, double alpha) {
    if (trials == 0u || successes > trials || !finite(alpha) ||
        !(alpha > 0.0 && alpha < 1.0)) {
        return kNaN;
    }
    if (successes == 0u) return 0.0;
    if (successes == trials) {
        return std::pow(alpha, 1.0 / static_cast<double>(trials));
    }
    const double k = static_cast<double>(successes);
    const double b = static_cast<double>(trials - successes) + 1.0;
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 120; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (reg_incomplete_beta(k, b, mid) > alpha) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return lo; // conservative lower endpoint
}

double clopper_pearson_upper(uint32_t successes, uint32_t trials, double alpha) {
    if (trials == 0u || successes > trials || !finite(alpha) ||
        !(alpha > 0.0 && alpha < 1.0)) {
        return kNaN;
    }
    if (successes == trials) return 1.0;
    if (successes == 0u) {
        return 1.0 - std::pow(alpha, 1.0 / static_cast<double>(trials));
    }
    const double a = static_cast<double>(successes) + 1.0;
    const double b = static_cast<double>(trials - successes);
    const double target = 1.0 - alpha;
    double lo = 0.0;
    double hi = 1.0;
    for (int i = 0; i < 120; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (reg_incomplete_beta(a, b, mid) < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return hi; // conservative upper endpoint
}

// ---- enum labels ------------------------------------------------------------

const char * independence_class_name(IndependenceClass cls) noexcept {
    switch (cls) {
    case IndependenceClass::Correlated: return "Correlated";
    case IndependenceClass::SharedPipeline: return "SharedPipeline";
    case IndependenceClass::Independent: return "Independent";
    case IndependenceClass::ExternalOracle: return "ExternalOracle";
    default: return "Unknown";
    }
}

bool independence_class_valid(IndependenceClass cls) noexcept {
    const int v = static_cast<int>(cls);
    return v >= static_cast<int>(IndependenceClass::Correlated) &&
           v <= static_cast<int>(IndependenceClass::ExternalOracle);
}

uint8_t independence_rank(IndependenceClass cls) noexcept {
    if (!independence_class_valid(cls)) return 255u;
    return static_cast<uint8_t>(cls);
}

double independence_weight(IndependenceClass cls) noexcept {
    switch (cls) {
    case IndependenceClass::Correlated: return 0.60;
    case IndependenceClass::SharedPipeline: return 0.80;
    case IndependenceClass::Independent: return 1.00;
    case IndependenceClass::ExternalOracle: return 1.00;
    default: return 0.0;
    }
}

const char * observation_status_name(ObservationStatus status) noexcept {
    switch (status) {
    case ObservationStatus::Scored: return "Scored";
    case ObservationStatus::Abstain: return "Abstain";
    case ObservationStatus::Missing: return "Missing";
    case ObservationStatus::Error: return "Error";
    case ObservationStatus::Tamper: return "Tamper";
    default: return "Unknown";
    }
}

bool observation_status_valid(ObservationStatus status) noexcept {
    const int v = static_cast<int>(status);
    return v >= static_cast<int>(ObservationStatus::Scored) &&
           v <= static_cast<int>(ObservationStatus::Tamper);
}

const char * error_control_name(ErrorControl control) noexcept {
    switch (control) {
    case ErrorControl::ClopperPearsonBonferroni:
        return "ClopperPearsonBonferroni";
    default:
        return "Unknown";
    }
}

const char * status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "Ok";
    case Status::Red: return "Red";
    case Status::Abstain: return "Abstain";
    case Status::Escalate: return "Escalate";
    case Status::NoData: return "NoData";
    case Status::Tamper: return "Tamper";
    default: return "Unknown";
    }
}

const char * status_token(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "OK";
    case Status::Red: return "RED";
    case Status::Abstain: return "ABSTAIN";
    case Status::Escalate: return "ESCALATE";
    case Status::NoData: return "NODATA";
    case Status::Tamper: return "TAMPER";
    default: return "UNKNOWN";
    }
}

bool status_is_verified(Status status) noexcept { return status == Status::Ok; }
bool status_is_red(Status status) noexcept { return status == Status::Red; }
bool status_is_abstain(Status status) noexcept { return status == Status::Abstain; }
bool status_is_escalate(Status status) noexcept { return status == Status::Escalate; }
bool status_is_nodata(Status status) noexcept { return status == Status::NoData; }
bool status_is_tamper(Status status) noexcept { return status == Status::Tamper; }

const char * verdict_name(Verdict verdict) noexcept {
    switch (verdict) {
    case Verdict::Pass: return "Pass";
    case Verdict::Fail: return "Fail";
    case Verdict::Abstain: return "Abstain";
    case Verdict::Ambiguous: return "Ambiguous";
    case Verdict::Missing: return "Missing";
    case Verdict::Error: return "Error";
    case Verdict::Tamper: return "Tamper";
    case Verdict::NotInvoked: return "NotInvoked";
    default: return "Unknown";
    }
}

bool verdict_valid(Verdict verdict) noexcept {
    const int v = static_cast<int>(verdict);
    return v >= static_cast<int>(Verdict::Pass) &&
           v <= static_cast<int>(Verdict::NotInvoked);
}

// ---- validation -------------------------------------------------------------

bool verifier_descriptor_valid(const VerifierDescriptor & descriptor,
                               std::string * detail) noexcept {
    if (descriptor.id.empty()) {
        set_detail(detail, "id-empty");
        return false;
    }
    if (descriptor.plane.empty()) {
        set_detail(detail, "plane-empty");
        return false;
    }
    if (!is_sha256_hex(descriptor.code_sha256)) {
        set_detail(detail, "code-sha256-invalid");
        return false;
    }
    if (descriptor.owner_id.empty()) {
        set_detail(detail, "owner-empty");
        return false;
    }
    if (!independence_class_valid(descriptor.independence)) {
        set_detail(detail, "independence-invalid");
        return false;
    }
    if (!finite(descriptor.cost) || descriptor.cost < 0.0) {
        set_detail(detail, "cost-invalid");
        return false;
    }
    if (!finite(descriptor.detection) || !(descriptor.detection > 0.0) ||
        descriptor.detection > 1.0) {
        set_detail(detail, "detection-invalid");
        return false;
    }
    if (!finite(descriptor.specificity) || !(descriptor.specificity > 0.0) ||
        descriptor.specificity > 1.0) {
        set_detail(detail, "specificity-invalid");
        return false;
    }
    if (!finite(descriptor.pass_threshold) ||
        descriptor.pass_threshold < 0.0 || descriptor.pass_threshold > 1.0) {
        set_detail(detail, "pass-threshold-invalid");
        return false;
    }
    const Calibration & c = descriptor.calibration;
    if (c.positive_trials > kMaxCalibrationTrials ||
        c.negative_trials > kMaxCalibrationTrials) {
        set_detail(detail, "calibration-trials-invalid");
        return false;
    }
    if (c.detected_positives > c.positive_trials ||
        c.true_negatives > c.negative_trials) {
        set_detail(detail, "calibration-counts-invalid");
        return false;
    }
    if (c.positive_trials > 0u) {
        const double ratio =
            static_cast<double>(c.detected_positives) /
            static_cast<double>(c.positive_trials);
        if (std::fabs(descriptor.detection - ratio) >
            1.0 / static_cast<double>(c.positive_trials) + kEps) {
            set_detail(detail, "calibration-detection-mismatch");
            return false;
        }
    }
    if (c.negative_trials > 0u) {
        const double ratio =
            static_cast<double>(c.true_negatives) /
            static_cast<double>(c.negative_trials);
        if (std::fabs(descriptor.specificity - ratio) >
            1.0 / static_cast<double>(c.negative_trials) + kEps) {
            set_detail(detail, "calibration-specificity-mismatch");
            return false;
        }
    }
    return true;
}

bool cascade_policy_valid(const CascadePolicy & policy,
                          std::string * detail) noexcept {
    if (policy.error_control !=
        ErrorControl::ClopperPearsonBonferroni) {
        set_detail(detail, "error-control-invalid");
        return false;
    }
    if (!independence_class_valid(policy.min_judge_independence)) {
        set_detail(detail, "min-judge-independence-invalid");
        return false;
    }
    std::map<std::string, bool> seen;
    for (const std::string & id : policy.prefilter_ids) {
        if (id.empty()) {
            set_detail(detail, "prefilter-id-empty");
            return false;
        }
        if (!seen.emplace(id, true).second) {
            set_detail(detail, "prefilter-id-duplicate");
            return false;
        }
        if (!policy.judge_id.empty() && id == policy.judge_id) {
            set_detail(detail, "judge-id-also-prefilter");
            return false;
        }
    }
    if (policy.require_independent_judge && policy.judge_id.empty()) {
        set_detail(detail, "judge-id-required");
        return false;
    }
    if (policy.prefilter_ids.empty() && policy.judge_id.empty()) {
        set_detail(detail, "no-verifiers");
        return false;
    }
    if (policy.min_calibration_trials == 0u) {
        set_detail(detail, "min-calibration-trials-zero");
        return false;
    }
    if (!finite(policy.min_detection) || policy.min_detection < 0.0 ||
        policy.min_detection > 1.0) {
        set_detail(detail, "min-detection-invalid");
        return false;
    }
    if (!finite(policy.min_specificity) || policy.min_specificity < 0.0 ||
        policy.min_specificity > 1.0) {
        set_detail(detail, "min-specificity-invalid");
        return false;
    }
    if (!finite(policy.ambiguity_margin) || policy.ambiguity_margin < 0.0 ||
        policy.ambiguity_margin > 1.0) {
        set_detail(detail, "ambiguity-margin-invalid");
        return false;
    }
    if (!finite(policy.family_alpha) || !(policy.family_alpha > 0.0) ||
        !(policy.family_alpha < 1.0)) {
        set_detail(detail, "family-alpha-invalid");
        return false;
    }
    if (!finite(policy.max_false_alarm_budget) ||
        policy.max_false_alarm_budget < 0.0 ||
        policy.max_false_alarm_budget > 1.0) {
        set_detail(detail, "false-alarm-budget-invalid");
        return false;
    }
    if (!finite(policy.miss_budget) || policy.miss_budget < 0.0 ||
        policy.miss_budget > 1.0) {
        set_detail(detail, "miss-budget-invalid");
        return false;
    }
    if (!finite(policy.dependency_penalty) ||
        !(policy.dependency_penalty > 0.0) ||
        policy.dependency_penalty > 1.0) {
        set_detail(detail, "dependency-penalty-invalid");
        return false;
    }
    if (!finite(policy.max_total_cost) || policy.max_total_cost < 0.0) {
        set_detail(detail, "max-total-cost-invalid");
        return false;
    }
    return true;
}

bool observation_valid(const Observation & observation,
                       std::string * detail) noexcept {
    if (observation.verifier_id.empty()) {
        set_detail(detail, "verifier-id-empty");
        return false;
    }
    if (!observation_status_valid(observation.status)) {
        set_detail(detail, "status-invalid");
        return false;
    }
    if (observation.status == ObservationStatus::Scored) {
        if (!finite(observation.score) || observation.score < 0.0 ||
            observation.score > 1.0) {
            set_detail(detail, "score-invalid");
            return false;
        }
    }
    if (observation.status == ObservationStatus::Scored ||
        observation.status == ObservationStatus::Abstain ||
        observation.status == ObservationStatus::Error) {
        if (!is_sha256_hex(observation.candidate_sha256)) {
            set_detail(detail, "candidate-sha256-invalid");
            return false;
        }
        if (!is_sha256_hex(observation.code_sha256)) {
            set_detail(detail, "code-sha256-invalid");
            return false;
        }
    }
    return true;
}

// ---- canonical receipt ------------------------------------------------------

std::string receipt_canonical_json(const DecisionReceipt & r) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "{";
    os << "\"version\":" << json_u32(r.version);
    os << ",\"status_code\":" << static_cast<int32_t>(r.status);
    os << ",\"status\":" << json_string(status_name(r.status));
    os << ",\"status_token\":" << json_string(status_token(r.status));
    os << ",\"reason\":" << json_string(r.reason);
    os << ",\"detail\":" << json_string(r.detail);
    os << ",\"producer_id\":" << json_string(r.producer_id);
    os << ",\"artifact_id\":" << json_string(r.artifact_id);
    os << ",\"candidate_sha256\":" << json_string(r.candidate_sha256);
    os << ",\"judge_id\":" << json_string(r.judge_id);
    os << ",\"require_independent_judge\":"
       << json_bool(r.require_independent_judge);
    os << ",\"judge_invoked\":" << json_bool(r.judge_invoked);
    os << ",\"independent_judge_gate_passed\":"
       << json_bool(r.independent_judge_gate_passed);
    os << ",\"active_verifier_count\":"
       << json_u32(r.active_verifier_count);
    os << ",\"error_control\":"
       << json_string(error_control_name(r.error_control));
    os << ",\"family_alpha\":" << json_number(r.family_alpha);
    os << ",\"per_verifier_alpha\":" << json_number(r.per_verifier_alpha);
    os << ",\"min_detection\":" << json_number(r.min_detection);
    os << ",\"min_specificity\":" << json_number(r.min_specificity);
    os << ",\"ambiguity_margin\":" << json_number(r.ambiguity_margin);
    os << ",\"max_false_alarm_budget\":"
       << json_number(r.max_false_alarm_budget);
    os << ",\"false_alarm_upper_bound\":"
       << json_number(r.false_alarm_upper_bound);
    os << ",\"miss_budget\":" << json_number(r.miss_budget);
    os << ",\"effective_miss\":" << json_number(r.effective_miss);
    os << ",\"effective_detection\":"
       << json_number(r.effective_detection);
    os << ",\"dependency_penalty\":" << json_number(r.dependency_penalty);
    os << ",\"max_total_cost\":" << json_number(r.max_total_cost);
    os << ",\"total_cost\":" << json_number(r.total_cost);
    os << ",\"verifiers\":[";
    for (size_t i = 0u; i < r.verifiers.size(); ++i) {
        const VerifierReceipt & v = r.verifiers[i];
        if (i > 0u) os << ",";
        os << "{";
        os << "\"verifier_id\":" << json_string(v.verifier_id);
        os << ",\"plane\":" << json_string(v.plane);
        os << ",\"code_sha256\":" << json_string(v.code_sha256);
        os << ",\"owner_id\":" << json_string(v.owner_id);
        os << ",\"independence\":"
           << json_string(independence_class_name(v.independence));
        os << ",\"cost\":" << json_number(v.cost);
        os << ",\"detection\":" << json_number(v.detection);
        os << ",\"specificity\":" << json_number(v.specificity);
        os << ",\"pass_threshold\":" << json_number(v.pass_threshold);
        os << ",\"positive_trials\":" << json_u32(v.positive_trials);
        os << ",\"detected_positives\":"
           << json_u32(v.detected_positives);
        os << ",\"negative_trials\":" << json_u32(v.negative_trials);
        os << ",\"true_negatives\":" << json_u32(v.true_negatives);
        os << ",\"per_verifier_alpha\":"
           << json_number(v.per_verifier_alpha);
        os << ",\"detection_lower\":" << json_number(v.detection_lower);
        os << ",\"specificity_lower\":"
           << json_number(v.specificity_lower);
        os << ",\"specificity_upper\":"
           << json_number(v.specificity_upper);
        os << ",\"false_alarm_upper\":"
           << json_number(v.false_alarm_upper);
        os << ",\"score\":" << json_number(v.score);
        os << ",\"invoked\":" << json_bool(v.invoked);
        os << ",\"calibrated\":" << json_bool(v.calibrated);
        os << ",\"independent_of_producer\":"
           << json_bool(v.independent_of_producer);
        os << ",\"verdict\":" << json_string(verdict_name(v.verdict));
        os << "}";
    }
    os << "]}";
    return os.str();
}

std::string receipt_sha256(const DecisionReceipt & receipt) {
    return sha256_hex(receipt_canonical_json(receipt));
}

bool verify_receipt_sha256(const DecisionReceipt & receipt) {
    if (!is_sha256_hex(receipt.receipt_sha256)) return false;
    return receipt_sha256(receipt) == receipt.receipt_sha256;
}

// ---- cascade evaluation -----------------------------------------------------

namespace {

DecisionReceipt seal_receipt(DecisionReceipt r) {
    r.receipt_sha256 = receipt_sha256(r);
    return r;
}

DecisionReceipt make_refusal(DecisionReceipt r, Status status,
                             const std::string & reason,
                             const std::string & detail = std::string()) {
    r.status = status;
    r.reason = reason;
    r.detail = detail;
    return seal_receipt(std::move(r));
}

Verdict classify_observation(const Observation * obs,
                             const VerifierDescriptor & desc,
                             double ambiguity_margin) {
    if (obs == nullptr || obs->status == ObservationStatus::Missing) {
        return Verdict::Missing;
    }
    switch (obs->status) {
    case ObservationStatus::Abstain: return Verdict::Abstain;
    case ObservationStatus::Error: return Verdict::Error;
    case ObservationStatus::Tamper: return Verdict::Tamper;
    case ObservationStatus::Missing: return Verdict::Missing;
    case ObservationStatus::Scored:
        if (!finite(obs->score) || obs->score < 0.0 || obs->score > 1.0) {
            return Verdict::Error;
        }
        if (ambiguity_margin > 0.0 &&
            std::fabs(obs->score - desc.pass_threshold) < ambiguity_margin) {
            return Verdict::Ambiguous;
        }
        return obs->score >= desc.pass_threshold ? Verdict::Pass
                                                 : Verdict::Fail;
    default:
        return Verdict::Tamper;
    }
}

VerifierReceipt make_verifier_receipt(const VerifierDescriptor & d,
                                      double alpha) {
    VerifierReceipt vr;
    vr.verifier_id = d.id;
    vr.plane = d.plane;
    vr.code_sha256 = d.code_sha256;
    vr.owner_id = d.owner_id;
    vr.independence = d.independence;
    vr.cost = d.cost;
    vr.detection = d.detection;
    vr.specificity = d.specificity;
    vr.pass_threshold = d.pass_threshold;
    vr.positive_trials = d.calibration.positive_trials;
    vr.detected_positives = d.calibration.detected_positives;
    vr.negative_trials = d.calibration.negative_trials;
    vr.true_negatives = d.calibration.true_negatives;
    vr.per_verifier_alpha = alpha;
    return vr;
}

} // namespace

DecisionReceipt evaluate_cascade(const std::vector<VerifierDescriptor> & descriptors,
                                 const CascadePolicy & policy,
                                 const Candidate & candidate,
                                 const std::vector<Observation> & observations) {
    DecisionReceipt r;
    r.version = kReceiptVersion;
    r.producer_id = candidate.producer_id;
    r.artifact_id = candidate.artifact_id;
    r.judge_id = policy.judge_id;
    r.require_independent_judge = policy.require_independent_judge;
    r.error_control = policy.error_control;
    r.family_alpha = policy.family_alpha;
    r.min_detection = policy.min_detection;
    r.min_specificity = policy.min_specificity;
    r.ambiguity_margin = policy.ambiguity_margin;
    r.max_false_alarm_budget = policy.max_false_alarm_budget;
    r.miss_budget = policy.miss_budget;
    r.dependency_penalty = policy.dependency_penalty;
    r.max_total_cost = policy.max_total_cost;

    std::string detail;
    if (!cascade_policy_valid(policy, &detail)) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:invalid-policy", detail);
    }
    if (candidate.producer_id.empty() || candidate.artifact_id.empty() ||
        candidate.content.empty()) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:missing-candidate", "empty-field");
    }
    const std::string candidate_sha = sha256_hex(candidate.content);
    r.candidate_sha256 = candidate_sha;

    std::map<std::string, const VerifierDescriptor *> by_id;
    for (const VerifierDescriptor & d : descriptors) {
        if (d.id.empty()) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:invalid-verifier", "id-empty");
        }
        if (!by_id.emplace(d.id, &d).second) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:duplicate-verifier", d.id);
        }
    }

    std::vector<const VerifierDescriptor *> prefilters;
    prefilters.reserve(policy.prefilter_ids.size());
    for (const std::string & id : policy.prefilter_ids) {
        const auto it = by_id.find(id);
        if (it == by_id.end()) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:unknown-verifier", id);
        }
        if (!verifier_descriptor_valid(*it->second, &detail)) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:invalid-verifier", id + ":" + detail);
        }
        prefilters.push_back(it->second);
    }
    std::sort(prefilters.begin(), prefilters.end(),
              [](const VerifierDescriptor * a, const VerifierDescriptor * b) {
                  if (a->cost != b->cost) return a->cost < b->cost;
                  return a->id < b->id;
              });

    const VerifierDescriptor * judge = nullptr;
    if (!policy.judge_id.empty()) {
        const auto it = by_id.find(policy.judge_id);
        if (it == by_id.end()) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:unknown-verifier", policy.judge_id);
        }
        if (!verifier_descriptor_valid(*it->second, &detail)) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:invalid-verifier",
                                policy.judge_id + ":" + detail);
        }
        judge = it->second;
    }

    const uint32_t active_count = static_cast<uint32_t>(
        prefilters.size() + (judge != nullptr ? 1u : 0u));
    r.active_verifier_count = active_count;
    const double alpha_i = policy.family_alpha /
                           static_cast<double>(active_count);
    r.per_verifier_alpha = alpha_i;

    // Deterministic order: sorted prefilters, then judge.
    std::vector<VerifierReceipt> vrecs;
    vrecs.reserve(active_count);
    for (const VerifierDescriptor * d : prefilters) {
        vrecs.push_back(make_verifier_receipt(*d, alpha_i));
    }
    if (judge != nullptr) {
        vrecs.push_back(make_verifier_receipt(*judge, alpha_i));
    }
    r.verifiers = vrecs;

    // Independence gates (producer != verifier/judge; judge independent).
    bool producer_violation_prefilter = false;
    for (const VerifierDescriptor * d : prefilters) {
        if (d->id == candidate.producer_id ||
            d->owner_id == candidate.producer_id) {
            producer_violation_prefilter = true;
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:producer-is-prefilter", d->id);
        }
    }
    (void)producer_violation_prefilter;
    if (judge != nullptr) {
        if (judge->id == candidate.producer_id ||
            judge->owner_id == candidate.producer_id) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:producer-is-judge", judge->id);
        }
        if (independence_rank(judge->independence) <
            independence_rank(policy.min_judge_independence)) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:judge-not-independent", judge->id);
        }
        for (const VerifierDescriptor * p : prefilters) {
            if (judge->code_sha256 == p->code_sha256) {
                return make_refusal(std::move(r), Status::Tamper,
                                    "TAMPER:judge-code-dependent",
                                    judge->id);
            }
        }
        r.independent_judge_gate_passed = true;
    }
    for (VerifierReceipt & vr : r.verifiers) {
        vr.independent_of_producer =
            (vr.owner_id != candidate.producer_id &&
             vr.verifier_id != candidate.producer_id);
    }

    // Per-verifier CP calibration gates (Bonferroni split of family_alpha).
    double false_alarm_sum = 0.0;
    for (size_t i = 0u; i < r.verifiers.size(); ++i) {
        VerifierReceipt & vr = r.verifiers[i];
        if (vr.positive_trials < policy.min_calibration_trials ||
            vr.negative_trials < policy.min_calibration_trials) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:calibration-insufficient",
                                vr.verifier_id);
        }
        const double det_lower = clopper_pearson_lower(
            vr.detected_positives, vr.positive_trials, alpha_i);
        const double spec_lower = clopper_pearson_lower(
            vr.true_negatives, vr.negative_trials, alpha_i);
        const double spec_upper = clopper_pearson_upper(
            vr.true_negatives, vr.negative_trials, alpha_i);
        if (!finite(det_lower) || !finite(spec_lower) ||
            !finite(spec_upper)) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:calibration-insufficient",
                                vr.verifier_id);
        }
        vr.detection_lower = det_lower;
        vr.specificity_lower = spec_lower;
        vr.specificity_upper = spec_upper;
        vr.false_alarm_upper = std::max(0.0, 1.0 - spec_lower);
        if (det_lower + kEps < policy.min_detection ||
            spec_lower + kEps < policy.min_specificity) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:verifier-below-threshold",
                                vr.verifier_id);
        }
        vr.calibrated = true;
        false_alarm_sum += vr.false_alarm_upper;
    }
    r.false_alarm_upper_bound = false_alarm_sum;
    if (false_alarm_sum > policy.max_false_alarm_budget + kEps) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:false-alarm-budget-exceeded",
                            "union-bound");
    }

    // Dependence-penalized effective miss accounting.
    double eff_miss = 1.0;
    const size_t n_active = r.verifiers.size();
    for (size_t i = 0u; i < n_active; ++i) {
        const VerifierReceipt & vi = r.verifiers[i];
        uint32_t share_count = 0u;
        for (size_t j = 0u; j < n_active; ++j) {
            if (i == j) continue;
            const VerifierReceipt & vj = r.verifiers[j];
            if (vi.plane == vj.plane || vi.owner_id == vj.owner_id ||
                vi.code_sha256 == vj.code_sha256) {
                ++share_count;
            }
        }
        double weight = independence_weight(vi.independence);
        weight *= std::pow(policy.dependency_penalty,
                           static_cast<double>(share_count));
        const double miss_i = 1.0 - vi.detection;
        if (miss_i <= 0.0) {
            eff_miss = 0.0;
        } else {
            eff_miss *= std::pow(miss_i, weight);
        }
    }
    if (!finite(eff_miss)) eff_miss = 1.0;
    if (eff_miss < 0.0) eff_miss = 0.0;
    if (eff_miss > 1.0) eff_miss = 1.0;
    r.effective_miss = eff_miss;
    r.effective_detection = 1.0 - eff_miss;
    if (eff_miss > policy.miss_budget + kEps) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:miss-budget-exceeded",
                            "effective-miss");
    }

    // Index active verifiers by id.
    std::map<std::string, size_t> idx_by_id;
    for (size_t i = 0u; i < n_active; ++i) {
        idx_by_id.emplace(r.verifiers[i].verifier_id, i);
    }

    // Observation binding/tamper validation for active verifiers.
    std::map<std::string, const Observation *> obs_by_id;
    for (const Observation & obs : observations) {
        const auto idx_it = idx_by_id.find(obs.verifier_id);
        if (idx_it == idx_by_id.end()) {
            continue; // observation for a non-cascade verifier
        }
        if (!obs_by_id.emplace(obs.verifier_id, &obs).second) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:observation-duplicate",
                                obs.verifier_id);
        }
        if (!observation_status_valid(obs.status)) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:observation-invalid",
                                obs.verifier_id + ":status-invalid");
        }
        if (obs.status == ObservationStatus::Tamper) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:observation-tamper",
                                obs.verifier_id);
        }
        if (obs.status == ObservationStatus::Missing) continue;
        if (!observation_valid(obs, &detail)) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:observation-invalid",
                                obs.verifier_id + ":" + detail);
        }
        if (obs.candidate_sha256 != candidate_sha) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:observation-candidate-mismatch",
                                obs.verifier_id);
        }
        const VerifierDescriptor * d =
            (idx_it->second < prefilters.size())
                ? prefilters[idx_it->second]
                : judge;
        if (obs.code_sha256 != d->code_sha256) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:observation-code-mismatch",
                                obs.verifier_id);
        }
    }

    auto add_cost = [&](VerifierReceipt & vr) -> bool {
        vr.invoked = true;
        r.total_cost += vr.cost;
        if (!finite(r.total_cost)) r.total_cost = std::numeric_limits<double>::infinity();
        return r.total_cost <= policy.max_total_cost + kEps;
    };

    // Cheap prefilter stage.
    bool prefilter_abstained = false;
    bool prefilter_ambiguous = false;
    for (size_t i = 0u; i < prefilters.size(); ++i) {
        VerifierReceipt & vr = r.verifiers[i];
        const VerifierDescriptor & d = *prefilters[i];
        if (!add_cost(vr)) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:cost-budget-exceeded", vr.verifier_id);
        }
        const auto obs_it = obs_by_id.find(d.id);
        const Observation * obs =
            obs_it == obs_by_id.end() ? nullptr : obs_it->second;
        if (obs != nullptr && obs->status == ObservationStatus::Scored &&
            finite(obs->score)) {
            vr.score = obs->score;
        }
        const Verdict verdict =
            classify_observation(obs, d, policy.ambiguity_margin);
        vr.verdict = verdict;
        if (verdict == Verdict::Missing) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:prefilter-observation-missing", d.id);
        }
        if (verdict == Verdict::Error) {
            return make_refusal(std::move(r), Status::NoData,
                                "NODATA:verifier-error", d.id);
        }
        if (verdict == Verdict::Tamper) {
            return make_refusal(std::move(r), Status::Tamper,
                                "TAMPER:observation-tamper", d.id);
        }
        if (verdict == Verdict::Fail) {
            return make_refusal(std::move(r), Status::Red,
                                "RED:defect-detected-prefilter", d.id);
        }
        if (verdict == Verdict::Abstain) prefilter_abstained = true;
        if (verdict == Verdict::Ambiguous) prefilter_ambiguous = true;
    }

    const bool prefilter_uncertain = prefilter_abstained || prefilter_ambiguous;
    if (prefilter_uncertain && judge == nullptr) {
        const bool abstain_kind = prefilter_abstained;
        const char * suffix = abstain_kind ? "prefilter-abstained"
                                           : "ambiguous-prefilter";
        if (policy.escalate_on_abstain) {
            return make_refusal(std::move(r), Status::Escalate,
                                std::string("ESCALATE:") + suffix);
        }
        return make_refusal(std::move(r), Status::Abstain,
                            std::string("ABSTAIN:") + suffix);
    }

    if (judge == nullptr) {
        return make_refusal(std::move(r), Status::Ok,
                            "OK:verified-prefilter");
    }

    // Expensive independent judge stage.
    VerifierReceipt & jr = r.verifiers.back();
    r.judge_invoked = true;
    if (!add_cost(jr)) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:cost-budget-exceeded", judge->id);
    }
    const auto job_it = obs_by_id.find(judge->id);
    const Observation * jobs =
        job_it == obs_by_id.end() ? nullptr : job_it->second;
    if (jobs != nullptr && jobs->status == ObservationStatus::Scored &&
        finite(jobs->score)) {
        jr.score = jobs->score;
    }
    const Verdict jverdict =
        classify_observation(jobs, *judge, policy.ambiguity_margin);
    jr.verdict = jverdict;
    if (jverdict == Verdict::Missing) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:judge-observation-missing", judge->id);
    }
    if (jverdict == Verdict::Error) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:verifier-error", judge->id);
    }
    if (jverdict == Verdict::Tamper) {
        return make_refusal(std::move(r), Status::Tamper,
                            "TAMPER:observation-tamper", judge->id);
    }
    if (jverdict == Verdict::Abstain) {
        if (policy.escalate_on_abstain) {
            return make_refusal(std::move(r), Status::Escalate,
                                "ESCALATE:judge-abstained", judge->id);
        }
        return make_refusal(std::move(r), Status::Abstain,
                            "ABSTAIN:judge-abstained", judge->id);
    }
    if (jverdict == Verdict::Ambiguous) {
        if (policy.escalate_on_abstain) {
            return make_refusal(std::move(r), Status::Escalate,
                                "ESCALATE:ambiguous-judge", judge->id);
        }
        return make_refusal(std::move(r), Status::Abstain,
                            "ABSTAIN:ambiguous-judge", judge->id);
    }
    if (jverdict == Verdict::Fail) {
        return make_refusal(std::move(r), Status::Red,
                            "RED:defect-detected-judge", judge->id);
    }
    if (jverdict != Verdict::Pass) {
        return make_refusal(std::move(r), Status::NoData,
                            "NODATA:verifier-error", judge->id);
    }
    return make_refusal(std::move(r), Status::Ok, "OK:verified-judge");
}

} // namespace verifier_cascade
} // namespace cyber_llama
