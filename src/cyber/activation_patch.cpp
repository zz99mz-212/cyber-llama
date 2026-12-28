// Clean-room deterministic activation patching / steering / causal tracing
// prototype (R222). Classical CPU only; see the header for scope.

#include "cyber_llama/activation_patch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>

namespace {

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// -----------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t value, uint32_t bits) {
    return (value >> bits) | (value << (32u - bits));
}

std::string sha256_impl(std::string_view data) {
    static const uint32_t kRound[64] = {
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

    std::vector<uint8_t> msg(data.begin(), data.end());
    const uint64_t bitLength = static_cast<uint64_t>(data.size()) * 8ull;
    msg.push_back(0x80u);
    while (msg.size() % 64u != 56u) {
        msg.push_back(0u);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        msg.push_back(static_cast<uint8_t>((bitLength >> shift) & 0xffu));
    }

    for (size_t offset = 0; offset < msg.size(); offset += 64) {
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            const size_t base = offset + i * 4;
            w[i] = (static_cast<uint32_t>(msg[base]) << 24) |
                   (static_cast<uint32_t>(msg[base + 1]) << 16) |
                   (static_cast<uint32_t>(msg[base + 2]) << 8) |
                   static_cast<uint32_t>(msg[base + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + kRound[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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

    char out[65];
    out[64] = '\0';
    for (size_t i = 0; i < 8; ++i) {
        std::snprintf(out + i * 8, 9, "%08x", static_cast<unsigned>(h[i]));
    }
    return std::string(out, 64);
}

// -----------------------------------------------------------------------------
// Deterministic helpers
// -----------------------------------------------------------------------------

uint64_t splitmix64(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void append_u32(std::string & out, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

void append_u64(std::string & out, uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

void append_f64(std::string & out, double value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_u64(out, bits);
}

std::string json_string(std::string_view text) {
    std::string out;
    out.push_back('"');
    for (const char ch : text) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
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
                if (byte < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(byte));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_u64(uint64_t value) { return std::to_string(value); }

std::string json_double(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

std::string json_bool(bool value) { return value ? "true" : "false"; }

std::string tensor_fingerprint(const cyber_llama::activation_patch::ActivationTensor & t) {
    std::string out;
    append_u32(out, t.dims.layers);
    append_u32(out, t.dims.heads);
    append_u32(out, t.dims.tokens);
    append_u32(out, t.dims.features);
    for (const uint32_t position : t.positions) {
        append_u32(out, position);
    }
    for (const double value : t.values) {
        append_f64(out, value);
    }
    return out;
}

bool range_less(const cyber_llama::activation_patch::AxisRange & a,
                const cyber_llama::activation_patch::AxisRange & b) {
    if (a.enabled != b.enabled) {
        return a.enabled < b.enabled;
    }
    if (a.start != b.start) {
        return a.start < b.start;
    }
    return a.stop < b.stop;
}

bool site_less(const cyber_llama::activation_patch::PatchSite & a,
               const cyber_llama::activation_patch::PatchSite & b) {
    if (range_less(a.layer, b.layer)) return true;
    if (range_less(b.layer, a.layer)) return false;
    if (range_less(a.head, b.head)) return true;
    if (range_less(b.head, a.head)) return false;
    if (range_less(a.token, b.token)) return true;
    if (range_less(b.token, a.token)) return false;
    if (range_less(a.position, b.position)) return true;
    if (range_less(b.position, a.position)) return false;
    return range_less(a.feature, b.feature);
}

std::string range_canon(const cyber_llama::activation_patch::AxisRange & r) {
    if (!r.enabled) {
        return "-";
    }
    return std::to_string(r.start) + ":" + std::to_string(r.stop);
}

std::string site_canon(const cyber_llama::activation_patch::PatchSite & s) {
    return range_canon(s.layer) + "/" + range_canon(s.head) + "/" +
           range_canon(s.token) + "/" + range_canon(s.position) + "/" +
           range_canon(s.feature);
}

std::string spec_fingerprint(const cyber_llama::activation_patch::PatchSpec & spec) {
    std::string out;
    for (const auto & site : spec.sites) {
        out += site_canon(site);
        out.push_back(';');
    }
    out += "|mode=";
    out += std::to_string(static_cast<int>(spec.mode));
    out += "|strength=";
    append_f64(out, spec.strength);
    return out;
}

std::string spec_sha256(const cyber_llama::activation_patch::PatchSpec & spec) {
    return sha256_impl(spec_fingerprint(spec));
}

bool stats_equal(const cyber_llama::activation_patch::PatchStats & a,
                 const cyber_llama::activation_patch::PatchStats & b) {
    return a.site_count == b.site_count && a.resolved_sites == b.resolved_sites &&
           a.touched_elements == b.touched_elements &&
           a.total_elements == b.total_elements &&
           a.touched_fraction == b.touched_fraction &&
           a.changed_elements == b.changed_elements &&
           a.max_abs_delta == b.max_abs_delta && a.l2_delta == b.l2_delta &&
           a.layer_count == b.layer_count && a.head_count == b.head_count &&
           a.token_count == b.token_count && a.feature_count == b.feature_count;
}

bool first_enabled_axis(const cyber_llama::activation_patch::PatchSite & site,
                        cyber_llama::activation_patch::SiteAxis * axis) {
    using namespace cyber_llama::activation_patch;
    if (site.layer.enabled) {
        *axis = SiteAxis::Layer;
        return true;
    }
    if (site.head.enabled) {
        *axis = SiteAxis::Head;
        return true;
    }
    if (site.token.enabled) {
        *axis = SiteAxis::Token;
        return true;
    }
    if (site.position.enabled) {
        *axis = SiteAxis::Position;
        return true;
    }
    if (site.feature.enabled) {
        *axis = SiteAxis::Feature;
        return true;
    }
    return false;
}

cyber_llama::activation_patch::AxisRange & range_for(
    cyber_llama::activation_patch::PatchSite & site,
    cyber_llama::activation_patch::SiteAxis axis) {
    using namespace cyber_llama::activation_patch;
    switch (axis) {
        case SiteAxis::Layer:
            return site.layer;
        case SiteAxis::Head:
            return site.head;
        case SiteAxis::Token:
            return site.token;
        case SiteAxis::Position:
            return site.position;
        case SiteAxis::Feature:
        default:
            return site.feature;
    }
}

std::vector<uint32_t> sorted_positions(
    const cyber_llama::activation_patch::ActivationTensor & tensor) {
    std::vector<uint32_t> positions = tensor.positions;
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()),
                    positions.end());
    return positions;
}

// Deterministic random-location control: randomizes the first enabled axis of
// every site, keeping the width and every other axis. Retries a few draws when
// the candidate resolves to nothing, then falls back to the original site.
cyber_llama::activation_patch::PatchSpec randomize_sites(
    const cyber_llama::activation_patch::PatchSpec & spec,
    const cyber_llama::activation_patch::ActivationTensor & tensor,
    uint64_t seed) {
    using namespace cyber_llama::activation_patch;
    PatchSpec out = spec;
    for (size_t i = 0; i < out.sites.size(); ++i) {
        PatchSite & site = out.sites[i];
        SiteAxis axis = SiteAxis::Layer;
        if (!first_enabled_axis(site, &axis)) {
            continue;
        }
        AxisRange & range = range_for(site, axis);
        const uint32_t extent = axis_extent(axis, tensor);
        const uint32_t width =
            range.stop > range.start ? range.stop - range.start : 0u;
        if (extent == 0 || width == 0 || width > extent) {
            continue;
        }
        uint64_t state = seed + 0x9E3779B97F4A7C15ull * (i + 1u);
        const PatchSite original = site;
        for (int attempt = 0; attempt < 8; ++attempt) {
            const uint64_t draw = splitmix64(state);
            if (axis == SiteAxis::Position) {
                const std::vector<uint32_t> positions = sorted_positions(tensor);
                if (positions.empty()) {
                    break;
                }
                const uint32_t start =
                    positions[static_cast<size_t>(draw % positions.size())];
                range.start = start;
                range.stop = start + width;
                if (range.stop < start || range.stop > extent) {
                    range.stop = extent;
                }
            } else {
                const uint32_t maxStart = extent - width;
                range.start = static_cast<uint32_t>(
                    draw % (static_cast<uint64_t>(maxStart) + 1u));
                range.stop = range.start + width;
            }
            std::vector<uint64_t> probe;
            std::string why;
            if (range.start < range.stop &&
                resolve_site(tensor, site, &probe, &why) == Status::Ok) {
                break;
            }
            site = original;
        }
    }
    std::sort(out.sites.begin(), out.sites.end(), site_less);
    return out;
}

// Resolves the union of sites to ascending unique indices.
cyber_llama::activation_patch::Status resolve_union(
    const cyber_llama::activation_patch::ActivationTensor & tensor,
    const std::vector<cyber_llama::activation_patch::PatchSite> & sites,
    std::vector<uint64_t> * out, std::string * reason) {
    using namespace cyber_llama::activation_patch;
    out->clear();
    const uint64_t total = element_count(tensor.dims);
    std::vector<uint8_t> seen(static_cast<size_t>(total), 0);
    for (const PatchSite & site : sites) {
        std::vector<uint64_t> indices;
        const Status status = resolve_site(tensor, site, &indices, reason);
        if (status != Status::Ok) {
            return status;
        }
        for (const uint64_t index : indices) {
            const size_t slot = static_cast<size_t>(index);
            if (!seen[slot]) {
                seen[slot] = 1;
                out->push_back(index);
            }
        }
    }
    if (out->empty()) {
        if (reason != nullptr) {
            *reason = "empty-sites";
        }
        return Status::EmptySites;
    }
    return Status::Ok;
}

std::string build_patch_receipt_json(
    const cyber_llama::activation_patch::PatchResult & r) {
    using namespace cyber_llama::activation_patch;
    const PatchStats & s = r.stats;
    std::string out = "{";
    out += "\"audit\":[";
    for (size_t i = 0; i < r.audit.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        const AuditEntry & e = r.audit[i];
        out += "{\"digest\":" + json_string(e.digest) +
               ",\"operation\":" + json_string(e.operation) +
               ",\"outcome\":" + json_string(e.outcome) +
               ",\"rights\":" + json_string(rights_class_name(e.rights)) +
               ",\"subject\":" + json_string(e.subject) + "}";
    }
    out += "],";
    out += "\"audit_sha256\":" + json_string(r.audit_sha256) + ",";
    out += "\"clean_sha256\":" + json_string(r.clean_sha256) + ",";
    out += "\"execution_class\":" + json_string(execution_class()) + ",";
    out += "\"mode\":" + json_string(patch_mode_name(r.spec.mode)) + ",";
    out += "\"patched_sha256\":" + json_string(r.patched_sha256) + ",";
    out += "\"reason\":" + json_string(r.reason) + ",";
    out += "\"schema\":" + json_string(kReceiptSchema) + ",";
    out += "\"site_count\":" + json_u64(static_cast<uint64_t>(r.spec.sites.size())) + ",";
    out += "\"source_sha256\":" + json_string(r.source_sha256) + ",";
    out += "\"spec_sha256\":" + json_string(r.spec_sha256) + ",";
    out += "\"stats\":{";
    out += "\"changed_elements\":" + json_u64(s.changed_elements) + ",";
    out += "\"feature_count\":" + json_u64(s.feature_count) + ",";
    out += "\"head_count\":" + json_u64(s.head_count) + ",";
    out += "\"l2_delta\":" + json_double(s.l2_delta) + ",";
    out += "\"layer_count\":" + json_u64(s.layer_count) + ",";
    out += "\"max_abs_delta\":" + json_double(s.max_abs_delta) + ",";
    out += "\"resolved_sites\":" + json_u64(s.resolved_sites) + ",";
    out += "\"site_count\":" + json_u64(s.site_count) + ",";
    out += "\"token_count\":" + json_u64(s.token_count) + ",";
    out += "\"total_elements\":" + json_u64(s.total_elements) + ",";
    out += "\"touched_elements\":" + json_u64(s.touched_elements) + ",";
    out += "\"touched_fraction\":" + json_double(s.touched_fraction);
    out += "},";
    out += "\"status\":" + json_string(status_name(r.status)) + ",";
    out += "\"strength\":" + json_double(r.spec.strength) + ",";
    out += "\"version\":" + json_u64(kReceiptVersion);
    out += "}";
    return out;
}

void seal_trace(cyber_llama::activation_patch::TraceReport & report) {
    using namespace cyber_llama::activation_patch;
    std::string out = "{";
    out += "\"edge_count\":" + json_u64(static_cast<uint64_t>(report.edge_count));
    out += ",\"effects\":[";
    for (size_t i = 0; i < report.effects.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        const TraceNodeEffect & e = report.effects[i];
        out += "{\"clean_score\":" + json_double(e.clean_score) +
               ",\"corrupted_score\":" + json_double(e.corrupted_score) +
               ",\"no_change\":" + json_bool(e.no_change) +
               ",\"node\":" + json_u64(static_cast<uint64_t>(e.node)) +
               ",\"patched_score\":" + json_double(e.patched_score) +
               ",\"recovery\":" + json_double(e.recovery) +
               ",\"restored\":" + json_bool(e.outcome_restored) + "}";
    }
    out += "],";
    out += "\"execution_class\":" + json_string(execution_class()) + ",";
    out += "\"node_count\":" + json_u64(static_cast<uint64_t>(report.effects.size())) + ",";
    out += "\"path_count\":" + json_u64(static_cast<uint64_t>(report.ranked.size())) + ",";
    out += "\"paths\":[";
    for (size_t i = 0; i < report.ranked.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        const TracePath & p = report.ranked[i];
        out += "{\"ids\":[";
        for (size_t k = 0; k < p.node_ids.size(); ++k) {
            if (k != 0) {
                out.push_back(',');
            }
            out += json_string(p.node_ids[k]);
        }
        out += "],\"nodes\":[";
        for (size_t k = 0; k < p.nodes.size(); ++k) {
            if (k != 0) {
                out.push_back(',');
            }
            out += json_u64(static_cast<uint64_t>(p.nodes[k]));
        }
        out += "],\"score\":" + json_double(p.score) + "}";
    }
    out += "],";
    out += "\"reason\":" + json_string(report.reason) + ",";
    out += "\"schema\":" + json_string(kTraceSchema) + ",";
    out += "\"status\":" + json_string(status_name(report.status)) + ",";
    out += "\"truncated\":" + json_bool(report.truncated) + ",";
    out += "\"version\":" + json_u64(kReceiptVersion);
    out += "}";
    report.canonical_json = out;
    report.receipt_sha256 = sha256_impl(out);
}

}  // namespace

namespace cyber_llama {
namespace activation_patch {

// -----------------------------------------------------------------------------
// Labels
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic prototype: classical CPU only, no quantum algorithm or "
           "speedup is claimed or modelled";
}

const char * status_name(Status status) noexcept {
    switch (status) {
        case Status::Ok:
            return "Ok";
        case Status::NoData:
            return "NoData";
        case Status::InvalidConfig:
            return "InvalidConfig";
        case Status::InvalidArgument:
            return "InvalidArgument";
        case Status::ShapeMismatch:
            return "ShapeMismatch";
        case Status::NonFinite:
            return "NonFinite";
        case Status::OutOfRange:
            return "OutOfRange";
        case Status::EmptySites:
            return "EmptySites";
        case Status::EmptySite:
            return "EmptySite";
        case Status::OverlappingSites:
            return "OverlappingSites";
        case Status::BandwidthExceeded:
            return "BandwidthExceeded";
        case Status::RightsDenied:
            return "RightsDenied";
        case Status::TamperDetected:
            return "TamperDetected";
        case Status::PathOverflow:
            return "PathOverflow";
        case Status::ModelInvalid:
            return "ModelInvalid";
        case Status::ZeroEffect:
            return "ZeroEffect";
        case Status::ZeroDirection:
            return "ZeroDirection";
    }
    return "Unknown";
}

bool reason_is_nodata(Status status) noexcept {
    switch (status) {
        case Status::EmptySites:
        case Status::EmptySite:
        case Status::PathOverflow:
        case Status::ZeroEffect:
        case Status::ZeroDirection:
        case Status::NoData:
            return true;
        default:
            return false;
    }
}

bool reason_is_red(Status status) noexcept {
    return status != Status::Ok && !reason_is_nodata(status);
}

bool status_is_error(Status status) noexcept { return status != Status::Ok; }

std::string status_token(Status status, const std::string & reason) {
    if (status == Status::Ok) {
        return "OBSERVED";
    }
    const std::string why = reason.empty() ? std::string("unspecified") : reason;
    if (reason_is_nodata(status)) {
        return "NODATA:" + why;
    }
    return "RED:" + why;
}

// -----------------------------------------------------------------------------
// Hashing
// -----------------------------------------------------------------------------

std::string sha256_hex(std::string_view data) { return sha256_impl(data); }

bool is_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != 64) {
        return false;
    }
    for (const char ch : hex) {
        const bool digit = ch >= '0' && ch <= '9';
        const bool lower = ch >= 'a' && ch <= 'f';
        if (!digit && !lower) {
            return false;
        }
    }
    return true;
}

bool verify_receipt(std::string_view canonical_json,
                    std::string_view digest) noexcept {
    if (!is_sha256_hex(digest)) {
        return false;
    }
    if (canonical_json.find("\"schema\":\"cyber-llama.") ==
        std::string_view::npos) {
        return false;
    }
    return sha256_impl(canonical_json) == digest;
}

// -----------------------------------------------------------------------------
// Tensors
// -----------------------------------------------------------------------------

bool operator==(const ActivationDims & a, const ActivationDims & b) noexcept {
    return a.layers == b.layers && a.heads == b.heads && a.tokens == b.tokens &&
           a.features == b.features;
}

bool operator!=(const ActivationDims & a, const ActivationDims & b) noexcept {
    return !(a == b);
}

uint64_t element_count(const ActivationDims & dims) noexcept {
    if (dims.layers == 0 || dims.heads == 0 || dims.tokens == 0 ||
        dims.features == 0) {
        return 0;
    }
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    uint64_t count = dims.layers;
    const uint64_t factors[3] = {dims.heads, dims.tokens, dims.features};
    for (const uint64_t factor : factors) {
        if (count > max / factor) {
            return max;  // saturate; validate_tensor rejects via caps first
        }
        count *= factor;
    }
    return count;
}

uint64_t ActivationTensor::index(uint32_t layer, uint32_t head, uint32_t token,
                                 uint32_t feature) const noexcept {
    return ((static_cast<uint64_t>(layer) * dims.heads + head) * dims.tokens +
            token) *
               dims.features +
           feature;
}

double ActivationTensor::at(uint32_t layer, uint32_t head, uint32_t token,
                            uint32_t feature) const noexcept {
    return values[static_cast<size_t>(index(layer, head, token, feature))];
}

double & ActivationTensor::at(uint32_t layer, uint32_t head, uint32_t token,
                              uint32_t feature) noexcept {
    return values[static_cast<size_t>(index(layer, head, token, feature))];
}

ActivationTensor make_tensor(const ActivationDims & dims) {
    ActivationTensor tensor;
    tensor.dims = dims;
    const uint64_t total = element_count(dims);
    if (total == 0 || total > kHardMaxElements) {
        return tensor;
    }
    tensor.positions.resize(dims.tokens);
    for (uint32_t token = 0; token < dims.tokens; ++token) {
        tensor.positions[token] = token;
    }
    tensor.values.assign(static_cast<size_t>(total), 0.0);
    return tensor;
}

Status validate_tensor(const ActivationTensor & tensor,
                       std::string * reason) noexcept {
    auto fail = [reason](Status status, const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return status;
    };
    const ActivationDims & d = tensor.dims;
    if (d.layers == 0 || d.heads == 0 || d.tokens == 0 || d.features == 0) {
        return fail(Status::ShapeMismatch, "dims-empty");
    }
    if (d.layers > kHardMaxLayers) {
        return fail(Status::OutOfRange, "layers-cap");
    }
    if (d.heads > kHardMaxHeads) {
        return fail(Status::OutOfRange, "heads-cap");
    }
    if (d.tokens > kHardMaxTokens) {
        return fail(Status::OutOfRange, "tokens-cap");
    }
    if (d.features > kHardMaxFeatures) {
        return fail(Status::OutOfRange, "features-cap");
    }
    const uint64_t total = element_count(d);
    if (total > kHardMaxElements) {
        return fail(Status::OutOfRange, "elements-cap");
    }
    if (static_cast<uint64_t>(tensor.values.size()) != total) {
        return fail(Status::ShapeMismatch, "values-size");
    }
    if (static_cast<uint64_t>(tensor.positions.size()) !=
        static_cast<uint64_t>(d.tokens)) {
        return fail(Status::ShapeMismatch, "positions-size");
    }
    for (const double value : tensor.values) {
        if (!std::isfinite(value)) {
            return fail(Status::NonFinite, "non-finite-value");
        }
    }
    if (reason != nullptr) {
        *reason = "ok";
    }
    return Status::Ok;
}

std::string tensor_sha256(const ActivationTensor & tensor) {
    return sha256_impl(tensor_fingerprint(tensor));
}

// -----------------------------------------------------------------------------
// Sites
// -----------------------------------------------------------------------------

const char * site_axis_name(SiteAxis axis) noexcept {
    switch (axis) {
        case SiteAxis::Layer:
            return "layer";
        case SiteAxis::Head:
            return "head";
        case SiteAxis::Token:
            return "token";
        case SiteAxis::Position:
            return "position";
        case SiteAxis::Feature:
            return "feature";
    }
    return "unknown";
}

AxisRange make_range(uint32_t start, uint32_t stop) noexcept {
    AxisRange range;
    range.enabled = true;
    range.start = start;
    range.stop = stop;
    return range;
}

PatchSite layer_site(uint32_t start, uint32_t stop) noexcept {
    PatchSite site;
    site.layer = make_range(start, stop);
    return site;
}

PatchSite head_site(uint32_t start, uint32_t stop) noexcept {
    PatchSite site;
    site.head = make_range(start, stop);
    return site;
}

PatchSite token_site(uint32_t start, uint32_t stop) noexcept {
    PatchSite site;
    site.token = make_range(start, stop);
    return site;
}

PatchSite position_site(uint32_t start, uint32_t stop) noexcept {
    PatchSite site;
    site.position = make_range(start, stop);
    return site;
}

PatchSite feature_site(uint32_t start, uint32_t stop) noexcept {
    PatchSite site;
    site.feature = make_range(start, stop);
    return site;
}

PatchSite cell_site(uint32_t layer, uint32_t head, uint32_t token,
                    uint32_t feature) noexcept {
    PatchSite site;
    site.layer = make_range(layer, layer + 1);
    site.head = make_range(head, head + 1);
    site.token = make_range(token, token + 1);
    site.feature = make_range(feature, feature + 1);
    return site;
}

PatchSite intersect_sites(const PatchSite & a, const PatchSite & b) noexcept {
    PatchSite out;
    const AxisRange * left[5] = {&a.layer, &a.head, &a.token, &a.position,
                                 &a.feature};
    const AxisRange * right[5] = {&b.layer, &b.head, &b.token, &b.position,
                                  &b.feature};
    AxisRange * dst[5] = {&out.layer, &out.head, &out.token, &out.position,
                          &out.feature};
    for (size_t i = 0; i < 5; ++i) {
        if (!left[i]->enabled) {
            *dst[i] = *right[i];
        } else if (!right[i]->enabled) {
            *dst[i] = *left[i];
        } else {
            dst[i]->enabled = true;
            dst[i]->start = std::max(left[i]->start, right[i]->start);
            dst[i]->stop = std::min(left[i]->stop, right[i]->stop);
        }
    }
    return out;
}

bool site_is_single_axis(const PatchSite & site, SiteAxis * axis) noexcept {
    const bool enabled[5] = {site.layer.enabled, site.head.enabled,
                            site.token.enabled, site.position.enabled,
                            site.feature.enabled};
    int count = 0;
    int which = -1;
    for (int i = 0; i < 5; ++i) {
        if (enabled[i]) {
            ++count;
            which = i;
        }
    }
    if (count != 1) {
        return false;
    }
    if (axis != nullptr) {
        *axis = static_cast<SiteAxis>(which);
    }
    return true;
}

uint32_t axis_extent(SiteAxis axis, const ActivationTensor & tensor) noexcept {
    switch (axis) {
        case SiteAxis::Layer:
            return tensor.dims.layers;
        case SiteAxis::Head:
            return tensor.dims.heads;
        case SiteAxis::Token:
            return tensor.dims.tokens;
        case SiteAxis::Feature:
            return tensor.dims.features;
        case SiteAxis::Position: {
            if (tensor.positions.empty()) {
                return 0;
            }
            uint32_t maxPosition = tensor.positions[0];
            for (const uint32_t position : tensor.positions) {
                maxPosition = std::max(maxPosition, position);
            }
            return maxPosition == std::numeric_limits<uint32_t>::max()
                       ? maxPosition
                       : maxPosition + 1;
        }
    }
    return 0;
}

Status resolve_site(const ActivationTensor & tensor, const PatchSite & site,
                    std::vector<uint64_t> * out_indices,
                    std::string * reason) noexcept {
    if (out_indices != nullptr) {
        out_indices->clear();
    }
    auto fail = [reason](Status status, const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return status;
    };
    if (tensor.positions.size() != static_cast<size_t>(tensor.dims.tokens)) {
        return fail(Status::ShapeMismatch, "positions-size");
    }
    const AxisRange * ranges[5] = {&site.layer, &site.head, &site.token,
                                  &site.position, &site.feature};
    const uint32_t extents[5] = {
        tensor.dims.layers, tensor.dims.heads, tensor.dims.tokens,
        axis_extent(SiteAxis::Position, tensor), tensor.dims.features};
    for (size_t i = 0; i < 5; ++i) {
        if (!ranges[i]->enabled) {
            continue;
        }
        if (ranges[i]->start >= ranges[i]->stop) {
            return fail(Status::OutOfRange, "site-range");
        }
        if (ranges[i]->stop > extents[i]) {
            return fail(Status::OutOfRange, "site-range");
        }
    }
    auto in_range = [](const AxisRange & range, uint32_t value) {
        return !range.enabled || (value >= range.start && value < range.stop);
    };
    if (out_indices == nullptr) {
        return fail(Status::InvalidArgument, "null-output");
    }
    for (uint32_t layer = 0; layer < tensor.dims.layers; ++layer) {
        if (!in_range(site.layer, layer)) {
            continue;
        }
        for (uint32_t head = 0; head < tensor.dims.heads; ++head) {
            if (!in_range(site.head, head)) {
                continue;
            }
            for (uint32_t token = 0; token < tensor.dims.tokens; ++token) {
                if (!in_range(site.token, token)) {
                    continue;
                }
                if (site.position.enabled &&
                    !in_range(site.position, tensor.positions[token])) {
                    continue;
                }
                for (uint32_t feature = 0; feature < tensor.dims.features;
                     ++feature) {
                    if (!in_range(site.feature, feature)) {
                        continue;
                    }
                    out_indices->push_back(
                        tensor.index(layer, head, token, feature));
                }
            }
        }
    }
    if (out_indices->empty()) {
        return fail(Status::EmptySite, "empty-site");
    }
    if (reason != nullptr) {
        *reason = "ok";
    }
    return Status::Ok;
}

// -----------------------------------------------------------------------------
// Config / spec
// -----------------------------------------------------------------------------

const char * patch_mode_name(PatchMode mode) noexcept {
    switch (mode) {
        case PatchMode::Overwrite:
            return "overwrite";
        case PatchMode::Mask:
            return "mask";
        case PatchMode::Add:
            return "add";
        case PatchMode::Scale:
            return "scale";
    }
    return "unknown";
}

bool patch_mode_uses_source(PatchMode mode) noexcept {
    return mode == PatchMode::Overwrite || mode == PatchMode::Add;
}

bool patch_mode_uses_strength(PatchMode mode) noexcept {
    return mode == PatchMode::Add || mode == PatchMode::Scale;
}

Status validate_config(const PatchConfig & config,
                       std::string * reason) noexcept {
    auto fail = [reason](Status status, const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return status;
    };
    if (config.max_sites == 0 || config.max_sites > kHardMaxSites) {
        return fail(Status::InvalidConfig, "max-sites");
    }
    if (config.max_elements == 0 || config.max_elements > kHardMaxElements) {
        return fail(Status::InvalidConfig, "max-elements");
    }
    if (!std::isfinite(config.max_fraction) || config.max_fraction <= 0.0 ||
        config.max_fraction > 1.0) {
        return fail(Status::InvalidConfig, "max-fraction");
    }
    if (reason != nullptr) {
        *reason = "ok";
    }
    return Status::Ok;
}

Status validate_spec(const PatchSpec & spec, const PatchConfig & config,
                     std::string * reason) noexcept {
    auto fail = [reason](Status status, const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return status;
    };
    if (spec.sites.empty()) {
        return fail(Status::EmptySites, "empty-sites");
    }
    if (spec.mode != PatchMode::Overwrite && spec.mode != PatchMode::Mask &&
        spec.mode != PatchMode::Add && spec.mode != PatchMode::Scale) {
        return fail(Status::InvalidConfig, "mode");
    }
    if (!std::isfinite(spec.strength)) {
        return fail(Status::InvalidConfig, "strength-non-finite");
    }
    if (patch_mode_uses_strength(spec.mode) &&
        (spec.strength < -kMaxStrength || spec.strength > kMaxStrength)) {
        return fail(Status::InvalidConfig, "strength-range");
    }
    if (spec.mode == PatchMode::Scale && spec.strength < 0.0) {
        return fail(Status::InvalidConfig, "scale-negative");
    }
    if (static_cast<uint64_t>(spec.sites.size()) >
        static_cast<uint64_t>(config.max_sites)) {
        return fail(Status::BandwidthExceeded, "site-budget");
    }
    for (const PatchSite & site : spec.sites) {
        const AxisRange * siteRanges[5] = {&site.layer, &site.head, &site.token,
                                          &site.position, &site.feature};
        for (size_t i = 0; i < 5; ++i) {
            if (siteRanges[i]->enabled &&
                siteRanges[i]->start >= siteRanges[i]->stop) {
                return fail(Status::OutOfRange, "site-range");
            }
        }
    }
    if (reason != nullptr) {
        *reason = "ok";
    }
    return Status::Ok;
}

// -----------------------------------------------------------------------------
// Rights / audit
// -----------------------------------------------------------------------------

const char * rights_class_name(RightsClass cls) noexcept {
    switch (cls) {
        case RightsClass::Public:
            return "public";
        case RightsClass::Internal:
            return "internal";
        case RightsClass::UnknownQuarantine:
            return "unknown-quarantine";
    }
    return "unknown";
}

Status check_rights(const RightsContext & rights,
                    std::string * reason) noexcept {
    auto fail = [reason](Status status, const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return status;
    };
    if (rights.material == RightsClass::UnknownQuarantine) {
        return fail(Status::RightsDenied, "rights-quarantine");
    }
    if (static_cast<int>(rights.material) >
        static_cast<int>(rights.max_export)) {
        return fail(Status::RightsDenied, "rights-export");
    }
    if (rights.principal.empty()) {
        return fail(Status::RightsDenied, "rights-principal");
    }
    if (reason != nullptr) {
        *reason = "granted";
    }
    return Status::Ok;
}

std::string audit_entry_digest(const AuditEntry & entry) {
    std::string payload = entry.operation;
    payload.push_back('|');
    payload += entry.subject;
    payload.push_back('|');
    payload += rights_class_name(entry.rights);
    payload.push_back('|');
    payload += entry.outcome;
    return sha256_impl(payload);
}

std::string audit_log_sha256(const std::vector<AuditEntry> & entries) {
    std::string payload;
    for (const AuditEntry & entry : entries) {
        payload += entry.digest;
        payload.push_back('\n');
    }
    return sha256_impl(payload);
}

// -----------------------------------------------------------------------------
// Executor
// -----------------------------------------------------------------------------

PatchResult apply_patch(const ActivationTensor & clean,
                        const ActivationTensor & source, const PatchSpec & spec,
                        const PatchConfig & config,
                        const RightsContext & rights) noexcept {
    PatchResult r;
    r.spec = spec;
    std::sort(r.spec.sites.begin(), r.spec.sites.end(), site_less);
    r.stats.site_count = static_cast<uint32_t>(r.spec.sites.size());
    r.clean_sha256 = tensor_sha256(clean);
    r.source_sha256 = tensor_sha256(source);
    r.spec_sha256 = spec_sha256(r.spec);
    r.patched = clean;
    r.patched_sha256 = r.clean_sha256;

    auto add_audit = [&r, &rights](const char * operation,
                                  const std::string & subject,
                                  const char * outcome) {
        AuditEntry entry;
        entry.operation = operation;
        entry.subject = subject;
        entry.rights = rights.material;
        entry.outcome = outcome;
        entry.digest = audit_entry_digest(entry);
        if (rights.audit) {
            r.audit.push_back(std::move(entry));
        }
    };
    auto seal = [&r]() {
        r.audit_sha256 = audit_log_sha256(r.audit);
        r.canonical_json = build_patch_receipt_json(r);
        r.receipt_sha256 = sha256_impl(r.canonical_json);
    };
    auto reject = [&r, &clean, &add_audit, &seal](Status status,
                                                 const std::string & why) {
        r.status = status;
        r.reason = why;
        r.patched = clean;
        r.patched_sha256 = r.clean_sha256;
        add_audit("patch", r.spec_sha256, "rejected");
        seal();
    };

    std::string why;
    Status status = check_rights(rights, &why);
    add_audit("rights",
              rights.principal.empty() ? std::string("anonymous")
                                       : rights.principal,
              status == Status::Ok ? "granted" : "denied");
    if (status != Status::Ok) {
        r.status = status;
        r.reason = why;
        seal();
        return r;
    }

    status = validate_config(config, &why);
    if (status != Status::Ok) {
        reject(status, why);
        return r;
    }
    status = validate_spec(r.spec, config, &why);
    if (status != Status::Ok) {
        reject(status, why);
        return r;
    }
    status = validate_tensor(clean, &why);
    if (status != Status::Ok) {
        reject(status, why);
        return r;
    }
    status = validate_tensor(source, &why);
    if (status != Status::Ok) {
        reject(status, why);
        return r;
    }
    if (clean.dims != source.dims) {
        reject(Status::ShapeMismatch, "dims-mismatch");
        return r;
    }
    if (clean.positions != source.positions) {
        reject(Status::ShapeMismatch, "positions-mismatch");
        return r;
    }

    const uint64_t total = element_count(clean.dims);
    r.stats.total_elements = total;
    std::vector<uint8_t> touched(static_cast<size_t>(total), 0);
    std::vector<uint8_t> layerHit(clean.dims.layers, 0);
    std::vector<uint8_t> headHit(clean.dims.heads, 0);
    std::vector<uint8_t> tokenHit(clean.dims.tokens, 0);
    std::vector<uint8_t> featureHit(clean.dims.features, 0);
    ActivationTensor working = clean;
    uint64_t touchedCount = 0;
    uint64_t changedCount = 0;
    double maxAbs = 0.0;
    double l2 = 0.0;

    for (const PatchSite & site : r.spec.sites) {
        std::vector<uint64_t> indices;
        status = resolve_site(clean, site, &indices, &why);
        if (status != Status::Ok) {
            reject(status, why);
            return r;
        }
        ++r.stats.resolved_sites;
        for (const uint64_t index : indices) {
            const size_t slot = static_cast<size_t>(index);
            if (touched[slot]) {
                if (!config.allow_overlap) {
                    reject(Status::OverlappingSites, "overlapping-sites");
                    return r;
                }
                continue;
            }
            touched[slot] = 1;
            ++touchedCount;
            const double cleanValue = clean.values[slot];
            const double sourceValue = source.values[slot];
            double outValue = cleanValue;
            switch (r.spec.mode) {
                case PatchMode::Overwrite:
                    outValue = sourceValue;
                    break;
                case PatchMode::Mask:
                    outValue = 0.0;
                    break;
                case PatchMode::Add:
                    outValue =
                        cleanValue + r.spec.strength * (sourceValue - cleanValue);
                    break;
                case PatchMode::Scale:
                    outValue = cleanValue * r.spec.strength;
                    break;
            }
            working.values[slot] = outValue;
            const double delta = outValue - cleanValue;
            if (delta != 0.0) {
                ++changedCount;
                const double magnitude = std::fabs(delta);
                maxAbs = std::max(maxAbs, magnitude);
                l2 += delta * delta;
            }
            uint64_t rem = index;
            const uint32_t feature =
                static_cast<uint32_t>(rem % clean.dims.features);
            rem /= clean.dims.features;
            const uint32_t token = static_cast<uint32_t>(rem % clean.dims.tokens);
            rem /= clean.dims.tokens;
            const uint32_t head = static_cast<uint32_t>(rem % clean.dims.heads);
            rem /= clean.dims.heads;
            const uint32_t layer = static_cast<uint32_t>(rem);
            layerHit[layer] = 1;
            headHit[head] = 1;
            tokenHit[token] = 1;
            featureHit[feature] = 1;
        }
        if (touchedCount > config.max_elements) {
            reject(Status::BandwidthExceeded, "element-budget");
            return r;
        }
    }

    const double fraction =
        total == 0 ? 0.0
                   : static_cast<double>(touchedCount) /
                         static_cast<double>(total);
    if (fraction > config.max_fraction) {
        reject(Status::BandwidthExceeded, "fraction-budget");
        return r;
    }

    r.patched = std::move(working);
    r.patched_sha256 = tensor_sha256(r.patched);
    r.stats.touched_elements = touchedCount;
    r.stats.touched_fraction = fraction;
    r.stats.changed_elements = changedCount;
    r.stats.max_abs_delta = maxAbs;
    r.stats.l2_delta = std::sqrt(l2);
    r.stats.layer_count =
        static_cast<uint32_t>(std::count(layerHit.begin(), layerHit.end(), 1));
    r.stats.head_count =
        static_cast<uint32_t>(std::count(headHit.begin(), headHit.end(), 1));
    r.stats.token_count =
        static_cast<uint32_t>(std::count(tokenHit.begin(), tokenHit.end(), 1));
    r.stats.feature_count = static_cast<uint32_t>(
        std::count(featureHit.begin(), featureHit.end(), 1));
    r.status = Status::Ok;
    r.reason = "applied";
    add_audit("patch", r.spec_sha256, "ok");
    seal();
    return r;
}

Status verify_patch_result(const ActivationTensor & clean,
                           const ActivationTensor & source, const PatchSpec & spec,
                           const PatchConfig & config,
                           const RightsContext & rights, const PatchResult & result,
                           std::string * reason) noexcept {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return Status::TamperDetected;
    };
    if (!verify_receipt(result.canonical_json, result.receipt_sha256)) {
        return fail("receipt-digest");
    }
    const PatchResult again =
        apply_patch(clean, source, spec, config, rights);
    if (again.receipt_sha256 != result.receipt_sha256) {
        return fail("receipt");
    }
    if (again.status != result.status || again.reason != result.reason) {
        return fail("status");
    }
    if (again.patched_sha256 != result.patched_sha256) {
        return fail("patched");
    }
    if (tensor_sha256(again.patched) != tensor_sha256(result.patched)) {
        return fail("patched-tensor");
    }
    if (!stats_equal(again.stats, result.stats)) {
        return fail("stats");
    }
    if (again.clean_sha256 != result.clean_sha256 ||
        again.source_sha256 != result.source_sha256 ||
        again.spec_sha256 != result.spec_sha256 ||
        again.audit_sha256 != result.audit_sha256) {
        return fail("binding");
    }
    if (reason != nullptr) {
        *reason = "ok";
    }
    return Status::Ok;
}

// -----------------------------------------------------------------------------
// Synthetic causal-circuit model
// -----------------------------------------------------------------------------

SyntheticCircuitModel::SyntheticCircuitModel(SyntheticModelConfig config)
    : config_(std::move(config)) {}

const SyntheticModelConfig & SyntheticCircuitModel::config() const noexcept {
    return config_;
}

Status SyntheticCircuitModel::validate(std::string * reason) const noexcept {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return Status::ModelInvalid;
    };
    const ActivationDims & d = config_.dims;
    if (d.layers == 0 || d.heads == 0 || d.tokens == 0 || d.features == 0) {
        return fail("dims-empty");
    }
    if (!std::isfinite(config_.bias) ||
        !std::isfinite(config_.label_threshold)) {
        return fail("non-finite-parameter");
    }
    auto check = [&d, &fail](const std::vector<CircuitCell> & cells) {
        for (const CircuitCell & cell : cells) {
            if (cell.layer >= d.layers || cell.head >= d.heads ||
                cell.token >= d.tokens || cell.feature >= d.features) {
                return fail("cell-out-of-range");
            }
            if (!std::isfinite(cell.weight)) {
                return fail("cell-non-finite");
            }
        }
        return Status::Ok;
    };
    Status status = check(config_.excitatory);
    if (status != Status::Ok) {
        return status;
    }
    status = check(config_.inhibitory);
    if (status != Status::Ok) {
        return status;
    }
    if (reason != nullptr) {
        *reason = "ok";
    }
    return Status::Ok;
}

Outcome SyntheticCircuitModel::evaluate(
    const ActivationTensor & activations) const {
    Outcome outcome;
    if (activations.dims != config_.dims) {
        return outcome;
    }
    if (static_cast<uint64_t>(activations.values.size()) !=
        element_count(config_.dims)) {
        return outcome;
    }
    double score = config_.bias;
    for (const CircuitCell & cell : config_.excitatory) {
        score += cell.weight * activations.at(cell.layer, cell.head, cell.token,
                                              cell.feature);
    }
    for (const CircuitCell & cell : config_.inhibitory) {
        score -= cell.weight * activations.at(cell.layer, cell.head, cell.token,
                                              cell.feature);
    }
    if (!std::isfinite(score)) {
        return outcome;
    }
    outcome.score = score;
    outcome.label = score >= config_.label_threshold ? 1 : 0;
    outcome.valid = true;
    return outcome;
}

// -----------------------------------------------------------------------------
// Counterfactual metrics / controls
// -----------------------------------------------------------------------------

PatchMetrics measure_patch(const ModelInterface & model,
                           const ActivationTensor & clean,
                           const ActivationTensor & corrupted,
                           const PatchResult & result) noexcept {
    PatchMetrics metrics;
    const Outcome cleanOutcome = model.evaluate(clean);
    const Outcome corruptedOutcome = model.evaluate(corrupted);
    const Outcome patchedOutcome = model.evaluate(result.patched);
    if (!cleanOutcome.valid || !corruptedOutcome.valid ||
        !patchedOutcome.valid) {
        return metrics;
    }
    metrics.valid = true;
    metrics.clean_score = cleanOutcome.score;
    metrics.corrupted_score = corruptedOutcome.score;
    metrics.patched_score = patchedOutcome.score;
    metrics.clean_label = cleanOutcome.label;
    metrics.corrupted_label = corruptedOutcome.label;
    metrics.patched_label = patchedOutcome.label;
    const double denominator = cleanOutcome.score - corruptedOutcome.score;
    const double scale =
        std::max(1.0, std::max(std::fabs(cleanOutcome.score),
                              std::fabs(corruptedOutcome.score)));
    if (std::fabs(denominator) > 1e-12 * scale) {
        metrics.recovery =
            (patchedOutcome.score - corruptedOutcome.score) / denominator;
    }
    metrics.outcome_restored = patchedOutcome.label == cleanOutcome.label &&
                               corruptedOutcome.label != cleanOutcome.label;
    metrics.no_change = std::fabs(patchedOutcome.score - corruptedOutcome.score) <=
                        1e-12 * scale;
    metrics.identical_to_clean =
        result.patched.dims == clean.dims &&
        result.patched.positions == clean.positions &&
        result.patched.values == clean.values;
    metrics.identical_to_corrupted =
        result.patched.dims == corrupted.dims &&
        result.patched.positions == corrupted.positions &&
        result.patched.values == corrupted.values;
    metrics.changed_elements = result.stats.changed_elements;
    metrics.max_abs_delta = result.stats.max_abs_delta;
    return metrics;
}

PatchEvaluation evaluate_patch(const ModelInterface & model,
                               const ActivationTensor & clean,
                               const ActivationTensor & corrupted,
                               const PatchSpec & spec,
                               const PatchConfig & config,
                               const RightsContext & rights) noexcept {
    PatchEvaluation evaluation;
    // Denoising direction: clean activations are patched into the corrupted run.
    evaluation.patch = apply_patch(corrupted, clean, spec, config, rights);
    evaluation.status = evaluation.patch.status;
    evaluation.reason = evaluation.patch.reason;
    if (evaluation.patch.status != Status::Ok) {
        return evaluation;
    }
    evaluation.metrics =
        measure_patch(model, clean, corrupted, evaluation.patch);

    PatchConfig controlConfig = config;
    controlConfig.run_controls = false;
    controlConfig.allow_overlap = true;

    evaluation.self_control.result =
        apply_patch(corrupted, corrupted, spec, controlConfig, rights);
    evaluation.self_control.metrics = measure_patch(
        model, clean, corrupted, evaluation.self_control.result);

    if (!config.run_controls) {
        return evaluation;
    }

    const PatchSpec randomSpec =
        randomize_sites(spec, clean, config.control_seed);
    evaluation.random_control.result =
        apply_patch(corrupted, clean, randomSpec, controlConfig, rights);
    evaluation.random_control.metrics = measure_patch(
        model, clean, corrupted, evaluation.random_control.result);

    ActivationTensor shuffledSource = clean;
    std::vector<uint64_t> indices;
    std::string why;
    if (resolve_union(clean, spec.sites, &indices, &why) == Status::Ok) {
        std::vector<double> values;
        values.reserve(indices.size());
        for (const uint64_t index : indices) {
            values.push_back(clean.values[static_cast<size_t>(index)]);
        }
        uint64_t state = config.control_seed;
        for (size_t k = values.size(); k > 1; --k) {
            const uint64_t draw = splitmix64(state);
            const size_t j = static_cast<size_t>(draw % k);
            std::swap(values[k - 1], values[j]);
        }
        for (size_t k = 0; k < indices.size(); ++k) {
            shuffledSource.values[static_cast<size_t>(indices[k])] = values[k];
        }
        evaluation.shuffled_control.result =
            apply_patch(corrupted, shuffledSource, spec, controlConfig, rights);
        evaluation.shuffled_control.metrics = measure_patch(
            model, clean, corrupted, evaluation.shuffled_control.result);
    } else {
        evaluation.shuffled_control.result.status = Status::EmptySites;
        evaluation.shuffled_control.result.reason = why;
    }
    return evaluation;
}

// -----------------------------------------------------------------------------
// Steering
// -----------------------------------------------------------------------------

SteeringPlan plan_steering(const ActivationTensor & clean,
                           const ActivationTensor & direction,
                           const SteeringSpec & steering) noexcept {
    SteeringPlan plan;
    std::string why;
    Status status = validate_tensor(clean, &why);
    if (status != Status::Ok) {
        plan.status = status;
        plan.reason = why;
        return plan;
    }
    status = validate_tensor(direction, &why);
    if (status != Status::Ok) {
        plan.status = status;
        plan.reason = why;
        return plan;
    }
    if (clean.dims != direction.dims) {
        plan.status = Status::ShapeMismatch;
        plan.reason = "dims-mismatch";
        return plan;
    }
    if (steering.sites.empty()) {
        plan.status = Status::EmptySites;
        plan.reason = "empty-sites";
        return plan;
    }
    if (!std::isfinite(steering.magnitude)) {
        plan.status = Status::InvalidConfig;
        plan.reason = "magnitude-non-finite";
        return plan;
    }
    if (std::fabs(steering.magnitude) > kMaxStrength) {
        plan.status = Status::InvalidConfig;
        plan.reason = "magnitude-range";
        return plan;
    }

    std::vector<uint64_t> indices;
    status = resolve_union(clean, steering.sites, &indices, &why);
    if (status != Status::Ok) {
        plan.status = status;
        plan.reason = why;
        return plan;
    }

    double l2 = 0.0;
    for (const uint64_t index : indices) {
        const double value = direction.values[static_cast<size_t>(index)];
        l2 += value * value;
    }
    l2 = std::sqrt(l2);
    plan.direction_l2 = l2;
    if (!(l2 > 0.0)) {
        plan.status = Status::ZeroDirection;
        plan.reason = "zero-direction";
        return plan;
    }
    const double scale =
        steering.unit_normalize ? steering.magnitude / l2 : steering.magnitude;
    plan.source = clean;
    for (const uint64_t index : indices) {
        const size_t slot = static_cast<size_t>(index);
        plan.source.values[slot] += scale * direction.values[slot];
        if (!std::isfinite(plan.source.values[slot])) {
            plan.status = Status::NonFinite;
            plan.reason = "steering-non-finite";
            return plan;
        }
    }
    plan.patch.sites = steering.sites;
    std::sort(plan.patch.sites.begin(), plan.patch.sites.end(), site_less);
    plan.patch.mode = PatchMode::Add;
    plan.patch.strength = 1.0;
    plan.touched_elements = static_cast<uint64_t>(indices.size());
    plan.status = Status::Ok;
    plan.reason = "planned";
    return plan;
}

// -----------------------------------------------------------------------------
// Causal tracing
// -----------------------------------------------------------------------------

TraceReport trace_paths(const ModelInterface & model,
                        const ActivationTensor & clean,
                        const ActivationTensor & corrupted,
                        const PathGraph & graph, const TraceConfig & config,
                        const RightsContext & rights) noexcept {
    TraceReport report;
    auto finish = [&report]() {
        seal_trace(report);
        return report;
    };
    auto fail = [&report](Status status, const std::string & why) {
        report.status = status;
        report.reason = why;
    };

    std::string why;
    const Status rightsStatus = check_rights(rights, &why);
    if (rightsStatus != Status::Ok) {
        fail(rightsStatus, why);
        return finish();
    }
    if (config.max_paths == 0 || config.max_paths > kHardMaxPaths) {
        fail(Status::InvalidConfig, "max-paths");
        return finish();
    }
    if (config.max_depth < 2) {
        fail(Status::InvalidConfig, "max-depth");
        return finish();
    }
    Status status = validate_tensor(clean, &why);
    if (status != Status::Ok) {
        fail(status, why);
        return finish();
    }
    status = validate_tensor(corrupted, &why);
    if (status != Status::Ok) {
        fail(status, why);
        return finish();
    }
    if (clean.dims != corrupted.dims || clean.positions != corrupted.positions) {
        fail(Status::ShapeMismatch, "run-mismatch");
        return finish();
    }
    if (graph.nodes.empty()) {
        fail(Status::InvalidArgument, "graph-empty");
        return finish();
    }
    if (graph.source >= graph.nodes.size() ||
        graph.sink >= graph.nodes.size() || graph.source == graph.sink) {
        fail(Status::InvalidArgument, "graph-endpoints");
        return finish();
    }
    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        if (graph.nodes[i].id.empty()) {
            fail(Status::InvalidArgument, "node-id-empty");
            return finish();
        }
        for (size_t j = i + 1; j < graph.nodes.size(); ++j) {
            if (graph.nodes[i].id == graph.nodes[j].id) {
                fail(Status::InvalidArgument, "node-id-duplicate");
                return finish();
            }
        }
    }
    report.edge_count = graph.edges.size();
    std::vector<std::pair<size_t, size_t>> edges;
    edges.reserve(graph.edges.size());
    for (const TraceEdge & edge : graph.edges) {
        if (edge.from >= graph.nodes.size() ||
            edge.to >= graph.nodes.size()) {
            fail(Status::InvalidArgument, "edge-endpoint");
            return finish();
        }
        if (edge.from == edge.to) {
            fail(Status::InvalidArgument, "edge-self-loop");
            return finish();
        }
        edges.emplace_back(edge.from, edge.to);
    }
    std::sort(edges.begin(), edges.end());
    if (std::adjacent_find(edges.begin(), edges.end()) != edges.end()) {
        fail(Status::InvalidArgument, "edge-duplicate");
        return finish();
    }

    RightsContext innerRights = rights;
    innerRights.audit = false;
    PatchConfig patchConfig;
    patchConfig.allow_overlap = true;
    patchConfig.run_controls = false;

    for (size_t i = 0; i < graph.nodes.size(); ++i) {
        const TraceNode & node = graph.nodes[i];
        if (node.layer >= clean.dims.layers ||
            (node.head_scoped && node.head >= clean.dims.heads)) {
            fail(Status::OutOfRange, "node-range");
            return finish();
        }
        PatchSite site = layer_site(node.layer, node.layer + 1);
        if (node.head_scoped) {
            site = intersect_sites(site, head_site(node.head, node.head + 1));
        }
        PatchSpec spec;
        spec.sites.push_back(site);
        spec.mode = PatchMode::Overwrite;
        const PatchResult result =
            apply_patch(corrupted, clean, spec, patchConfig, innerRights);
        if (result.status != Status::Ok) {
            fail(result.status, result.reason);
            return finish();
        }
        const PatchMetrics metrics =
            measure_patch(model, clean, corrupted, result);
        if (!metrics.valid) {
            fail(Status::ModelInvalid, "model-invalid");
            return finish();
        }
        TraceNodeEffect effect;
        effect.node = i;
        effect.clean_score = metrics.clean_score;
        effect.corrupted_score = metrics.corrupted_score;
        effect.patched_score = metrics.patched_score;
        effect.recovery = metrics.recovery;
        effect.outcome_restored = metrics.outcome_restored;
        effect.no_change = metrics.no_change;
        report.effects.push_back(effect);
    }

    std::vector<std::vector<size_t>> adjacency(graph.nodes.size());
    for (const auto & edge : edges) {
        adjacency[edge.first].push_back(edge.second);
    }

    std::vector<TracePath> paths;
    std::vector<size_t> stack;
    std::vector<uint8_t> visited(graph.nodes.size(), 0);
    bool truncated = false;
    std::function<void(size_t)> dfs = [&](size_t node) {
        if (paths.size() >= config.max_paths) {
            truncated = true;
            return;
        }
        stack.push_back(node);
        visited[node] = 1;
        if (node == graph.sink) {
            TracePath path;
            path.nodes = stack;
            for (const size_t index : stack) {
                path.node_ids.push_back(graph.nodes[index].id);
            }
            double score = 0.0;
            bool undefined = false;
            for (size_t k = 1; k + 1 < stack.size(); ++k) {
                const double recovery = report.effects[stack[k]].recovery;
                if (!std::isfinite(recovery)) {
                    undefined = true;
                    break;
                }
                score += recovery;
            }
            path.score = undefined
                             ? std::numeric_limits<double>::quiet_NaN()
                             : score;
            paths.push_back(std::move(path));
        } else if (stack.size() >= config.max_depth) {
            if (!adjacency[node].empty()) {
                truncated = true;
            }
        } else {
            for (const size_t next : adjacency[node]) {
                if (!visited[next]) {
                    dfs(next);
                }
            }
        }
        visited[node] = 0;
        stack.pop_back();
    };
    dfs(graph.source);

    std::stable_sort(paths.begin(), paths.end(),
                     [](const TracePath & a, const TracePath & b) {
                         const bool aNan = !std::isfinite(a.score);
                         const bool bNan = !std::isfinite(b.score);
                         if (aNan != bNan) {
                             return bNan;  // defined scores first
                         }
                         if (!aNan && a.score != b.score) {
                             return a.score > b.score;
                         }
                         return a.node_ids < b.node_ids;
                     });
    report.ranked = std::move(paths);
    report.truncated = truncated;
    if (report.ranked.empty()) {
        fail(Status::PathOverflow, "no-path");
    } else {
        report.status = Status::Ok;
        report.reason = "traced";
    }
    return finish();
}

bool verify_trace_receipt(const TraceReport & report) noexcept {
    if (!is_sha256_hex(report.receipt_sha256)) {
        return false;
    }
    if (report.canonical_json.find(
            "\"schema\":\"cyber-llama.activation-patch.trace\"") ==
        std::string::npos) {
        return false;
    }
    return sha256_impl(report.canonical_json) == report.receipt_sha256;
}

// -----------------------------------------------------------------------------
// RAII
// -----------------------------------------------------------------------------

ScopedTensorRestore::ScopedTensorRestore(ActivationTensor & target)
    : target_(target), saved_(target) {}

ScopedTensorRestore::~ScopedTensorRestore() {
    if (!committed_) {
        target_ = saved_;
    }
}

void ScopedTensorRestore::commit() noexcept { committed_ = true; }

bool ScopedTensorRestore::active() const noexcept { return !committed_; }

}  // namespace activation_patch
}  // namespace cyber_llama
