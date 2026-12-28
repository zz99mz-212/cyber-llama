#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "cyber_llama_ext.h"
#include "cyber_llama/kv_engine.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/mps_kv_seam.hpp"
#include "cyber_llama/beyond_ar.hpp"
#include "cyber_llama/native_physics.hpp"
#include "cyber_llama/hpc_vulkan.hpp"
#include "cyber_llama/looped_transformer.hpp"
#include "cyber_llama/vulkan_scheduler.hpp"

#include "llama-context.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#endif

namespace {

constexpr double   kPi              = 3.14159265358979323846;
constexpr int32_t  kMaxPosPerEmbd   = 16;
constexpr int32_t  kMaxSpectralK    = 256;

// "CKV1" lossless block codec constants.
constexpr uint8_t  kCkvMagic[4]     = {'C', 'K', 'V', '1'};
constexpr uint32_t kCkvVersion      = 1u;
constexpr size_t   kCkvHeaderBytes  = 40u;
constexpr size_t   kCkvBlockSize    = 65536u;
constexpr uint8_t  kCkvTagStored    = 0x00u;
constexpr uint8_t  kCkvTagComp      = 0x01u;
constexpr uint8_t  kCkvTagZeroBlock = 0x02u;
constexpr size_t   kCkvHashBits     = 12u;
constexpr size_t   kCkvHashSize     = static_cast<size_t>(1u) << kCkvHashBits;
constexpr size_t   kCkvMaxLitRun    = 64u;
constexpr size_t   kCkvMinZeroRun   = 4u;
constexpr size_t   kCkvMaxShortZero = 67u;
constexpr size_t   kCkvMinRleRun    = 3u;
constexpr size_t   kCkvMaxRleRun    = 65u;
constexpr size_t   kCkvMinMatch     = 4u;
constexpr size_t   kCkvMaxMatch     = 67u;
constexpr size_t   kCkvMaxDist      = 65535u;
constexpr uint64_t kFnvOffsetBasis  = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime        = 1099511628211ULL;

// Anti-prompt-basin-trap constants.
constexpr double   kBasinTrapEntropyNats = 1.2;
constexpr double   kBasinTrapEchoMass    = 0.72;
constexpr double   kMaxEchoPenalty       = 4.0;
constexpr double   kMaxBridgeGain        = 2.5;

uint64_t fnv1a_update(uint64_t h, const uint8_t * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t fnv1a_64(const uint8_t * data, size_t n) {
    return fnv1a_update(kFnvOffsetBasis, data, n);
}

void put_le16(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void put_le32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

void write_le32(uint8_t * dst, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

void write_le64(uint8_t * dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

uint16_t read_le16(const uint8_t * src) {
    return static_cast<uint16_t>(
            static_cast<uint16_t>(src[0]) |
            (static_cast<uint16_t>(src[1]) << 8));
}

uint32_t read_le32(const uint8_t * src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

uint64_t read_le64(const uint8_t * src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

uint32_t hash4(const uint8_t * p) {
    const uint32_t v = read_le32(p);
    return (v * 2654435761u) >> (32u - static_cast<uint32_t>(kCkvHashBits));
}

void flush_literals(std::vector<uint8_t> & out, const uint8_t * src, size_t start, size_t end) {
    while (start < end) {
        const size_t chunk = std::min(kCkvMaxLitRun, end - start);
        out.push_back(static_cast<uint8_t>(chunk - 1u));
        out.insert(out.end(), src + start, src + start + chunk);
        start += chunk;
    }
}

bool ckv_block_is_all_zero(const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (data[i] != 0u) {
            return false;
        }
    }
    return true;
}

// Encodes one block into out (appends tag + length + payload, choosing all-zero,
// compressed, or stored fallback so incompressible data expands by <= 5 bytes/block).
void ckv_encode_block(
        const uint8_t * data,
        size_t          len,
        std::vector<uint8_t> & comp_scratch,
        std::array<uint32_t, kCkvHashSize> & htab,
        std::vector<uint8_t> & out) {
    if (len == 0) {
        return;
    }
    if (ckv_block_is_all_zero(data, len)) {
        out.push_back(kCkvTagZeroBlock);
        put_le32(out, static_cast<uint32_t>(len));
        return;
    }

    comp_scratch.clear();
    htab.fill(std::numeric_limits<uint32_t>::max());

    size_t pos = 0;
    size_t lit_start = 0;

    while (pos < len) {
        // 1. Check zero run.
        if (data[pos] == 0u) {
            size_t run = 1;
            const size_t max_run = std::min(kCkvMaxDist, len - pos);
            while (run < max_run && data[pos + run] == 0u) {
                ++run;
            }
            if (run >= kCkvMinZeroRun) {
                flush_literals(comp_scratch, data, lit_start, pos);
                if (run <= kCkvMaxShortZero) {
                    comp_scratch.push_back(static_cast<uint8_t>(0x40u + (run - kCkvMinZeroRun)));
                } else {
                    comp_scratch.push_back(0x80u);
                    put_le16(comp_scratch, static_cast<uint16_t>(run));
                }
                pos += run;
                lit_start = pos;
                continue;
            }
        }

        // 2. Check repeated-byte RLE run.
        if (pos + kCkvMinRleRun <= len &&
            data[pos] == data[pos + 1] &&
            data[pos] == data[pos + 2]) {
            const uint8_t b = data[pos];
            size_t run = 3;
            const size_t max_run = std::min(kCkvMaxRleRun, len - pos);
            while (run < max_run && data[pos + run] == b) {
                ++run;
            }
            flush_literals(comp_scratch, data, lit_start, pos);
            comp_scratch.push_back(static_cast<uint8_t>(0x81u + (run - kCkvMinRleRun)));
            comp_scratch.push_back(b);
            pos += run;
            lit_start = pos;
            continue;
        }

        // 3. Check 4-byte LZ77 back-reference within 64 KiB window.
        if (pos + kCkvMinMatch <= len) {
            const uint32_t h = hash4(data + pos);
            const uint32_t cand = htab[h];
            htab[h] = static_cast<uint32_t>(pos);
            if (cand != std::numeric_limits<uint32_t>::max() &&
                cand < pos &&
                (pos - cand) <= kCkvMaxDist &&
                std::memcmp(data + cand, data + pos, kCkvMinMatch) == 0) {
                size_t mlen = kCkvMinMatch;
                const size_t max_mlen = std::min(kCkvMaxMatch, len - pos);
                while (mlen < max_mlen && data[cand + mlen] == data[pos + mlen]) {
                    ++mlen;
                }
                flush_literals(comp_scratch, data, lit_start, pos);
                comp_scratch.push_back(static_cast<uint8_t>(0xC0u + (mlen - kCkvMinMatch)));
                put_le16(comp_scratch, static_cast<uint16_t>(pos - cand));
                pos += mlen;
                lit_start = pos;
                continue;
            }
        }

        ++pos;
    }

    flush_literals(comp_scratch, data, lit_start, len);

    // Stored-block fallback when compression does not strictly save bytes.
    // Compressed block overhead: 1 tag + 4 raw_len + 4 comp_len = 9 bytes.
    // Stored block overhead:     1 tag + 4 raw_len = 5 bytes.
    if (comp_scratch.size() + 9u < len + 5u) {
        out.push_back(kCkvTagComp);
        put_le32(out, static_cast<uint32_t>(len));
        put_le32(out, static_cast<uint32_t>(comp_scratch.size()));
        out.insert(out.end(), comp_scratch.begin(), comp_scratch.end());
    } else {
        out.push_back(kCkvTagStored);
        put_le32(out, static_cast<uint32_t>(len));
        out.insert(out.end(), data, data + len);
    }
}

bool ckv_decode_payload(
        const uint8_t * payload,
        size_t          payload_size,
        size_t          expected_raw_size,
        std::vector<uint8_t> & out) {
    out.clear();
    out.reserve(expected_raw_size);

    size_t pos = 0;
    while (pos < payload_size) {
        const uint8_t tag = payload[pos++];
        if (payload_size - pos < 4u) {
            return false;
        }
        const uint32_t blk_raw_len = read_le32(payload + pos);
        pos += 4u;
        if (blk_raw_len == 0u || blk_raw_len > kCkvBlockSize) {
            return false;
        }
        if (expected_raw_size - out.size() < static_cast<size_t>(blk_raw_len)) {
            return false;
        }

        if (tag == kCkvTagZeroBlock) {
            out.resize(out.size() + static_cast<size_t>(blk_raw_len), 0u);
        } else if (tag == kCkvTagStored) {
            if (payload_size - pos < static_cast<size_t>(blk_raw_len)) {
                return false;
            }
            out.insert(out.end(), payload + pos, payload + pos + blk_raw_len);
            pos += static_cast<size_t>(blk_raw_len);
        } else if (tag == kCkvTagComp) {
            if (payload_size - pos < 4u) {
                return false;
            }
            const uint32_t blk_comp_len = read_le32(payload + pos);
            pos += 4u;
            if (payload_size - pos < static_cast<size_t>(blk_comp_len)) {
                return false;
            }
            const size_t blk_end = pos + static_cast<size_t>(blk_comp_len);
            const size_t out_blk_start = out.size();
            const size_t out_blk_target = out_blk_start + static_cast<size_t>(blk_raw_len);

            while (pos < blk_end) {
                const uint8_t ctrl = payload[pos++];
                if (ctrl <= 0x3Fu) {
                    const size_t lit_len = static_cast<size_t>(ctrl) + 1u;
                    if (blk_end - pos < lit_len || out_blk_target - out.size() < lit_len) {
                        return false;
                    }
                    out.insert(out.end(), payload + pos, payload + pos + lit_len);
                    pos += lit_len;
                } else if (ctrl <= 0x7Fu) {
                    const size_t zlen = static_cast<size_t>(ctrl - 0x40u) + kCkvMinZeroRun;
                    if (out_blk_target - out.size() < zlen) {
                        return false;
                    }
                    out.resize(out.size() + zlen, 0u);
                } else if (ctrl == 0x80u) {
                    if (blk_end - pos < 2u) {
                        return false;
                    }
                    const size_t zlen = static_cast<size_t>(read_le16(payload + pos));
                    pos += 2u;
                    if (zlen == 0u || out_blk_target - out.size() < zlen) {
                        return false;
                    }
                    out.resize(out.size() + zlen, 0u);
                } else if (ctrl <= 0xBFu) {
                    if (blk_end - pos < 1u) {
                        return false;
                    }
                    const size_t rlen = static_cast<size_t>(ctrl - 0x81u) + kCkvMinRleRun;
                    const uint8_t b = payload[pos++];
                    if (out_blk_target - out.size() < rlen) {
                        return false;
                    }
                    out.resize(out.size() + rlen, b);
                } else {
                    if (blk_end - pos < 2u) {
                        return false;
                    }
                    const size_t mlen = static_cast<size_t>(ctrl - 0xC0u) + kCkvMinMatch;
                    const size_t dist = static_cast<size_t>(read_le16(payload + pos));
                    pos += 2u;
                    const size_t blk_written = out.size() - out_blk_start;
                    if (dist == 0u || dist > blk_written || out_blk_target - out.size() < mlen) {
                        return false;
                    }
                    // Byte-by-byte copy handles overlapping matches safely.
                    for (size_t i = 0; i < mlen; ++i) {
                        out.push_back(out[out.size() - dist]);
                    }
                }
            }
            if (pos != blk_end || out.size() != out_blk_target) {
                return false;
            }
        } else {
            return false;
        }
    }

    return pos == payload_size && out.size() == expected_raw_size;
}

// Numerically stable max-shifted softmax stats (entropy in nats + optional echo mass).
// Expects sorted unique valid prompt tokens in prompt_unique if non-null.
int32_t compute_softmax_stats(
        const float * logits,
        int32_t       n_vocab,
        const std::vector<llama_token> * prompt_unique,
        double      * out_entropy,
        double      * out_echo_mass) {
    double max_logit = 0.0;
    int32_t n_finite = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            return -2;
        }
        if (std::isfinite(v)) {
            if (n_finite == 0 || v > max_logit) {
                max_logit = v;
            }
            ++n_finite;
        }
    }
    if (n_finite == 0) {
        return -3;
    }

    double sum_exp = 0.0;
    double weighted_shift = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v)) {
            continue;
        }
        const double s = v - max_logit;
        const double e = std::exp(s);
        sum_exp += e;
        weighted_shift += e * s;
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp) || !std::isfinite(weighted_shift)) {
        return -4;
    }

    double h = std::log(sum_exp) - (weighted_shift / sum_exp);
    if (!std::isfinite(h) || h < 0.0) {
        h = 0.0;
    }
    const double max_h = std::log(static_cast<double>(n_finite));
    if (h > max_h) {
        h = max_h;
    }
    if (out_entropy) {
        *out_entropy = h;
    }

    if (out_echo_mass) {
        double echo_exp = 0.0;
        if (prompt_unique) {
            for (llama_token tok : *prompt_unique) {
                const double v = static_cast<double>(logits[tok]);
                if (std::isfinite(v)) {
                    echo_exp += std::exp(v - max_logit);
                }
            }
        }
        double mass = echo_exp / sum_exp;
        if (!std::isfinite(mass) || mass < 0.0) {
            mass = 0.0;
        } else if (mass > 1.0) {
            mass = 1.0;
        }
        *out_echo_mass = mass;
    }

    return 0;
}

// Iterative in-place radix-2 Cooley-Tukey FFT on complex buffers of power-of-2 length.
void radix2_fft(std::vector<double> & re, std::vector<double> & im) {
    const size_t n = re.size();
    if (n <= 1) {
        return;
    }

    // Bit-reversal permutation.
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }

    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const double wlen_re = std::cos(ang);
        const double wlen_im = std::sin(ang);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (size_t j = 0; j < half; ++j) {
                const size_t u = i + j;
                const size_t v = u + half;
                const double t_re = re[v] * w_re - im[v] * w_im;
                const double t_im = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - t_re;
                im[v] = im[u] - t_im;
                re[u] += t_re;
                im[u] += t_im;
                const double next_w_re = w_re * wlen_re - w_im * wlen_im;
                const double next_w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
                w_im = next_w_im;
            }
        }
    }
}

#if defined(__linux__)

struct CpuTopologyEntry {
    uint32_t    cpu_id     = 0;
    uint32_t    package_id = 0;
    uint32_t    core_id    = 0;
    uint32_t    l3_kib     = 0;
    std::string l3_shared;
};

struct CpuTopologyInfo {
    uint32_t phys_cores      = 0;
    uint32_t logical_threads = 0;
    uint32_t ccx_count       = 0;
    uint32_t l3_kib_per_ccx  = 0;
    std::vector<CpuTopologyEntry> entries;
};

bool read_sysfs_line(const std::string & path, std::string & out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    if (!std::getline(ifs, out)) {
        return false;
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' || out.back() == '\t')) {
        out.pop_back();
    }
    return !out.empty();
}

bool parse_u32_strict(const std::string & s, uint32_t & out) {
    if (s.empty()) {
        return false;
    }
    for (unsigned char c : s) {
        if (!std::isdigit(c)) {
            return false;
        }
    }
    char * end = nullptr;
    const unsigned long val = std::strtoul(s.c_str(), &end, 10);
    if (!end || *end != '\0' || val > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

bool parse_cache_size_kib(const std::string & s, uint32_t & out_kib) {
    if (s.empty()) {
        return false;
    }
    size_t idx = 0;
    while (idx < s.size() && std::isdigit(static_cast<unsigned char>(s[idx]))) {
        ++idx;
    }
    if (idx == 0) {
        return false;
    }
    uint64_t val = 0;
    char * end = nullptr;
    const std::string num = s.substr(0, idx);
    const unsigned long long parsed = std::strtoull(num.c_str(), &end, 10);
    if (!end || *end != '\0') {
        return false;
    }
    val = static_cast<uint64_t>(parsed);

    const std::string suffix = s.substr(idx);
    uint64_t kib = 0;
    if (suffix.empty()) {
        kib = val / 1024ULL;
    } else if (suffix == "K" || suffix == "KiB" || suffix == "k") {
        kib = val;
    } else if (suffix == "M" || suffix == "MiB" || suffix == "m") {
        kib = val * 1024ULL;
    } else if (suffix == "G" || suffix == "GiB" || suffix == "g") {
        kib = val * 1024ULL * 1024ULL;
    } else {
        return false;
    }
    if (kib == 0 || kib > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out_kib = static_cast<uint32_t>(kib);
    return true;
}

bool is_cpu_dir_name(const char * name, uint32_t & out_id) {
    if (!name || std::strncmp(name, "cpu", 3) != 0 || name[3] == '\0') {
        return false;
    }
    return parse_u32_strict(std::string(name + 3), out_id);
}

int32_t probe_linux_cpu_topology(CpuTopologyInfo & info) {
    info = CpuTopologyInfo{};
    DIR * dir = ::opendir("/sys/devices/system/cpu");
    if (!dir) {
        return -2;
    }

    std::vector<uint32_t> cpu_ids;
    while (struct dirent * ent = ::readdir(dir)) {
        uint32_t id = 0;
        if (is_cpu_dir_name(ent->d_name, id)) {
            cpu_ids.push_back(id);
        }
    }
    ::closedir(dir);

    if (cpu_ids.empty()) {
        return -3;
    }
    std::sort(cpu_ids.begin(), cpu_ids.end());

    std::set<std::pair<uint32_t, uint32_t>> unique_cores;
    std::set<std::string> unique_ccx;
    uint32_t min_l3_kib = 0;

    for (uint32_t cpu_id : cpu_ids) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu_id);

        // Skip offline CPUs cleanly if the online file explicitly says 0.
        std::string online_str;
        if (read_sysfs_line(base + "/online", online_str)) {
            uint32_t online = 0;
            if (!parse_u32_strict(online_str, online) || online == 0) {
                continue;
            }
        }

        std::string core_str;
        if (!read_sysfs_line(base + "/topology/core_id", core_str)) {
            return -4;
        }
        uint32_t core_id = 0;
        if (!parse_u32_strict(core_str, core_id)) {
            return -4;
        }

        uint32_t package_id = 0;
        std::string pkg_str;
        if (read_sysfs_line(base + "/topology/physical_package_id", pkg_str)) {
            if (!parse_u32_strict(pkg_str, package_id)) {
                return -4;
            }
        }

        std::string shared_str;
        if (!read_sysfs_line(base + "/cache/index3/shared_cpu_list", shared_str)) {
            return -5;
        }

        std::string size_str;
        if (!read_sysfs_line(base + "/cache/index3/size", size_str)) {
            return -6;
        }
        uint32_t l3_kib = 0;
        if (!parse_cache_size_kib(size_str, l3_kib)) {
            return -6;
        }

        CpuTopologyEntry entry;
        entry.cpu_id     = cpu_id;
        entry.package_id = package_id;
        entry.core_id    = core_id;
        entry.l3_kib     = l3_kib;
        entry.l3_shared  = shared_str;
        info.entries.push_back(entry);

        unique_cores.emplace(package_id, core_id);
        unique_ccx.insert(shared_str);
        if (min_l3_kib == 0 || l3_kib < min_l3_kib) {
            min_l3_kib = l3_kib;
        }
    }

    if (info.entries.empty() || unique_cores.empty() || unique_ccx.empty() || min_l3_kib == 0) {
        return -7;
    }

    info.logical_threads = static_cast<uint32_t>(info.entries.size());
    info.phys_cores      = static_cast<uint32_t>(unique_cores.size());
    info.ccx_count       = static_cast<uint32_t>(unique_ccx.size());
    info.l3_kib_per_ccx  = min_l3_kib;
    return 0;
}

#endif // defined(__linux__)

bool parse_hour_env_strict(const char * env_name, int32_t & out_hour) {
    if (!env_name) {
        return false;
    }
    const char * raw = std::getenv(env_name);
    if (!raw || raw[0] == '\0') {
        return false;
    }
    int32_t val = 0;
    for (const char * p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
        val = val * 10 + (*p - '0');
        if (val > 23) {
            return false;
        }
    }
    out_hour = val;
    return true;
}

// Tri-state strict hour env read: distinguishes "unset" (default applies)
// from "set but invalid" (must fail closed with a typed reason, never a
// silent default). Returns 1 valid (out_hour set), 0 unset/empty, -1 invalid.
int32_t read_hour_env_strict(const char * env_name, int32_t & out_hour) {
    const char * raw = env_name ? std::getenv(env_name) : nullptr;
    if (!raw || raw[0] == '\0') {
        return 0;
    }
    return parse_hour_env_strict(env_name, out_hour) ? 1 : -1;
}

void write_cstr_bounded(char * dst, size_t cap, const char * msg) {
    if (!dst || cap == 0 || !msg) {
        return;
    }
    const size_t n = std::strlen(msg);
    const size_t copy_n = std::min(n, cap - 1u);
    std::memcpy(dst, msg, copy_n);
    dst[copy_n] = '\0';
}

bool dev_mode_token_truthy(std::string raw) {
    size_t a = 0;
    size_t b = raw.size();
    while (a < b && std::isspace(static_cast<unsigned char>(raw[a]))) {
        ++a;
    }
    while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) {
        --b;
    }
    std::string s;
    s.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

bool dev_mode_file_active() {
    const char * path_env = std::getenv("CYBER_LLAMA_DEV_MODE_FILE");
    std::string path;
    if (path_env && path_env[0] != '\0') {
        path = path_env;
    } else {
        const char * home = std::getenv("HOME");
        if (!home || home[0] == '\0') {
            return false;
        }
        path = std::string(home) + "/.config/cyber-llama/dev_mode";
    }
    std::ifstream f(path);
    if (!f.good()) {
        return false;
    }
    std::string line;
    if (!std::getline(f, line)) {
        return false;
    }
    // The toggle script writes "ON <timestamp> <reason>" or "OFF <timestamp>".
    // Only the first whitespace-delimited token decides; anything else is off.
    const size_t sp = line.find_first_of(" \t\r\n");
    if (sp != std::string::npos) {
        line.resize(sp);
    }
    return dev_mode_token_truthy(line);
}

bool cyber_llama_dev_mode_active() {
    const char * raw = std::getenv("CYBER_LLAMA_DEV_MODE");
    if (raw && raw[0] != '\0') {
        // Explicit per-process value wins, so =0 can force dev mode off even
        // when the on-disk toggle is ON.
        return dev_mode_token_truthy(raw);
    }
    return dev_mode_file_active();
}

} // namespace

namespace {

cyber_llama::mps::MpsKvSeamConfig mps_kv_seam_config_from_c(
        const cyber_llama_mps_kv_params * params) {
    cyber_llama::mps::MpsKvSeamConfig cfg;
    if (!params) {
        // Safe default for a NULL params pointer: CKV2 fallback stays on so a
        // snapshot can never be lost to an unconfigured MPS bound.
        cfg.fallback_to_ckv2 = true;
        return cfg;
    }
    cfg.max_rank              = params->max_rank;
    cfg.power_iters           = params->power_iters;
    cfg.max_rel_error         = params->max_rel_error;
    cfg.seed                  = params->seed;
    cfg.dim                   = params->dim;
    cfg.lossless_fallback     = params->lossless_fallback != 0u;
    cfg.fallback_to_ckv2      = params->fallback_to_ckv2 != 0u;
    cfg.min_tokens            = params->min_tokens;
    cfg.min_dim               = params->min_dim;
    cfg.min_compression_ratio = params->min_compression_ratio;
    return cfg;
}

void mps_kv_seam_stats_to_c(
        const cyber_llama::mps::MpsKvSeamStats & in,
        cyber_llama_mps_kv_stats               * out) {
    if (!out) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    out->status               = static_cast<int32_t>(in.status);
    out->codec                = static_cast<uint32_t>(in.codec);
    out->fallback_used        = in.fallback_used ? 1u : 0u;
    out->fallback_status      = static_cast<int32_t>(in.fallback_status);
    out->tokens               = in.tokens;
    out->dim                  = in.dim;
    out->rank_used            = in.rank_used;
    out->codec_flags          = in.codec_flags;
    out->lossless             = in.lossless ? 1u : 0u;
    out->rel_frobenius_error  = in.rel_frobenius_error;
    out->max_rel_error        = in.max_rel_error;
    out->compression_ratio    = in.compression_ratio;
    out->raw_bytes            = static_cast<uint64_t>(in.raw_bytes);
    out->wire_bytes           = static_cast<uint64_t>(in.wire_bytes);
}

} // namespace

// -----------------------------------------------------------------------------
// ABI v8: long-horizon CKV2 ring / shadow speculative handles
// -----------------------------------------------------------------------------
//
// Opaque C handles over the long_horizon_kv C++ classes. Defined here (not in
// the public header) so the frozen C ABI only ever exposes incomplete types.

struct cyber_llama_ckv2_ring {
    cyber_llama::horizon::MultiTurnKvRing ring;
    uint32_t                              k_zone_a         = 0;
    uint32_t                              hot_token_budget = 0;
    bool                                  initialized      = false;
};

struct cyber_llama_shadow_spec {
    cyber_llama::horizon::ShadowSpeculativeState state;
};

// The v8 stats structs are frozen: any layout change requires new functions in
// a later ABI version, never a reinterpretation of these types.
static_assert(sizeof(cyber_llama_ckv2_ring_stats) == 64,
              "cyber_llama_ckv2_ring_stats layout is frozen for ABI v8");
static_assert(sizeof(cyber_llama_shadow_spec_stats) == 80,
              "cyber_llama_shadow_spec_stats layout is frozen for ABI v8");

namespace {

void ckv2_ring_stats_to_c(
        const cyber_llama_ckv2_ring & in,
        cyber_llama_ckv2_ring_stats * out) {
    if (!out) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    const cyber_llama::horizon::MultiTurnKvStats s = in.ring.stats();
    out->status             = 0;
    out->zone_a_tokens      = s.zone_a_tokens;
    out->hot_tokens         = s.hot_tokens;
    out->total_turns        = static_cast<uint32_t>(
            std::min<size_t>(s.total_turns_seen, std::numeric_limits<uint32_t>::max()));
    out->cold_turns         = static_cast<uint32_t>(
            std::min<size_t>(s.cold_turns, std::numeric_limits<uint32_t>::max()));
    out->pinned_turns       = static_cast<uint32_t>(
            std::min<size_t>(s.pinned_turns, std::numeric_limits<uint32_t>::max()));
    out->zone_a_intact      = s.zone_a_intact ? 1u : 0u;
    out->all_pinned_intact  = s.all_pinned_intact ? 1u : 0u;
    out->last_codec_status  = static_cast<int32_t>(s.last_codec_status);
    out->cold_bytes         = static_cast<uint64_t>(s.cold_bytes);
    out->cold_raw_bytes     = static_cast<uint64_t>(s.cold_raw_bytes);
}

void shadow_spec_stats_to_c(
        const cyber_llama_shadow_spec & in,
        cyber_llama_shadow_spec_stats * out) {
    if (!out) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    const cyber_llama::horizon::ShadowSpeculativeState & s = in.state;
    out->status                    = 0;
    out->shadow_seq                = s.shadow_seq;
    out->work_seq                  = s.work_seq;
    out->adaptive_k                = s.adaptive_k;
    out->max_draft_k               = s.max_draft_k;
    out->committed_pos             = static_cast<int64_t>(s.committed_pos);
    out->total_drafted             = s.total_drafted;
    out->total_accepted            = s.total_accepted;
    out->total_emitted             = s.total_emitted;
    out->rollbacks                 = s.rollbacks;
    out->prefix_reprefills_avoided = s.prefix_reprefills_avoided;
    out->prefix_nodes              = static_cast<uint32_t>(
            std::min<size_t>(s.prefix_stats().total_nodes,
                             std::numeric_limits<uint32_t>::max()));
}

} // namespace

extern "C" {

CYBER_LLAMA_EXT_API int32_t cyber_llama_ext_abi_version(void) {
    return 8;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_probe_vulkan_vram(
        uint64_t * total_bytes,
        uint64_t * free_bytes) {
    if (!total_bytes && !free_bytes) {
        return -1;
    }
    if (total_bytes) {
        *total_bytes = 0;
    }
    if (free_bytes) {
        *free_bytes = 0;
    }

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        return -2;
    }

    size_t free_b = 0;
    size_t total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    if (total_b == 0) {
        return -3;
    }

    if (total_bytes) {
        *total_bytes = static_cast<uint64_t>(total_b);
    }
    if (free_bytes) {
        *free_bytes = static_cast<uint64_t>(free_b);
    }
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_eval_soft_prefix_gpu(
        struct llama_context * ctx,
        llama_token            bos,
        const float          * embd,
        int32_t                k,
        int32_t                n_embd,
        int32_t                n_pos_per_embd,
        int32_t                seq_id) {
    if (!ctx || !embd || bos < 0 || k <= 0 || n_embd <= 0 ||
        n_pos_per_embd <= 0 || n_pos_per_embd > kMaxPosPerEmbd || seq_id < 0) {
        return -1;
    }

    const struct llama_model * model = llama_get_model(ctx);
    if (!model) {
        return -2;
    }

    const int32_t model_n_embd_inp = llama_model_n_embd_inp(model);
    if (n_embd != model_n_embd_inp) {
        return -3;
    }

    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (static_cast<uint32_t>(seq_id) >= n_seq_max) {
        return -4;
    }

    const uint32_t n_batch_u = llama_n_batch(ctx);
    const int32_t max_chunk = static_cast<int32_t>(n_batch_u > 0 ? n_batch_u : 1u);

    try {
        llama_seq_id sid = static_cast<llama_seq_id>(seq_id);

        // Segment 1: BOS token at pos = 0.
        std::vector<llama_pos> bos_pos(static_cast<size_t>(n_pos_per_embd), 0);
        llama_token bos_tok = bos;
        int32_t bos_n_seq = 1;
        llama_seq_id * bos_seq_ptr = &sid;
        int8_t bos_logits = 0;

        llama_batch bos_batch = {};
        bos_batch.n_tokens = 1;
        bos_batch.token    = &bos_tok;
        bos_batch.embd     = nullptr;
        bos_batch.pos      = bos_pos.data();
        bos_batch.n_seq_id = &bos_n_seq;
        bos_batch.seq_id   = &bos_seq_ptr;
        bos_batch.logits   = &bos_logits;

        const int32_t bos_rc = llama_decode(ctx, bos_batch);
        if (bos_rc != 0) {
            return bos_rc < 0 ? bos_rc : (-10 - bos_rc);
        }

        // Segment 2: k float embeddings starting at pos = 1 with M-RoPE-safe planar stride.
        std::vector<llama_pos> pos_buf;
        std::vector<int32_t> n_seq_buf;
        std::vector<llama_seq_id *> seq_ptr_buf;
        std::vector<int8_t> logits_buf;

        for (int32_t off = 0; off < k; off += max_chunk) {
            const int32_t chunk_k = std::min(max_chunk, k - off);
            pos_buf.resize(static_cast<size_t>(chunk_k) * static_cast<size_t>(n_pos_per_embd));
            n_seq_buf.assign(static_cast<size_t>(chunk_k), 1);
            seq_ptr_buf.assign(static_cast<size_t>(chunk_k), &sid);
            logits_buf.assign(static_cast<size_t>(chunk_k), 0);

            for (int32_t j = 0; j < n_pos_per_embd; ++j) {
                const size_t row = static_cast<size_t>(j) * static_cast<size_t>(chunk_k);
                for (int32_t i = 0; i < chunk_k; ++i) {
                    pos_buf[row + static_cast<size_t>(i)] = static_cast<llama_pos>(1 + off + i);
                }
            }
            if (off + chunk_k == k) {
                logits_buf[static_cast<size_t>(chunk_k - 1)] = 1;
            }

            llama_batch embd_batch = {};
            embd_batch.n_tokens = chunk_k;
            embd_batch.token    = nullptr;
            embd_batch.embd     = const_cast<float *>(embd + static_cast<size_t>(off) * static_cast<size_t>(n_embd));
            embd_batch.pos      = pos_buf.data();
            embd_batch.n_seq_id = n_seq_buf.data();
            embd_batch.seq_id   = seq_ptr_buf.data();
            embd_batch.logits   = logits_buf.data();

            const int32_t rc = llama_decode(ctx, embd_batch);
            if (rc != 0) {
                return rc < 0 ? rc : (-20 - rc);
            }
        }
    } catch (...) {
        return -99;
    }

    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_apply_latent_perturbation(
        struct llama_context * ctx,
        const float          * delta,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end) {
    if (!ctx) {
        return -1;
    }
    if (!delta) {
        return llama_set_adapter_cvec(ctx, nullptr, 0, 0, -1, -1);
    }
    if (len == 0 || n_embd <= 0 || il_start < 0 || il_end < il_start) {
        return -2;
    }
    if (len < static_cast<size_t>(n_embd)) {
        return -3;
    }
    return llama_set_adapter_cvec(ctx, delta, len, n_embd, il_start, il_end);
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_spectral_entropy_logits(
        const float * logits,
        int32_t       n_vocab,
        double      * shannon_entropy,
        double      * spectral_flatness) {
    if (!logits || n_vocab <= 0 || (!shannon_entropy && !spectral_flatness)) {
        return -1;
    }

    if (shannon_entropy) {
        *shannon_entropy = 0.0;
    }
    if (spectral_flatness) {
        *spectral_flatness = 0.0;
    }

    // Pass 1: validate finiteness (allowing -inf for masked logits) and locate max.
    double max_logit = 0.0;
    int32_t n_finite = 0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isnan(v) || (std::isinf(v) && v > 0.0)) {
            return -2;
        }
        if (std::isfinite(v)) {
            if (n_finite == 0 || v > max_logit) {
                max_logit = v;
            }
            ++n_finite;
        }
    }
    if (n_finite == 0) {
        return -3;
    }

    // Pass 2: numerically stable max-shifted softmax Shannon entropy in nats.
    if (shannon_entropy) {
        double sum_exp = 0.0;
        double weighted_shift = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const double v = static_cast<double>(logits[i]);
            if (!std::isfinite(v)) {
                continue;
            }
            const double s = v - max_logit;
            const double e = std::exp(s);
            sum_exp += e;
            weighted_shift += e * s;
        }
        if (!(sum_exp > 0.0) || !std::isfinite(sum_exp) || !std::isfinite(weighted_shift)) {
            return -4;
        }
        double h = std::log(sum_exp) - (weighted_shift / sum_exp);
        if (!std::isfinite(h) || h < 0.0) {
            h = 0.0;
        }
        const double max_h = std::log(static_cast<double>(n_finite));
        if (h > max_h) {
            h = max_h;
        }
        *shannon_entropy = h;
    }

    // Pass 3: radix-2 power-spectrum flatness over sorted top-K zero-padded logits.
    if (spectral_flatness) {
        try {
            const int32_t top_k = std::min(n_finite, kMaxSpectralK);
            std::vector<double> finite_vals;
            finite_vals.reserve(static_cast<size_t>(n_finite));
            for (int32_t i = 0; i < n_vocab; ++i) {
                const double v = static_cast<double>(logits[i]);
                if (std::isfinite(v)) {
                    finite_vals.push_back(v);
                }
            }
            if (static_cast<size_t>(top_k) < finite_vals.size()) {
                std::partial_sort(
                        finite_vals.begin(),
                        finite_vals.begin() + top_k,
                        finite_vals.end(),
                        std::greater<double>());
                finite_vals.resize(static_cast<size_t>(top_k));
            } else {
                std::sort(finite_vals.begin(), finite_vals.end(), std::greater<double>());
            }

            double mean_top = 0.0;
            for (double v : finite_vals) {
                mean_top += v - max_logit;
            }
            mean_top /= static_cast<double>(top_k);

            size_t fft_n = 2;
            while (fft_n < static_cast<size_t>(top_k)) {
                fft_n <<= 1;
            }

            std::vector<double> re(fft_n, 0.0);
            std::vector<double> im(fft_n, 0.0);
            double energy = 0.0;
            for (int32_t i = 0; i < top_k; ++i) {
                const double centered = (finite_vals[static_cast<size_t>(i)] - max_logit) - mean_top;
                re[static_cast<size_t>(i)] = centered;
                energy += centered * centered;
            }

            if (energy <= 1e-24) {
                // Constant / uniform top-K logits are maximally flat.
                *spectral_flatness = 1.0;
            } else {
                const double inv_rms = 1.0 / std::sqrt(energy / static_cast<double>(top_k));
                for (int32_t i = 0; i < top_k; ++i) {
                    re[static_cast<size_t>(i)] *= inv_rms;
                }
                radix2_fft(re, im);
                constexpr double kEps = 1e-18;
                const size_t b_start = 1; // exclude DC (identically zero for mean-centered non-padded input)
                const size_t b_end = fft_n / 2 + 1;
                const size_t n_bins = b_end - b_start;
                double log_sum = 0.0;
                double arith_sum = 0.0;
                for (size_t b = b_start; b < b_end; ++b) {
                    const double power = re[b] * re[b] + im[b] * im[b];
                    const double p_safe = (std::isfinite(power) && power > 0.0) ? power : 0.0;
                    log_sum += std::log(p_safe + kEps);
                    arith_sum += p_safe + kEps;
                }
                const double geo_mean = std::exp(log_sum / static_cast<double>(n_bins));
                const double arith_mean = arith_sum / static_cast<double>(n_bins);
                double flatness = (arith_mean > 0.0) ? (geo_mean / arith_mean) : 0.0;
                if (!std::isfinite(flatness) || flatness < 0.0) {
                    flatness = 0.0;
                } else if (flatness > 1.0) {
                    flatness = 1.0;
                }
                *spectral_flatness = flatness;
            }
        } catch (...) {
            return -99;
        }
    }

    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_compress_snapshot(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint8_t              * dst,
        size_t                 dst_cap,
        size_t               * out_compressed_bytes,
        size_t               * out_raw_bytes,
        double               * out_ratio) {
    if (out_compressed_bytes) {
        *out_compressed_bytes = 0;
    }
    if (out_raw_bytes) {
        *out_raw_bytes = 0;
    }
    if (out_ratio) {
        *out_ratio = 0.0;
    }

    if (!ctx || seq_id < 0) {
        return -1;
    }
    if (!dst && dst_cap > 0) {
        return -1;
    }

    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (static_cast<uint32_t>(seq_id) >= n_seq_max) {
        return -1;
    }

    const size_t est_size = llama_state_seq_get_size(ctx, seq_id);
    if (est_size == 0) {
        return -3;
    }

    try {
        std::vector<uint8_t> raw(est_size);
        const size_t raw_size = llama_state_seq_get_data(ctx, raw.data(), raw.size(), seq_id);
        if (raw_size == 0 || raw_size > est_size) {
            return -4;
        }
        raw.resize(raw_size);

        const uint64_t raw_fnv = fnv1a_64(raw.data(), raw.size());

        std::vector<uint8_t> wire;
        wire.reserve(kCkvHeaderBytes + raw.size() / 2u + 64u);
        wire.resize(kCkvHeaderBytes, 0u);

        std::vector<uint8_t> comp_scratch;
        comp_scratch.reserve(kCkvBlockSize + 64u);
        std::array<uint32_t, kCkvHashSize> htab;

        for (size_t off = 0; off < raw.size(); off += kCkvBlockSize) {
            const size_t blk_len = std::min(kCkvBlockSize, raw.size() - off);
            ckv_encode_block(raw.data() + off, blk_len, comp_scratch, htab, wire);
        }

        const uint64_t payload_size = static_cast<uint64_t>(wire.size() - kCkvHeaderBytes);
        std::memcpy(wire.data(), kCkvMagic, sizeof(kCkvMagic));
        write_le32(wire.data() + 4, kCkvVersion);
        write_le64(wire.data() + 8, static_cast<uint64_t>(raw.size()));
        write_le64(wire.data() + 16, payload_size);
        write_le64(wire.data() + 24, raw_fnv);

        uint64_t wire_fnv = fnv1a_update(kFnvOffsetBasis, wire.data(), 32u);
        if (payload_size > 0) {
            wire_fnv = fnv1a_update(wire_fnv, wire.data() + kCkvHeaderBytes, static_cast<size_t>(payload_size));
        }
        write_le64(wire.data() + 32, wire_fnv);

        const size_t total = wire.size();
        const double ratio = (total > 0)
                ? (static_cast<double>(raw.size()) / static_cast<double>(total))
                : 0.0;

        if (out_compressed_bytes) {
            *out_compressed_bytes = total;
        }
        if (out_raw_bytes) {
            *out_raw_bytes = raw.size();
        }
        if (out_ratio) {
            *out_ratio = ratio;
        }

        // Size-probe mode: dst == NULL && dst_cap == 0.
        if (!dst && dst_cap == 0) {
            return 0;
        }

        // Fail-closed: never silently truncate.
        if (dst_cap < total) {
            return -2;
        }

        std::memcpy(dst, wire.data(), total);
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_restore_snapshot(
        struct llama_context * ctx,
        llama_seq_id           dst_seq_id,
        const uint8_t        * src,
        size_t                 src_bytes) {
    if (!ctx || !src || dst_seq_id < 0 || src_bytes < kCkvHeaderBytes) {
        return -1;
    }
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (static_cast<uint32_t>(dst_seq_id) >= n_seq_max) {
        return -1;
    }

    // Validate header magic, version, and exact frame bounds.
    if (std::memcmp(src, kCkvMagic, sizeof(kCkvMagic)) != 0) {
        return -2;
    }
    const uint32_t version = read_le32(src + 4);
    if (version != kCkvVersion) {
        return -2;
    }
    const uint64_t raw_size = read_le64(src + 8);
    const uint64_t payload_size = read_le64(src + 16);
    const uint64_t expected_raw_fnv = read_le64(src + 24);
    const uint64_t expected_wire_fnv = read_le64(src + 32);

    if (raw_size == 0 || payload_size != static_cast<uint64_t>(src_bytes - kCkvHeaderBytes)) {
        return -3;
    }

    // Defense 1: verify wire FNV-1a across header [0..31] + payload (catches ANY single-bit tamper).
    uint64_t actual_wire_fnv = fnv1a_update(kFnvOffsetBasis, src, 32u);
    if (payload_size > 0) {
        actual_wire_fnv = fnv1a_update(actual_wire_fnv, src + kCkvHeaderBytes, static_cast<size_t>(payload_size));
    }
    if (actual_wire_fnv != expected_wire_fnv) {
        return -4;
    }

    // Guard against absurd claimed raw sizes before allocating (after wire checksum verified).
    constexpr uint64_t kMaxCkvRawBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    if (raw_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        raw_size > kMaxCkvRawBytes) {
        return -3;
    }

    try {
        std::vector<uint8_t> raw;
        if (!ckv_decode_payload(
                    src + kCkvHeaderBytes,
                    static_cast<size_t>(payload_size),
                    static_cast<size_t>(raw_size),
                    raw)) {
            return -5;
        }

        // Defense 2: verify exact raw_size and raw FNV-1a checksum.
        if (raw.size() != static_cast<size_t>(raw_size)) {
            return -5;
        }
        if (fnv1a_64(raw.data(), raw.size()) != expected_raw_fnv) {
            return -4;
        }

        // Append-only restore: never call llama_memory_seq_rm().
        const size_t loaded = llama_state_seq_set_data(ctx, raw.data(), raw.size(), dst_seq_id);
        if (loaded == 0) {
            return -6;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_health_telemetry(
        struct llama_context * ctx,
        uint32_t             * n_ctx_total,
        uint64_t             * state_bytes,
        uint64_t             * vram_total,
        uint64_t             * vram_free,
        int32_t              * flash_attn_active) {
    if (!ctx) {
        return -1;
    }
    if (n_ctx_total) {
        *n_ctx_total = llama_n_ctx(ctx);
    }
    if (state_bytes) {
        *state_bytes = static_cast<uint64_t>(llama_state_seq_get_size(ctx, 0));
    }
    if (vram_total || vram_free) {
        uint64_t total_b = 0;
        uint64_t free_b = 0;
        if (cyber_llama_probe_vulkan_vram(&total_b, &free_b) != 0) {
            total_b = 0;
            free_b = 0;
        }
        if (vram_total) {
            *vram_total = total_b;
        }
        if (vram_free) {
            *vram_free = free_b;
        }
    }
    if (flash_attn_active) {
        *flash_attn_active = ctx->get_cparams().flash_attn ? 1 : 0;
    }
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_basin_escape(
        float             * logits,
        int32_t             n_vocab,
        const llama_token * prompt_tokens,
        int32_t             n_prompt,
        const llama_token * bridge_tokens,
        const float       * bridge_weights,
        int32_t             n_bridge,
        double              echo_penalty,
        double              bridge_gain,
        double            * out_entropy_before,
        double            * out_entropy_after,
        int32_t           * out_basin_trap_detected) {
    if (out_entropy_before) {
        *out_entropy_before = 0.0;
    }
    if (out_entropy_after) {
        *out_entropy_after = 0.0;
    }
    if (out_basin_trap_detected) {
        *out_basin_trap_detected = 0;
    }

    if (!logits || n_vocab <= 0) {
        return -1;
    }
    if (n_prompt < 0 || (n_prompt > 0 && !prompt_tokens)) {
        return -1;
    }
    if (n_bridge < 0 || (n_bridge > 0 && (!bridge_tokens || !bridge_weights))) {
        return -1;
    }
    if (!std::isfinite(echo_penalty) || !std::isfinite(bridge_gain)) {
        return -2;
    }

    try {
        std::vector<llama_token> prompt_unique;
        if (n_prompt > 0) {
            prompt_unique.reserve(static_cast<size_t>(n_prompt));
            for (int32_t i = 0; i < n_prompt; ++i) {
                const llama_token t = prompt_tokens[i];
                if (t >= 0 && t < n_vocab) {
                    prompt_unique.push_back(t);
                }
            }
            std::sort(prompt_unique.begin(), prompt_unique.end());
            prompt_unique.erase(std::unique(prompt_unique.begin(), prompt_unique.end()), prompt_unique.end());
        }

        double h_before = 0.0;
        double echo_mass = 0.0;
        const int32_t rc_before = compute_softmax_stats(
                logits, n_vocab, &prompt_unique, &h_before, &echo_mass);
        if (rc_before != 0) {
            return rc_before;
        }

        const int32_t basin_trap =
                (h_before < kBasinTrapEntropyNats || echo_mass > kBasinTrapEchoMass) ? 1 : 0;

        if (out_entropy_before) {
            *out_entropy_before = h_before;
        }
        if (out_basin_trap_detected) {
            *out_basin_trap_detected = basin_trap;
        }

        const double eff_echo = std::clamp(echo_penalty, 0.0, kMaxEchoPenalty);
        const double eff_gain = std::clamp(bridge_gain, 0.0, kMaxBridgeGain);

        if (basin_trap != 0 && eff_echo > 0.0) {
            for (llama_token tok : prompt_unique) {
                const double v = static_cast<double>(logits[tok]);
                if (std::isfinite(v)) {
                    const double adj = std::clamp(
                            v - eff_echo,
                            -static_cast<double>(FLT_MAX),
                            static_cast<double>(FLT_MAX));
                    logits[tok] = static_cast<float>(adj);
                }
            }
        }

        if ((basin_trap != 0 || eff_gain > 0.0) && n_bridge > 0 && eff_gain > 0.0) {
            std::vector<std::pair<llama_token, double>> bridge_dedup;
            bridge_dedup.reserve(static_cast<size_t>(n_bridge));
            for (int32_t i = 0; i < n_bridge; ++i) {
                const llama_token t = bridge_tokens[i];
                const double w = static_cast<double>(bridge_weights[i]);
                if (t < 0 || t >= n_vocab || !std::isfinite(w) || w <= 0.0) {
                    continue;
                }
                const double wc = std::clamp(w, 0.0, 1.0);
                bridge_dedup.emplace_back(t, wc);
            }
            std::sort(bridge_dedup.begin(), bridge_dedup.end(),
                    [](const std::pair<llama_token, double> & a, const std::pair<llama_token, double> & b) {
                        if (a.first != b.first) {
                            return a.first < b.first;
                        }
                        return a.second > b.second;
                    });
            llama_token last_tok = -1;
            for (const auto & kv : bridge_dedup) {
                if (kv.first == last_tok) {
                    continue;
                }
                last_tok = kv.first;
                const double v = static_cast<double>(logits[kv.first]);
                if (!std::isfinite(v)) {
                    continue;
                }
                const double bias = std::min(kMaxBridgeGain, eff_gain * kv.second);
                const double adj = std::clamp(
                        v + bias,
                        -static_cast<double>(FLT_MAX),
                        static_cast<double>(FLT_MAX));
                logits[kv.first] = static_cast<float>(adj);
            }
        }

        double h_after = h_before;
        const int32_t rc_after = compute_softmax_stats(
                logits, n_vocab, nullptr, &h_after, nullptr);
        if (rc_after != 0) {
            return rc_after;
        }
        if (out_entropy_after) {
            *out_entropy_after = h_after;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_configure_fast_vulkan_params(
        struct llama_context_params * cparams,
        uint32_t                      n_ctx,
        uint32_t                      n_batch,
        int32_t                       use_q8_kv) {
    if (!cparams) {
        return -1;
    }
    if (n_ctx == 0 || n_batch == 0) {
        return -2;
    }
    // Derive validated profile fields (n_ctx, kv_unified) from the RX 6600
    // solver instead of duplicating constants; explicit n_batch/type arguments
    // remain authoritative per the v2 ABI contract.
    const cyber_llama::hpc::VulkanHpcProfile profile =
            cyber_llama::hpc::solve_vulkan_hpc_profile(
                    0u, n_ctx, 1u, 0u, 0u, 1u, 1u);
    cparams->n_ctx           = profile.n_ctx;
    cparams->n_batch         = n_batch;
    cparams->n_ubatch        = std::min(n_batch, 512u);
    cparams->flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams->offload_kqv     = true;
    cparams->op_offload      = true;
    cparams->kv_unified      = profile.kv_unified;
    if (use_q8_kv != 0) {
        cparams->type_k = GGML_TYPE_Q8_0;
        cparams->type_v = GGML_TYPE_Q8_0;
    } else {
        cparams->type_k = GGML_TYPE_F16;
        cparams->type_v = GGML_TYPE_F16;
    }
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_probe_cpu_ccx_topology(
        uint32_t * phys_cores,
        uint32_t * logical_threads,
        uint32_t * ccx_count,
        uint32_t * l3_kib_per_ccx) {
    if (!phys_cores && !logical_threads && !ccx_count && !l3_kib_per_ccx) {
        return -1;
    }
    if (phys_cores) {
        *phys_cores = 0;
    }
    if (logical_threads) {
        *logical_threads = 0;
    }
    if (ccx_count) {
        *ccx_count = 0;
    }
    if (l3_kib_per_ccx) {
        *l3_kib_per_ccx = 0;
    }

#if defined(__linux__)
    try {
        CpuTopologyInfo info;
        const int32_t rc = probe_linux_cpu_topology(info);
        if (rc != 0) {
            return rc;
        }
        if (phys_cores) {
            *phys_cores = info.phys_cores;
        }
        if (logical_threads) {
            *logical_threads = info.logical_threads;
        }
        if (ccx_count) {
            *ccx_count = info.ccx_count;
        }
        if (l3_kib_per_ccx) {
            *l3_kib_per_ccx = info.l3_kib_per_ccx;
        }
        return 0;
    } catch (...) {
        return -99;
    }
#else
    return -10;
#endif
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_apply_ccx_thread_pinning(
        int32_t    mode,
        uint32_t * out_n_threads) {
    if (out_n_threads) {
        *out_n_threads = 0;
    }
    if (mode < 0 || mode > 2) {
        return -1;
    }

#if defined(__linux__)
    try {
        CpuTopologyInfo info;
        const int32_t rc = probe_linux_cpu_topology(info);
        if (rc != 0) {
            return rc;
        }

        // entries are already sorted by ascending cpu_id.
        std::vector<uint32_t> selected;
        if (mode == 0) {
            // Single-CCX physical cores (first CCX seen by lowest cpu_id).
            const std::string target_ccx = info.entries.front().l3_shared;
            std::set<std::pair<uint32_t, uint32_t>> seen_cores;
            for (const auto & e : info.entries) {
                if (e.l3_shared != target_ccx) {
                    continue;
                }
                if (seen_cores.emplace(e.package_id, e.core_id).second) {
                    selected.push_back(e.cpu_id);
                }
            }
        } else if (mode == 1) {
            // All physical cores across CCXs (skipping SMT siblings).
            std::set<std::pair<uint32_t, uint32_t>> seen_cores;
            for (const auto & e : info.entries) {
                if (seen_cores.emplace(e.package_id, e.core_id).second) {
                    selected.push_back(e.cpu_id);
                }
            }
        } else {
            // All logical threads.
            selected.reserve(info.entries.size());
            for (const auto & e : info.entries) {
                selected.push_back(e.cpu_id);
            }
        }

        if (selected.empty()) {
            return -8;
        }

        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        for (uint32_t cpu_id : selected) {
            if (cpu_id >= static_cast<uint32_t>(CPU_SETSIZE)) {
                return -9;
            }
            CPU_SET(static_cast<int>(cpu_id), &cpuset);
        }

        const int aff_rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(cpuset), &cpuset);
        if (aff_rc != 0) {
            return -11;
        }

        if (out_n_threads) {
            *out_n_threads = static_cast<uint32_t>(selected.size());
        }
        return 0;
    } catch (...) {
        return -99;
    }
#else
    return -10;
#endif
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_configure_hpc_context(
        struct llama_context_params * cparams,
        uint32_t                      n_ctx,
        uint32_t                      n_batch,
        uint32_t                      n_ubatch,
        int32_t                       use_q8_kv,
        int32_t                       use_flash_attn,
        uint32_t                      n_threads_phys) {
    if (!cparams) {
        return -1;
    }
    if (n_ctx == 0 || n_batch == 0 || n_ubatch == 0 || n_ubatch > n_batch ||
        n_threads_phys == 0 ||
        n_threads_phys > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return -2;
    }
    // Single-CCX profile derivation keeps the v3 contract (both thread counts
    // equal n_threads_phys) while removing hardcoded profile constants.
    const cyber_llama::hpc::VulkanHpcProfile profile =
            cyber_llama::hpc::solve_vulkan_hpc_profile(
                    0u, n_ctx, 1u, 0u, 0u, n_threads_phys, 1u);
    cparams->n_ctx           = profile.n_ctx;
    cparams->n_batch         = n_batch;
    cparams->n_ubatch        = n_ubatch;
    cparams->n_threads       = static_cast<int32_t>(profile.n_threads_decode);
    cparams->n_threads_batch = static_cast<int32_t>(profile.n_threads_prefill);
    cparams->flash_attn_type = (use_flash_attn != 0)
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED
            : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams->offload_kqv     = true;
    cparams->op_offload      = true;
    cparams->kv_unified      = profile.kv_unified;
    if (use_q8_kv != 0) {
        cparams->type_k = GGML_TYPE_Q8_0;
        cparams->type_v = GGML_TYPE_Q8_0;
    } else {
        cparams->type_k = GGML_TYPE_F16;
        cparams->type_v = GGML_TYPE_F16;
    }
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_configure_parallel_hpc(
        struct llama_context_params * cparams,
        uint32_t                      n_ctx,
        uint32_t                      n_batch,
        uint32_t                      n_ubatch,
        uint32_t                      n_seq_max,
        int32_t                       use_q8_kv,
        int32_t                       use_flash_attn,
        int32_t                       kv_unified,
        int32_t                       swa_full,
        uint32_t                      n_threads_phys) {
    if (!cparams) {
        return -1;
    }
    if (n_ctx == 0 || n_batch == 0 || n_ubatch == 0 || n_ubatch > n_batch ||
        n_seq_max < 1u || n_threads_phys < 1u ||
        n_threads_phys > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return -2;
    }
    // Validate and derive profile fields through the HPC solver. Explicit
    // flag/thread arguments remain authoritative for the v4 ABI contract.
    const cyber_llama::hpc::VulkanHpcProfile profile =
            cyber_llama::hpc::solve_vulkan_hpc_profile(
                    0u, n_ctx, n_seq_max, 0u, 0u, n_threads_phys, 1u);
    cparams->n_ctx           = profile.n_ctx;
    cparams->n_batch         = n_batch;
    cparams->n_ubatch        = n_ubatch;
    cparams->n_seq_max       = profile.n_seq_max;
    cparams->n_threads       = static_cast<int32_t>(profile.n_threads_decode);
    cparams->n_threads_batch = static_cast<int32_t>(profile.n_threads_prefill);
    cparams->kv_unified      = (kv_unified != 0);
    cparams->swa_full        = (swa_full != 0);
    cparams->flash_attn_type = (use_flash_attn != 0)
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED
            : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams->offload_kqv     = true;
    cparams->op_offload      = true;
    if (use_q8_kv != 0) {
        cparams->type_k = GGML_TYPE_Q8_0;
        cparams->type_v = GGML_TYPE_Q8_0;
    } else {
        cparams->type_k = GGML_TYPE_F16;
        cparams->type_v = GGML_TYPE_F16;
    }
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_fork_shared_prefix(
        struct llama_context * ctx,
        llama_seq_id           src_seq,
        llama_seq_id           dst_seq,
        llama_pos              p0,
        llama_pos              p1) {
    if (!ctx) {
        return -1;
    }
    if (src_seq < 0 || dst_seq < 0 || src_seq == dst_seq) {
        return -2;
    }
    if (p0 < -1 || p1 < -1 || (p0 >= 0 && p1 >= 0 && p1 <= p0)) {
        return -2;
    }
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    if (static_cast<uint32_t>(src_seq) >= n_seq_max ||
        static_cast<uint32_t>(dst_seq) >= n_seq_max) {
        return -3;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        return -4;
    }
    // Fail-closed guard: when kv_unified is false, llama_kv_cache::seq_cp() performs
    // a cross-stream copy that GGML_ASSERTs on partial ranges (only full-buffer copies
    // p0 <= 0 && p1 < 0 are supported). Return an error instead of aborting the process.
    if (!ctx->get_cparams().kv_unified && (p0 > 0 || p1 >= 0)) {
        return -5;
    }
    // Append-only zero-copy Zone-A KV prefix fork: never call llama_memory_seq_rm().
    llama_memory_seq_cp(mem, src_seq, dst_seq, p0, p1);
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_batched_parallel_decode(
        struct llama_context * ctx,
        const llama_seq_id   * seq_ids,
        const llama_token    * tokens,
        const llama_pos      * positions,
        int32_t                n_seqs) {
    if (!ctx || !seq_ids || !tokens || !positions) {
        return -1;
    }
    if (n_seqs <= 0) {
        return -2;
    }
    const uint32_t n_batch = llama_n_batch(ctx);
    if (static_cast<uint32_t>(n_seqs) > n_batch) {
        return -3;
    }
    const uint32_t n_seq_max = llama_n_seq_max(ctx);
    const struct llama_model * model = llama_get_model(ctx);
    const struct llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    const int32_t n_vocab = vocab ? llama_vocab_n_tokens(vocab) : 0;

    try {
        std::vector<llama_seq_id> seen;
        seen.reserve(static_cast<size_t>(n_seqs));
        for (int32_t i = 0; i < n_seqs; ++i) {
            if (seq_ids[i] < 0 || static_cast<uint32_t>(seq_ids[i]) >= n_seq_max) {
                return -4;
            }
            if (tokens[i] < 0 || (n_vocab > 0 && tokens[i] >= n_vocab)) {
                return -4;
            }
            if (positions[i] < 0) {
                return -4;
            }
            if (std::find(seen.begin(), seen.end(), seq_ids[i]) != seen.end()) {
                return -5;
            }
            seen.push_back(seq_ids[i]);
        }

        llama_batch batch = llama_batch_init(n_seqs, 0, 1);
        batch.n_tokens = n_seqs;
        for (int32_t i = 0; i < n_seqs; ++i) {
            batch.token[i]     = tokens[i];
            batch.pos[i]       = positions[i];
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = seq_ids[i];
            batch.logits[i]    = 1;
        }

        const int32_t rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return rc < 0 ? rc : (-10 - rc);
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_compress_ckv2(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        uint8_t              * dst,
        size_t                 dst_cap,
        size_t               * out_compressed_bytes,
        size_t               * out_raw_bytes,
        double               * out_ratio,
        uint32_t             * out_codec_flags) {
    try {
        return cyber_llama::kv::ckv2_compress_snapshot(
                ctx, seq_id, dst, dst_cap,
                out_compressed_bytes, out_raw_bytes, out_ratio, out_codec_flags);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_restore_ckv2(
        struct llama_context * ctx,
        llama_seq_id           dst_seq_id,
        const uint8_t        * src,
        size_t                 src_bytes) {
    try {
        return cyber_llama::kv::ckv2_restore_snapshot(
                ctx, dst_seq_id, src, src_bytes);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_speculative_verify_step(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        llama_pos              pos_start,
        const llama_token    * draft_tokens,
        int32_t                n_draft,
        llama_token          * out_accepted_tokens,
        int32_t              * out_n_accepted,
        llama_token          * out_bonus_token) {
    try {
        return cyber_llama::beyond_ar::speculative_verify_step(
                ctx, seq_id, pos_start, draft_tokens, n_draft,
                out_accepted_tokens, out_n_accepted, out_bonus_token);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_parallel_tree_search(
        struct llama_context * ctx,
        llama_seq_id           root_seq,
        llama_pos              prefix_len,
        const llama_token    * branch_roots,
        int32_t                n_branches,
        int32_t                depth,
        int32_t              * out_best_branch,
        double               * out_branch_scores,
        llama_token          * out_best_tokens,
        int32_t              * out_n_best_tokens) {
    try {
        return cyber_llama::beyond_ar::parallel_tree_search(
                ctx, root_seq, prefix_len, branch_roots, n_branches, depth,
                out_best_branch, out_branch_scores, out_best_tokens, out_n_best_tokens);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_latent_think_loop(
        struct llama_context * ctx,
        const float          * init_delta,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        int32_t                max_steps,
        double                 target_rms,
        double               * out_contraction_rho,
        int32_t              * out_steps_taken) {
    try {
        return cyber_llama::beyond_ar::latent_think_loop(
                ctx, init_delta, len, n_embd, il_start, il_end,
                max_steps, target_rms, out_contraction_rho, out_steps_taken);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_wilson_plaquette_score(
        const float * u1,
        const float * u2,
        const float * u3,
        const float * u4,
        int32_t       n_edges,
        double      * out_holonomy_trace,
        double      * out_contradiction_defect) {
    try {
        return cyber_llama::physics::wilson_plaquette_score(
                u1, u2, u3, u4, n_edges,
                out_holonomy_trace, out_contradiction_defect);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_basin_escape_v2(
        float             * logits,
        int32_t             n_vocab,
        const llama_token * prompt_tokens,
        int32_t             n_prompt,
        const llama_token * bridge_tokens,
        const float       * bridge_weights,
        int32_t             n_bridge,
        double              echo_penalty,
        double              bridge_gain,
        double              kl_budget_nats,
        double            * out_entropy_before,
        double            * out_entropy_after,
        double            * out_wiener_flatness,
        double            * out_kl_divergence,
        int32_t           * out_basin_trap_detected) {
    try {
        return cyber_llama::beyond_ar::sample_basin_escape_v2(
                logits, n_vocab, prompt_tokens, n_prompt,
                bridge_tokens, bridge_weights, n_bridge,
                echo_penalty, bridge_gain, kl_budget_nats,
                out_entropy_before, out_entropy_after,
                out_wiener_flatness, out_kl_divergence,
                out_basin_trap_detected);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_contrastive_mobilize(
        float             * logits_main,
        const float       * logits_basin,
        int32_t             n_vocab,
        const llama_token * banned_tokens,
        int32_t             n_banned,
        double              contrast_lambda,
        double              plausibility_alpha,
        double              kl_budget_nats,
        double            * out_kl_divergence,
        double            * out_entropy_after,
        int32_t           * out_masked_count) {
    try {
        return cyber_llama::beyond_ar::sample_contrastive_mobilize(
                logits_main, logits_basin, n_vocab,
                banned_tokens, n_banned,
                contrast_lambda, plausibility_alpha, kl_budget_nats,
                out_kl_divergence, out_entropy_after, out_masked_count);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_adaptive_speculative_step(
        struct llama_context * ctx,
        llama_seq_id           seq_id,
        llama_pos              pos_start,
        const llama_token    * history,
        int32_t                n_history,
        int32_t                max_draft_k,
        int32_t              * io_adaptive_k,
        llama_token          * out_tokens,
        int32_t              * out_n_emitted,
        int32_t              * out_n_drafted,
        int32_t              * out_n_accepted) {
    try {
        return cyber_llama::beyond_ar::adaptive_speculative_step(
                ctx, seq_id, pos_start, history, n_history,
                max_draft_k, io_adaptive_k, out_tokens,
                out_n_emitted, out_n_drafted, out_n_accepted);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_apply_orthogonal_cvec(
        struct llama_context * ctx,
        const float          * specialist_vec,
        const float          * base_hidden,
        size_t                 len,
        int32_t                n_embd,
        int32_t                il_start,
        int32_t                il_end,
        double                 max_norm_ratio,
        double               * out_ortho_cosine,
        double               * out_applied_norm) {
    try {
        return cyber_llama::beyond_ar::apply_orthogonal_cvec(
                ctx, specialist_vec, base_hidden, len, n_embd,
                il_start, il_end, max_norm_ratio,
                out_ortho_cosine, out_applied_norm);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_set_loop_config(
        struct llama_context * ctx,
        int32_t mode,
        int32_t n_loops,
        int32_t core_start,
        int32_t core_end,
        float   alpha_0,
        float   decay_gamma,
        int32_t norm_match,
        int32_t hybrid_attn_only) {
    if (!ctx) {
        return -1;
    }
    try {
        return ctx->set_cyber_loop_params(
                mode, n_loops, core_start, core_end,
                alpha_0, decay_gamma,
                norm_match != 0, hybrid_attn_only != 0);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_get_loop_telemetry(
        struct llama_context * ctx,
        int32_t  * out_mode,
        int32_t  * out_n_loops,
        int32_t  * out_core_start,
        int32_t  * out_core_end,
        int32_t  * out_native_supported,
        uint64_t * out_total_core_passes) {
    if (!ctx) {
        return -1;
    }
    try {
        const cyber_llama_loop_cparams lp = ctx->get_cyber_loop_params();
        if (out_mode) {
            *out_mode = lp.mode;
        }
        if (out_n_loops) {
            *out_n_loops = lp.n_loops;
        }
        if (out_core_start) {
            *out_core_start = lp.core_start;
        }
        if (out_core_end) {
            *out_core_end = lp.core_end;
        }
        if (out_native_supported) {
            *out_native_supported = ctx->cyber_loop_native_supported() ? 1 : 0;
        }
        if (out_total_core_passes) {
            *out_total_core_passes = ctx->cyber_loop_total_core_passes();
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_decide_adaptive_depth(
        double  prev_entropy,
        double  prev_flatness,
        double  prev_margin,
        int32_t min_loops,
        int32_t max_loops,
        int32_t * out_n_loops) {
    if (!out_n_loops) {
        return -1;
    }
    *out_n_loops = cyber_llama::loop::decide_adaptive_depth(
            prev_entropy, prev_flatness, prev_margin, min_loops, max_loops);
    return 0;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_sample_loop_contrast(
        const float * logits_deep,
        const float * logits_shallow,
        int32_t       n_vocab,
        double        contrast_beta,
        double        plausibility_alpha,
        double        kl_max,
        float       * out_logits,
        double      * out_kl,
        double      * out_entropy_after,
        int32_t     * out_top_changed) {
    try {
        return cyber_llama::loop::sample_loop_contrast(
                logits_deep, logits_shallow, n_vocab,
                contrast_beta, plausibility_alpha, kl_max,
                out_logits, out_kl, out_entropy_after, out_top_changed);
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_compute_vram_parallel_cap(
        uint64_t model_weights_bytes,
        uint64_t vram_free_bytes,
        uint32_t active_ctx_len,
        uint64_t kv_bytes_per_token,
        uint32_t max_parallel_sessions,
        uint32_t * out_parallel_cap) {
    if (!out_parallel_cap) {
        return -1;
    }
    *out_parallel_cap = 0u;
    if (active_ctx_len == 0u || kv_bytes_per_token == 0u || max_parallel_sessions == 0u) {
        return -2;
    }
    try {
        cyber_llama::sched::SchedulerConfig cfg;
        cfg.max_parallel_sessions = max_parallel_sessions;
        cfg.kv_bytes_per_token    = kv_bytes_per_token;
        const cyber_llama::sched::VulkanContinuousScheduler sched(cfg);
        *out_parallel_cap = sched.compute_parallel_cap(
                model_weights_bytes, vram_free_bytes, active_ctx_len);
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_check_sleep_window(
        int32_t  quiet_start_hour,
        int32_t  quiet_end_hour,
        int32_t  force_override,
        int32_t * out_local_hour,
        int32_t * out_in_sleep_window,
        char    * out_reason,
        size_t    out_reason_cap) {
    if (out_local_hour) {
        *out_local_hour = -1;
    }
    if (out_in_sleep_window) {
        *out_in_sleep_window = 0;
    }
    if (out_reason && out_reason_cap > 0u) {
        out_reason[0] = '\0';
    }

    int32_t start_hour = quiet_start_hour;
    if (start_hour < 0) {
        start_hour = 21;
        int32_t env_start = 0;
        const int32_t env_rc = read_hour_env_strict("CYBER_LLAMA_SLEEP_START", env_start);
        if (env_rc < 0) {
            write_cstr_bounded(out_reason, out_reason_cap, "NODATA:invalid-sleep-start-hour");
            return -1;
        }
        if (env_rc > 0) {
            start_hour = env_start;
        }
    } else if (start_hour > 23) {
        write_cstr_bounded(out_reason, out_reason_cap, "NODATA:invalid-sleep-start-hour");
        return -1;
    }

    int32_t end_hour = quiet_end_hour;
    if (end_hour < 0) {
        end_hour = 9;
        int32_t env_end = 0;
        const int32_t env_rc = read_hour_env_strict("CYBER_LLAMA_SLEEP_END", env_end);
        if (env_rc < 0) {
            write_cstr_bounded(out_reason, out_reason_cap, "NODATA:invalid-sleep-end-hour");
            return -1;
        }
        if (env_rc > 0) {
            end_hour = env_end;
        }
    } else if (end_hour > 23) {
        write_cstr_bounded(out_reason, out_reason_cap, "NODATA:invalid-sleep-end-hour");
        return -1;
    }

    int32_t hour = -1;
    int32_t env_hour = 0;
    const int32_t hour_rc = read_hour_env_strict("CYBER_LLAMA_TEST_HOUR", env_hour);
    if (hour_rc < 0) {
        write_cstr_bounded(out_reason, out_reason_cap, "NODATA:invalid-test-hour");
        return -1;
    }
    if (hour_rc > 0) {
        hour = env_hour;
    } else {
        const std::time_t now = std::time(nullptr);
        std::tm local_tm{};
#if defined(_WIN32)
        if (localtime_s(&local_tm, &now) != 0) {
            write_cstr_bounded(out_reason, out_reason_cap, "NODATA:localtime-failed");
            return -2;
        }
#else
        if (!::localtime_r(&now, &local_tm)) {
            write_cstr_bounded(out_reason, out_reason_cap, "NODATA:localtime-failed");
            return -2;
        }
#endif
        hour = static_cast<int32_t>(local_tm.tm_hour);
    }

    bool in_window = false;
    if (start_hour > end_hour) {
        in_window = (hour >= start_hour || hour < end_hour);
    } else if (start_hour < end_hour) {
        in_window = (hour >= start_hour && hour < end_hour);
    } else {
        in_window = false;
    }

    const char * allow_env = std::getenv("CYBER_LLAMA_ALLOW_SLEEP_WINDOW");
    const bool env_override = (allow_env != nullptr && std::strcmp(allow_env, "1") == 0);
    const bool overridden = (force_override != 0) || env_override;
    const bool dev_mode = cyber_llama_dev_mode_active();

    if (out_local_hour) {
        *out_local_hour = hour;
    }
    if (out_in_sleep_window) {
        *out_in_sleep_window = in_window ? 1 : 0;
    }

    if (in_window && dev_mode) {
        // Dev mode is an explicit, auditable operator toggle for model work
        // through the night (env CYBER_LLAMA_DEV_MODE=1 or the on-disk state
        // file written by scripts/cyber_llama_dev_mode.sh on). Distinct reason
        // so receipts can tell dev mode apart from a one-shot override.
        write_cstr_bounded(out_reason, out_reason_cap, "OK:dev-mode");
        return 0;
    }
    if (in_window && !overridden) {
        write_cstr_bounded(out_reason, out_reason_cap, "NODATA:local-model-forbidden-quiet-hours");
        return -7;
    }
    if (in_window && overridden) {
        write_cstr_bounded(out_reason, out_reason_cap, "OK:sleep-window-override");
        return 0;
    }
    write_cstr_bounded(out_reason, out_reason_cap, "OK");
    return 0;
}

// -----------------------------------------------------------------------------
// ABI v8: MPS-KV production seam
// -----------------------------------------------------------------------------

CYBER_LLAMA_EXT_API int32_t cyber_llama_mps_kv_compress_block(
        const float                     * block,
        uint32_t                          tokens,
        uint32_t                          dim,
        const cyber_llama_mps_kv_params * params,
        uint8_t                         * dst,
        size_t                            dst_cap,
        size_t                          * out_wire_bytes,
        cyber_llama_mps_kv_stats        * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (out_wire_bytes) {
        *out_wire_bytes = 0;
    }
    try {
        if (!block || tokens == 0 || dim == 0 || (!dst && dst_cap > 0)) {
            return -1;
        }
        const cyber_llama::mps::MpsKvSeamConfig cfg =
                mps_kv_seam_config_from_c(params);
        std::vector<uint8_t> wire;
        cyber_llama::mps::MpsKvSeamStats stats;
        const int32_t rc = cyber_llama::mps::mps_kv_seam_compress_block(
                block, tokens, dim, cfg, wire, &stats);
        mps_kv_seam_stats_to_c(stats, out_stats);
        if (out_wire_bytes) {
            *out_wire_bytes = wire.size();
        }
        if (rc != 0) {
            return rc;
        }
        if (!dst) {
            return 0;
        }
        if (dst_cap < wire.size()) {
            if (out_stats) {
                out_stats->status = -2;
            }
            return -2;
        }
        std::memcpy(dst, wire.data(), wire.size());
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_mps_kv_restore_block(
        const uint8_t            * src,
        size_t                     src_bytes,
        float                    * dst,
        size_t                     dst_cap_floats,
        uint32_t                 * out_tokens,
        uint32_t                 * out_dim,
        cyber_llama_mps_kv_stats * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (out_tokens) *out_tokens = 0;
    if (out_dim)    *out_dim = 0;
    try {
        if (!src || src_bytes == 0 || !dst) {
            return -1;
        }
        std::vector<float> block;
        uint32_t tokens = 0;
        uint32_t dim    = 0;
        cyber_llama::mps::MpsKvSeamStats stats;
        const int32_t rc = cyber_llama::mps::mps_kv_seam_restore_block(
                src, src_bytes, block, &tokens, &dim, &stats);
        mps_kv_seam_stats_to_c(stats, out_stats);
        if (out_tokens) *out_tokens = tokens;
        if (out_dim)    *out_dim = dim;
        if (rc != 0) {
            return rc;
        }
        if (dst_cap_floats < block.size()) {
            if (out_stats) {
                out_stats->status = -2;
            }
            return -2;
        }
        std::memcpy(dst, block.data(), block.size() * sizeof(float));
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_compress_mps_snapshot(
        struct llama_context            * ctx,
        llama_seq_id                      seq_id,
        const cyber_llama_mps_kv_params * params,
        uint8_t                         * dst,
        size_t                            dst_cap,
        size_t                          * out_wire_bytes,
        cyber_llama_mps_kv_stats        * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (out_wire_bytes) {
        *out_wire_bytes = 0;
    }
    try {
        if (!ctx || (!dst && dst_cap > 0)) {
            return -1;
        }
        if (seq_id < 0 ||
            static_cast<uint32_t>(seq_id) >= llama_n_seq_max(ctx)) {
            return -3;
        }
        const size_t est_size = llama_state_seq_get_size(ctx, seq_id);
        if (est_size == 0) {
            return -3;
        }
        std::vector<uint8_t> raw(est_size);
        const size_t raw_size = llama_state_seq_get_data(
                ctx, raw.data(), raw.size(), seq_id);
        if (raw_size == 0 || raw_size > est_size) {
            return -4;
        }
        raw.resize(raw_size);

        const cyber_llama::mps::MpsKvSeamConfig cfg =
                mps_kv_seam_config_from_c(params);
        std::vector<uint8_t> wire;
        cyber_llama::mps::MpsKvSeamStats stats;
        const int32_t rc = cyber_llama::mps::mps_kv_seam_compress_raw(
                raw.data(), raw.size(), cfg, wire, &stats);
        mps_kv_seam_stats_to_c(stats, out_stats);
        if (out_wire_bytes) {
            *out_wire_bytes = wire.size();
        }
        if (rc != 0) {
            return rc;
        }
        if (!dst) {
            return 0;
        }
        if (dst_cap < wire.size()) {
            if (out_stats) {
                out_stats->status = -2;
            }
            return -2;
        }
        std::memcpy(dst, wire.data(), wire.size());
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_kv_restore_mps_snapshot(
        struct llama_context    * ctx,
        llama_seq_id              dst_seq_id,
        const uint8_t           * src,
        size_t                    src_bytes,
        cyber_llama_mps_kv_stats* out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    try {
        if (!ctx || !src || src_bytes == 0) {
            return -1;
        }
        if (dst_seq_id < 0 ||
            static_cast<uint32_t>(dst_seq_id) >= llama_n_seq_max(ctx)) {
            return -3;
        }
        std::vector<uint8_t> raw;
        cyber_llama::mps::MpsKvSeamStats stats;
        const int32_t rc = cyber_llama::mps::mps_kv_seam_restore_raw(
                src, src_bytes, raw, &stats);
        mps_kv_seam_stats_to_c(stats, out_stats);
        if (rc != 0) {
            return rc;
        }
        if (raw.empty()) {
            return -7;
        }
        // Append-only restore through the public llama state API; this path
        // never removes sequence entries from KV memory.
        const size_t loaded = llama_state_seq_set_data(
                ctx, raw.data(), raw.size(), dst_seq_id);
        if (loaded != raw.size()) {
            if (out_stats) {
                out_stats->status = -11;
            }
            return -11;
        }
        return 0;
    } catch (...) {
        return -99;
    }
}

// -----------------------------------------------------------------------------
// ABI v8: long-horizon CKV2 ring and shadow speculative seam
// -----------------------------------------------------------------------------

CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_create(
        uint32_t                 k_zone_a,
        uint32_t                 hot_token_budget,
        cyber_llama_ckv2_ring ** out_ring) {
    if (!out_ring) {
        return -1;
    }
    *out_ring = nullptr;
    try {
        cyber_llama_ckv2_ring * handle =
                new (std::nothrow) cyber_llama_ckv2_ring();
        if (!handle) {
            return -1;
        }
        if (handle->ring.init(k_zone_a, hot_token_budget) != 0) {
            delete handle;
            return -1;
        }
        handle->k_zone_a         = k_zone_a;
        handle->hot_token_budget = hot_token_budget;
        handle->initialized      = true;
        *out_ring = handle;
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API void cyber_llama_ckv2_ring_destroy(
        cyber_llama_ckv2_ring * ring) {
    delete ring;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_push(
        cyber_llama_ckv2_ring       * ring,
        uint32_t                     turn_id,
        uint32_t                     token_len,
        int32_t                      pinned,
        const uint8_t              * raw_kv,
        size_t                       raw_kv_bytes,
        cyber_llama_ckv2_ring_stats * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (!ring || !ring->initialized) {
        return -1;
    }
    if (raw_kv_bytes > 0 && !raw_kv) {
        return -1;
    }
    try {
    std::vector<uint8_t> raw;
    if (raw_kv && raw_kv_bytes > 0) {
        raw.assign(raw_kv, raw_kv + raw_kv_bytes);
    }
    const int32_t rc = ring->ring.append_turn(
            turn_id, token_len, pinned != 0, raw);
    if (out_stats) {
        ckv2_ring_stats_to_c(*ring, out_stats);
        switch (rc) {
            case 0:
                out_stats->last_codec_status = 0;
                break;
            case -2:
                out_stats->last_codec_status =
                        static_cast<int32_t>(cyber_llama::horizon::KvCodecStatus::InsufficientSamples);
                break;
            case -4:
                out_stats->last_codec_status =
                        static_cast<int32_t>(cyber_llama::horizon::KvCodecStatus::UnsupportedConfig);
                break;
            default:
                out_stats->last_codec_status =
                        static_cast<int32_t>(cyber_llama::horizon::KvCodecStatus::InvalidArgument);
                break;
        }
        out_stats->status = rc;
    }
    return rc;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_spill(
        cyber_llama_ckv2_ring * ring,
        uint32_t              * out_turn_ids,
        size_t                  turn_id_cap,
        size_t                * out_spilled_count) {
    if (out_spilled_count) {
        *out_spilled_count = 0;
    }
    if (!ring || !ring->initialized) {
        return -1;
    }
    if (!out_turn_ids && turn_id_cap > 0) {
        return -1;
    }
    try {
    std::vector<uint32_t> spilled;
    const cyber_llama::horizon::KvCodecStatus status =
            ring->ring.spill_cold_with_status(spilled);
    if (out_turn_ids) {
        const size_t n = std::min(turn_id_cap, spilled.size());
        for (size_t i = 0; i < n; ++i) {
            out_turn_ids[i] = spilled[i];
        }
    }
    if (out_spilled_count) {
        *out_spilled_count = spilled.size();
    }
    if (status != cyber_llama::horizon::KvCodecStatus::Ok) {
        return -6;
    }
    return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_restore(
        cyber_llama_ckv2_ring       * ring,
        uint32_t                     turn_id,
        uint8_t                    * dst,
        size_t                       dst_cap,
        size_t                     * out_raw_bytes,
        cyber_llama_ckv2_ring_stats * out_stats) {
    if (out_raw_bytes) {
        *out_raw_bytes = 0;
    }
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (!ring || !ring->initialized) {
        return -1;
    }
    if (!dst && dst_cap > 0) {
        return -1;
    }
    try {
    std::vector<uint8_t> raw;
    const int32_t rc = ring->ring.restore_turn(turn_id, raw);
    if (out_raw_bytes) {
        *out_raw_bytes = raw.size();
    }
    if (out_stats) {
        ckv2_ring_stats_to_c(*ring, out_stats);
        out_stats->last_codec_status =
                static_cast<int32_t>(ring->ring.last_codec_status());
        out_stats->status = rc;
    }
    if (rc != 0) {
        switch (ring->ring.last_codec_status()) {
            case cyber_llama::horizon::KvCodecStatus::TamperDetected:
                return -5;
            case cyber_llama::horizon::KvCodecStatus::MissingTurn:
            case cyber_llama::horizon::KvCodecStatus::MissingPayload:
                return -3;
            case cyber_llama::horizon::KvCodecStatus::MalformedWire:
            case cyber_llama::horizon::KvCodecStatus::MetadataMismatch:
            case cyber_llama::horizon::KvCodecStatus::ResidualBoundViolated:
                return -4;
            default:
                return -4;
        }
    }
    if (!dst) {
        // Size probe: dst == NULL && dst_cap == 0 was validated above.
        return 0;
    }
    if (dst_cap < raw.size()) {
        return -2;
    }
    if (!raw.empty()) {
        std::memcpy(dst, raw.data(), raw.size());
    }
    return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_ckv2_ring_get_stats(
        cyber_llama_ckv2_ring       * ring,
        cyber_llama_ckv2_ring_stats * out_stats) {
    if (!out_stats) {
        return -1;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!ring || !ring->initialized) {
        return -1;
    }
    try {
    ckv2_ring_stats_to_c(*ring, out_stats);
    return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_create(
        int32_t                    shadow_seq,
        int32_t                    work_seq,
        int32_t                    prefix_len,
        int32_t                    max_draft_k,
        cyber_llama_shadow_spec ** out_spec) {
    if (!out_spec) {
        return -1;
    }
    *out_spec = nullptr;
    try {
        cyber_llama_shadow_spec * handle =
                new (std::nothrow) cyber_llama_shadow_spec();
        if (!handle) {
            return -1;
        }
        const int32_t rc = handle->state.init(
                static_cast<llama_seq_id>(shadow_seq),
                static_cast<llama_seq_id>(work_seq),
                static_cast<llama_pos>(prefix_len),
                max_draft_k);
        if (rc != 0) {
            delete handle;
            return rc;
        }
        *out_spec = handle;
        return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API void cyber_llama_shadow_spec_destroy(
        cyber_llama_shadow_spec * spec) {
    delete spec;
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_commit(
        cyber_llama_shadow_spec       * spec,
        int32_t                         drafted,
        int32_t                         accepted,
        int32_t                         emitted,
        cyber_llama_shadow_spec_stats * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (!spec) {
        return -1;
    }
    if (!spec->state.initialized) {
        return -2;
    }
    if (drafted < 0 || accepted < 0 || emitted < 0 || accepted > drafted) {
        return -1;
    }
    const int64_t new_pos =
            static_cast<int64_t>(spec->state.committed_pos) + emitted;
    if (new_pos > std::numeric_limits<llama_pos>::max()) {
        return -1;
    }
    try {
    spec->state.record_step_outcome(drafted, accepted, emitted);
    shadow_spec_stats_to_c(*spec, out_stats);
    return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_rollback(
        cyber_llama_shadow_spec       * spec,
        struct llama_context          * ctx,
        cyber_llama_shadow_spec_stats * out_stats) {
    if (out_stats) {
        std::memset(out_stats, 0, sizeof(*out_stats));
    }
    if (!spec) {
        return -1;
    }
    if (!spec->state.initialized) {
        return -2;
    }
    try {
    if (ctx) {
        const int32_t rc = spec->state.fork_work_from_shadow(ctx);
        if (rc != 0) {
            return rc;
        }
    }
    ++spec->state.rollbacks;
    if (spec->state.committed_pos > 0) {
        ++spec->state.prefix_reprefills_avoided;
    }
    shadow_spec_stats_to_c(*spec, out_stats);
    return 0;
    } catch (...) {
        return -99;
    }
}

CYBER_LLAMA_EXT_API int32_t cyber_llama_shadow_spec_get_stats(
        cyber_llama_shadow_spec       * spec,
        cyber_llama_shadow_spec_stats * out_stats) {
    if (!out_stats) {
        return -1;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!spec) {
        return -1;
    }
    try {
    shadow_spec_stats_to_c(*spec, out_stats);
    return 0;
    } catch (...) {
        return -99;
    }
}

} // extern "C"
