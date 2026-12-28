#include "cyber_llama/token_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace token_codec {

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

namespace {

struct Sha256Ctx {
    uint32_t h[8];
    uint8_t block[64];
    size_t block_len;
    uint64_t total_len;

    Sha256Ctx() : block_len(0), total_len(0) {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24)
                 | (static_cast<uint32_t>(p[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(p[4 * i + 2]) << 8)
                 | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0];
        uint32_t b = h[1];
        uint32_t c = h[2];
        uint32_t d = h[3];
        uint32_t e = h[4];
        uint32_t f = h[5];
        uint32_t g = h[6];
        uint32_t hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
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

    void update(const uint8_t * data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - block_len, len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_len * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1u);
        uint8_t zero = 0u;
        while (block_len != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8u);
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
    }
};

std::string hex_from_digest(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2 * i]     = hex[(digest[i] >> 4u) & 0x0fu];
        out[2 * i + 1] = hex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const std::string & data) {
    Sha256Ctx ctx;
    if (!data.empty()) {
        ctx.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    }
    uint8_t digest[32];
    ctx.finish(digest);
    return hex_from_digest(digest);
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

bool is_cont(unsigned char b) {
    return (b & 0xC0u) == 0x80u;
}

// Returns Ok, UnknownUtf8 or Truncated. Writes a short detail token.
TokenStatus validate_utf8_detail(const std::string & s, std::string * detail) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 <= 0x7Fu) {
            ++i;
            continue;
        }
        size_t need = 0;
        unsigned char lo1 = 0x80u;
        unsigned char hi1 = 0xBFu;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2;
        } else if (b0 == 0xE0u) {
            need = 3;
            lo1 = 0xA0u;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            need = 3;
        } else if (b0 == 0xEDu) {
            need = 3;
            hi1 = 0x9Fu;
        } else if (b0 == 0xF0u) {
            need = 4;
            lo1 = 0x90u;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            need = 4;
        } else if (b0 == 0xF4u) {
            need = 4;
            hi1 = 0x8Fu;
        } else {
            if (detail) *detail = "invalid-lead-byte";
            return TokenStatus::UnknownUtf8;
        }

        const size_t avail = n - i;
        if (avail < need) {
            // Validate the continuation bytes that are present so a malformed
            // prefix is reported as UnknownUtf8, not Truncated.
            for (size_t k = 1; k < avail; ++k) {
                const unsigned char bk = static_cast<unsigned char>(s[i + k]);
                if (k == 1) {
                    if (bk < lo1 || bk > hi1) {
                        if (detail) *detail = "invalid-continuation";
                        return TokenStatus::UnknownUtf8;
                    }
                } else if (!is_cont(bk)) {
                    if (detail) *detail = "invalid-continuation";
                    return TokenStatus::UnknownUtf8;
                }
            }
            if (detail) *detail = "incomplete-utf8-sequence";
            return TokenStatus::Truncated;
        }

        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if (b1 < lo1 || b1 > hi1) {
            if (detail) *detail = "invalid-continuation";
            return TokenStatus::UnknownUtf8;
        }
        for (size_t k = 2; k < need; ++k) {
            if (!is_cont(static_cast<unsigned char>(s[i + k]))) {
                if (detail) *detail = "invalid-continuation";
                return TokenStatus::UnknownUtf8;
            }
        }
        i += need;
    }
    if (detail) *detail = "OK";
    return TokenStatus::Ok;
}

int hex_nibble_upper(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Canonical byte token spelling: "<0xNN>" with uppercase hex digits.
bool parse_byte_token_text(const std::string & text, uint8_t * out) {
    if (text.size() != 6u) return false;
    if (text[0] != '<' || text[1] != '0' || text[2] != 'x' || text[5] != '>') return false;
    const int hi = hex_nibble_upper(text[3]);
    const int lo = hex_nibble_upper(text[4]);
    if (hi < 0 || lo < 0) return false;
    if (out) *out = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4u) & 0x0fu]);
                    out.push_back(hex[c & 0x0fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_float(float value) {
    if (value == 0.0f) return "0";
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(9) << std::defaultfloat << value;
    return oss.str();
}

std::string canonical_json_for(const std::vector<VocabEntry> & sorted_entries) {
    std::string out;
    out.reserve(64u + sorted_entries.size() * 64u);
    out += "{\"format\":\"cyber_llama.token_codec.v1\",\"entries\":[";
    for (size_t i = 0; i < sorted_entries.size(); ++i) {
        const VocabEntry & e = sorted_entries[i];
        if (i > 0) out.push_back(',');
        out += "{\"id\":";
        out += std::to_string(e.id);
        out += ",\"type\":\"";
        out += token_type_name(e.type);
        out += "\",\"score\":";
        out += json_float(e.score);
        out += ",\"text\":";
        out += json_escape(e.text);
        out.push_back('}');
    }
    out += "]}";
    return out;
}

// ---------------------------------------------------------------------------
// Byte trie (small branching factor, deterministic insertion/lookup)
// ---------------------------------------------------------------------------

struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> edges;
    int64_t token_id = -1;
};

struct Trie {
    std::vector<TrieNode> nodes;

    Trie() { nodes.emplace_back(); }

    void insert(const std::string & text, uint32_t id) {
        if (text.empty()) return;
        int32_t cur = 0;
        for (unsigned char c : text) {
            int32_t next = -1;
            for (const auto & edge : nodes[static_cast<size_t>(cur)].edges) {
                if (edge.first == c) {
                    next = edge.second;
                    break;
                }
            }
            if (next < 0) {
                next = static_cast<int32_t>(nodes.size());
                nodes.emplace_back();
                nodes[static_cast<size_t>(cur)].edges.emplace_back(c, next);
            }
            cur = next;
        }
        if (nodes[static_cast<size_t>(cur)].token_id < 0 ||
            static_cast<int64_t>(id) < nodes[static_cast<size_t>(cur)].token_id) {
            nodes[static_cast<size_t>(cur)].token_id = static_cast<int64_t>(id);
        }
    }

    bool match_longest(const std::string & text, size_t pos, size_t end,
                       int64_t * out_id, size_t * out_len) const {
        if (nodes.empty() || pos >= end) return false;
        int32_t cur = 0;
        int64_t best_id = -1;
        size_t best_len = 0;
        for (size_t i = pos; i < end; ++i) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            int32_t next = -1;
            for (const auto & edge : nodes[static_cast<size_t>(cur)].edges) {
                if (edge.first == c) {
                    next = edge.second;
                    break;
                }
            }
            if (next < 0) break;
            cur = next;
            const int64_t tid = nodes[static_cast<size_t>(cur)].token_id;
            if (tid >= 0) {
                best_id = tid;
                best_len = i - pos + 1u;
            }
        }
        if (best_id < 0) return false;
        if (out_id) *out_id = best_id;
        if (out_len) *out_len = best_len;
        return true;
    }
};

} // namespace

// ---------------------------------------------------------------------------
// Compiled vocabulary implementation
// ---------------------------------------------------------------------------

struct VocabularyImpl {
    std::vector<VocabEntry> entries; // sorted by ascending id
    std::unordered_map<uint32_t, size_t> id_to_index;
    std::unordered_map<std::string, size_t> text_to_index;
    std::array<int64_t, 256> byte_ids;
    std::array<int64_t, 256> single_byte_normal_ids;
    Trie literal_trie;
    Trie special_trie;
    VocabReceipt receipt;

    VocabularyImpl() {
        byte_ids.fill(-1);
        single_byte_normal_ids.fill(-1);
    }
};

struct VocabularyAccess {
    static Vocabulary make(std::shared_ptr<const VocabularyImpl> impl) noexcept {
        return Vocabulary(std::move(impl));
    }
    static const VocabularyImpl * get(const Vocabulary & vocab) noexcept {
        return vocab.impl_.get();
    }
};

namespace {

bool semantic_token_bytes(const VocabEntry & e, std::string * out) {
    if (e.type == TokenType::Byte) {
        uint8_t b = 0;
        if (!parse_byte_token_text(e.text, &b)) return false;
        out->assign(1u, static_cast<char>(b));
        return true;
    }
    if (e.type == TokenType::Normal) {
        *out = e.text;
        return true;
    }
    return false;
}

TokenStatus validate_merges_impl(
        const VocabularyImpl & impl,
        const std::vector<BpeMerge> & merges,
        uint32_t max_merges,
        std::string * detail) {
    if (max_merges == 0u) {
        if (detail) *detail = "max-merges-zero";
        return TokenStatus::InvalidArgument;
    }
    if (merges.size() > static_cast<size_t>(max_merges)) {
        if (detail) *detail = "merge-count";
        return TokenStatus::Oversize;
    }
    std::unordered_set<uint64_t> seen_pairs;
    seen_pairs.reserve(merges.size() * 2u + 1u);
    for (size_t i = 0; i < merges.size(); ++i) {
        const BpeMerge & m = merges[i];
        const auto lit = impl.id_to_index.find(m.left);
        if (lit == impl.id_to_index.end()) {
            if (detail) *detail = "unknown-left-id:" + std::to_string(m.left);
            return TokenStatus::MalformedMerge;
        }
        const auto rit = impl.id_to_index.find(m.right);
        if (rit == impl.id_to_index.end()) {
            if (detail) *detail = "unknown-right-id:" + std::to_string(m.right);
            return TokenStatus::MalformedMerge;
        }
        const auto mit = impl.id_to_index.find(m.merged);
        if (mit == impl.id_to_index.end()) {
            if (detail) *detail = "unknown-merged-id:" + std::to_string(m.merged);
            return TokenStatus::MalformedMerge;
        }
        const VocabEntry & left = impl.entries[lit->second];
        const VocabEntry & right = impl.entries[rit->second];
        const VocabEntry & merged = impl.entries[mit->second];
        if (left.type != TokenType::Normal && left.type != TokenType::Byte) {
            if (detail) *detail = "left-type";
            return TokenStatus::MalformedMerge;
        }
        if (right.type != TokenType::Normal && right.type != TokenType::Byte) {
            if (detail) *detail = "right-type";
            return TokenStatus::MalformedMerge;
        }
        if (merged.type != TokenType::Normal) {
            if (detail) *detail = "merged-type";
            return TokenStatus::MalformedMerge;
        }
        std::string left_bytes;
        std::string right_bytes;
        std::string merged_bytes;
        if (!semantic_token_bytes(left, &left_bytes) ||
            !semantic_token_bytes(right, &right_bytes)) {
            if (detail) *detail = "semantic-bytes";
            return TokenStatus::MalformedMerge;
        }
        merged_bytes = merged.text;
        if (merged_bytes != left_bytes + right_bytes) {
            if (detail) *detail = "text-mismatch";
            return TokenStatus::MalformedMerge;
        }
        const uint64_t key = (static_cast<uint64_t>(m.left) << 32u) |
                             static_cast<uint64_t>(m.right);
        if (!seen_pairs.insert(key).second) {
            if (detail) *detail = "duplicate-pair";
            return TokenStatus::MalformedMerge;
        }
    }
    if (detail) *detail = "OK";
    return TokenStatus::Ok;
}

std::unordered_map<uint64_t, size_t> build_merge_map(const std::vector<BpeMerge> & merges) {
    std::unordered_map<uint64_t, size_t> map;
    map.reserve(merges.size() * 2u + 1u);
    for (size_t i = 0; i < merges.size(); ++i) {
        const uint64_t key = (static_cast<uint64_t>(merges[i].left) << 32u) |
                             static_cast<uint64_t>(merges[i].right);
        map.emplace(key, i);
    }
    return map;
}

TokenStatus encode_span_greedy(
        const VocabularyImpl & impl,
        const std::string & text,
        size_t begin,
        size_t end,
        const TokenizerConfig & config,
        std::vector<uint32_t> & out,
        std::string * detail) {
    size_t pos = begin;
    while (pos < end) {
        int64_t token_id = -1;
        size_t match_len = 0;
        if (impl.literal_trie.match_longest(text, pos, end, &token_id, &match_len)) {
            if (match_len == 0u) {
                if (detail) *detail = "zero-length-match";
                return TokenStatus::MalformedToken;
            }
            if (out.size() >= static_cast<size_t>(config.max_tokens)) {
                if (detail) *detail = "max-tokens";
                return TokenStatus::BudgetExceeded;
            }
            out.push_back(static_cast<uint32_t>(token_id));
            pos += match_len;
            continue;
        }
        const uint8_t b = static_cast<uint8_t>(static_cast<unsigned char>(text[pos]));
        if (!config.byte_fallback) {
            if (detail) *detail = "no-token-match-byte:" + std::to_string(static_cast<unsigned>(b));
            return TokenStatus::UnknownToken;
        }
        const int64_t byte_id = impl.byte_ids[b];
        if (byte_id < 0) {
            if (detail) *detail = "missing-byte-token:" + std::to_string(static_cast<unsigned>(b));
            return TokenStatus::MissingByteFallback;
        }
        if (out.size() >= static_cast<size_t>(config.max_tokens)) {
            if (detail) *detail = "max-tokens";
            return TokenStatus::BudgetExceeded;
        }
        out.push_back(static_cast<uint32_t>(byte_id));
        ++pos;
    }
    return TokenStatus::Ok;
}

TokenStatus encode_span_bpe(
        const VocabularyImpl & impl,
        const std::string & text,
        size_t begin,
        size_t end,
        const TokenizerConfig & config,
        const std::unordered_map<uint64_t, size_t> & merge_map,
        std::vector<uint32_t> & out,
        std::string * detail) {
    std::vector<uint32_t> symbols;
    symbols.reserve(end - begin);
    for (size_t pos = begin; pos < end; ++pos) {
        const uint8_t b = static_cast<uint8_t>(static_cast<unsigned char>(text[pos]));
        int64_t id = -1;
        if (config.byte_fallback && impl.byte_ids[b] >= 0) {
            id = impl.byte_ids[b];
        } else if (impl.single_byte_normal_ids[b] >= 0) {
            id = impl.single_byte_normal_ids[b];
        } else if (config.byte_fallback) {
            if (detail) *detail = "missing-base-token:" + std::to_string(static_cast<unsigned>(b));
            return TokenStatus::MissingByteFallback;
        } else {
            if (detail) *detail = "no-base-token:" + std::to_string(static_cast<unsigned>(b));
            return TokenStatus::UnknownToken;
        }
        symbols.push_back(static_cast<uint32_t>(id));
    }

    while (symbols.size() >= 2u) {
        bool found = false;
        uint32_t best_rank = 0;
        size_t best_pos = 0;
        size_t best_merge_index = 0;
        for (size_t j = 0; j + 1u < symbols.size(); ++j) {
            const uint64_t key = (static_cast<uint64_t>(symbols[j]) << 32u) |
                                 static_cast<uint64_t>(symbols[j + 1u]);
            const auto it = merge_map.find(key);
            if (it == merge_map.end()) continue;
            const uint32_t rank = config.merges[it->second].rank;
            if (!found || rank < best_rank) {
                found = true;
                best_rank = rank;
                best_pos = j;
                best_merge_index = it->second;
            }
        }
        if (!found) break;
        symbols[best_pos] = config.merges[best_merge_index].merged;
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_pos + 1u));
    }

    if (out.size() > static_cast<size_t>(config.max_tokens) ||
        symbols.size() > static_cast<size_t>(config.max_tokens) - out.size()) {
        if (detail) *detail = "max-tokens";
        return TokenStatus::BudgetExceeded;
    }
    out.insert(out.end(), symbols.begin(), symbols.end());
    return TokenStatus::Ok;
}

bool config_encode_caps_valid(const TokenizerConfig & config) {
    return config.max_input_bytes > 0u && config.max_tokens > 0u &&
           config.max_decode_tokens > 0u && config.max_decode_bytes > 0u &&
           config.max_merges > 0u;
}

} // namespace

// ---------------------------------------------------------------------------
// Public status / type names
// ---------------------------------------------------------------------------

const char * token_status_name(TokenStatus status) noexcept {
    switch (status) {
        case TokenStatus::Ok:                  return "OK";
        case TokenStatus::InvalidArgument:     return "INVALID_ARGUMENT";
        case TokenStatus::EmptyVocab:          return "EMPTY_VOCAB";
        case TokenStatus::DuplicateId:         return "DUPLICATE_ID";
        case TokenStatus::MalformedToken:      return "MALFORMED_TOKEN";
        case TokenStatus::UnknownUtf8:         return "UNKNOWN_UTF8";
        case TokenStatus::Truncated:           return "TRUNCATED";
        case TokenStatus::Oversize:            return "OVERSIZE";
        case TokenStatus::BudgetExceeded:      return "BUDGET_EXCEEDED";
        case TokenStatus::InvalidTokenId:      return "INVALID_TOKEN_ID";
        case TokenStatus::UnknownToken:        return "UNKNOWN_TOKEN";
        case TokenStatus::MissingByteFallback: return "MISSING_BYTE_FALLBACK";
        case TokenStatus::MalformedMerge:      return "MALFORMED_MERGE";
        case TokenStatus::Tamper:              return "TAMPER";
    }
    return "INVALID_ARGUMENT";
}

const char * token_status_reason(TokenStatus status) noexcept {
    switch (status) {
        case TokenStatus::Ok:                  return "OK";
        case TokenStatus::InvalidArgument:     return "RED:invalid-argument";
        case TokenStatus::EmptyVocab:          return "NODATA:empty-vocab";
        case TokenStatus::DuplicateId:         return "RED:duplicate-id";
        case TokenStatus::MalformedToken:      return "RED:malformed-token";
        case TokenStatus::UnknownUtf8:         return "RED:unknown-utf8";
        case TokenStatus::Truncated:           return "RED:truncated";
        case TokenStatus::Oversize:            return "RED:oversize";
        case TokenStatus::BudgetExceeded:      return "RED:budget-exceeded";
        case TokenStatus::InvalidTokenId:      return "RED:invalid-token-id";
        case TokenStatus::UnknownToken:        return "RED:unknown-token";
        case TokenStatus::MissingByteFallback: return "RED:missing-byte-fallback";
        case TokenStatus::MalformedMerge:      return "RED:malformed-merge";
        case TokenStatus::Tamper:              return "RED:tamper";
    }
    return "RED:invalid-argument";
}

const char * token_type_name(TokenType type) noexcept {
    switch (type) {
        case TokenType::Normal:  return "normal";
        case TokenType::Control: return "control";
        case TokenType::Unused:  return "unused";
        case TokenType::Byte:    return "byte";
    }
    return "unknown";
}

bool token_type_valid(uint8_t raw) noexcept {
    return raw <= static_cast<uint8_t>(TokenType::Byte);
}

const char * codec_mode_name(CodecMode mode) noexcept {
    switch (mode) {
        case CodecMode::GreedyLongest: return "greedy-longest";
        case CodecMode::BpeMergeRank:  return "bpe-merge-rank";
    }
    return "unknown";
}

bool validate_vocab_limits(const VocabLimits & limits, std::string * reason) noexcept {
    const bool ok = limits.max_entries > 0u && limits.max_entries <= kHardMaxEntries &&
                    limits.max_token_bytes > 0u && limits.max_token_bytes <= kHardMaxTokenBytes &&
                    limits.max_total_bytes > 0u && limits.max_total_bytes <= kHardMaxTotalBytes;
    if (reason) *reason = ok ? "OK" : "RED:invalid-argument";
    return ok;
}

TokenStatus validate_utf8(const std::string & bytes, std::string * detail) {
    return validate_utf8_detail(bytes, detail);
}

// ---------------------------------------------------------------------------
// Vocabulary
// ---------------------------------------------------------------------------

bool Vocabulary::empty() const noexcept {
    return !impl_ || impl_->entries.empty();
}

size_t Vocabulary::size() const noexcept {
    return impl_ ? impl_->entries.size() : 0u;
}

const std::vector<VocabEntry> & Vocabulary::entries() const noexcept {
    static const std::vector<VocabEntry> kEmpty;
    return impl_ ? impl_->entries : kEmpty;
}

const VocabEntry * Vocabulary::find_id(uint32_t id) const noexcept {
    if (!impl_) return nullptr;
    const auto it = impl_->id_to_index.find(id);
    if (it == impl_->id_to_index.end()) return nullptr;
    return &impl_->entries[it->second];
}

const VocabEntry * Vocabulary::find_text(const std::string & text) const noexcept {
    if (!impl_) return nullptr;
    const auto it = impl_->text_to_index.find(text);
    if (it == impl_->text_to_index.end()) return nullptr;
    return &impl_->entries[it->second];
}

int64_t Vocabulary::byte_token_id(uint8_t byte) const noexcept {
    if (!impl_) return -1;
    return impl_->byte_ids[byte];
}

bool Vocabulary::has_complete_byte_fallback() const noexcept {
    return impl_ && impl_->receipt.has_complete_byte_fallback;
}

const VocabReceipt & Vocabulary::receipt() const noexcept {
    static const VocabReceipt kEmpty;
    return impl_ ? impl_->receipt : kEmpty;
}

const std::string & Vocabulary::canonical_json() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->receipt.canonical_json : kEmpty;
}

const std::string & Vocabulary::sha256() const noexcept {
    static const std::string kEmpty;
    return impl_ ? impl_->receipt.sha256 : kEmpty;
}

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

VocabBuildResult build_vocabulary(std::vector<VocabEntry> entries, const VocabLimits & limits) {
    VocabBuildResult res;
    res.status = TokenStatus::InvalidArgument;
    res.reason = token_status_reason(res.status);

    if (!validate_vocab_limits(limits, nullptr)) {
        res.detail = "limits";
        return res;
    }
    if (entries.empty()) {
        res.status = TokenStatus::EmptyVocab;
        res.reason = token_status_reason(res.status);
        res.detail = "no-entries";
        return res;
    }
    if (entries.size() > static_cast<size_t>(limits.max_entries)) {
        res.status = TokenStatus::Oversize;
        res.reason = token_status_reason(res.status);
        res.detail = "entry-count";
        return res;
    }

    std::unordered_set<uint32_t> seen_ids;
    seen_ids.reserve(entries.size() * 2u + 1u);
    uint64_t total_text_bytes = 0;
    for (const VocabEntry & e : entries) {
        if (!seen_ids.insert(e.id).second) {
            res.status = TokenStatus::DuplicateId;
            res.reason = token_status_reason(res.status);
            res.detail = "duplicate-id:" + std::to_string(e.id);
            return res;
        }
        if (!token_type_valid(static_cast<uint8_t>(e.type))) {
            res.status = TokenStatus::MalformedToken;
            res.reason = token_status_reason(res.status);
            res.detail = "token-type";
            return res;
        }
        if (e.text.size() > static_cast<size_t>(limits.max_token_bytes)) {
            res.status = TokenStatus::Oversize;
            res.reason = token_status_reason(res.status);
            res.detail = "token-text-length";
            return res;
        }
        if (!std::isfinite(e.score)) {
            res.status = TokenStatus::MalformedToken;
            res.reason = token_status_reason(res.status);
            res.detail = "score-not-finite";
            return res;
        }
        if (e.type == TokenType::Byte) {
            if (!parse_byte_token_text(e.text, nullptr)) {
                res.status = TokenStatus::MalformedToken;
                res.reason = token_status_reason(res.status);
                res.detail = "byte-token-text";
                return res;
            }
        } else {
            if (e.text.empty() && e.type != TokenType::Unused) {
                res.status = TokenStatus::MalformedToken;
                res.reason = token_status_reason(res.status);
                res.detail = "empty-token-text";
                return res;
            }
            if (!e.text.empty()) {
                std::string utf8_detail;
                const TokenStatus utf8_st = validate_utf8_detail(e.text, &utf8_detail);
                if (utf8_st != TokenStatus::Ok) {
                    res.status = utf8_st;
                    res.reason = token_status_reason(utf8_st);
                    res.detail = "token-text:" + utf8_detail;
                    return res;
                }
            }
        }
        total_text_bytes += static_cast<uint64_t>(e.text.size());
        if (total_text_bytes > static_cast<uint64_t>(limits.max_total_bytes)) {
            res.status = TokenStatus::Oversize;
            res.reason = token_status_reason(res.status);
            res.detail = "total-text-bytes";
            return res;
        }
    }

    std::shared_ptr<VocabularyImpl> impl = std::make_shared<VocabularyImpl>();
    impl->entries = std::move(entries);
    std::sort(impl->entries.begin(), impl->entries.end(),
              [](const VocabEntry & a, const VocabEntry & b) { return a.id < b.id; });

    impl->id_to_index.reserve(impl->entries.size() * 2u + 1u);
    impl->text_to_index.reserve(impl->entries.size() * 2u + 1u);

    uint32_t normal_count = 0;
    uint32_t control_count = 0;
    uint32_t unused_count = 0;
    uint32_t byte_count = 0;

    for (size_t i = 0; i < impl->entries.size(); ++i) {
        const VocabEntry & e = impl->entries[i];
        impl->id_to_index.emplace(e.id, i);
        if (!e.text.empty()) {
            const auto it = impl->text_to_index.find(e.text);
            if (it == impl->text_to_index.end()) {
                impl->text_to_index.emplace(e.text, i);
            } else if (e.id < impl->entries[it->second].id) {
                impl->text_to_index[e.text] = i;
            }
        }
        switch (e.type) {
            case TokenType::Normal:
                ++normal_count;
                impl->literal_trie.insert(e.text, e.id);
                if (e.text.size() == 1u) {
                    const uint8_t b = static_cast<uint8_t>(static_cast<unsigned char>(e.text[0]));
                    if (impl->single_byte_normal_ids[b] < 0 ||
                        static_cast<int64_t>(e.id) < impl->single_byte_normal_ids[b]) {
                        impl->single_byte_normal_ids[b] = static_cast<int64_t>(e.id);
                    }
                }
                break;
            case TokenType::Control:
                ++control_count;
                impl->special_trie.insert(e.text, e.id);
                break;
            case TokenType::Unused:
                ++unused_count;
                break;
            case TokenType::Byte: {
                ++byte_count;
                uint8_t b = 0;
                parse_byte_token_text(e.text, &b);
                if (impl->byte_ids[b] < 0 ||
                    static_cast<int64_t>(e.id) < impl->byte_ids[b]) {
                    impl->byte_ids[b] = static_cast<int64_t>(e.id);
                }
                break;
            }
        }
    }

    uint32_t byte_present = 0;
    for (int b = 0; b < 256; ++b) {
        if (impl->byte_ids[static_cast<size_t>(b)] >= 0) ++byte_present;
    }

    impl->receipt.canonical_json = canonical_json_for(impl->entries);
    impl->receipt.sha256 = sha256_hex(impl->receipt.canonical_json);
    impl->receipt.entry_count = static_cast<uint32_t>(impl->entries.size());
    impl->receipt.max_id = impl->entries.back().id;
    impl->receipt.normal_count = normal_count;
    impl->receipt.control_count = control_count;
    impl->receipt.unused_count = unused_count;
    impl->receipt.byte_count = byte_count;
    impl->receipt.byte_tokens_present = byte_present;
    impl->receipt.has_complete_byte_fallback = (byte_present == 256u);

    res.status = TokenStatus::Ok;
    res.reason = token_status_reason(res.status);
    res.detail = "OK";
    res.vocab = VocabularyAccess::make(impl);
    return res;
}

// ---------------------------------------------------------------------------
// BPE merge validation
// ---------------------------------------------------------------------------

TokenStatus validate_bpe_merges(
        const Vocabulary & vocab,
        const std::vector<BpeMerge> & merges,
        uint32_t max_merges,
        std::string * reason,
        std::string * detail) {
    if (max_merges == 0u) {
        if (reason) *reason = token_status_reason(TokenStatus::InvalidArgument);
        if (detail) *detail = "max-merges-zero";
        return TokenStatus::InvalidArgument;
    }
    const VocabularyImpl * impl = VocabularyAccess::get(vocab);
    if (!impl) {
        if (reason) *reason = token_status_reason(TokenStatus::EmptyVocab);
        if (detail) *detail = "vocab";
        return TokenStatus::EmptyVocab;
    }
    std::string d;
    const TokenStatus st = validate_merges_impl(*impl, merges, max_merges, &d);
    if (reason) *reason = token_status_reason(st);
    if (detail) *detail = d;
    return st;
}

// ---------------------------------------------------------------------------
// Encode
// ---------------------------------------------------------------------------

EncodeResult encode(
        const Vocabulary & vocab,
        const std::string & text,
        const TokenizerConfig & config) {
    EncodeResult res;
    res.status = TokenStatus::InvalidArgument;
    res.reason = token_status_reason(res.status);

    auto fail = [&res](TokenStatus st, const std::string & detail) -> EncodeResult {
        res.status = st;
        res.reason = token_status_reason(st);
        res.detail = detail;
        res.tokens.clear();
        res.consumed_bytes = 0;
        return res;
    };

    if (static_cast<uint8_t>(config.mode) > static_cast<uint8_t>(CodecMode::BpeMergeRank)) {
        return fail(TokenStatus::InvalidArgument, "mode");
    }
    if (!config_encode_caps_valid(config)) {
        return fail(TokenStatus::InvalidArgument, "caps");
    }
    const VocabularyImpl * impl = VocabularyAccess::get(vocab);
    if (!impl) {
        return fail(TokenStatus::EmptyVocab, "vocab");
    }
    if (text.size() > static_cast<size_t>(config.max_input_bytes)) {
        return fail(TokenStatus::Oversize, "input-bytes");
    }
    if (config.strict_utf8_input) {
        std::string utf8_detail;
        const TokenStatus utf8_st = validate_utf8_detail(text, &utf8_detail);
        if (utf8_st != TokenStatus::Ok) {
            return fail(utf8_st, "input:" + utf8_detail);
        }
    }

    std::unordered_map<uint64_t, size_t> merge_map;
    if (config.mode == CodecMode::BpeMergeRank) {
        std::string merge_detail;
        const TokenStatus merge_st =
                validate_merges_impl(*impl, config.merges, config.max_merges, &merge_detail);
        if (merge_st != TokenStatus::Ok) {
            return fail(merge_st, "merges:" + merge_detail);
        }
        merge_map = build_merge_map(config.merges);
    }

    std::vector<uint32_t> out;
    out.reserve(std::min<size_t>(text.size(), static_cast<size_t>(config.max_tokens)));

    auto encode_span = [&](size_t begin, size_t end, std::string * detail) -> TokenStatus {
        if (config.mode == CodecMode::GreedyLongest) {
            return encode_span_greedy(*impl, text, begin, end, config, out, detail);
        }
        return encode_span_bpe(*impl, text, begin, end, config, merge_map, out, detail);
    };

    size_t i = 0;
    size_t span_start = 0;
    while (i < text.size()) {
        int64_t special_id = -1;
        size_t special_len = 0;
        if (config.parse_special_tokens &&
            impl->special_trie.match_longest(text, i, text.size(), &special_id, &special_len)) {
            if (span_start < i) {
                std::string span_detail;
                const TokenStatus span_st = encode_span(span_start, i, &span_detail);
                if (span_st != TokenStatus::Ok) return fail(span_st, span_detail);
            }
            if (out.size() >= static_cast<size_t>(config.max_tokens)) {
                return fail(TokenStatus::BudgetExceeded, "max-tokens");
            }
            out.push_back(static_cast<uint32_t>(special_id));
            i += special_len;
            span_start = i;
        } else {
            ++i;
        }
    }
    if (span_start < text.size()) {
        std::string span_detail;
        const TokenStatus span_st = encode_span(span_start, text.size(), &span_detail);
        if (span_st != TokenStatus::Ok) return fail(span_st, span_detail);
    }

    res.status = TokenStatus::Ok;
    res.reason = token_status_reason(res.status);
    res.detail = "OK";
    res.tokens = std::move(out);
    res.consumed_bytes = static_cast<uint64_t>(text.size());
    return res;
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------

DecodeResult decode(
        const Vocabulary & vocab,
        const std::vector<uint32_t> & ids,
        const TokenizerConfig & config) {
    DecodeResult res;
    res.status = TokenStatus::InvalidArgument;
    res.reason = token_status_reason(res.status);

    auto fail = [&res](TokenStatus st, const std::string & detail) -> DecodeResult {
        res.status = st;
        res.reason = token_status_reason(st);
        res.detail = detail;
        res.text.clear();
        res.bytes_written = 0;
        return res;
    };

    if (config.max_decode_tokens == 0u || config.max_decode_bytes == 0u) {
        return fail(TokenStatus::InvalidArgument, "decode-caps");
    }
    const VocabularyImpl * impl = VocabularyAccess::get(vocab);
    if (!impl) {
        return fail(TokenStatus::EmptyVocab, "vocab");
    }
    if (ids.size() > static_cast<size_t>(config.max_decode_tokens)) {
        return fail(TokenStatus::Oversize, "decode-tokens");
    }

    std::string out;
    const size_t max_bytes = static_cast<size_t>(config.max_decode_bytes);
    for (uint32_t id : ids) {
        const auto it = impl->id_to_index.find(id);
        if (it == impl->id_to_index.end()) {
            return fail(TokenStatus::InvalidTokenId, "id:" + std::to_string(id));
        }
        const VocabEntry & e = impl->entries[it->second];
        if (e.type == TokenType::Byte) {
            uint8_t b = 0;
            if (!parse_byte_token_text(e.text, &b)) {
                return fail(TokenStatus::MalformedToken, "byte-token-text");
            }
            if (out.size() >= max_bytes) {
                return fail(TokenStatus::Oversize, "decode-bytes");
            }
            out.push_back(static_cast<char>(b));
        } else {
            if (e.text.size() > max_bytes - out.size()) {
                return fail(TokenStatus::Oversize, "decode-bytes");
            }
            out += e.text;
        }
    }
    if (config.strict_utf8_output) {
        std::string utf8_detail;
        const TokenStatus utf8_st = validate_utf8_detail(out, &utf8_detail);
        if (utf8_st != TokenStatus::Ok) {
            return fail(utf8_st, "output:" + utf8_detail);
        }
    }

    res.status = TokenStatus::Ok;
    res.reason = token_status_reason(res.status);
    res.detail = "OK";
    res.bytes_written = static_cast<uint64_t>(out.size());
    res.text = std::move(out);
    return res;
}

// ---------------------------------------------------------------------------
// Receipt verification
// ---------------------------------------------------------------------------

bool verify_vocab_receipt(
        const Vocabulary & vocab,
        const VocabReceipt & expected,
        std::string * reason,
        std::string * detail) {
    auto bad = [reason, detail](const std::string & d) -> bool {
        if (reason) *reason = token_status_reason(TokenStatus::Tamper);
        if (detail) *detail = d;
        return false;
    };
    if (!vocab.valid()) return bad("invalid-vocab");
    const VocabReceipt & actual = vocab.receipt();
    if (expected.sha256 != actual.sha256) return bad("sha256");
    if (expected.canonical_json != actual.canonical_json) return bad("canonical_json");
    if (expected.entry_count != actual.entry_count) return bad("entry_count");
    if (expected.max_id != actual.max_id) return bad("max_id");
    if (expected.normal_count != actual.normal_count) return bad("normal_count");
    if (expected.control_count != actual.control_count) return bad("control_count");
    if (expected.unused_count != actual.unused_count) return bad("unused_count");
    if (expected.byte_count != actual.byte_count) return bad("byte_count");
    if (expected.byte_tokens_present != actual.byte_tokens_present) {
        return bad("byte_tokens_present");
    }
    if (expected.has_complete_byte_fallback != actual.has_complete_byte_fallback) {
        return bad("has_complete_byte_fallback");
    }
    if (reason) *reason = token_status_reason(TokenStatus::Ok);
    if (detail) *detail = "OK";
    return true;
}

} // namespace token_codec
} // namespace cyber_llama
