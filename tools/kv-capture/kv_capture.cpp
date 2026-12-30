// R214 KV capture + compression showdown driver.
//
// Two build modes from this single owned source file:
//   (default)          tools/kv-capture/kv_capture.cpp -> /tmp/opencode/r214/bin/kv_capture
//                      Loads a local GGUF through the public llama C API, runs a
//                      short deterministic prefill+decode, captures the raw
//                      llama_state_seq_get_data(seq_id=0) blob, parses the
//                      serialized KV-cache section into float32 K/V matrices,
//                      and writes blob + metadata + extract bundle to the
//                      capture directory (never writes raw prompt text).
//   -DR214_BENCH       tools/kv-capture/kv_capture.cpp -> /tmp/opencode/r214/bin/kv_bench
//                      Links the standalone classical KV codec sources and
//                      benchmarks completed codecs plus controls on captured
//                      blocks. If capture failed, emits typed NODATA for the
//                      OBSERVED suite and still runs the SYNTHETIC
//                      kv_quality_eval baseline reference.
//
// Classical CPU only. Deterministic. No commits, no raw model KV in receipts.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256
// -----------------------------------------------------------------------------
struct Sha256 {
    uint32_t h[8];
    uint64_t total = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    Sha256() { reset(); }
    void reset() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        total = 0; buf_len = 0;
    }
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[i*4]) << 24) | (uint32_t(p[i*4+1]) << 16) |
                   (uint32_t(p[i*4+2]) << 8) | uint32_t(p[i*4+3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    void update(const uint8_t * data, size_t len) {
        total += len;
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf) - buf_len);
            if (take) std::memcpy(buf + buf_len, data, take);
            buf_len += take; data += take; len -= take;
            if (buf_len == sizeof(buf)) { block(buf); buf_len = 0; }
        }
    }
    void final(uint8_t out[32]) {
        const uint64_t bits = total * 8ull;
        const uint8_t one = 0x80u;
        update(&one, 1);
        uint8_t zero = 0;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = uint8_t(bits >> (56 - 8*i));
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[i*4]   = uint8_t(h[i] >> 24);
            out[i*4+1] = uint8_t(h[i] >> 16);
            out[i*4+2] = uint8_t(h[i] >> 8);
            out[i*4+3] = uint8_t(h[i]);
        }
    }
};

std::string hex_bytes(const uint8_t * d, size_t n) {
    static const char * hx = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2*i] = hx[(d[i] >> 4) & 15u];
        s[2*i+1] = hx[d[i] & 15u];
    }
    return s;
}

std::string sha256_buf(const void * data, size_t len) {
    Sha256 s;
    s.update(static_cast<const uint8_t *>(data), len);
    uint8_t d[32];
    s.final(d);
    return hex_bytes(d, 32);
}

[[maybe_unused]] std::string sha256_str(const std::string & s) {
    return sha256_buf(s.data(), s.size());
}

std::string json_escape(const std::string & s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\b': o << "\\b"; break;
            case '\f': o << "\\f"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default:
                if (c < 0x20) {
                    o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
                } else {
                    o << char(c);
                }
        }
    }
    return o.str();
}

std::string jstr(const std::string & s) { return "\"" + json_escape(s) + "\""; }

[[maybe_unused]] std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << std::setprecision(15) << v;
    return o.str();
}

[[maybe_unused]] bool read_whole_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0) f.read(reinterpret_cast<char *>(out.data()), n);
    return bool(f) || f.eof();
}

bool write_whole_file(const std::string & path, const void * data, size_t len) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (len) f.write(static_cast<const char *>(data), static_cast<std::streamsize>(len));
    return bool(f);
}

float half_bits_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = uint32_t((h >> 10) & 0x1fu);
    const uint32_t mant = uint32_t(h & 0x3ffu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | uint32_t(e + 127) << 23 | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | (exp + 112u) << 23 | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Shared KVEX bundle layout.
constexpr char kKvExMagic[8] = {'K','V','E','X','0','0','0','1'};
constexpr uint32_t kKvExVersion = 1u;

struct KvLayerData {
    uint32_t attn_slot = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<float> K;
    std::vector<float> V;
};

struct KvExtract {
    uint32_t n_slots = 0;
    uint32_t n_cells = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t v_trans = 0;
    std::vector<KvLayerData> layers;
};

[[maybe_unused]] void put_u32(std::vector<uint8_t> & v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(uint8_t((x >> (8*i)) & 0xffu));
}
[[maybe_unused]] void put_f32(std::vector<uint8_t> & v, float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    put_u32(v, x);
}
[[maybe_unused]] bool get_u32(const std::vector<uint8_t> & v, size_t off, uint32_t & x) {
    if (off + 4 > v.size()) return false;
    x = uint32_t(v[off]) | uint32_t(v[off+1]) << 8 | uint32_t(v[off+2]) << 16 | uint32_t(v[off+3]) << 24;
    return true;
}

} // namespace

// =============================================================================
// CAPTURE MODE
// =============================================================================
#ifndef R214_BENCH

#include "llama.h"

namespace {

extern "C" int32_t cyber_llama_ext_abi_version(void);

std::string base_name(const std::string & p) {
    const size_t pos = p.find_last_of('/');
    return pos == std::string::npos ? p : p.substr(pos + 1);
}

std::string model_meta_str(const llama_model * model, const char * key) {
    char buf[2048];
    std::memset(buf, 0, sizeof(buf));
    const int32_t n = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (n < 0) return std::string();
    return std::string(buf);
}

std::string sha256_file_stream(const std::string & path, uint64_t & out_size) {
    std::ifstream f(path, std::ios::binary);
    out_size = 0;
    if (!f) return std::string();
    std::vector<char> buf(1u << 20);
    Sha256 sha;
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = f.gcount();
        if (got > 0) {
            sha.update(reinterpret_cast<const uint8_t *>(buf.data()), static_cast<size_t>(got));
            out_size += static_cast<uint64_t>(got);
        }
    }
    uint8_t d[32];
    sha.final(d);
    return hex_bytes(d, 32);
}

struct CaptureMeta {
    std::string status = "NODATA:not-run";
    std::string model_path;
    std::string model_basename;
    std::string model_name;
    std::string model_arch;
    uint64_t model_size_bytes = 0;
    std::string model_file_sha256;
    int32_t abi_version = -1;
    uint32_t model_n_layer = 0;
    uint32_t model_n_embd = 0;
    uint32_t model_n_head = 0;
    uint32_t model_n_head_kv = 0;
    uint32_t model_n_vocab = 0;
    uint32_t n_ctx_req = 0;
    uint32_t n_ctx_actual = 0;
    uint32_t n_batch = 0;
    uint32_t n_ubatch = 0;
    uint32_t n_threads = 0;
    std::string capture_api = "llama_state_seq_get_data(seq_id=0)";
    std::string prompt_policy = "fixed generic non-sensitive prompt; only sha256 and token counts stored";
    std::string prompt_sha256;
    uint32_t prompt_token_count = 0;
    uint32_t generated_token_count = 0;
    std::string generated_tokens_sha256;
    uint32_t n_cells = 0;
    int32_t seq_pos_min = -1;
    int32_t seq_pos_max = -1;
    bool memory_present = false;
    bool memory_can_shift = false;
    uint64_t state_blob_bytes = 0;
    std::string state_blob_sha256;
    std::string parse_status = "NODATA:not-parsed";
    uint32_t extract_n_attn_slots = 0;
    uint32_t extract_n_cells = 0;
    uint32_t extract_n_head_kv = 0;
    uint32_t extract_head_dim = 0;
    uint32_t v_trans = 0;
    uint64_t extract_k_bytes = 0;
    uint64_t extract_v_bytes = 0;
    uint64_t extract_file_bytes = 0;
    std::string extract_sha256;
    uint64_t recurrent_tail_bytes = 0;
    int32_t rope_type = -1;
    uint32_t n_pos_per_embd = 1;
    uint32_t head_dim_hint = 0;
};

std::string capture_meta_json(const CaptureMeta & m) {
    std::ostringstream o;
    o << "{\n";
    o << "  \"capture_tool\": \"kv_capture.cpp/r214\",\n";
    o << "  \"status\": " << jstr(m.status) << ",\n";
    o << "  \"model_path\": " << jstr(m.model_path) << ",\n";
    o << "  \"model_basename\": " << jstr(m.model_basename) << ",\n";
    o << "  \"model_name\": " << jstr(m.model_name) << ",\n";
    o << "  \"model_arch\": " << jstr(m.model_arch) << ",\n";
    o << "  \"model_size_bytes\": " << m.model_size_bytes << ",\n";
    o << "  \"model_file_sha256\": " << jstr(m.model_file_sha256) << ",\n";
    o << "  \"libllama_abi_version\": " << m.abi_version << ",\n";
    o << "  \"model\": {"
      << "\"n_layer\": " << m.model_n_layer
      << ", \"n_embd\": " << m.model_n_embd
      << ", \"n_head\": " << m.model_n_head
      << ", \"n_head_kv\": " << m.model_n_head_kv
      << ", \"n_vocab\": " << m.model_n_vocab << "},\n";
    o << "  \"context\": {"
      << "\"n_ctx_req\": " << m.n_ctx_req
      << ", \"n_ctx_actual\": " << m.n_ctx_actual
      << ", \"n_batch\": " << m.n_batch
      << ", \"n_ubatch\": " << m.n_ubatch
      << ", \"n_threads\": " << m.n_threads
      << ", \"n_gpu_layers\": 0},\n";
    o << "  \"kv_layout\": {"
      << "\"rope_type\": " << m.rope_type
      << ", \"n_pos_per_embd\": " << m.n_pos_per_embd
      << ", \"cell_ext_skipped\": " << (m.n_pos_per_embd > 1 ? "true" : "false")
      << ", \"head_dim_hint\": " << m.head_dim_hint << "},\n";
    o << "  \"capture_api\": " << jstr(m.capture_api) << ",\n";
    o << "  \"prompt_policy\": " << jstr(m.prompt_policy) << ",\n";
    o << "  \"prompt_sha256\": " << jstr(m.prompt_sha256) << ",\n";
    o << "  \"prompt_token_count\": " << m.prompt_token_count << ",\n";
    o << "  \"generated_token_count\": " << m.generated_token_count << ",\n";
    o << "  \"generated_tokens_sha256\": " << jstr(m.generated_tokens_sha256) << ",\n";
    o << "  \"memory\": {"
      << "\"present\": " << (m.memory_present ? "true" : "false")
      << ", \"n_cells\": " << m.n_cells
      << ", \"seq_pos_min\": " << m.seq_pos_min
      << ", \"seq_pos_max\": " << m.seq_pos_max
      << ", \"can_shift\": " << (m.memory_can_shift ? "true" : "false")
      << ", \"note\": \"hybrid memory: seq_pos_min/max combine KV and recurrent caches; parsed KV cells in parse.n_cells\"},\n";
    o << "  \"state_blob\": {"
      << "\"bytes\": " << m.state_blob_bytes
      << ", \"sha256\": " << jstr(m.state_blob_sha256) << "},\n";
    o << "  \"parse\": {"
      << "\"status\": " << jstr(m.parse_status)
      << ", \"n_attn_slots\": " << m.extract_n_attn_slots
      << ", \"n_cells\": " << m.extract_n_cells
      << ", \"n_head_kv\": " << m.extract_n_head_kv
      << ", \"head_dim\": " << m.extract_head_dim
      << ", \"v_trans\": " << m.v_trans
      << ", \"k_bytes_f32\": " << m.extract_k_bytes
      << ", \"v_bytes_f32\": " << m.extract_v_bytes
      << ", \"extract_file_bytes\": " << m.extract_file_bytes
      << ", \"extract_sha256\": " << jstr(m.extract_sha256)
      << ", \"recurrent_tail_bytes\": " << m.recurrent_tail_bytes << "}\n";
    o << "}\n";
    return o.str();
}

void write_status_file(const std::string & dir, const std::string & status) {
    const std::string s = status + "\n";
    write_whole_file(dir + "/capture_status.txt", s.data(), s.size());
}

void write_meta(const std::string & dir, const CaptureMeta & m) {
    const std::string js = capture_meta_json(m);
    write_whole_file(dir + "/capture_meta.json", js.data(), js.size());
    write_status_file(dir, m.status);
}

struct ByteReader {
    const uint8_t * p = nullptr;
    size_t n = 0;
    size_t off = 0;
    bool bytes(void * dst, size_t k) {
        if (k > n - std::min(off, n)) return false;
        if (off + k > n) return false;
        std::memcpy(dst, p + off, k);
        off += k;
        return true;
    }
    template <typename T>
    bool read(T & out) {
        T tmp{};
        if (!bytes(&tmp, sizeof(T))) return false;
        out = tmp;
        return true;
    }
};

float bf16_to_float(uint16_t b) {
    uint32_t bits = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

bool decode_dense_bytes(const std::vector<uint8_t> & raw, int32_t type, uint32_t n_values,
                        std::vector<float> & out) {
    const size_t elem = type == 0 ? 4u : (type == 1 || type == 30 ? 2u : 0u);
    if (elem == 0) return false;
    if (raw.size() != static_cast<size_t>(n_values) * elem) return false;
    out.resize(n_values);
    for (uint32_t i = 0; i < n_values; ++i) {
        if (type == 0) {
            float f = 0.0f;
            std::memcpy(&f, raw.data() + size_t(i) * 4, 4);
            out[i] = f;
        } else if (type == 1) {
            uint16_t h = uint16_t(raw[size_t(i)*2]) | uint16_t(raw[size_t(i)*2+1]) << 8;
            out[i] = half_bits_to_float(h);
        } else {
            uint16_t b = uint16_t(raw[size_t(i)*2]) | uint16_t(raw[size_t(i)*2+1]) << 8;
            out[i] = bf16_to_float(b);
        }
    }
    return true;
}

// Parses the KV-cache prefix of the raw llama_state_seq_get_data blob.
// Layout follows src/llama-kv-cache.cpp state_write()/state_write_data() as of
// the build being linked; failures are typed, never guessed.
bool parse_state_blob(const std::vector<uint8_t> & blob, uint32_t n_head_kv_hint,
                      uint32_t head_dim_hint, uint32_t model_n_head,
                      bool cell_has_ext,
                      KvExtract & ex, uint64_t & tail_bytes, std::string & reason) {
    ByteReader r{blob.data(), blob.size(), 0};
    uint32_t n_stream = 0;
    if (!r.read(n_stream) || n_stream == 0 || n_stream > 16) {
        reason = "NODATA:parse-n-stream-invalid";
        return false;
    }
    std::vector<KvLayerData> collected;
    uint32_t total_cells = 0;
    uint32_t v_trans_last = 0;
    int64_t pos_min = std::numeric_limits<int64_t>::max();
    int64_t pos_max = std::numeric_limits<int64_t>::min();
    uint32_t cols_expected = 0;

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count = 0;
        if (!r.read(cell_count)) { reason = "NODATA:parse-truncated-cell-count"; return false; }
        if (cell_count == 0) continue;
        if (cell_count > (1u << 20)) { reason = "NODATA:parse-cell-count-overflow"; return false; }
        for (uint32_t i = 0; i < cell_count; ++i) {
            int32_t pos = 0;
            uint32_t n_seq_id = 0;
            if (!r.read(pos) || !r.read(n_seq_id)) {
                reason = "NODATA:parse-truncated-cell-meta"; return false;
            }
            if (n_seq_id > 64) { reason = "NODATA:parse-seq-id-count-overflow"; return false; }
            if (cell_has_ext) {
                // llama_kv_cell_ext { llama_pos x; llama_pos y; } is written
                // after pos/n_seq_id for M-RoPE/IM-RoPE layouts.
                int32_t ext_x = 0, ext_y = 0;
                if (!r.read(ext_x) || !r.read(ext_y)) {
                    reason = "NODATA:parse-truncated-cell-ext"; return false;
                }
            }
            for (uint32_t j = 0; j < n_seq_id; ++j) {
                int32_t sid = 0;
                if (!r.read(sid)) { reason = "NODATA:parse-truncated-seq-id"; return false; }
            }
            if (pos < pos_min) pos_min = pos;
            if (pos > pos_max) pos_max = pos;
        }
        uint32_t v_trans = 0, n_layer = 0;
        if (!r.read(v_trans) || !r.read(n_layer)) {
            reason = "NODATA:parse-truncated-kv-header"; return false;
        }
        if (n_layer == 0 || n_layer > 1024) {
            reason = "NODATA:parse-n-layer-invalid"; return false;
        }
        v_trans_last = v_trans;
        std::vector<KvLayerData> layers(n_layer);
        std::vector<int32_t> k_types(n_layer), v_types(n_layer);
        std::vector<uint32_t> k_cols(n_layer), v_cols(n_layer);

        // Keys: every attention layer.
        for (uint32_t l = 0; l < n_layer; ++l) {
            int32_t type = -1;
            uint64_t row_size = 0;
            if (!r.read(type) || !r.read(row_size)) {
                reason = "NODATA:parse-truncated-k-meta"; return false;
            }
            const uint64_t elem = type == 0 ? 4u : (type == 1 || type == 30 ? 2u : 0u);
            if (elem == 0) {
                reason = "NODATA:parse-unsupported-kv-type:" + std::to_string(type); return false;
            }
            if (row_size == 0 || row_size % elem != 0) {
                reason = "NODATA:parse-bad-k-row-size"; return false;
            }
            const uint64_t total = uint64_t(cell_count) * row_size;
            if (total > r.n - r.off || total > (1ull << 30)) {
                reason = "NODATA:parse-k-data-truncated"; return false;
            }
            const uint32_t cols = static_cast<uint32_t>(row_size / elem);
            std::vector<uint8_t> raw(static_cast<size_t>(total));
            if (!r.bytes(raw.data(), raw.size())) {
                reason = "NODATA:parse-k-data-truncated"; return false;
            }
            layers[l].rows = cell_count;
            layers[l].cols = cols;
            if (!decode_dense_bytes(raw, type, cell_count * cols, layers[l].K)) {
                reason = "NODATA:parse-k-decode-failed"; return false;
            }
            k_types[l] = type; k_cols[l] = cols;
            if (cols_expected == 0) cols_expected = cols;
            else if (cols != cols_expected) {
                reason = "NODATA:parse-heterogeneous-kv-cols"; return false;
            }
        }

        // Values.
        if (v_trans == 0) {
            for (uint32_t l = 0; l < n_layer; ++l) {
                int32_t type = -1;
                uint64_t row_size = 0;
                if (!r.read(type) || !r.read(row_size)) {
                    reason = "NODATA:parse-truncated-v-meta"; return false;
                }
                const uint64_t elem = type == 0 ? 4u : (type == 1 || type == 30 ? 2u : 0u);
                if (elem == 0) {
                    reason = "NODATA:parse-unsupported-kv-type:" + std::to_string(type); return false;
                }
                if (row_size == 0 || row_size % elem != 0) {
                    reason = "NODATA:parse-bad-v-row-size"; return false;
                }
                const uint64_t total = uint64_t(cell_count) * row_size;
                if (total > r.n - r.off || total > (1ull << 30)) {
                    reason = "NODATA:parse-v-data-truncated"; return false;
                }
                const uint32_t cols = static_cast<uint32_t>(row_size / elem);
                if (cols != cols_expected) {
                    reason = "NODATA:parse-heterogeneous-kv-cols"; return false;
                }
                std::vector<uint8_t> raw(static_cast<size_t>(total));
                if (!r.bytes(raw.data(), raw.size())) {
                    reason = "NODATA:parse-v-data-truncated"; return false;
                }
                if (!decode_dense_bytes(raw, type, cell_count * cols, layers[l].V)) {
                    reason = "NODATA:parse-v-decode-failed"; return false;
                }
                v_types[l] = type; v_cols[l] = cols;
            }
        } else {
            for (uint32_t l = 0; l < n_layer; ++l) {
                int32_t type = -1;
                uint32_t v_size_el = 0, n_embd_v = 0;
                if (!r.read(type) || !r.read(v_size_el) || !r.read(n_embd_v)) {
                    reason = "NODATA:parse-truncated-v-transposed-meta"; return false;
                }
                const uint64_t elem = type == 0 ? 4u : (type == 1 || type == 30 ? 2u : 0u);
                if (elem == 0) {
                    reason = "NODATA:parse-unsupported-kv-type:" + std::to_string(type); return false;
                }
                if (v_size_el != elem || n_embd_v != cols_expected) {
                    reason = "NODATA:parse-v-transposed-shape-mismatch"; return false;
                }
                const uint64_t total_elems = uint64_t(n_embd_v) * cell_count;
                const uint64_t total_bytes = total_elems * v_size_el;
                if (total_bytes > r.n - r.off || total_bytes > (1ull << 30)) {
                    reason = "NODATA:parse-v-data-truncated"; return false;
                }
                std::vector<uint8_t> raw(static_cast<size_t>(total_bytes));
                if (!r.bytes(raw.data(), raw.size())) {
                    reason = "NODATA:parse-v-data-truncated"; return false;
                }
                std::vector<float> stream;
                if (!decode_dense_bytes(raw, type, static_cast<uint32_t>(total_elems), stream)) {
                    reason = "NODATA:parse-v-decode-failed"; return false;
                }
                // Stored order: for j in [0, n_embd_v), all cells in order.
                layers[l].V.assign(static_cast<size_t>(cell_count) * n_embd_v, 0.0f);
                for (uint32_t j = 0; j < n_embd_v; ++j) {
                    for (uint32_t c = 0; c < cell_count; ++c) {
                        layers[l].V[size_t(c) * n_embd_v + j] = stream[size_t(j) * cell_count + c];
                    }
                }
                v_types[l] = type; v_cols[l] = n_embd_v;
            }
        }

        if (!collected.empty()) {
            reason = "NODATA:parse-multiple-nonempty-streams";
            return false;
        }
        collected = std::move(layers);
        total_cells = cell_count;
    }

    if (collected.empty() || total_cells == 0) {
        reason = "NODATA:parse-no-kv-cells";
        return false;
    }
    for (uint32_t i = 0; i < collected.size(); ++i) {
        collected[i].attn_slot = i;
    }
    ex.n_slots = static_cast<uint32_t>(collected.size());
    ex.n_cells = total_cells;
    ex.head_dim = head_dim_hint;
    if (ex.head_dim == 0 || cols_expected % ex.head_dim != 0) {
        reason = "NODATA:parse-head-dim-unresolved";
        return false;
    }
    ex.n_head_kv = cols_expected / ex.head_dim;
    if (n_head_kv_hint > 0 && ex.n_head_kv != n_head_kv_hint && model_n_head == 0) {
        reason = "NODATA:parse-head-kv-mismatch";
        return false;
    }
    if (ex.n_head_kv == 0) {
        reason = "NODATA:parse-head-kv-zero";
        return false;
    }
    ex.v_trans = v_trans_last;
    ex.layers = std::move(collected);
    tail_bytes = blob.size() - r.off;
    (void)pos_min; (void)pos_max;
    return true;
}

bool write_extract_file(const std::string & path, const KvExtract & ex, std::string & sha_out) {
    std::vector<uint8_t> out;
    out.insert(out.end(), kKvExMagic, kKvExMagic + 8);
    put_u32(out, kKvExVersion);
    put_u32(out, ex.n_slots);
    put_u32(out, ex.n_cells);
    put_u32(out, ex.n_head_kv);
    put_u32(out, ex.head_dim);
    put_u32(out, ex.v_trans);
    put_u32(out, 0u);
    for (const KvLayerData & L : ex.layers) {
        put_u32(out, L.attn_slot);
        put_u32(out, L.rows);
        put_u32(out, L.cols);
        for (float f : L.K) put_f32(out, f);
        for (float f : L.V) put_f32(out, f);
    }
    sha_out = sha256_buf(out.data(), out.size());
    return write_whole_file(path, out.data(), out.size());
}

struct CapArgs {
    std::string model = "/home/mike/.lmstudio/models/lmstudio-community/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
    std::string out_dir = "/tmp/opencode/r214/capture";
    int n_ctx = 512;
    int n_decode = 4;
    int threads = 2;
};

bool parse_cap_args(int argc, char ** argv, CapArgs & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char * n) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", n); return nullptr; }
            return argv[++i];
        };
        if (k == "--model") { const char * v = need("--model"); if (!v) return false; a.model = v; }
        else if (k == "--out-dir" || k == "--out") { const char * v = need(k.c_str()); if (!v) return false; a.out_dir = v; }
        else if (k == "--n-ctx" || k == "--context" || k == "--ctx") { const char * v = need(k.c_str()); if (!v) return false; a.n_ctx = std::atoi(v); }
        else if (k == "--n-decode" || k == "--decode") { const char * v = need(k.c_str()); if (!v) return false; a.n_decode = std::atoi(v); }
        else if (k == "--threads") { const char * v = need("--threads"); if (!v) return false; a.threads = std::atoi(v); }
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); return false; }
    }
    return a.n_ctx > 0 && a.n_decode >= 0 && a.threads > 0;
}

int run_capture(int argc, char ** argv) {
    CapArgs args;
    if (!parse_cap_args(argc, argv, args)) return 3;

    // Fixed generic, non-sensitive deterministic prompt. Never stored raw.
    const std::string prompt =
        "The quick brown fox jumps over the lazy dog while counting warm stones by the river.";

    CaptureMeta meta;
    meta.model_path = args.model;
    meta.model_basename = base_name(args.model);
    meta.prompt_sha256 = sha256_str(prompt);
    meta.n_ctx_req = static_cast<uint32_t>(args.n_ctx);
    meta.n_threads = static_cast<uint32_t>(args.threads);

    {
        std::ifstream probe(args.model, std::ios::binary);
        if (!probe) {
            meta.status = "NODATA:model-unavailable:missing-file";
            write_meta(args.out_dir, meta);
            std::fprintf(stderr, "kv_capture: %s\n", meta.status.c_str());
            return 2;
        }
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = true;
    mp.use_mlock = false;
    llama_model * model = llama_model_load_from_file(args.model.c_str(), mp);
    if (!model) {
        meta.status = "NODATA:model-load-failed";
        write_meta(args.out_dir, meta);
        llama_backend_free();
        return 2;
    }

    meta.model_name = model_meta_str(model, "general.name");
    meta.model_arch = model_meta_str(model, "general.architecture");
    meta.model_n_layer = static_cast<uint32_t>(llama_model_n_layer(model));
    meta.model_n_embd = static_cast<uint32_t>(llama_model_n_embd(model));
    meta.model_n_head = static_cast<uint32_t>(llama_model_n_head(model));
    meta.model_n_head_kv = static_cast<uint32_t>(llama_model_n_head_kv(model));
    meta.model_n_vocab = static_cast<uint32_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    meta.rope_type = static_cast<int32_t>(llama_model_rope_type(model));
    meta.n_pos_per_embd = (meta.rope_type == LLAMA_ROPE_TYPE_MROPE ||
                           meta.rope_type == LLAMA_ROPE_TYPE_IMROPE) ? 4u : 1u;
    // Prefer the model's declared attention key length when present (handles
    // hybrid/heterogeneous layers where n_embd/n_head is not the head dim).
    if (!meta.model_arch.empty()) {
        const std::string kl_key = meta.model_arch + ".attention.key_length";
        const std::string kl_val = model_meta_str(model, kl_key.c_str());
        if (!kl_val.empty()) {
            const long long v = std::atoll(kl_val.c_str());
            if (v > 0 && v <= 65536) meta.head_dim_hint = static_cast<uint32_t>(v);
        }
    }
    if (meta.head_dim_hint == 0 && meta.model_n_head > 0 && meta.model_n_embd % meta.model_n_head == 0) {
        meta.head_dim_hint = meta.model_n_embd / meta.model_n_head;
    }
    meta.abi_version = cyber_llama_ext_abi_version();
    meta.model_size_bytes = 0;
    meta.model_file_sha256 = sha256_file_stream(args.model, meta.model_size_bytes);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(args.n_ctx);
    cp.n_batch = std::min<uint32_t>(128u, static_cast<uint32_t>(args.n_ctx));
    cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = args.threads;
    cp.n_threads_batch = args.threads;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.kv_unified = false;
    cp.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        meta.status = "NODATA:context-init-failed";
        llama_model_free(model);
        llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }

    meta.n_ctx_actual = llama_n_ctx(ctx);
    meta.n_batch = llama_n_batch(ctx);
    meta.n_ubatch = llama_n_ubatch(ctx);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(static_cast<size_t>(args.n_ctx) + 64u);
    int32_t nt = llama_tokenize(vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
                                tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (nt < 0) {
        meta.status = "NODATA:tokenize-failed";
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }
    tokens.resize(static_cast<size_t>(nt));
    meta.prompt_token_count = static_cast<uint32_t>(nt);
    if (nt == 0 || nt > static_cast<int32_t>(cp.n_batch)) {
        meta.status = "NODATA:prompt-token-count-invalid";
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }

    auto make_batch = [&](std::vector<llama_token> & toks, std::vector<llama_pos> & pos,
                          std::vector<int32_t> & nseq, std::vector<llama_seq_id *> & seqp) -> llama_batch {
        llama_batch b = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
        b.n_tokens = static_cast<int32_t>(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            b.token[i] = toks[i];
            b.pos[i] = pos[i];
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
        }
        (void)nseq; (void)seqp;
        return b;
    };

    std::vector<llama_pos> ppos(static_cast<size_t>(nt));
    for (size_t i = 0; i < ppos.size(); ++i) ppos[i] = static_cast<llama_pos>(i);
    std::vector<int32_t> dummy_nseq;
    std::vector<llama_seq_id *> dummy_seqp;
    llama_batch pbatch = make_batch(tokens, ppos, dummy_nseq, dummy_seqp);
    const int32_t rc_pf = llama_decode(ctx, pbatch);
    llama_batch_free(pbatch);
    if (rc_pf != 0) {
        meta.status = "NODATA:prompt-decode-failed:rc=" + std::to_string(rc_pf);
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }

    std::vector<llama_token> generated;
    llama_pos n_past = static_cast<llama_pos>(nt);
    for (int step = 0; step < args.n_decode; ++step) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            meta.status = "NODATA:logits-null";
            llama_free(ctx); llama_model_free(model); llama_backend_free();
            write_meta(args.out_dir, meta);
            return 2;
        }
        llama_token best = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        bool any_finite = false;
        for (int32_t v = 0; v < static_cast<int32_t>(meta.model_n_vocab); ++v) {
            const float val = logits[v];
            if (!std::isfinite(val)) continue;
            any_finite = true;
            if (val > best_v) { best_v = val; best = v; }
        }
        if (!any_finite) {
            meta.status = "NODATA:nonfinite-logits";
            llama_free(ctx); llama_model_free(model); llama_backend_free();
            write_meta(args.out_dir, meta);
            return 2;
        }
        generated.push_back(best);
        std::vector<llama_token> one{best};
        std::vector<llama_pos> opos{n_past};
        llama_batch ob = make_batch(one, opos, dummy_nseq, dummy_seqp);
        const int32_t rc = llama_decode(ctx, ob);
        llama_batch_free(ob);
        if (rc != 0) {
            meta.status = "NODATA:decode-step-failed:rc=" + std::to_string(rc);
            llama_free(ctx); llama_model_free(model); llama_backend_free();
            write_meta(args.out_dir, meta);
            return 2;
        }
        ++n_past;
    }
    meta.generated_token_count = static_cast<uint32_t>(generated.size());
    if (!generated.empty()) {
        meta.generated_tokens_sha256 = sha256_buf(generated.data(), generated.size() * sizeof(llama_token));
    }

    llama_memory_t mem = llama_get_memory(ctx);
    meta.memory_present = (mem != nullptr);
    if (mem) {
        meta.memory_can_shift = llama_memory_can_shift(mem);
        meta.seq_pos_min = llama_memory_seq_pos_min(mem, 0);
        meta.seq_pos_max = llama_memory_seq_pos_max(mem, 0);
    }

    const size_t seq_size = llama_state_seq_get_size(ctx, 0);
    if (seq_size == 0) {
        meta.status = "NODATA:state-seq-size-zero";
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }
    std::vector<uint8_t> blob(seq_size);
    const size_t got = llama_state_seq_get_data(ctx, blob.data(), blob.size(), 0);
    if (got == 0 || got > blob.size()) {
        meta.status = "NODATA:state-seq-get-data-failed";
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }
    blob.resize(got);
    meta.state_blob_bytes = static_cast<uint64_t>(blob.size());
    meta.state_blob_sha256 = sha256_buf(blob.data(), blob.size());
    if (!write_whole_file(args.out_dir + "/state_seq0.bin", blob.data(), blob.size())) {
        meta.status = "NODATA:state-blob-write-failed";
        llama_free(ctx); llama_model_free(model); llama_backend_free();
        write_meta(args.out_dir, meta);
        return 2;
    }

    KvExtract ex;
    uint64_t tail = 0;
    std::string parse_reason;
    const uint32_t head_dim_hint = meta.head_dim_hint;
    if (parse_state_blob(blob, meta.model_n_head_kv, head_dim_hint, meta.model_n_head,
                         meta.n_pos_per_embd > 1, ex, tail, parse_reason)) {
        meta.parse_status = "OBSERVED";
        meta.model_n_head_kv = ex.n_head_kv;
        meta.n_cells = ex.n_cells;
        meta.extract_n_attn_slots = ex.n_slots;
        meta.extract_n_cells = ex.n_cells;
        meta.extract_n_head_kv = ex.n_head_kv;
        meta.extract_head_dim = ex.head_dim;
        meta.v_trans = ex.v_trans;
        meta.recurrent_tail_bytes = tail;
        uint64_t k_bytes = 0, v_bytes = 0;
        for (const KvLayerData & L : ex.layers) {
            k_bytes += uint64_t(L.K.size()) * 4u;
            v_bytes += uint64_t(L.V.size()) * 4u;
        }
        meta.extract_k_bytes = k_bytes;
        meta.extract_v_bytes = v_bytes;
        std::string ex_sha;
        if (write_extract_file(args.out_dir + "/kv_extract.bin", ex, ex_sha)) {
            meta.extract_sha256 = ex_sha;
            std::ifstream ef(args.out_dir + "/kv_extract.bin", std::ios::binary | std::ios::ate);
            meta.extract_file_bytes = ef ? static_cast<uint64_t>(ef.tellg()) : 0;
            meta.status = "OBSERVED";
        } else {
            meta.parse_status = "NODATA:extract-write-failed";
            meta.status = "NODATA:extract-write-failed";
        }
    } else {
        meta.parse_status = parse_reason;
        meta.status = "NODATA:capture-saved-but-kv-parse-failed";
        meta.recurrent_tail_bytes = tail;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (meta.status == "OBSERVED") {
        // Ensure stale status does not leak.
        write_meta(args.out_dir, meta);
        std::fprintf(stderr, "kv_capture: OBSERVED blob=%llu bytes sha256=%s extract=%llu bytes\n",
                     static_cast<unsigned long long>(meta.state_blob_bytes),
                     meta.state_blob_sha256.c_str(),
                     static_cast<unsigned long long>(meta.extract_file_bytes));
        return 0;
    }
    write_meta(args.out_dir, meta);
    std::fprintf(stderr, "kv_capture: %s parse=%s\n", meta.status.c_str(), meta.parse_status.c_str());
    return 2;
}

} // namespace

int main(int argc, char ** argv) {
    return run_capture(argc, argv);
}

#else // R214_BENCH

#include "cyber_llama/kv_capture_adapter.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_entropy_codec.hpp"
#include "cyber_llama/kv_head_sharing.hpp"
#include "cyber_llama/kv_quality_eval.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"

namespace {

// -----------------------------------------------------------------------------
// Numeric helpers / metrics
// -----------------------------------------------------------------------------
uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant) return uint16_t(sign | 0x7e00u | (mant >> 13));
        return uint16_t(sign | 0x7c00u);
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u))) hm++;
        return uint16_t(sign | hm);
    }
    uint32_t hexp = static_cast<uint32_t>(e) << 10;
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) {
            hm = 0;
            hexp += 0x400u;
            if (hexp >= 0x7c00u) return uint16_t(sign | 0x7c00u);
        }
    }
    return uint16_t(sign | hexp | hm);
}

struct Metrics {
    bool defined = false;
    double se = 0.0;
    double sr = 0.0;
    double rel_frobenius = 0.0;
    double mae = 0.0;
    double cosine = 0.0;
    double max_abs = 0.0;
};

Metrics compute_metrics(const std::vector<float> & ref, const std::vector<float> & rec) {
    Metrics m;
    if (ref.size() != rec.size() || ref.empty()) return m;
    double se = 0.0, sr = 0.0, sabs = 0.0, dot = 0.0, nr = 0.0, na = 0.0, mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i], a = rec[i];
        if (!std::isfinite(r) || !std::isfinite(a)) return m;
        const double d = r - a;
        const double ad = std::fabs(d);
        se += d * d; sr += r * r; sabs += ad;
        dot += r * a; nr += r * r; na += a * a;
        if (ad > mx) mx = ad;
    }
    m.defined = true;
    m.se = se; m.sr = sr;
    m.rel_frobenius = std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
    m.mae = sabs / static_cast<double>(ref.size());
    m.cosine = (nr > 0.0 && na > 0.0) ? dot / (std::sqrt(nr) * std::sqrt(na)) : (se == 0.0 ? 1.0 : 0.0);
    m.max_abs = mx;
    return m;
}

std::vector<float> quantize_per_block(const std::vector<float> & ref, uint32_t block_size,
                                      int qmax, int bits, std::vector<float> & scales) {
    const size_t n = ref.size();
    const size_t nb = (n + block_size - 1) / block_size;
    scales.assign(nb, 0.0f);
    std::vector<float> rec(n, 0.0f);
    (void)bits;
    for (size_t b = 0; b < nb; ++b) {
        const size_t lo = b * block_size;
        const size_t hi = std::min(n, lo + block_size);
        double mx = 0.0;
        for (size_t i = lo; i < hi; ++i) mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
        const double scale = mx > 0.0 ? mx / static_cast<double>(qmax) : 0.0;
        scales[b] = static_cast<float>(scale);
        for (size_t i = lo; i < hi; ++i) {
            if (scale <= 0.0) { rec[i] = 0.0f; continue; }
            long q = std::lround(static_cast<double>(ref[i]) / scale);
            if (q > qmax) q = qmax;
            if (q < -qmax) q = -qmax;
            rec[i] = static_cast<float>(static_cast<double>(q) * scale);
        }
    }
    return rec;
}

// -----------------------------------------------------------------------------
// Codec runners
// -----------------------------------------------------------------------------
struct FlatSpec {
    std::string id;
    std::string family;
    std::string kind;
    std::string config;
};

std::vector<FlatSpec> flat_specs() {
    return {
        {"control_none_f32",   "control", "lossless", "raw_f32=4B/elem"},
        {"control_fp16",       "control", "fp16", "IEEE binary16 roundtrip, 2B/elem"},
        {"control_naive_int8", "control", "naive_int8", "per-32-block symmetric scale f32 + int8 codes, 32B+4B/32"},
        {"control_naive_int4", "control", "naive_int4", "per-32-block symmetric scale f32 + packed int4 codes, 16B+4B/32"},
        {"kvql_8b_rot_sym",    "kv_quant_ladder", "KVQL", "block_size=32 bits=8 symmetric rotate=true"},
        {"kvql_4b_rot_sym",    "kv_quant_ladder", "KVQL", "block_size=32 bits=4 symmetric rotate=true"},
        {"kvql_4b_norot_sym",  "kv_quant_ladder", "KVQL", "block_size=32 bits=4 symmetric rotate=false"},
        {"kvql_2b_rot_sym",    "kv_quant_ladder", "KVQL", "block_size=32 bits=2 symmetric rotate=true"},
        {"kvec_8b_ef",         "kv_error_compensation", "KVEC", "block_size=32 bits=8 gain=1 decay=1 auto_fallback=true"},
        {"kvec_4b_ef",         "kv_error_compensation", "KVEC", "block_size=32 bits=4 gain=1 decay=1 auto_fallback=true"},
        {"kven_int8_q32_auto", "kv_entropy_codec", "KVEN", "per-32 int8 quant(scale f32) + Auto entropy int8; encoded=wire+4B/block scales"},
        {"kven_int4_q32_auto", "kv_entropy_codec", "KVEN", "per-32 int4[-7,7] quant(scale f32) + Auto entropy int4; encoded=wire+4B/block scales"},
        {"kvqe_none",          "kv_quality_eval", "kvqe_none", "lossless raw f32"},
        {"kvqe_fp16",          "kv_quality_eval", "kvqe_fp16", "binary16 roundtrip"},
        {"kvqe_naive_int8",    "kv_quality_eval", "kvqe_naive8", "global symmetric scale + int8"},
        {"kvqe_naive_int4",    "kv_quality_eval", "kvqe_naive4", "global symmetric scale + packed int4"},
        {"kvqe_rotate_int8",   "kv_quality_eval", "kvqe_rot8", "per-row FWHT + symmetric int8"},
        {"kvqe_rotate_int4",   "kv_quality_eval", "kvqe_rot4", "per-row FWHT + symmetric packed int4"},
    };
}

struct FlatResult {
    std::string status = "NODATA:not-run";
    uint64_t encoded_bytes = 0;
    std::vector<float> rec;
    std::map<std::string, std::string> extra; // preformatted JSON values
};

FlatResult run_flat_codec(const FlatSpec & spec, const std::vector<float> & ref) {
    using namespace cyber_llama;
    FlatResult r;
    const size_t n = ref.size();
    if (n == 0) { r.status = "NODATA:empty-input"; return r; }

    if (spec.id == "control_none_f32") {
        r.status = "OK"; r.encoded_bytes = n * 4ull; r.rec = ref; return r;
    }
    if (spec.id == "control_fp16") {
        r.rec.resize(n);
        for (size_t i = 0; i < n; ++i) r.rec[i] = half_bits_to_float(f32_to_f16_bits(ref[i]));
        r.status = "OK"; r.encoded_bytes = n * 2ull; return r;
    }
    if (spec.id == "control_naive_int8" || spec.id == "control_naive_int4") {
        const bool b8 = spec.id == "control_naive_int8";
        std::vector<float> scales;
        r.rec = quantize_per_block(ref, 32u, b8 ? 127 : 7, b8 ? 8 : 4, scales);
        const uint64_t nblocks = (n + 31u) / 32u;
        r.encoded_bytes = (b8 ? n : (n + 1u) / 2u) + nblocks * 4ull;
        r.status = "OK";
        r.extra["blocks"] = std::to_string(nblocks);
        return r;
    }
    if (spec.id.rfind("kvql_", 0) == 0) {
        using namespace kvquant;
        KvQuantConfig cfg;
        cfg.block_size = 32u;
        cfg.mode = KvQuantMode::Symmetric;
        cfg.lossless_raw = false;
        if (spec.id == "kvql_8b_rot_sym") { cfg.bits = 8; cfg.rotate = true; }
        else if (spec.id == "kvql_4b_rot_sym") { cfg.bits = 4; cfg.rotate = true; }
        else if (spec.id == "kvql_4b_norot_sym") { cfg.bits = 4; cfg.rotate = false; }
        else { cfg.bits = 2; cfg.rotate = true; }
        std::vector<uint8_t> wire;
        KvQuantStats st;
        const KvQuantStatus es = kv_quant_encode(ref.data(), n, cfg, wire, &st);
        if (es != KvQuantStatus::Ok) { r.status = kv_quant_status_reason(es); return r; }
        std::vector<float> rec;
        KvQuantStatus ds = kv_quant_decode(wire.data(), wire.size(), rec, nullptr);
        if (ds != KvQuantStatus::Ok) { r.status = kv_quant_status_reason(ds); return r; }
        if (rec.size() != n) { r.status = "RED:decode-size-mismatch"; return r; }
        r.rec = std::move(rec);
        r.encoded_bytes = wire.size();
        r.status = "OK";
        r.extra["wire_bytes"] = std::to_string(wire.size());
        r.extra["stats_rel_frobenius"] = jnum(st.rel_frobenius_error);
        r.extra["bits_used"] = std::to_string(st.bits_used);
        r.extra["rotated"] = st.rotated ? "true" : "false";
        return r;
    }
    if (spec.id.rfind("kvec_", 0) == 0) {
        using namespace kvec;
        KvEcConfig cfg;
        cfg.block_size = 32u;
        cfg.bits = spec.id == "kvec_8b_ef" ? 8 : 4;
        cfg.gain = 1.0f; cfg.decay = 1.0f; cfg.dither = false;
        cfg.lossless_raw = false; cfg.auto_fallback = true; cfg.integer_fast_path = true;
        std::vector<uint8_t> wire;
        KvEcStats st;
        const KvEcStatus es = kv_ec_encode(ref.data(), n, cfg, wire, &st);
        if (es != KvEcStatus::Ok) { r.status = kv_ec_status_reason(es); return r; }
        std::vector<float> rec;
        KvEcStatus ds = kv_ec_decode(wire.data(), wire.size(), rec, nullptr);
        if (ds != KvEcStatus::Ok) { r.status = kv_ec_status_reason(ds); return r; }
        if (rec.size() != n) { r.status = "RED:decode-size-mismatch"; return r; }
        r.rec = std::move(rec);
        r.encoded_bytes = wire.size();
        r.status = "OK";
        r.extra["wire_bytes"] = std::to_string(wire.size());
        r.extra["stats_rel_frobenius"] = jnum(st.rel_frobenius_error);
        r.extra["ef_blocks"] = std::to_string(st.ef_blocks);
        r.extra["direct_blocks"] = std::to_string(st.direct_blocks);
        r.extra["naive_rel_frobenius_equal_bits"] = jnum(st.naive_rel_frobenius_error);
        r.extra["residual_bound_satisfied"] = st.residual_bound_satisfied ? "true" : "false";
        return r;
    }
    if (spec.id.rfind("kven_", 0) == 0) {
        using namespace kventropy;
        const bool int8 = spec.id == "kven_int8_q32_auto";
        const int qmax = int8 ? 127 : 7;
        const uint32_t bs = 32u;
        const size_t nb = (n + bs - 1) / bs;
        std::vector<float> scales(nb, 0.0f);
        std::vector<int8_t> q(n, 0);
        for (size_t b = 0; b < nb; ++b) {
            const size_t lo = b * bs, hi = std::min(n, lo + bs);
            double mx = 0.0;
            for (size_t i = lo; i < hi; ++i) mx = std::max(mx, std::fabs(static_cast<double>(ref[i])));
            const double scale = mx > 0.0 ? mx / qmax : 0.0;
            scales[b] = static_cast<float>(scale);
            for (size_t i = lo; i < hi; ++i) {
                if (scale <= 0.0) { q[i] = 0; continue; }
                long v = std::lround(static_cast<double>(ref[i]) / scale);
                if (v > qmax) v = qmax;
                if (v < -qmax) v = -qmax;
                q[i] = static_cast<int8_t>(v);
            }
        }
        KvEntropyConfig ec;
        ec.block_size = 256u;
        ec.row_width = 0u;
        ec.mode = KvEntropyMode::Auto;
        std::vector<uint8_t> wire;
        KvEntropyStats st;
        const KvEntropyStatus es = int8
            ? kv_entropy_encode_int8(q.data(), n, ec, wire, &st)
            : kv_entropy_encode_int4(q.data(), n, ec, wire, &st);
        if (es != KvEntropyStatus::Ok) { r.status = kv_entropy_status_reason(es); return r; }
        std::vector<int8_t> dec;
        KvEntropyStatus ds = int8
            ? kv_entropy_decode_int8(wire.data(), wire.size(), dec, nullptr)
            : kv_entropy_decode_int4(wire.data(), wire.size(), dec, nullptr);
        if (ds != KvEntropyStatus::Ok) { r.status = kv_entropy_status_reason(ds); return r; }
        if (dec.size() != n) { r.status = "RED:decode-size-mismatch"; return r; }
        r.rec.resize(n);
        for (size_t i = 0; i < n; ++i) {
            r.rec[i] = static_cast<float>(static_cast<double>(scales[i / bs]) * static_cast<double>(dec[i]));
        }
        r.encoded_bytes = wire.size() + nb * 4ull;
        r.status = "OK";
        r.extra["entropy_wire_bytes"] = std::to_string(wire.size());
        r.extra["scale_side_bytes"] = std::to_string(nb * 4ull);
        r.extra["entropy_payload_bytes"] = std::to_string(st.payload_bytes);
        r.extra["entropy_values"] = std::to_string(st.values);
        r.extra["entropy_mode_counts"] = "[" + std::to_string(st.mode_counts[0]) + "," +
            std::to_string(st.mode_counts[1]) + "," + std::to_string(st.mode_counts[2]) + "," +
            std::to_string(st.mode_counts[3]) + "]";
        return r;
    }
    if (spec.id.rfind("kvqe_", 0) == 0) {
        using namespace kvqe;
        KvTensor t;
        t.heads = 1; t.tokens = 1; t.dim = static_cast<uint32_t>(n);
        t.data = ref;
        CodecResult cr;
        if (spec.id == "kvqe_none") cr = codec_none(t);
        else if (spec.id == "kvqe_fp16") cr = codec_fp16(t);
        else if (spec.id == "kvqe_naive_int8") cr = codec_naive_quant(t, 8);
        else if (spec.id == "kvqe_naive_int4") cr = codec_naive_quant(t, 4);
        else if (spec.id == "kvqe_rotate_int8") cr = codec_rotate_quant(t, 8);
        else cr = codec_rotate_quant(t, 4);
        r.status = cr.status.ok() ? "OK" : cr.status.token();
        if (!cr.status.ok()) return r;
        r.encoded_bytes = cr.encoded_bytes;
        r.rec = std::move(cr.reconstruction.data);
        if (r.rec.size() != n) { r.status = "RED:decode-size-mismatch"; return r; }
        return r;
    }
    r.status = "NODATA:unknown-codec";
    return r;
}

// 3D kvqe codecs on a [heads][tokens][dim] tensor.
FlatResult run_kvqe_3d(const std::string & id, const cyber_llama::kvqe::KvTensor & keys) {
    using namespace cyber_llama::kvqe;
    FlatResult r;
    CodecResult cr;
    if (id == "kvqe3d_fp16") cr = codec_fp16(keys);
    else if (id == "kvqe3d_naive_int8") cr = codec_naive_quant(keys, 8);
    else if (id == "kvqe3d_naive_int4") cr = codec_naive_quant(keys, 4);
    else if (id == "kvqe3d_rotate_int8") cr = codec_rotate_quant(keys, 8);
    else if (id == "kvqe3d_rotate_int4") cr = codec_rotate_quant(keys, 4);
    else if (id == "kvqe3d_mps_rank2") cr = codec_mps_truncation(keys, 2);
    else if (id == "kvqe3d_mps_rank4") cr = codec_mps_truncation(keys, 4);
    else { r.status = "NODATA:unknown-codec"; return r; }
    r.status = cr.status.ok() ? "OK" : cr.status.token();
    if (!cr.status.ok()) return r;
    if (cr.reconstruction.data.size() != keys.data.size()) {
        r.status = "RED:decode-size-mismatch"; return r;
    }
    r.encoded_bytes = cr.encoded_bytes;
    r.rec = std::move(cr.reconstruction.data);
    return r;
}

struct ShareSpec {
    std::string id;
    std::string family;
    std::string config;
    uint32_t rank = 4;
    uint32_t max_rank = 0;
    double cluster_thresh = 0.55;
    double max_cluster_err = 0.10;
    double max_head_err = 0.20;
    uint32_t num_clusters = 0;
    bool independent = false;
};

std::vector<ShareSpec> share_specs() {
    return {
        {"kvshare_r2_b020",       "kv_head_sharing", "rank=2 max_rank=0 threshold=0.55 cluster_budget=0.10 head_budget=0.20 lossless_fallback=true", 2, 0, 0.55, 0.10, 0.20, 0, false},
        {"kvshare_r4_b020",       "kv_head_sharing", "rank=4 max_rank=0 threshold=0.55 cluster_budget=0.10 head_budget=0.20 lossless_fallback=true", 4, 0, 0.55, 0.10, 0.20, 0, false},
        {"kvshare_r4_mr8_b020",   "kv_head_sharing", "rank=4 max_rank=8 threshold=0.55 cluster_budget=0.10 head_budget=0.20 lossless_fallback=true", 4, 8, 0.55, 0.10, 0.20, 0, false},
        {"kvshare_indep_r4_b020", "kv_head_sharing", "independent rank=4 head_budget=0.20 lossless_fallback=true", 4, 0, 0.55, 0.10, 0.20, 0, true},
        {"kvshare_r4_b100",       "kv_head_sharing", "rank=4 max_rank=0 threshold=0.55 cluster_budget=0.99 head_budget=0.99 lossless_fallback=true", 4, 0, 0.55, 0.99, 0.99, 0, false},
        {"kvshare_r8_b100",       "kv_head_sharing", "rank=8 max_rank=0 threshold=0.55 cluster_budget=0.99 head_budget=0.99 lossless_fallback=true", 8, 0, 0.55, 0.99, 0.99, 0, false},
        {"kvshare_r4_mr8_b060",   "kv_head_sharing", "rank=4 max_rank=8 threshold=0.55 cluster_budget=0.60 head_budget=0.60 lossless_fallback=true", 4, 8, 0.55, 0.60, 0.60, 0, false},
        {"kvshare_r4_c1_b100",    "kv_head_sharing", "rank=4 max_rank=0 num_clusters=1 threshold=0.55 cluster_budget=0.99 head_budget=0.99 lossless_fallback=true", 4, 0, 0.55, 0.99, 0.99, 1, false},
        {"kvshare_indep_r4_b100", "kv_head_sharing", "independent rank=4 head_budget=0.99 lossless_fallback=true", 4, 0, 0.55, 0.99, 0.99, 0, true},
    };
}

struct ShareLayout {
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t cols = 0;
};

std::vector<float> flatten_to_head_blocks(const std::vector<float> & mat, const ShareLayout & L) {
    std::vector<float> blocks(size_t(L.heads) * L.tokens * L.dim);
    for (uint32_t t = 0; t < L.tokens; ++t) {
        for (uint32_t h = 0; h < L.heads; ++h) {
            for (uint32_t d = 0; d < L.dim; ++d) {
                blocks[(size_t(h) * L.tokens + t) * L.dim + d] =
                    mat[size_t(t) * L.cols + size_t(h) * L.dim + d];
            }
        }
    }
    return blocks;
}

std::vector<float> unflatten_head_blocks(const std::vector<float> & blocks, const ShareLayout & L) {
    std::vector<float> mat(size_t(L.tokens) * L.cols, 0.0f);
    for (uint32_t t = 0; t < L.tokens; ++t) {
        for (uint32_t h = 0; h < L.heads; ++h) {
            for (uint32_t d = 0; d < L.dim; ++d) {
                mat[size_t(t) * L.cols + size_t(h) * L.dim + d] =
                    blocks[(size_t(h) * L.tokens + t) * L.dim + d];
            }
        }
    }
    return mat;
}

FlatResult run_share_codec(const ShareSpec & spec, const std::vector<float> & mat, const ShareLayout & L) {
    using namespace cyber_llama::kvshare;
    FlatResult r;
    std::vector<float> blocks = flatten_to_head_blocks(mat, L);
    KvHeadSharingConfig cfg;
    cfg.rank = spec.rank;
    cfg.max_rank = spec.max_rank;
    cfg.num_clusters = 0;
    cfg.cluster_similarity_threshold = spec.cluster_thresh;
    cfg.max_cluster_rel_error = spec.max_cluster_err;
    cfg.max_head_rel_error = spec.max_head_err;
    cfg.num_clusters = spec.num_clusters;
    cfg.lossless_fallback = true;
    std::vector<uint8_t> wire;
    KvShareStats st;
    int32_t rc = 0;
    if (spec.independent) {
        rc = kv_share_compress_independent(blocks.data(), L.heads, L.tokens, L.dim, cfg, spec.rank, wire, &st);
    } else {
        rc = kv_share_compress(blocks.data(), L.heads, L.tokens, L.dim, cfg, wire, &st);
    }
    if (rc != 0) {
        r.status = kv_share_status_reason(static_cast<KvShareStatus>(rc));
        return r;
    }
    std::vector<float> out_blocks;
    uint32_t H = 0, T = 0, D = 0;
    rc = kv_share_decompress(wire.data(), wire.size(), out_blocks, &H, &T, &D, nullptr);
    if (rc != 0) {
        r.status = kv_share_status_reason(static_cast<KvShareStatus>(rc));
        return r;
    }
    if (H != L.heads || T != L.tokens || D != L.dim || out_blocks.size() != blocks.size()) {
        r.status = "RED:decode-shape-mismatch";
        return r;
    }
    r.rec = unflatten_head_blocks(out_blocks, L);
    r.encoded_bytes = wire.size();
    r.status = "OK";
    r.extra["wire_bytes"] = std::to_string(wire.size());
    r.extra["clusters"] = std::to_string(st.num_clusters);
    r.extra["shared_heads"] = std::to_string(st.shared_heads);
    r.extra["shared_clusters"] = std::to_string(st.shared_clusters);
    r.extra["independent_fallback_heads"] = std::to_string(st.independent_fallback_heads);
    r.extra["raw_fallback_heads"] = std::to_string(st.raw_fallback_heads);
    r.extra["budget_ok"] = st.budget_ok ? "true" : "false";
    r.extra["stats_rel_frobenius"] = jnum(st.rel_frobenius_error);
    r.extra["stats_attention_logit_proxy_error"] = jnum(st.attention_logit_proxy_error);
    return r;
}

// -----------------------------------------------------------------------------
// Attention / value proxies
// -----------------------------------------------------------------------------
struct AttnProxy {
    bool defined = false;
    double logit_mae = 0.0;
    double logit_max_abs = 0.0;
    double logit_rel_frobenius = 0.0;
    double softmax_kl = 0.0;
    double softmax_js = 0.0;
    double topk_overlap = 0.0;
    double topk_retention = 0.0;
    std::string status = "NODATA:not-run";
};

AttnProxy compute_k_attention_proxy(const std::vector<float> & kref_flat,
                                    const std::vector<float> & krec_flat,
                                    const ShareLayout & L, uint32_t top_k) {
    using namespace cyber_llama::kvqe;
    AttnProxy p;
    KvTensor kref, krec, q;
    kref.heads = krec.heads = q.heads = L.heads;
    kref.tokens = krec.tokens = L.tokens;
    kref.dim = krec.dim = q.dim = L.dim;
    q.tokens = 1;
    kref.data = kref_flat;
    krec.data = krec_flat;
    q.data.resize(size_t(L.heads) * L.dim);
    const uint32_t qt = L.tokens - 1;
    for (uint32_t h = 0; h < L.heads; ++h) {
        for (uint32_t d = 0; d < L.dim; ++d) {
            q.data[size_t(h) * L.dim + d] = kref_flat[size_t(qt) * L.cols + size_t(h) * L.dim + d];
        }
    }
    AttentionQuality aq;
    const Status st = compute_attention_quality(q, kref, krec, top_k, aq);
    p.status = st.token();
    if (!st.ok() || !aq.defined) return p;
    p.defined = true;
    p.logit_mae = aq.logit_mae;
    p.logit_max_abs = aq.logit_max_abs;
    p.logit_rel_frobenius = aq.logit_rel_frobenius;
    p.softmax_kl = aq.softmax_kl;
    p.softmax_js = aq.softmax_js;
    p.topk_overlap = aq.topk_overlap;
    p.topk_retention = aq.topk_retention;
    return p;
}

struct ValueProxy {
    bool defined = false;
    double rel_frobenius = 0.0;
    double cosine = 0.0;
    std::string status = "NODATA:not-run";
};

ValueProxy compute_v_value_proxy(const std::vector<float> & kref_flat,
                                 const std::vector<float> & vref_flat,
                                 const std::vector<float> & vrec_flat,
                                 const ShareLayout & L) {
    ValueProxy p;
    if (kref_flat.size() != vref_flat.size() || vref_flat.size() != vrec_flat.size() || L.tokens == 0) {
        p.status = "RED:shape-mismatch"; return p;
    }
    double se = 0.0, sr = 0.0, dot = 0.0, nr = 0.0, na = 0.0;
    std::vector<double> logits(L.tokens), w(L.tokens), oref(L.dim), orec(L.dim);
    const uint32_t qt = L.tokens - 1;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(L.dim));
    for (uint32_t h = 0; h < L.heads; ++h) {
        const double * q = nullptr;
        std::vector<double> qv(L.dim);
        for (uint32_t d = 0; d < L.dim; ++d) {
            qv[d] = kref_flat[size_t(qt) * L.cols + size_t(h) * L.dim + d];
        }
        q = qv.data();
        double maxl = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0; t < L.tokens; ++t) {
            double s = 0.0;
            for (uint32_t d = 0; d < L.dim; ++d) {
                s += q[d] * static_cast<double>(kref_flat[size_t(t) * L.cols + size_t(h) * L.dim + d]);
            }
            logits[t] = s * inv_sqrt_d;
            if (logits[t] > maxl) maxl = logits[t];
        }
        double z = 0.0;
        for (uint32_t t = 0; t < L.tokens; ++t) { w[t] = std::exp(logits[t] - maxl); z += w[t]; }
        if (!(z > 0.0) || !std::isfinite(z)) { p.status = "RED:softmax-failed"; return p; }
        for (uint32_t t = 0; t < L.tokens; ++t) w[t] /= z;
        std::fill(oref.begin(), oref.end(), 0.0);
        std::fill(orec.begin(), orec.end(), 0.0);
        for (uint32_t t = 0; t < L.tokens; ++t) {
            for (uint32_t d = 0; d < L.dim; ++d) {
                const size_t idx = size_t(t) * L.cols + size_t(h) * L.dim + d;
                oref[d] += w[t] * static_cast<double>(vref_flat[idx]);
                orec[d] += w[t] * static_cast<double>(vrec_flat[idx]);
            }
        }
        for (uint32_t d = 0; d < L.dim; ++d) {
            const double r = oref[d], a = orec[d], diff = r - a;
            se += diff * diff; sr += r * r;
            dot += r * a; nr += r * r; na += a * a;
        }
    }
    p.defined = true;
    p.rel_frobenius = std::sqrt(se) / std::max(std::sqrt(sr), 1e-30);
    p.cosine = (nr > 0.0 && na > 0.0) ? dot / (std::sqrt(nr) * std::sqrt(na)) : 1.0;
    p.status = "OK";
    return p;
}

// -----------------------------------------------------------------------------
// Rows and JSON emission
// -----------------------------------------------------------------------------
struct Row {
    std::string suite;
    std::string block_id;
    std::string codec_id;
    std::string family;
    std::string kind;
    std::string config;
    std::string role;
    uint32_t attn_slot = 0;
    int token_index = -1;
    uint32_t elements = 0;
    uint64_t raw_bytes = 0;
    uint64_t encoded_bytes = 0;
    std::string status = "NODATA:not-run";
    double compression_ratio = 0.0;
    Metrics metrics;
    bool has_attn = false;
    AttnProxy attn;
    bool has_value_proxy = false;
    ValueProxy vp;
    std::map<std::string, std::string> extra;
};

std::string row_json(const Row & r) {
    std::ostringstream o;
    o << "{";
    o << "\"suite\":" << jstr(r.suite)
      << ",\"block_id\":" << jstr(r.block_id)
      << ",\"codec_id\":" << jstr(r.codec_id)
      << ",\"family\":" << jstr(r.family)
      << ",\"kind\":" << jstr(r.kind)
      << ",\"config\":" << jstr(r.config)
      << ",\"role\":" << jstr(r.role)
      << ",\"attn_slot\":" << r.attn_slot
      << ",\"token_index\":" << r.token_index
      << ",\"elements\":" << r.elements
      << ",\"raw_bytes\":" << r.raw_bytes
      << ",\"encoded_bytes\":" << r.encoded_bytes
      << ",\"status\":" << jstr(r.status)
      << ",\"compression_ratio\":" << jnum(r.compression_ratio)
      << ",\"metrics_defined\":" << (r.metrics.defined ? "true" : "false")
      << ",\"rel_frobenius\":" << jnum(r.metrics.rel_frobenius)
      << ",\"mae\":" << jnum(r.metrics.mae)
      << ",\"cosine_similarity\":" << jnum(r.metrics.cosine)
      << ",\"max_abs_error\":" << jnum(r.metrics.max_abs);
    if (r.has_attn) {
        o << ",\"attention_proxy\":{\"defined\":" << (r.attn.defined ? "true" : "false")
          << ",\"status\":" << jstr(r.attn.status)
          << ",\"logit_mae\":" << jnum(r.attn.logit_mae)
          << ",\"logit_max_abs\":" << jnum(r.attn.logit_max_abs)
          << ",\"logit_rel_frobenius\":" << jnum(r.attn.logit_rel_frobenius)
          << ",\"softmax_kl\":" << jnum(r.attn.softmax_kl)
          << ",\"softmax_js\":" << jnum(r.attn.softmax_js)
          << ",\"topk_overlap\":" << jnum(r.attn.topk_overlap)
          << ",\"topk_retention\":" << jnum(r.attn.topk_retention) << "}";
    }
    if (r.has_value_proxy) {
        o << ",\"value_output_proxy\":{\"defined\":" << (r.vp.defined ? "true" : "false")
          << ",\"status\":" << jstr(r.vp.status)
          << ",\"rel_frobenius\":" << jnum(r.vp.rel_frobenius)
          << ",\"cosine_similarity\":" << jnum(r.vp.cosine) << "}";
    }
    if (!r.extra.empty()) {
        o << ",\"extra\":{";
        bool first = true;
        for (const auto & kv : r.extra) {
            if (!first) o << ",";
            first = false;
            o << jstr(kv.first) << ":" << kv.second;
        }
        o << "}";
    }
    o << "}";
    return o.str();
}

struct Agg {
    std::string codec_id;
    std::string family;
    std::string config;
    uint32_t ok_rows = 0;
    uint32_t total_rows = 0;
    uint64_t raw_bytes = 0;
    uint64_t encoded_bytes = 0;
    double se = 0.0;
    double sr = 0.0;
    double sum_mae = 0.0;
    double sum_cos = 0.0;
    double max_rel = 0.0;
    double sum_logit_rel = 0.0;
    double sum_topk = 0.0;
    uint32_t n_attn = 0;
    double sum_value_rel = 0.0;
    uint32_t n_value = 0;
    std::string first_failure;
    bool has_lossless_control_failure = false;
};

std::vector<Agg> aggregate_rows(const std::vector<Row> & rows) {
    std::vector<Agg> out;
    std::map<std::string, size_t> idx;
    for (const Row & r : rows) {
        auto it = idx.find(r.codec_id);
        size_t k = 0;
        if (it == idx.end()) {
            k = out.size();
            idx[r.codec_id] = k;
            Agg a;
            a.codec_id = r.codec_id; a.family = r.family; a.config = r.config;
            out.push_back(a);
        } else {
            k = it->second;
        }
        Agg & a = out[k];
        a.total_rows++;
        if (r.status != "OK" || !r.metrics.defined) {
            if (a.first_failure.empty()) a.first_failure = r.status;
            continue;
        }
        a.ok_rows++;
        a.raw_bytes += r.raw_bytes;
        a.encoded_bytes += r.encoded_bytes;
        a.se += r.metrics.se;
        a.sr += r.metrics.sr;
        a.sum_mae += r.metrics.mae;
        a.sum_cos += r.metrics.cosine;
        if (r.metrics.rel_frobenius > a.max_rel) a.max_rel = r.metrics.rel_frobenius;
        if (r.has_attn && r.attn.defined) {
            a.sum_logit_rel += r.attn.logit_rel_frobenius;
            a.sum_topk += r.attn.topk_overlap;
            a.n_attn++;
        }
        if (r.has_value_proxy && r.vp.defined) {
            a.sum_value_rel += r.vp.rel_frobenius;
            a.n_value++;
        }
    }
    return out;
}

std::string agg_json(const Agg & a) {
    std::ostringstream o;
    const bool any_ok = a.ok_rows > 0;
    const double global_rel = (any_ok && a.sr > 0.0) ? std::sqrt(a.se) / std::sqrt(a.sr) : 0.0;
    const double ratio = (any_ok && a.encoded_bytes > 0) ? double(a.raw_bytes) / double(a.encoded_bytes) : 0.0;
    std::string status = any_ok ? "OBSERVED" : ("NODATA:" + (a.first_failure.empty() ? std::string("no-rows") : a.first_failure));
    o << "{";
    o << "\"codec_id\":" << jstr(a.codec_id)
      << ",\"family\":" << jstr(a.family)
      << ",\"config\":" << jstr(a.config)
      << ",\"status\":" << jstr(status)
      << ",\"rows_ok\":" << a.ok_rows
      << ",\"rows_total\":" << a.total_rows
      << ",\"raw_bytes\":" << a.raw_bytes
      << ",\"encoded_bytes\":" << a.encoded_bytes
      << ",\"compression_ratio\":" << jnum(ratio)
      << ",\"global_rel_frobenius\":" << jnum(global_rel)
      << ",\"mean_mae\":" << jnum(any_ok ? a.sum_mae / a.ok_rows : 0.0)
      << ",\"mean_cosine_similarity\":" << jnum(any_ok ? a.sum_cos / a.ok_rows : 0.0)
      << ",\"max_rel_frobenius\":" << jnum(a.max_rel);
    if (a.n_attn > 0) {
        o << ",\"mean_attention_logit_rel_frobenius\":" << jnum(a.sum_logit_rel / a.n_attn)
          << ",\"mean_attention_topk_overlap\":" << jnum(a.sum_topk / a.n_attn);
    }
    if (a.n_value > 0) {
        o << ",\"mean_value_output_rel_frobenius\":" << jnum(a.sum_value_rel / a.n_value);
    }
    if (!a.first_failure.empty() && any_ok) {
        o << ",\"some_failed_status\":" << jstr(a.first_failure);
    }
    o << "}";
    return o.str();
}

struct ParetoPointInfo {
    std::string id;
    double error = 0.0;
    double ratio = 0.0;
    std::string status;
};

std::string pareto_json(const std::vector<Agg> & aggs) {
    using namespace cyber_llama::kvqe;
    std::vector<ParetoPoint> pts;
    std::map<std::string, std::string> status_by_id;
    for (const Agg & a : aggs) {
        if (a.ok_rows == 0 || a.sr <= 0.0 || a.encoded_bytes == 0) {
            status_by_id[a.codec_id] = "NODATA:excluded-from-pareto";
            continue;
        }
        ParetoPoint p;
        p.id = a.codec_id;
        p.error = std::sqrt(a.se) / std::sqrt(a.sr);
        p.ratio = double(a.raw_bytes) / double(a.encoded_bytes);
        pts.push_back(p);
        status_by_id[a.codec_id] = "OBSERVED";
    }
    const ParetoAnalysis pa = analyze_pareto(pts);
    std::ostringstream o;
    o << "{";
    o << "\"objective\":\"min relative_frobenius_error vs max compression_ratio (raw_bytes/encoded_bytes)\",";
    o << "\"points\":[";
    for (size_t i = 0; i < pts.size(); ++i) {
        if (i) o << ",";
        o << "{\"codec_id\":" << jstr(pts[i].id)
          << ",\"error\":" << jnum(pts[i].error)
          << ",\"ratio\":" << jnum(pts[i].ratio) << "}";
    }
    o << "],";
    o << "\"frontier_ids\":[";
    for (size_t i = 0; i < pa.frontier_ids.size(); ++i) {
        if (i) o << ",";
        o << jstr(pa.frontier_ids[i]);
    }
    o << "],";
    o << "\"dominance\":[";
    for (size_t i = 0; i < pa.dominance.size(); ++i) {
        if (i) o << ",";
        o << "{\"dominator\":" << jstr(pa.dominance[i].dominator)
          << ",\"dominated\":" << jstr(pa.dominance[i].dominated) << "}";
    }
    o << "],";
    o << "\"ranking\":[";
    for (size_t i = 0; i < pa.ranking.size(); ++i) {
        if (i) o << ",";
        const ParetoRankEntry & e = pa.ranking[i];
        o << "{\"codec_id\":" << jstr(e.id)
          << ",\"error_rank\":" << e.error_rank
          << ",\"pareto_rank\":" << e.pareto_rank
          << ",\"on_frontier\":" << (e.on_frontier ? "true" : "false")
          << ",\"dominated_by\":" << e.dominated_by << "}";
    }
    o << "],";
    o << "\"excluded\":[";
    bool first = true;
    for (const auto & kv : status_by_id) {
        if (kv.second == "OBSERVED") continue;
        if (!first) o << ",";
        first = false;
        o << "{\"codec_id\":" << jstr(kv.first) << ",\"status\":" << jstr(kv.second) << "}";
    }
    o << "]}";
    return o.str();
}

std::string rows_json(const std::vector<Row> & rows) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i) o << ",";
        o << "\n" << row_json(rows[i]);
    }
    if (!rows.empty()) o << "\n";
    o << "]";
    return o.str();
}

// -----------------------------------------------------------------------------
// KVEX loader
// -----------------------------------------------------------------------------
bool load_extract(const std::string & path, KvExtract & ex, std::string & reason, std::string & sha_out, uint64_t & size_out) {
    std::vector<uint8_t> raw;
    if (!read_whole_file(path, raw)) { reason = "NODATA:extract-missing-or-unreadable"; return false; }
    size_out = raw.size();
    sha_out = sha256_buf(raw.data(), raw.size());
    if (raw.size() < 8 + 7 * 4 || std::memcmp(raw.data(), kKvExMagic, 8) != 0) {
        reason = "NODATA:extract-bad-magic"; return false;
    }
    size_t off = 8;
    uint32_t vals[7] = {0};
    for (int i = 0; i < 7; ++i) {
        if (!get_u32(raw, off, vals[i])) { reason = "NODATA:extract-truncated-header"; return false; }
        off += 4;
    }
    if (vals[0] != kKvExVersion) { reason = "NODATA:extract-unsupported-version"; return false; }
    ex.n_slots = vals[1]; ex.n_cells = vals[2]; ex.n_head_kv = vals[3];
    ex.head_dim = vals[4]; ex.v_trans = vals[5];
    if (ex.n_slots == 0 || ex.n_slots > 256 || ex.n_cells == 0 ||
        ex.n_head_kv == 0 || ex.head_dim == 0) {
        reason = "NODATA:extract-invalid-shape"; return false;
    }
    ex.layers.clear();
    for (uint32_t s = 0; s < ex.n_slots; ++s) {
        uint32_t hdr[3] = {0};
        for (int i = 0; i < 3; ++i) {
            if (!get_u32(raw, off, hdr[i])) { reason = "NODATA:extract-truncated-layer"; return false; }
            off += 4;
        }
        KvLayerData L;
        L.attn_slot = hdr[0]; L.rows = hdr[1]; L.cols = hdr[2];
        if (L.rows == 0 || L.rows > (1u << 20) || L.cols == 0 || L.cols > (1u << 20) ||
            uint64_t(L.cols) != uint64_t(ex.n_head_kv) * ex.head_dim) {
            reason = "NODATA:extract-invalid-layer-shape"; return false;
        }
        const uint64_t n = uint64_t(L.rows) * L.cols;
        if (n > (1ull << 26) || off + n * 8ull > raw.size()) {
            reason = "NODATA:extract-truncated-layer-data"; return false;
        }
        L.K.resize(static_cast<size_t>(n));
        L.V.resize(static_cast<size_t>(n));
        for (size_t i = 0; i < L.K.size(); ++i) {
            uint32_t bits = 0;
            if (!get_u32(raw, off, bits)) { reason = "NODATA:extract-truncated-k-data"; return false; }
            off += 4;
            std::memcpy(&L.K[i], &bits, 4);
        }
        for (size_t i = 0; i < L.V.size(); ++i) {
            uint32_t bits = 0;
            if (!get_u32(raw, off, bits)) { reason = "NODATA:extract-truncated-v-data"; return false; }
            off += 4;
            std::memcpy(&L.V[i], &bits, 4);
        }
        ex.layers.push_back(std::move(L));
    }
    if (off != raw.size()) { reason = "NODATA:extract-trailing-bytes"; return false; }
    return true;
}

// -----------------------------------------------------------------------------
// Main benchmark
// -----------------------------------------------------------------------------
struct BenchArgs {
    std::string extract = "/tmp/opencode/r214/capture/kv_extract.bin";
    std::string status_file = "/tmp/opencode/r214/capture/capture_status.txt";
    std::string out = "/tmp/opencode/r214/out/bench.json";
};

bool parse_bench_args(int argc, char ** argv, BenchArgs & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto need = [&](const char * n) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", n); return nullptr; }
            return argv[++i];
        };
        if (k == "--extract") { const char * v = need("--extract"); if (!v) return false; a.extract = v; }
        else if (k == "--status-file") { const char * v = need("--status-file"); if (!v) return false; a.status_file = v; }
        else if (k == "--out") { const char * v = need("--out"); if (!v) return false; a.out = v; }
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); return false; }
    }
    return true;
}

std::string read_status_file(const std::string & path) {
    std::vector<uint8_t> raw;
    if (!read_whole_file(path, raw) || raw.empty()) return "NODATA:capture-status-missing";
    std::string s(raw.begin(), raw.end());
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    if (s.empty()) return "NODATA:capture-status-empty";
    return s;
}

int run_bench(int argc, char ** argv) {
    using namespace cyber_llama;
    BenchArgs args;
    if (!parse_bench_args(argc, argv, args)) return 3;

    const std::string cap_status = read_status_file(args.status_file);
    KvExtract ex;
    std::string ex_reason = "NODATA:not-loaded";
    std::string ex_sha;
    uint64_t ex_size = 0;
    bool have_extract = false;
    if (cap_status == "OBSERVED") {
        have_extract = load_extract(args.extract, ex, ex_reason, ex_sha, ex_size);
    } else {
        ex_reason = cap_status;
    }
    const bool observed_ok = (cap_status == "OBSERVED") && have_extract;

    std::vector<Row> flat_rows;
    std::vector<Row> layer_rows;
    std::vector<Row> adapter_rows;
    std::map<std::string, std::string> block_sha_map;
    std::ostringstream o;
    o << "{\n";
    o << "  \"bench_tool\": \"kv_bench (kv_capture.cpp -DR214_BENCH)/r214\",\n";
    o << "  \"execution_class\": \"classical-cpu-deterministic\",\n";
    o << "  \"capture_status\": " << jstr(observed_ok ? "OBSERVED" : (cap_status == "OBSERVED" ? ex_reason : cap_status)) << ",\n";
    o << "  \"labels\": {\"observed\":\"OBSERVED\",\"synthetic\":\"SYNTHETIC\",\"missing\":\"NODATA:<reason>\",\"rejected\":\"RED:<reason>\"},\n";
    o << "  \"extract\": {\"loaded\":" << (observed_ok ? "true" : "false")
      << ",\"reason\":" << jstr(observed_ok ? "OK" : ex_reason)
      << ",\"file_bytes\":" << ex_size
      << ",\"sha256\":" << jstr(ex_sha);
    if (have_extract) {
        o << ",\"n_slots\":" << ex.n_slots << ",\"n_cells\":" << ex.n_cells
          << ",\"n_head_kv\":" << ex.n_head_kv << ",\"head_dim\":" << ex.head_dim
          << ",\"v_trans\":" << ex.v_trans;
    }
    o << "},\n";

    if (observed_ok) {
        const std::vector<FlatSpec> fspecs = flat_specs();
        const std::vector<ShareSpec> sspecs = share_specs();
        const ShareLayout L{ex.n_head_kv, ex.n_cells, ex.head_dim, ex.n_head_kv * ex.head_dim};

        // Deterministic representative flat blocks: token indices first/mid/last.
        std::vector<uint32_t> tok_idx;
        tok_idx.push_back(0u);
        if (ex.n_cells > 1) {
            const uint32_t mid = ex.n_cells / 2u;
            if (std::find(tok_idx.begin(), tok_idx.end(), mid) == tok_idx.end()) tok_idx.push_back(mid);
            const uint32_t last = ex.n_cells - 1u;
            if (std::find(tok_idx.begin(), tok_idx.end(), last) == tok_idx.end()) tok_idx.push_back(last);
        }
        std::vector<std::string> block_ids;
        std::vector<std::string> block_roles;
        std::vector<uint32_t> block_slots;
        std::vector<uint32_t> block_tokens;
        std::vector<uint32_t> block_elements;
        for (const KvLayerData & ly : ex.layers) {
            for (int role_i = 0; role_i < 2; ++role_i) {
                const bool is_k = role_i == 0;
                const std::vector<float> & mat = is_k ? ly.K : ly.V;
                const char * rname = is_k ? "K" : "V";
                for (uint32_t t : tok_idx) {
                    std::vector<float> blk(ly.cols);
                    std::memcpy(blk.data(), mat.data() + size_t(t) * ly.cols, size_t(ly.cols) * 4u);
                    std::ostringstream bid;
                    bid << "slot" << ly.attn_slot << "_" << rname << "_t" << std::setw(3) << std::setfill('0') << t;
                    const std::string block_id = bid.str();
                    block_sha_map[block_id] = sha256_buf(blk.data(), blk.size() * sizeof(float));
                    block_ids.push_back(block_id);
                    block_roles.push_back(rname);
                    block_slots.push_back(ly.attn_slot);
                    block_tokens.push_back(t);
                    block_elements.push_back(ly.cols);
                    for (const FlatSpec & sp : fspecs) {
                        FlatResult fr = run_flat_codec(sp, blk);
                        Row row;
                        row.suite = "flat_blocks";
                        row.block_id = block_id;
                        row.codec_id = sp.id;
                        row.family = sp.family;
                        row.kind = sp.kind;
                        row.config = sp.config;
                        row.role = rname;
                        row.attn_slot = ly.attn_slot;
                        row.token_index = static_cast<int>(t);
                        row.elements = static_cast<uint32_t>(blk.size());
                        row.raw_bytes = uint64_t(blk.size()) * 4ull;
                        row.status = fr.status;
                        row.encoded_bytes = fr.encoded_bytes;
                        row.extra = std::move(fr.extra);
                        if (fr.status == "OK") {
                            row.compression_ratio = row.encoded_bytes > 0 ? double(row.raw_bytes) / double(row.encoded_bytes) : 0.0;
                            row.metrics = compute_metrics(blk, fr.rec);
                            if (!row.metrics.defined) row.status = "RED:metrics-undefined";
                        }
                        flat_rows.push_back(std::move(row));
                    }
                }
            }
        }

        // Per-layer K/V suite: flat codecs over full flattened layer, 3D kvqe codecs,
        // and head-sharing codecs on the [heads][tokens][dim] layout.
        for (const KvLayerData & ly : ex.layers) {
            const size_t layer_elems = size_t(ly.rows) * ly.cols;
            for (int role_i = 0; role_i < 2; ++role_i) {
                const bool is_k = role_i == 0;
                const std::string role = is_k ? "K" : "V";
                const std::vector<float> & mat = is_k ? ly.K : ly.V;
                const std::vector<float> & kmat = ly.K;
                const std::string block_id = "slot" + std::to_string(ly.attn_slot) + "_" + role + "_layer";

                auto push_layer_row = [&](const std::string & codec_id, const std::string & family,
                                          const std::string & kind, const std::string & config,
                                          const FlatResult & fr) {
                    Row row;
                    row.suite = "layer_flat_blocks";
                    row.block_id = block_id;
                    row.codec_id = codec_id;
                    row.family = family;
                    row.kind = kind;
                    row.config = config;
                    row.role = role;
                    row.attn_slot = ly.attn_slot;
                    row.token_index = -1;
                    row.elements = static_cast<uint32_t>(layer_elems);
                    row.raw_bytes = uint64_t(layer_elems) * 4ull;
                    row.status = fr.status;
                    row.encoded_bytes = fr.encoded_bytes;
                    row.extra = fr.extra;
                    if (fr.status == "OK") {
                        row.compression_ratio = row.encoded_bytes > 0 ? double(row.raw_bytes) / double(row.encoded_bytes) : 0.0;
                        row.metrics = compute_metrics(mat, fr.rec);
                        if (!row.metrics.defined) row.status = "RED:metrics-undefined";
                        if (is_k) {
                            row.has_attn = true;
                            row.attn = compute_k_attention_proxy(kmat, fr.rec, L, 4u);
                        } else {
                            row.has_value_proxy = true;
                            row.vp = compute_v_value_proxy(kmat, mat, fr.rec, L);
                        }
                    }
                    layer_rows.push_back(std::move(row));
                };

                for (const FlatSpec & sp : fspecs) {
                    FlatResult fr = run_flat_codec(sp, mat);
                    push_layer_row(sp.id, sp.family, sp.kind, sp.config, fr);
                }

                // 3D kv_quality_eval codecs (per row/head semantics differ from flat runner).
                const std::vector<std::pair<std::string, std::string>> kvqe3d = {
                    {"kvqe3d_fp16", "binary16 roundtrip on [heads][tokens][dim]"},
                    {"kvqe3d_naive_int8", "global symmetric scale + int8"},
                    {"kvqe3d_naive_int4", "global symmetric scale + packed int4"},
                    {"kvqe3d_rotate_int8", "per-row FWHT + symmetric int8"},
                    {"kvqe3d_rotate_int4", "per-row FWHT + symmetric int4"},
                    {"kvqe3d_mps_rank2", "per-head SVD rank-2 truncation"},
                    {"kvqe3d_mps_rank4", "per-head SVD rank-4 truncation"},
                };
                kvqe::KvTensor kt;
                kt.heads = ex.n_head_kv; kt.tokens = ly.rows; kt.dim = ex.head_dim;
                kt.data = flatten_to_head_blocks(mat, L);
                for (const auto & q3 : kvqe3d) {
                    FlatResult fr = run_kvqe_3d(q3.first, kt);
                    if (fr.status == "OK" && fr.rec.size() == kt.data.size()) {
                        fr.rec = unflatten_head_blocks(fr.rec, L);
                    }
                    push_layer_row(q3.first, "kv_quality_eval_3d", q3.first, q3.second, fr);
                }

                // Head-sharing codecs.
                for (const ShareSpec & sp : sspecs) {
                    FlatResult fr = run_share_codec(sp, mat, L);
                    push_layer_row(sp.id, sp.family, "KVSH", sp.config, fr);
                }
            }
        }

        // Adapter suite: full-capture KVCA container lanes for ASTR/SHARD/KVQL/
        // outlier plus raw lossless control. Wire bytes include container and
        // per-block headers; each row is one slot/role block. Decode is verified
        // and attention proxies are computed from the decoded capture.
        {
            using namespace cyber_llama::kvadapter;
            struct AdapterSpec {
                std::string id;
                std::string family;
                std::string kind;
                std::string config;
                KvCodecId codec = KvCodecId::Raw;
                uint32_t max_rank = 8;
                uint8_t quant_bits = 8;
                uint32_t outlier_k = 4;
                double max_rel_error = 0.05;
                bool lossless = false;
            };
            const std::vector<AdapterSpec> aspecs = {
                {"adapter_astr_r8_e05",     "spectral_tensor_kv", "ASTR",   "KVCA per_layer_role codec=astr max_rank=8 max_rel_error=0.05 rotate=true",        KvCodecId::Astr,          8, 8, 4, 0.05, false},
                {"adapter_shard_r8_q8_e05", "shard_kv",           "SHARD",  "KVCA per_layer_role codec=shard max_rank=8 bits=8 block_size=32 max_rel_error=0.05", KvCodecId::Shard,         8, 8, 4, 0.05, false},
                {"adapter_kvql_8b_e05",     "kv_quant_ladder",    "KVQL",   "KVCA per_layer_role codec=kvquant bits=8 block_size=32 rotate=true",               KvCodecId::KvQuantLadder, 8, 8, 4, 0.05, false},
                {"adapter_kvql_4b_e05",     "kv_quant_ladder",    "KVQL",   "KVCA per_layer_role codec=kvquant bits=4 block_size=32 rotate=true",               KvCodecId::KvQuantLadder, 8, 4, 4, 0.05, false},
                {"adapter_outlier_k4_e01",  "kv_outlier_codec",   "OUTLIER","KVCA per_layer_role codec=outlier k=4 block_size=32 rotate=true target_rel=0.01",   KvCodecId::Outlier,       8, 8, 4, 0.01, false},
                {"adapter_raw_lossless",    "control",            "RAW",    "KVCA per_layer_role codec=raw lossless exact storage bytes",                       KvCodecId::Raw,           8, 8, 4, 0.00, true},
            };
            std::vector<uint8_t> extract_raw;
            KvCapture acap;
            KvExtractInfo ai;
            std::string areason;
            bool have_cap = false;
            KvAdapterStatus ast = KvAdapterStatus::InvalidArgument;
            if (!read_whole_file(args.extract, extract_raw)) {
                areason = "NODATA:extract-unreadable";
            } else {
                ast = kv_adapter_capture_from_extract(extract_raw.data(), extract_raw.size(), acap, &ai, &areason);
                have_cap = (ast == KvAdapterStatus::Ok);
            }
            for (const AdapterSpec & sp : aspecs) {
                if (!have_cap) {
                    Row row;
                    row.suite = "adapter_capture";
                    row.block_id = "adapter_capture";
                    row.codec_id = sp.id;
                    row.family = sp.family;
                    row.kind = sp.kind;
                    row.config = sp.config;
                    row.role = "KV";
                    row.status = areason.empty() ? std::string(kv_adapter_status_reason(ast)) : areason;
                    adapter_rows.push_back(std::move(row));
                    continue;
                }
                KvAdapterConfig cfg;
                cfg.codec = sp.codec;
                cfg.lossless = sp.lossless;
                cfg.granularity = KvBlockGranularity::PerLayerRole;
                cfg.allow_raw_fallback = true;
                cfg.enforce_error_budget = true;
                cfg.max_rel_error = sp.max_rel_error;
                cfg.rotate = true;
                cfg.quant_bits = sp.quant_bits;
                cfg.quant_block_size = 32;
                cfg.max_rank = sp.max_rank;
                cfg.outlier_k = sp.outlier_k;
                cfg.outlier_channel_mode = true;
                cfg.outlier_f16 = true;
                std::vector<uint8_t> wire;
                KvAdapterStats st;
                KvAdapterReceipt rec;
                const KvAdapterStatus es = kv_adapter_encode(acap, cfg, wire, &st, &rec, nullptr);
                if (es != KvAdapterStatus::Ok) {
                    Row row;
                    row.suite = "adapter_capture";
                    row.block_id = "adapter_capture";
                    row.codec_id = sp.id;
                    row.family = sp.family;
                    row.kind = sp.kind;
                    row.config = sp.config;
                    row.role = "KV";
                    row.status = rec.reason.empty() ? std::string(kv_adapter_status_reason(es)) : rec.reason;
                    adapter_rows.push_back(std::move(row));
                    continue;
                }
                KvCapture adec;
                KvAdapterStats dst;
                KvAdapterReceipt drec;
                const KvAdapterStatus ds = kv_adapter_decode(wire.data(), wire.size(), adec, &dst, &drec);
                if (ds != KvAdapterStatus::Ok || adec.layers.size() != acap.layers.size()) {
                    Row row;
                    row.suite = "adapter_capture";
                    row.block_id = "adapter_capture";
                    row.codec_id = sp.id;
                    row.family = sp.family;
                    row.kind = sp.kind;
                    row.config = sp.config;
                    row.role = "KV";
                    row.status = drec.reason.empty() ? std::string(kv_adapter_status_reason(ds)) : drec.reason;
                    adapter_rows.push_back(std::move(row));
                    continue;
                }
                const ShareLayout L{acap.layout.kv_heads, acap.layout.tokens,
                                    acap.layout.head_dim, acap.layout.kv_heads * acap.layout.head_dim};
                for (size_t bi = 0; bi < st.block_stats.size(); ++bi) {
                    const KvBlockStat & bs = st.block_stats[bi];
                    const KvMatrix * refmat = nullptr;
                    const KvMatrix * decmat = nullptr;
                    const KvLayer * reflayer = nullptr;
                    for (size_t li = 0; li < acap.layers.size() && li < adec.layers.size(); ++li) {
                        if (acap.layers[li].slot != bs.slot) continue;
                        reflayer = &acap.layers[li];
                        refmat = (bs.role == 0) ? &acap.layers[li].K : &acap.layers[li].V;
                        decmat = (bs.role == 0) ? &adec.layers[li].K : &adec.layers[li].V;
                        break;
                    }
                    Row row;
                    row.suite = "adapter_capture";
                    row.block_id = "slot" + std::to_string(bs.slot) + "_" + (bs.role == 0 ? "K" : "V") + "_adapter";
                    row.codec_id = sp.id;
                    row.family = sp.family;
                    row.kind = sp.kind;
                    row.config = sp.config;
                    row.role = (bs.role == 0) ? "K" : "V";
                    row.attn_slot = bs.slot;
                    row.token_index = -1;
                    row.elements = static_cast<uint32_t>(bs.rows * bs.cols);
                    row.raw_bytes = bs.raw_bytes;
                    const uint64_t wire_overhead = uint64_t(kBlockHeaderBytes) + (bi == 0 ? uint64_t(kContainerHeaderBytes) : 0ull);
                    row.encoded_bytes = bs.payload_bytes + wire_overhead;
                    if (refmat && decmat && refmat->rows == bs.rows && refmat->cols == bs.cols &&
                        decmat->rows == bs.rows && decmat->cols == bs.cols) {
                        row.metrics = compute_metrics(refmat->data, decmat->data);
                        if (row.metrics.defined) {
                            row.status = "OK";
                            row.compression_ratio = row.encoded_bytes > 0
                                ? double(row.raw_bytes) / double(row.encoded_bytes) : 0.0;
                            if (bs.role == 0) {
                                row.has_attn = true;
                                row.attn = compute_k_attention_proxy(refmat->data, decmat->data, L, 4u);
                            } else if (reflayer) {
                                row.has_value_proxy = true;
                                row.vp = compute_v_value_proxy(reflayer->K.data, refmat->data, decmat->data, L);
                            }
                        } else {
                            row.status = "RED:metrics-undefined";
                        }
                    } else {
                        row.status = "RED:adapter-block-shape-mismatch";
                    }
                    row.extra["adapter_mode"] = jstr("per_layer_role_kvca_container");
                    row.extra["adapter_wire_bytes"] = std::to_string(wire.size());
                    row.extra["adapter_block_payload_bytes"] = std::to_string(bs.payload_bytes);
                    row.extra["adapter_block_header_bytes"] = std::to_string(kBlockHeaderBytes);
                    row.extra["adapter_container_header_bytes"] = std::to_string(kContainerHeaderBytes);
                    row.extra["adapter_fallback"] = bs.fallback ? "true" : "false";
                    row.extra["adapter_raw_lane"] = bs.raw_lane ? "true" : "false";
                    adapter_rows.push_back(std::move(row));
                }
            }
        }
    }

    // Synthetic reference from kv_quality_eval (always available, labelled SYNTHETIC).
    o << "  \"flat_block_suite\": {\n";
    o << "    \"selection\": \"every captured attention layer x K/V role x token indices {first, mid, last}; block = one token row (n_head_kv*head_dim floats)\",\n";
    o << "    \"availability\": " << jstr(observed_ok ? "OBSERVED" : "NODATA:capture-unavailable") << ",\n";
    o << "    \"blocks\": [";
    {
        // Reconstruct block metadata for availability only (if observed_ok).
        bool first = true;
        if (observed_ok) {
            for (const Row & r : flat_rows) {
                if (r.codec_id != "control_none_f32") continue;
                if (!first) o << ",";
                first = false;
                o << "{\"block_id\":" << jstr(r.block_id)
                  << ",\"attn_slot\":" << r.attn_slot
                  << ",\"role\":" << jstr(r.role)
                  << ",\"token_index\":" << r.token_index
                  << ",\"elements\":" << r.elements
                  << ",\"raw_bytes\":" << r.raw_bytes
                  << ",\"data_sha256\":" << jstr(block_sha_map.count(r.block_id) ? block_sha_map[r.block_id] : std::string()) << "}";
            }
        }
        o << "],\n";
    }
    {
        const std::vector<Agg> aggs = aggregate_rows(flat_rows);
        o << "    \"codec_aggregates\": [";
        for (size_t i = 0; i < aggs.size(); ++i) {
            if (i) o << ",";
            o << "\n      " << agg_json(aggs[i]);
        }
        if (!aggs.empty()) o << "\n    ";
        o << "],\n";
        o << "    \"pareto\": " << (observed_ok ? pareto_json(aggs) : std::string("{\"status\":\"NODATA:capture-unavailable\",\"points\":[],\"frontier_ids\":[],\"dominance\":[],\"ranking\":[],\"excluded\":[]}")) << ",\n";
    }
    o << "    \"rows\": " << rows_json(flat_rows) << "\n";
    o << "  },\n";

    o << "  \"layer_suite\": {\n";
    o << "    \"availability\": " << jstr(observed_ok ? "OBSERVED" : "NODATA:capture-unavailable") << ",\n";
    {
        // K and V aggregates separately plus combined rows.
        std::vector<Row> krows, vrows;
        for (const Row & r : layer_rows) {
            if (r.role == "K") krows.push_back(r);
            else vrows.push_back(r);
        }
        const std::vector<Agg> kaggs = aggregate_rows(krows);
        const std::vector<Agg> vaggs = aggregate_rows(vrows);
        const std::vector<Agg> allaggs = aggregate_rows(layer_rows);
        o << "    \"k_pareto\": " << (observed_ok ? pareto_json(kaggs) : std::string("{\"status\":\"NODATA:capture-unavailable\",\"points\":[],\"frontier_ids\":[],\"dominance\":[],\"ranking\":[],\"excluded\":[]}")) << ",\n";
        o << "    \"v_pareto\": " << (observed_ok ? pareto_json(vaggs) : std::string("{\"status\":\"NODATA:capture-unavailable\",\"points\":[],\"frontier_ids\":[],\"dominance\":[],\"ranking\":[],\"excluded\":[]}")) << ",\n";
        o << "    \"k_aggregates\": [";
        for (size_t i = 0; i < kaggs.size(); ++i) { if (i) o << ","; o << "\n      " << agg_json(kaggs[i]); }
        if (!kaggs.empty()) o << "\n    ";
        o << "],\n";
        o << "    \"v_aggregates\": [";
        for (size_t i = 0; i < vaggs.size(); ++i) { if (i) o << ","; o << "\n      " << agg_json(vaggs[i]); }
        if (!vaggs.empty()) o << "\n    ";
        o << "],\n";
        o << "    \"combined_aggregates\": [";
        for (size_t i = 0; i < allaggs.size(); ++i) { if (i) o << ","; o << "\n      " << agg_json(allaggs[i]); }
        if (!allaggs.empty()) o << "\n    ";
        o << "],\n";
    }
    o << "    \"attention_proxy_note\": \"K waveforms use captured K last-token rows as queries (self-key query proxy; public state API does not expose Q). V uses softmax(K_ref K_ref^T/sqrt(d)) weighted value output reconstruction proxy.\",\n";
    o << "    \"rows\": " << rows_json(layer_rows) << "\n";
    o << "  },\n";

    o << "  \"adapter_suite\": {\n";
    o << "    \"availability\": " << jstr(observed_ok && !adapter_rows.empty() ? "OBSERVED" : (observed_ok ? "NODATA:adapter-no-rows" : "NODATA:capture-unavailable")) << ",\n";
    o << "    \"description\": \"kv_capture_adapter KVCA container per-layer-role blocks: ASTR (spectral_tensor_kv), SHARD (shard_kv), KVQL (kv_quant_ladder), outlier (kv_outlier_codec) plus raw lossless control; wire bytes include 128B container + 128B per-block headers.\",\n";
    {
        const std::vector<Agg> aaggs = aggregate_rows(adapter_rows);
        o << "    \"codec_aggregates\": [";
        for (size_t i = 0; i < aaggs.size(); ++i) { if (i) o << ","; o << "\n      " << agg_json(aaggs[i]); }
        if (!aaggs.empty()) o << "\n    ";
        o << "],\n";
        o << "    \"pareto\": " << (observed_ok && !aaggs.empty()
            ? pareto_json(aaggs)
            : std::string("{\"status\":\"NODATA:adapter-unavailable\",\"points\":[],\"frontier_ids\":[],\"dominance\":[],\"ranking\":[],\"excluded\":[]}")) << ",\n";
    }
    o << "    \"rows\": " << rows_json(adapter_rows) << "\n";
    o << "  },\n";

    // Synthetic baseline reference(s).
    o << "  \"synthetic_reference\": {\n";
    o << "    \"label\": \"SYNTHETIC\",\n";
    o << "    \"note\": \"kv_quality_eval baseline registry on synthetic fixtures; NOT live-model quality evidence.\",\n";
    o << "    \"fixtures\": [";
    {
        const std::vector<kvqe::KvPattern> patterns = {kvqe::KvPattern::Clustered, kvqe::KvPattern::Outlier};
        for (size_t pi = 0; pi < patterns.size(); ++pi) {
            if (pi) o << ",";
            kvqe::SyntheticSpec spec;
            spec.pattern = patterns[pi];
            const kvqe::FixtureResult fx = kvqe::make_synthetic_fixture(spec);
            o << "\n    {\"fixture_label\":" << jstr(fx.fixture.fixture_label)
              << ",\"pattern\":" << jstr(fx.fixture.pattern);
            if (!fx.status.ok()) {
                o << ",\"status\":" << jstr(fx.status.token()) << "}";
                continue;
            }
            const kvqe::CodecRegistry reg = kvqe::make_baseline_registry();
            const kvqe::EvalReport rep = kvqe::evaluate_fixture(fx.fixture, reg, kvqe::EvalConfig{});
            o << ",\"status\":" << jstr(rep.status.token())
              << ",\"report_seal_valid\":" << (kvqe::verify_report_seal(rep) ? "true" : "false")
              << ",\"report_seal_sha256\":" << jstr(kvqe::report_seal_sha256(rep))
              << ",\"control_matched\":" << (rep.control_matched ? "true" : "false")
              << ",\"rows\":[";
            for (size_t i = 0; i < rep.rows.size(); ++i) {
                if (i) o << ",";
                const kvqe::CodecEvalRow & r = rep.rows[i];
                o << "{\"codec_id\":" << jstr(r.codec_id)
                  << ",\"status\":" << jstr(r.status.token())
                  << ",\"encoded_bytes\":" << r.metrics.encoded_bytes
                  << ",\"compression_ratio\":" << jnum(r.metrics.compression_ratio)
                  << ",\"rel_frobenius\":" << jnum(r.metrics.tensor.relative_frobenius)
                  << ",\"mae\":" << jnum(r.metrics.tensor.mae)
                  << ",\"cosine_similarity\":" << jnum(r.metrics.tensor.cosine_similarity)
                  << ",\"attention_logit_rel_frobenius\":" << jnum(r.metrics.attention.logit_rel_frobenius)
                  << ",\"attention_topk_overlap\":" << jnum(r.metrics.attention.topk_overlap) << "}";
            }
            o << "]}";
        }
    }
    o << "\n    ]\n";
    o << "  },\n";
    o << "  \"notes\": [\n"
      << "    \"All codec sources are classical CPU C++17; no quantum/GPU/perf claim.\",\n"
      << "    \"Head-sharing rows operate on [n_head_kv][n_cells][head_dim] per layer; flat rows operate on the same layer flattened.\",\n"
      << "    \"Encoded byte counts are actual wire bytes; KVEN rows add raw 4-byte f32 scales per 32-element block as side metadata.\",\n"
      << "    \"If capture_status is NODATA, OBSERVED suites have zero rows and only synthetic_reference is populated.\"\n"
      << "  ]\n";
    o << "}\n";

    const std::string js = o.str();
    if (!write_whole_file(args.out, js.data(), js.size())) {
        std::fprintf(stderr, "kv_bench: failed to write %s\n", args.out.c_str());
        return 2;
    }
    std::fprintf(stderr, "kv_bench: wrote %s (%zu bytes) observed_ok=%d flat_rows=%zu layer_rows=%zu\n",
                 args.out.c_str(), js.size(), observed_ok ? 1 : 0, flat_rows.size(), layer_rows.size());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    return run_bench(argc, argv);
}

#endif
