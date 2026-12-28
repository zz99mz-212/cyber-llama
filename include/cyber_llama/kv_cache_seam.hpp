#pragma once

// -----------------------------------------------------------------------------
// Opt-in production attention-KV codec seam (KVSEAM v1).
//
// This is the clean-room bridge that makes the existing classical CPU KV
// codecs reachable from the production llama_kv_cache attention path. It is
// default OFF: unless CYBER_LLAMA_KV_SEAM_CODEC selects a codec, the cache is
// byte-identical to stock llama.cpp behavior.
//
// How it behaves when enabled:
//   llama_context::process_ubatch()
//     -> mctx->post_compute()
//     -> llama_kv_cache_context::post_compute()
//     -> llama_kv_cache::apply_kv_codec_seam(sinfo, ubatch)
//     -> per layer / K-V role: gather the newly written cell rows from the
//        host KV tensor, run encode -> decode through the selected codec, verify
//        finiteness and the relative-Frobenius bound, then write the decoded
//        floats back into the KV cells used by subsequent attention steps.
//
// The seam is deliberately conservative:
//   * host-backed F32/F16 cache tensors only; non-host buffers and transposed
//     V caches (non-flash-attention layout) fail closed to stock behavior;
//   * invalid env/config, shapes, types, non-finite input or decode failure
//     fall back to the exact stock values unless STRICT mode is requested;
//   * a wire larger than the stock cache bytes is treated as no-gain and the
//     original values are kept;
//   * Identity is a measured pass-through matched control.
//
// Classical CPU numerical code only. No quantum algorithm, quantum speedup,
// GPU or hardware claim is made. The compressed wire is currently a measured
// shadow representation (the stock cache tensor remains the decode workspace);
// see the receipt limits for that honesty note.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvseam {

enum class Codec : int32_t {
    Off      = 0,
    Identity = 1, // matched pass-through control
    Strkv    = 2, // Plan 50 STR-KV spectral-tensor residual (STRK v1)
    Kvmp     = 3, // R255/R319 mixed-precision tile ladder (KVMP)
    Kvre     = 4, // R235 rotate + scalar quant + entropy (KVRE)
    Ptq      = 5, // PolarTurboQuant PTQ v1
    Mps      = 6, // ABI v8 MPS/CKV2 production seam
};

const char * codec_name(Codec c) noexcept;
bool parse_codec(const char * s, Codec & out) noexcept;

struct Config {
    Codec codec = Codec::Off;
    double max_rel_error = 0.0; // 0 = codec default (see effective_max_rel_error)
    bool strict = false;        // false = fail-closed fallback to exact stock
    bool allow_raw_fallback = true;

    // Codec-specific tuning kept deterministic and bounded.
    uint32_t strkv_max_candidates = 32;
    uint32_t strkv_max_tt_rank_pairs = 2;
    bool strkv_allow_tt = true;
    uint32_t kvmp_tile_size = 64;
    bool kvmp_v2 = false;
    uint32_t kvre_block_size = 32;
    bool kvre_adaptive = true;
    uint8_t kvre_bits = 8;
    uint32_t ptq_block_size = 32;
    uint32_t mps_max_rank = 8;
    uint32_t mps_power_iters = 24;

    // Resident compressed KV storage mode (KVSEAM v2, default off). When
    // enabled, newly written K/V cells are stored as compressed wire blocks in
    // a resident host store and decoded on read into the attention tensor; the
    // stock KV tensor buffer is not allocated. Supported only for host CPU,
    // non-transposed V, single-stream caches with F16/F32 element type.
    bool resident = false;
    uint32_t resident_block_size = 16;

    // Recurrent-state wire codec chunk geometry (REC1; default 64). Only used
    // by recr_config_from_env(); state width in floats must be divisible by it.
    uint32_t recr_chunk_width = 64;

    // Typed parse failure ("NODATA:..."/"RED:..."); empty when valid.
    std::string parse_error;
};

// REC1 recurrent-state wire magic/version and RCC1 chunk envelope magic.
// Chunk wire layout (little-endian/native host fields, fixed 52-byte header):
//   u32 magic ("RCC1" = 0x31434352), u32 version=1, u32 codec, u32 rows,
//   u32 width, u32 stock_elem_bytes, u32 layer, u32 exact_raw, f32 rel_error,
//   u64 wire_len, u64 fnv1a64(header_prefix_44_bytes || wire), then wire_len
//   codec wire bytes. Decode validates every field, length bound, codec/geometry match and the
// digest BEFORE any codec decode; any mismatch fails closed (negative return).
constexpr uint32_t kRecrChunkMagic = 0x31434352u;
constexpr uint32_t kRecrChunkVersion = 1u;
constexpr size_t   kRecrChunkHeaderBytes = 52u;
constexpr uint32_t kRecrStateMagic = 0x31434552u;
constexpr uint32_t kRecrStateVersion = 1u;

double effective_max_rel_error(const Config & cfg) noexcept;
bool config_valid(const Config & cfg, std::string * reason = nullptr);

// Parses the opt-in environment configuration:
//   CYBER_LLAMA_KV_SEAM_CODEC=off|identity|strkv|kvmp|kvre|ptq|mps
//   CYBER_LLAMA_KV_SEAM_MAX_REL_ERROR=<finite in [0,1)>
//   CYBER_LLAMA_KV_SEAM_STRICT=0|1
//   CYBER_LLAMA_KV_SEAM_STRKV_CANDIDATES=<1..4096>
//   CYBER_LLAMA_KV_SEAM_STRKV_ALLOW_TT=0|1
//   CYBER_LLAMA_KV_SEAM_STRKV_TT_PAIRS=<1..6>
//   CYBER_LLAMA_KV_SEAM_KVMP_TILE=<pow2 8..4096>
//   CYBER_LLAMA_KV_SEAM_KVMP_V2=0|1
//   CYBER_LLAMA_KV_SEAM_KVRE_BLOCK=<8..4096>
//   CYBER_LLAMA_KV_SEAM_KVRE_BITS=<2..8>
//   CYBER_LLAMA_KV_SEAM_KVRE_ADAPTIVE=0|1
//   CYBER_LLAMA_KV_SEAM_PTQ_BLOCK=<8..512>
//   CYBER_LLAMA_KV_SEAM_MPS_MAX_RANK=<1..64>
//   CYBER_LLAMA_KV_SEAM_MPS_POWER_ITERS=<1..256>
// Resident mode (opt-in; supersedes the shadow seam codec when set):
//   CYBER_LLAMA_KV_RESIDENT_CODEC=off|identity|strkv|kvmp|kvre|ptq|mps
//   CYBER_LLAMA_KV_RESIDENT_BLOCK=<4..256>  (default 16 cells per compressed block)
// Invalid values disable the seam and set parse_error (fail closed).
Config config_from_env();

// Parses the opt-in recurrent-state wire codec environment configuration
// (default off; does not read the attention seam/resident codec variables):
//   CYBER_LLAMA_KV_RECR_CODEC=off|identity|strkv|kvmp|kvre|ptq|mps
//   CYBER_LLAMA_KV_RECR_MAX_REL_ERROR=<finite in [0,1)>
//   CYBER_LLAMA_KV_RECR_CHUNK=<pow2 8..512>  (matrix width per encoded chunk)
// Tuning (block/bits/tile/v2/adaptive/strkv/tt/strict) reuses the
// CYBER_LLAMA_KV_SEAM_* tuning variables. Invalid values return a disabled
// Config with typed parse_error (fail closed).
Config recr_config_from_env();

struct Stats {
    bool enabled = false;
    Codec codec = Codec::Off;
    std::string codec_name = "off";
    std::string status = "OK";
    std::string last_reason = "OK";

    uint64_t transform_calls = 0;
    uint64_t encode_calls = 0;
    uint64_t decode_calls = 0;
    uint64_t fallback_calls = 0;
    uint64_t no_gain_calls = 0;
    uint64_t input_cells = 0;
    uint64_t decoded_elements = 0;
    uint64_t raw_bytes = 0;     // codec f32 input bytes
    uint64_t stock_bytes = 0;   // actual stock cache bytes (e.g. F16 = 2 B/value)
    uint64_t wire_bytes = 0;    // codec wire bytes (Identity mirrors stock_bytes)
    uint64_t nonfinite_input = 0;
    uint64_t nonfinite_output = 0;
    uint64_t shape_errors = 0;
    uint64_t unsupported_type = 0;
    uint64_t nonhost_buffer = 0;
    uint64_t identity_checks = 0;
    uint64_t identity_mismatches = 0;
    double rel_error_max = 0.0;
    double rel_error_weighted_sum = 0.0;
    double rel_error_mean = 0.0;
    double last_rel_error = 0.0;

    // Resident compressed storage counters (resident mode only; zero otherwise)
    bool resident = false;
    uint64_t resident_write_cells = 0;
    uint64_t resident_write_calls = 0;
    uint64_t resident_read_calls = 0;
    uint64_t resident_encode_calls = 0;
    uint64_t resident_decode_calls = 0;
    uint64_t resident_decode_elements = 0;
    uint64_t resident_blocks_total = 0;
    uint64_t resident_blocks_initialized = 0;
    uint64_t resident_raw_blocks = 0;
    uint64_t resident_fallback_calls = 0;
    uint64_t resident_errors = 0;
    uint64_t resident_nonfinite = 0;
    uint64_t resident_bytes = 0;
    uint64_t resident_stock_bytes = 0;
    double resident_rel_error_max = 0.0;
};

class Engine {
public:
    Engine();
    explicit Engine(const Config & cfg);

    void configure(const Config & cfg);
    bool enabled() const noexcept;
    const Config & config() const noexcept;
    const Stats & stats() const noexcept;

    // Fail-closed global disable (for example unsupported cache layout).
    void disable(const std::string & reason);

    // Records a tensor/shape/layout refusal without mutating data.
    void note_unsupported(const std::string & reason);
    void note_nonhost();
    void note_unsupported_type();
    void note_shape_error();

    // Encodes and decodes `rows x width` row-major f32 values in place through
    // the configured codec. On failure:
    //   strict == false -> leaves `data` untouched, records fallback, returns 0.
    //   strict == true  -> leaves `data` untouched, returns negative error.
    // `head_dim`/`n_heads` are required by PTQ (head_dim * n_heads == width).
    int32_t transform(float * data,
                      uint32_t rows,
                      uint32_t width,
                      uint16_t layer,
                      uint16_t head_dim,
                      uint16_t n_heads,
                      bool is_value,
                      uint32_t stock_elem_bytes);

    // ---- resident storage primitives (KVSEAM v2) ----
    // Encodes `rows x width` row-major f32 values into `wire`. If the codec
    // cannot meet the error budget, is no-gain versus stock bytes, or the
    // input is refused, non-strict mode emits exact stock-format bytes and
    // sets exact_raw=true (counted fallback); strict mode returns negative.
    // `stock_elem_bytes` is 2 (F16) or 4 (F32).
    int32_t encode_block(const float * data,
                         uint32_t rows,
                         uint32_t width,
                         uint16_t layer,
                         uint16_t head_dim,
                         uint16_t n_heads,
                         bool is_value,
                         uint32_t stock_elem_bytes,
                         std::vector<uint8_t> & wire,
                         bool & exact_raw,
                         double & rel_error);

    // Decodes a wire block produced by encode_block into `out` (rows*width).
    // Returns negative on malformed/tampered wire, shape mismatch or
    // non-finite decoded output (fail closed; no partial output guarantee).
    int32_t decode_block(const uint8_t * wire,
                         size_t wire_size,
                         uint32_t rows,
                         uint32_t width,
                         uint16_t layer,
                         uint16_t head_dim,
                         uint16_t n_heads,
                         bool is_value,
                         uint32_t stock_elem_bytes,
                         bool exact_raw,
                         std::vector<float> & out);

    // Resident statistics helpers (called by the llama_kv_cache resident store).
    void resident_note_write(uint64_t cells);
    void resident_note_read(uint64_t rows);
    void resident_note_encode(bool fallback, bool exact_raw, uint64_t cells, double rel);
    void resident_note_decode(uint64_t rows, uint64_t elements);
    void resident_note_error(bool nonfinite, const std::string & reason);
    void resident_set_accounting(uint64_t bytes,
                                 uint64_t stock_bytes,
                                 uint64_t blocks_total,
                                 uint64_t blocks_initialized,
                                 uint64_t raw_blocks);

    const std::string & last_reason() const noexcept;

private:
    int32_t fail(const std::string & reason, bool counted_fallback);

    Config cfg_;
    Stats stats_;
    std::string last_reason_ = "OK";
};

// ---- REC1 recurrent-state chunk codec primitives ----
// Encodes `rows x width` row-major F32 values (one reshaped recurrent-state
// chunk) through `eng` and wraps the resulting codec wire in an RCC1 chunk
// with geometry/codec tags and an FNV-1a digest. `stock_elem_bytes` is
// the original tensor element size (2=F16, 4=F32) used for exact raw
// fallback and no-gain accounting. Returns 0 on success.
int32_t recr_encode_chunk(Engine & eng,
                          const float * data,
                          uint32_t rows,
                          uint32_t width,
                          uint16_t layer,
                          uint32_t stock_elem_bytes,
                          std::vector<uint8_t> & chunk,
                          bool & exact_raw,
                          double & rel_error);

// Validates an RCC1 chunk (magic/version/codec/geometry/layer/element size,
// length bound, header+wire FNV-1a digest) and decodes it with `eng`. Fails
// closed (negative return, out cleared) on any mismatch, digest failure,
// malformed codec wire, shape mismatch or non-finite decoded output.
int32_t recr_decode_chunk(Engine & eng,
                          const uint8_t * chunk,
                          size_t chunk_size,
                          uint32_t rows,
                          uint32_t width,
                          uint16_t layer,
                          uint32_t stock_elem_bytes,
                          std::vector<float> & out);

} // namespace kvseam
} // namespace cyber_llama
