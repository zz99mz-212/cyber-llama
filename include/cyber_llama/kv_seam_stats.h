#pragma once

// Additive internal C++ surface for the opt-in production attention-KV codec
// seam (see include/cyber_llama/kv_cache_seam.hpp). Kept out of include/llama.h
// so the public llama.h header stays byte-identical to the stock tree; only
// in-tree KV/context/tool translation units include this header.

#include "llama.h"

#include <cstdint>

// Populated only by llama_cyber_internal::kv_seam_stats below. All fields are
// zero when the seam is off; enabled==1 only when a valid codec is selected and
// the KV cache layout/type is supported (host F32/F16, non-transposed V).
struct llama_cyber_kv_seam_stats {
    int32_t  enabled;
    int32_t  codec;
    char     codec_name[32];
    char     status[128];
    char     last_reason[128];
    uint64_t transform_calls;
    uint64_t encode_calls;
    uint64_t decode_calls;
    uint64_t fallback_calls;
    uint64_t no_gain_calls;
    uint64_t input_cells;
    uint64_t decoded_elements;
    uint64_t raw_bytes;
    uint64_t stock_bytes;
    uint64_t wire_bytes;
    uint64_t nonfinite_input;
    uint64_t nonfinite_output;
    uint64_t shape_errors;
    uint64_t unsupported_type;
    uint64_t nonhost_buffer;
    uint64_t identity_checks;
    uint64_t identity_mismatches;
    double   rel_error_max;
    double   rel_error_mean;
    double   last_rel_error;

    // Additive resident compressed KV storage fields (KVSEAM v2).
    int32_t  resident;
    uint64_t resident_write_cells;
    uint64_t resident_write_calls;
    uint64_t resident_read_calls;
    uint64_t resident_encode_calls;
    uint64_t resident_decode_calls;
    uint64_t resident_decode_elements;
    uint64_t resident_blocks_total;
    uint64_t resident_blocks_initialized;
    uint64_t resident_raw_blocks;
    uint64_t resident_fallback_calls;
    uint64_t resident_errors;
    uint64_t resident_nonfinite;
    uint64_t resident_bytes;
    uint64_t resident_stock_bytes;
    double   resident_rel_error_max;
};

namespace llama_cyber_internal {

// Copies the opt-in KV-codec seam statistics for `ctx` (the attention KV cache
// in hybrid models included). Returns 0 on success, -1 on null arguments or a
// context without a KV cache (typed zeroed stats with enabled=0).
LLAMA_API int32_t kv_seam_stats(const struct llama_context * ctx,
                                ::llama_cyber_kv_seam_stats * out);

} // namespace llama_cyber_internal
