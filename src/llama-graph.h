#pragma once

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-adapter.h"
#include "cyber_llama/looped_transformer.hpp"
#include "cyber_llama/loop_allocator_runtime_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <memory>
#include <set>
#include <functional>
#include <map>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

struct llama_cparams;
struct llama_layer;

struct llama_memory_context_i;

class llama_kv_cache_context;
class llama_kv_cache_iswa_context;
class llama_memory_recurrent_context;
class llama_memory_hybrid_context;
class llama_memory_hybrid_iswa_context;

// certain models (typically multi-modal) can produce different types of graphs
enum llm_graph_type {
    LLM_GRAPH_TYPE_DEFAULT,
    LLM_GRAPH_TYPE_ENCODER,
    LLM_GRAPH_TYPE_DECODER,
};

enum llm_ffn_op_type {
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
    LLM_NORM_GROUP,
};

// TODO: tmp - need something better to pass the data from the encoder to the decoder
struct llama_cross {
    // the output embeddings from the encoder as a ggml tensor
    // TODO: this needs more work to be correct, for now copy the embeddings data to host memory
    //       ref: https://github.com/ggml-org/llama.cpp/pull/11213#discussion_r1969892524
    //ggml_tensor * t_embd = nullptr;

    int64_t n_embd = 0;
    int64_t n_enc  = 0;

    // embeddings data copied to host memory (tmp)
    std::vector<float> v_embd;

    // needed to construct the cross-attention mask in the decoder
    std::vector<std::set<llama_seq_id>> seq_ids_enc;
};

struct llm_graph_params;

//
// llm_graph_input
//

class llm_graph_input_i {
public:
    llm_graph_input_i() {
        const char * LLAMA_GRAPH_INPUT_DEBUG = getenv("LLAMA_GRAPH_INPUT_DEBUG");
        debug = LLAMA_GRAPH_INPUT_DEBUG ? atoi(LLAMA_GRAPH_INPUT_DEBUG) : 0;
    }

    virtual ~llm_graph_input_i() = default;

    virtual void set_input(const llama_ubatch * ubatch) = 0;

    // return true if the resulting input tensors using the provided graph parameters would be
    //   the same as the previous input tensors that we have currently stored in the object
    virtual bool can_reuse(const llm_graph_params & params) {
        // returning false here by default will prevent from reusing the graph if the check
        //   for the input type has not been implemented yet
        GGML_UNUSED(params);
        return false;
    }
protected:
    // env: LLAMA_GRAPH_INPUT_DEBUG
    int debug = 0;
};

using llm_graph_input_ptr = std::unique_ptr<llm_graph_input_i>;

class llm_graph_input_embd : public llm_graph_input_i {
public:
    llm_graph_input_embd(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens = nullptr; // I32 [n_batch]
    ggml_tensor * embd   = nullptr; // F32 [n_embd, n_batch]

    const int64_t n_embd = 0;
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd) : n_pos_per_embd(n_pos_per_embd) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * pos = nullptr; // I32 [n_batch]

    const uint32_t n_pos_per_embd = 1;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * attn_scale = nullptr; // F32 [n_batch]

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
};

class llm_graph_input_pos_bucket : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket(const llama_hparams & hparams) : hparams(hparams) {}
    virtual ~llm_graph_input_pos_bucket() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_batch, n_batch]

    const llama_hparams hparams;
};

class llm_graph_input_pos_bucket_kv : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket_kv(
            const llama_hparams & hparams,
            const llama_kv_cache_context * mctx) : hparams(hparams), mctx(mctx) {}
    virtual ~llm_graph_input_pos_bucket_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_kv, n_batch]

    const llama_hparams hparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_out_ids : public llm_graph_input_i {
public:
    llm_graph_input_out_ids(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            uint32_t n_outputs) : hparams(hparams), cparams(cparams), n_outputs(n_outputs) {}
    virtual ~llm_graph_input_out_ids() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * out_ids; // I32 [n_outputs]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const uint32_t n_outputs;
};

class llm_graph_input_mean : public llm_graph_input_i {
public:
    llm_graph_input_mean(const llama_cparams & cparams) : cparams(cparams) {}
    virtual ~llm_graph_input_mean() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * mean; // F32 [n_batch, n_batch]

    const llama_cparams cparams;
};

class llm_graph_input_cls : public llm_graph_input_i {
public:
    llm_graph_input_cls(const llama_cparams & cparams, const llm_arch arch) : cparams(cparams), arch(arch) {}
    virtual ~llm_graph_input_cls() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cls; // I32 [n_batch]

    const llama_cparams cparams;
    const llm_arch arch;
};

class llm_graph_input_rs : public llm_graph_input_i {
public:
    llm_graph_input_rs(const llama_memory_recurrent_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_rs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * s_copy;  // I32 [n_rs]

    // views of s_copy, computed once per graph
    // and shared across layers which use build_rs
    ggml_tensor * s_copy_main;   // I32 [n_seqs]
    ggml_tensor * s_copy_extra;  // I32 [n_rs - n_seqs]

    const llama_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;
};

class llm_graph_input_cross_embd : public llm_graph_input_i {
public:
    llm_graph_input_cross_embd(
            const llama_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_cross_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cross_embd; // F32 [n_embd, n_outputs_enc]

    const llama_cross * cross;
};

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    // n_tokens == n_batch
    ggml_tensor * self_kq_mask         = nullptr; // F32 [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //     [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32 [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //     [n_tokens, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;
};

class llm_graph_input_attn_kv : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }
    ggml_tensor * get_v_idxs() const { return self_v_idxs; }

    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    ggml_tensor * self_kq_mask     = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]

    // note: assumes v_rot^2 == I
    ggml_tensor * self_k_rot = nullptr;
    ggml_tensor * self_v_rot = nullptr;

    // note: these have to be copies because in order to be able to reuse a graph, its inputs
    //       need to carry these parameters with them. otherwise, they can point to freed
    //       llm_graph_params from a previous batch, causing stack-use-after-return
    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

// V-less input for the KV cache
// ref: https://github.com/ggml-org/llama.cpp/pull/19067
class llm_graph_input_attn_k : public llm_graph_input_i {
public:
    llm_graph_input_attn_k(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    ggml_tensor * self_kq_mask     = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_attn_kv_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_v_idxs()     const { return self_v_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }
    ggml_tensor * get_v_idxs_swa() const { return self_v_idxs_swa; }

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs_swa = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    ggml_tensor * self_kq_mask         = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]

    ggml_tensor * self_k_rot = nullptr;
    ggml_tensor * self_v_rot = nullptr;

    ggml_tensor * self_k_rot_swa = nullptr;
    ggml_tensor * self_v_rot_swa = nullptr;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

class llm_graph_input_attn_cross : public llm_graph_input_i {
public:
    llm_graph_input_attn_cross(const llama_cross * cross) : cross(cross) {}
    ~llm_graph_input_attn_cross() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * get_kq_mask_cross() const { return cross_kq_mask_cnv; }

    ggml_tensor * cross_kq_mask     = nullptr; // F32 [n_outputs_enc, n_batch, 1, 1]
    ggml_tensor * cross_kq_mask_cnv = nullptr; // F32 [n_outputs_enc, n_batch, 1, 1]

    const llama_cross * cross = nullptr;
};

class llm_graph_input_mem_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_kv * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_k : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_k(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_k> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_k> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_k * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_iswa : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

class llm_graph_input_sampling : public llm_graph_input_i {
public:
    llm_graph_input_sampling(std::map<llama_seq_id, llama_sampler *> samplers) :
        samplers(std::move(samplers)) { }
    virtual ~llm_graph_input_sampling() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::map<llama_seq_id, llama_sampler *> samplers;
};

//
// llm_graph_result
//

// these objects deliver the result from the graph build process back to the llama_context
// note that the input tensors created for the graph are referenced here - the goal is to be able to populate their
//   specific data, by calling the set_inputs() method
// along with the input tensors, the object also provides commonly used outputs tensors, such as logits, embeddings, etc.
//   these are used by the llama_context to extact the relevant data, based on the compute parameters

// callback that allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
using llm_graph_cb = std::function<void(const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il)>;

class llm_graph_result;

struct llm_graph_params {
    llm_arch arch = LLM_ARCH_UNKNOWN;

    llama_hparams hparams;
    llama_cparams cparams;

    llama_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    ggml_backend_sched_t sched;
    ggml_backend_t backend_cpu;

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;

    std::map<llama_seq_id, llama_sampler *> samplers;

    static bool samplers_equal(
          const std::map<llama_seq_id, llama_sampler *> & lhs,
          const std::map<llama_seq_id, llama_sampler *> & rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (const auto & [seq_id, sampler] : lhs) {
            auto it = rhs.find(seq_id);
            if (it == rhs.end() || it->second != sampler) {
                return false;
            }
        }
        return true;
    }

    uint32_t n_outputs;

    llm_graph_cb cb;

    llm_graph_result * res;

    // return true if the "other" params would result in a graph with the same topology as with the current params
    //   having the same topology allows us to reuse the graph in some cases
    bool allow_reuse(const llm_graph_params & other) const {
        // first check the ubatch
        bool can_reuse_ubatch =
            ubatch.equal_seqs() == other.ubatch.equal_seqs() &&
            ubatch.n_tokens     == other.ubatch.n_tokens &&
            ubatch.n_seq_tokens == other.ubatch.n_seq_tokens &&
            ubatch.n_seqs       == other.ubatch.n_seqs &&
            ubatch.n_seqs_unq   == other.ubatch.n_seqs_unq &&
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.embd  && !other.ubatch.embd)
            );

        // when we split the batch using "equal_seqs" we have to verify that the participating sequences are the same
        //   the reason is because the set of attention streams would be different for different sequences
        if (can_reuse_ubatch && ubatch.equal_seqs()) {
            if (!ubatch.data) {
                // if the old ubatch does not own it's data, then we cannot guarantee that it is still alive, and
                //   therefore we cannot perform the sequence id check. normally should never happen
                can_reuse_ubatch = false;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    can_reuse_ubatch &= ubatch.seq_id_unq[s] == other.ubatch.seq_id_unq[s];
                }
            }
        }

        if (!can_reuse_ubatch) {
            return false;
        }

        if (n_outputs != other.n_outputs) {
            return false;
        }

        if (!samplers_equal(samplers, other.samplers)) {
            return false;
        }

        if (samplers.size() > 0) {
            if (!ubatch.data || !other.ubatch.data) {
                return false;
            }

            // check that the outputs are the same for all samplers
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]    != other.ubatch.output[i] ||
                    ubatch.seq_id[i][0] != other.ubatch.seq_id[i][0]) {
                    return false;
                }
            }
        }

        const auto & la = cparams.cyber_loop;
        const auto & lb = other.cparams.cyber_loop;
        const bool same_cyber_loop =
            la.mode             == lb.mode             &&
            la.n_loops          == lb.n_loops          &&
            la.core_start       == lb.core_start       &&
            la.core_end         == lb.core_end         &&
            la.norm_match       == lb.norm_match       &&
            la.hybrid_attn_only == lb.hybrid_attn_only &&
            std::memcmp(&la.alpha_0,     &lb.alpha_0,     sizeof(float)) == 0 &&
            std::memcmp(&la.decay_gamma, &lb.decay_gamma, sizeof(float)) == 0 &&
            cparams.cyber_dola_capture_shallow == other.cparams.cyber_dola_capture_shallow &&
            cparams.cyber_dola_shallow_pass    == other.cparams.cyber_dola_shallow_pass;

        return
            same_cyber_loop     &&
            cparams.embeddings  == other.cparams.embeddings  &&
            cparams.causal_attn == other.cparams.causal_attn &&
            arch  == other.arch  &&
            gtype == other.gtype &&
            cvec  == other.cvec  &&
            loras == other.loras &&
            cross == other.cross;
    }
};

class llm_graph_result {
public:
    llm_graph_result(int64_t max_nodes);

    virtual ~llm_graph_result() = default;

    ggml_tensor * get_inp_tokens()  const { return t_inp_tokens; }
    ggml_tensor * get_logits()      const { return t_logits; }
    ggml_tensor * get_embd()        const { return t_embd; }
    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }
    ggml_tensor * get_cyber_shallow_logits() const { return t_cyber_shallow_logits; }

    ggml_cgraph  * get_gf()  const { return gf; }
    ggml_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;

    void reset();

    void set_inputs(const llama_ubatch * ubatch);
    void set_outputs();

    // try to update the existing graph result using the new graph parameters in order to reuse it
    // this can only be done if we determine that the resulting graph using the new graph parameters
    //   would be identical to the existing graph. in that case, we simply have to update the memory
    //   contexts of the input tensors of the graph and we can reuse it for another computation
    // return true if the graph was updated and can be reused
    bool can_reuse(const llm_graph_params & params);

    llm_graph_input_i * add_input(llm_graph_input_ptr input);

    void set_params(const llm_graph_params & params);

    // important graph nodes
    ggml_tensor * t_inp_tokens  = nullptr;
    ggml_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    ggml_tensor * t_logits      = nullptr;
    ggml_tensor * t_embd        = nullptr;
    ggml_tensor * t_embd_pooled = nullptr;
    // Additive DoLa-on-Loops shallow logits tap (non-ABI). Null unless capture
    // is requested and the looped graph materialized the read-only branch.
    ggml_tensor * t_cyber_shallow_logits = nullptr;
    // Deep lm-head projection before any optional model output transform; the
    // shallow tap is only considered valid if t_logits == t_cyber_deep_proj.
    ggml_tensor * t_cyber_deep_proj      = nullptr;
    // 0 = available, negative typed reasons (see graph builder).
    int32_t       cyber_shallow_status   = -1;

    std::map<llama_seq_id, ggml_tensor*> t_sampled_logits;
    std::map<llama_seq_id, ggml_tensor*> t_candidates;
    std::map<llama_seq_id, ggml_tensor*> t_sampled;
    std::map<llama_seq_id, ggml_tensor*> t_sampled_probs;

    std::vector<llm_graph_input_ptr> inputs;

    ggml_context_ptr ctx_compute;

    // memory buffers used to evaluate the model
    std::vector<uint8_t> buf_compute_meta;

    ggml_cgraph * gf;

    int64_t max_nodes;

private:
    // keep a copy of the previous graph parameters
    // we will use this to determine whether the graph can be reused by comparing them with the new parameters
    // note: these are updated after constructing the new graph
    llm_graph_params params;

    // env: LLAMA_GRAPH_RESULT_DEBUG
    int debug = 0;
};

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

//
// llm_graph_context
//

// used in build_rs to properly order writes and avoid unnecessary copies
using llm_graph_get_rows_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * states, ggml_tensor * ids)>;

struct llm_graph_qkv {
    ggml_tensor * q; // [n_embd_head, n_head,    n_tokens]
    ggml_tensor * k; // [n_embd_head, n_head_kv, n_tokens]
    ggml_tensor * v; // [n_embd_head, n_head_kv, n_tokens]
};

struct llm_graph_context {
    const llm_arch arch;

    const llama_hparams & hparams;
    const llama_cparams & cparams;
    const llama_ubatch  & ubatch;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int64_t n_tokens;
    const int64_t n_outputs;
    const int32_t n_ctx_orig; // yarn

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;

    ggml_backend_sched_t sched;

    ggml_backend_t backend_cpu; // TODO: needed by build_attn_mha, figure out a way to remove?

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;

    std::map<llama_seq_id, llama_sampler *> samplers;

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    ggml_context * ctx0 = nullptr;
    ggml_cgraph  * gf   = nullptr;

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context() = default;

    void cb(ggml_tensor * cur, const char * name, int il) const;

    //
    // common
    //

    ggml_tensor * build_cvec(
             ggml_tensor * cur,
                     int   il) const;

    bool cyber_loop_active() const;
    bool cyber_loop_bounds(int & cs, int & ce) const;
    ggml_tensor * cyber_loop_mix_pass(ggml_tensor * h_anchor, ggml_tensor * h_pass, int pass_idx) const;

    // P2-A4 opt-in per-layer runtime depth plan (env CYBER_LLAMA_LOOP_DEPTH_PLAN).
    // Default off (env unset): cyber_loop_per_layer_active() is false and the
    // model builders follow the unchanged global loop/static path.
    const cyber_llama::loop_alloc::RuntimeLayerPlan & cyber_loop_per_layer_plan() const;
    bool    cyber_loop_per_layer_active() const;
    int32_t cyber_loop_layer_depth(int layer) const;
    int32_t cyber_loop_layer_mode(int layer) const;
    // Per-layer iteration helper: applies build_fn(h_in, commit_state) exactly
    // depth[layer] times (1 when the plan is inactive), committing persistent
    // state only on the final iteration of that layer. Anchored mode blends
    // each result with that layer's input anchor using weight_b = 0.75
    // (h <- 0.75*F(h) + 0.25*h_anchor), matching the allocator semantics.
    template <typename BuildFn>
    ggml_tensor * cyber_loop_apply_layer(int layer, ggml_tensor * h_in, BuildFn && build_fn) const {
        if (!cyber_loop_per_layer_active()) {
            cyber_loop_current_pass_  = 0;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = true;
            cyber_loop_commit_state_  = true;
            return build_fn(h_in, true);
        }
        const int32_t depth = cyber_loop_layer_depth(layer);
        const int32_t mode  = cyber_loop_layer_mode(layer);
        ggml_tensor * h = h_in;
        ggml_tensor * anchor = h_in;
        for (int32_t it = 0; it < depth; ++it) {
            const bool is_final = (it == depth - 1);
            cyber_loop_current_pass_  = it;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = is_final;
            cyber_loop_commit_state_  = is_final;
            const bool prev_rs = cyber_loop_rs_commit_state();
            cyber_loop_set_rs_commit_state(is_final);
            ggml_tensor * f = build_fn(h, is_final);
            cyber_loop_set_rs_commit_state(prev_rs);
            if (mode == static_cast<int32_t>(cyber_llama::loop_alloc::LayerMode::Anchored)) {
                f = cyber_loop_convex_blend(anchor, f, 0.75f);
            }
            h = f;
        }
        cyber_loop_current_pass_  = 0;
        cyber_loop_current_stage_ = 0;
        cyber_loop_current_final_ = true;
        cyber_loop_commit_state_  = true;
        return h;
    }

    // Loop evaluation context (updated by cyber_loop_run around each core
    // evaluation). Model builders MUST gate recurrent/conv/SSM state writes on
    // cyber_loop_commit_state(); attention KV cpy writes are in-place and the
    // last (final) evaluation is appended last in graph order, so the final
    // committed K/V is from the final evaluation. `cyber_loop_current_pass()`
    // and `cyber_loop_current_stage()` (0 = first eval, 1 = midpoint eval for
    // mode 2, 0..3 = RK4 stages for mode 4) are exposed for hybrid builders
    // such as LFM2.
    mutable bool    cyber_loop_commit_state_ = true;
    mutable bool    cyber_per_layer_plan_checked_ = false;
    mutable cyber_llama::loop_alloc::RuntimeLayerPlan cyber_per_layer_plan_;
    mutable int32_t cyber_loop_current_pass_ = 0;
    mutable int32_t cyber_loop_current_stage_ = 0;
    mutable bool    cyber_loop_current_final_ = true;
    // Gating flag for recurrent state writes performed inside build_rs().
    // Builders that own recurrent/SSM layers set this to commit_state around
    // each core evaluation so intermediate loop stages do not persist cache
    // maintenance writes (zero-row / extra-row copies). Defaults to true and
    // is left untouched by builders that do not opt in.
    mutable bool    cyber_loop_rs_commit_state_ = true;

    // DoLa-on-Loops shallow-pass tap state (graph-build-local). The shallow
    // hidden state is captured after cyber_dola_shallow_pass loop passes and
    // projected through a read-only copy of the final norm + lm_head. No
    // cache/recurrent state writes are added or reordered by the tap.
    mutable ggml_tensor * cyber_loop_shallow_h_               = nullptr;
    mutable ggml_tensor * cyber_loop_out_ids_                 = nullptr;
    mutable ggml_tensor * cyber_loop_output_normed_deep_      = nullptr;
    mutable ggml_tensor * cyber_loop_output_normed_shallow_   = nullptr;

    bool    cyber_loop_commit_state() const noexcept { return cyber_loop_commit_state_; }
    bool    cyber_loop_rs_commit_state() const noexcept { return cyber_loop_rs_commit_state_; }
    void    cyber_loop_set_rs_commit_state(bool commit) const noexcept { cyber_loop_rs_commit_state_ = commit; }

    // Norm-match gate: cparams.cyber_loop.norm_match is the config default
    // (default false; measured worse for integrator modes when on);
    // CYBER_LLAMA_LOOP_NORM_MATCH=0/1 is an explicit env override for tests.
    // When enabled it applies from pass 1 onward only
    // (cyber_llama::loop::loop_norm_match_applies).
    bool cyber_loop_norm_match() const;

    // Bounded loop KV telemetry (INV-42-4 / REQ-42-04). Records the last
    // evaluated budget and throws the typed RED/NODATA reason when enforce is
    // true and the ratio exceeds kLoopKvMaxRatio (1.25).
    cyber_llama::loop::LoopKvBudget cyber_loop_kv_budget(
            uint64_t kv_bytes_base,
            uint64_t kv_bytes_looped,
            bool     enforce = true) const;
    // Estimates KV bytes for one cache and enforces the 1.25x loop budget.
    // No-op when looping is off. Called from every build_attn() overload.
    void cyber_loop_kv_check(const llama_kv_cache_context * kv) const;
    cyber_llama::loop::LoopKvBudget cyber_loop_last_kv_budget() const noexcept {
        return cyber_loop_kv_budget_last_;
    }
    uint64_t cyber_loop_kv_bytes_base() const noexcept {
        return cyber_loop_kv_budget_last_.kv_bytes_base;
    }
    uint64_t cyber_loop_kv_bytes_looped() const noexcept {
        return cyber_loop_kv_budget_last_.kv_bytes_looped;
    }
    double cyber_loop_kv_ratio() const noexcept {
        return cyber_loop_kv_budget_last_.ratio;
    }
    mutable cyber_llama::loop::LoopKvBudget cyber_loop_kv_budget_last_{};
    // Snapshot/restore helpers for state slices written by layer builders that
    // cannot be gated directly (e.g. Mamba2 via build_mamba2_layer()). The
    // snapshot is expanded before the core evaluation and the restore is
    // appended after it, so intermediate Heun evaluations read the prior
    // state but leave the persistent cache unchanged.
    ggml_tensor * cyber_loop_snapshot_state(ggml_tensor * state_view) const;
    void          cyber_loop_restore_state(ggml_tensor * state_view, ggml_tensor * snapshot) const;
    int32_t cyber_loop_current_pass() const noexcept { return cyber_loop_current_pass_; }
    int32_t cyber_loop_current_stage() const noexcept { return cyber_loop_current_stage_; }
    bool    cyber_loop_final_evaluation() const noexcept { return cyber_loop_current_final_; }

    float cyber_loop_step_alpha(int pass_idx) const;
    ggml_tensor * cyber_loop_match_to_anchor(
            ggml_tensor * h_anchor, ggml_tensor * h_pass) const;
    ggml_tensor * cyber_loop_convex_blend(
            ggml_tensor * h_a, ggml_tensor * h_b, float weight_b) const;
    ggml_tensor * cyber_loop_heun_residual_update(
            ggml_tensor * h_prev, ggml_tensor * h_mid, ggml_tensor * f_mid, float alpha_p) const;
    // Mode 4 explicit RK4: bounded affine stage update
    //   out = h_base + clamp(weight, 0, 1) * residual
    // and final weighted residual combination
    //   h_prev + (s/6) * (k1 + 2*k2 + 2*k3 + k4).
    // All coefficients are finite and non-negative for s in [0.01, 1].
    ggml_tensor * cyber_loop_rk4_stage_update(
            ggml_tensor * h_base, ggml_tensor * residual, float weight) const;
    ggml_tensor * cyber_loop_rk4_residual_update(
            ggml_tensor * h_prev, ggml_tensor * k1, ggml_tensor * k2,
            ggml_tensor * k3, ggml_tensor * k4, float alpha_p) const;
    // Mode 3 heavy-ball velocity: v_next = mu*v_prev + s*(f_cur - h_prev) with
    // mu = accelerated_momentum(decay_gamma) in [0, 0.9] and s in [0.01, 1].
    ggml_tensor * cyber_loop_velocity_update(
            ggml_tensor * h_prev, ggml_tensor * v_prev, ggml_tensor * f_cur,
            float alpha_p, float decay_gamma) const;
    // Mode 3 velocity trust region, per row:
    //   v' = v * clamp(kAcceleratedMaxVelocityRatio * (rms(h) + rms(f)) / rms(v), 0, 1)
    // Uses only Vulkan-native ggml ops (sqr/mean/scale_bias/sqrt/add/div/scale/
    // clamp/repeat/mul) and keeps a bounded F from producing an unbounded step.
    ggml_tensor * cyber_loop_bound_velocity(
            ggml_tensor * h_prev, ggml_tensor * f_cur, ggml_tensor * v_next) const;

    // v3 output selection (cyber_loop_v3_params; env-only, opt-in). Both
    // selectors only combine committing evaluations that were already
    // computed: they never change an iterate, a state write or a KV write.
    //
    // Ensemble: acc_p = sum_{i<=p} eval_i; finalize divides by the number of
    // passes, i.e. the returned hidden state is the mean of the per-pass
    // committing evaluations (Polyak-style iterate average).
    ggml_tensor * cyber_loop_ensemble_add(ggml_tensor * acc, ggml_tensor * eval) const;
    ggml_tensor * cyber_loop_ensemble_finalize(ggml_tensor * acc, int32_t n) const;
    // Per-row energy gate [1, n_tokens]: 1 iff mean((f_cand-h_cand)^2) is
    // strictly lower than mean((f_ref-h_ref)^2), else 0. Non-finite -> 0
    // (keep the reference, fail closed).
    ggml_tensor * cyber_loop_energy_gate(
            ggml_tensor * h_ref, ggml_tensor * f_ref,
            ggml_tensor * h_cand, ggml_tensor * f_cand) const;
    // Per-row selection: out = reference + gate * (candidate - reference),
    // with gate broadcast over the hidden dimension.
    ggml_tensor * cyber_loop_select_rows(
            ggml_tensor * reference, ggml_tensor * candidate, ggml_tensor * gate) const;

    // Centralized loop runner used by every loop-capable model builder.
    // build_core(h_in, commit_state) must build the full core layer range
    // [cs, ce) for the given input hidden state and return the resulting
    // hidden state. commit_state is true ONLY on the final core evaluation
    // (mode 1/3: last pass; mode 2: stage 1 of the last pass; mode 4: stage 3
    // of the last pass). Intermediate evaluations must not persist
    // recurrent/conv/SSM state.
    //
    // Output contract: the value returned by the loop is the committing
    // evaluation itself (cyber_llama::loop::loop_output_stage), so the hidden
    // state handed to the rest of the model and the persisted recurrent state
    // come from the same evaluation, and the output is always an evaluation of
    // F rather than an affine iterate. As alpha_p -> 0 the stage input
    // converges to h_anchor, so the output converges to F(h_anchor) - the
    // baseline single-traversal core output - for every mode. Pass 0 never
    // applies the anchor RMS norm match.
    template <typename BuildCore>
    ggml_tensor * cyber_loop_run(ggml_tensor * h_anchor, BuildCore && build_core) const {
        cyber_loop_shallow_h_ = nullptr;
        if (cparams.cyber_dola_capture_shallow && res) {
            res->cyber_shallow_status = -2; // capture requested, not materialized yet
        }
        if (!cyber_loop_active()) {
            cyber_loop_current_pass_  = 0;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = true;
            cyber_loop_commit_state_  = true;
            return build_core(h_anchor, true);
        }

        const int32_t mode = cparams.cyber_loop.mode;
        const int32_t n_loops = std::max(1, std::min(8, cparams.cyber_loop.n_loops));
        const int32_t shallow_pass = cparams.cyber_dola_shallow_pass;
        const bool capture_shallow = cparams.cyber_dola_capture_shallow &&
                shallow_pass >= 1 && shallow_pass < n_loops;

        const bool use_ensemble = cparams.cyber_loop_v3.ensemble_mean;
        const bool use_fallback = cparams.cyber_loop_v3.energy_fallback;

        if (mode == static_cast<int32_t>(cyber_llama::loop::LoopMode::ANCHORED_BANACH_CORE)) {
            ggml_tensor * h_cur = h_anchor;
            ggml_tensor * ens = nullptr;        // v3 ensemble accumulator
            ggml_tensor * f_first = nullptr;    // first committing evaluation
            ggml_tensor * h_first = h_anchor;   // its input (the anchor)
            ggml_tensor * h_last  = nullptr;    // final committing evaluation input
            for (int pass = 0; pass < n_loops; ++pass) {
                ggml_tensor * h_in = (pass == 0)
                        ? h_cur
                        : cyber_loop_mix_pass(h_anchor, h_cur, pass);
                const bool is_final = cyber_llama::loop::loop_should_commit_state(
                        mode, n_loops, pass, 0);
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = 0;
                cyber_loop_current_final_ = (pass == n_loops - 1);
                cyber_loop_commit_state_  = is_final;
                h_cur = build_core(h_in, is_final);
                if (f_first == nullptr) {
                    f_first = h_cur;
                    h_first = h_in;
                }
                h_last = h_in;
                if (use_ensemble) {
                    ens = cyber_loop_ensemble_add(ens, h_cur);
                }
                if (capture_shallow && pass == shallow_pass - 1) {
                    cyber_loop_shallow_h_ = h_cur;
                    if (res) {
                        res->cyber_shallow_status = -3; // hidden captured, head pending
                    }
                }
            }
            cyber_loop_current_pass_  = 0;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = true;
            cyber_loop_commit_state_  = true;
            ggml_tensor * out = use_ensemble ? cyber_loop_ensemble_finalize(ens, n_loops) : h_cur;
            if (use_fallback && f_first != nullptr && h_last != nullptr) {
                ggml_tensor * gate = cyber_loop_energy_gate(h_first, f_first, h_last, h_cur);
                out = cyber_loop_select_rows(f_first, out, gate);
            }
            return out;
        }

        // ACCELERATED_FIXED_POINT (mode 3): one core evaluation per pass with a
        // heavy-ball/Nesterov velocity on the residual r_k = F(h_k) - h_k:
        //   v_{k+1} = mu * v_k + s_k * r_k,   h_{k+1} = h_k + v_{k+1}
        // v_0 = 0, s_k = pass_alpha(...) in [0.01, 1], mu in [0, 0.9]. The
        // velocity is projected onto a per-row trust region so the iterate is
        // bounded. Only the final pass commits persistent state (stage 0).
        // Classical CPU/GGML numeric integration; no quantum/physical claim.
        if (mode == static_cast<int32_t>(cyber_llama::loop::LoopMode::ACCELERATED_FIXED_POINT)) {
            ggml_tensor * h_cur = h_anchor;
            ggml_tensor * v_cur = ggml_scale(ctx0, h_anchor, 0.0f); // v_0 = 0
            ggml_tensor * f_out = nullptr; // committing evaluation of the final pass
            ggml_tensor * ens = nullptr;   // v3 ensemble accumulator
            ggml_tensor * f_first = nullptr;
            ggml_tensor * h_first = h_anchor;
            ggml_tensor * h_last  = nullptr;
            for (int pass = 0; pass < n_loops; ++pass) {
                const float alpha_p = cyber_loop_step_alpha(pass + 1);
                const bool is_final = cyber_llama::loop::loop_should_commit_state(
                        mode, n_loops, pass, 0);
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = 0;
                cyber_loop_current_final_ = (pass == n_loops - 1);
                cyber_loop_commit_state_  = is_final;
                ggml_tensor * f_cur = build_core(h_cur, is_final);
                if (cyber_llama::loop::loop_norm_match_applies(pass) && cyber_loop_norm_match()) {
                    f_cur = cyber_loop_match_to_anchor(h_anchor, f_cur);
                }
                if (f_first == nullptr) {
                    f_first = f_cur;
                    h_first = h_cur;
                }
                h_last = h_cur;
                if (use_ensemble) {
                    ens = cyber_loop_ensemble_add(ens, f_cur);
                }
                ggml_tensor * v_next = cyber_loop_velocity_update(
                        h_cur, v_cur, f_cur, alpha_p, cparams.cyber_loop.decay_gamma);
                v_next = cyber_loop_bound_velocity(h_cur, f_cur, v_next);
                h_cur = ggml_add(ctx0, h_cur, v_next);
                v_cur = v_next;
                f_out = f_cur;
                if (capture_shallow && pass == shallow_pass - 1) {
                    cyber_loop_shallow_h_ = f_cur;
                    if (res) {
                        res->cyber_shallow_status = -3; // hidden captured, head pending
                    }
                }
            }
            cyber_loop_current_pass_  = 0;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = true;
            cyber_loop_commit_state_  = true;
            // Output = committing evaluation (stage 0 of the final pass), never
            // the post-update iterate: state and returned hidden state agree and
            // alpha -> 0 converges to the baseline F(h_anchor).
            ggml_tensor * out = f_out != nullptr ? f_out : h_cur;
            if (use_ensemble) {
                out = cyber_loop_ensemble_finalize(ens, n_loops);
            }
            if (use_fallback && f_first != nullptr && h_last != nullptr && f_out != nullptr) {
                ggml_tensor * gate = cyber_loop_energy_gate(h_first, f_first, h_last, f_out);
                out = cyber_loop_select_rows(f_first, out, gate);
            }
            return out;
        }

        // RK4_RESIDUAL (mode 4): explicit classical RK4 integration of
        //   dh/ds = F(h) - h
        // with s = pass_alpha(...) in [0.01, 1] and four core evaluations per
        // pass:
        //   k1 = F(h) - h,   ki = F(h + w_i*k_{i-1}) - (h + w_i*k_{i-1})
        //   h_next = h + (s/6) * (k1 + 2*k2 + 2*k3 + k4)
        // with w_2 = w_3 = 0.5*s and w_4 = s. Optional norm_match is applied
        // to core evaluations from pass 1 onward (never to the pass-0 baseline
        // evaluation), matching modes 1-3. Stages 0..2 are read-only
        // (commit_state = false) on every pass; only stage 3 of the final pass
        // commits persistent recurrent/conv/SSM state. Shallow/DoLa capture
        // happens at the full-pass boundary. The loop output is the committing
        // stage-3 evaluation of the final pass.
        if (mode == static_cast<int32_t>(cyber_llama::loop::LoopMode::RK4_RESIDUAL)) {
            ggml_tensor * h_cur = h_anchor;
            ggml_tensor * f_out = nullptr; // committing evaluation of the final pass
            ggml_tensor * ens = nullptr;   // v3 ensemble accumulator
            ggml_tensor * f_first = nullptr;
            ggml_tensor * h_first = h_anchor;
            ggml_tensor * h_last  = nullptr;
            for (int pass = 0; pass < n_loops; ++pass) {
                const float alpha_p = cyber_loop_step_alpha(pass + 1);
                const float s = cyber_llama::loop::rk4_residual_weights(alpha_p).s;
                const float half_s = 0.5f * s;
                const bool apply_norm_match =
                        cyber_llama::loop::loop_norm_match_applies(pass) && cyber_loop_norm_match();

                // Stage 0: k1 = F(h) - h.
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = 0;
                cyber_loop_current_final_ = false;
                cyber_loop_commit_state_  = false;
                ggml_tensor * f1 = build_core(h_cur, false);
                if (apply_norm_match) {
                    f1 = cyber_loop_match_to_anchor(h_anchor, f1);
                }
                ggml_tensor * k1 = ggml_sub(ctx0, f1, h_cur);
                ggml_tensor * h2 = cyber_loop_rk4_stage_update(h_cur, k1, half_s);

                // Stage 1: k2 = F(h + 0.5*s*k1) - (h + 0.5*s*k1).
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = 1;
                cyber_loop_current_final_ = false;
                cyber_loop_commit_state_  = false;
                ggml_tensor * f2 = build_core(h2, false);
                if (apply_norm_match) {
                    f2 = cyber_loop_match_to_anchor(h_anchor, f2);
                }
                ggml_tensor * k2 = ggml_sub(ctx0, f2, h2);
                ggml_tensor * h3 = cyber_loop_rk4_stage_update(h_cur, k2, half_s);

                // Stage 2: k3 = F(h + 0.5*s*k2) - (h + 0.5*s*k2).
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = 2;
                cyber_loop_current_final_ = false;
                cyber_loop_commit_state_  = false;
                ggml_tensor * f3 = build_core(h3, false);
                if (apply_norm_match) {
                    f3 = cyber_loop_match_to_anchor(h_anchor, f3);
                }
                ggml_tensor * k3 = ggml_sub(ctx0, f3, h3);
                ggml_tensor * h4 = cyber_loop_rk4_stage_update(h_cur, k3, s);

                // Stage 3: k4 = F(h + s*k3) - (h + s*k3). Final stage of the
                // pass; commits persistent state only on the final pass.
                const bool is_final = cyber_llama::loop::loop_should_commit_state(
                        mode, n_loops, pass, cyber_llama::loop::kRk4FinalStage);
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = cyber_llama::loop::kRk4FinalStage;
                cyber_loop_current_final_ = (pass == n_loops - 1);
                cyber_loop_commit_state_  = is_final;
                ggml_tensor * f4 = build_core(h4, is_final);
                if (apply_norm_match) {
                    f4 = cyber_loop_match_to_anchor(h_anchor, f4);
                }
                ggml_tensor * k4 = ggml_sub(ctx0, f4, h4);
                h_cur = cyber_loop_rk4_residual_update(h_cur, k1, k2, k3, k4, alpha_p);
                f_out = f4;
                if (f_first == nullptr) {
                    f_first = f4;
                    h_first = h4;
                }
                h_last = h4;
                if (use_ensemble) {
                    ens = cyber_loop_ensemble_add(ens, f4);
                }

                if (capture_shallow && pass == shallow_pass - 1) {
                    cyber_loop_shallow_h_ = f4;
                    if (res) {
                        res->cyber_shallow_status = -3; // hidden captured, head pending
                    }
                }
            }
            cyber_loop_current_pass_  = 0;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = true;
            cyber_loop_commit_state_  = true;
            // Output = committing evaluation (stage 3 of the final pass).
            ggml_tensor * out = f_out != nullptr ? f_out : h_cur;
            if (use_ensemble) {
                out = cyber_loop_ensemble_finalize(ens, n_loops);
            }
            if (use_fallback && f_first != nullptr && h_last != nullptr && f_out != nullptr) {
                ggml_tensor * gate = cyber_loop_energy_gate(h_first, f_first, h_last, f_out);
                out = cyber_loop_select_rows(f_first, out, gate);
            }
            return out;
        }

        // ADAPTIVE_TRUST_REGION (mode 5, v2): one core evaluation per pass with
        // a derivative-free trust-region controller on the residual energy
        //     e_p = mean((F(h_p) - h_p)^2)                        (per row)
        //     rho_p = (e_{p-1} - e_p) / ((2 w_p - w_p^2) e_{p-1} + eps)
        //     w_{p+1} = clamp(w_p * clamp(0.5 + rho_p, 0.5, 1.5), w_min, s_{p+1})
        //     h_{p+1} = h_p + w_{p+1} (F(h_p) - h_p)  [+ gated Aitken delta^2]
        // and an optional Aitken delta^2 extrapolation with a per-row trust cap
        // and a rollback gate g_p = clamp(rho_p, 0, 1). Only the final pass
        // commits persistent state (stage 0). The returned hidden state is the
        // committing evaluation F(h_{n-1}), so F(h*) = h* is preserved exactly
        // and the alpha -> 0 limit is the baseline F(h_anchor). Classical
        // CPU/GGML numeric algorithm; no quantum or speedup claim.
        if (mode == static_cast<int32_t>(cyber_llama::loop::LoopMode::ADAPTIVE_TRUST_REGION)) {
            const float eps = std::max(1e-6f, norm_rms_eps);
            const float w_min = cparams.cyber_loop_v2.w_min;
            const float kappa = cparams.cyber_loop_v2.kappa;
            const bool  use_trust    = cparams.cyber_loop_v2.trust;
            const bool  use_aitken   = cparams.cyber_loop_v2.aitken;
            const bool  use_rollback = cparams.cyber_loop_v2.rollback;
            const float wmax_env = std::max(0.001f, std::min(0.5f, w_min));

            auto row_energy = [&](ggml_tensor * x) -> ggml_tensor * {
                // mean over the hidden dimension: [1, n_tokens, ...]
                return ggml_mean(ctx0, ggml_sqr(ctx0, x));
            };
            auto row_rms = [&](ggml_tensor * x) -> ggml_tensor * {
                ggml_tensor * m = row_energy(x);
                return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, m, 1.0f, eps));
            };
            auto const_like = [&](ggml_tensor * like, float v) -> ggml_tensor * {
                return ggml_scale_bias(ctx0, like, 0.0f, v);
            };

            ggml_tensor * h_cur   = h_anchor;
            ggml_tensor * h_prev1 = h_anchor;
            ggml_tensor * h_prev2 = h_anchor;
            ggml_tensor * e_prev  = nullptr;
            ggml_tensor * w_cur   = nullptr;
            ggml_tensor * f_out   = nullptr;
            // Best-energy iterate seen so far (divergence rollback). Used as
            // the final committing pass input once at least two energies have
            // been measured (pass >= 2), so n_loops <= 2 is unchanged.
            ggml_tensor * h_best  = h_anchor;
            ggml_tensor * e_best  = nullptr;
            ggml_tensor * ens     = nullptr; // v3 ensemble accumulator
            ggml_tensor * f_first = nullptr;
            ggml_tensor * h_first = h_anchor;
            ggml_tensor * h_last  = nullptr;

            for (int pass = 0; pass < n_loops; ++pass) {
                const float s = cyber_loop_step_alpha(pass + 1);
                if (use_rollback && pass >= 2 && pass == n_loops - 1 && e_best != nullptr) {
                    // The committing evaluation runs at the iterate with the
                    // lowest measured energy, never at a worse one.
                    h_cur = h_best;
                }
                const bool is_final = cyber_llama::loop::loop_should_commit_state(
                        mode, n_loops, pass, 0);
                cyber_loop_current_pass_  = pass;
                cyber_loop_current_stage_ = 0;
                cyber_loop_current_final_ = (pass == n_loops - 1);
                cyber_loop_commit_state_  = is_final;
                ggml_tensor * h_eval = h_cur;
                ggml_tensor * f_cur = build_core(h_cur, is_final);
                if (cyber_llama::loop::loop_norm_match_applies(pass) && cyber_loop_norm_match()) {
                    f_cur = cyber_loop_match_to_anchor(h_anchor, f_cur);
                }
                if (f_first == nullptr) {
                    f_first = f_cur;
                    h_first = h_eval;
                }
                h_last = h_eval;
                if (use_ensemble) {
                    ens = cyber_loop_ensemble_add(ens, f_cur);
                }
                ggml_tensor * r     = ggml_sub(ctx0, f_cur, h_cur);
                ggml_tensor * e_cur = row_energy(r);

                // Best-so-far rollback bookkeeping: per-row mask
                //   blend = step(e_best - e_cur)  (1 iff strictly lower energy)
                //   h_best += blend (h_cur - h_best)
                //   e_best += blend (e_cur - e_best)
                if (use_rollback) {
                    if (e_best == nullptr) {
                        h_best = h_cur;
                        e_best = e_cur;
                    } else {
                        ggml_tensor * blend = ggml_step(
                                ctx0, ggml_sub(ctx0, e_best, e_cur));
                        h_best = ggml_add(
                                ctx0, h_best,
                                ggml_mul(
                                        ctx0,
                                        ggml_sub(ctx0, h_cur, h_best),
                                        ggml_repeat(ctx0, blend, h_best)));
                        e_best = ggml_add(
                                ctx0, e_best,
                                ggml_mul(
                                        ctx0,
                                        ggml_sub(ctx0, e_cur, e_best),
                                        ggml_repeat(ctx0, blend, e_best)));
                    }
                }

                ggml_tensor * gate   = const_like(e_cur, 1.0f);
                ggml_tensor * w_next = const_like(e_cur, s);
                if (e_prev != nullptr && use_trust) {
                    // pred = (2 w - w^2) e_prev  >= 0 for w in [0, 1]
                    ggml_tensor * w2   = ggml_mul(ctx0, w_cur, w_cur);
                    ggml_tensor * lin  = ggml_sub(ctx0, ggml_scale(ctx0, w_cur, 2.0f), w2);
                    ggml_tensor * pred = ggml_mul(ctx0, lin, e_prev);
                    ggml_tensor * num  = ggml_sub(ctx0, e_prev, e_cur);
                    // Ratio-denominator epsilon matches the reference
                    // (kV2DefaultEps); the RMS terms keep the graph eps.
                    ggml_tensor * den  = ggml_scale_bias(
                            ctx0, pred, 1.0f, cyber_llama::loop::kV2DefaultEps);
                    // Bounded report; the controller only consumes the
                    // acceptance band and the [0, 1] rollback gate.
                    ggml_tensor * rho  = ggml_clamp(
                            ctx0, ggml_div(ctx0, num, den), -1.0e4f, 1.0e4f);
                    gate = ggml_clamp(ctx0, rho, 0.0f, 1.0f);
                    // w_next = clamp(w * clamp(0.5 + rho, 0.5, 1.5), w_min, s)
                    ggml_tensor * factor = ggml_clamp(
                            ctx0, ggml_scale_bias(ctx0, rho, 1.0f, 0.5f), 0.5f, 1.5f);
                    // The pass-schedule bound always wins over the floor:
                    // w in [min(w_min, s), s] keeps the alpha -> 0 limit.
                    const float wfloor = std::min(wmax_env, s);
                    w_next = ggml_clamp(
                            ctx0, ggml_mul(ctx0, w_cur, factor), wfloor, s);
                }

                ggml_tensor * h_next = ggml_add(
                        ctx0, h_cur,
                        ggml_mul(ctx0, r, ggml_repeat(ctx0, w_next, r)));

                if (use_aitken && pass >= 2) {
                    // Aitken delta^2: h* = h_{p-2} - d1^2 / (d2 - d1).
                    ggml_tensor * d1   = ggml_sub(ctx0, h_prev1, h_prev2);
                    ggml_tensor * d2   = ggml_sub(ctx0, h_cur, h_prev1);
                    ggml_tensor * den0 = ggml_sub(ctx0, d2, d1);
                    ggml_tensor * absd = ggml_abs(ctx0, den0);
                    // Lift a near-zero denominator to 1e-6; the correction is
                    // trust-capped below so the exact lift value cannot
                    // produce an unbounded step.
                    ggml_tensor * tiny = ggml_step(
                            ctx0, ggml_scale_bias(ctx0, absd, -1.0f, 1e-6f));
                    ggml_tensor * den  = ggml_add(
                            ctx0, den0, ggml_scale(ctx0, tiny, 1e-6f));
                    ggml_tensor * hstar = ggml_sub(
                            ctx0, h_prev2,
                            ggml_div(ctx0, ggml_mul(ctx0, d1, d1), den));
                    ggml_tensor * corr = ggml_sub(ctx0, hstar, h_cur);
                    // Per-row cap ||corr|| <= kappa * s * rms(r), then the
                    // rollback gate clamp(rho, 0, 1) (0 when energy grew).
                    ggml_tensor * ratio = ggml_div(ctx0, row_rms(r), row_rms(corr));
                    ratio = ggml_scale(ctx0, ratio, kappa * s);
                    ratio = ggml_clamp(ctx0, ratio, 0.0f, 1.0f);
                    ggml_tensor * corr_c = ggml_mul(
                            ctx0, corr, ggml_repeat(ctx0, ratio, corr));
                    // Descent-alignment rollback: keep only the component whose
                    // cosine with the residual direction is non-negative. A
                    // non-geometric sequence can make the raw Aitken
                    // extrapolation point backwards; that correction is
                    // rejected instead of trusted.
                    ggml_tensor * dot = ggml_mean(
                            ctx0, ggml_mul(ctx0, corr_c, r));
                    ggml_tensor * align = ggml_div(
                            ctx0, dot,
                            ggml_scale_bias(
                                    ctx0,
                                    ggml_mul(ctx0, row_rms(corr_c), row_rms(r)),
                                    1.0f, eps));
                    align = ggml_clamp(ctx0, align, 0.0f, 1.0f);
                    corr_c = ggml_mul(
                            ctx0, corr_c, ggml_repeat(ctx0, align, corr_c));
                    corr_c = ggml_mul(
                            ctx0, corr_c, ggml_repeat(ctx0, gate, corr_c));
                    h_next = ggml_add(ctx0, h_next, corr_c);
                }

                h_prev2 = h_prev1;
                h_prev1 = h_cur;
                h_cur   = h_next;
                e_prev  = e_cur;
                w_cur   = w_next;
                f_out   = f_cur;
                if (capture_shallow && pass == shallow_pass - 1) {
                    cyber_loop_shallow_h_ = f_cur;
                    if (res) {
                        res->cyber_shallow_status = -3; // hidden captured, head pending
                    }
                }
            }
            cyber_loop_current_pass_  = 0;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = true;
            cyber_loop_commit_state_  = true;
            // Output = committing evaluation (stage 0 of the final pass).
            ggml_tensor * out = f_out != nullptr ? f_out : h_cur;
            if (use_ensemble) {
                out = cyber_loop_ensemble_finalize(ens, n_loops);
            }
            if (use_fallback && f_first != nullptr && h_last != nullptr && f_out != nullptr) {
                ggml_tensor * gate = cyber_loop_energy_gate(h_first, f_first, h_last, f_out);
                out = cyber_loop_select_rows(f_first, out, gate);
            }
            return out;
        }

        // HEUN_RK2_MIDPOINT (mode 2): two core evaluations per pass.
        ggml_tensor * h_cur = h_anchor;
        ggml_tensor * f_out = nullptr; // committing evaluation of the final pass
        ggml_tensor * ens = nullptr;   // v3 ensemble accumulator
        ggml_tensor * f_first = nullptr;
        ggml_tensor * h_first = h_anchor;
        ggml_tensor * h_last  = nullptr;
        for (int pass = 0; pass < n_loops; ++pass) {
            const float alpha_p = cyber_loop_step_alpha(pass + 1);
            const bool apply_norm_match =
                    cyber_llama::loop::loop_norm_match_applies(pass) && cyber_loop_norm_match();

            // Stage 1: F(h_p) at the current iterate, intermediate (no commit).
            cyber_loop_current_pass_  = pass;
            cyber_loop_current_stage_ = 0;
            cyber_loop_current_final_ = false;
            cyber_loop_commit_state_  = false;
            ggml_tensor * f1 = build_core(h_cur, false);
            if (apply_norm_match) {
                f1 = cyber_loop_match_to_anchor(h_anchor, f1);
            }
            ggml_tensor * h_mid = cyber_loop_convex_blend(h_cur, f1, 0.5f * alpha_p);

            // Stage 2: F(h_mid) at the bounded convex midpoint state.
            const bool is_final = cyber_llama::loop::loop_should_commit_state(
                    mode, n_loops, pass, 1);
            cyber_loop_current_pass_  = pass;
            cyber_loop_current_stage_ = 1;
            cyber_loop_current_final_ = (pass == n_loops - 1);
            cyber_loop_commit_state_  = is_final;
            ggml_tensor * f2 = build_core(h_mid, is_final);
            if (apply_norm_match) {
                f2 = cyber_loop_match_to_anchor(h_anchor, f2);
            }
            // h_{p+1} = h_p + alpha_p * (F(h_mid) - h_mid)
            h_cur = cyber_loop_heun_residual_update(h_cur, h_mid, f2, alpha_p);
            f_out = f2;
            if (f_first == nullptr) {
                f_first = f2;
                h_first = h_mid;
            }
            h_last = h_mid;
            if (use_ensemble) {
                ens = cyber_loop_ensemble_add(ens, f2);
            }
            if (capture_shallow && pass == shallow_pass - 1) {
                cyber_loop_shallow_h_ = f2;
                if (res) {
                    res->cyber_shallow_status = -3; // hidden captured, head pending
                }
            }
        }
        cyber_loop_current_pass_  = 0;
        cyber_loop_current_stage_ = 0;
        cyber_loop_current_final_ = true;
        cyber_loop_commit_state_  = true;
        // Output = committing evaluation (stage 1 of the final pass).
        ggml_tensor * out = f_out != nullptr ? f_out : h_cur;
        if (use_ensemble) {
            out = cyber_loop_ensemble_finalize(ens, n_loops);
        }
        if (use_fallback && f_first != nullptr && h_last != nullptr && f_out != nullptr) {
            ggml_tensor * gate = cyber_loop_energy_gate(h_first, f_first, h_last, f_out);
            out = cyber_loop_select_rows(f_first, out, gate);
        }
        return out;
    }

    // do mat_mul, while optionally apply lora and per-tensor scale
    ggml_tensor * build_lora_mm(
              ggml_tensor * w,
              ggml_tensor * cur,
              ggml_tensor * w_s = nullptr) const;

    // do mat_mul_id, while optionally apply lora
    ggml_tensor * build_lora_mm_id(
              ggml_tensor * w,   // ggml_tensor * as
              ggml_tensor * cur, // ggml_tensor * b
              ggml_tensor * ids) const;

    ggml_tensor * build_norm(
             ggml_tensor * cur,
             ggml_tensor * mw,
             ggml_tensor * mb,
           llm_norm_type   type,
                     int   il) const;


    // compute Q, K, V projections with optional bias and reshape
    // supports both fused wqkv and separate wq/wk/wv paths
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const;

    ggml_tensor * build_ffn(
             ggml_tensor * cur,
             ggml_tensor * up,
             ggml_tensor * up_b,
             ggml_tensor * up_s,
             ggml_tensor * gate,
             ggml_tensor * gate_b,
             ggml_tensor * gate_s,
             ggml_tensor * down,
             ggml_tensor * down_b,
             ggml_tensor * down_s,
             ggml_tensor * act_scales,
         llm_ffn_op_type   type_op,
       llm_ffn_gate_type   type_gate,
                     int   il) const;

    // build MoE FFN without bias tensors
    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * up_exps,
             ggml_tensor * gate_exps,
             ggml_tensor * down_exps,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * up_exps_s = nullptr,
             ggml_tensor * gate_exps_s = nullptr,
             ggml_tensor * down_exps_s = nullptr) const;

    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * gate_inp_b,
             ggml_tensor * up_exps,
             ggml_tensor * up_exps_b,
             ggml_tensor * gate_exps,
             ggml_tensor * gate_exps_b,
             ggml_tensor * down_exps,
             ggml_tensor * down_exps_b,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * gate_up_exps_b = nullptr,
             ggml_tensor * up_exps_s = nullptr,
             ggml_tensor * gate_exps_s = nullptr,
             ggml_tensor * down_exps_s = nullptr) const;

    //
    // inputs
    //

    ggml_tensor * build_inp_embd(ggml_tensor * tok_embd) const;
    ggml_tensor * build_inp_pos() const;
    ggml_tensor * build_inp_attn_scale() const;
    ggml_tensor * build_inp_out_ids() const;
    ggml_tensor * build_inp_mean() const;
    ggml_tensor * build_inp_cls() const;

    ggml_tensor * build_inp_cross_embd() const;
    ggml_tensor * build_inp_pos_bucket_enc() const;
    ggml_tensor * build_inp_pos_bucket_dec() const;
    ggml_tensor * build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const;

    //
    // attention
    //

    ggml_tensor * build_attn_mha(
            ggml_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k,       // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans == false)
            ggml_tensor * kq_b,
            ggml_tensor * kq_mask,
            ggml_tensor * sinks,   // [n_head_q]
            ggml_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv * build_attn_inp_kv() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    ggml_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_cross * build_attn_inp_cross() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_cross * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * wo_s,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    //
    // recurrent
    //

    // TODO: move this implementation to llama_memory_recurrent.
    //       this is analogous to llama_kv_cache::cpy_k / cpy_v
    //       when moving, avoid passing `ggml_cgraph` - only pass `ggml_context`. would likely need to split the
    //         implementation in 2 separate methods. the goal is to avoid calling `ggml_build_forward_expand` in
    //         `llama_memory_recurrent`
    ggml_tensor * build_rs(
            ggml_tensor * s,
            ggml_tensor * state_copy_main,
            ggml_tensor * state_copy_extra,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = ggml_get_rows) const;

    llm_graph_input_rs * build_rs_inp() const;

    ggml_tensor * build_rs(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = ggml_get_rows) const;

    ggml_tensor * build_rwkv_token_shift_load(
        llm_graph_input_rs * inp,
        const llama_ubatch & ubatch,
                       int   il) const;

    ggml_tensor * build_rwkv_token_shift_store(
             ggml_tensor * token_shift,
      const llama_ubatch & ubatch,
                     int   il) const;
    //
    // hybrid
    //

    llm_graph_input_mem_hybrid * build_inp_mem_hybrid() const;
    llm_graph_input_mem_hybrid_k * build_inp_mem_hybrid_k() const;

    llm_graph_input_mem_hybrid_iswa * build_inp_mem_hybrid_iswa() const;

    //
    // pooling
    //

    void build_pooling(
            ggml_tensor * cls,
            ggml_tensor * cls_b,
            ggml_tensor * cls_out,
            ggml_tensor * cls_out_b,
            ggml_tensor * cls_norm) const;

    //
    // sampling (backend sampling)
    //

    void build_sampling() const;

    //
    // dense (out)
    //

    void build_dense_out(
            ggml_tensor * dense_2,
            ggml_tensor * dense_2_b,
            ggml_tensor * dense_3) const;
};

// TODO: better name
int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional);
