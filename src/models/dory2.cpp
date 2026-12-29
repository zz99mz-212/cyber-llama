#include "models.h"

#include "llama-memory-recurrent.h"

#include <limits>
#include <stdexcept>

llm_build_dory2::llm_build_dory2(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const auto & d = model.dory2;

    ggml_tensor * cur = build_inp_embd(model.tok_embd);
    ggml_tensor * out_ids = build_inp_out_ids();
    auto * inp = build_inp_mem_hybrid();

    const float budget = float(std::min(d.n_loops, d.max_loops)) / d.max_loops;
    std::vector<ggml_tensor *> conditions;
    conditions.reserve(d.n_loops);
    for (uint32_t k = 0; k < d.n_loops; ++k) {
        conditions.push_back(build_condition(float(k + 1) / d.n_loops, budget));
    }

    auto * alpha = ggml_softplus(ctx0, d.state_alpha);

    int il = 0;
    for (uint32_t i = 0; i < d.n_input; ++i) {
        cur = build_layer(inp, cur, nullptr, il++);
    }
    ggml_tensor * input_h = cur;
    ggml_tensor * state = cur;
    for (uint32_t k = 0; k < d.n_loops; ++k) {
        ggml_tensor * c = conditions[k];
        ggml_tensor * loop_input = ggml_add(ctx0, state, input_h);
        cur = loop_input;
        if (k > 0) {
            ggml_tensor * scale = ggml_scale_bias(ctx0, build_linear(d.entry_gamma, c), 1.0f, 1.0f);
            cur = build_norm(cur, d.entry_norm, nullptr, LLM_NORM_RMS, il);
            cur = ggml_add(ctx0, ggml_mul(ctx0, cur, scale), build_linear(d.entry_beta, c));
            if (d.input_mixing) {
                cur = ggml_add(ctx0, cur, ggml_mul(ctx0, input_h, build_linear(d.input_mix, c)));
            }
        }
        for (uint32_t i = 0; i < d.n_recurrent; ++i) {
            cur = build_layer(inp, cur, c, il++);
        }
        ggml_tensor * beta = ggml_mul(ctx0, ggml_sigmoid(ctx0, build_linear(d.state_update, loop_input)), alpha);
        ggml_tensor * new_state = ggml_add(ctx0, state, ggml_mul(ctx0, beta, ggml_sub(ctx0, cur, state)));
        ggml_tensor * gate = ggml_scale_bias(ctx0, build_linear(d.exit_gate, c), 1.0f, k == 0 ? 1.0f : 0.0f);
        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, new_state, state), gate));
    }
    cur = state;
    for (uint32_t i = 0; i < d.n_output; ++i) {
        cur = build_layer(inp, cur, conditions.back(), il++);
    }
    if (out_ids) {
        cur = ggml_get_rows(ctx0, cur, out_ids);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    res->t_embd = cur;
    cb(cur, "result_norm", -1);
    res->t_logits = build_lora_mm(model.output, cur);
    cb(res->t_logits, "result_output", -1);

    ggml_build_forward_expand(gf, res->t_logits);
}

ggml_tensor * llm_build_dory2::build_linear(const llama_dory2_linear & layer, ggml_tensor * cur) {
    return ggml_add(ctx0, build_lora_mm(layer.weight, cur), layer.bias);
}

ggml_tensor * llm_build_dory2::build_condition(float progress, float budget) {
    const int half = model.dory2.n_cond / 2;
    ggml_tensor * freq = ggml_exp(ctx0, ggml_scale(ctx0, ggml_arange(ctx0, 0, half, 1), -logf(100.0f) / half));
    const auto embed = [&](float value) {
        ggml_tensor * args = ggml_scale(ctx0, freq, 100.0f * value);
        return ggml_concat(ctx0, ggml_cos(ctx0, args), ggml_sin(ctx0, args), 0);
    };
    ggml_tensor * cur = ggml_concat(ctx0, embed(progress), embed(budget), 0);
    cur = build_linear(model.dory2.cond_up, cur);
    return build_linear(model.dory2.cond_down, ggml_silu(ctx0, cur));
}

ggml_tensor * llm_build_dory2::build_layer(llm_graph_input_mem_hybrid * inp, ggml_tensor * cur, ggml_tensor * condition, int il) {
    const auto & d = model.dory2;
    const uint32_t p = d.physical.at(il);
    const auto & l = model.layers.at(p);
    const auto & c = d.cond.at(p);

    ggml_tensor * residual = cur;
    cur = build_norm(cur, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * gate = nullptr;
    if (condition) {
        ggml_tensor * scale = ggml_scale_bias(ctx0, build_linear(c.gamma, condition), 1.0f, 1.0f);
        cur = ggml_add(ctx0, ggml_mul(ctx0, cur, scale), build_linear(c.beta, condition));
        gate = ggml_scale_bias(ctx0, build_linear(c.gate, condition), 1.0f, 1.0f);
        if (c.adapter_down) {
            ggml_tensor * adapter = build_lora_mm(c.adapter_down, cur);
            adapter = ggml_mul(ctx0, adapter, build_linear(c.adapter_gate, condition));
            cur = ggml_add(ctx0, cur, build_lora_mm(c.adapter_up, adapter));
        }
    }

    switch (d.pattern[p]) {
        case '-':
            cur = build_lora_mm(l.ffn_down, ggml_sqr(ctx0, ggml_relu(ctx0, build_lora_mm(l.ffn_up, cur))));
            break;
        case '*': {
            auto [q, k, v] = build_qkv(l, cur, d.head_dim, d.n_head, d.n_head_kv, il);
            cur = build_attn(inp->get_attn(),
                    l.wo, nullptr, nullptr,
                    q, k, v, nullptr, nullptr, nullptr,
                    1.0f / sqrtf(float(d.head_dim)), (int) d.cache_layer.at(il));
        } break;
        case 'M':
            cur = build_gdp(inp->get_recr(), cur, il);
            break;
        default:
            GGML_ABORT("fatal error");
    }
    if (gate) {
        cur = ggml_mul(ctx0, cur, gate);
    }
    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "l_out", il);
    return cur;
}

ggml_tensor * llm_build_dory2::build_gdp(llm_graph_input_rs * inp, ggml_tensor * cur, int il) {
    const auto & d = model.dory2;
    const uint32_t p = d.physical.at(il);
    const auto & l = model.layers.at(p);
    const int64_t sk = hparams.ssm_d_state;
    const int64_t hk = hparams.ssm_n_group;
    const int64_t hv = hparams.ssm_dt_rank;
    const int64_t sv = hparams.ssm_d_inner / hv;
    const int64_t m  = hparams.ssm_householder_count;
    const int64_t nt = ubatch.n_seq_tokens;
    const int64_t ns = ubatch.n_seqs;
    const int64_t kd = sk * hk;
    const int64_t vd = sv * hv;
    const int64_t cd = m * vd + (m + 1) * kd;
    GGML_ASSERT(ubatch.equal_seqs() && nt * ns == n_tokens);

    const auto * mctx_cur = inp->mctx;
    const auto kv_head = mctx_cur->get_head();

    ggml_tensor * q = build_lora_mm(l.wq, cur);
    ggml_tensor * k = build_lora_mm(l.wk, cur);
    ggml_tensor * v = build_lora_mm(l.wv, cur);
    ggml_tensor * z = build_lora_mm(l.wqkv_gate, cur);
    ggml_tensor * mixed = ggml_concat(ctx0, ggml_concat(ctx0, v, k, 0), q, 0);
    mixed = ggml_reshape_3d(ctx0, mixed, cd, nt, ns);

    ggml_tensor * conv_all  = mctx_cur->get_r_l(il);
    ggml_tensor * state_all = mctx_cur->get_s_l(il);

    // causal depthwise conv over the concatenated [v | k | q] stream
    ggml_tensor * conv_states = build_rs(inp, conv_all, hparams.n_embd_r(), ns);
    conv_states = ggml_reshape_3d(ctx0, conv_states, hparams.ssm_d_conv - 1, cd, ns);
    ggml_tensor * mixed_t = ggml_transpose(ctx0, mixed);
    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, mixed_t, 0);
    ggml_tensor * last_conv = ggml_view_3d(ctx0, conv_input,
            hparams.ssm_d_conv - 1, cd, ns,
            conv_input->nb[1], conv_input->nb[2],
            nt * conv_input->nb[0]);
    ggml_tensor * state_update_target = ggml_view_2d(ctx0, conv_all,
            (hparams.ssm_d_conv - 1) * cd, ns, conv_all->nb[1],
            kv_head * (hparams.ssm_d_conv - 1) * cd * ggml_element_size(conv_all));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, last_conv, state_update_target));
    ggml_tensor * conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, l.ssm_conv1d));

    const auto section = [&](int64_t dim, int64_t count, int64_t offset) {
        return ggml_cont(ctx0, ggml_view_4d(ctx0, conv, dim, count, nt, ns,
                dim * ggml_element_size(conv), conv->nb[1], conv->nb[2],
                offset * ggml_element_size(conv)));
    };
    v = ggml_reshape_4d(ctx0, section(vd, m, 0), sv, hv, m * nt, ns);
    k = ggml_reshape_4d(ctx0, section(kd, m, m * vd), sk, hk, m * nt, ns);
    q = ggml_reshape_4d(ctx0, section(kd, 1, m * (vd + kd)), sk, hk, nt, ns);
    k = ggml_l2_norm(ctx0, k, 1e-6f);
    q = ggml_l2_norm(ctx0, q, 1e-6f);
    q = ggml_reshape_4d(ctx0, q, kd, 1, nt, ns);
    q = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, q, kd, m, nt, ns), sk, hk, m * nt, ns);
    const auto repeat_heads = [&](ggml_tensor * x) {
        x = ggml_reshape_4d(ctx0, x, sk, 1, hk, m * nt * ns);
        return ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, x, sk, hv / hk, hk, m * nt * ns), sk, hv, m * nt, ns);
    };
    q = repeat_heads(q);
    k = repeat_heads(k);

    ggml_tensor * a = ggml_add(ctx0, build_lora_mm(l.ssm_alpha, cur), l.ssm_dt);
    ggml_tensor * g = ggml_mul(ctx0, ggml_softplus(ctx0, a), l.ssm_a);
    g = ggml_reshape_4d(ctx0, g, hv, 1, nt, ns);
    g = ggml_reshape_4d(ctx0, ggml_pad(ctx0, g, 0, m - 1, 0, 0), 1, hv, m * nt, ns);
    ggml_tensor * b = ggml_reshape_4d(ctx0,
            ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, cur)), 1, hv, m * nt, ns);
    ggml_tensor * state = ggml_reshape_4d(ctx0,
            build_rs(inp, state_all, hparams.n_embd_s(), ns), sk, sv, hv, ns);

    auto result = build_delta_net(q, k, v, g, b, state, il);
    ggml_tensor * out = result.first;
    state = result.second;
    out = ggml_view_4d(ctx0, out, sv, hv, nt, ns,
            out->nb[1], m * out->nb[2], out->nb[3], (m - 1) * out->nb[2]);
    const size_t offset = mctx_cur->get_head() * hparams.n_embd_s() * ggml_element_size(state_all);
    ggml_tensor * dst = ggml_view_2d(ctx0, state_all, hparams.n_embd_s(), ns, state_all->nb[1], offset);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, state, dst));

    out = ggml_cont_2d(ctx0, out, vd, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, z));
    out = ggml_reshape_3d(ctx0, out, vd / hk, hk, n_tokens);
    out = ggml_rms_norm(ctx0, out, hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, vd, n_tokens), l.ssm_norm);
    return build_lora_mm(l.ssm_out, out);
}
