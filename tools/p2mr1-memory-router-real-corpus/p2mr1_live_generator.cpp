// P2-MR1 bounded live-model prompt evaluator (owned R&D tool; CPU greedy).
// Loads one local GGUF once, runs fixed prompt files from a TSV manifest with
// greedy argmax decoding, bounded context/new tokens/total seconds, one process
// at a time (caller holds the host model lock). No production changes.

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct RowSpec {
    std::string prompt_id, arm, qid, family, family_name, truth, path;
    uint64_t est_tokens = 0;
    bool router_gated_ok = false;
    std::string router_gated_answer;
};

struct RowOut {
    RowSpec spec;
    std::string status = "NODATA:not-run";
    uint64_t prompt_tokens = 0;
    uint64_t gen_tokens = 0;
    uint64_t truncated_front_tokens = 0;
    uint64_t nonfinite = 0;
    double wall_ms = 0.0;
    std::string text;
    std::string finish = "none";
};

std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

std::string jesc(const std::string & s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back(c);
                }
        }
    }
    return o;
}

int32_t argmax(const float * logits, int32_t n, uint64_t * nonfinite) {
    int32_t best = 0;
    float bestv = -1e30f;
    for (int32_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) { if (nonfinite) ++(*nonfinite); continue; }
        if (v > bestv) { bestv = v; best = i; }
    }
    return best;
}

std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
    if (n <= 0) return "";
    return std::string(buf, static_cast<size_t>(std::min<int>(n, sizeof(buf))));
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path, prompts_tsv, out_path, model_sha;
    int32_t ctx_size = 2048, max_new = 32, threads = 4, n_batch = 128;
    double max_seconds = 900.0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model") model_path = next();
        else if (a == "--prompts-tsv") prompts_tsv = next();
        else if (a == "--out") out_path = next();
        else if (a == "--model-sha256") model_sha = next();
        else if (a == "--ctx") ctx_size = std::atoi(next().c_str());
        else if (a == "--max-new") max_new = std::atoi(next().c_str());
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--batch") n_batch = std::atoi(next().c_str());
        else if (a == "--max-seconds") max_seconds = std::atof(next().c_str());
    }
    if (model_path.empty() || prompts_tsv.empty()) {
        std::fprintf(stderr, "NODATA:usage\n");
        return 2;
    }
    // Load prompt manifest.
    std::vector<RowSpec> specs;
    {
        std::ifstream in(prompts_tsv);
        std::string line;
        bool header = true;
        while (std::getline(in, line)) {
            if (header) { header = false; continue; }
            if (line.empty()) continue;
            std::vector<std::string> f;
            std::string cur;
            for (char c : line) {
                if (c == '\t') { f.push_back(cur); cur.clear(); }
                else if (c != '\r') cur.push_back(c);
            }
            f.push_back(cur);
            if (f.size() < 10) continue;
            RowSpec r;
            r.prompt_id = f[0];
            r.arm = f[1];
            r.qid = f[2];
            r.family = f[3];
            r.family_name = f[4];
            r.truth = f[5];
            r.path = f[6];
            r.est_tokens = std::strtoull(f[7].c_str(), nullptr, 10);
            r.router_gated_ok = (f[8] == "1");
            r.router_gated_answer = f[9];
            specs.push_back(std::move(r));
        }
    }
    const auto t_start = std::chrono::steady_clock::now();
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "NODATA:model-load-failed\n");
        llama_backend_free();
        return 4;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    const size_t model_size = llama_model_size(model);
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd = llama_model_n_embd(model);

    std::vector<RowOut> outs;
    outs.reserve(specs.size());
    for (const auto & sp : specs) {
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        RowOut ro;
        ro.spec = sp;
        if (max_seconds > 0.0 && elapsed >= max_seconds) {
            ro.status = "NODATA:time-budget-exhausted";
            outs.push_back(std::move(ro));
            continue;
        }
        const std::string prompt = read_file(sp.path);
        if (prompt.empty()) {
            ro.status = "NODATA:prompt-missing";
            outs.push_back(std::move(ro));
            continue;
        }
        std::vector<llama_token> toks(prompt.size() + 16);
        int32_t n = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
                                   toks.data(), static_cast<int32_t>(toks.size()),
                                   /*add_special=*/true, /*parse_special=*/false);
        if (n < 0) {
            toks.assign(static_cast<size_t>(-n) + 16, 0);
            n = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
                               toks.data(), static_cast<int32_t>(toks.size()),
                               /*add_special=*/true, /*parse_special=*/false);
        }
        if (n <= 0) {
            ro.status = "NODATA:tokenize-failed";
            outs.push_back(std::move(ro));
            continue;
        }
        toks.resize(static_cast<size_t>(n));
        const size_t max_prompt = static_cast<size_t>(std::max(1, ctx_size - max_new));
        if (toks.size() > max_prompt) {
            ro.truncated_front_tokens = toks.size() - max_prompt;
            toks.erase(toks.begin(), toks.begin() + static_cast<std::ptrdiff_t>(ro.truncated_front_tokens));
        }
        ro.prompt_tokens = toks.size();
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(ctx_size);
        cparams.n_batch = static_cast<uint32_t>(n_batch);
        cparams.n_ubatch = static_cast<uint32_t>(n_batch);
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
        cparams.offload_kqv = false;
        cparams.op_offload = false;
        cparams.no_perf = true;
        llama_context * ctx = llama_init_from_model(model, cparams);
        if (!ctx) {
            ro.status = "NODATA:context-init-failed";
            outs.push_back(std::move(ro));
            continue;
        }
        const auto tp = std::chrono::steady_clock::now();
        bool ok = true;
        size_t pos = 0;
        int32_t last_logit_idx = -1;
        while (pos < toks.size() && ok) {
            const size_t nb = std::min<size_t>(static_cast<size_t>(n_batch), toks.size() - pos);
            llama_batch batch = llama_batch_init(static_cast<int32_t>(nb), 0, 1);
            for (size_t i = 0; i < nb; ++i) {
                batch.token[i] = toks[pos + i];
                batch.pos[i] = static_cast<llama_pos>(pos + i);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 0;
            }
            batch.logits[nb - 1] = 1;
            batch.n_tokens = static_cast<int32_t>(nb);
            const int32_t rc = llama_decode(ctx, batch);
            if (rc != 0) {
                ro.status = std::string("NODATA:decode-failed:") + std::to_string(rc);
                ok = false;
                llama_batch_free(batch);
                break;
            }
            last_logit_idx = static_cast<int32_t>(nb - 1);
            llama_batch_free(batch);
            pos += nb;
        }
        if (!ok) {
            llama_free(ctx);
            outs.push_back(std::move(ro));
            continue;
        }
        const float * logits = llama_get_logits_ith(ctx, last_logit_idx);
        if (!logits) {
            ro.status = "NODATA:logits-missing";
            llama_free(ctx);
            outs.push_back(std::move(ro));
            continue;
        }
        std::string gen;
        for (int32_t g = 0; g < max_new; ++g) {
            const llama_token tok = argmax(logits, n_vocab, &ro.nonfinite);
            if (llama_vocab_is_eog(vocab, tok)) {
                ro.finish = "eog";
                break;
            }
            gen += token_piece(vocab, tok);
            ++ro.gen_tokens;
            if (ro.gen_tokens >= static_cast<uint64_t>(max_new)) {
                ro.finish = "max_new";
                break;
            }
            llama_batch batch = llama_batch_init(1, 0, 1);
            batch.token[0] = tok;
            batch.pos[0] = static_cast<llama_pos>(toks.size() + ro.gen_tokens - 1);
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            batch.n_tokens = 1;
            const int32_t rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc != 0) {
                ro.finish = "decode-failed";
                break;
            }
            logits = llama_get_logits_ith(ctx, 0);
            if (!logits) {
                ro.finish = "logits-missing";
                break;
            }
            if (ro.finish == "max_new" || ro.finish == "eog") break;
        }
        if (ro.finish == "none") ro.finish = "unknown";
        ro.wall_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - tp).count();
        ro.text = gen;
        ro.status = "OBSERVED";
        llama_free(ctx);
        outs.push_back(std::move(ro));
    }
    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_start).count();
    llama_model_free(model);
    llama_backend_free();

    std::ostringstream js;
    js << "{\n  \"schema\": \"p2mr1.live_model_eval.v1\",\n";
    js << "  \"model_path\": \"" << jesc(model_path) << "\",\n";
    js << "  \"model_sha256_argument\": \"" << jesc(model_sha) << "\",\n";
    js << "  \"model_desc\": \"" << jesc(desc) << "\",\n";
    js << "  \"model_parameters\": " << static_cast<unsigned long long>(model_size) << ",\n";
    js << "  \"model_n_layer\": " << n_layer << ", \"model_n_embd\": " << n_embd << ",\n";
    js << "  \"backend\": \"CPU\", \"gpu_layers\": 0, \"add_special\": true,\n";
    js << "  \"decoding\": \"greedy_argmax\", \"ctx\": " << ctx_size
       << ", \"max_new_tokens\": " << max_new << ", \"threads\": " << threads
       << ", \"max_seconds\": " << max_seconds << ",\n";
    js << "  \"raw_completion_prompt\": true, \"chat_template_applied\": false,\n";
    js << "  \"total_ms\": " << total_ms << ",\n";
    js << "  \"rows\": [\n";
    for (size_t i = 0; i < outs.size(); ++i) {
        const auto & r = outs[i];
        js << "    {\"prompt_id\": \"" << jesc(r.spec.prompt_id) << "\", \"arm\": \""
           << jesc(r.spec.arm) << "\", \"qid\": \"" << jesc(r.spec.qid)
           << "\", \"family\": " << r.spec.family << ", \"family_name\": \""
           << jesc(r.spec.family_name) << "\", \"truth\": \"" << jesc(r.spec.truth)
           << "\", \"path\": \"" << jesc(r.spec.path) << "\", \"status\": \""
           << jesc(r.status) << "\", \"prompt_tokens\": " << r.prompt_tokens
           << ", \"gen_tokens\": " << r.gen_tokens
           << ", \"truncated_front_tokens\": " << r.truncated_front_tokens
           << ", \"nonfinite_logits\": " << r.nonfinite
           << ", \"wall_ms\": " << r.wall_ms << ", \"finish\": \"" << jesc(r.finish)
           << "\", \"text\": \"" << jesc(r.text) << "\"}"
           << (i + 1 < outs.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (!out_path.empty()) {
        std::ofstream of(out_path, std::ios::binary);
        of << js.str();
    } else {
        std::cout << js.str();
    }
    return 0;
}
