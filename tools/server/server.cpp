#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-cors-proxy.h"
#include "server-tools.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "cyber_llama_ext.h"
#include "cyber_llama/memory_router_production_http.hpp"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <atomic>
#include <clocale>
#include <exception>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::exception & e) {
            // json exceptions (malformed body, wrong types, missing fields) and
            // invalid_argument are client errors (400); anything else is a
            // server error (500). See error_type_from_exception().
            error = error_type_from_exception(e);
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

// count of inference requests refused by the sleep-window guard (exported on /metrics)
static std::atomic<uint64_t> g_sleep_blocked_total{0};

// fail-closed live request-time sleep-window guard for inference endpoints
//
// Every route that can execute the model (or load one) must be wrapped with
// this, independent of how many layers are offloaded: CPU-only `-ngl 0`
// inference is still local model compute and is blocked in quiet hours.
// Administrative routes (/health, /props, /metrics, /slots, /models,
// /v1/models, /lora-adapters) stay unwrapped so the server remains observable
// and drainable.
//
// The decision itself lives in cyber_llama_check_sleep_window(): it reads the
// CYBER_LLAMA_TEST_HOUR / SLEEP_START / SLEEP_END window, honors the one-shot
// CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1 override, and recognizes dev mode
// (CYBER_LLAMA_DEV_MODE=1 or the state file written by
// scripts/cyber_llama_dev_mode.sh). Any error (invalid hour, localtime failure)
// returns <0 and is treated as "block": fail closed, never fail open.
static server_http_context::handler_t sleep_window_guard(
        server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        int32_t local_hour = -1;
        int32_t in_sleep_window = 0;
        char reason[128] = {};
        if (cyber_llama_check_sleep_window(-1, -1, 0, &local_hour, &in_sleep_window, reason, sizeof(reason)) < 0) {
            g_sleep_blocked_total.fetch_add(1, std::memory_order_relaxed);
            const char * reason_str = reason[0] ? reason : "NODATA:local-model-forbidden-quiet-hours";
            auto res = std::make_unique<server_http_res>();
            res->status = 503;
            res->content_type = "application/json; charset=utf-8";
            // reason_str is one of this file's fixed NODATA tokens (no quotes/backslashes)
            res->data = std::string("{\"error\":\"") + reason_str + "\"}";
            SRV_WRN("sleep-window guard blocked %s (local_hour=%d, reason=%s)\n",
                    req.path.c_str(), local_hour, reason_str);
            return res;
        }
        return func(req);
    };
}

// Append quiet-hours observability to an existing Prometheus /metrics response.
// Metrics are implemented in server-context.cpp (outside this file's scope), so
// this wraps the registered handler and only appends to a successful text/plain
// body: the existing metric contract is left untouched. In router mode the
// handler is the proxy, and the same append rule applies to the proxied body.
static server_http_context::handler_t sleep_metrics_extension(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        auto res = func(req);
        if (!res || res->status != 200 || res->content_type.rfind("text/plain", 0) != 0) {
            return res;
        }

        int32_t local_hour = -1;
        int32_t in_sleep_window = 0;
        char reason[128] = {};
        const int32_t rc = cyber_llama_check_sleep_window(-1, -1, 0, &local_hour, &in_sleep_window, reason, sizeof(reason));
        const bool blocking  = rc < 0;
        // dev mode is only distinguishable while inside the window; outside it the
        // reason is plain "OK" and this gauge stays 0 rather than guessing.
        const bool dev_mode  = std::string(reason) == "OK:dev-mode";

        res->data +=
            "# HELP cyber_llama_sleep_blocked_total Inference requests refused by the quiet-hours sleep-window guard.\n"
            "# TYPE cyber_llama_sleep_blocked_total counter\n"
            "cyber_llama_sleep_blocked_total " + std::to_string(g_sleep_blocked_total.load(std::memory_order_relaxed)) + "\n"
            "# HELP cyber_llama_sleep_window_active Whether the current local hour is inside the configured quiet window.\n"
            "# TYPE cyber_llama_sleep_window_active gauge\n"
            "cyber_llama_sleep_window_active " + std::to_string(in_sleep_window) + "\n"
            "# HELP cyber_llama_sleep_guard_blocking Whether the sleep-window guard would refuse an inference request right now.\n"
            "# TYPE cyber_llama_sleep_guard_blocking gauge\n"
            "cyber_llama_sleep_guard_blocking " + std::to_string(blocking ? 1 : 0) + "\n"
            "# HELP cyber_llama_sleep_dev_mode_active Whether dev mode is authorizing work inside the quiet window.\n"
            "# TYPE cyber_llama_sleep_dev_mode_active gauge\n"
            "cyber_llama_sleep_dev_mode_active " + std::to_string(dev_mode ? 1 : 0) + "\n";
        return res;
    };
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    // own arguments required by this example
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    // Fail-closed preflight for every local model load, including CPU-only
    // (`-ngl 0`) runs: quiet hours block unless an explicit override or the
    // development toggle is active. Invalid sleep env also fails here with its
    // typed reason instead of silently falling back to the default window.
    {
        int32_t local_hour = -1;
        int32_t in_sleep_window = 0;
        char reason[128] = {};
        if (cyber_llama_check_sleep_window(-1, -1, 0, &local_hour, &in_sleep_window, reason, sizeof(reason)) < 0) {
            fprintf(stderr, "%s (local_hour=%d); set CYBER_LLAMA_ALLOW_SLEEP_WINDOW=1 only when explicitly authorized\n",
                    reason[0] ? reason : "NODATA:local-model-forbidden-quiet-hours", local_hour);
            return 1;
        }
    }

    // validate batch size for embeddings
    // embeddings require all tokens to be processed in a single ubatch
    // see https://github.com/ggml-org/llama.cpp/issues/12836
    if (params.embedding && params.n_batch > params.n_ubatch) {
        LOG_WRN("%s: embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", __func__, params.n_batch, params.n_ubatch);
        LOG_WRN("%s: setting n_batch = n_ubatch = %d to avoid assertion failure\n", __func__, params.n_ubatch);
        params.n_batch = params.n_ubatch;
    }

    if (params.n_parallel < 0) {
        LOG_INF("%s: n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n", __func__);

        params.n_parallel = 4;
        params.kv_unified = true;
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    if (params.model_alias.empty() && !params.model.name.empty()) {
        params.model_alias.insert(params.model.name);
    }

    // struct that contains llama context and inference
    server_context ctx_server;

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("build_info: %s\n", llama_build_info());
    LOG_INF("%s\n", common_params_get_system_info(params).c_str());

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        LOG_ERR("%s: failed to initialize HTTP server\n", __func__);
        return 1;
    }

    //
    // Router
    //

    // register API routes
    server_routes routes(params, ctx_server);
    server_tools tools;

    // P2-MR4 opt-in memory-chain router production seam. Default OFF: the
    // route is not registered unless CYBER_MEMORY_ROUTER_PRODUCTION=1 is set
    // exactly; the handler re-checks the same flag and fails closed.
    if (cyber_llama::memory_router::opt_in_flag_enabled()) {
        ctx_http.post("/cyber/memory-route", ex_wrapper([](const server_http_req & req) {
            auto res = std::make_unique<server_http_res>();
            const auto hr = cyber_llama::memory_router::http::handle_request(req.body);
            res->status = hr.status;
            res->content_type = "application/json; charset=utf-8";
            res->data = hr.body;
            return res;
        }));
        LOG_INF("%s: cyber memory-router production seam enabled (opt-in %s=1)\n",
                __func__, cyber_llama::memory_router::kOptInEnv);
    }

    bool is_router_server = params.model.path.empty();
    std::optional<server_models_routes> models_routes{};
    if (is_router_server) {
        // setup server instances manager
        try {
            models_routes.emplace(params, argc, argv);
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to initialize router models: %s\n", __func__, e.what());
            return 1;
        }

        // proxy handlers
        // note: routes.get_health stays the same
        routes.get_metrics                 = models_routes->proxy_get;
        routes.post_props                  = models_routes->proxy_post;
        routes.post_completions            = models_routes->proxy_post;
        routes.post_completions_oai        = models_routes->proxy_post;
        routes.post_chat_completions       = models_routes->proxy_post;
        routes.post_responses_oai          = models_routes->proxy_post;
        routes.post_transcriptions_oai     = models_routes->proxy_post;
        routes.post_anthropic_messages     = models_routes->proxy_post;
        routes.post_anthropic_count_tokens = models_routes->proxy_post;
        routes.post_infill                 = models_routes->proxy_post;
        routes.post_embeddings             = models_routes->proxy_post;
        routes.post_embeddings_oai         = models_routes->proxy_post;
        routes.post_rerank                 = models_routes->proxy_post;
        routes.post_tokenize               = models_routes->proxy_post;
        routes.post_detokenize             = models_routes->proxy_post;
        routes.post_apply_template         = models_routes->proxy_post;
        routes.get_lora_adapters           = models_routes->proxy_get;
        routes.post_lora_adapters          = models_routes->proxy_post;
        routes.get_slots                   = models_routes->proxy_get;
        routes.post_slots                  = models_routes->proxy_post;

        // custom routes for router
        routes.get_props                   = models_routes->get_router_props;
        routes.get_models                  = models_routes->get_router_models;

        // loading a model brings weights onto the GPU: guard it. Unloading only
        // frees resources and stays available during quiet hours.
        ctx_http.post("/models/load",          sleep_window_guard(ex_wrapper(models_routes->post_router_models_load)));
        ctx_http.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
    }

    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(sleep_metrics_extension(routes.get_metrics)));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models)); // public endpoint (no API key check)
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models)); // public endpoint (no API key check)
    ctx_http.post("/completion",               sleep_window_guard(ex_wrapper(routes.post_completions))); // legacy
    ctx_http.post("/completions",              sleep_window_guard(ex_wrapper(routes.post_completions)));
    ctx_http.post("/v1/completions",           sleep_window_guard(ex_wrapper(routes.post_completions_oai)));
    ctx_http.post("/chat/completions",         sleep_window_guard(ex_wrapper(routes.post_chat_completions)));
    ctx_http.post("/v1/chat/completions",      sleep_window_guard(ex_wrapper(routes.post_chat_completions)));
    ctx_http.post("/v1/responses",             sleep_window_guard(ex_wrapper(routes.post_responses_oai)));
    ctx_http.post("/responses",                sleep_window_guard(ex_wrapper(routes.post_responses_oai)));
    ctx_http.post("/v1/audio/transcriptions",  sleep_window_guard(ex_wrapper(routes.post_transcriptions_oai)));
    ctx_http.post("/audio/transcriptions",     sleep_window_guard(ex_wrapper(routes.post_transcriptions_oai)));
    ctx_http.post("/v1/messages",              sleep_window_guard(ex_wrapper(routes.post_anthropic_messages))); // anthropic messages API
    ctx_http.post("/v1/messages/count_tokens", sleep_window_guard(ex_wrapper(routes.post_anthropic_count_tokens))); // anthropic token counting (inference-family route)
    ctx_http.post("/infill",                   sleep_window_guard(ex_wrapper(routes.post_infill)));
    ctx_http.post("/embedding",                sleep_window_guard(ex_wrapper(routes.post_embeddings))); // legacy
    ctx_http.post("/embeddings",               sleep_window_guard(ex_wrapper(routes.post_embeddings)));
    ctx_http.post("/v1/embeddings",            sleep_window_guard(ex_wrapper(routes.post_embeddings_oai)));
    ctx_http.post("/rerank",                   sleep_window_guard(ex_wrapper(routes.post_rerank)));
    ctx_http.post("/reranking",                sleep_window_guard(ex_wrapper(routes.post_rerank)));
    ctx_http.post("/v1/rerank",                sleep_window_guard(ex_wrapper(routes.post_rerank)));
    ctx_http.post("/v1/reranking",             sleep_window_guard(ex_wrapper(routes.post_rerank)));
    // vocab-only helpers below run no model compute, so they stay available during quiet hours
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));
    // CORS proxy (EXPERIMENTAL, only used by the Web UI for MCP)
    if (params.webui_mcp_proxy) {
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "CORS proxy is enabled, do not expose server to untrusted environments\n");
        SRV_WRN("%s", "This feature is EXPERIMENTAL and may be removed or changed in future versions\n");
        SRV_WRN("%s", "-----------------\n");
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_handler_get));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_handler_post));
    }
    // EXPERIMENTAL built-in tools
    if (!params.server_tools.empty()) {
        tools.setup(params.server_tools);
        SRV_WRN("%s", "-----------------\n");
        SRV_WRN("%s", "Built-in tools are enabled, do not expose server to untrusted environments\n");
        SRV_WRN("%s", "This feature is EXPERIMENTAL and may be changed in the future\n");
        SRV_WRN("%s", "-----------------\n");
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
    }

    //
    // Start the server
    //

    std::function<void()> clean_up;

    if (is_router_server) {
        LOG_INF("%s: starting router server, no model will be loaded in this process\n", __func__);

        clean_up = [&models_routes]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            if (models_routes.has_value()) {
                models_routes->models.unload_all();
            }
            llama_backend_free();
        };

        if (!ctx_http.start()) {
            clean_up();
            LOG_ERR("%s: exiting due to HTTP server error\n", __func__);
            return 1;
        }
        ctx_http.is_ready.store(true);

        shutdown_handler = [&](int) {
            ctx_http.stop();
        };

    } else {
        // setup clean up function, to be called before exit
        clean_up = [&ctx_http, &ctx_server]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            ctx_http.stop();
            ctx_server.terminate();
            llama_backend_free();
        };

        // start the HTTP server before loading the model to be able to serve /health requests
        if (!ctx_http.start()) {
            clean_up();
            LOG_ERR("%s: exiting due to HTTP server error\n", __func__);
            return 1;
        }

        // load the model
        LOG_INF("%s: loading model\n", __func__);

        if (server_models::is_child_server()) {
            ctx_server.on_sleeping_changed([&](bool sleeping) {
                server_models::notify_router_sleeping_state(sleeping);
            });
        }

        if (!ctx_server.load_model(params)) {
            clean_up();
            if (ctx_http.thread.joinable()) {
                ctx_http.thread.join();
            }
            LOG_ERR("%s: exiting due to model loading error\n", __func__);
            return 1;
        }

        routes.update_meta(ctx_server);
        ctx_http.is_ready.store(true);

        LOG_INF("%s: model loaded\n", __func__);

        shutdown_handler = [&](int) {
            // this will unblock start_loop()
            ctx_server.terminate();
        };
    }

    // TODO: refactor in common/console
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    if (is_router_server) {
        LOG_INF("%s: router server is listening on %s\n", __func__, ctx_http.listening_address.c_str());
        LOG_INF("%s: NOTE: router mode is experimental\n", __func__);
        LOG_INF("%s:       it is not recommended to use this mode in untrusted environments\n", __func__);
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join(); // keep the main thread alive
        }

        // when the HTTP server stops, clean up and exit
        clean_up();
    } else {
        LOG_INF("%s: server is listening on %s\n", __func__, ctx_http.listening_address.c_str());
        LOG_INF("%s: starting the main loop...\n", __func__);

        // optionally, notify router server that this instance is ready
        std::thread monitor_thread;
        if (server_models::is_child_server()) {
            monitor_thread = server_models::setup_child_server(shutdown_handler);
        }

        // this call blocks the main thread until queue_tasks.terminate() is called
        ctx_server.start_loop();

        clean_up();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        if (monitor_thread.joinable()) {
            monitor_thread.join();
        }

        auto * ll_ctx = ctx_server.get_llama_context();
        if (ll_ctx != nullptr) {
            common_memory_breakdown_print(ll_ctx);
        }
    }

    return 0;
}
