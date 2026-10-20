// Thin C wrapper around llama.cpp for the Dart side (see llm_bridge.h).

#include "llm_bridge.h"

#include "chat.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#define LLMB_TAG "llm_bridge"
#endif

namespace {

std::atomic<float> g_progress{0.0f};
std::mutex         g_mutex;          // guards g_error / g_log_tail
std::string        g_error;
std::string        g_error_copy;     // returned to the caller
std::string        g_log_tail;       // last error/warning lines from llama.cpp

void set_error(const std::string & msg) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_error = msg;
}

void clear_error() {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_error.clear();
    g_log_tail.clear();
}

std::string log_tail() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_log_tail;
}

void log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (text == nullptr) {
        return;
    }
#ifdef __ANDROID__
    int prio = ANDROID_LOG_DEBUG;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        default: break;
    }
    __android_log_write(prio, LLMB_TAG, text);
#else
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
#endif
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_log_tail += text;
        if (g_log_tail.size() > 1500) {
            g_log_tail.erase(0, g_log_tail.size() - 1500);
        }
    }
}

// Length of the longest prefix of `s` that does not end in the middle of a
// UTF-8 sequence.
size_t utf8_complete_prefix(const std::string & s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) {
            continue;  // continuation byte, keep looking for the lead byte
        }
        size_t need = 1;
        if      ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return back >= need ? n : n - back;
    }
    return n;  // no lead byte found: invalid data, pass it through
}

enum stop_reason : int32_t {
    STOP_RUNNING   = 0,
    STOP_EOG       = 1,
    STOP_MAX       = 2,
    STOP_CTX_FULL  = 3,
    STOP_ABORTED   = 4,
    STOP_ERROR     = 5,
};

struct llmb_ctx {
    llama_model *              model = nullptr;
    llama_context *            ctx   = nullptr;
    const llama_vocab *        vocab = nullptr;
    llama_sampler *            smpl  = nullptr;
    llama_batch_ext *          batch = nullptr;
    common_chat_templates_ptr  tmpls;
    FILE *                     file  = nullptr;

    std::atomic<bool>          abort_flag{false};

    std::vector<llama_token>   cache;    // tokens currently stored in the KV cache (seq 0)

    bool                       generating  = false;
    int32_t                    stop        = STOP_RUNNING;
    int32_t                    n_generated = 0;
    int32_t                    max_tokens  = 0;
    llama_token                pending     = LLAMA_TOKEN_NULL;  // sampled, not yet in the KV cache
    std::string                utf8_pending;
    std::string                out;
    std::string                info;
    std::string                rendered;
    int32_t                    last_prompt_tokens = 0;
    int32_t                    last_reused_tokens = 0;
};

bool abort_cb(void * data) {
    return static_cast<llmb_ctx *>(data)->abort_flag.load();
}

void free_ctx(llmb_ctx * h) {
    if (h == nullptr) {
        return;
    }
    if (h->smpl)  llama_sampler_free(h->smpl);
    if (h->batch) llama_batch_ext_free(h->batch);
    if (h->ctx)   llama_free(h->ctx);
    h->tmpls.reset();
    if (h->model) llama_model_free(h->model);
    if (h->file)  fclose(h->file);
    delete h;
}

std::vector<common_chat_msg> make_messages(const char ** roles, const char ** contents, int32_t n) {
    std::vector<common_chat_msg> msgs;
    msgs.reserve(std::max(n, 0));
    for (int32_t i = 0; i < n; ++i) {
        common_chat_msg m;
        m.role    = roles[i]    ? roles[i]    : "user";
        m.content = contents[i] ? contents[i] : "";
        msgs.push_back(std::move(m));
    }
    return msgs;
}

bool render_prompt(llmb_ctx * h, const std::vector<common_chat_msg> & msgs, bool enable_thinking, std::string & prompt) {
    common_chat_templates_inputs inputs;
    inputs.messages              = msgs;
    inputs.add_generation_prompt = true;
    inputs.enable_thinking       = enable_thinking;
    inputs.add_bos               = llama_vocab_get_add_bos(h->vocab);
    inputs.add_eos               = false;

    std::string jinja_error;
    try {
        inputs.use_jinja = true;
        prompt = common_chat_templates_apply(h->tmpls.get(), inputs).prompt.str();
        return true;
    } catch (const std::exception & e) {
        jinja_error = e.what();
    } catch (...) {
        jinja_error = "unknown error";
    }
    // Fall back to the built-in (non-Jinja) template engine.
    try {
        inputs.use_jinja = false;
        prompt = common_chat_templates_apply(h->tmpls.get(), inputs).prompt.str();
        return true;
    } catch (const std::exception & e) {
        set_error(std::string("Ошибка шаблона чата: ") + jinja_error + " / " + e.what());
    } catch (...) {
        set_error("Ошибка шаблона чата: " + jinja_error);
    }
    return false;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    const int32_t len = static_cast<int32_t>(text.size());
    int32_t n = -llama_tokenize(vocab, text.c_str(), len, nullptr, 0, false, true);
    if (n <= 0) {
        return {};
    }
    std::vector<llama_token> tokens(n);
    n = llama_tokenize(vocab, text.c_str(), len, tokens.data(), n, false, true);
    if (n < 0) {
        return {};
    }
    tokens.resize(n);
    if (llama_vocab_get_add_bos(vocab)) {
        const llama_token bos = llama_vocab_bos(vocab);
        if (bos != LLAMA_TOKEN_NULL && (tokens.empty() || tokens[0] != bos)) {
            tokens.insert(tokens.begin(), bos);
        }
    }
    return tokens;
}

// Evaluates one token batch on seq 0 starting at position `pos0`.
// Returns llama_process() result.
int32_t eval_tokens(llmb_ctx * h, const llama_token * tokens, int32_t n, llama_pos pos0, bool want_logits) {
    llama_batch_ext_clear(h->batch);
    int32_t last_idx = -1;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(h->batch, 0, tokens[i]);
        if (idx < 0) {
            return -100 + idx;
        }
        const llama_pos pos = pos0 + i;
        llama_batch_ext_set_pos(h->batch, idx, &pos);
        last_idx = idx;
    }
    if (want_logits && last_idx >= 0) {
        llama_batch_ext_set_output_logits(h->batch, last_idx, true);
    }
    return llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, h->batch);
}

void reset_memory(llmb_ctx * h) {
    llama_memory_clear(llama_get_memory(h->ctx), false);
    h->cache.clear();
}

const char * finish(llmb_ctx * h, int32_t reason) {
    h->generating = false;
    h->stop       = reason;
    if (!h->utf8_pending.empty()) {
        h->out.swap(h->utf8_pending);
        h->utf8_pending.clear();
        return h->out.c_str();
    }
    return nullptr;
}

void build_sampler(llmb_ctx * h, float temperature, float top_p) {
    if (h->smpl) {
        llama_sampler_free(h->smpl);
        h->smpl = nullptr;
    }
    h->smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(h->smpl, llama_sampler_init_greedy());
        return;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(h->vocab);
    llama_sampler_chain_add(h->smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(h->smpl, llama_sampler_init_penalties(n_vocab, 64, 1.05f, 0.0f, 0.0f));
    llama_sampler_chain_add(h->smpl, llama_sampler_init_top_p(top_p > 0.0f && top_p <= 1.0f ? top_p : 0.95f, 1));
    llama_sampler_chain_add(h->smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(h->smpl, llama_sampler_init_temp(temperature));
    llama_sampler_chain_add(h->smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
}

} // namespace

extern "C" {

int32_t llmb_init(const char * backend_dir) {
    static std::once_flag once;
    std::call_once(once, [backend_dir]() {
        llama_log_set(log_callback, nullptr);
        if (backend_dir != nullptr && backend_dir[0] != '\0') {
            ggml_backend_load_all_from_path(backend_dir);
        } else {
            ggml_backend_load_all();
        }
        llama_backend_init();
    });
    return static_cast<int32_t>(ggml_backend_dev_count());
}

const char * llmb_system_info(void) {
    static std::string info;
    info = "устройств: " + std::to_string(ggml_backend_dev_count());
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        info += "; ";
        info += ggml_backend_dev_name(dev);
        info += " (";
        info += ggml_backend_dev_description(dev);
        info += ")";
    }
    info += "\n";
    info += llama_print_system_info();
    return info.c_str();
}

float llmb_load_progress(void) {
    return g_progress.load();
}

const char * llmb_last_error(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_error_copy = g_error;
    return g_error_copy.c_str();
}

void * llmb_load(const char * path, int32_t fd, int32_t n_ctx, int32_t n_threads) {
    clear_error();
    g_progress = 0.0f;

    if (ggml_backend_dev_count() == 0) {
        set_error("Не найдены вычислительные модули ggml (libggml-cpu-*.so)");
        if (fd >= 0) close(fd);
        return nullptr;
    }

    auto * h = new llmb_ctx();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.progress_callback = [](float p, void *) -> bool {
        g_progress = p;
        return true;
    };

    if (fd >= 0) {
        h->file = fdopen(fd, "rb");
        if (h->file == nullptr) {
            const int err = errno;
            close(fd);
            set_error(std::string("Не удалось открыть файл модели: ") + strerror(err));
            delete h;
            return nullptr;
        }
        h->model = llama_model_load_from_file_ptr(h->file, mp);
        if (h->model == nullptr && fseek(h->file, 0, SEEK_SET) == 0) {
            // mmap may be unavailable for this kind of file, read it into memory instead
            mp.load_mode = LLAMA_LOAD_MODE_NONE;
            g_progress = 0.0f;
            h->model = llama_model_load_from_file_ptr(h->file, mp);
        }
    } else if (path != nullptr && path[0] != '\0') {
        h->model = llama_model_load_from_file(path, mp);
    } else {
        set_error("Не указан файл модели");
        delete h;
        return nullptr;
    }

    if (h->model == nullptr) {
        set_error("Не удалось загрузить модель. " + log_tail());
        free_ctx(h);
        return nullptr;
    }
    h->vocab = llama_model_get_vocab(h->model);

    const int32_t n_ctx_train = llama_model_n_ctx_train(h->model);
    if (n_ctx <= 0) {
        n_ctx = 4096;
    }
    if (n_ctx_train > 0 && n_ctx > n_ctx_train) {
        n_ctx = n_ctx_train;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = static_cast<uint32_t>(n_ctx);
    cp.n_batch             = 512;
    cp.n_ubatch            = 512;
    cp.n_seq_max           = 1;
    cp.n_threads           = std::max(1, n_threads);
    cp.n_threads_batch     = std::max(1, n_threads);
    cp.swa_full            = true;  // keeps prefix reuse working for sliding-window models (Gemma)
    cp.abort_callback      = abort_cb;
    cp.abort_callback_data = h;

    h->ctx = llama_init_from_model(h->model, cp);
    if (h->ctx == nullptr) {
        set_error("Не удалось создать контекст модели (мало памяти?). " + log_tail());
        free_ctx(h);
        return nullptr;
    }

    h->batch = llama_batch_ext_init(h->ctx);
    if (h->batch == nullptr) {
        set_error("Не удалось создать batch");
        free_ctx(h);
        return nullptr;
    }

    try {
        h->tmpls = common_chat_templates_init(h->model, "");
    } catch (const std::exception & e) {
        log_callback(GGML_LOG_LEVEL_WARN, e.what(), nullptr);
    } catch (...) {
    }
    if (!h->tmpls) {
        try {
            h->tmpls = common_chat_templates_init(h->model, "chatml");
        } catch (const std::exception & e) {
            set_error(std::string("Ошибка шаблона чата: ") + e.what());
            free_ctx(h);
            return nullptr;
        }
    }

    char desc[256] = {0};
    llama_model_desc(h->model, desc, sizeof(desc));
    char buf[512];
    snprintf(buf, sizeof(buf), "%s, %.2f ГБ, %.2f млрд параметров, контекст %u, потоков %d",
             desc,
             static_cast<double>(llama_model_size(h->model)) / 1024.0 / 1024.0 / 1024.0,
             static_cast<double>(llama_model_n_params(h->model)) / 1e9,
             llama_n_ctx(h->ctx), cp.n_threads);
    h->info = buf;
    h->info += "\n";
    h->info += llama_print_system_info();

    g_progress = 1.0f;
    return h;
}

const char * llmb_model_info(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->info.c_str() : "";
}

const char * llmb_render(void * handle, const char ** roles, const char ** contents, int32_t n_msgs, bool enable_thinking) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr) {
        return "";
    }
    h->rendered.clear();
    if (!render_prompt(h, make_messages(roles, contents, n_msgs), enable_thinking, h->rendered)) {
        h->rendered.clear();
    }
    return h->rendered.c_str();
}

int32_t llmb_start(void * handle, const char ** roles, const char ** contents, int32_t n_msgs,
                   float temperature, float top_p, int32_t max_tokens, bool enable_thinking) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr) {
        return -1;
    }
    clear_error();
    h->abort_flag   = false;
    h->generating   = false;
    h->stop         = STOP_RUNNING;
    h->n_generated  = 0;
    h->max_tokens   = max_tokens > 0 ? max_tokens : 512;
    h->pending      = LLAMA_TOKEN_NULL;
    h->utf8_pending.clear();

    std::string prompt;
    if (!render_prompt(h, make_messages(roles, contents, n_msgs), enable_thinking, prompt)) {
        h->stop = STOP_ERROR;
        return -1;
    }

    std::vector<llama_token> tokens = tokenize(h->vocab, prompt);
    if (tokens.empty()) {
        set_error("Не удалось токенизировать запрос");
        h->stop = STOP_ERROR;
        return -1;
    }

    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(h->ctx));
    if (static_cast<int32_t>(tokens.size()) + 8 >= n_ctx) {
        set_error("Диалог не помещается в контекст модели");
        h->stop = STOP_CTX_FULL;
        return -2;
    }

    // Reuse the longest common prefix that is already in the KV cache.
    llama_memory_t mem = llama_get_memory(h->ctx);
    size_t n_keep = 0;
    while (n_keep < h->cache.size() && n_keep < tokens.size() && h->cache[n_keep] == tokens[n_keep]) {
        ++n_keep;
    }
    if (n_keep == tokens.size()) {
        --n_keep;  // at least one token has to be evaluated to get logits
    }
    if (n_keep > 0 && llama_memory_seq_pos_min(mem, 0) > 0) {
        n_keep = 0;  // part of the prefix was evicted (sliding window)
    }
    if (n_keep < h->cache.size()) {
        if (n_keep == 0 || !llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(n_keep), -1)) {
            reset_memory(h);
            n_keep = 0;
        } else {
            h->cache.resize(n_keep);
        }
    }
    h->last_prompt_tokens = static_cast<int32_t>(tokens.size());
    h->last_reused_tokens = static_cast<int32_t>(n_keep);

    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(h->ctx));
    const int32_t n_total = static_cast<int32_t>(tokens.size());
    for (int32_t i = static_cast<int32_t>(n_keep); i < n_total; i += n_batch) {
        const int32_t n = std::min(n_batch, n_total - i);
        const bool last = i + n == n_total;
        const int32_t ret = eval_tokens(h, tokens.data() + i, n, static_cast<llama_pos>(i), last);
        if (ret != 0) {
            reset_memory(h);
            if (h->abort_flag) {
                h->stop = STOP_ABORTED;
                return -3;
            }
            set_error("Ошибка обработки запроса (код " + std::to_string(ret) + "). " + log_tail());
            h->stop = STOP_ERROR;
            return -4;
        }
        h->cache.insert(h->cache.end(), tokens.begin() + i, tokens.begin() + i + n);
    }

    build_sampler(h, temperature, top_p);
    h->generating = true;
    return 0;
}

const char * llmb_next(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr || !h->generating) {
        return nullptr;
    }
    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(h->ctx));

    for (;;) {
        if (h->abort_flag) {
            return finish(h, STOP_ABORTED);
        }

        // Put the previously sampled token into the KV cache.
        if (h->pending != LLAMA_TOKEN_NULL) {
            if (static_cast<int32_t>(h->cache.size()) + 1 >= n_ctx) {
                return finish(h, STOP_CTX_FULL);
            }
            const llama_token tok = h->pending;
            const int32_t ret = eval_tokens(h, &tok, 1, static_cast<llama_pos>(h->cache.size()), true);
            if (ret != 0) {
                reset_memory(h);
                if (!h->abort_flag) {
                    set_error("Ошибка генерации (код " + std::to_string(ret) + "). " + log_tail());
                }
                h->pending = LLAMA_TOKEN_NULL;
                return finish(h, h->abort_flag ? STOP_ABORTED : STOP_ERROR);
            }
            h->cache.push_back(tok);
            h->pending = LLAMA_TOKEN_NULL;
        }

        if (h->n_generated >= h->max_tokens) {
            return finish(h, STOP_MAX);
        }

        const llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
        if (llama_vocab_is_eog(h->vocab, tok)) {
            return finish(h, STOP_EOG);
        }
        h->pending = tok;
        h->n_generated++;

        char buf[256];
        int32_t n = llama_token_to_piece(h->vocab, tok, buf, sizeof(buf), 0, false);
        if (n < 0) {
            std::string big(static_cast<size_t>(-n), '\0');
            n = llama_token_to_piece(h->vocab, tok, &big[0], -n, 0, false);
            if (n > 0) {
                h->utf8_pending.append(big.data(), static_cast<size_t>(n));
            }
        } else if (n > 0) {
            h->utf8_pending.append(buf, static_cast<size_t>(n));
        }

        const size_t ok = utf8_complete_prefix(h->utf8_pending);
        if (ok > 0) {
            h->out.assign(h->utf8_pending, 0, ok);
            h->utf8_pending.erase(0, ok);
            return h->out.c_str();
        }
    }
}

int32_t llmb_stop_reason(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->stop : STOP_ERROR;
}

void llmb_abort(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h) {
        h->abort_flag = true;
    }
}

int32_t llmb_last_prompt_tokens(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->last_prompt_tokens : 0;
}

int32_t llmb_last_reused_tokens(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->last_reused_tokens : 0;
}

void llmb_free(void * handle) {
    free_ctx(static_cast<llmb_ctx *>(handle));
}

} // extern "C"
