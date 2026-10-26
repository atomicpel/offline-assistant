// Thin C wrapper around llama.cpp for the Dart side (see llm_bridge.h).

#include "llm_bridge.h"

#include "chat.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>

// Exported by libllama (declared in llama.cpp's internal src/llama-ext.h).
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

#ifdef __ANDROID__
#include <android/log.h>
#define LLMB_TAG "llm_bridge"
#endif

namespace {

using clock_type = std::chrono::steady_clock;

double ms_since(clock_type::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
}

long major_faults() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_majflt;
}

std::atomic<float> g_progress{0.0f};
std::mutex         g_mutex;          // guards g_error / g_log_tail
std::string        g_error;
std::string        g_error_copy;     // returned to the caller
std::string        g_log_tail;       // last error/warning lines from llama.cpp
std::string        g_cpu_module;     // which libggml-cpu-*.so variant was loaded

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
    if (const char * p = strstr(text, "loaded CPU backend from ")) {
        std::string path(p + strlen("loaded CPU backend from "));
        while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) path.pop_back();
        const size_t slash = path.find_last_of('/');
        std::lock_guard<std::mutex> lock(g_mutex);
        g_cpu_module = slash == std::string::npos ? path : path.substr(slash + 1);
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

struct run_stats {
    int32_t n_prompt  = 0;
    int32_t n_reused  = 0;
    int32_t n_gen     = 0;
    int32_t n_hidden  = 0;
    double  prompt_ms = 0;
    double  first_ms  = -1;
    double  gen_ms    = 0;
    long    majflt    = 0;
};

struct llmb_ctx {
    // speculative decoding with a draft model (Gemma 4 assistant, MTP)
    llama_model *              dft_model = nullptr;
    llama_context *            dft_ctx   = nullptr;
    common_speculative *       spec      = nullptr;
    common_sampler *           csmpl     = nullptr;   // sampler used in speculative mode
    llama_token                id_last   = LLAMA_TOKEN_NULL; // sampled, not yet in the KV cache
    int32_t                    n_draft_max = 3;
    int32_t                    n_drafted   = 0;
    int32_t                    n_accepted  = 0;

    llama_model *              model = nullptr;
    llama_context *            ctx   = nullptr;
    const llama_vocab *        vocab = nullptr;
    llama_sampler *            smpl  = nullptr;
    llama_batch_ext *          batch = nullptr;
    common_chat_templates_ptr  tmpls;
    FILE *                     file  = nullptr;

    std::atomic<bool>          abort_flag{false};

    std::vector<llama_token>   cache;    // tokens currently stored in the KV cache (seq 0)

    int32_t                    n_threads       = 1;
    int32_t                    n_threads_batch = 1;

    bool                       generating  = false;
    int32_t                    stop        = STOP_RUNNING;
    int32_t                    max_tokens  = 0;
    int32_t                    hidden_run  = 0;     // consecutive control tokens
    bool                       visible     = false; // some text was produced
    llama_token                pending     = LLAMA_TOKEN_NULL;  // sampled, not yet in the KV cache
    std::string                utf8_pending;
    std::string                out;
    std::string                info;
    std::string                rendered;
    std::string                json;

    run_stats                  stats;
    clock_type::time_point     t_start;
    clock_type::time_point     t_gen;
    long                       majflt_start = 0;
};

bool abort_cb(void * data) {
    return static_cast<llmb_ctx *>(data)->abort_flag.load();
}

void free_ctx(llmb_ctx * h) {
    if (h == nullptr) {
        return;
    }
    if (h->spec)  common_speculative_free(h->spec);
    if (h->csmpl) common_sampler_free(h->csmpl);
    if (h->dft_ctx)   llama_free(h->dft_ctx);
    if (h->dft_model) llama_model_free(h->dft_model);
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
    if (h->spec) {
        // the draft model reads the target's hidden states of every evaluated token
        common_batch b(h->ctx);
        for (int32_t i = 0; i < n; ++i) {
            b.add(tokens[i], pos0 + i, 0, want_logits && i == n - 1);
        }
        const int32_t ret = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
        if (ret == 0 && !common_speculative_process(h->spec, b)) {
            return -200;
        }
        return ret;
    }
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

// Draft context memory (when it is not shared with the target).
llama_memory_t draft_memory(llmb_ctx * h) {
    if (h->dft_ctx == nullptr) return nullptr;
    llama_memory_t m = llama_get_memory(h->dft_ctx);
    return m == llama_get_memory(h->ctx) ? nullptr : m;
}

void reset_memory(llmb_ctx * h) {
    llama_memory_clear(llama_get_memory(h->ctx), false);
    if (llama_memory_t m = draft_memory(h)) llama_memory_clear(m, false);
    h->cache.clear();
}

void trim_draft(llmb_ctx * h, size_t n) {
    if (llama_memory_t m = draft_memory(h)) {
        if (!llama_memory_seq_rm(m, 0, static_cast<llama_pos>(n), -1)) llama_memory_clear(m, false);
    }
}

// After a failed/aborted decode: keep what was evaluated successfully.
void trim_memory_to_cache(llmb_ctx * h) {
    llama_memory_t mem = llama_get_memory(h->ctx);
    if (h->cache.empty() || !llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(h->cache.size()), -1)) {
        reset_memory(h);
    }
    trim_draft(h, h->cache.size());
}

// Makes the KV cache hold exactly `tokens` (reusing the common prefix).
// If need_logits, the last token is always (re)evaluated so that logits for
// sampling are available. Returns 0 on success, -3 if aborted, -4 on error.
int32_t sync_cache(llmb_ctx * h, const std::vector<llama_token> & tokens, bool need_logits, int32_t & n_reused) {
    llama_memory_t mem = llama_get_memory(h->ctx);

    size_t n_keep = 0;
    while (n_keep < h->cache.size() && n_keep < tokens.size() && h->cache[n_keep] == tokens[n_keep]) {
        ++n_keep;
    }
    if (need_logits && n_keep == tokens.size() && n_keep > 0) {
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
            trim_draft(h, n_keep);
        }
    }
    n_reused = static_cast<int32_t>(n_keep);

    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(h->ctx));
    const int32_t n_total = static_cast<int32_t>(tokens.size());
    for (int32_t i = static_cast<int32_t>(n_keep); i < n_total; i += n_batch) {
        const int32_t n = std::min(n_batch, n_total - i);
        const bool last = i + n == n_total;
        const int32_t ret = eval_tokens(h, tokens.data() + i, n, static_cast<llama_pos>(i), last);
        if (ret != 0) {
            trim_memory_to_cache(h);
            if (h->abort_flag) {
                return -3;
            }
            set_error("Ошибка обработки запроса (код " + std::to_string(ret) + "). " + log_tail());
            return -4;
        }
        h->cache.insert(h->cache.end(), tokens.begin() + i, tokens.begin() + i + n);
    }
    return 0;
}

void finish_stats(llmb_ctx * h) {
    if (h->t_gen.time_since_epoch().count() != 0) {
        h->stats.gen_ms = ms_since(h->t_gen);
    }
    h->stats.majflt = major_faults() - h->majflt_start;
}

const char * finish(llmb_ctx * h, int32_t reason) {
    h->generating = false;
    h->stop       = reason;
    finish_stats(h);
    if (!h->utf8_pending.empty()) {
        h->out.swap(h->utf8_pending);
        h->utf8_pending.clear();
        return h->out.c_str();
    }
    return nullptr;
}

void build_sampler(llmb_ctx * h, float temperature, float top_p) {
    if (h->spec) {
        if (h->csmpl) common_sampler_free(h->csmpl);
        common_params_sampling sp;
        sp.temp           = temperature;
        sp.top_k          = 40;
        sp.top_p          = top_p > 0.0f && top_p <= 1.0f ? top_p : 0.95f;
        sp.min_p          = 0.05f;
        sp.penalty_last_n = 64;
        sp.penalty_repeat = 1.05f;
        sp.no_perf        = true;
        h->csmpl = common_sampler_init(h->model, sp);
        if (h->csmpl != nullptr) {
            return;
        }
    }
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

enum emit_result { EMIT_CONTINUE, EMIT_STOP_EOG };

// Appends a generated token to the pending UTF-8 text. Control tokens are
// hidden; one after visible text ends the answer.
emit_result emit_token(llmb_ctx * h, llama_token tok) {
    h->stats.n_gen++;
    if (llama_vocab_is_control(h->vocab, tok)) {
        h->stats.n_hidden++;
        h->hidden_run++;
        return (h->visible || h->hidden_run >= 8) ? EMIT_STOP_EOG : EMIT_CONTINUE;
    }
    h->hidden_run = 0;
    char buf[256];
    int32_t n = llama_token_to_piece(h->vocab, tok, buf, sizeof(buf), 0, false);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        n = llama_token_to_piece(h->vocab, tok, &big[0], -n, 0, false);
        if (n > 0) h->utf8_pending.append(big.data(), static_cast<size_t>(n));
    } else if (n > 0) {
        h->utf8_pending.append(buf, static_cast<size_t>(n));
    }
    return EMIT_CONTINUE;
}

const char * finish(llmb_ctx * h, int32_t reason);

// Moves the complete UTF-8 part of the pending text to h->out.
const char * flush_text(llmb_ctx * h) {
    const size_t ok = utf8_complete_prefix(h->utf8_pending);
    if (ok == 0) return nullptr;
    h->visible = true;
    h->out.assign(h->utf8_pending, 0, ok);
    h->utf8_pending.erase(0, ok);
    return h->out.c_str();
}

// One step of speculative decoding: the draft model proposes a few tokens,
// the target model checks them in one batch and keeps the ones it agrees with.
const char * spec_step(llmb_ctx * h) {
    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(h->ctx));
    llama_memory_t mem = llama_get_memory(h->ctx);

    if (h->abort_flag) return finish(h, STOP_ABORTED);

    // First token of the answer: logits are there from the prompt.
    if (h->id_last == LLAMA_TOKEN_NULL) {
        const llama_token tok = common_sampler_sample(h->csmpl, h->ctx, -1);
        common_sampler_accept(h->csmpl, tok, true);
        if (h->stats.first_ms < 0) h->stats.first_ms = ms_since(h->t_start);
        if (llama_vocab_is_eog(h->vocab, tok)) return finish(h, STOP_EOG);
        h->id_last = tok;
        if (emit_token(h, tok) == EMIT_STOP_EOG) { h->id_last = LLAMA_TOKEN_NULL; return finish(h, STOP_EOG); }
        if (const char * t = flush_text(h)) return t;
        return h->out.assign(""), h->out.c_str();
    }

    if (h->stats.n_gen >= h->max_tokens) return finish(h, STOP_MAX);
    const int32_t n_past = static_cast<int32_t>(h->cache.size());
    if (n_past + 2 >= n_ctx) return finish(h, STOP_CTX_FULL);

    llama_tokens draft;
    int32_t n_draft_max = std::min({h->n_draft_max, n_ctx - n_past - 2, h->max_tokens - h->stats.n_gen - 1});
    if (n_draft_max > 0) {
        common_speculative_get_draft_params(h->spec, 0) = {
            /* .drafting = */ true,
            /* .n_max    = */ n_draft_max,
            /* .pos0     = */ n_past,
            /* .id_last  = */ h->id_last,
            /* .prompt   = */ &h->cache,
            /* .result   = */ &draft,
        };
        common_speculative_draft(h->spec);
        if (static_cast<int32_t>(draft.size()) > n_draft_max) draft.resize(n_draft_max);
        trim_draft(h, n_past);
    }

    common_batch b(h->ctx);
    b.add(h->id_last, n_past, 0, true);
    for (size_t i = 0; i < draft.size(); ++i) {
        b.add(draft[i], n_past + 1 + static_cast<llama_pos>(i), 0, true);
    }
    const int32_t ret = llama_process(h->ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    if (ret != 0 || !common_speculative_process(h->spec, b)) {
        llama_memory_seq_rm(mem, 0, n_past, -1);
        trim_draft(h, n_past);
        if (!h->abort_flag) set_error("Ошибка генерации (код " + std::to_string(ret) + "). " + log_tail());
        h->id_last = LLAMA_TOKEN_NULL;
        return finish(h, h->abort_flag ? STOP_ABORTED : STOP_ERROR);
    }

    const std::vector<llama_token> ids = common_sampler_sample_and_accept_n(h->csmpl, h->ctx, draft);
    common_speculative_accept(h->spec, 0, static_cast<uint16_t>(ids.size() - 1));
    h->n_drafted  += static_cast<int32_t>(draft.size());
    h->n_accepted += static_cast<int32_t>(ids.size()) - 1;

    // KV now holds id_last + the accepted part of the draft.
    h->cache.push_back(h->id_last);
    for (size_t i = 0; i + 1 < ids.size(); ++i) h->cache.push_back(ids[i]);
    llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(h->cache.size()), -1);
    trim_draft(h, h->cache.size());
    h->id_last = ids.back();

    for (size_t i = 0; i < ids.size(); ++i) {
        const llama_token tok = ids[i];
        if (llama_vocab_is_eog(h->vocab, tok)) {
            h->id_last = LLAMA_TOKEN_NULL;
            return finish(h, STOP_EOG);
        }
        if (emit_token(h, tok) == EMIT_STOP_EOG) {
            h->id_last = LLAMA_TOKEN_NULL;
            return finish(h, STOP_EOG);
        }
        if (h->stats.n_gen >= h->max_tokens) {
            h->id_last = LLAMA_TOKEN_NULL;
            return finish(h, STOP_MAX);
        }
    }
    if (const char * t = flush_text(h)) return t;
    h->out.clear();
    return h->out.c_str();
}

std::string json_escape(const std::string & s) {
    std::string r;
    r.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    r += buf;
                } else {
                    r += c;
                }
        }
    }
    return r;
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
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!g_cpu_module.empty()) {
            info += "; модуль " + g_cpu_module;
        }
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

void * llmb_load(const char * path, int32_t fd, int32_t n_ctx, int32_t n_threads, int32_t n_threads_batch) {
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

    h->n_threads       = std::max(1, n_threads);
    h->n_threads_batch = std::max(1, n_threads_batch > 0 ? n_threads_batch : n_threads);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = static_cast<uint32_t>(n_ctx);
    cp.n_batch             = 512;
    cp.n_ubatch            = 512;
    cp.n_seq_max           = 1;
    cp.n_threads           = h->n_threads;
    cp.n_threads_batch     = h->n_threads_batch;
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
    snprintf(buf, sizeof(buf), "%s, %.2f ГБ, %.2f млрд параметров, контекст %u",
             desc,
             static_cast<double>(llama_model_size(h->model)) / 1024.0 / 1024.0 / 1024.0,
             static_cast<double>(llama_model_n_params(h->model)) / 1e9,
             llama_n_ctx(h->ctx));
    h->info = buf;

    g_progress = 1.0f;
    return h;
}

const char * llmb_model_info(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->info.c_str() : "";
}

void llmb_set_threads(void * handle, int32_t n_threads, int32_t n_threads_batch) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr) {
        return;
    }
    h->n_threads       = std::max(1, n_threads);
    h->n_threads_batch = std::max(1, n_threads_batch > 0 ? n_threads_batch : n_threads);
    llama_set_n_threads(h->ctx, h->n_threads, h->n_threads_batch);
    if (h->dft_ctx) llama_set_n_threads(h->dft_ctx, h->n_threads, h->n_threads_batch);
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

int32_t llmb_prefill(void * handle, const char ** roles, const char ** contents, int32_t n_msgs, bool enable_thinking) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr || h->generating) {
        return -1;
    }
    clear_error();
    h->abort_flag = false;

    // The prompt for any next question starts with the common prefix of two
    // prompts that differ only in the question.
    std::vector<common_chat_msg> msgs = make_messages(roles, contents, n_msgs);
    common_chat_msg probe;
    probe.role = "user";
    std::string p1, p2;
    probe.content = "Привет";
    msgs.push_back(probe);
    if (!render_prompt(h, msgs, enable_thinking, p1)) {
        return -1;
    }
    msgs.back().content = "Который час";
    if (!render_prompt(h, msgs, enable_thinking, p2)) {
        return -1;
    }
    const std::vector<llama_token> t1 = tokenize(h->vocab, p1);
    const std::vector<llama_token> t2 = tokenize(h->vocab, p2);
    size_t n = 0;
    while (n < t1.size() && n < t2.size() && t1[n] == t2[n]) {
        ++n;
    }
    if (n == 0) {
        return 0;
    }
    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(h->ctx));
    if (static_cast<int32_t>(n) + 64 >= n_ctx) {
        return 0;  // history too long, llmb_start() will deal with it
    }
    std::vector<llama_token> prefix(t1.begin(), t1.begin() + static_cast<long>(n));
    int32_t n_reused = 0;
    const int32_t rc = sync_cache(h, prefix, false, n_reused);
    if (rc != 0) {
        return rc;
    }
    return static_cast<int32_t>(n) - n_reused;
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
    h->max_tokens   = max_tokens > 0 ? max_tokens : 512;
    h->pending      = LLAMA_TOKEN_NULL;
    h->hidden_run   = 0;
    h->visible      = false;
    h->utf8_pending.clear();
    h->stats        = run_stats();
    h->t_start      = clock_type::now();
    h->t_gen        = clock_type::time_point();
    h->majflt_start = major_faults();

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

    int32_t n_reused = 0;
    const int32_t rc = sync_cache(h, tokens, true, n_reused);
    h->stats.n_prompt  = static_cast<int32_t>(tokens.size());
    h->stats.n_reused  = n_reused;
    h->stats.prompt_ms = ms_since(h->t_start);
    if (rc != 0) {
        h->stop = rc == -3 ? STOP_ABORTED : STOP_ERROR;
        finish_stats(h);
        return rc;
    }

    build_sampler(h, temperature, top_p);
    h->id_last    = LLAMA_TOKEN_NULL;
    h->n_drafted  = 0;
    h->n_accepted = 0;
    if (h->spec && h->csmpl) {
        common_speculative_begin(h->spec, 0, h->cache);
    }
    h->generating = true;
    h->t_gen = clock_type::now();
    return 0;
}

const char * llmb_next(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr || !h->generating) {
        return nullptr;
    }
    if (h->spec && h->csmpl) {
        return spec_step(h);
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
            h->pending = LLAMA_TOKEN_NULL;
            if (ret != 0) {
                trim_memory_to_cache(h);
                if (!h->abort_flag) {
                    set_error("Ошибка генерации (код " + std::to_string(ret) + "). " + log_tail());
                }
                return finish(h, h->abort_flag ? STOP_ABORTED : STOP_ERROR);
            }
            h->cache.push_back(tok);
        }

        if (h->stats.n_gen >= h->max_tokens) {
            return finish(h, STOP_MAX);
        }

        const llama_token tok = llama_sampler_sample(h->smpl, h->ctx, -1);
        if (h->stats.first_ms < 0) {
            h->stats.first_ms = ms_since(h->t_start);
        }
        if (llama_vocab_is_eog(h->vocab, tok)) {
            return finish(h, STOP_EOG);
        }
        h->pending = tok;
        h->stats.n_gen++;

        // Control tokens are never shown. One after the answer has started
        // means the model left the answer (e.g. began another turn): stop.
        if (llama_vocab_is_control(h->vocab, tok)) {
            h->stats.n_hidden++;
            h->hidden_run++;
            if (h->visible || h->hidden_run >= 8) {
                h->pending = LLAMA_TOKEN_NULL;  // not part of the answer
                return finish(h, STOP_EOG);
            }
            continue;
        }
        h->hidden_run = 0;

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
            h->visible = true;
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

const char * llmb_stats(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr) {
        return "{}";
    }
    char buf[512];
    snprintf(buf, sizeof(buf),
             "{\"prompt\":%d,\"reused\":%d,\"prompt_ms\":%.1f,\"first_ms\":%.1f,"
             "\"gen\":%d,\"hidden\":%d,\"gen_ms\":%.1f,\"majflt\":%ld,"
             "\"threads\":%d,\"threads_batch\":%d,\"stop\":%d,\"spec\":%d,"
             "\"drafted\":%d,\"accepted\":%d}",
             h->stats.n_prompt, h->stats.n_reused, h->stats.prompt_ms, h->stats.first_ms,
             h->stats.n_gen, h->stats.n_hidden, h->stats.gen_ms, h->stats.majflt,
             h->n_threads, h->n_threads_batch, h->stop, h->spec ? 1 : 0,
             h->n_drafted, h->n_accepted);
    h->json = buf;
    return h->json.c_str();
}

const char * llmb_bench(void * handle, int32_t n_prompt, int32_t n_gen) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr || h->generating) {
        return "";
    }
    clear_error();
    h->abort_flag = false;
    reset_memory(h);

    const int32_t n_vocab = llama_vocab_n_tokens(h->vocab);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist(0, n_vocab - 1);
    std::vector<llama_token> tokens(static_cast<size_t>(std::max(n_prompt, 1)));
    for (auto & t : tokens) {
        t = dist(rng);
    }

    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(h->ctx));
    const long faults0 = major_faults();
    auto t0 = clock_type::now();
    const int32_t n_total = static_cast<int32_t>(tokens.size());
    for (int32_t i = 0; i < n_total; i += n_batch) {
        const int32_t n = std::min(n_batch, n_total - i);
        if (eval_tokens(h, tokens.data() + i, n, i, i + n == n_total) != 0) {
            reset_memory(h);
            return "";
        }
    }
    const double pp_ms = ms_since(t0);

    t0 = clock_type::now();
    llama_pos pos = n_total;
    for (int32_t i = 0; i < n_gen; ++i) {
        const llama_token tok = dist(rng);
        if (eval_tokens(h, &tok, 1, pos++, true) != 0) {
            reset_memory(h);
            return "";
        }
    }
    const double tg_ms = ms_since(t0);
    const long faults = major_faults() - faults0;
    reset_memory(h);

    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"pp\":%.2f,\"tg\":%.2f,\"pp_ms\":%.1f,\"tg_ms\":%.1f,\"majflt\":%ld,\"threads\":%d}",
             pp_ms > 0 ? n_total * 1000.0 / pp_ms : 0.0,
             tg_ms > 0 && n_gen > 0 ? n_gen * 1000.0 / tg_ms : 0.0,
             pp_ms, tg_ms, faults, h->n_threads);
    h->json = buf;
    return h->json.c_str();
}

int32_t llmb_load_draft(void * handle, const char * path, int32_t n_draft) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr || h->generating) return -1;
    clear_error();
    llmb_unload_draft(handle);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    h->dft_model = llama_model_load_from_file(path, mp);
    if (h->dft_model == nullptr) {
        set_error("Не удалось загрузить модель-помощник. " + log_tail());
        return -2;
    }

    // The published helper is bf16. On CPU it is slower than no helper at
    // all; Q8_0 is ~1.2x faster than the main model alone (bench, ARM).
    // Convert once, in place, and load the converted file.
    const llama_ftype ft = llama_model_ftype(h->dft_model);
    if (ft == LLAMA_FTYPE_MOSTLY_BF16 || ft == LLAMA_FTYPE_MOSTLY_F16 || ft == LLAMA_FTYPE_ALL_F32) {
        llama_model_free(h->dft_model);
        h->dft_model = nullptr;
        const std::string tmp = std::string(path) + ".q8_0.tmp";
        llama_model_quantize_params qp = llama_model_quantize_default_params();
        qp.ftype   = LLAMA_FTYPE_MOSTLY_Q8_0;
        qp.nthread = std::max(1, h->n_threads_batch);
        uint32_t qrc = 1;
        try {
            qrc = llama_model_quantize(path, tmp.c_str(), &qp);
        } catch (const std::exception & e) {
            set_error(std::string("Сжатие модели-помощника: ") + e.what());
        }
        if (qrc != 0 || std::rename(tmp.c_str(), path) != 0) {
            std::remove(tmp.c_str());
            if (g_error.empty()) set_error("Не удалось сжать модель-помощник до Q8_0. " + log_tail());
            return -6;
        }
        h->dft_model = llama_model_load_from_file(path, mp);
        if (h->dft_model == nullptr) {
            set_error("Не удалось загрузить сжатую модель-помощник. " + log_tail());
            return -2;
        }
    }
    if (!common_speculative_are_compatible(h->model, h->dft_model)) {
        set_error("Модель-помощник не подходит к основной модели (другой словарь)");
        llmb_unload_draft(handle);
        return -3;
    }

    llama_context_params cp = llama_context_default_params();
    cp.ctx_type              = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_ctx                 = llama_n_ctx(h->ctx);
    cp.n_batch               = llama_n_batch(h->ctx);
    cp.n_ubatch              = 512;
    cp.n_seq_max             = 1;
    cp.n_rs_seq              = 0;
    cp.n_outputs_max         = 1;
    cp.n_outputs_max_per_seq = 1;
    cp.n_threads             = h->n_threads;
    cp.n_threads_batch       = h->n_threads_batch;
    cp.swa_full              = true;
    cp.ctx_other             = h->ctx;
    try {
        h->dft_ctx = llama_init_from_model(h->dft_model, cp);
    } catch (const std::exception & e) {
        set_error(std::string("Модель-помощник: ") + e.what());
    }
    if (h->dft_ctx == nullptr) {
        if (g_error.empty()) set_error("Модель-помощник не подходит (нужен Gemma 4 assistant). " + log_tail());
        llmb_unload_draft(handle);
        return -4;
    }

    common_params_speculative sp;
    sp.types            = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sp.draft.n_max      = std::max(1, n_draft);
    sp.draft.n_min      = 0;
    sp.draft.backend_sampling = false;
    sp.draft.ctx_tgt    = h->ctx;
    sp.draft.ctx_dft    = h->dft_ctx;
    try {
        h->spec = common_speculative_init(sp, 1);
    } catch (const std::exception & e) {
        set_error(std::string("Ускоритель: ") + e.what());
    }
    if (h->spec == nullptr) {
        if (g_error.empty()) set_error("Не удалось включить ускоритель");
        llmb_unload_draft(handle);
        return -5;
    }
    h->n_draft_max = std::max(1, n_draft);
    // The draft needs the target's hidden states for the tokens already in the
    // cache: start from an empty cache so the next prompt is evaluated again.
    reset_memory(h);
    return 0;
}

void llmb_unload_draft(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h == nullptr || h->generating) return;
    if (h->spec)  { common_speculative_free(h->spec); h->spec = nullptr; }
    if (h->csmpl) { common_sampler_free(h->csmpl); h->csmpl = nullptr; }
    if (h->dft_ctx)   { llama_free(h->dft_ctx); h->dft_ctx = nullptr; }
    if (h->dft_model) { llama_model_free(h->dft_model); h->dft_model = nullptr; }
    if (h->ctx) {
        llama_set_embeddings_nextn(h->ctx, false, false);
        reset_memory(h);
    }
}

void llmb_abort(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    if (h) {
        h->abort_flag = true;
    }
}

int32_t llmb_last_prompt_tokens(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->stats.n_prompt : 0;
}

int32_t llmb_last_reused_tokens(void * handle) {
    auto * h = static_cast<llmb_ctx *>(handle);
    return h ? h->stats.n_reused : 0;
}

void llmb_free(void * handle) {
    free_ctx(static_cast<llmb_ctx *>(handle));
}

} // extern "C"
