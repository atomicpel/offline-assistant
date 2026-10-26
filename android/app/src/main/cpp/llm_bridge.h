// C API used from Dart (dart:ffi) to run a GGUF model with llama.cpp.
//
// Threading: one handle is driven from a single Dart isolate. Only
// llmb_abort() and llmb_load_progress() may be called from another thread.

#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Loads ggml CPU backends from `backend_dir` (Android: nativeLibraryDir).
// Pass NULL or "" to use the default search path. Safe to call repeatedly.
// Returns the number of registered backend devices.
int32_t llmb_init(const char * backend_dir);

// Backend devices and CPU features detected by llama.cpp (call llmb_init first).
const char * llmb_system_info(void);

// Loads a model. If fd >= 0 the model is read from that file descriptor
// (ownership is transferred), otherwise from `path`.
// n_threads: threads for generation, n_threads_batch: threads for prompt processing.
// Returns NULL on failure, see llmb_last_error().
void * llmb_load(const char * path, int32_t fd, int32_t n_ctx, int32_t n_threads, int32_t n_threads_batch);

// Progress of the model load that is currently running, 0..1.
float llmb_load_progress(void);

// Text of the last error (empty string if none). Valid until the next call.
const char * llmb_last_error(void);

// Short human-readable description of the loaded model.
const char * llmb_model_info(void * handle);

// Changes the number of threads without reloading the model.
void llmb_set_threads(void * handle, int32_t n_threads, int32_t n_threads_batch);

// Evaluates the part of the prompt that does not depend on the next user
// message (system prompt + history) so that the next llmb_start() only has
// to process the new question. Returns the number of newly evaluated tokens
// (0 if everything was cached already) or a negative value on error/abort.
int32_t llmb_prefill(void * handle,
                     const char ** roles, const char ** contents, int32_t n_msgs,
                     bool enable_thinking);

// Prepares a reply to the conversation `roles`/`contents` (n_msgs entries,
// roles are "system", "user" or "assistant"): renders the model's chat
// template, reuses the matching prefix of the KV cache and evaluates the rest.
// temperature <= 0 means greedy decoding.
// Returns 0 on success, -2 if the conversation does not fit the context,
// another negative value on error.
int32_t llmb_start(void * handle,
                   const char ** roles, const char ** contents, int32_t n_msgs,
                   float temperature, float top_p, int32_t max_tokens,
                   bool enable_thinking);

// Returns the next chunk of generated text (always complete UTF-8, may be ""),
// or NULL when generation has finished. See llmb_stop_reason().
const char * llmb_next(void * handle);

// 0 - running, 1 - end of turn, 2 - max tokens, 3 - context full,
// 4 - aborted, 5 - error.
int32_t llmb_stop_reason(void * handle);

// Statistics of the last llmb_start()/llmb_next() run as a JSON object:
// prompt (tokens in the prompt), reused (taken from the cache), prompt_ms,
// gen (generated tokens), hidden (control tokens not shown), gen_ms,
// first_ms (from llmb_start to the first token), majflt (page faults that
// had to read from storage), threads, threads_batch.
const char * llmb_stats(void * handle);

// Measures speed with random tokens: n_prompt tokens processed as one prompt,
// then n_gen tokens generated one by one. Clears the KV cache before and
// after. Returns JSON {"pp": tokens/s, "tg": tokens/s, "pp_ms":..., "tg_ms":...}
// or an empty string on error.
const char * llmb_bench(void * handle, int32_t n_prompt, int32_t n_gen);

// Requests the running prompt evaluation / generation to stop as soon as
// possible. Thread-safe.
void llmb_abort(void * handle);

// Number of tokens in the last rendered prompt and how many of them were
// taken from the cache (for diagnostics).
int32_t llmb_last_prompt_tokens(void * handle);
int32_t llmb_last_reused_tokens(void * handle);

// Renders the chat template without evaluating it (for diagnostics).
const char * llmb_render(void * handle,
                         const char ** roles, const char ** contents, int32_t n_msgs,
                         bool enable_thinking);

// Speculative decoding: loads a draft model (Gemma 4 assistant / MTP) that
// proposes n_draft tokens per step for the main model to check in one pass.
// Returns 0 on success; the KV cache is cleared. See llmb_last_error().
int32_t llmb_load_draft(void * handle, const char * path, int32_t n_draft);
void    llmb_unload_draft(void * handle);

void llmb_free(void * handle);

#ifdef __cplusplus
}
#endif
