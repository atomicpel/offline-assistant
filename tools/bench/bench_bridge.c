// Benchmark / regression test for llm_bridge on a desktop or CI machine.
//
//   bench_bridge MODEL.gguf [threads,list] [busy_threads]
//
// Prints load time, speed per thread count (llmb_bench), and a realistic
// voice-assistant scenario: system prompt prefill, a question, a follow-up.
#define _POSIX_C_SOURCE 200809L
#include "llm_bridge.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static long rss_mb(void) {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { kb = atol(line + 6); break; }
    }
    fclose(f);
    return kb / 1024;
}

static atomic_int g_busy_stop;
static void * busy(void * arg) {
    (void) arg;
    volatile double x = 1.0;
    while (!atomic_load(&g_busy_stop)) { x = x * 1.0000001 + 0.5; }
    return NULL;
}

static const char * SYSTEM =
    "Ты — голосовой ассистент на телефоне, работаешь без интернета. "
    "Отвечай по-русски, кратко: одно-три предложения, подробнее — только если просят. "
    "Ответ озвучивается, поэтому без списков, разметки, эмодзи и ссылок. "
    "Свежих данных (погода, новости, курсы валют) у тебя нет — так и говори.\n"
    "Сегодня понедельник, 26 октября 2026 года.";

static void ask(void * h, const char ** roles, const char ** contents, int n, char * answer, size_t cap) {
    double t0 = now_ms();
    const char * te = getenv("TEMP");
    int rc = llmb_start(h, roles, contents, n, te ? (float) atof(te) : 0.6f, 0.95f, 300, false);
    if (rc != 0) {
        printf("  start rc=%d err=%s\n", rc, llmb_last_error());
        answer[0] = 0;
        return;
    }
    double t_first = -1;
    answer[0] = 0;
    const char * p;
    while ((p = llmb_next(h)) != NULL) {
        if (t_first < 0 && p[0]) t_first = now_ms() - t0;
        strncat(answer, p, cap - strlen(answer) - 1);
    }
    printf("  first visible %.0f ms, total %.0f ms, stats %s\n", t_first, now_ms() - t0, llmb_stats(h));
    printf("  answer: %s\n", answer);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [threads,list] [busy_threads]\n", argv[0]);
        return 1;
    }
    const char * list = argc > 2 ? argv[2] : "1,2,4";
    int busy_n = argc > 3 ? atoi(argv[3]) : 1;

    const int devices = llmb_init(getenv("BACKEND_DIR"));
    printf("devices=%d\n%s\n", devices, llmb_system_info());

    int threads[16], nt = 0;
    char tmp[128];
    snprintf(tmp, sizeof tmp, "%s", list);
    for (char * s = strtok(tmp, ","); s && nt < 16; s = strtok(NULL, ",")) threads[nt++] = atoi(s);
    int t_main = threads[nt - 1];

    double t0 = now_ms();
    void * h = llmb_load(argv[1], -1, 4096, t_main, t_main);
    if (!h) { printf("load failed: %s\n", llmb_last_error()); return 1; }
    printf("load %.0f ms, rss %ld MB, %s\n", now_ms() - t0, rss_mb(), llmb_model_info(h));

    printf("\n== speed (pp 64 tokens, tg 32 tokens)\n");
    for (int i = 0; i < nt; i++) {
        llmb_set_threads(h, threads[i], threads[i]);
        llmb_bench(h, 16, 4);  // warm-up
        printf("  threads %d: %s\n", threads[i], llmb_bench(h, 64, 32));
    }

    if (busy_n > 0) {
        printf("\n== speed with %d busy background thread(s) (like UI + speech)\n", busy_n);
        pthread_t bt[8];
        atomic_store(&g_busy_stop, 0);
        for (int i = 0; i < busy_n && i < 8; i++) pthread_create(&bt[i], NULL, busy, NULL);
        for (int i = 0; i < nt; i++) {
            llmb_set_threads(h, threads[i], threads[i]);
            printf("  threads %d: %s\n", threads[i], llmb_bench(h, 64, 32));
        }
        atomic_store(&g_busy_stop, 1);
        for (int i = 0; i < busy_n && i < 8; i++) pthread_join(bt[i], NULL);
    }

    llmb_set_threads(h, t_main, t_main);
    static char a1[16384], a2[16384];
    const char * roles[] = {"system", "user", "assistant", "user"};
    const char * contents[] = {SYSTEM, "цвета радуги", NULL, "А какой из них самый первый?"};

    printf("\n== cold question (no prefill), threads %d\n", t_main);
    ask(h, roles, contents, 2, a1, sizeof a1);

    llmb_bench(h, 8, 1);  // clears the cache
    printf("\n== prefill system prompt, then the same question\n");
    t0 = now_ms();
    int np = llmb_prefill(h, roles, contents, 1, false);
    printf("  prefill %d tokens in %.0f ms\n", np, now_ms() - t0);
    ask(h, roles, contents, 2, a1, sizeof a1);

    contents[2] = a1;
    t0 = now_ms();
    np = llmb_prefill(h, roles, contents, 3, false);
    printf("\n== prefill history after the answer: %d tokens in %.0f ms; follow-up question\n", np, now_ms() - t0);
    ask(h, roles, contents, 4, a2, sizeof a2);

    const char * draft = getenv("DRAFT");
    if (draft && draft[0]) {
        for (int n_draft = 2; n_draft <= 4; n_draft++) {
            t0 = now_ms();
            int rc = llmb_load_draft(h, draft, n_draft);
            printf("\n== speculative decoding, draft %d tokens: load rc=%d in %.0f ms %s\n", n_draft, rc, now_ms() - t0, rc ? llmb_last_error() : "");
            if (rc != 0) break;
            contents[2] = NULL;
            np = llmb_prefill(h, roles, contents, 1, false);
            printf("  prefill %d tokens\n", np);
            ask(h, roles, contents, 2, a1, sizeof a1);
            contents[2] = a1;
            llmb_prefill(h, roles, contents, 3, false);
            ask(h, roles, contents, 4, a2, sizeof a2);
            const char * long_q[] = {SYSTEM, "Расскажи подробно, как устроена радуга и почему она появляется после дождя."};
            ask(h, roles, long_q, 2, a2, sizeof a2);
        }
        llmb_unload_draft(h);
        printf("\n== after unloading the draft\n");
        ask(h, roles, contents, 2, a1, sizeof a1);
    }

    printf("\nrss %ld MB\n", rss_mb());
    llmb_free(h);
    printf("OK\n");
    return 0;
}
