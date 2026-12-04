#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "crater/thread_pool.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0600
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#include <process.h>
#include <windows.h>

typedef HANDLE crater_thread_t;
typedef SRWLOCK crater_mutex_t;
typedef CONDITION_VARIABLE crater_cond_t;

#define CRATER_MUTEX_INITIALIZER SRWLOCK_INIT
#define crater_mutex_init(m) InitializeSRWLock(m)
#define crater_mutex_destroy(m) ((void)(m))
#define crater_mutex_lock(m) AcquireSRWLockExclusive(m)
#define crater_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define crater_mutex_trylock(m) (TryAcquireSRWLockExclusive(m) != 0)

#define crater_cond_init(c) InitializeConditionVariable(c)
#define crater_cond_destroy(c) ((void)(c))
#define crater_cond_wait(c, m) SleepConditionVariableSRW((c), (m), INFINITE, 0)
#define crater_cond_signal(c) WakeConditionVariable(c)
#define crater_cond_broadcast(c) WakeAllConditionVariable(c)

typedef unsigned crater_thread_ret_t;
#define CRATER_THREAD_CALL __stdcall
#define CRATER_THREAD_RET_ZERO 0u
#else
#include <pthread.h>
#include <unistd.h>

typedef pthread_t crater_thread_t;
typedef pthread_mutex_t crater_mutex_t;
typedef pthread_cond_t crater_cond_t;

#define CRATER_MUTEX_INITIALIZER PTHREAD_MUTEX_INITIALIZER
#define crater_mutex_init(m) pthread_mutex_init((m), NULL)
#define crater_mutex_destroy(m) pthread_mutex_destroy(m)
#define crater_mutex_lock(m) pthread_mutex_lock(m)
#define crater_mutex_unlock(m) pthread_mutex_unlock(m)
#define crater_mutex_trylock(m) (pthread_mutex_trylock(m) == 0)

#define crater_cond_init(c) pthread_cond_init((c), NULL)
#define crater_cond_destroy(c) pthread_cond_destroy(c)
#define crater_cond_wait(c, m) pthread_cond_wait((c), (m))
#define crater_cond_signal(c) pthread_cond_signal(c)
#define crater_cond_broadcast(c) pthread_cond_broadcast(c)

typedef void *crater_thread_ret_t;
#define CRATER_THREAD_CALL
#define CRATER_THREAD_RET_ZERO NULL
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) ||             \
    defined(_M_IX86)
#include <immintrin.h>
#define CRATER_CPU_PAUSE() _mm_pause()
#else
#define CRATER_CPU_PAUSE() ((void)0)
#endif

struct CraterThreadPool {
    size_t n_threads;
    crater_thread_t *threads;
    crater_mutex_t mu;
    crater_cond_t cv_work;
    crater_cond_t cv_done;
    atomic_bool shutdown;

    /* Active parallel-for job (serialized through job_mu) */
    crater_mutex_t job_mu;
    atomic_uint_fast64_t epoch;
    size_t total_items;
    size_t chunk_size;
    CraterParallelFn fn;
    void *ctx;
    atomic_size_t next_item;
    atomic_size_t workers_remaining;
};

typedef struct WorkerArg {
    CraterThreadPool *pool;
    size_t worker_id;
} WorkerArg;

static void execute_chunks(CraterThreadPool *pool, size_t worker_id) {
    const size_t total = pool->total_items;
    const size_t chunk = pool->chunk_size;
    CraterParallelFn fn = pool->fn;
    void *ctx = pool->ctx;
    for (;;) {
        size_t start = atomic_fetch_add_explicit(&pool->next_item, chunk,
                                                 memory_order_relaxed);
        if (start >= total) {
            break;
        }
        size_t end = start + chunk;
        if (end > total) {
            end = total;
        }
        fn(start, end, worker_id, ctx);
    }
}

static crater_thread_ret_t CRATER_THREAD_CALL worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    CraterThreadPool *pool = wa->pool;
    size_t worker_id = wa->worker_id;
    free(wa);

    uint64_t seen_epoch = 0u;
    for (;;) {
        crater_mutex_lock(&pool->mu);
        while (!atomic_load_explicit(&pool->shutdown, memory_order_relaxed) &&
               atomic_load_explicit(&pool->epoch, memory_order_relaxed) ==
                   seen_epoch) {
            crater_cond_wait(&pool->cv_work, &pool->mu);
        }
        bool done = atomic_load_explicit(&pool->shutdown, memory_order_relaxed);
        seen_epoch = atomic_load_explicit(&pool->epoch, memory_order_relaxed);
        crater_mutex_unlock(&pool->mu);
        if (done) {
            break;
        }

        execute_chunks(pool, worker_id);

        if (atomic_fetch_sub_explicit(&pool->workers_remaining, 1u,
                                      memory_order_acq_rel) == 1u) {
            crater_mutex_lock(&pool->mu);
            crater_cond_signal(&pool->cv_done);
            crater_mutex_unlock(&pool->mu);
        }
    }
    return CRATER_THREAD_RET_ZERO;
}

static size_t detect_hw_threads(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors <= 1u) {
        return 1u;
    }
    return (size_t)si.dwNumberOfProcessors;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 1) {
        return 1u;
    }
    return (size_t)n;
#endif
}

CraterThreadPool *crater_pool_create(size_t n_threads) {
    if (n_threads == 0u) {
        n_threads = detect_hw_threads();
    }
    CraterThreadPool *pool = (CraterThreadPool *)calloc(1u, sizeof(*pool));
    if (!pool) {
        return NULL;
    }
    pool->n_threads = n_threads;
    crater_mutex_init(&pool->mu);
    crater_mutex_init(&pool->job_mu);
    crater_cond_init(&pool->cv_work);
    crater_cond_init(&pool->cv_done);
    atomic_init(&pool->shutdown, false);
    atomic_init(&pool->epoch, 0u);
    atomic_init(&pool->next_item, 0u);
    atomic_init(&pool->workers_remaining, 0u);

    if (n_threads > 1u) {
        size_t n_bg = n_threads - 1u;
        pool->threads = (crater_thread_t *)calloc(n_bg, sizeof(crater_thread_t));
        if (!pool->threads) {
            crater_cond_destroy(&pool->cv_done);
            crater_cond_destroy(&pool->cv_work);
            crater_mutex_destroy(&pool->job_mu);
            crater_mutex_destroy(&pool->mu);
            free(pool);
            return NULL;
        }
        for (size_t i = 0u; i < n_bg; ++i) {
            WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
            if (!wa) {
                pool->n_threads = i + 1u;
                break;
            }
            wa->pool = pool;
            wa->worker_id = i + 1u;
#ifdef _WIN32
            uintptr_t h = _beginthreadex(NULL, 0u, worker_main, wa, 0u, NULL);
            if (h == 0u) {
                free(wa);
                pool->n_threads = i + 1u;
                break;
            }
            pool->threads[i] = (HANDLE)h;
#else
            if (pthread_create(&pool->threads[i], NULL, worker_main, wa) != 0) {
                free(wa);
                pool->n_threads = i + 1u;
                break;
            }
#endif
        }
    }
    return pool;
}

void crater_pool_destroy(CraterThreadPool *pool) {
    if (!pool) {
        return;
    }
    if (pool->n_threads > 1u && pool->threads) {
        crater_mutex_lock(&pool->mu);
        atomic_store_explicit(&pool->shutdown, true, memory_order_release);
        crater_cond_broadcast(&pool->cv_work);
        crater_mutex_unlock(&pool->mu);

        for (size_t i = 0u; i < pool->n_threads - 1u; ++i) {
#ifdef _WIN32
            WaitForSingleObject(pool->threads[i], INFINITE);
            CloseHandle(pool->threads[i]);
#else
            pthread_join(pool->threads[i], NULL);
#endif
        }
        free(pool->threads);
    }
    crater_cond_destroy(&pool->cv_done);
    crater_cond_destroy(&pool->cv_work);
    crater_mutex_destroy(&pool->job_mu);
    crater_mutex_destroy(&pool->mu);
    free(pool);
}

size_t crater_pool_num_threads(const CraterThreadPool *pool) {
    return pool ? pool->n_threads : 1u;
}

void crater_pool_parallel_for(CraterThreadPool *pool, size_t total_items,
                              size_t min_grain, CraterParallelFn fn, void *ctx) {
    if (!fn || total_items == 0u) {
        return;
    }
    if (min_grain == 0u) {
        min_grain = 1u;
    }
    if (!pool || pool->n_threads <= 1u || total_items <= min_grain) {
        fn(0u, total_items, 0u, ctx);
        return;
    }

    /* Prevent nested parallel_for deadlocks: run nested calls inline. */
    if (!crater_mutex_trylock(&pool->job_mu)) {
        fn(0u, total_items, 0u, ctx);
        return;
    }

    size_t target_chunks = pool->n_threads * 4u;
    size_t chunk = (total_items + target_chunks - 1u) / target_chunks;
    if (chunk < min_grain) {
        chunk = min_grain;
    }

    pool->total_items = total_items;
    pool->chunk_size = chunk;
    pool->fn = fn;
    pool->ctx = ctx;
    atomic_store_explicit(&pool->next_item, 0u, memory_order_relaxed);
    atomic_store_explicit(&pool->workers_remaining, pool->n_threads - 1u,
                          memory_order_relaxed);

    crater_mutex_lock(&pool->mu);
    atomic_fetch_add_explicit(&pool->epoch, 1u, memory_order_release);
    crater_cond_broadcast(&pool->cv_work);
    crater_mutex_unlock(&pool->mu);

    /* Calling thread acts as worker 0 */
    execute_chunks(pool, 0u);

    crater_mutex_lock(&pool->mu);
    while (atomic_load_explicit(&pool->workers_remaining,
                                memory_order_acquire) > 0u) {
        crater_cond_wait(&pool->cv_done, &pool->mu);
    }
    crater_mutex_unlock(&pool->mu);

    crater_mutex_unlock(&pool->job_mu);
}

static crater_mutex_t g_pool_mu = CRATER_MUTEX_INITIALIZER;
static CraterThreadPool *g_pool = NULL;
static size_t g_requested_threads = 0u;
static bool g_atexit_registered = false;

static void destroy_global_pool_atexit(void) {
    if (g_pool) {
        crater_pool_destroy(g_pool);
        g_pool = NULL;
    }
}

void crater_set_num_threads(size_t n_threads) {
    crater_mutex_lock(&g_pool_mu);
    g_requested_threads = n_threads;
    if (g_pool) {
        size_t eff = n_threads == 0u ? detect_hw_threads() : n_threads;
        if (g_pool->n_threads != eff) {
            crater_pool_destroy(g_pool);
            g_pool = crater_pool_create(eff);
        }
    }
    crater_mutex_unlock(&g_pool_mu);
}

size_t crater_get_num_threads(void) {
    crater_mutex_lock(&g_pool_mu);
    size_t n = g_pool ? g_pool->n_threads
                      : (g_requested_threads > 0u ? g_requested_threads
                                                  : detect_hw_threads());
    crater_mutex_unlock(&g_pool_mu);
    return n;
}

CraterThreadPool *crater_global_pool(void) {
    crater_mutex_lock(&g_pool_mu);
    if (!g_pool) {
        size_t n = g_requested_threads > 0u ? g_requested_threads
                                            : detect_hw_threads();
        g_pool = crater_pool_create(n);
        if (!g_atexit_registered) {
            atexit(destroy_global_pool_atexit);
            g_atexit_registered = true;
        }
    }
    CraterThreadPool *p = g_pool;
    crater_mutex_unlock(&g_pool_mu);
    return p;
}
