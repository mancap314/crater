#ifndef CRATER_THREAD_POOL_H
#define CRATER_THREAD_POOL_H

#include "crater/core.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CraterThreadPool CraterThreadPool;

typedef void (*CraterParallelFn)(size_t start, size_t end, size_t worker_id,
                                 void *ctx);

/*
 * Global persistent thread pool lazily initialized with up to hardware cores.
 * Call crater_set_num_threads() to override concurrency (0 = auto-detect).
 */
CRATER_API void crater_set_num_threads(size_t n_threads);
CRATER_API size_t crater_get_num_threads(void);
CRATER_API CraterThreadPool *crater_global_pool(void);

CRATER_API CraterThreadPool *crater_pool_create(size_t n_threads);
CRATER_API void crater_pool_destroy(CraterThreadPool *pool);
CRATER_API size_t crater_pool_num_threads(const CraterThreadPool *pool);

/*
 * Executes fn(chunk_start, chunk_end, worker_id, ctx) across [0, total_items).
 * Uses dynamic chunk stealing with chunk size >= min_grain.
 * Falls back to inline serial execution when total_items <= min_grain or n_threads <= 1.
 */
CRATER_API void crater_pool_parallel_for(CraterThreadPool *pool, size_t total_items,
                              size_t min_grain, CraterParallelFn fn, void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_THREAD_POOL_H */
