#ifndef CRATER_CORE_H
#define CRATER_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CRATER_VERSION_MAJOR 1
#define CRATER_VERSION_MINOR 0
#define CRATER_VERSION_PATCH 0
#define CRATER_VERSION_STRING "1.0.0"

#if defined(CRATER_SHARED)
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(CRATER_BUILDING_LIB)
#define CRATER_API __declspec(dllexport)
#else
#define CRATER_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define CRATER_API __attribute__((visibility("default")))
#else
#define CRATER_API
#endif
#else
#define CRATER_API
#endif

#define CRATER_CACHE_LINE 64u
#define CRATER_SIMD_ALIGN 64u

#if defined(__GNUC__) || defined(__clang__)
#define CRATER_LIKELY(x) __builtin_expect(!!(x), 1)
#define CRATER_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CRATER_INLINE static inline __attribute__((always_inline))
#define CRATER_RESTRICT __restrict__
#else
#define CRATER_LIKELY(x) (x)
#define CRATER_UNLIKELY(x) (x)
#define CRATER_INLINE static inline
#define CRATER_RESTRICT restrict
#endif

typedef enum CraterStatus {
    CRATER_OK = 0,
    CRATER_ERR_OOM = 1,
    CRATER_ERR_INVALID_ARG = 2,
    CRATER_ERR_SHAPE = 3,
    CRATER_ERR_NOT_FITTED = 4,
    CRATER_ERR_NUMERICAL = 5,
    CRATER_ERR_IO = 6,
    CRATER_ERR_FORMAT = 7,
    CRATER_ERR_UNSUPPORTED = 8,
    CRATER_ERR_INTERNAL = 9
} CraterStatus;

typedef struct CraterError {
    CraterStatus code;
    char message[256];
} CraterError;

CRATER_API const char *crater_status_str(CraterStatus status);
CRATER_API void crater_error_clear(CraterError *err);
CRATER_API void crater_error_set(CraterError *err, CraterStatus code, const char *fmt, ...);

/* Thread-local structured error diagnostics populated on API failures. */
CRATER_API const CraterError *crater_last_error(void);
CRATER_API void crater_clear_last_error(void);
CRATER_API CraterStatus crater_set_last_error(CraterStatus code, const char *fmt, ...);

/* Sample-weight validation and balanced class-weight computation helpers. */
CRATER_API CraterStatus crater_validate_sample_weight(const double *sample_weight, size_t n,
                                           double *sum_out);
CRATER_API CraterStatus crater_compute_clf_weights(const int64_t *y_idx, size_t n,
                                        size_t n_classes,
                                        const double *sample_weight,
                                        bool balanced, double **out_weights);

/* Runtime CPU SIMD capability detection (thread-safe, cached). */
typedef struct CraterCpuFeatures {
    bool sse42;
    bool avx2;
    bool fma;
    bool avx512f;
    bool neon;
} CraterCpuFeatures;

CRATER_API CraterCpuFeatures crater_cpu_features(void);
CRATER_API const char *crater_math_backend_name(void);

/* Monotonic high-resolution wall clock in seconds. */
CRATER_API double crater_wall_time_sec(void);

/* 64-byte aligned heap allocation for SIMD-friendly buffers. */
CRATER_API void *crater_aligned_alloc(size_t alignment, size_t size);
CRATER_API void *crater_aligned_calloc(size_t alignment, size_t count, size_t elem_size);
CRATER_API void crater_aligned_free(void *ptr);

/* Bump-pointer arena allocator for fast scratch & tree node storage. */
typedef struct CraterArenaBlock {
    struct CraterArenaBlock *next;
    size_t capacity;
    size_t used;
    uint8_t data[];
} CraterArenaBlock;

typedef struct CraterArena {
    CraterArenaBlock *head;
    size_t default_block_size;
} CraterArena;

CRATER_API void crater_arena_init(CraterArena *arena, size_t default_block_size);
CRATER_API void *crater_arena_alloc(CraterArena *arena, size_t size, size_t align);
CRATER_API void crater_arena_reset(CraterArena *arena);
CRATER_API void crater_arena_destroy(CraterArena *arena);

/* Deterministic xoshiro256** PRNG seeded via SplitMix64. */
typedef struct CraterRng {
    uint64_t s[4];
    bool has_spare_normal;
    double spare_normal;
} CraterRng;

CRATER_API void crater_rng_seed(CraterRng *rng, uint64_t seed);
CRATER_API uint64_t crater_rng_u64(CraterRng *rng);
CRATER_API double crater_rng_uniform(CraterRng *rng); /* [0, 1) */
CRATER_API double crater_rng_normal(CraterRng *rng);  /* N(0, 1) */
CRATER_API size_t crater_rng_range(CraterRng *rng, size_t bound);
CRATER_API void crater_rng_shuffle_size(CraterRng *rng, size_t *arr, size_t n);

/*
 * Dense row-major double matrix (n_rows x n_cols).
 * stride is the number of doubles between consecutive rows (>= n_cols).
 * When owns_data == false, crater_matrix_destroy() does not free data.
 */
typedef struct CraterMatrix {
    double *data;
    size_t n_rows;
    size_t n_cols;
    size_t stride;
    bool owns_data;
} CraterMatrix;

typedef struct CraterMatrixView {
    const double *data;
    size_t n_rows;
    size_t n_cols;
    size_t stride;
} CraterMatrixView;

/*
 * Zero-copy columnar view (Structure-of-Arrays) for direct ingestion from
 * columnar dataframe engines such as crunch (CrTable / CrColumn).
 * validities[j] may be NULL (no nulls) or a 1-bit/row LSB-first validity bitmap.
 */
typedef struct CraterColumnarView {
    size_t n_rows;
    size_t n_cols;
    const double *const *cols;
    const uint64_t *const *validities;
} CraterColumnarView;

CRATER_API CraterStatus crater_matrix_init(CraterMatrix *m, size_t n_rows, size_t n_cols);
CRATER_API CraterStatus crater_matrix_zeros(CraterMatrix *m, size_t n_rows, size_t n_cols);
CRATER_API CraterStatus crater_matrix_from_copy(CraterMatrix *m, const double *src,
                                     size_t n_rows, size_t n_cols);
CRATER_API CraterMatrix crater_matrix_wrap(double *data, size_t n_rows, size_t n_cols,
                                size_t stride);
CRATER_API CraterMatrixView crater_matrix_as_view(const CraterMatrix *m);
CRATER_API CraterMatrixView crater_matrix_view_make(const double *data, size_t n_rows,
                                         size_t n_cols, size_t stride);
CRATER_API CraterStatus crater_matrix_clone(const CraterMatrixView *src, CraterMatrix *dst);
CRATER_API CraterStatus crater_matrix_transpose(const CraterMatrixView *src,
                                     CraterMatrix *dst);
CRATER_API CraterStatus crater_matrix_from_columnar(const CraterColumnarView *src,
                                         CraterMatrix *dst);
CRATER_API void crater_matrix_destroy(CraterMatrix *m);

CRATER_INLINE double crater_mat_get(const CraterMatrixView *m, size_t r,
                                    size_t c) {
    return m->data[r * m->stride + c];
}

CRATER_INLINE void crater_mat_set(CraterMatrix *m, size_t r, size_t c,
                                  double val) {
    m->data[r * m->stride + c] = val;
}

CRATER_INLINE bool crater_bitmap_is_valid(const uint64_t *validity,
                                          size_t row) {
    if (!validity) {
        return true;
    }
    return ((validity[row >> 6u] >> (row & 63u)) & 1ull) != 0ull;
}

#ifdef __cplusplus
}
#endif

#endif /* CRATER_CORE_H */
