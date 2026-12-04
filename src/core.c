#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "crater/core.h"

#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||             \
    defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

const char *crater_status_str(CraterStatus status) {
    switch (status) {
    case CRATER_OK:
        return "OK";
    case CRATER_ERR_OOM:
        return "out of memory";
    case CRATER_ERR_INVALID_ARG:
        return "invalid argument";
    case CRATER_ERR_SHAPE:
        return "dimension/shape mismatch";
    case CRATER_ERR_NOT_FITTED:
        return "model is not fitted";
    case CRATER_ERR_NUMERICAL:
        return "numerical error";
    case CRATER_ERR_IO:
        return "I/O error";
    case CRATER_ERR_FORMAT:
        return "invalid binary format or checksum mismatch";
    case CRATER_ERR_UNSUPPORTED:
        return "unsupported operation";
    case CRATER_ERR_INTERNAL:
        return "internal error";
    default:
        return "unknown error";
    }
}

void crater_error_clear(CraterError *err) {
    if (!err) {
        return;
    }
    err->code = CRATER_OK;
    err->message[0] = '\0';
}

void crater_error_set(CraterError *err, CraterStatus code, const char *fmt,
                      ...) {
    if (!err) {
        return;
    }
    err->code = code;
    if (!fmt) {
        snprintf(err->message, sizeof(err->message), "%s",
                 crater_status_str(code));
        return;
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(err->message, sizeof(err->message), fmt, args);
    va_end(args);
}

#if defined(_MSC_VER) && !defined(__clang__)
static __declspec(thread) CraterError g_last_err = {CRATER_OK, ""};
#else
static _Thread_local CraterError g_last_err = {CRATER_OK, ""};
#endif

const CraterError *crater_last_error(void) {
    return &g_last_err;
}

void crater_clear_last_error(void) {
    crater_error_clear(&g_last_err);
}

CraterStatus crater_set_last_error(CraterStatus code, const char *fmt, ...) {
    g_last_err.code = code;
    if (!fmt) {
        snprintf(g_last_err.message, sizeof(g_last_err.message), "%s",
                 crater_status_str(code));
        return code;
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_last_err.message, sizeof(g_last_err.message), fmt, args);
    va_end(args);
    return code;
}

CraterStatus crater_validate_sample_weight(const double *sample_weight, size_t n,
                                           double *sum_out) {
    if (!sample_weight) {
        if (sum_out) {
            *sum_out = (double)n;
        }
        return CRATER_OK;
    }
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double w = sample_weight[i];
        if (!isfinite(w) || w < 0.0) {
            return crater_set_last_error(
                CRATER_ERR_INVALID_ARG,
                "sample_weight[%zu] must be finite and non-negative", i);
        }
        sum += w;
    }
    if (!(sum > 0.0)) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "sample_weight sum must be strictly positive");
    }
    if (sum_out) {
        *sum_out = sum;
    }
    return CRATER_OK;
}

CraterStatus crater_compute_clf_weights(const int64_t *y_idx, size_t n,
                                        size_t n_classes,
                                        const double *sample_weight,
                                        bool balanced, double **out_weights) {
    *out_weights = NULL;
    double tot_w = 0.0;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, &tot_w);
    if (st != CRATER_OK) {
        return st;
    }
    if (!sample_weight && !balanced) {
        return CRATER_OK;
    }
    double *w = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * sizeof(double));
    if (!w) {
        return CRATER_ERR_OOM;
    }
    if (sample_weight) {
        memcpy(w, sample_weight, n * sizeof(double));
    } else {
        for (size_t i = 0u; i < n; ++i) {
            w[i] = 1.0;
        }
    }
    if (balanced && n_classes > 0u) {
        double *cw = (double *)calloc(n_classes, sizeof(double));
        if (!cw) {
            crater_aligned_free(w);
            return CRATER_ERR_OOM;
        }
        for (size_t i = 0u; i < n; ++i) {
            cw[y_idx[i]] += w[i];
        }
        for (size_t c = 0u; c < n_classes; ++c) {
            cw[c] = (cw[c] > 0.0) ? (tot_w / ((double)n_classes * cw[c])) : 0.0;
        }
        for (size_t i = 0u; i < n; ++i) {
            w[i] *= cw[y_idx[i]];
        }
        free(cw);
    }
    *out_weights = w;
    return CRATER_OK;
}

static atomic_int g_cpu_init = 0;
static CraterCpuFeatures g_cpu_features = {false, false, false, false, false};

CraterCpuFeatures crater_cpu_features(void) {
    if (atomic_load_explicit(&g_cpu_init, memory_order_acquire) == 2) {
        return g_cpu_features;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(&g_cpu_init, &expected, 1,
                                                memory_order_acq_rel,
                                                memory_order_acquire)) {
        CraterCpuFeatures f = {false, false, false, false, false};
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) ||             \
    defined(_M_IX86)
#if defined(_MSC_VER)
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        unsigned int max_leaf = (unsigned int)regs[0];
        if (max_leaf >= 1u) {
            __cpuid(regs, 1);
            unsigned int ecx = (unsigned int)regs[2];
            f.sse42 = (ecx & (1u << 20u)) != 0u;
            f.fma = (ecx & (1u << 12u)) != 0u;
            bool osxsave = (ecx & (1u << 27u)) != 0u;
            bool avx = (ecx & (1u << 28u)) != 0u;
            if (osxsave && avx && max_leaf >= 7u) {
                int regs7[4] = {0, 0, 0, 0};
                __cpuidex(regs7, 7, 0);
                unsigned int ebx7 = (unsigned int)regs7[1];
                f.avx2 = (ebx7 & (1u << 5u)) != 0u;
                f.avx512f = (ebx7 & (1u << 16u)) != 0u;
            }
        }
#else
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        unsigned int max_leaf = __get_cpuid_max(0, NULL);
        if (max_leaf >= 1u) {
            __cpuid(1, eax, ebx, ecx, edx);
            f.sse42 = (ecx & (1u << 20u)) != 0u;
            f.fma = (ecx & (1u << 12u)) != 0u;
            bool osxsave = (ecx & (1u << 27u)) != 0u;
            bool avx = (ecx & (1u << 28u)) != 0u;
            if (osxsave && avx && max_leaf >= 7u) {
                unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
                __cpuid_count(7, 0, eax7, ebx7, ecx7, edx7);
                f.avx2 = (ebx7 & (1u << 5u)) != 0u;
                f.avx512f = (ebx7 & (1u << 16u)) != 0u;
            }
        }
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
        f.neon = true;
#endif
        g_cpu_features = f;
        atomic_store_explicit(&g_cpu_init, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_cpu_init, memory_order_acquire) != 2) {
        }
    }
    return g_cpu_features;
}

const char *crater_math_backend_name(void) {
#if defined(CRATER_HAVE_OPENBLAS) && defined(CRATER_HAVE_LAPACKE)
    return "OpenBLAS + LAPACKE";
#elif defined(CRATER_HAVE_OPENBLAS)
    return "OpenBLAS + Native C11 LAPACK";
#elif defined(__AVX2__) && defined(__FMA__)
    return "Native C11 + AVX2/FMA";
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    CraterCpuFeatures f = crater_cpu_features();
    if (f.avx2 && f.fma) {
        return "Native C11 + AVX2/FMA (runtime)";
    }
    return "Native C11 (Scalar)";
#elif defined(__aarch64__)
    return "Native C11 + ARM64 NEON";
#else
    return "Native C11 (Scalar)";
#endif
}

double crater_wall_time_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

void *crater_aligned_alloc(size_t alignment, size_t size) {
    if (alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
    if (size == 0u) {
        size = alignment;
    }
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
#endif
}

void *crater_aligned_calloc(size_t alignment, size_t count, size_t elem_size) {
    if (count > 0u && elem_size > SIZE_MAX / count) {
        return NULL;
    }
    size_t total = count * elem_size;
    void *ptr = crater_aligned_alloc(alignment, total);
    if (ptr && total > 0u) {
        memset(ptr, 0, total);
    }
    return ptr;
}

void crater_aligned_free(void *ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

void crater_arena_init(CraterArena *arena, size_t default_block_size) {
    arena->head = NULL;
    arena->default_block_size =
        default_block_size >= 4096u ? default_block_size : 65536u;
}

static uintptr_t align_up_ptr(uintptr_t val, size_t align) {
    return (val + (uintptr_t)(align - 1u)) & ~(uintptr_t)(align - 1u);
}

void *crater_arena_alloc(CraterArena *arena, size_t size, size_t align) {
    if (align == 0u) {
        align = 8u;
    }
    if (size == 0u) {
        size = 1u;
    }
    CraterArenaBlock *blk = arena->head;
    if (blk) {
        uintptr_t base = (uintptr_t)blk->data;
        uintptr_t cur = base + (uintptr_t)blk->used;
        uintptr_t aligned = align_up_ptr(cur, align);
        size_t offset = (size_t)(aligned - base);
        if (offset <= blk->capacity && size <= blk->capacity - offset) {
            blk->used = offset + size;
            return (void *)aligned;
        }
    }
    size_t cap = arena->default_block_size;
    size_t needed = size + align;
    if (needed > cap) {
        cap = needed;
    }
    CraterArenaBlock *nb = (CraterArenaBlock *)malloc(sizeof(CraterArenaBlock) + cap);
    if (!nb) {
        return NULL;
    }
    nb->next = arena->head;
    nb->capacity = cap;
    nb->used = 0u;
    arena->head = nb;
    uintptr_t base = (uintptr_t)nb->data;
    uintptr_t aligned = align_up_ptr(base, align);
    size_t offset = (size_t)(aligned - base);
    nb->used = offset + size;
    return (void *)aligned;
}

void crater_arena_reset(CraterArena *arena) {
    CraterArenaBlock *blk = arena->head;
    if (!blk) {
        return;
    }
    CraterArenaBlock *cur = blk->next;
    while (cur) {
        CraterArenaBlock *next = cur->next;
        free(cur);
        cur = next;
    }
    blk->next = NULL;
    blk->used = 0u;
}

void crater_arena_destroy(CraterArena *arena) {
    CraterArenaBlock *cur = arena->head;
    while (cur) {
        CraterArenaBlock *next = cur->next;
        free(cur);
        cur = next;
    }
    arena->head = NULL;
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

static uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

void crater_rng_seed(CraterRng *rng, uint64_t seed) {
    uint64_t sm = seed;
    rng->s[0] = splitmix64(&sm);
    rng->s[1] = splitmix64(&sm);
    rng->s[2] = splitmix64(&sm);
    rng->s[3] = splitmix64(&sm);
    rng->has_spare_normal = false;
    rng->spare_normal = 0.0;
}

uint64_t crater_rng_u64(CraterRng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ull, 7) * 9ull;
    const uint64_t t = rng->s[1] << 17u;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

double crater_rng_uniform(CraterRng *rng) {
    return (double)(crater_rng_u64(rng) >> 11u) * (1.0 / 9007199254740992.0);
}

double crater_rng_normal(CraterRng *rng) {
    if (rng->has_spare_normal) {
        rng->has_spare_normal = false;
        return rng->spare_normal;
    }
    double u1 = 0.0, u2 = 0.0;
    do {
        u1 = crater_rng_uniform(rng);
    } while (u1 <= 1e-300);
    u2 = crater_rng_uniform(rng);
    double r = sqrt(-2.0 * log(u1));
    double theta = 6.283185307179586476925286766559 * u2;
    rng->spare_normal = r * sin(theta);
    rng->has_spare_normal = true;
    return r * cos(theta);
}

size_t crater_rng_range(CraterRng *rng, size_t bound) {
    if (bound <= 1u) {
        return 0u;
    }
    uint64_t b = (uint64_t)bound;
    uint64_t threshold = (uint64_t)(-b) % b;
    for (;;) {
        uint64_t r = crater_rng_u64(rng);
        if (r >= threshold) {
            return (size_t)(r % b);
        }
    }
}

void crater_rng_shuffle_size(CraterRng *rng, size_t *arr, size_t n) {
    for (size_t i = n; i > 1u; --i) {
        size_t j = crater_rng_range(rng, i);
        size_t tmp = arr[i - 1u];
        arr[i - 1u] = arr[j];
        arr[j] = tmp;
    }
}

CraterStatus crater_matrix_init(CraterMatrix *m, size_t n_rows, size_t n_cols) {
    if (!m) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_matrix_init: null matrix pointer");
    }
    memset(m, 0, sizeof(*m));
    m->n_rows = n_rows;
    m->n_cols = n_cols;
    m->stride = n_cols;
    m->owns_data = true;
    if (n_rows == 0u || n_cols == 0u) {
        m->data = NULL;
        return CRATER_OK;
    }
    if (n_rows > SIZE_MAX / n_cols || (n_rows * n_cols) > SIZE_MAX / sizeof(double)) {
        return crater_set_last_error(
            CRATER_ERR_OOM, "crater_matrix_init: size overflow (%zu x %zu)",
            n_rows, n_cols);
    }
    m->data = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                             n_rows * n_cols * sizeof(double));
    if (!m->data) {
        m->n_rows = 0u;
        m->n_cols = 0u;
        m->stride = 0u;
        return crater_set_last_error(
            CRATER_ERR_OOM, "crater_matrix_init: allocation failed (%zu x %zu)",
            n_rows, n_cols);
    }
    return CRATER_OK;
}

CraterStatus crater_matrix_zeros(CraterMatrix *m, size_t n_rows, size_t n_cols) {
    CraterStatus st = crater_matrix_init(m, n_rows, n_cols);
    if (st == CRATER_OK && m->data && n_rows > 0u && n_cols > 0u) {
        memset(m->data, 0, n_rows * n_cols * sizeof(double));
    }
    return st;
}

CraterStatus crater_matrix_from_copy(CraterMatrix *m, const double *src,
                                     size_t n_rows, size_t n_cols) {
    if (!m || (!src && n_rows > 0u && n_cols > 0u)) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_matrix_init(m, n_rows, n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    if (n_rows > 0u && n_cols > 0u) {
        memcpy(m->data, src, n_rows * n_cols * sizeof(double));
    }
    return CRATER_OK;
}

CraterMatrix crater_matrix_wrap(double *data, size_t n_rows, size_t n_cols,
                                size_t stride) {
    CraterMatrix m;
    m.data = data;
    m.n_rows = n_rows;
    m.n_cols = n_cols;
    m.stride = stride >= n_cols ? stride : n_cols;
    m.owns_data = false;
    return m;
}

CraterMatrixView crater_matrix_as_view(const CraterMatrix *m) {
    CraterMatrixView v;
    v.data = m ? m->data : NULL;
    v.n_rows = m ? m->n_rows : 0u;
    v.n_cols = m ? m->n_cols : 0u;
    v.stride = m ? m->stride : 0u;
    return v;
}

CraterMatrixView crater_matrix_view_make(const double *data, size_t n_rows,
                                         size_t n_cols, size_t stride) {
    CraterMatrixView v;
    v.data = data;
    v.n_rows = n_rows;
    v.n_cols = n_cols;
    v.stride = stride >= n_cols ? stride : n_cols;
    return v;
}

CraterStatus crater_matrix_clone(const CraterMatrixView *src, CraterMatrix *dst) {
    if (!src || !dst) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_matrix_init(dst, src->n_rows, src->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    if (src->stride == src->n_cols) {
        if (src->n_rows > 0u && src->n_cols > 0u) {
            memcpy(dst->data, src->data,
                   src->n_rows * src->n_cols * sizeof(double));
        }
    } else {
        for (size_t i = 0u; i < src->n_rows; ++i) {
            memcpy(dst->data + i * dst->stride, src->data + i * src->stride,
                   src->n_cols * sizeof(double));
        }
    }
    return CRATER_OK;
}

CraterStatus crater_matrix_transpose(const CraterMatrixView *src,
                                     CraterMatrix *dst) {
    if (!src || !dst) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_matrix_init(dst, src->n_cols, src->n_rows);
    if (st != CRATER_OK) {
        return st;
    }
    const size_t B = 32u;
    for (size_t ii = 0u; ii < src->n_rows; ii += B) {
        size_t i_end = ii + B < src->n_rows ? ii + B : src->n_rows;
        for (size_t jj = 0u; jj < src->n_cols; jj += B) {
            size_t j_end = jj + B < src->n_cols ? jj + B : src->n_cols;
            for (size_t i = ii; i < i_end; ++i) {
                const double *srow = src->data + i * src->stride;
                for (size_t j = jj; j < j_end; ++j) {
                    dst->data[j * dst->stride + i] = srow[j];
                }
            }
        }
    }
    return CRATER_OK;
}

CraterStatus crater_matrix_from_columnar(const CraterColumnarView *src,
                                         CraterMatrix *dst) {
    if (!src || !dst || (!src->cols && src->n_cols > 0u)) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_matrix_init(dst, src->n_rows, src->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    const size_t n_rows = src->n_rows;
    const size_t n_cols = src->n_cols;
    const size_t RBLK = 64u;
    for (size_t r0 = 0u; r0 < n_rows; r0 += RBLK) {
        size_t r1 = r0 + RBLK < n_rows ? r0 + RBLK : n_rows;
        for (size_t c = 0u; c < n_cols; ++c) {
            const double *col = src->cols[c];
            const uint64_t *val = src->validities ? src->validities[c] : NULL;
            if (!val) {
                for (size_t r = r0; r < r1; ++r) {
                    dst->data[r * n_cols + c] = col[r];
                }
            } else {
                for (size_t r = r0; r < r1; ++r) {
                    dst->data[r * n_cols + c] =
                        crater_bitmap_is_valid(val, r) ? col[r] : (double)NAN;
                }
            }
        }
    }
    return CRATER_OK;
}

void crater_matrix_destroy(CraterMatrix *m) {
    if (!m) {
        return;
    }
    if (m->owns_data && m->data) {
        crater_aligned_free(m->data);
    }
    m->data = NULL;
    m->n_rows = 0u;
    m->n_cols = 0u;
    m->stride = 0u;
    m->owns_data = false;
}
