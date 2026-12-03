#include "crater/core.h"
#include "crater/math.h"
#include "crater/serialize.h"
#include "crater/thread_pool.h"
#include "test_common.h"

#include <stdatomic.h>
#include <string.h>

static void test_core_arena_rng(void) {
    CraterCpuFeatures cpu = crater_cpu_features();
    const char *backend = crater_math_backend_name();
    TEST_ASSERT(backend != NULL && strlen(backend) > 0u);
#if defined(__x86_64__)
    if (cpu.avx2 && cpu.fma) {
        TEST_ASSERT(strstr(backend, "AVX2") != NULL ||
                    strstr(backend, "OpenBLAS") != NULL);
    }
#endif
    (void)cpu;

    /* Thread-local error diagnostics */
    crater_clear_last_error();
    TEST_ASSERT(crater_last_error()->code == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(NULL, 4u, 4u) == CRATER_ERR_INVALID_ARG);
    TEST_ASSERT(crater_last_error()->code == CRATER_ERR_INVALID_ARG);
    TEST_ASSERT(strlen(crater_last_error()->message) > 0u);
    crater_clear_last_error();
    TEST_ASSERT(crater_last_error()->code == CRATER_OK);

    /* Corrupted serialization header sets structured error */
    uint8_t bad[16] = {0};
    CraterReader rd;
    crater_reader_init(&rd, bad, sizeof(bad));
    TEST_ASSERT(crater_reader_verify_model(&rd, CRATER_MODEL_LINEAR_REG, NULL) ==
                CRATER_ERR_FORMAT);
    TEST_ASSERT(crater_last_error()->code == CRATER_ERR_FORMAT);
    TEST_ASSERT(strstr(crater_last_error()->message, "magic") != NULL);
    crater_clear_last_error();

    CraterArena arena;
    crater_arena_init(&arena, 4096u);
    for (int i = 0; i < 1000; ++i) {
        double *p = (double *)crater_arena_alloc(&arena, 64u * sizeof(double), 64u);
        TEST_ASSERT(p != NULL);
        TEST_ASSERT(((uintptr_t)p & 63u) == 0u);
        p[0] = (double)i;
    }
    crater_arena_reset(&arena);
    void *p2 = crater_arena_alloc(&arena, 128u, 16u);
    TEST_ASSERT(p2 != NULL);
    crater_arena_destroy(&arena);

    CraterRng rng;
    crater_rng_seed(&rng, 42u);
    double sum = 0.0;
    for (int i = 0; i < 10000; ++i) {
        double u = crater_rng_uniform(&rng);
        TEST_ASSERT(u >= 0.0 && u < 1.0);
        sum += crater_rng_normal(&rng);
    }
    TEST_ASSERT_NEAR(sum / 10000.0, 0.0, 0.05);
}

static void sum_worker(size_t start, size_t end, size_t worker_id, void *ctx) {
    (void)worker_id;
    atomic_long *acc = (atomic_long *)ctx;
    long local = 0;
    for (size_t i = start; i < end; ++i) {
        local += (long)i;
    }
    atomic_fetch_add(acc, local);
}

static void test_thread_pool(void) {
    atomic_long total = 0;
    const size_t N = 100000u;
    crater_pool_parallel_for(crater_global_pool(), N, 1024u, sum_worker, &total);
    long expected = (long)((N * (N - 1u)) / 2u);
    TEST_ASSERT(atomic_load(&total) == expected);
}

static void test_blas_gemm_and_syrk(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 123u);
    const size_t M = 73u, N = 67u, K = 59u;
    CraterMatrix A, B, C, C_ref, At, Bt;
    TEST_ASSERT(crater_matrix_init(&A, M, K) == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(&B, K, N) == CRATER_OK);
    TEST_ASSERT(crater_matrix_zeros(&C, M, N) == CRATER_OK);
    TEST_ASSERT(crater_matrix_zeros(&C_ref, M, N) == CRATER_OK);

    for (size_t i = 0u; i < M * K; ++i) {
        A.data[i] = crater_rng_normal(&rng);
    }
    for (size_t i = 0u; i < K * N; ++i) {
        B.data[i] = crater_rng_normal(&rng);
    }

    for (size_t i = 0u; i < M; ++i) {
        for (size_t j = 0u; j < N; ++j) {
            double s = 0.0;
            for (size_t k = 0u; k < K; ++k) {
                s += A.data[i * K + k] * B.data[k * N + j];
            }
            C_ref.data[i * N + j] = 1.5 * s;
        }
    }

    /* NN */
    crater_dgemm(false, false, M, N, K, 1.5, A.data, K, B.data, N, 0.0, C.data, N);
    for (size_t i = 0u; i < M * N; ++i) {
        TEST_ASSERT_NEAR(C.data[i], C_ref.data[i], 1e-10);
    }

    /* TN and NT and TT */
    CraterMatrixView Av = crater_matrix_as_view(&A);
    CraterMatrixView Bv = crater_matrix_as_view(&B);
    TEST_ASSERT(crater_matrix_transpose(&Av, &At) == CRATER_OK);
    TEST_ASSERT(crater_matrix_transpose(&Bv, &Bt) == CRATER_OK);

    crater_dgemm(true, false, M, N, K, 1.5, At.data, M, B.data, N, 0.0, C.data, N);
    for (size_t i = 0u; i < M * N; ++i) {
        TEST_ASSERT_NEAR(C.data[i], C_ref.data[i], 1e-10);
    }
    crater_dgemm(false, true, M, N, K, 1.5, A.data, K, Bt.data, K, 0.0, C.data, N);
    for (size_t i = 0u; i < M * N; ++i) {
        TEST_ASSERT_NEAR(C.data[i], C_ref.data[i], 1e-10);
    }
    crater_dgemm(true, true, M, N, K, 1.5, At.data, M, Bt.data, K, 0.0, C.data, N);
    for (size_t i = 0u; i < M * N; ++i) {
        TEST_ASSERT_NEAR(C.data[i], C_ref.data[i], 1e-10);
    }

    /* SYRK A^T A (K x K) */
    CraterMatrix G;
    TEST_ASSERT(crater_matrix_zeros(&G, K, K) == CRATER_OK);
    crater_dsyrk(true, K, M, 1.0, A.data, K, 0.0, G.data, K);
    for (size_t i = 0u; i < K; ++i) {
        for (size_t j = 0u; j < K; ++j) {
            double s = 0.0;
            for (size_t r = 0u; r < M; ++r) {
                s += A.data[r * K + i] * A.data[r * K + j];
            }
            TEST_ASSERT_NEAR(G.data[i * K + j], s, 1e-10);
        }
    }

    /* Pairwise distances */
    CraterMatrix D;
    TEST_ASSERT(crater_matrix_zeros(&D, M, K) == CRATER_OK);
    crater_pairwise_sq_dists(A.data, M, K, Bt.data, K, K, K, D.data, K);
    for (size_t i = 0u; i < M; ++i) {
        for (size_t j = 0u; j < K; ++j) {
            double ref = crater_dist_sq(K, A.data + i * K, Bt.data + j * K);
            TEST_ASSERT_NEAR(D.data[i * K + j], ref, 1e-9);
        }
    }

    crater_matrix_destroy(&A);
    crater_matrix_destroy(&B);
    crater_matrix_destroy(&C);
    crater_matrix_destroy(&C_ref);
    crater_matrix_destroy(&At);
    crater_matrix_destroy(&Bt);
    crater_matrix_destroy(&G);
    crater_matrix_destroy(&D);
}

static void test_lapack_cholesky_eigen_svd(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 777u);
    const size_t N = 80u;
    CraterMatrix X, S_mat;
    TEST_ASSERT(crater_matrix_init(&X, N, N) == CRATER_OK);
    TEST_ASSERT(crater_matrix_zeros(&S_mat, N, N) == CRATER_OK);
    for (size_t i = 0u; i < N * N; ++i) {
        X.data[i] = crater_rng_normal(&rng);
    }
    crater_dsyrk(true, N, N, 1.0, X.data, N, 0.0, S_mat.data, N);
    for (size_t i = 0u; i < N; ++i) {
        S_mat.data[i * N + i] += 5.0;
    }

    /* Cholesky solve */
    double b[80], x_sol[80], Ax[80];
    for (size_t i = 0u; i < N; ++i) {
        b[i] = crater_rng_normal(&rng);
    }
    TEST_ASSERT(crater_solve_spd(N, S_mat.data, N, b, x_sol) == CRATER_OK);
    crater_dgemv(false, N, N, 1.0, S_mat.data, N, x_sol, 0.0, Ax);
    for (size_t i = 0u; i < N; ++i) {
        TEST_ASSERT_NEAR(Ax[i], b[i], 1e-9);
    }

    /* Symmetric eigendecomposition: A * V = V * diag(w) */
    double w[80];
    CraterMatrix V, AV;
    TEST_ASSERT(crater_matrix_init(&V, N, N) == CRATER_OK);
    TEST_ASSERT(crater_matrix_zeros(&AV, N, N) == CRATER_OK);
    TEST_ASSERT(crater_dsyev_desc(N, S_mat.data, N, w, V.data) == CRATER_OK);
    for (size_t i = 1u; i < N; ++i) {
        TEST_ASSERT(w[i - 1u] >= w[i] - 1e-12);
    }
    crater_dgemm(false, false, N, N, N, 1.0, S_mat.data, N, V.data, N, 0.0,
                 AV.data, N);
    for (size_t r = 0u; r < N; ++r) {
        for (size_t c = 0u; c < N; ++c) {
            TEST_ASSERT_NEAR(AV.data[r * N + c], w[c] * V.data[r * N + c], 1e-8);
        }
    }

    /* Thin SVD (both tall m > n and wide m < n) */
    const size_t M = 60u, P = 35u;
    CraterMatrix A, U, Vt, US, Recon;
    TEST_ASSERT(crater_matrix_init(&A, M, P) == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(&U, M, P) == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(&Vt, P, P) == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(&US, M, P) == CRATER_OK);
    TEST_ASSERT(crater_matrix_zeros(&Recon, M, P) == CRATER_OK);
    double sv[35];
    for (size_t i = 0u; i < M * P; ++i) {
        A.data[i] = crater_rng_normal(&rng);
    }
    TEST_ASSERT(crater_dgesvd_thin(M, P, A.data, P, U.data, sv, Vt.data) == CRATER_OK);
    for (size_t r = 0u; r < M; ++r) {
        for (size_t c = 0u; c < P; ++c) {
            US.data[r * P + c] = U.data[r * P + c] * sv[c];
        }
    }
    crater_dgemm(false, false, M, P, P, 1.0, US.data, P, Vt.data, P, 0.0,
                 Recon.data, P);
    for (size_t i = 0u; i < M * P; ++i) {
        TEST_ASSERT_NEAR(Recon.data[i], A.data[i], 1e-10);
    }

    /* Randomized SVD top-5 on a matrix with spectral decay */
    CraterMatrix Alr;
    TEST_ASSERT(crater_matrix_zeros(&Alr, M, P) == CRATER_OK);
    for (size_t r = 0u; r < M; ++r) {
        for (size_t c = 0u; c < P; ++c) {
            double v = 0.0;
            for (size_t k = 0u; k < 5u; ++k) {
                v += (10.0 / (double)(k + 1u)) * U.data[r * P + k] *
                     Vt.data[k * P + c];
            }
            Alr.data[r * P + c] = v + 0.01 * crater_rng_normal(&rng);
        }
    }
    double sv_lr[35];
    TEST_ASSERT(crater_dgesvd_thin(M, P, Alr.data, P, NULL, sv_lr, NULL) ==
                CRATER_OK);
    double sv_r[5];
    CraterMatrix Ur, Vtr;
    TEST_ASSERT(crater_matrix_init(&Ur, M, 5u) == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(&Vtr, 5u, P) == CRATER_OK);
    TEST_ASSERT(crater_rsvd(M, P, Alr.data, P, 5u, 10u, 4u, 99u, Ur.data, sv_r,
                            Vtr.data) == CRATER_OK);
    for (size_t i = 0u; i < 5u; ++i) {
        TEST_ASSERT_NEAR(sv_r[i], sv_lr[i], 1e-6);
    }
    crater_matrix_destroy(&Alr);

    crater_matrix_destroy(&X);
    crater_matrix_destroy(&S_mat);
    crater_matrix_destroy(&V);
    crater_matrix_destroy(&AV);
    crater_matrix_destroy(&A);
    crater_matrix_destroy(&U);
    crater_matrix_destroy(&Vt);
    crater_matrix_destroy(&US);
    crater_matrix_destroy(&Recon);
    crater_matrix_destroy(&Ur);
    crater_matrix_destroy(&Vtr);
}

static void test_serialization_crc(void) {
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_writer_begin_model(&w, CRATER_MODEL_RIDGE) == CRATER_OK);
    const double arr[4] = {1.25, -2.5, 3.75, 0.0};
    crater_write_u32(&w, 42u);
    crater_write_f64_array(&w, arr, 4u);
    crater_write_str(&w, "crater-test");
    TEST_ASSERT(crater_writer_finish_model(&w) == CRATER_OK);

    CraterReader r;
    crater_reader_init(&r, w.data, w.len);
    CraterModelKind kind = CRATER_MODEL_UNKNOWN;
    TEST_ASSERT(crater_reader_verify_model(&r, CRATER_MODEL_RIDGE, &kind) ==
                CRATER_OK);
    TEST_ASSERT(kind == CRATER_MODEL_RIDGE);
    TEST_ASSERT(crater_read_u32(&r) == 42u);
    double *out = NULL;
    size_t n = 0u;
    TEST_ASSERT(crater_read_f64_array_alloc(&r, &out, &n) == CRATER_OK);
    TEST_ASSERT(n == 4u);
    for (size_t i = 0u; i < 4u; ++i) {
        TEST_ASSERT_NEAR(out[i], arr[i], 1e-15);
    }
    char *s = NULL;
    TEST_ASSERT(crater_read_str_alloc(&r, &s) == CRATER_OK);
    TEST_ASSERT(strcmp(s, "crater-test") == 0);
    crater_aligned_free(out);
    free(s);

    /* Corrupt 1 byte -> CRC must fail */
    w.data[w.len - 1u] ^= 0xFFu;
    crater_reader_init(&r, w.data, w.len);
    TEST_ASSERT(crater_reader_verify_model(&r, CRATER_MODEL_RIDGE, NULL) ==
                CRATER_ERR_FORMAT);

    crater_writer_destroy(&w);
}

int main(void) {
    printf("Running Phase 0 tests (%s)...\n", crater_math_backend_name());
    RUN_TEST(test_core_arena_rng);
    RUN_TEST(test_thread_pool);
    RUN_TEST(test_blas_gemm_and_syrk);
    RUN_TEST(test_lapack_cholesky_eigen_svd);
    RUN_TEST(test_serialization_crc);
    TEST_SUMMARY();
}
