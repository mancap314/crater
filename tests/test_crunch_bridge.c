/*
 * Tests both CraterPipeline and the optional zero-copy crater_crunch.h bridge.
 * If compiled with -DUSE_REAL_CRUNCH_HEADERS -I/path/to/crunch/include, uses
 * the actual crunch/column.h directly to prove zero symbol collisions.
 */
#ifdef USE_REAL_CRUNCH_HEADERS
#include "crunch/column.h"
#else
/* ABI-identical minimal crunch layout for self-contained ctest verification */
#define CRUNCH_COLUMN_H
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CR_STR_INLINE_MAX 12u

typedef enum CrDType {
    CR_TYPE_I32 = 0,
    CR_TYPE_I64 = 1,
    CR_TYPE_F64 = 2,
    CR_TYPE_BOOL = 3,
    CR_TYPE_STR = 4,
    CR_TYPE_DATE32 = 5,
    CR_TYPE_TIMESTAMP_US = 6,
    CR_TYPE_DICT = 7
} CrDType;

typedef struct CrStringView {
    uint32_t len;
    char prefix[4];
    union {
        char inline_tail[8];
        const char *ptr;
    } data;
} CrStringView;

static inline const char *cr_sv_ptr(const CrStringView *sv) {
    return sv->len <= CR_STR_INLINE_MAX ? sv->prefix : sv->data.ptr;
}

typedef struct CrColumnStorage {
    atomic_int refs;
    CrDType dtype;
    size_t len;
    size_t capacity;
    void *data;
    uint64_t *validity;
    struct {
        void *head;
        size_t default_block_size;
    } str_arena;
    struct CrColumnStorage *dict_values;
} CrColumnStorage;

typedef struct CrColumn {
    char *name;
    CrDType dtype;
    size_t len;
    size_t capacity;
    void *data;
    uint64_t *validity;
    CrColumnStorage *storage;
} CrColumn;

typedef struct CrTable {
    atomic_int refs;
    size_t n_cols;
    size_t n_rows;
    size_t cap_cols;
    CrColumn *cols;
} CrTable;
#endif

#include "crater/crater.h"
#include "crater/crater_crunch.h"
#include "test_common.h"

#include <math.h>
#include <string.h>

static void make_sv_inline(CrStringView *sv, const char *s) {
    memset(sv, 0, sizeof(*sv));
    size_t n = strlen(s);
    sv->len = (uint32_t)n;
    memcpy(sv->prefix, s, n <= 12u ? n : 4u);
    if (n > 12u) {
        sv->data.ptr = s;
    }
}

static void test_crunch_zero_copy_bridge(void) {
    /* Build a CrTable with CR_TYPE_F64, CR_TYPE_I64, CR_TYPE_DICT */
    double f_age[6] = {20.0, 30.0, 40.0, 50.0, 60.0, 70.0};
    double f_income[6] = {2.0, 3.0, 999.0, 5.0, 6.0, 7.0};
    uint64_t val_income[1] = {0x3Bull}; /* bit 2 == 0 => row 2 is NULL */
    int64_t i_years[6] = {1, 2, 3, 4, 5, 6};
    int32_t d_region[6] = {0, 1, 2, 0, 1, 2};
    int64_t y_label[6] = {0, 0, 0, 1, 1, 1};

    CrStringView dict_sv[3];
    make_sv_inline(&dict_sv[0], "EU");
    make_sv_inline(&dict_sv[1], "US");
    make_sv_inline(&dict_sv[2], "APAC");

    CrColumnStorage dict_vals_storage;
    memset(&dict_vals_storage, 0, sizeof(dict_vals_storage));
    dict_vals_storage.dtype = CR_TYPE_STR;
    dict_vals_storage.len = 3u;
    dict_vals_storage.data = dict_sv;

    CrColumnStorage dict_col_storage;
    memset(&dict_col_storage, 0, sizeof(dict_col_storage));
    dict_col_storage.dtype = CR_TYPE_DICT;
    dict_col_storage.len = 6u;
    dict_col_storage.data = d_region;
    dict_col_storage.dict_values = &dict_vals_storage;

    CrColumn cols[5];
    memset(cols, 0, sizeof(cols));
    cols[0].name = (char *)"age";
    cols[0].dtype = CR_TYPE_F64;
    cols[0].len = 6u;
    cols[0].data = f_age;

    cols[1].name = (char *)"income";
    cols[1].dtype = CR_TYPE_F64;
    cols[1].len = 6u;
    cols[1].data = f_income;
    cols[1].validity = val_income;

    cols[2].name = (char *)"years";
    cols[2].dtype = CR_TYPE_I64;
    cols[2].len = 6u;
    cols[2].data = i_years;

    cols[3].name = (char *)"region";
    cols[3].dtype = CR_TYPE_DICT;
    cols[3].len = 6u;
    cols[3].data = d_region;
    cols[3].storage = &dict_col_storage;

    cols[4].name = (char *)"label";
    cols[4].dtype = CR_TYPE_I64;
    cols[4].len = 6u;
    cols[4].data = y_label;

    CrTable tbl;
    memset(&tbl, 0, sizeof(tbl));
    tbl.n_cols = 5u;
    tbl.n_rows = 6u;
    tbl.cols = cols;

    /* 1. Zero-copy single column views (pointer identity check!) */
    const double *age_ptr = NULL;
    const int64_t *lbl_ptr = NULL;
    const int32_t *reg_codes = NULL;
    size_t n_cats = 0u;
    TEST_ASSERT(crater_crunch_f64_view(&tbl, "age", &age_ptr, NULL, NULL) ==
                CRATER_OK);
    TEST_ASSERT(age_ptr == f_age);
    TEST_ASSERT(crater_crunch_i64_view(&tbl, "label", &lbl_ptr, NULL, NULL) ==
                CRATER_OK);
    TEST_ASSERT(lbl_ptr == y_label);
    TEST_ASSERT(crater_crunch_dict_view(&tbl, "region", &reg_codes, NULL, NULL,
                                        &n_cats) == CRATER_OK);
    TEST_ASSERT(reg_codes == d_region && n_cats == 3u);

    const char *s = NULL;
    size_t slen = 0u;
    TEST_ASSERT(crater_crunch_dict_lookup(&cols[3], 2, &s, &slen));
    TEST_ASSERT(slen == 4u && memcmp(s, "APAC", 4u) == 0);

    /* 2. Zero-copy multi-column f64 view */
    const char *f64_names[2] = {"age", "income"};
    CraterCrunchColumnar cview;
    TEST_ASSERT(crater_crunch_columnar_f64_init(&cview, &tbl, f64_names, 2u) ==
                CRATER_OK);
    TEST_ASSERT(cview.view.cols[0] == f_age);
    TEST_ASSERT(cview.view.cols[1] == f_income);
    TEST_ASSERT(cview.view.validities[1] == val_income);
    CraterMatrix Xf;
    TEST_ASSERT(crater_matrix_from_columnar(&cview.view, &Xf) == CRATER_OK);
    TEST_ASSERT(isnan(Xf.data[2u * 2u + 1u])); /* row 2 null -> NAN */
    TEST_ASSERT_NEAR(Xf.data[3u * 2u + 1u], 5.0, 1e-12);
    crater_matrix_destroy(&Xf);
    crater_crunch_columnar_f64_destroy(&cview);

    /* 3. Mixed-type extraction (F64 + I64 + DICT one-hot) -> Pipeline -> Logistic */
    const char *feat_names[4] = {"age", "income", "years", "region"};
    CraterMatrix Xmix;
    TEST_ASSERT(crater_crunch_table_to_matrix(&tbl, feat_names, 4u, true,
                                              &Xmix) == CRATER_OK);
    /* 1 (age) + 1 (income) + 1 (years) + 3 (region one-hot) = 6 columns */
    TEST_ASSERT(Xmix.n_rows == 6u && Xmix.n_cols == 6u);
    TEST_ASSERT(isnan(Xmix.data[2u * 6u + 1u]));
    TEST_ASSERT_NEAR(Xmix.data[2u * 6u + 5u], 1.0, 1e-12); /* APAC */

    CraterSimpleImputer imp;
    crater_simple_imputer_init(&imp, CRATER_IMPUTE_MEAN, 0.0);
    CraterStandardScaler sc;
    crater_standard_scaler_init(&sc, true, true);
    CraterPCA pca;
    crater_pca_init(&pca, 3u, false, CRATER_PCA_FULL, 42u);

    CraterPipeline pipe;
    crater_pipeline_init(&pipe);
    TEST_ASSERT(crater_pipeline_add_step(&pipe, CRATER_STEP_SIMPLE_IMPUTER,
                                         &imp) == CRATER_OK);
    TEST_ASSERT(crater_pipeline_add_step(&pipe, CRATER_STEP_STANDARD_SCALER,
                                         &sc) == CRATER_OK);
    TEST_ASSERT(crater_pipeline_add_step(&pipe, CRATER_STEP_PCA, &pca) ==
                CRATER_OK);

    CraterMatrixView Xmv = crater_matrix_as_view(&Xmix);
    CraterMatrix Xproc;
    TEST_ASSERT(crater_pipeline_fit_transform(&pipe, &Xmv, &Xproc) == CRATER_OK);
    TEST_ASSERT(Xproc.n_rows == 6u && Xproc.n_cols == 3u);

    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 10.0, true, 200u, 1e-5);
    CraterMatrixView Xpv = crater_matrix_as_view(&Xproc);
    TEST_ASSERT(crater_logistic_fit(&lr, &Xpv, lbl_ptr, NULL) == CRATER_OK);
    int64_t pred[6];
    TEST_ASSERT(crater_logistic_predict(&lr, &Xpv, pred) == CRATER_OK);
    TEST_ASSERT_NEAR(crater_accuracy_score(lbl_ptr, pred, 6u), 1.0, 1e-12);

    crater_logistic_destroy(&lr);
    crater_pipeline_destroy(&pipe);
    crater_simple_imputer_destroy(&imp);
    crater_standard_scaler_destroy(&sc);
    crater_pca_destroy(&pca);
    crater_matrix_destroy(&Xproc);
    crater_matrix_destroy(&Xmix);
}

int main(void) {
    printf("Running Phase 5 (crunch bridge & Pipeline) tests...\n");
    RUN_TEST(test_crunch_zero_copy_bridge);
    TEST_SUMMARY();
}
