/*
 * Example 04: Zero-copy ingestion from a `crunch` CrTable into `crater`.
 *
 * Compile alongside crunch:
 *   cc -std=c11 -O3 -Iinclude -I/path/to/crunch/include \
 *      example/04_crunch_zero_copy.c build/release/libcrater.a \
 *      /path/to/crunch/build/release/libcrunch.a -lpthread -lm ...
 */
#include "crunch/crunch.h"
#include "crater/crater.h"
#include "crater/crater_crunch.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const double ages[] = {22.0, 29.0, 35.0, 48.0, 55.0, 62.0};
    const int64_t tenure[] = {1, 2, 4, 8, 12, 15};
    const char *regions[] = {"EU", "US", "APAC", "EU", "US", "APAC"};
    const int64_t churn[] = {1, 1, 1, 0, 0, 0};

    CrTable *tbl = cr_table_create(4u);
    cr_table_add_f64(tbl, "age", ages, 6u);
    cr_table_add_i64(tbl, "tenure", tenure, 6u);
    cr_table_add_dict(tbl, "region", regions, 6u);
    cr_table_add_i64(tbl, "churn", churn, 6u);

    /* Zero-copy view of CR_TYPE_I64 target column */
    const int64_t *y = NULL;
    crater_crunch_i64_view(tbl, "churn", &y, NULL, NULL);

    /* Mixed-type extraction (F64 + I64 + DICT one-hot) */
    const char *features[] = {"age", "tenure", "region"};
    CraterMatrix X;
    crater_crunch_table_to_matrix(tbl, features, 3u, true, &X);

    CraterStandardScaler sc;
    crater_standard_scaler_init(&sc, true, true);
    CraterMatrix Xs;
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    crater_standard_scaler_fit_transform(&sc, &Xv, &Xs);

    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 1.0, true, 200u, 1e-5);
    CraterMatrixView Xsv = crater_matrix_as_view(&Xs);
    crater_logistic_fit(&lr, &Xsv, y, NULL);

    int64_t pred[6];
    crater_logistic_predict(&lr, &Xsv, pred);
    printf("crunch -> crater LogisticRegression accuracy: %.4f\n",
           crater_accuracy_score(y, pred, 6u));

    crater_logistic_destroy(&lr);
    crater_standard_scaler_destroy(&sc);
    crater_matrix_destroy(&Xs);
    crater_matrix_destroy(&X);
    cr_table_release(tbl);
    return 0;
}
