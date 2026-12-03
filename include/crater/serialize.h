#ifndef CRATER_SERIALIZE_H
#define CRATER_SERIALIZE_H

#include "crater/core.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CRATER_SER_MAGIC 0x52545243u /* "CRTR" little-endian */
#define CRATER_SER_VERSION 1u

typedef enum CraterModelKind {
    CRATER_MODEL_UNKNOWN = 0,
    CRATER_MODEL_STANDARD_SCALER = 1,
    CRATER_MODEL_MINMAX_SCALER = 2,
    CRATER_MODEL_ROBUST_SCALER = 3,
    CRATER_MODEL_MAXABS_SCALER = 4,
    CRATER_MODEL_SIMPLE_IMPUTER = 5,
    CRATER_MODEL_LABEL_ENCODER = 6,
    CRATER_MODEL_ORDINAL_ENCODER = 7,
    CRATER_MODEL_ONEHOT_ENCODER = 8,
    CRATER_MODEL_POLY_FEATURES = 9,
    CRATER_MODEL_LINEAR_REG = 10,
    CRATER_MODEL_RIDGE = 11,
    CRATER_MODEL_LASSO = 12,
    CRATER_MODEL_ELASTICNET = 13,
    CRATER_MODEL_LOGISTIC_REG = 14,
    CRATER_MODEL_LINEAR_SVC = 15,
    CRATER_MODEL_LINEAR_SVR = 16,
    CRATER_MODEL_SVC = 17,
    CRATER_MODEL_SVR = 18,
    CRATER_MODEL_DT_CLF = 19,
    CRATER_MODEL_DT_REG = 20,
    CRATER_MODEL_RF_CLF = 21,
    CRATER_MODEL_RF_REG = 22,
    CRATER_MODEL_HIST_GBDT_CLF = 23,
    CRATER_MODEL_HIST_GBDT_REG = 24,
    CRATER_MODEL_KMEANS = 25,
    CRATER_MODEL_KNN_CLF = 26,
    CRATER_MODEL_KNN_REG = 27,
    CRATER_MODEL_PCA = 28,
    CRATER_MODEL_PIPELINE = 29,
    CRATER_MODEL_COLUMN_TRANSFORMER = 30,
    CRATER_MODEL_GAUSSIAN_NB = 31,
    CRATER_MODEL_MULTINOMIAL_NB = 32,
    CRATER_MODEL_TRUNCATED_SVD = 33,
    CRATER_MODEL_MULTIOUTPUT_LINEAR = 34
} CraterModelKind;

typedef struct CraterWriter {
    uint8_t *data;
    size_t len;
    size_t cap;
    CraterStatus status;
} CraterWriter;

typedef struct CraterReader {
    const uint8_t *data;
    size_t len;
    size_t pos;
    CraterStatus status;
} CraterReader;

CRATER_API uint32_t crater_crc32(const uint8_t *data, size_t len);

/* Writer API */
CRATER_API void crater_writer_init(CraterWriter *w);
CRATER_API void crater_writer_destroy(CraterWriter *w);
CRATER_API CraterStatus crater_writer_begin_model(CraterWriter *w, CraterModelKind kind);
CRATER_API CraterStatus crater_writer_finish_model(CraterWriter *w);
CRATER_API CraterStatus crater_writer_save_file(const CraterWriter *w, const char *path);

CRATER_API void crater_write_u8(CraterWriter *w, uint8_t v);
CRATER_API void crater_write_u32(CraterWriter *w, uint32_t v);
CRATER_API void crater_write_u64(CraterWriter *w, uint64_t v);
CRATER_API void crater_write_i32(CraterWriter *w, int32_t v);
CRATER_API void crater_write_i64(CraterWriter *w, int64_t v);
CRATER_API void crater_write_f64(CraterWriter *w, double v);
CRATER_API void crater_write_bytes(CraterWriter *w, const void *src, size_t n);
CRATER_API void crater_write_f64_array(CraterWriter *w, const double *arr, size_t n);
CRATER_API void crater_write_i64_array(CraterWriter *w, const int64_t *arr, size_t n);
CRATER_API void crater_write_i32_array(CraterWriter *w, const int32_t *arr, size_t n);
CRATER_API void crater_write_str(CraterWriter *w, const char *s);

/* Reader API */
CRATER_API void crater_reader_init(CraterReader *r, const uint8_t *data, size_t len);
CRATER_API CraterStatus crater_reader_load_file(const char *path, uint8_t **out_buf,
                                     size_t *out_len);
CRATER_API CraterStatus crater_reader_verify_model(CraterReader *r,
                                        CraterModelKind expected_kind,
                                        CraterModelKind *out_kind);

CRATER_API uint8_t crater_read_u8(CraterReader *r);
CRATER_API uint32_t crater_read_u32(CraterReader *r);
CRATER_API uint64_t crater_read_u64(CraterReader *r);
CRATER_API int32_t crater_read_i32(CraterReader *r);
CRATER_API int64_t crater_read_i64(CraterReader *r);
CRATER_API double crater_read_f64(CraterReader *r);
CRATER_API void crater_read_bytes(CraterReader *r, void *dst, size_t n);
CRATER_API CraterStatus crater_read_f64_array_alloc(CraterReader *r, double **out_arr,
                                         size_t *out_n);
CRATER_API CraterStatus crater_read_i64_array_alloc(CraterReader *r, int64_t **out_arr,
                                         size_t *out_n);
CRATER_API CraterStatus crater_read_i32_array_alloc(CraterReader *r, int32_t **out_arr,
                                         size_t *out_n);
CRATER_API CraterStatus crater_read_str_alloc(CraterReader *r, char **out_str);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_SERIALIZE_H */
