#include "crater/serialize.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Standard IEEE 802.3 CRC32 (polynomial 0xEDB88320). */
uint32_t crater_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static bool writer_reserve(CraterWriter *w, size_t extra) {
    if (w->status != CRATER_OK) {
        return false;
    }
    if (extra > SIZE_MAX - w->len) {
        w->status = CRATER_ERR_OOM;
        return false;
    }
    size_t need = w->len + extra;
    if (need <= w->cap) {
        return true;
    }
    size_t new_cap = w->cap ? w->cap * 2u : 1024u;
    while (new_cap < need) {
        if (new_cap > SIZE_MAX / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(w->data, new_cap);
    if (!nb) {
        w->status = CRATER_ERR_OOM;
        return false;
    }
    w->data = nb;
    w->cap = new_cap;
    return true;
}

void crater_writer_init(CraterWriter *w) {
    w->data = NULL;
    w->len = 0u;
    w->cap = 0u;
    w->status = CRATER_OK;
}

void crater_writer_destroy(CraterWriter *w) {
    if (!w) {
        return;
    }
    free(w->data);
    w->data = NULL;
    w->len = 0u;
    w->cap = 0u;
    w->status = CRATER_OK;
}

/* Header layout (16 bytes): magic(4), version(4), model_kind(4), crc32(4) */
CraterStatus crater_writer_begin_model(CraterWriter *w, CraterModelKind kind) {
    crater_write_u32(w, CRATER_SER_MAGIC);
    crater_write_u32(w, CRATER_SER_VERSION);
    crater_write_u32(w, (uint32_t)kind);
    crater_write_u32(w, 0u); /* CRC32 placeholder */
    return w->status;
}

static void put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16u) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static uint32_t get_u32_le(const uint8_t *src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8u) |
           ((uint32_t)src[2] << 16u) | ((uint32_t)src[3] << 24u);
}

CraterStatus crater_writer_finish_model(CraterWriter *w) {
    if (w->status != CRATER_OK) {
        return w->status;
    }
    if (w->len < 16u) {
        w->status = CRATER_ERR_INTERNAL;
        return w->status;
    }
    uint32_t crc = crater_crc32(w->data + 16u, w->len - 16u);
    put_u32_le(w->data + 12u, crc);
    return CRATER_OK;
}

CraterStatus crater_writer_save_file(const CraterWriter *w, const char *path) {
    if (!w || !path || w->status != CRATER_OK) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "writer_save_file: invalid writer or path");
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return crater_set_last_error(CRATER_ERR_IO,
                                     "writer_save_file: failed to open '%s'",
                                     path);
    }
    if (w->len > 0u && fwrite(w->data, 1u, w->len, fp) != w->len) {
        fclose(fp);
        return crater_set_last_error(CRATER_ERR_IO,
                                     "writer_save_file: short write to '%s'",
                                     path);
    }
    if (fclose(fp) != 0) {
        return crater_set_last_error(CRATER_ERR_IO,
                                     "writer_save_file: fclose failed on '%s'",
                                     path);
    }
    return CRATER_OK;
}

void crater_write_u8(CraterWriter *w, uint8_t v) {
    if (!writer_reserve(w, 1u)) {
        return;
    }
    w->data[w->len++] = v;
}

void crater_write_u32(CraterWriter *w, uint32_t v) {
    if (!writer_reserve(w, 4u)) {
        return;
    }
    put_u32_le(w->data + w->len, v);
    w->len += 4u;
}

void crater_write_u64(CraterWriter *w, uint64_t v) {
    if (!writer_reserve(w, 8u)) {
        return;
    }
    for (int i = 0; i < 8; ++i) {
        w->data[w->len++] = (uint8_t)((v >> (i * 8)) & 0xFFu);
    }
}

void crater_write_i32(CraterWriter *w, int32_t v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    crater_write_u32(w, u);
}

void crater_write_i64(CraterWriter *w, int64_t v) {
    uint64_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    crater_write_u64(w, u);
}

void crater_write_f64(CraterWriter *w, double v) {
    uint64_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    crater_write_u64(w, u);
}

void crater_write_bytes(CraterWriter *w, const void *src, size_t n) {
    if (n == 0u) {
        return;
    }
    if (!writer_reserve(w, n)) {
        return;
    }
    memcpy(w->data + w->len, src, n);
    w->len += n;
}

void crater_write_f64_array(CraterWriter *w, const double *arr, size_t n) {
    crater_write_u64(w, (uint64_t)n);
    for (size_t i = 0u; i < n; ++i) {
        crater_write_f64(w, arr[i]);
    }
}

void crater_write_i64_array(CraterWriter *w, const int64_t *arr, size_t n) {
    crater_write_u64(w, (uint64_t)n);
    for (size_t i = 0u; i < n; ++i) {
        crater_write_i64(w, arr[i]);
    }
}

void crater_write_i32_array(CraterWriter *w, const int32_t *arr, size_t n) {
    crater_write_u64(w, (uint64_t)n);
    for (size_t i = 0u; i < n; ++i) {
        crater_write_i32(w, arr[i]);
    }
}

void crater_write_str(CraterWriter *w, const char *s) {
    size_t n = s ? strlen(s) : 0u;
    crater_write_u64(w, (uint64_t)n);
    if (n > 0u) {
        crater_write_bytes(w, s, n);
    }
}

void crater_reader_init(CraterReader *r, const uint8_t *data, size_t len) {
    r->data = data;
    r->len = len;
    r->pos = 0u;
    r->status = CRATER_OK;
}

CraterStatus crater_reader_load_file(const char *path, uint8_t **out_buf,
                                     size_t *out_len) {
    if (!path || !out_buf || !out_len) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "reader_load_file: null argument");
    }
    *out_buf = NULL;
    *out_len = 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return crater_set_last_error(CRATER_ERR_IO,
                                     "reader_load_file: failed to open '%s'",
                                     path);
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return crater_set_last_error(CRATER_ERR_IO,
                                     "reader_load_file: fseek failed on '%s'",
                                     path);
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return crater_set_last_error(CRATER_ERR_IO,
                                     "reader_load_file: ftell failed on '%s'",
                                     path);
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return crater_set_last_error(CRATER_ERR_IO,
                                     "reader_load_file: rewind failed on '%s'",
                                     path);
    }
    size_t len = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(len > 0u ? len : 1u);
    if (!buf) {
        fclose(fp);
        return crater_set_last_error(CRATER_ERR_OOM,
                                     "reader_load_file: OOM allocating %zu bytes",
                                     len);
    }
    if (len > 0u && fread(buf, 1u, len, fp) != len) {
        free(buf);
        fclose(fp);
        return crater_set_last_error(CRATER_ERR_IO,
                                     "reader_load_file: short read from '%s'",
                                     path);
    }
    fclose(fp);
    *out_buf = buf;
    *out_len = len;
    return CRATER_OK;
}

CraterStatus crater_reader_verify_model(CraterReader *r,
                                        CraterModelKind expected_kind,
                                        CraterModelKind *out_kind) {
    if (!r || r->len < 16u) {
        if (r) {
            r->status = CRATER_ERR_FORMAT;
        }
        return crater_set_last_error(CRATER_ERR_FORMAT,
                                     "model header truncated (len < 16 bytes)");
    }
    uint32_t magic = crater_read_u32(r);
    uint32_t version = crater_read_u32(r);
    uint32_t kind = crater_read_u32(r);
    uint32_t stored_crc = crater_read_u32(r);
    if (r->status != CRATER_OK || magic != CRATER_SER_MAGIC) {
        r->status = CRATER_ERR_FORMAT;
        return crater_set_last_error(CRATER_ERR_FORMAT,
                                     "invalid CRTR magic (0x%08x)", magic);
    }
    if (version != CRATER_SER_VERSION) {
        r->status = CRATER_ERR_FORMAT;
        return crater_set_last_error(CRATER_ERR_FORMAT,
                                     "unsupported CRTR format version %u",
                                     version);
    }
    if (expected_kind != CRATER_MODEL_UNKNOWN &&
        kind != (uint32_t)expected_kind) {
        r->status = CRATER_ERR_FORMAT;
        return crater_set_last_error(CRATER_ERR_FORMAT,
                                     "model kind mismatch: expected %u, got %u",
                                     (unsigned)expected_kind, kind);
    }
    uint32_t actual_crc = crater_crc32(r->data + 16u, r->len - 16u);
    if (actual_crc != stored_crc) {
        r->status = CRATER_ERR_FORMAT;
        return crater_set_last_error(
            CRATER_ERR_FORMAT,
            "CRC32 checksum mismatch (stored 0x%08x != actual 0x%08x)",
            stored_crc, actual_crc);
    }
    if (out_kind) {
        *out_kind = (CraterModelKind)kind;
    }
    return CRATER_OK;
}

static bool reader_check(CraterReader *r, size_t n) {
    if (r->status != CRATER_OK) {
        return false;
    }
    if (n > r->len - r->pos) {
        r->status = CRATER_ERR_FORMAT;
        return false;
    }
    return true;
}

uint8_t crater_read_u8(CraterReader *r) {
    if (!reader_check(r, 1u)) {
        return 0u;
    }
    return r->data[r->pos++];
}

uint32_t crater_read_u32(CraterReader *r) {
    if (!reader_check(r, 4u)) {
        return 0u;
    }
    uint32_t v = get_u32_le(r->data + r->pos);
    r->pos += 4u;
    return v;
}

uint64_t crater_read_u64(CraterReader *r) {
    if (!reader_check(r, 8u)) {
        return 0u;
    }
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t)r->data[r->pos++]) << (i * 8);
    }
    return v;
}

int32_t crater_read_i32(CraterReader *r) {
    uint32_t u = crater_read_u32(r);
    int32_t v = 0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

int64_t crater_read_i64(CraterReader *r) {
    uint64_t u = crater_read_u64(r);
    int64_t v = 0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

double crater_read_f64(CraterReader *r) {
    uint64_t u = crater_read_u64(r);
    double v = 0.0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

void crater_read_bytes(CraterReader *r, void *dst, size_t n) {
    if (n == 0u) {
        return;
    }
    if (!reader_check(r, n)) {
        return;
    }
    memcpy(dst, r->data + r->pos, n);
    r->pos += n;
}

CraterStatus crater_read_f64_array_alloc(CraterReader *r, double **out_arr,
                                         size_t *out_n) {
    uint64_t n64 = crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    size_t n = (size_t)n64;
    if (n > (r->len - r->pos) / 8u) {
        r->status = CRATER_ERR_FORMAT;
        return CRATER_ERR_FORMAT;
    }
    if (n == 0u) {
        *out_arr = NULL;
        *out_n = 0u;
        return CRATER_OK;
    }
    double *arr = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 n * sizeof(double));
    if (!arr) {
        r->status = CRATER_ERR_OOM;
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        arr[i] = crater_read_f64(r);
    }
    *out_arr = arr;
    *out_n = n;
    return r->status;
}

CraterStatus crater_read_i64_array_alloc(CraterReader *r, int64_t **out_arr,
                                         size_t *out_n) {
    uint64_t n64 = crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    size_t n = (size_t)n64;
    if (n > (r->len - r->pos) / 8u) {
        r->status = CRATER_ERR_FORMAT;
        return CRATER_ERR_FORMAT;
    }
    if (n == 0u) {
        *out_arr = NULL;
        *out_n = 0u;
        return CRATER_OK;
    }
    int64_t *arr = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   n * sizeof(int64_t));
    if (!arr) {
        r->status = CRATER_ERR_OOM;
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        arr[i] = crater_read_i64(r);
    }
    *out_arr = arr;
    *out_n = n;
    return r->status;
}

CraterStatus crater_read_i32_array_alloc(CraterReader *r, int32_t **out_arr,
                                         size_t *out_n) {
    uint64_t n64 = crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    size_t n = (size_t)n64;
    if (n > (r->len - r->pos) / 4u) {
        r->status = CRATER_ERR_FORMAT;
        return CRATER_ERR_FORMAT;
    }
    if (n == 0u) {
        *out_arr = NULL;
        *out_n = 0u;
        return CRATER_OK;
    }
    int32_t *arr = (int32_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   n * sizeof(int32_t));
    if (!arr) {
        r->status = CRATER_ERR_OOM;
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        arr[i] = crater_read_i32(r);
    }
    *out_arr = arr;
    *out_n = n;
    return r->status;
}

CraterStatus crater_read_str_alloc(CraterReader *r, char **out_str) {
    uint64_t n64 = crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    size_t n = (size_t)n64;
    if (n > r->len - r->pos) {
        r->status = CRATER_ERR_FORMAT;
        return CRATER_ERR_FORMAT;
    }
    char *s = (char *)malloc(n + 1u);
    if (!s) {
        r->status = CRATER_ERR_OOM;
        return CRATER_ERR_OOM;
    }
    if (n > 0u) {
        crater_read_bytes(r, s, n);
    }
    s[n] = '\0';
    *out_str = s;
    return r->status;
}
