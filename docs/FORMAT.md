# Crater Binary Serialization Format (`CRTR` v1)

This document specifies the **frozen v1 binary model format** implemented in `include/crater/serialize.h` and `src/serialize.c`. All `crater_*_save()` and `crater_*_load()` functions conform to this specification, and compatibility across v1.x releases is enforced by `tests/test_format_compat.c` against frozen fixtures in `tests/fixtures/*.crtr`.

---

## 1. Endianness & Primitive Encoding

All multi-byte values are stored in **little-endian** byte order without alignment padding:

| Primitive | Size (bytes) | Encoding |
| :--- | :---: | :--- |
| `u8` | 1 | Unsigned 8-bit integer (`bool` encoded as `0` or `1`) |
| `u32` / `i32` | 4 | Little-endian 32-bit unsigned / two's-complement signed integer |
| `u64` / `i64` | 8 | Little-endian 64-bit unsigned / two's-complement signed integer |
| `f64` | 8 | Little-endian IEEE 754 binary64 bit pattern |
| `f64_array` | `8 + 8*n` | `u64 n` followed by `n` little-endian `f64` values |
| `i64_array` | `8 + 8*n` | `u64 n` followed by `n` little-endian `i64` values |
| `i32_array` | `8 + 4*n` | `u64 n` followed by `n` little-endian `i32` values |
| `str` | `8 + n` | `u64 n` followed by `n` raw UTF-8 bytes (no null terminator) |
| `sub_blob` | `8 + n` | `u64 n` followed by `n` bytes of a complete embedded `CRTR` model |

---

## 2. Container Header (16 Bytes)

Every serialized model starts with a 16-byte header:

```
Offset  Size  Type   Field
------  ----  -----  --------------------------------------------------
0       4     u32    magic       = 0x52545243 ("CRTR" ASCII bytes)
4       4     u32    version     = 1 (CRATER_SER_VERSION)
8       4     u32    model_kind  = CraterModelKind enum (1..34)
12      4     u32    crc32       = IEEE 802.3 CRC32 (poly 0xEDB88320)
                                   computed over payload bytes [16..len)
16      N     bytes  payload     = model-specific payload
```

### Integrity & Safety Guarantees
- `crater_reader_verify_model()` checks `len >= 16`, verifies `magic == 0x52545243`, `version == 1`, matches `expected_kind` (when non-zero), and recomputes the IEEE 802.3 CRC32 over `[16..len)`. Any mismatch returns `CRATER_ERR_FORMAT` and populates `crater_last_error()`.
- Every array and count reader bounds-checks element counts against the remaining buffer bytes (`r->len - r->pos`) **before** allocating heap memory, preventing OOM / allocation-size DoS on untrusted inputs.
- All 32 model deserializers are continuously fuzzed with Clang `libFuzzer` + AddressSanitizer + UndefinedBehaviorSanitizer (`fuzz/fuzz_deserialize.c`).

---

## 3. Model Kind Registry (`CraterModelKind`)

| Kind ID | Enum Name | Model Struct |
| :---: | :--- | :--- |
| `1` | `CRATER_MODEL_STANDARD_SCALER` | `CraterStandardScaler` |
| `2` | `CRATER_MODEL_MINMAX_SCALER` | `CraterMinMaxScaler` |
| `3` | `CRATER_MODEL_ROBUST_SCALER` | `CraterRobustScaler` |
| `4` | `CRATER_MODEL_MAXABS_SCALER` | `CraterMaxAbsScaler` |
| `5` | `CRATER_MODEL_SIMPLE_IMPUTER` | `CraterSimpleImputer` |
| `6` | `CRATER_MODEL_LABEL_ENCODER` | `CraterLabelEncoder` |
| `7` | `CRATER_MODEL_ORDINAL_ENCODER` | `CraterOrdinalEncoder` |
| `8` | `CRATER_MODEL_ONEHOT_ENCODER` | `CraterOneHotEncoder` |
| `9` | `CRATER_MODEL_POLY_FEATURES` | `CraterPolynomialFeatures` |
| `10` | `CRATER_MODEL_LINEAR_REG` | `CraterLinearRegression` |
| `11` | `CRATER_MODEL_RIDGE` | `CraterRidge` |
| `12` | `CRATER_MODEL_LASSO` | `CraterLasso` |
| `13` | `CRATER_MODEL_ELASTICNET` | `CraterElasticNet` |
| `14` | `CRATER_MODEL_LOGISTIC_REG` | `CraterLogisticRegression` |
| `15` | `CRATER_MODEL_LINEAR_SVC` | `CraterLinearSVC` |
| `16` | `CRATER_MODEL_LINEAR_SVR` | `CraterLinearSVR` |
| `17` | `CRATER_MODEL_SVC` | `CraterSVC` (includes Platt `a`/`b` arrays if `probability=1`) |
| `18` | `CRATER_MODEL_SVR` | `CraterSVR` |
| `19` | `CRATER_MODEL_DT_CLF` | `CraterDecisionTreeClassifier` (includes MDI importances) |
| `20` | `CRATER_MODEL_DT_REG` | `CraterDecisionTreeRegressor` (includes MDI importances) |
| `21` | `CRATER_MODEL_RF_CLF` | `CraterRandomForestClassifier` (`oob_score`, importances, embedded `DT_CLF` sub-blobs) |
| `22` | `CRATER_MODEL_RF_REG` | `CraterRandomForestRegressor` (`oob_score`, importances, embedded `DT_REG` sub-blobs) |
| `23` | `CRATER_MODEL_HIST_GBDT_CLF` | `CraterHistGBDTClassifier` (`default_left`, categorical `cat_bitset[4]`, importances) |
| `24` | `CRATER_MODEL_HIST_GBDT_REG` | `CraterHistGBDTRegressor` (`default_left`, categorical `cat_bitset[4]`, importances) |
| `25` | `CRATER_MODEL_KMEANS` | `CraterKMeans` |
| `26` | `CRATER_MODEL_KNN_CLF` | `CraterKNNClassifier` |
| `27` | `CRATER_MODEL_KNN_REG` | `CraterKNNRegressor` |
| `28` | `CRATER_MODEL_PCA` | `CraterPCA` |
| `29` | `CRATER_MODEL_PIPELINE` | `CraterPipeline` (ordered transformer `sub_blob`s + optional estimator `sub_blob`) |
| `30` | `CRATER_MODEL_COLUMN_TRANSFORMER` | `CraterColumnTransformer` (column index lists + embedded transformer `sub_blob`s) |
| `31` | `CRATER_MODEL_GAUSSIAN_NB` | `CraterGaussianNB` |
| `32` | `CRATER_MODEL_MULTINOMIAL_NB` | `CraterMultinomialNB` |
| `33` | `CRATER_MODEL_TRUNCATED_SVD` | `CraterTruncatedSVD` |
| `34` | `CRATER_MODEL_MULTIOUTPUT_LINEAR` | `CraterMultiOutputLinear` |

---

## 4. Compatibility Policy

- Within major version `1.x`, existing `CraterModelKind` payloads (`1..34`) remain strictly backward-compatible.
- New model types are assigned strictly increasing `CraterModelKind` IDs (`>= 35`).
- Any breaking payload change requires incrementing `CRATER_SER_VERSION` (`>= 2`) while preserving v1 read paths.
