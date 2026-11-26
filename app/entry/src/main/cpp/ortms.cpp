/*
 * ortms.cpp - VITS on-device inference bridge over ONNX Runtime for OHOS.
 *
 * Why: MindSpore Lite `.ms` requires a PC-side converter and cannot execute the
 * stochastic duration predictor (NonZero/GatherND).  ONNX Runtime consumes the
 * `.onnx` that the training side already exports, so any classic VITS ONNX can
 * run on the phone with no conversion step.
 *
 * The JS thread never runs a kernel: `run()` copies the feed, posts a
 * napi_async_work and inside its execute callback spawns a dedicated pthread
 * (same shape as vitsms.cpp, which was written after the ArkTS Kit predict()
 * deadlock in HANDOFF §10).  The Promise resolves from the JS thread later.
 *
 * Exposed to ArkTS (see types/libortms/index.d.ts):
 *   init(context?, threadNum?)   -> { ok, threadNum, abi, lib, version, engine }
 *   loadModel(path)              -> { ok, modelId, loadMs, inputs[], outputs[], path, msg }
 *   run(modelId, feed, returnData?) -> Promise<{ ok, modelId, predictMs, threadPid, outputs[], msg }>
 *   destroy(modelId?)            -> { ok, destroyed }
 *   version()                    -> string
 *
 * feed item: { name?, shape?, dtype?, data?, fill? }
 *   dtype: 'float32' | 'int32' | 'int64' | 'float64' | 'uint8' | 'bool'
 *   shape: needed for dynamic ONNX axes (-1 in the graph); ignored when static
 *   fill : number -> build the tensor from a constant
 */

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <napi/native_api.h>
#include <hilog/log.h>

#include <onnxruntime_cxx_api.h>

#ifndef LOG_DOMAIN
#define LOG_DOMAIN 0x0000
#endif
#ifndef LOG_TAG
#define LOG_TAG "VitsOrt"
#endif

// ------------------------------------------------------------------ logging

static void LogV(char level, const char *fmt, va_list ap) {
    char buf[2048];
    vsnprintf(buf, sizeof(buf), fmt, ap);
    OH_LOG_Print(LOG_APP, level == 'E' ? LOG_ERROR : (level == 'W' ? LOG_WARN : LOG_INFO),
                 LOG_DOMAIN, LOG_TAG, "%{public}s", buf);
}

static void LogI(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    LogV('I', fmt, ap);
    va_end(ap);
}

static void LogE(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    LogV('E', fmt, ap);
    va_end(ap);
}

static std::string Str(const char *fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf);
}

static std::string TidStr() {
    auto id = std::hash<std::thread::id>{}(std::this_thread::get_id());
    return Str("%zu", static_cast<size_t>(id));
}

static int64_t NowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ onnx types

static const char *OrtTypeName(ONNXTensorElementDataType t) {
    switch (t) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:  return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:  return "int64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:  return "int32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:  return "int16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:   return "int8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:  return "uint8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "uint16";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "uint32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return "uint64";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:   return "bool";
        default: return "other";
    }
}

static size_t OrtTypeSize(ONNXTensorElementDataType t) {
    switch (t) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:  return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:  return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:  return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:  return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:   return 1;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:  return 1;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:   return 1;
        default: return 0;
    }
}

/** IEEE-754 binary32 -> binary16 (round-to-nearest-even), for half-precision models. */
static uint16_t F32ToF16(float v) {
    uint32_t f;
    memcpy(&f, &v, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u))) half++;
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t half = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return static_cast<uint16_t>(sign | half);
}

static std::string ShapeStr(const std::vector<int64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

static int64_t ShapeElems(const std::vector<int64_t> &shape) {
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d <= 0) return 0;   // dynamic / empty: caller must supply
        n *= d;
    }
    return n;
}

// ------------------------------------------------------------------ JS helpers

static napi_value MakeString(napi_env env, const std::string &v) {
    napi_value out = nullptr;
    napi_create_string_utf8(env, v.c_str(), v.size(), &out);
    return out;
}

static napi_value MakeInt(napi_env env, int64_t v) {
    napi_value out = nullptr;
    napi_create_int64(env, v, &out);
    return out;
}

static napi_value MakeDouble(napi_env env, double v) {
    napi_value out = nullptr;
    napi_create_double(env, v, &out);
    return out;
}

static napi_value MakeBool(napi_env env, bool v) {
    napi_value out = nullptr;
    napi_get_boolean(env, v, &out);
    return out;
}

static void SetProp(napi_env env, napi_value obj, const char *key, napi_value val) {
    napi_set_named_property(env, obj, key, val);
}

static bool GetStringProp(napi_env env, napi_value obj, const char *key, std::string *out) {
    napi_value v = nullptr;
    if (napi_get_named_property(env, obj, key, &v) != napi_ok) return false;
    napi_valuetype t = napi_undefined;
    napi_typeof(env, v, &t);
    if (t != napi_string) return false;
    size_t len = 0;
    napi_get_value_string_utf8(env, v, nullptr, 0, &len);
    std::string s(len + 1, '\0');
    napi_get_value_string_utf8(env, v, s.data(), len + 1, &len);
    s.resize(len);
    *out = s;
    return true;
}

static napi_value GetStringArg(napi_env env, napi_value v, bool *ok) {
    *ok = false;
    napi_valuetype t = napi_undefined;
    napi_typeof(env, v, &t);
    if (t != napi_string) return nullptr;
    size_t len = 0;
    napi_get_value_string_utf8(env, v, nullptr, 0, &len);
    std::string s(len + 1, '\0');
    napi_get_value_string_utf8(env, v, s.data(), len + 1, &len);
    s.resize(len);
    *ok = true;
    return MakeString(env, s);
}

static std::string StringArg(napi_env env, napi_value v, bool *ok) {
    *ok = false;
    napi_valuetype t = napi_undefined;
    napi_typeof(env, v, &t);
    if (t != napi_string) return "";
    size_t len = 0;
    napi_get_value_string_utf8(env, v, nullptr, 0, &len);
    std::string s(len + 1, '\0');
    napi_get_value_string_utf8(env, v, s.data(), len + 1, &len);
    s.resize(len);
    *ok = true;
    return s;
}

// ------------------------------------------------------------------ model registry

struct ModelEntry {
    int id = 0;
    std::unique_ptr<Ort::Session> session;
    std::vector<std::string> inNames;
    std::vector<std::string> outNames;
    std::vector<std::vector<int64_t>> inShape;
    std::vector<ONNXTensorElementDataType> inType;
    std::vector<std::vector<int64_t>> outShape;
    std::vector<ONNXTensorElementDataType> outType;
    std::string path;
    std::mutex busy;      // one Run at a time per session
    int64_t loadMs = 0;
};

static std::mutex g_registry;
static std::map<int, std::shared_ptr<ModelEntry>> g_models;
static int g_nextId = 1;
static int g_threadNum = 4;
static bool g_inited = false;
static std::unique_ptr<Ort::Env> g_env;
static std::mutex g_envMutex;

static std::shared_ptr<ModelEntry> FindModel(int id) {
    std::lock_guard<std::mutex> lk(g_registry);
    auto it = g_models.find(id);
    if (it == g_models.end()) return nullptr;
    return it->second;
}

/** Create the process-wide ORT environment once (idempotent). */
static bool EnsureEnv(std::string *err) {
    std::lock_guard<std::mutex> lk(g_envMutex);
    if (g_env != nullptr) return true;
    try {
        g_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "vits-ort");
    } catch (const std::exception &e) {
        *err = Str("Ort::Env: %s", e.what());
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ feed parsing

enum class FeedDType { kFloat32, kInt32, kInt64, kFloat64, kUInt8, kBool };

struct FeedDesc {
    std::string name;
    FeedDType dtype = FeedDType::kFloat32;
    std::vector<int64_t> shape;       // optional, for dynamic axes
    size_t count = 0;                 // number of elements
    std::vector<uint8_t> bytes;       // raw copy of the JS data
    bool hasFill = false;
    double fill = 0.0;
    std::string jsDType;
};

static bool ParseFeedDType(const std::string &s, FeedDType *out) {
    if (s == "float32" || s == "f32") { *out = FeedDType::kFloat32; return true; }
    if (s == "int32" || s == "i32") { *out = FeedDType::kInt32; return true; }
    if (s == "int64" || s == "i64") { *out = FeedDType::kInt64; return true; }
    if (s == "float64" || s == "f64") { *out = FeedDType::kFloat64; return true; }
    if (s == "uint8" || s == "u8") { *out = FeedDType::kUInt8; return true; }
    if (s == "bool") { *out = FeedDType::kBool; return true; }
    return false;
}

static size_t FeedElemSize(FeedDType t) {
    switch (t) {
        case FeedDType::kFloat32: return 4;
        case FeedDType::kInt32: return 4;
        case FeedDType::kInt64: return 8;
        case FeedDType::kFloat64: return 8;
        case FeedDType::kUInt8: return 1;
        case FeedDType::kBool: return 1;
    }
    return 0;
}

static double ReadElem(const FeedDesc &f, size_t i) {
    switch (f.dtype) {
        case FeedDType::kFloat32: { float v; memcpy(&v, f.bytes.data() + i * 4, 4); return v; }
        case FeedDType::kInt32: { int32_t v; memcpy(&v, f.bytes.data() + i * 4, 4); return v; }
        case FeedDType::kInt64: { int64_t v; memcpy(&v, f.bytes.data() + i * 8, 8); return static_cast<double>(v); }
        case FeedDType::kFloat64: { double v; memcpy(&v, f.bytes.data() + i * 8, 8); return v; }
        case FeedDType::kUInt8: return f.bytes[i];
        case FeedDType::kBool: return f.bytes[i] ? 1.0 : 0.0;
    }
    return 0.0;
}

/** Build the raw input buffer expected by ONNX, converting from the JS feed dtype. */
static bool BuildInputBytes(ONNXTensorElementDataType type, const FeedDesc &f, size_t elems,
                            std::vector<uint8_t> *out, std::string *err) {
    const size_t esz = OrtTypeSize(type);
    if (esz == 0) {
        *err = Str("input '%s': ONNX type %d unsupported", f.name.c_str(), static_cast<int>(type));
        return false;
    }
    if (!f.hasFill && f.count != elems) {
        *err = Str("feed '%s' has %zu elements, tensor needs %zu", f.name.c_str(), f.count, elems);
        return false;
    }
    out->resize(elems * esz);
    if (f.hasFill) {
        for (size_t i = 0; i < elems; i++) {
            const double d = f.fill;
            switch (type) {
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: { float v = static_cast<float>(d); memcpy(out->data() + i * 4, &v, 4); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: { double v = d; memcpy(out->data() + i * 8, &v, 8); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: { int64_t v = static_cast<int64_t>(d); memcpy(out->data() + i * 8, &v, 8); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: { int32_t v = static_cast<int32_t>(d); memcpy(out->data() + i * 4, &v, 4); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: { int16_t v = static_cast<int16_t>(d); memcpy(out->data() + i * 2, &v, 2); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: { uint16_t v = static_cast<uint16_t>(d); memcpy(out->data() + i * 2, &v, 2); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: { uint32_t v = static_cast<uint32_t>(d); memcpy(out->data() + i * 4, &v, 4); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: { uint64_t v = static_cast<uint64_t>(d); memcpy(out->data() + i * 8, &v, 8); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: { uint16_t v = F32ToF16(static_cast<float>(d)); memcpy(out->data() + i * 2, &v, 2); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: { int8_t v = static_cast<int8_t>(d); out->at(i) = static_cast<uint8_t>(v); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: { out->at(i) = static_cast<uint8_t>(d); break; }
                case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: { out->at(i) = d != 0.0 ? 1 : 0; break; }
                default: *err = Str("input '%s': fill unsupported for type %d", f.name.c_str(), static_cast<int>(type)); return false;
            }
        }
        return true;
    }
    for (size_t i = 0; i < elems; i++) {
        const double d = ReadElem(f, i);
        switch (type) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: { float v = static_cast<float>(d); memcpy(out->data() + i * 4, &v, 4); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: { double v = d; memcpy(out->data() + i * 8, &v, 8); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: { int64_t v = static_cast<int64_t>(d); memcpy(out->data() + i * 8, &v, 8); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: { int32_t v = static_cast<int32_t>(d); memcpy(out->data() + i * 4, &v, 4); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: { int16_t v = static_cast<int16_t>(d); memcpy(out->data() + i * 2, &v, 2); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: { uint16_t v = static_cast<uint16_t>(d); memcpy(out->data() + i * 2, &v, 2); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: { uint32_t v = static_cast<uint32_t>(d); memcpy(out->data() + i * 4, &v, 4); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: { uint64_t v = static_cast<uint64_t>(d); memcpy(out->data() + i * 8, &v, 8); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: { uint16_t v = F32ToF16(static_cast<float>(d)); memcpy(out->data() + i * 2, &v, 2); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: { int8_t v = static_cast<int8_t>(d); out->at(i) = static_cast<uint8_t>(v); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: { out->at(i) = static_cast<uint8_t>(d); break; }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: { out->at(i) = d != 0.0 ? 1 : 0; break; }
            default: *err = Str("input '%s': ONNX type %d unsupported", f.name.c_str(), static_cast<int>(type)); return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ output stats

struct OutStat {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    int64_t elements = 0;
    size_t bytes = 0;
    double minV = 0.0;
    double maxV = 0.0;
    double meanV = 0.0;
    double absMaxV = 0.0;
    double first[8] = {0};
    int firstN = 0;
    std::vector<float> data;   // only when requested and dtype is float32
    bool hasData = false;
};

static void StatTensor(const Ort::Value &v, const std::vector<int64_t> &shape,
                       ONNXTensorElementDataType type, bool wantData, OutStat *out) {
    out->dtype = OrtTypeName(type);
    out->shape = shape;
    out->elements = ShapeElems(shape);
    out->bytes = static_cast<size_t>(out->elements) * OrtTypeSize(type);
    if (out->elements <= 0) return;
    const void *p = v.GetTensorRawData();
    if (p == nullptr) return;
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        const float *f = static_cast<const float *>(p);
        const int64_t n = out->elements;
        double mn = f[0], mx = f[0], sum = 0.0, absMax = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double d = f[i];
            if (d < mn) mn = d;
            if (d > mx) mx = d;
            sum += d;
            const double a = fabs(d);
            if (a > absMax) absMax = a;
            if (i < 8) { out->first[i] = d; out->firstN = static_cast<int>(i) + 1; }
        }
        out->minV = mn;
        out->maxV = mx;
        out->meanV = sum / static_cast<double>(n);
        out->absMaxV = absMax;
        if (wantData) {
            out->data.assign(f, f + n);
            out->hasData = true;
        }
        return;
    }
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        const int64_t *f = static_cast<const int64_t *>(p);
        int64_t mn = f[0], mx = f[0];
        double sum = 0;
        for (int64_t i = 0; i < out->elements; i++) {
            if (f[i] < mn) mn = f[i];
            if (f[i] > mx) mx = f[i];
            sum += static_cast<double>(f[i]);
            if (i < 8) { out->first[i] = static_cast<double>(f[i]); out->firstN = static_cast<int>(i) + 1; }
        }
        out->minV = static_cast<double>(mn);
        out->maxV = static_cast<double>(mx);
        out->meanV = sum / static_cast<double>(out->elements);
        out->absMaxV = std::max(fabs(out->minV), fabs(out->maxV));
        return;
    }
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
        const int32_t *f = static_cast<const int32_t *>(p);
        int32_t mn = f[0], mx = f[0];
        double sum = 0;
        for (int64_t i = 0; i < out->elements; i++) {
            if (f[i] < mn) mn = f[i];
            if (f[i] > mx) mx = f[i];
            sum += f[i];
            if (i < 8) { out->first[i] = f[i]; out->firstN = static_cast<int>(i) + 1; }
        }
        out->minV = mn;
        out->maxV = mx;
        out->meanV = sum / static_cast<double>(out->elements);
        out->absMaxV = std::max(fabs(out->minV), fabs(out->maxV));
    }
}

static napi_value StatToJs(napi_env env, const OutStat &s) {
    napi_value o = nullptr;
    napi_create_object(env, &o);
    SetProp(env, o, "name", MakeString(env, s.name));
    SetProp(env, o, "dtype", MakeString(env, s.dtype));
    SetProp(env, o, "elements", MakeInt(env, s.elements));
    SetProp(env, o, "bytes", MakeInt(env, static_cast<int64_t>(s.bytes)));
    SetProp(env, o, "min", MakeDouble(env, s.minV));
    SetProp(env, o, "max", MakeDouble(env, s.maxV));
    SetProp(env, o, "mean", MakeDouble(env, s.meanV));
    SetProp(env, o, "absMax", MakeDouble(env, s.absMaxV));
    SetProp(env, o, "shapeText", MakeString(env, ShapeStr(s.shape)));
    napi_value shapeArr = nullptr;
    napi_create_array_with_length(env, s.shape.size(), &shapeArr);
    for (size_t i = 0; i < s.shape.size(); i++) {
        napi_set_element(env, shapeArr, static_cast<uint32_t>(i), MakeInt(env, s.shape[i]));
    }
    SetProp(env, o, "shape", shapeArr);
    napi_value firstArr = nullptr;
    napi_create_array_with_length(env, s.firstN, &firstArr);
    for (int i = 0; i < s.firstN; i++) {
        napi_set_element(env, firstArr, static_cast<uint32_t>(i), MakeDouble(env, s.first[i]));
    }
    SetProp(env, o, "first", firstArr);
    if (s.hasData) {
        void *buf = nullptr;
        napi_value ab = nullptr;
        napi_create_arraybuffer(env, s.data.size() * sizeof(float), &buf, &ab);
        memcpy(buf, s.data.data(), s.data.size() * sizeof(float));
        napi_value ta = nullptr;
        napi_create_typedarray(env, napi_float32_array, s.data.size(), ab, 0, &ta);
        SetProp(env, o, "data", ta);
    }
    return o;
}

// ------------------------------------------------------------------ run job

struct RunJob {
    int modelId = 0;
    std::vector<FeedDesc> feed;
    bool returnData = false;

    bool ok = false;
    std::string msg;
    int64_t predictMs = 0;
    std::string threadPid;
    std::vector<OutStat> outs;
    napi_async_work work = nullptr;
    napi_deferred deferred = nullptr;
};

static void DoPredict(RunJob *job) {
    std::shared_ptr<ModelEntry> me = FindModel(job->modelId);
    if (me == nullptr) {
        job->ok = false;
        job->msg = Str("model %d not loaded", job->modelId);
        return;
    }
    std::lock_guard<std::mutex> busy(me->busy);
    const size_t nIn = me->inNames.size();
    if (nIn == 0) {
        job->ok = false;
        job->msg = "model has no inputs";
        return;
    }

    // Feed buffers must stay alive until Run() returns.
    std::vector<std::vector<uint8_t>> inBytes(nIn);
    std::vector<std::vector<int64_t>> inShape(nIn);
    std::vector<Ort::Value> inVals;
    inVals.reserve(nIn);
    std::vector<const char *> inNames;
    inNames.reserve(nIn);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::string err;
    for (size_t i = 0; i < nIn; i++) {
        const std::string &name = me->inNames[i];
        std::vector<int64_t> shape = me->inShape[i];
        const ONNXTensorElementDataType type = me->inType[i];

        const FeedDesc *hit = nullptr;
        for (size_t k = 0; k < job->feed.size(); k++) {
            if (job->feed[k].name == name || (job->feed[k].name.empty() && k == i)) {
                hit = &job->feed[k];
                break;
            }
        }
        if (hit == nullptr) {
            job->ok = false;
            job->msg = Str("no feed value for input '%s'", name.c_str());
            return;
        }
        // a dynamic axis (-1) must come from the caller's feed.shape
        bool dynamic = false;
        for (int64_t d : shape) {
            if (d <= 0) { dynamic = true; break; }
        }
        if (dynamic) {
            if (hit->shape.empty() || hit->shape.size() != shape.size()) {
                job->ok = false;
                job->msg = Str("input '%s' has a dynamic axis %s; feed.shape %s required", name.c_str(),
                               ShapeStr(shape).c_str(), ShapeStr(hit->shape).c_str());
                return;
            }
            for (size_t d = 0; d < shape.size(); d++) {
                if (shape[d] <= 0) shape[d] = hit->shape[d];
            }
        }
        int64_t elems = ShapeElems(shape);
        if (elems <= 0) {
            job->ok = false;
            job->msg = Str("input '%s' bad shape %s", name.c_str(), ShapeStr(shape).c_str());
            return;
        }
        if (!BuildInputBytes(type, *hit, static_cast<size_t>(elems), &inBytes[i], &err)) {
            job->ok = false;
            job->msg = Str("input '%s': %s", name.c_str(), err.c_str());
            return;
        }
        inShape[i] = shape;
        LogI("[native-ort] input[%zu] %s %s %s elem=%lld", i, name.c_str(), OrtTypeName(type),
             ShapeStr(shape).c_str(), static_cast<long long>(elems));
        inNames.push_back(name.c_str());
    }

    try {
        for (size_t i = 0; i < nIn; i++) {
            inVals.push_back(Ort::Value::CreateTensor(
                mem, inBytes[i].data(), inBytes[i].size(), inShape[i].data(), inShape[i].size(),
                me->inType[i]));
        }
        std::vector<const char *> outNames;
        outNames.reserve(me->outNames.size());
        for (const auto &n : me->outNames) outNames.push_back(n.c_str());

        int64_t t0 = NowMs();
        std::vector<Ort::Value> outVals = me->session->Run(Ort::RunOptions{nullptr}, inNames.data(),
                                                          inVals.data(), inVals.size(),
                                                          outNames.data(), outNames.size());
        job->predictMs = NowMs() - t0;
        for (size_t i = 0; i < outVals.size() && i < me->outNames.size(); i++) {
            auto info = outVals[i].GetTensorTypeAndShapeInfo();
            OutStat s;
            s.name = me->outNames[i];
            StatTensor(outVals[i], info.GetShape(), info.GetElementType(), job->returnData, &s);
            LogI("[native-ort] output[%zu] %s %s %s min=%.6f max=%.6f mean=%.6f", i, s.name.c_str(),
                 s.dtype.c_str(), ShapeStr(s.shape).c_str(), s.minV, s.maxV, s.meanV);
            job->outs.push_back(std::move(s));
        }
    } catch (const std::exception &e) {
        job->ok = false;
        job->msg = Str("ORT run failed: %s", e.what());
        LogE("[native-ort] %s", job->msg.c_str());
        return;
    }
    LogI("[native-ort] predict ok in %lld ms, %zu outputs", static_cast<long long>(job->predictMs),
         job->outs.size());
    job->ok = true;
    job->msg = "ok";
}

static void RunExecute(napi_env env, void *data) {
    RunJob *job = static_cast<RunJob *>(data);
    (void)env;
    // Dedicated pthread: never the JS thread, never the libuv pool thread.
    std::thread worker([job]() {
        job->threadPid = TidStr();
        LogI("[native-ort] predict thread=%s model=%d feeds=%zu", job->threadPid.c_str(), job->modelId,
             job->feed.size());
        DoPredict(job);
    });
    worker.join();
}

static void RunComplete(napi_env env, napi_status status, void *data) {
    RunJob *job = static_cast<RunJob *>(data);
    (void)status;
    napi_value result = nullptr;
    napi_create_object(env, &result);
    SetProp(env, result, "ok", MakeBool(env, job->ok));
    SetProp(env, result, "modelId", MakeInt(env, job->modelId));
    SetProp(env, result, "predictMs", MakeInt(env, job->predictMs));
    SetProp(env, result, "threadPid", MakeString(env, job->threadPid));
    SetProp(env, result, "msg", MakeString(env, job->msg));
    napi_value arr = nullptr;
    napi_create_array_with_length(env, job->outs.size(), &arr);
    for (size_t i = 0; i < job->outs.size(); i++) {
        napi_set_element(env, arr, static_cast<uint32_t>(i), StatToJs(env, job->outs[i]));
    }
    SetProp(env, result, "outputs", arr);
    if (job->ok) {
        napi_resolve_deferred(env, job->deferred, result);
    } else {
        napi_value errMsg = MakeString(env, job->msg);
        napi_value errObj = nullptr;
        napi_create_error(env, nullptr, errMsg, &errObj);
        napi_reject_deferred(env, job->deferred, errObj);
    }
    napi_delete_async_work(env, job->work);
    delete job;
}

// ------------------------------------------------------------------ init()

static napi_value Init(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value argv[2] = {nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc >= 2 && argv[1] != nullptr) {
        napi_valuetype t = napi_undefined;
        napi_typeof(env, argv[1], &t);
        if (t == napi_number) {
            int32_t n = 4;
            napi_get_value_int32(env, argv[1], &n);
            if (n > 0 && n <= 16) g_threadNum = n;
        }
    }
    std::string err;
    const bool ok = EnsureEnv(&err);
    g_inited = ok;
    LogI("[native-ort] init ok=%d threadNum=%d thread=%s env=%s", static_cast<int>(ok), g_threadNum,
         TidStr().c_str(), err.c_str());

    napi_value o = nullptr;
    napi_create_object(env, &o);
    SetProp(env, o, "ok", MakeBool(env, ok));
    SetProp(env, o, "threadNum", MakeInt(env, g_threadNum));
    std::string abi =
#if defined(__aarch64__)
        "arm64-v8a";
#elif defined(__x86_64__)
        "x86_64";
#elif defined(__arm__)
        "armeabi-v7a";
#else
        "unknown";
#endif
    SetProp(env, o, "abi", MakeString(env, abi));
    SetProp(env, o, "lib", MakeString(env, "libonnxruntime.so"));
    SetProp(env, o, "engine", MakeString(env, "ort"));
    SetProp(env, o, "version", MakeString(env, Str("onnxruntime/%s", OrtGetApiBase()->GetVersionString())));
    if (!ok) SetProp(env, o, "msg", MakeString(env, err));
    return o;
}

// ------------------------------------------------------------------ loadModel()

static napi_value TensorInfoToJs(napi_env env, const std::string &name,
                                  ONNXTensorElementDataType type,
                                  const std::vector<int64_t> &shape) {
    napi_value o = nullptr;
    napi_create_object(env, &o);
    SetProp(env, o, "name", MakeString(env, name));
    SetProp(env, o, "dtype", MakeString(env, OrtTypeName(type)));
    SetProp(env, o, "dtypeId", MakeInt(env, static_cast<int64_t>(type)));
    napi_value shapeArr = nullptr;
    napi_create_array_with_length(env, shape.size(), &shapeArr);
    for (size_t i = 0; i < shape.size(); i++) {
        napi_set_element(env, shapeArr, static_cast<uint32_t>(i), MakeInt(env, shape[i]));
    }
    SetProp(env, o, "shape", shapeArr);
    SetProp(env, o, "shapeText", MakeString(env, ShapeStr(shape)));
    const int64_t elems = ShapeElems(shape);
    SetProp(env, o, "elements", MakeInt(env, elems));
    SetProp(env, o, "bytes", MakeInt(env, elems * static_cast<int64_t>(OrtTypeSize(type))));
    return o;
}

static napi_value LoadModel(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    napi_value o = nullptr;
    napi_create_object(env, &o);
    bool isStr = false;
    const std::string path = (argc >= 1 && argv[0] != nullptr) ? StringArg(env, argv[0], &isStr) : "";
    if (!isStr || path.empty()) {
        SetProp(env, o, "ok", MakeBool(env, false));
        SetProp(env, o, "loadMs", MakeInt(env, 0));
        SetProp(env, o, "msg", MakeString(env, "loadModel(path) requires a string path"));
        return o;
    }
    LogI("[native-ort] loadModel %s thread=%s", path.c_str(), TidStr().c_str());
    std::string err;
    if (!EnsureEnv(&err)) {
        SetProp(env, o, "ok", MakeBool(env, false));
        SetProp(env, o, "loadMs", MakeInt(env, 0));
        SetProp(env, o, "msg", MakeString(env, err));
        return o;
    }
    auto entry = std::make_shared<ModelEntry>();
    entry->path = path;
    const int64_t t0 = NowMs();
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(g_threadNum);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        entry->session = std::make_unique<Ort::Session>(*g_env, path.c_str(), opts);
        entry->loadMs = NowMs() - t0;

        Ort::AllocatorWithDefaultOptions alloc;
        const size_t nIn = entry->session->GetInputCount();
        for (size_t i = 0; i < nIn; i++) {
            auto nm = entry->session->GetInputNameAllocated(i, alloc);
            entry->inNames.push_back(nm.get());
            auto info = entry->session->GetInputTypeInfo(i);
            auto ts = info.GetTensorTypeAndShapeInfo();
            entry->inType.push_back(ts.GetElementType());
            entry->inShape.push_back(ts.GetShape());
        }
        const size_t nOut = entry->session->GetOutputCount();
        for (size_t i = 0; i < nOut; i++) {
            auto nm = entry->session->GetOutputNameAllocated(i, alloc);
            entry->outNames.push_back(nm.get());
            auto info = entry->session->GetOutputTypeInfo(i);
            auto ts = info.GetTensorTypeAndShapeInfo();
            entry->outType.push_back(ts.GetElementType());
            entry->outShape.push_back(ts.GetShape());
        }
    } catch (const std::exception &e) {
        entry->loadMs = NowMs() - t0;
        LogE("[native-ort] session failed: %s", e.what());
        SetProp(env, o, "ok", MakeBool(env, false));
        SetProp(env, o, "loadMs", MakeInt(env, entry->loadMs));
        SetProp(env, o, "path", MakeString(env, path));
        SetProp(env, o, "msg", MakeString(env, Str("Ort::Session: %s", e.what())));
        return o;
    }
    {
        std::lock_guard<std::mutex> lk(g_registry);
        entry->id = g_nextId++;
        g_models[entry->id] = entry;
    }
    LogI("[native-ort] loaded id=%d in %lld ms inputs=%zu outputs=%zu", entry->id,
         static_cast<long long>(entry->loadMs), entry->inNames.size(), entry->outNames.size());
    for (size_t i = 0; i < entry->inNames.size(); i++) {
        LogI("[native-ort] in[%zu] %s %s %s", i, entry->inNames[i].c_str(),
             OrtTypeName(entry->inType[i]), ShapeStr(entry->inShape[i]).c_str());
    }
    for (size_t i = 0; i < entry->outNames.size(); i++) {
        LogI("[native-ort] out[%zu] %s %s %s", i, entry->outNames[i].c_str(),
             OrtTypeName(entry->outType[i]), ShapeStr(entry->outShape[i]).c_str());
    }

    SetProp(env, o, "ok", MakeBool(env, true));
    SetProp(env, o, "modelId", MakeInt(env, entry->id));
    SetProp(env, o, "loadMs", MakeInt(env, entry->loadMs));
    SetProp(env, o, "path", MakeString(env, path));
    napi_value inArr = nullptr;
    napi_create_array_with_length(env, entry->inNames.size(), &inArr);
    for (size_t i = 0; i < entry->inNames.size(); i++) {
        napi_set_element(env, inArr, static_cast<uint32_t>(i),
                         TensorInfoToJs(env, entry->inNames[i], entry->inType[i], entry->inShape[i]));
    }
    SetProp(env, o, "inputs", inArr);
    napi_value outArr = nullptr;
    napi_create_array_with_length(env, entry->outNames.size(), &outArr);
    for (size_t i = 0; i < entry->outNames.size(); i++) {
        napi_set_element(env, outArr, static_cast<uint32_t>(i),
                         TensorInfoToJs(env, entry->outNames[i], entry->outType[i], entry->outShape[i]));
    }
    SetProp(env, o, "outputs", outArr);
    return o;
}

// ------------------------------------------------------------------ run()

static bool ParseShapeProp(napi_env env, napi_value v, std::vector<int64_t> *out) {
    napi_value sv = nullptr;
    if (napi_get_named_property(env, v, "shape", &sv) != napi_ok) return false;
    bool isArr = false;
    napi_is_array(env, sv, &isArr);
    if (!isArr) return false;
    uint32_t n = 0;
    napi_get_array_length(env, sv, &n);
    out->clear();
    for (uint32_t i = 0; i < n; i++) {
        napi_value e = nullptr;
        napi_get_element(env, sv, i, &e);
        int64_t d = 0;
        if (napi_get_value_int64(env, e, &d) != napi_ok) {
            double dd = 0;
            if (napi_get_value_double(env, e, &dd) != napi_ok) return false;
            d = static_cast<int64_t>(dd);
        }
        out->push_back(d);
    }
    return !out->empty();
}

static bool ParseFeedEntry(napi_env env, napi_value v, size_t idx, FeedDesc *out, std::string *err) {
    napi_valuetype t = napi_undefined;
    napi_typeof(env, v, &t);
    if (t != napi_object) {
        *err = Str("feed[%zu] is not an object", idx);
        return false;
    }
    GetStringProp(env, v, "name", &out->name);
    out->jsDType = "float32";
    std::string dtStr;
    if (GetStringProp(env, v, "dtype", &dtStr)) out->jsDType = dtStr;
    if (!ParseFeedDType(out->jsDType, &out->dtype)) {
        *err = Str("feed[%zu] unknown dtype '%s'", idx, out->jsDType.c_str());
        return false;
    }
    ParseShapeProp(env, v, &out->shape);

    napi_value fillv = nullptr;
    if (napi_get_named_property(env, v, "fill", &fillv) == napi_ok) {
        napi_valuetype ft = napi_undefined;
        napi_typeof(env, fillv, &ft);
        if (ft == napi_number) {
            napi_get_value_double(env, fillv, &out->fill);
            out->hasFill = true;
            return true;
        }
    }

    napi_value data = nullptr;
    if (napi_get_named_property(env, v, "data", &data) != napi_ok) {
        *err = Str("feed[%zu] '%s' has neither data nor fill", idx, out->name.c_str());
        return false;
    }
    napi_valuetype dtype = napi_undefined;
    napi_typeof(env, data, &dtype);
    if (dtype != napi_object) {
        *err = Str("feed[%zu] '%s' data is not a TypedArray/ArrayBuffer", idx, out->name.c_str());
        return false;
    }
    const size_t esz = FeedElemSize(out->dtype);
    if (esz == 0) {
        *err = Str("feed[%zu] bad dtype", idx);
        return false;
    }
    // NOTE: ArkTS reports every TypedArray as napi_uint8_array, so the element
    // count comes from byteLength / the dtype the caller declared (see vitsms.cpp).
    bool isTa = false;
    napi_is_typedarray(env, data, &isTa);
    void *ptr = nullptr;
    size_t byteLen = 0;
    if (isTa) {
        napi_typedarray_type ta = napi_float32_array;
        size_t len = 0;
        napi_value ab = nullptr;
        size_t off = 0;
        if (napi_get_typedarray_info(env, data, &ta, &len, &ptr, &ab, &off) != napi_ok) {
            *err = Str("feed[%zu] typedarray parse failed", idx);
            return false;
        }
        napi_value blv = nullptr;
        double bl = 0;
        if (napi_get_named_property(env, data, "byteLength", &blv) == napi_ok &&
            napi_get_value_double(env, blv, &bl) == napi_ok) {
            byteLen = static_cast<size_t>(bl);
        } else {
            byteLen = len;
        }
    } else {
        bool isAb = false;
        napi_is_arraybuffer(env, data, &isAb);
        if (!isAb) {
            *err = Str("feed[%zu] '%s' data is not a TypedArray/ArrayBuffer", idx, out->name.c_str());
            return false;
        }
        napi_get_arraybuffer_info(env, data, &ptr, &byteLen);
    }
    if (ptr == nullptr || byteLen == 0) {
        *err = Str("feed[%zu] '%s' empty data", idx, out->name.c_str());
        return false;
    }
    out->count = byteLen / esz;
    out->bytes.assign(static_cast<uint8_t *>(ptr), static_cast<uint8_t *>(ptr) + byteLen);
    return true;
}

static napi_value Run(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value argv[3] = {nullptr, nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);

    int32_t modelId = 0;
    if (argc < 1 || argv[0] == nullptr || napi_get_value_int32(env, argv[0], &modelId) != napi_ok) {
        napi_throw_type_error(env, nullptr, "run(modelId, feed, returnData?) requires a numeric modelId");
        return nullptr;
    }
    RunJob *job = new RunJob();
    job->modelId = modelId;
    if (argc >= 3 && argv[2] != nullptr) {
        napi_valuetype t = napi_undefined;
        napi_typeof(env, argv[2], &t);
        if (t == napi_boolean) napi_get_value_bool(env, argv[2], &job->returnData);
    }
    bool isArr = false;
    if (argc >= 2 && argv[1] != nullptr) napi_is_array(env, argv[1], &isArr);
    if (isArr) {
        uint32_t n = 0;
        napi_get_array_length(env, argv[1], &n);
        for (uint32_t i = 0; i < n; i++) {
            napi_value item = nullptr;
            napi_get_element(env, argv[1], i, &item);
            FeedDesc d;
            std::string err;
            if (!ParseFeedEntry(env, item, i, &d, &err)) {
                napi_throw_error(env, nullptr, err.c_str());
                delete job;
                return nullptr;
            }
            job->feed.push_back(std::move(d));
        }
    }
    LogI("[native-ort] run(model=%d feeds=%zu returnData=%d) thread=%s", modelId, job->feed.size(),
         static_cast<int>(job->returnData), TidStr().c_str());

    napi_value promise = nullptr;
    napi_create_promise(env, &job->deferred, &promise);
    napi_value name = MakeString(env, "ortms.run");
    napi_create_async_work(env, nullptr, name, RunExecute, RunComplete, job, &job->work);
    napi_queue_async_work(env, job->work);
    return promise;
}

// ------------------------------------------------------------------ destroy() / version()

static napi_value Destroy(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    int32_t modelId = -1;
    if (argc >= 1 && argv[0] != nullptr) {
        napi_valuetype t = napi_undefined;
        napi_typeof(env, argv[0], &t);
        if (t == napi_number) napi_get_value_int32(env, argv[0], &modelId);
    }
    int destroyed = 0;
    std::vector<std::shared_ptr<ModelEntry>> pending;
    {
        std::lock_guard<std::mutex> lk(g_registry);
        for (auto it = g_models.begin(); it != g_models.end();) {
            if (modelId < 0 || it->first == modelId) {
                pending.push_back(it->second);
                it = g_models.erase(it);
                destroyed++;
            } else {
                ++it;
            }
        }
    }
    for (auto &e : pending) {
        std::lock_guard<std::mutex> busy(e->busy);
        e->session.reset();
        LogI("[native-ort] destroyed model id=%d", e->id);
    }
    napi_value o = nullptr;
    napi_create_object(env, &o);
    SetProp(env, o, "ok", MakeBool(env, true));
    SetProp(env, o, "destroyed", MakeInt(env, destroyed));
    return o;
}

static napi_value Version(napi_env env, napi_callback_info info) {
    (void)info;
    return MakeString(env, Str("ortms/1 napi + onnxruntime/%s", OrtGetApiBase()->GetVersionString()));
}

// ------------------------------------------------------------------ module init

EXTERN_C_START
static napi_value ModuleInit(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        {"init", nullptr, Init, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"loadModel", nullptr, LoadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"run", nullptr, Run, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"destroy", nullptr, Destroy, nullptr, nullptr, nullptr, napi_default, nullptr},
        {"version", nullptr, Version, nullptr, nullptr, nullptr, napi_default, nullptr},
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    LogI("[native-ort] libortms.so module loaded");
    return exports;
}
EXTERN_C_END

static napi_module g_ortmsModule = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = ModuleInit,
    .nm_modname = "ortms",
    .nm_priv = nullptr,
    .reserved = {0},
};

extern "C" __attribute__((constructor)) void RegisterOrtMsModule(void) {
    napi_module_register(&g_ortmsModule);
}
