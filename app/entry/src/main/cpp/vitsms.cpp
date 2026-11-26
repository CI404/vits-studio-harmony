/*
 * vitsms.cpp - VITS on-device inference bridge over the MindSpore Lite NDK.
 *
 * Why: the ArkTS MindSpore Lite Kit (Model.predict) deadlocks on HarmonyOS
 * (THREAD_BLOCK_6S, CPU 0%) both on device and emulator. This module calls the
 * C API (libmindspore_lite_ndk.so) directly, on a dedicated pthread, so the JS
 * worker is never blocked.
 *
 * Exposed to ArkTS (see types/libvitsms/index.d.ts):
 *   init(context, threadNum?) -> { ok, threadNum, lib, abi }
 *   loadModel(path)           -> { ok, modelId, loadMs, inputs[], outputs[], path }
 *   run(modelId, feed, returnData?) -> Promise<{ ok, predictMs, threadPid, outputs[], msg }>
 *   destroy(modelId?)         -> { ok, destroyed }
 *   version()                 -> string
 *
 * feed item: { name?, shape?, dtype?, data?, fill? }
 *   dtype: 'float32' | 'int32' | 'int64' | 'uint8';  data: TypedArray / ArrayBuffer
 *   fill : number  -> build the tensor from a constant (avoids shipping MBs of zeros)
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

#include "mindspore/model.h"
#include "mindspore/context.h"
#include "mindspore/tensor.h"
#include "mindspore/types.h"
#include "mindspore/data_type.h"

#ifndef LOG_DOMAIN
#define LOG_DOMAIN 0x0000
#endif
#ifndef LOG_TAG
#define LOG_TAG "VitsNative"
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

// ------------------------------------------------------------------ helpers

static const char *DTypeName(OH_AI_DataType t) {
    switch (t) {
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT32: return "float32";
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT16: return "float16";
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT64: return "float64";
        case OH_AI_DATATYPE_NUMBERTYPE_INT64:   return "int64";
        case OH_AI_DATATYPE_NUMBERTYPE_INT32:   return "int32";
        case OH_AI_DATATYPE_NUMBERTYPE_INT16:   return "int16";
        case OH_AI_DATATYPE_NUMBERTYPE_INT8:    return "int8";
        case OH_AI_DATATYPE_NUMBERTYPE_UINT8:   return "uint8";
        case OH_AI_DATATYPE_NUMBERTYPE_BOOL:    return "bool";
        default: return "other";
    }
}

static size_t DTypeSize(OH_AI_DataType t) {
    switch (t) {
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT32: return 4;
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT16: return 2;
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT64: return 8;
        case OH_AI_DATATYPE_NUMBERTYPE_INT64:   return 8;
        case OH_AI_DATATYPE_NUMBERTYPE_INT32:   return 4;
        case OH_AI_DATATYPE_NUMBERTYPE_INT16:   return 2;
        case OH_AI_DATATYPE_NUMBERTYPE_INT8:    return 1;
        case OH_AI_DATATYPE_NUMBERTYPE_UINT8:   return 1;
        case OH_AI_DATATYPE_NUMBERTYPE_BOOL:    return 1;
        default: return 0;
    }
}

static std::string ShapeStr(const int64_t *shape, size_t n) {
    std::string s = "[";
    for (size_t i = 0; i < n; i++) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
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

// ------------------------------------------------------------------ model registry

struct ModelEntry {
    int id = 0;
    OH_AI_ModelHandle model = nullptr;
    OH_AI_ContextHandle ctx = nullptr;
    std::string path;
    std::mutex busy;      // one predict at a time per model
    int64_t loadMs = 0;
};

static std::mutex g_registry;
static std::map<int, std::shared_ptr<ModelEntry>> g_models;
static int g_nextId = 1;
static int g_threadNum = 1;
/** OH_AI thread affinity mode: 0 none, 1 big cores, 2 medium, 3 little. */
static int g_affinityMode = 0;
static bool g_inited = false;

static std::shared_ptr<ModelEntry> FindModel(int id) {
    std::lock_guard<std::mutex> lk(g_registry);
    auto it = g_models.find(id);
    if (it == g_models.end()) return nullptr;
    return it->second;
}

// ------------------------------------------------------------------ feed parsing

enum class FeedDType { kFloat32, kInt32, kInt64, kFloat64, kUInt8 };

struct FeedDesc {
    std::string name;
    FeedDType dtype = FeedDType::kFloat32;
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
    return false;
}

static size_t FeedElemSize(FeedDType t) {
    switch (t) {
        case FeedDType::kFloat32: return 4;
        case FeedDType::kInt32: return 4;
        case FeedDType::kInt64: return 8;
        case FeedDType::kFloat64: return 8;
        case FeedDType::kUInt8: return 1;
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
    }
    return 0.0;
}

// Copy one JS feed entry into the model tensor (with dtype conversion).
static bool FillTensor(OH_AI_TensorHandle t, const FeedDesc &f, std::string *err) {
    const int64_t elem = OH_AI_TensorGetElementNum(t);
    const size_t dsize = OH_AI_TensorGetDataSize(t);
    const OH_AI_DataType dt = OH_AI_TensorGetDataType(t);
    size_t need = DTypeSize(dt);
    if (need == 0) {
        *err = Str("tensor dtype %d unsupported", static_cast<int>(dt));
        return false;
    }
    if (static_cast<size_t>(elem) * need != dsize) {
        *err = Str("tensor size mismatch elem=%lld need=%zu dsize=%zu", static_cast<long long>(elem), need, dsize);
        return false;
    }
    void *dst = OH_AI_TensorGetMutableData(t);
    if (dst == nullptr) {
        *err = "OH_AI_TensorGetMutableData returned null";
        return false;
    }
    if (f.hasFill) {
        switch (dt) {
            case OH_AI_DATATYPE_NUMBERTYPE_FLOAT32: {
                float *p = static_cast<float *>(dst);
                for (int64_t i = 0; i < elem; i++) p[i] = static_cast<float>(f.fill);
                break;
            }
            case OH_AI_DATATYPE_NUMBERTYPE_INT32: {
                int32_t *p = static_cast<int32_t *>(dst);
                for (int64_t i = 0; i < elem; i++) p[i] = static_cast<int32_t>(f.fill);
                break;
            }
            case OH_AI_DATATYPE_NUMBERTYPE_INT64: {
                int64_t *p = static_cast<int64_t *>(dst);
                for (int64_t i = 0; i < elem; i++) p[i] = static_cast<int64_t>(f.fill);
                break;
            }
            default:
                memset(dst, 0, dsize);
                break;
        }
        return true;
    }
    if (static_cast<size_t>(elem) != f.count) {
        *err = Str("feed '%s' has %zu elements, tensor needs %lld", f.name.c_str(), f.count,
                   static_cast<long long>(elem));
        return false;
    }
    switch (dt) {
        case OH_AI_DATATYPE_NUMBERTYPE_FLOAT32: {
            float *p = static_cast<float *>(dst);
            for (int64_t i = 0; i < elem; i++) p[i] = static_cast<float>(ReadElem(f, i));
            break;
        }
        case OH_AI_DATATYPE_NUMBERTYPE_INT32: {
            int32_t *p = static_cast<int32_t *>(dst);
            for (int64_t i = 0; i < elem; i++) p[i] = static_cast<int32_t>(ReadElem(f, i));
            break;
        }
        case OH_AI_DATATYPE_NUMBERTYPE_INT64: {
            int64_t *p = static_cast<int64_t *>(dst);
            for (int64_t i = 0; i < elem; i++) p[i] = static_cast<int64_t>(ReadElem(f, i));
            break;
        }
        default:
            if (f.bytes.size() == dsize) {
                memcpy(dst, f.bytes.data(), dsize);
            } else {
                *err = Str("tensor dtype %s cannot take feed dtype %s", DTypeName(dt), f.jsDType.c_str());
                return false;
            }
            break;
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

static void StatTensor(OH_AI_TensorHandle t, bool wantData, OutStat *out) {
    const char *name = OH_AI_TensorGetName(t);
    out->name = name ? name : "";
    const OH_AI_DataType dt = OH_AI_TensorGetDataType(t);
    out->dtype = DTypeName(dt);
    size_t dims = 0;
    const int64_t *shape = OH_AI_TensorGetShape(t, &dims);
    if (shape != nullptr) {
        for (size_t i = 0; i < dims; i++) out->shape.push_back(shape[i]);
    }
    out->elements = OH_AI_TensorGetElementNum(t);
    out->bytes = OH_AI_TensorGetDataSize(t);
    const void *p = OH_AI_TensorGetData(t);
    if (p == nullptr || out->elements <= 0) return;

    if (dt == OH_AI_DATATYPE_NUMBERTYPE_FLOAT32) {
        const float *f = static_cast<const float *>(p);
        int64_t n = out->elements;
        double mn = f[0], mx = f[0], sum = 0.0, absMax = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double v = f[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += v;
            double a = fabs(v);
            if (a > absMax) absMax = a;
            if (i < 8) { out->first[i] = v; out->firstN = static_cast<int>(i) + 1; }
        }
        out->minV = mn;
        out->maxV = mx;
        out->meanV = sum / static_cast<double>(n);
        out->absMaxV = absMax;
        if (wantData) {
            out->data.assign(f, f + n);
            out->hasData = true;
        }
    } else if (dt == OH_AI_DATATYPE_NUMBERTYPE_INT32) {
        const int32_t *f = static_cast<const int32_t *>(p);
        int64_t mn = f[0], mx = f[0];
        double sum = 0;
        for (int64_t i = 0; i < out->elements; i++) {
            if (f[i] < mn) mn = f[i];
            if (f[i] > mx) mx = f[i];
            sum += f[i];
            if (i < 8) { out->first[i] = f[i]; out->firstN = static_cast<int>(i) + 1; }
        }
        out->minV = static_cast<double>(mn);
        out->maxV = static_cast<double>(mx);
        out->meanV = sum / static_cast<double>(out->elements);
        out->absMaxV = std::max(fabs(out->minV), fabs(out->maxV));
    } else if (dt == OH_AI_DATATYPE_NUMBERTYPE_INT64) {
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
    SetProp(env, o, "shapeText", MakeString(env, ShapeStr(s.shape.data(), s.shape.size())));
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

    OH_AI_TensorHandleArray ins = OH_AI_ModelGetInputs(me->model);
    if (ins.handle_num == 0) {
        job->ok = false;
        job->msg = "model has no inputs";
        return;
    }
    std::string err;
    for (size_t i = 0; i < ins.handle_num; i++) {
        OH_AI_TensorHandle t = ins.handle_list[i];
        const char *nm = OH_AI_TensorGetName(t);
        std::string name = nm ? nm : "";
        size_t dims = 0;
        const int64_t *shape = OH_AI_TensorGetShape(t, &dims);
        LogI("[native] input[%zu] %s %s %s elem=%lld", i, name.c_str(), DTypeName(OH_AI_TensorGetDataType(t)),
             ShapeStr(shape, dims).c_str(), static_cast<long long>(OH_AI_TensorGetElementNum(t)));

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
        if (!FillTensor(t, *hit, &err)) {
            job->ok = false;
            job->msg = Str("input '%s': %s", name.c_str(), err.c_str());
            return;
        }
    }

    OH_AI_TensorHandleArray outs = OH_AI_ModelGetOutputs(me->model);
    int64_t t0 = NowMs();
    OH_AI_Status st = OH_AI_ModelPredict(me->model, ins, &outs, nullptr, nullptr);
    int64_t t1 = NowMs();
    job->predictMs = t1 - t0;
    if (st != OH_AI_STATUS_SUCCESS) {
        job->ok = false;
        job->msg = Str("OH_AI_ModelPredict failed status=%d", static_cast<int>(st));
        LogE("[native] predict failed status=%d after %lld ms", static_cast<int>(st),
             static_cast<long long>(job->predictMs));
        return;
    }
    outs = OH_AI_ModelGetOutputs(me->model);
    LogI("[native] predict ok in %lld ms, %zu outputs", static_cast<long long>(job->predictMs), outs.handle_num);
    for (size_t i = 0; i < outs.handle_num; i++) {
        OutStat s;
        StatTensor(outs.handle_list[i], job->returnData, &s);
        LogI("[native] output[%zu] %s %s %s min=%.6f max=%.6f mean=%.6f", i, s.name.c_str(), s.dtype.c_str(),
             ShapeStr(s.shape.data(), s.shape.size()).c_str(), s.minV, s.maxV, s.meanV);
        job->outs.push_back(std::move(s));
    }
    job->ok = true;
    job->msg = "ok";
}

static void RunExecute(napi_env env, void *data) {
    RunJob *job = static_cast<RunJob *>(data);
    (void)env;
    // Dedicated pthread for the actual predict: never the JS thread, never the
    // libuv pool thread either, so a stuck kernel cannot starve the app.
    std::thread worker([job]() {
        job->threadPid = TidStr();
        LogI("[native] predict thread=%s model=%d feeds=%zu", job->threadPid.c_str(), job->modelId,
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
    size_t argc = 3;
    napi_value argv[3] = {nullptr, nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc >= 2 && argv[1] != nullptr) {
        napi_valuetype t = napi_undefined;
        napi_typeof(env, argv[1], &t);
        if (t == napi_number) {
            int32_t n = 1;
            napi_get_value_int32(env, argv[1], &n);
            if (n > 0) g_threadNum = n;
        }
    }
    if (argc >= 3 && argv[2] != nullptr) {
        napi_valuetype t = napi_undefined;
        napi_typeof(env, argv[2], &t);
        if (t == napi_number) {
            int32_t m = 0;
            napi_get_value_int32(env, argv[2], &m);
            if (m >= 0 && m <= 3) g_affinityMode = m;
        }
    }
    g_inited = true;
    LogI("[native] init threadNum=%d affinity=%d thread=%s", g_threadNum, g_affinityMode,
         TidStr().c_str());

    napi_value o = nullptr;
    napi_create_object(env, &o);
    SetProp(env, o, "ok", MakeBool(env, true));
    SetProp(env, o, "threadNum", MakeInt(env, g_threadNum));
    SetProp(env, o, "affinityMode", MakeInt(env, g_affinityMode));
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
    SetProp(env, o, "lib", MakeString(env, "libmindspore_lite_ndk.so"));
    return o;
}

// ------------------------------------------------------------------ loadModel()

static void TensorInfoToJs(napi_env env, napi_value arr, uint32_t idx, OH_AI_TensorHandle t) {
    napi_value o = nullptr;
    napi_create_object(env, &o);
    const char *nm = OH_AI_TensorGetName(t);
    SetProp(env, o, "name", MakeString(env, nm ? nm : ""));
    SetProp(env, o, "dtype", MakeString(env, DTypeName(OH_AI_TensorGetDataType(t))));
    SetProp(env, o, "dtypeId", MakeInt(env, static_cast<int64_t>(OH_AI_TensorGetDataType(t))));
    size_t dims = 0;
    const int64_t *shape = OH_AI_TensorGetShape(t, &dims);
    napi_value shapeArr = nullptr;
    napi_create_array_with_length(env, dims, &shapeArr);
    for (size_t i = 0; i < dims; i++) {
        napi_set_element(env, shapeArr, static_cast<uint32_t>(i), MakeInt(env, shape[i]));
    }
    SetProp(env, o, "shape", shapeArr);
    SetProp(env, o, "shapeText", MakeString(env, ShapeStr(shape, dims)));
    SetProp(env, o, "elements", MakeInt(env, OH_AI_TensorGetElementNum(t)));
    SetProp(env, o, "bytes", MakeInt(env, static_cast<int64_t>(OH_AI_TensorGetDataSize(t))));
    napi_set_element(env, arr, idx, o);
}

static napi_value LoadModel(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value argv[1] = {nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);
    if (argc < 1) {
        napi_throw_type_error(env, nullptr, "loadModel(path) requires a path");
        return nullptr;
    }
    std::string path;
    {
        napi_valuetype t = napi_undefined;
        napi_typeof(env, argv[0], &t);
        if (t != napi_string) {
            napi_throw_type_error(env, nullptr, "loadModel(path) requires a string path");
            return nullptr;
        }
        size_t len = 0;
        napi_get_value_string_utf8(env, argv[0], nullptr, 0, &len);
        path.resize(len + 1);
        napi_get_value_string_utf8(env, argv[0], path.data(), len + 1, &len);
        path.resize(len);
    }
    LogI("[native] loadModel %s thread=%s", path.c_str(), TidStr().c_str());

    napi_value o = nullptr;
    napi_create_object(env, &o);

    OH_AI_ContextHandle ctx = OH_AI_ContextCreate();
    OH_AI_DeviceInfoHandle dev = OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);
    if (dev != nullptr) {
        OH_AI_DeviceInfoSetEnableFP16(dev, false);
        OH_AI_ContextAddDeviceInfo(ctx, dev);
    }
    OH_AI_ContextSetThreadNum(ctx, g_threadNum);
    OH_AI_ContextSetEnableParallel(ctx, false);
    if (g_affinityMode > 0) {
        OH_AI_ContextSetThreadAffinityMode(ctx, g_affinityMode);
        LogI("[native] thread affinity mode=%d", g_affinityMode);
    }

    OH_AI_ModelHandle model = OH_AI_ModelCreate();
    int64_t t0 = NowMs();
    OH_AI_Status st = OH_AI_ModelBuildFromFile(model, path.c_str(), OH_AI_MODELTYPE_MINDIR, ctx);
    int64_t loadMs = NowMs() - t0;
    if (st != OH_AI_STATUS_SUCCESS) {
        LogE("[native] ModelBuildFromFile failed status=%d path=%s", static_cast<int>(st), path.c_str());
        OH_AI_ModelDestroy(&model);
        OH_AI_ContextDestroy(&ctx);
        SetProp(env, o, "ok", MakeBool(env, false));
        SetProp(env, o, "msg", MakeString(env, Str("ModelBuildFromFile failed status=%d", static_cast<int>(st))));
        SetProp(env, o, "loadMs", MakeInt(env, loadMs));
        return o;
    }

    auto entry = std::make_shared<ModelEntry>();
    entry->model = model;
    entry->ctx = ctx;
    entry->path = path;
    entry->loadMs = loadMs;
    {
        std::lock_guard<std::mutex> lk(g_registry);
        entry->id = g_nextId++;
        g_models[entry->id] = entry;
    }

    OH_AI_TensorHandleArray ins = OH_AI_ModelGetInputs(model);
    OH_AI_TensorHandleArray outs = OH_AI_ModelGetOutputs(model);
    LogI("[native] loaded id=%d in %lld ms inputs=%zu outputs=%zu", entry->id,
         static_cast<long long>(loadMs), ins.handle_num, outs.handle_num);

    SetProp(env, o, "ok", MakeBool(env, true));
    SetProp(env, o, "modelId", MakeInt(env, entry->id));
    SetProp(env, o, "loadMs", MakeInt(env, loadMs));
    SetProp(env, o, "path", MakeString(env, path));
    napi_value inArr = nullptr;
    napi_create_array_with_length(env, ins.handle_num, &inArr);
    for (size_t i = 0; i < ins.handle_num; i++) {
        TensorInfoToJs(env, inArr, static_cast<uint32_t>(i), ins.handle_list[i]);
    }
    SetProp(env, o, "inputs", inArr);
    napi_value outArr = nullptr;
    napi_create_array_with_length(env, outs.handle_num, &outArr);
    for (size_t i = 0; i < outs.handle_num; i++) {
        TensorInfoToJs(env, outArr, static_cast<uint32_t>(i), outs.handle_list[i]);
    }
    SetProp(env, o, "outputs", outArr);
    return o;
}

// ------------------------------------------------------------------ run()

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
    if (dtype == napi_object) {
        const size_t esz = FeedElemSize(out->dtype);
        if (esz == 0) {
            *err = Str("feed[%zu] bad dtype", idx);
            return false;
        }
        // NOTE: ArkTS reports every TypedArray as napi_uint8_array, so the element
        // count is derived from byteLength + the dtype the caller declared.
        bool isTa = false;
        napi_is_typedarray(env, data, &isTa);
        void *ptr = nullptr;
        size_t byteLen = 0;
        int taType = -1;
        if (isTa) {
            napi_typedarray_type ta = napi_float32_array;
            size_t len = 0;
            napi_value ab = nullptr;
            size_t off = 0;
            if (napi_get_typedarray_info(env, data, &ta, &len, &ptr, &ab, &off) != napi_ok) {
                *err = Str("feed[%zu] typedarray parse failed", idx);
                return false;
            }
            taType = static_cast<int>(ta);
            napi_value blv = nullptr;
            double bl = 0;
            if (napi_get_named_property(env, data, "byteLength", &blv) == napi_ok &&
                napi_get_value_double(env, blv, &bl) == napi_ok) {
                byteLen = static_cast<size_t>(bl);
            } else {
                byteLen = len;
            }
            LogI("[native] feed[%zu] '%s' typedarray type=%d len=%zu byteLength=%zu declared=%s count=%zu", idx,
                 out->name.c_str(), taType, len, byteLen, out->jsDType.c_str(), byteLen / esz);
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
    *err = Str("feed[%zu] '%s' data is not a TypedArray/ArrayBuffer", idx, out->name.c_str());
    return false;
}

static napi_value Run(napi_env env, napi_callback_info info) {
    LogI("[native] run() entered");
    size_t argc = 3;
    napi_value argv[3] = {nullptr, nullptr, nullptr};
    napi_get_cb_info(env, info, &argc, argv, nullptr, nullptr);

    int32_t modelId = 0;
    if (argc < 1 || napi_get_value_int32(env, argv[0], &modelId) != napi_ok) {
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
                napi_value msgv = MakeString(env, err);
                napi_throw_error(env, nullptr, err.c_str());
                (void)msgv;
                delete job;
                return nullptr;
            }
            job->feed.push_back(std::move(d));
        }
    }
    LogI("[native] run(model=%d feeds=%zu returnData=%d) thread=%s", modelId, job->feed.size(),
         static_cast<int>(job->returnData), TidStr().c_str());

    napi_value promise = nullptr;
    napi_create_promise(env, &job->deferred, &promise);
    napi_value name = MakeString(env, "vitsms.run");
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
        OH_AI_ModelDestroy(&e->model);
        OH_AI_ContextDestroy(&e->ctx);
        LogI("[native] destroyed model id=%d", e->id);
    }
    napi_value o = nullptr;
    napi_create_object(env, &o);
    SetProp(env, o, "ok", MakeBool(env, true));
    SetProp(env, o, "destroyed", MakeInt(env, destroyed));
    return o;
}

static napi_value Version(napi_env env, napi_callback_info info) {
    (void)info;
    return MakeString(env, "vitsms/1 napi + mindspore_lite_ndk");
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
    LogI("[native] libvitsms.so module loaded");
    return exports;
}
EXTERN_C_END

static napi_module g_vitsmsModule = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = ModuleInit,
    .nm_modname = "vitsms",
    .nm_priv = nullptr,
    .reserved = {0},
};

extern "C" __attribute__((constructor)) void RegisterVitsMsModule(void) {
    napi_module_register(&g_vitsmsModule);
}
