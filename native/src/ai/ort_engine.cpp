#include "ai/ort_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <vector>

#include "core/paths.hpp"

#if HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace clearview {

namespace {

#if HAVE_ONNXRUNTIME
uint16_t float32_to_fp16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;

  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

float fp16_to_float32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t out = 0;

  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

Ort::Env& shared_ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "ClearView");
  return env;
}

const char* ep_label(ExecutionProvider ep) {
  switch (ep) {
    case ExecutionProvider::CUDA:
      return "CUDA";
    case ExecutionProvider::TensorRT:
      return "TensorRT";
    case ExecutionProvider::ROCm:
      return "ROCm";
    case ExecutionProvider::MIGraphX:
      return "MIGraphX";
    case ExecutionProvider::CPU:
    default:
      return "CPU";
  }
}

void configure_provider(Ort::SessionOptions& opts, ExecutionProvider ep) {
  if (ep == ExecutionProvider::TensorRT) {
    std::filesystem::create_directories("/tmp/clearview_trt_cache");
    OrtTensorRTProviderOptions trt_opts{};
    trt_opts.device_id = 0;
    trt_opts.trt_fp16_enable = 1;
    trt_opts.trt_max_workspace_size = 1ULL << 30;  // 1 GB workspace (safe on 8 GB RTX 5060)
    trt_opts.trt_engine_cache_enable = 1;
    trt_opts.trt_engine_cache_path = "/tmp/clearview_trt_cache";
    opts.AppendExecutionProvider_TensorRT(trt_opts);

    // Pair TensorRT with CUDA fallback for any non-TRT subgraphs.
    OrtCUDAProviderOptions cuda_opts{};
    cuda_opts.device_id = 0;
    cuda_opts.arena_extend_strategy = 1;  // kSameAsRequested (prevents 8 GB VRAM over-allocation)
    cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    opts.AppendExecutionProvider_CUDA(cuda_opts);
  } else if (ep == ExecutionProvider::CUDA) {
    OrtCUDAProviderOptions cuda_opts{};
    cuda_opts.device_id = 0;
    cuda_opts.arena_extend_strategy = 1;  // kSameAsRequested (8 GB RTX 5060 friendly)
    cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
    opts.AppendExecutionProvider_CUDA(cuda_opts);
  } else if (ep == ExecutionProvider::MIGraphX) {
    OrtMIGraphXProviderOptions mgx_opts{};
    mgx_opts.device_id = 0;
    mgx_opts.migraphx_fp16_enable = 1;
#if ORT_API_VERSION >= 23
    // These fields were added to OrtMIGraphXProviderOptions in ONNX Runtime 1.23.
    mgx_opts.migraphx_mem_limit = SIZE_MAX;
    mgx_opts.migraphx_arena_extend_strategy = 1;
#endif
    opts.AppendExecutionProvider_MIGraphX(mgx_opts);
  } else if (ep == ExecutionProvider::ROCm) {
    OrtROCMProviderOptions rocm_opts{};
    rocm_opts.device_id = 0;
    rocm_opts.arena_extend_strategy = 1;  // kSameAsRequested (16 GB shared DDR5 friendly)
    opts.AppendExecutionProvider_ROCM(rocm_opts);
  }
}
#endif

}  // namespace

struct OrtModelSession::Impl {
  std::string path;
  std::string provider = "None";
  bool fp16 = false;
  bool loaded = false;

#if HAVE_ONNXRUNTIME
  std::unique_ptr<Ort::Session> session;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::vector<ONNXTensorElementDataType> input_types;
  ONNXTensorElementDataType output_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
#endif
};

OrtModelSession::OrtModelSession() : impl_(std::make_unique<Impl>()) {}
OrtModelSession::~OrtModelSession() = default;

bool OrtModelSession::compiled_with_onnxruntime() {
#if HAVE_ONNXRUNTIME
  return true;
#else
  return false;
#endif
}

bool OrtModelSession::is_loaded() const { return impl_->loaded; }
const std::string& OrtModelSession::active_provider() const { return impl_->provider; }
const std::string& OrtModelSession::model_path() const { return impl_->path; }
bool OrtModelSession::is_fp16() const { return impl_->fp16; }

void OrtModelSession::unload() {
#if HAVE_ONNXRUNTIME
  impl_->session.reset();
  impl_->input_names.clear();
  impl_->output_names.clear();
  impl_->input_types.clear();
#endif
  impl_->path.clear();
  impl_->provider = "None";
  impl_->fp16 = false;
  impl_->loaded = false;
}

bool OrtModelSession::load(const std::string& raw_onnx_path,
                           ExecutionProvider preferred_ep,
                           int cpu_threads,
                           std::string& out_error) {
  unload();
  const std::string onnx_path = normalize_media_uri(raw_onnx_path);
  if (onnx_path.empty()) {
    out_error = "Empty ONNX model path.";
    return false;
  }

#if !HAVE_ONNXRUNTIME
  (void)preferred_ep;
  (void)cpu_threads;
  out_error = "Built without ONNX Runtime SDK (run: bash native/scripts/setup_onnxruntime.sh).";
  return false;
#else
  if (!std::filesystem::exists(onnx_path)) {
    out_error = "ONNX file not found: " + onnx_path + " (run scripts/export_onnx.py first)";
    return false;
  }

  std::vector<ExecutionProvider> candidates;
  if (preferred_ep == ExecutionProvider::Auto) {
    const auto avail = Ort::GetAvailableProviders();
    const auto has_ep = [&avail](const char* name) {
      return std::find(avail.begin(), avail.end(), name) != avail.end();
    };
    if (has_ep("CUDAExecutionProvider")) candidates.push_back(ExecutionProvider::CUDA);
    if (has_ep("ROCMExecutionProvider")) candidates.push_back(ExecutionProvider::ROCm);
    if (has_ep("MIGraphXExecutionProvider")) candidates.push_back(ExecutionProvider::MIGraphX);
    candidates.push_back(ExecutionProvider::CPU);
  } else if (preferred_ep == ExecutionProvider::CPU) {
    candidates = {ExecutionProvider::CPU};
  } else {
    // Always include CPU as final fallback so a missing GPU library never bricks model loading.
    candidates = {preferred_ep, ExecutionProvider::CPU};
  }

  std::string last_ep_err;
  for (ExecutionProvider ep : candidates) {
    try {
      Ort::SessionOptions opts;
      opts.SetIntraOpNumThreads(std::max(1, cpu_threads));
      opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
      configure_provider(opts, ep);

      auto sess = std::make_unique<Ort::Session>(shared_ort_env(), onnx_path.c_str(), opts);

      Ort::AllocatorWithDefaultOptions alloc;
      const size_t n_in = sess->GetInputCount();
      const size_t n_out = sess->GetOutputCount();
      if (n_in == 0 || n_out == 0) {
        out_error = "ONNX model has no inputs or outputs: " + onnx_path;
        unload();
        return false;
      }

      impl_->input_names.clear();
      impl_->output_names.clear();
      impl_->input_types.clear();
      for (size_t i = 0; i < n_in; ++i) {
        auto name = sess->GetInputNameAllocated(i, alloc);
        impl_->input_names.emplace_back(name.get());
        auto type_info = sess->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        impl_->input_types.push_back(type_info.GetElementType());
      }
      for (size_t i = 0; i < n_out; ++i) {
        auto name = sess->GetOutputNameAllocated(i, alloc);
        impl_->output_names.emplace_back(name.get());
      }
      impl_->output_type = sess->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
      impl_->fp16 = (!impl_->input_types.empty() &&
                     impl_->input_types[0] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
      impl_->session = std::move(sess);
      impl_->provider = ep_label(ep);
      impl_->path = onnx_path;
      impl_->loaded = true;
      return true;
    } catch (const std::exception& e) {
      last_ep_err = e.what();
    }
  }

  out_error = "Failed to load " + onnx_path + ": " + last_ep_err;
  unload();
  return false;
#endif
}

std::string OrtModelSession::metadata(const std::string& key) const {
#if HAVE_ONNXRUNTIME
  if (!impl_->loaded || !impl_->session) return {};
  try {
    Ort::AllocatorWithDefaultOptions alloc;
    Ort::ModelMetadata meta = impl_->session->GetModelMetadata();
    auto value = meta.LookupCustomMetadataMapAllocated(key.c_str(), alloc);
    return value ? std::string(value.get()) : std::string();
  } catch (const std::exception&) {
    return {};
  }
#else
  (void)key;
  return {};
#endif
}

bool OrtModelSession::run(const std::vector<TensorF32>& inputs,
                          TensorF32& output,
                          std::string& out_error) {
  std::vector<TensorF32> outputs;
  if (!run_multi(inputs, outputs, out_error)) return false;
  output = std::move(outputs.front());
  return true;
}

bool OrtModelSession::run_multi(const std::vector<TensorF32>& inputs,
                                std::vector<TensorF32>& outputs,
                                std::string& out_error) {
#if !HAVE_ONNXRUNTIME
  (void)inputs;
  (void)outputs;
  out_error = "ONNX Runtime not linked.";
  return false;
#else
  if (!impl_->loaded || !impl_->session) {
    out_error = "Model session is not loaded.";
    return false;
  }
  if (inputs.size() != impl_->input_names.size()) {
    out_error = "Input tensor count mismatch.";
    return false;
  }

  try {
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> ort_inputs;
    ort_inputs.reserve(inputs.size());

    std::vector<std::vector<uint16_t>> fp16_buffers(inputs.size());
    std::vector<const char*> in_name_ptrs;
    std::vector<const char*> out_name_ptrs;
    for (const auto& s : impl_->input_names) in_name_ptrs.push_back(s.c_str());
    for (const auto& s : impl_->output_names) out_name_ptrs.push_back(s.c_str());

    for (size_t i = 0; i < inputs.size(); ++i) {
      if (impl_->input_types[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        auto& buf = fp16_buffers[i];
        buf.resize(inputs[i].data.size());
        for (size_t k = 0; k < buf.size(); ++k) {
          buf[k] = float32_to_fp16(inputs[i].data[k]);
        }
        ort_inputs.push_back(Ort::Value::CreateTensor(
            mem_info,
            buf.data(),
            buf.size() * sizeof(uint16_t),
            inputs[i].shape.data(),
            inputs[i].shape.size(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
      } else {
        ort_inputs.push_back(Ort::Value::CreateTensor<float>(
            mem_info,
            const_cast<float*>(inputs[i].data.data()),
            inputs[i].data.size(),
            inputs[i].shape.data(),
            inputs[i].shape.size()));
      }
    }

    auto ort_outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        in_name_ptrs.data(),
        ort_inputs.data(),
        ort_inputs.size(),
        out_name_ptrs.data(),
        out_name_ptrs.size());

    outputs.clear();
    outputs.resize(ort_outputs.size());
    for (size_t o = 0; o < ort_outputs.size(); ++o) {
      auto& out_val = ort_outputs[o];
      TensorF32& output = outputs[o];
      auto out_info = out_val.GetTensorTypeAndShapeInfo();
      output.shape = out_info.GetShape();
      const size_t total = out_info.GetElementCount();
      output.data.resize(total);

      if (out_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* raw = out_val.GetTensorData<uint16_t>();
        for (size_t k = 0; k < total; ++k) {
          output.data[k] = fp16_to_float32(raw[k]);
        }
      } else {
        const auto* raw = out_val.GetTensorData<float>();
        std::memcpy(output.data.data(), raw, total * sizeof(float));
      }
    }
    return true;
  } catch (const std::exception& e) {
    out_error = std::string("ONNX inference failed (") + impl_->provider + "): " + e.what();
    return false;
  }
#endif
}

}  // namespace clearview
