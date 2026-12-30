#include "ai/ort_engine.hpp"

#include <cmath>
#include <cstring>
#include <unordered_map>

#if HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace clearview {

namespace {

#if HAVE_ONNXRUNTIME
// IEEE-754 float32 <-> float16 conversion for FP16 ONNX models.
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
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ClearView");
  return env;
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

bool OrtModelSession::load(const std::string& onnx_path,
                           ExecutionProvider preferred_ep,
                           int cpu_threads,
                           std::string& out_error) {
  unload();
  if (onnx_path.empty()) {
    out_error = "Empty ONNX model path.";
    return false;
  }

#if !HAVE_ONNXRUNTIME
  (void)preferred_ep;
  (void)cpu_threads;
  out_error = "Built without ONNX Runtime SDK (re-run CMake with -DONNXRUNTIME_ROOT=...).";
  return false;
#else
  try {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, cpu_threads));
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    auto try_ep = [&](const std::string& ep_name) -> bool {
      try {
        std::unordered_map<std::string, std::string> ep_opts;
        opts.AppendExecutionProvider(ep_name, ep_opts);
        impl_->provider = ep_name;
        return true;
      } catch (const Ort::Exception&) {
        return false;
      }
    };

    impl_->provider = "CPU";
    if (preferred_ep == ExecutionProvider::Auto) {
      if (!try_ep("MIGraphX")) {
        try_ep("ROCM");
      }
    } else if (preferred_ep == ExecutionProvider::MIGraphX) {
      try_ep("MIGraphX");
    } else if (preferred_ep == ExecutionProvider::ROCm) {
      try_ep("ROCM");
    }

    impl_->session = std::make_unique<Ort::Session>(shared_ort_env(), onnx_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_in = impl_->session->GetInputCount();
    const size_t n_out = impl_->session->GetOutputCount();
    if (n_in == 0 || n_out == 0) {
      out_error = "ONNX model has no inputs or outputs.";
      unload();
      return false;
    }

    for (size_t i = 0; i < n_in; ++i) {
      auto name = impl_->session->GetInputNameAllocated(i, alloc);
      impl_->input_names.emplace_back(name.get());
      auto type_info = impl_->session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
      impl_->input_types.push_back(type_info.GetElementType());
    }
    for (size_t i = 0; i < n_out; ++i) {
      auto name = impl_->session->GetOutputNameAllocated(i, alloc);
      impl_->output_names.emplace_back(name.get());
    }
    impl_->output_type = impl_->session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
    impl_->fp16 = (!impl_->input_types.empty() &&
                   impl_->input_types[0] == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    impl_->path = onnx_path;
    impl_->loaded = true;
    return true;
  } catch (const std::exception& e) {
    out_error = std::string("Failed to load ONNX model: ") + e.what();
    unload();
    return false;
  }
#endif
}

bool OrtModelSession::run(const std::vector<TensorF32>& inputs,
                          TensorF32& output,
                          std::string& out_error) {
#if !HAVE_ONNXRUNTIME
  (void)inputs;
  (void)output;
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

    // Keep temporary FP16 buffers alive for the duration of Run().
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

    auto& out_val = ort_outputs[0];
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
    return true;
  } catch (const std::exception& e) {
    out_error = std::string("ONNX inference failed: ") + e.what();
    return false;
  }
#endif
}

}  // namespace clearview
