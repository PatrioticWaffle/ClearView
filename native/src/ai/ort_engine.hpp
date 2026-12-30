#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/config.hpp"

namespace clearview {

struct TensorF32 {
  std::vector<int64_t> shape;  // [N, C, H, W]
  std::vector<float> data;
};

// Lightweight ONNX Runtime session wrapper.
// Compiles cleanly whether HAVE_ONNXRUNTIME is 1 or 0, handles FP16/FP32 models transparently,
// and auto-selects MIGraphX -> ROCm -> CPU execution providers.
class OrtModelSession {
 public:
  OrtModelSession();
  ~OrtModelSession();

  OrtModelSession(const OrtModelSession&) = delete;
  OrtModelSession& operator=(const OrtModelSession&) = delete;

  bool load(const std::string& onnx_path,
            ExecutionProvider preferred_ep,
            int cpu_threads,
            std::string& out_error);
  void unload();

  bool is_loaded() const;
  const std::string& active_provider() const;
  const std::string& model_path() const;
  bool is_fp16() const;

  // Run inference with 1 or 2 NCHW float32 input tensors, returning the first output tensor as float32.
  bool run(const std::vector<TensorF32>& inputs, TensorF32& output, std::string& out_error);
  // Same, returning every model output in order (e.g. YOLO-seg's predictions and mask prototypes).
  bool run_multi(const std::vector<TensorF32>& inputs, std::vector<TensorF32>& outputs, std::string& out_error);

  // Custom metadata the exporter stored in the model (Ultralytics: "task", "names", "imgsz", ...);
  // empty when the key is absent.
  std::string metadata(const std::string& key) const;

  static bool compiled_with_onnxruntime();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace clearview
