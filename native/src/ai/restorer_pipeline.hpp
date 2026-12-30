#pragma once

#include <deque>
#include <mutex>
#include <string>

#include "ai/ort_engine.hpp"
#include "core/config.hpp"
#include "core/frame.hpp"

namespace clearview {

struct ModelStatus {
  bool seg_loaded = false;
  bool inp_loaded = false;
  bool up_loaded = false;
  std::string seg_ep = "None";
  std::string inp_ep = "None";
  std::string up_ep = "None";
  std::string last_error;
};

class RestorerPipeline {
 public:
  RestorerPipeline() = default;

  bool load_segmenter(const std::string& path, ExecutionProvider ep, int threads, std::string& err);
  bool load_inpainter(const std::string& path, ExecutionProvider ep, int threads, std::string& err);
  bool load_upscaler(const std::string& path, ExecutionProvider ep, int threads, std::string& err);

  void unload_all();
  void reset_temporal_history();

  ModelStatus status() const;

  // Execute enabled stages on one RGB24 frame.
  ProcessedFrame process_frame(const RgbFrame& input, const PipelineConfig& cfg);

 private:
  MaskFrame run_segmenter(const RgbFrame& frame, const PipelineConfig& cfg);
  RgbFrame run_inpainter_roi(const RgbFrame& frame, const MaskFrame& mask, const PipelineConfig& cfg);
  RgbFrame run_upscaler_tiled(const RgbFrame& frame, const PipelineConfig& cfg);

  mutable std::mutex mu_;
  OrtModelSession seg_session_;
  OrtModelSession inp_session_;
  OrtModelSession up_session_;
  std::string last_error_;

  std::deque<MaskFrame> mask_history_;
};

}  // namespace clearview
