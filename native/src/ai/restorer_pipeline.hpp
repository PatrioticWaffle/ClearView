#pragma once

#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "ai/ort_engine.hpp"
#include "core/config.hpp"
#include "core/frame.hpp"

namespace clearview {

struct ModelStatus {
  bool seg_loaded = false;
  bool inp_loaded = false;
  bool up_loaded = false;
  std::string seg_ep = "None";
  std::string seg_kind = "None";  // "ClearView" or "YOLO (<classes>)"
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

  // Manual viewport brush mask (merged with automatic segmenter mask).
  void set_manual_mask(const MaskFrame& mask);
  void clear_manual_mask();

  ModelStatus status() const;

  // Execute pre-process, scene-cut check, AI stages, temporal lock, and color/grain post-process.
  ProcessedFrame process_frame(const RgbFrame& input, const PipelineConfig& cfg);

 private:
  bool detect_scene_cut(const RgbFrame& frame, float threshold);
  MaskFrame run_segmenter(const RgbFrame& frame, const PipelineConfig& cfg);
  void smooth_mask_temporally(MaskFrame& mask, int window);
  RgbFrame run_inpainter_roi(const RgbFrame& frame, const MaskFrame& mask, const PipelineConfig& cfg);
  RgbFrame run_upscaler_tiled(const RgbFrame& frame, const PipelineConfig& cfg);
  RgbFrame apply_temporal_lock(const RgbFrame& orig, const RgbFrame& restored, float blend);

  mutable std::mutex mu_;
  OrtModelSession seg_session_;
  bool seg_is_yolo_ = false;
  std::vector<int> yolo_keep_classes_;
  int yolo_size_ = 640;
  std::string seg_kind_ = "None";
  OrtModelSession inp_session_;
  OrtModelSession up_session_;
  std::string last_error_;

  MaskFrame manual_mask_;
  std::deque<MaskFrame> mask_history_;
  RgbFrame prev_scene_thumb_;
  RgbFrame prev_restored_;
};

}  // namespace clearview
