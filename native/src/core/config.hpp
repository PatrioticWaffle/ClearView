#pragma once

#include <string>

namespace clearview {

enum class ExecutionProvider {
  Auto = 0,      // MIGraphX -> ROCm -> CPU
  MIGraphX = 1,
  ROCm = 2,
  CPU = 3,
};

struct PipelineConfig {
  // Model ONNX paths
  std::string segmenter_onnx;
  std::string inpainter_onnx;
  std::string upscaler_onnx;

  // Stage toggles
  bool enable_segmenter = true;
  bool enable_inpainter = true;
  bool enable_upscaler = true;

  // Execution provider & threading
  ExecutionProvider provider = ExecutionProvider::Auto;
  int cpu_threads = 4;

  // Stage 1: Segmentation
  int seg_input_size = 512;
  float mask_threshold = 0.45f;
  int mask_dilate_px = 6;
  int temporal_mask_window = 3;

  // Stage 2: ROI Inpainting
  int roi_size = 384;
  int roi_pad = 64;
  int feather_px = 13;

  // Stage 3: Tiled Upscaling
  int upscale_scale = 4;  // Auto-inferred from loaded ONNX model when available
  int tile_size = 256;
  int tile_overlap = 24;

  // Media / Streaming
  bool use_vaapi_decode = false;  // Optional VAAPI hwaccel decode (Linux)
  bool loop_file = true;

  // Export
  std::string export_path = "clearview_export.mp4";
  std::string export_codec = "h264_vaapi";  // "h264_vaapi", "hevc_vaapi", "libx264"
  int export_quality = 20;                  // QP for VAAPI, CRF for libx264
};

}  // namespace clearview
