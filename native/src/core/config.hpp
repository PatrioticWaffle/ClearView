#pragma once

#include <string>

namespace clearview {

enum class ExecutionProvider {
  Auto = 0,      // CUDA -> ROCm -> MIGraphX -> CPU
  CUDA = 1,      // NVIDIA RTX (Blackwell / Ada / Ampere)
  TensorRT = 2,  // NVIDIA TensorRT FP16 engine cache + CUDA fallback
  ROCm = 3,      // AMD ROCm / HIP
  MIGraphX = 4,  // AMD MIGraphX FP16
  CPU = 5,
};

enum class ColorFixMode {
  None = 0,
  Wavelet = 1,
  Reinhard = 2,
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

  // Stage 0: Pre-processing
  bool deinterlace = false;
  float deartifact_strength = 0.0f;

  // Stage 1: Segmentation & Scene Cut Detection
  int seg_input_size = 512;
  float mask_threshold = 0.45f;
  int mask_dilate_px = 6;
  int temporal_mask_window = 3;
  float detector_conf = 0.35f;  // pretrained YOLO detectors: minimum box confidence
  float scene_cut_threshold = 28.0f;

  // Stage 2: ROI Inpainting
  int roi_size = 384;
  int roi_pad = 64;
  int feather_px = 13;

  // Stage 3: Tiled Upscaling
  int upscale_scale = 4;
  int tile_size = 256;
  int tile_overlap = 24;

  // Stage 4: Temporal Lock & Post-Processing
  float temporal_lock_blend = 0.0f;
  ColorFixMode color_fix = ColorFixMode::Wavelet;
  float grain_strength = 0.0f;

  // Media / Streaming
  bool use_hw_decode = false;  // Auto-tries CUDA NVDEC (NVIDIA) then VAAPI (AMD/Intel)
  bool loop_file = true;

  // Export
  std::string export_path = "clearview_export.mp4";
  std::string export_codec = "auto";  // "auto" -> h264_nvenc -> h264_vaapi -> libx264
  int export_quality = 20;
};

}  // namespace clearview
