#pragma once

// Pretrained censor detectors: Ultralytics YOLOv8/11 segmentation models exported to ONNX
// (kitsumed 2D censor bars + pixelation, Lada live-action mosaics). Mirrors
// src/media_restorer/models/yolo_detector.py so the desktop app and the Python pipeline agree.

#include <map>
#include <string>
#include <vector>

#include "ai/ort_engine.hpp"
#include "core/frame.hpp"

namespace clearview {

// Defined in restorer_pipeline.cpp (OpenCV INTER_LINEAR-style, half-pixel centres).
RgbFrame resize_rgb_bilinear(const RgbFrame& src, int dst_w, int dst_h);

struct YoloDetection {
  int class_id = 0;
  float score = 0.0f;
  int x1 = 0, y1 = 0, x2 = 0, y2 = 0;  // image pixels
};

struct Letterbox {
  TensorF32 tensor;  // [1, 3, size, size], RGB in [0, 1]
  float ratio = 1.0f;
  int top = 0;
  int left = 0;
  int size = 640;
};

// Parse Ultralytics' "names" metadata, e.g. "{0: 'Censor Bar', 1: 'Pixelation'}".
std::map<int, std::string> parse_yolo_names(const std::string& meta);
// First integer of the "imgsz" metadata ("[640, 640]"), or fallback.
int parse_yolo_imgsz(const std::string& meta, int fallback = 640);

// Class ids worth masking: every class except "sfw" ones such as Lada's mosaic_sfw_head (mosaics over
// faces aren't censorship to undo); "nsfw" classes are kept.
std::vector<int> yolo_censor_class_ids(const std::map<int, std::string>& names);

Letterbox letterbox_rgb(const RgbFrame& frame, int size);

// Turn the two YOLO-seg outputs into a [0, 1] probability map of img_w x img_h (row-major) plus
// detections. Each instance mask is clipped to its box; overlapping instances take the max.
std::vector<float> decode_yolo_seg(const TensorF32& pred,
                                   const TensorF32& proto,
                                   int img_w,
                                   int img_h,
                                   const Letterbox& lb,
                                   const std::vector<int>& keep_classes,
                                   float conf,
                                   std::vector<YoloDetection>* detections = nullptr,
                                   float iou = 0.5f);

}  // namespace clearview
