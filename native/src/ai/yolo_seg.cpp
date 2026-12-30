#include "ai/yolo_seg.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>

namespace clearview {

namespace {

// Bilinear resize of one float plane with half-pixel centres, like cv2.resize(INTER_LINEAR).
std::vector<float> resize_plane(const std::vector<float>& src, int sw, int sh, int dw, int dh) {
  std::vector<float> dst(static_cast<size_t>(dw) * static_cast<size_t>(dh));
  if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return dst;
  const float sx = static_cast<float>(sw) / static_cast<float>(dw);
  const float sy = static_cast<float>(sh) / static_cast<float>(dh);
  std::vector<int> x0s(dw), x1s(dw);
  std::vector<float> wxs(dw);
  for (int x = 0; x < dw; ++x) {
    float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    float wx = fx - static_cast<float>(x0);
    if (x0 < 0) { x0 = 0; wx = 0.0f; }
    if (x0 >= sw - 1) { x0 = sw - 1; wx = 0.0f; }
    x0s[x] = x0;
    x1s[x] = std::min(x0 + 1, sw - 1);
    wxs[x] = wx;
  }
  for (int y = 0; y < dh; ++y) {
    float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
    int y0 = static_cast<int>(std::floor(fy));
    float wy = fy - static_cast<float>(y0);
    if (y0 < 0) { y0 = 0; wy = 0.0f; }
    if (y0 >= sh - 1) { y0 = sh - 1; wy = 0.0f; }
    const int y1 = std::min(y0 + 1, sh - 1);
    const float* r0 = &src[static_cast<size_t>(y0) * sw];
    const float* r1 = &src[static_cast<size_t>(y1) * sw];
    float* out = &dst[static_cast<size_t>(y) * dw];
    for (int x = 0; x < dw; ++x) {
      const float top = r0[x0s[x]] * (1.0f - wxs[x]) + r0[x1s[x]] * wxs[x];
      const float bot = r1[x0s[x]] * (1.0f - wxs[x]) + r1[x1s[x]] * wxs[x];
      out[x] = top * (1.0f - wy) + bot * wy;
    }
  }
  return dst;
}

float box_iou(const float* a, const float* b) {
  const float ix = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
  const float iy = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
  const float inter = ix * iy;
  const float uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return uni > 0.0f ? inter / uni : 0.0f;
}

}  // namespace

std::map<int, std::string> parse_yolo_names(const std::string& meta) {
  std::map<int, std::string> names;
  size_t i = 0;
  while (i < meta.size()) {
    while (i < meta.size() && !std::isdigit(static_cast<unsigned char>(meta[i]))) ++i;
    if (i >= meta.size()) break;
    int id = 0;
    while (i < meta.size() && std::isdigit(static_cast<unsigned char>(meta[i]))) id = id * 10 + (meta[i++] - '0');
    while (i < meta.size() && meta[i] != '\'' && meta[i] != '"') ++i;
    if (i >= meta.size()) break;
    const char quote = meta[i++];
    const size_t end = meta.find(quote, i);
    if (end == std::string::npos) break;
    names[id] = meta.substr(i, end - i);
    i = end + 1;
  }
  return names;
}

int parse_yolo_imgsz(const std::string& meta, int fallback) {
  for (size_t i = 0; i < meta.size(); ++i) {
    if (std::isdigit(static_cast<unsigned char>(meta[i]))) {
      int v = 0;
      while (i < meta.size() && std::isdigit(static_cast<unsigned char>(meta[i]))) v = v * 10 + (meta[i++] - '0');
      return v > 0 ? v : fallback;
    }
  }
  return fallback;
}

std::vector<int> yolo_censor_class_ids(const std::map<int, std::string>& names) {
  std::vector<int> ids;
  for (const auto& [id, name] : names) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
    // Drop "sfw" classes (Lada's mosaic_sfw_head) but keep "nsfw" ones (mosaic_nsfw).
    bool sfw = false;
    for (size_t pos = lower.find("sfw"); pos != std::string::npos; pos = lower.find("sfw", pos + 1)) {
      if (pos == 0 || lower[pos - 1] != 'n') sfw = true;
    }
    if (!sfw) ids.push_back(id);
  }
  return ids;
}

Letterbox letterbox_rgb(const RgbFrame& frame, int size) {
  Letterbox lb;
  lb.size = size;
  const int w = frame.width, h = frame.height;
  lb.ratio = static_cast<float>(size) / static_cast<float>(std::max(w, h));
  const int nw = static_cast<int>(std::lround(w * lb.ratio));
  const int nh = static_cast<int>(std::lround(h * lb.ratio));
  lb.top = (size - nh) / 2;
  lb.left = (size - nw) / 2;
  const RgbFrame resized = resize_rgb_bilinear(frame, nw, nh);

  lb.tensor.shape = {1, 3, size, size};
  const size_t plane = static_cast<size_t>(size) * static_cast<size_t>(size);
  lb.tensor.data.assign(plane * 3, 114.0f / 255.0f);
  for (int y = 0; y < nh; ++y) {
    for (int x = 0; x < nw; ++x) {
      const uint8_t* px = &resized.data[(static_cast<size_t>(y) * nw + x) * 3];
      const size_t o = static_cast<size_t>(y + lb.top) * size + (x + lb.left);
      for (int c = 0; c < 3; ++c) lb.tensor.data[c * plane + o] = static_cast<float>(px[c]) / 255.0f;
    }
  }
  return lb;
}

std::vector<float> decode_yolo_seg(const TensorF32& pred,
                                   const TensorF32& proto,
                                   int img_w,
                                   int img_h,
                                   const Letterbox& lb,
                                   const std::vector<int>& keep_classes,
                                   float conf,
                                   std::vector<YoloDetection>* detections,
                                   float iou) {
  std::vector<float> prob(static_cast<size_t>(img_w) * static_cast<size_t>(img_h), 0.0f);
  if (detections) detections->clear();
  if (pred.shape.size() != 3 || proto.shape.size() != 4) return prob;

  const int channels = static_cast<int>(pred.shape[1]);
  const int anchors = static_cast<int>(pred.shape[2]);
  const int nm = static_cast<int>(proto.shape[1]);
  const int mh = static_cast<int>(proto.shape[2]);
  const int mw = static_cast<int>(proto.shape[3]);
  const int nc = channels - 4 - nm;
  if (nc <= 0) return prob;
  auto at = [&](int ch, int a) { return pred.data[static_cast<size_t>(ch) * anchors + a]; };

  // Candidates over the confidence threshold, in the classes we keep, with finite outputs.
  struct Cand { int anchor; int cls; float score; float box[4]; };
  std::vector<Cand> cands;
  for (int a = 0; a < anchors; ++a) {
    int best = 0;
    float score = at(4, a);
    for (int c = 1; c < nc; ++c) {
      if (at(4 + c, a) > score) { score = at(4 + c, a); best = c; }
    }
    if (!(score >= conf)) continue;
    if (std::find(keep_classes.begin(), keep_classes.end(), best) == keep_classes.end()) continue;
    bool finite = true;
    for (int ch = 0; ch < channels && finite; ++ch) finite = std::isfinite(at(ch, a));
    if (!finite) continue;
    const float cx = at(0, a), cy = at(1, a), bw = at(2, a), bh = at(3, a);
    cands.push_back({a, best, score, {cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2}});
  }

  // Greedy class-agnostic NMS, highest score first (as cv2.dnn.NMSBoxes).
  std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.score > y.score; });
  std::vector<const Cand*> kept;
  for (const auto& c : cands) {
    bool suppressed = false;
    for (const Cand* k : kept) {
      if (box_iou(c.box, k->box) > iou) { suppressed = true; break; }
    }
    if (!suppressed) kept.push_back(&c);
  }

  const int size = lb.size;
  const int nw = static_cast<int>(std::lround(img_w * lb.ratio));
  const int nh = static_cast<int>(std::lround(img_h * lb.ratio));
  const size_t mplane = static_cast<size_t>(mh) * static_cast<size_t>(mw);
  std::vector<float> m(mplane);
  for (const Cand* k : kept) {
    std::fill(m.begin(), m.end(), 0.0f);
    for (int j = 0; j < nm; ++j) {
      const float coef = at(4 + nc + j, k->anchor);
      const float* p = &proto.data[static_cast<size_t>(j) * mplane];
      for (size_t i = 0; i < mplane; ++i) m[i] += coef * p[i];
    }
    for (auto& v : m) v = 1.0f / (1.0f + std::exp(-std::clamp(std::isfinite(v) ? v : -50.0f, -50.0f, 50.0f)));

    const std::vector<float> full = resize_plane(m, mw, mh, size, size);
    const int bx1 = std::clamp(static_cast<int>(k->box[0]), 0, size);
    const int by1 = std::clamp(static_cast<int>(k->box[1]), 0, size);
    const int bx2 = std::clamp(static_cast<int>(k->box[2]), 0, size);
    const int by2 = std::clamp(static_cast<int>(k->box[3]), 0, size);

    // Crop the letterbox content area, zero outside the box, then map back to the image size.
    std::vector<float> crop(static_cast<size_t>(nw) * static_cast<size_t>(nh), 0.0f);
    for (int y = 0; y < nh; ++y) {
      const int ly = y + lb.top;
      if (ly < by1 || ly >= by2) continue;
      for (int x = 0; x < nw; ++x) {
        const int lx = x + lb.left;
        if (lx >= bx1 && lx < bx2) crop[static_cast<size_t>(y) * nw + x] = full[static_cast<size_t>(ly) * size + lx];
      }
    }
    const std::vector<float> img = resize_plane(crop, nw, nh, img_w, img_h);
    for (size_t i = 0; i < prob.size(); ++i) prob[i] = std::max(prob[i], img[i]);

    if (detections) {
      YoloDetection d;
      d.class_id = k->cls;
      d.score = k->score;
      d.x1 = static_cast<int>(std::lround((k->box[0] - lb.left) / lb.ratio));
      d.y1 = static_cast<int>(std::lround((k->box[1] - lb.top) / lb.ratio));
      d.x2 = static_cast<int>(std::lround((k->box[2] - lb.left) / lb.ratio));
      d.y2 = static_cast<int>(std::lround((k->box[3] - lb.top) / lb.ratio));
      detections->push_back(d);
    }
  }
  return prob;
}

}  // namespace clearview
