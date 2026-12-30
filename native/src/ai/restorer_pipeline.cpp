#include "ai/restorer_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace clearview {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint8_t clamp_u8(float v) {
  if (v <= 0.0f) return 0;
  if (v >= 255.0f) return 255;
  return static_cast<uint8_t>(v + 0.5f);
}

// Fast bilinear resize for interleaved RGB24.
RgbFrame resize_rgb_bilinear(const RgbFrame& src, int dst_w, int dst_h) {
  if (src.width == dst_w && src.height == dst_h) return src;
  RgbFrame dst;
  dst.width = dst_w;
  dst.height = dst_h;
  dst.pts_ms = src.pts_ms;
  dst.frame_index = src.frame_index;
  dst.data.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3);

  const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);

  for (int y = 0; y < dst_h; ++y) {
    float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
    int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src.height - 1);
    int y1 = std::min(y0 + 1, src.height - 1);
    float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

    for (int x = 0; x < dst_w; ++x) {
      float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
      int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src.width - 1);
      int x1 = std::min(x0 + 1, src.width - 1);
      float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);

      const uint8_t* p00 = &src.data[(static_cast<size_t>(y0) * src.width + x0) * 3];
      const uint8_t* p10 = &src.data[(static_cast<size_t>(y0) * src.width + x1) * 3];
      const uint8_t* p01 = &src.data[(static_cast<size_t>(y1) * src.width + x0) * 3];
      const uint8_t* p11 = &src.data[(static_cast<size_t>(y1) * src.width + x1) * 3];
      uint8_t* out = &dst.data[(static_cast<size_t>(y) * dst_w + x) * 3];

      for (int c = 0; c < 3; ++c) {
        float top = p00[c] * (1.0f - wx) + p10[c] * wx;
        float bot = p01[c] * (1.0f - wx) + p11[c] * wx;
        out[c] = clamp_u8(top * (1.0f - wy) + bot * wy);
      }
    }
  }
  return dst;
}

MaskFrame resize_mask_nearest(const MaskFrame& src, int dst_w, int dst_h) {
  if (src.width == dst_w && src.height == dst_h) return src;
  MaskFrame dst;
  dst.width = dst_w;
  dst.height = dst_h;
  dst.data.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h));
  for (int y = 0; y < dst_h; ++y) {
    int sy = std::min(src.height - 1, (y * src.height) / dst_h);
    for (int x = 0; x < dst_w; ++x) {
      int sx = std::min(src.width - 1, (x * src.width) / dst_w);
      dst.data[static_cast<size_t>(y) * dst_w + x] = src.data[static_cast<size_t>(sy) * src.width + sx];
    }
  }
  return dst;
}

// Separable box dilation for uint8 binary mask.
MaskFrame dilate_mask(const MaskFrame& src, int radius) {
  if (radius <= 0 || src.empty()) return src;
  MaskFrame tmp = src;
  MaskFrame out = src;
  const int w = src.width, h = src.height;

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      uint8_t m = 0;
      for (int dx = -radius; dx <= radius; ++dx) {
        int nx = std::clamp(x + dx, 0, w - 1);
        m = std::max(m, src.data[static_cast<size_t>(y) * w + nx]);
        if (m == 255) break;
      }
      tmp.data[static_cast<size_t>(y) * w + x] = m;
    }
  }
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      uint8_t m = 0;
      for (int dy = -radius; dy <= radius; ++dy) {
        int ny = std::clamp(y + dy, 0, h - 1);
        m = std::max(m, tmp.data[static_cast<size_t>(ny) * w + x]);
        if (m == 255) break;
      }
      out.data[static_cast<size_t>(y) * w + x] = m;
    }
  }
  return out;
}

// Separable box blur for smooth alpha feathering in [0, 1].
std::vector<float> blur_alpha(const std::vector<float>& src, int w, int h, int radius) {
  if (radius <= 0) return src;
  std::vector<float> tmp(src.size(), 0.0f);
  std::vector<float> out(src.size(), 0.0f);
  const float inv = 1.0f / static_cast<float>(2 * radius + 1);

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float sum = 0.0f;
      for (int dx = -radius; dx <= radius; ++dx) {
        sum += src[static_cast<size_t>(y) * w + std::clamp(x + dx, 0, w - 1)];
      }
      tmp[static_cast<size_t>(y) * w + x] = sum * inv;
    }
  }
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float sum = 0.0f;
      for (int dy = -radius; dy <= radius; ++dy) {
        sum += tmp[static_cast<size_t>(std::clamp(y + dy, 0, h - 1)) * w + x];
      }
      out[static_cast<size_t>(y) * w + x] = sum * inv;
    }
  }
  return out;
}

TensorF32 rgb_to_nchw(const RgbFrame& f) {
  TensorF32 t;
  t.shape = {1, 3, f.height, f.width};
  const size_t plane = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
  t.data.resize(plane * 3);
  for (size_t i = 0; i < plane; ++i) {
    t.data[i] = static_cast<float>(f.data[i * 3 + 0]) / 255.0f;
    t.data[plane + i] = static_cast<float>(f.data[i * 3 + 1]) / 255.0f;
    t.data[plane * 2 + i] = static_cast<float>(f.data[i * 3 + 2]) / 255.0f;
  }
  return t;
}

RgbFrame nchw_to_rgb(const TensorF32& t, int64_t pts_ms, uint64_t frame_index) {
  RgbFrame f;
  if (t.shape.size() != 4) return f;
  f.height = static_cast<int>(t.shape[2]);
  f.width = static_cast<int>(t.shape[3]);
  f.pts_ms = pts_ms;
  f.frame_index = frame_index;
  const size_t plane = static_cast<size_t>(f.width) * static_cast<size_t>(f.height);
  f.data.resize(plane * 3);
  for (size_t i = 0; i < plane; ++i) {
    f.data[i * 3 + 0] = clamp_u8(t.data[i] * 255.0f);
    f.data[i * 3 + 1] = clamp_u8(t.data[plane + i] * 255.0f);
    f.data[i * 3 + 2] = clamp_u8(t.data[plane * 2 + i] * 255.0f);
  }
  return f;
}

std::vector<std::pair<int, int>> tile_coords(int length, int tile_size, int overlap) {
  if (length <= tile_size) return {{0, length}};
  std::vector<std::pair<int, int>> coords;
  int step = std::max(1, tile_size - overlap);
  int pos = 0;
  while (pos < length) {
    int end = std::min(pos + tile_size, length);
    int start = std::max(0, end - tile_size);
    coords.emplace_back(start, end);
    if (end == length) break;
    pos += step;
  }
  return coords;
}

}  // namespace

bool RestorerPipeline::load_segmenter(const std::string& path, ExecutionProvider ep, int threads, std::string& err) {
  std::lock_guard<std::mutex> lock(mu_);
  mask_history_.clear();
  bool ok = seg_session_.load(path, ep, threads, err);
  if (!ok) last_error_ = err;
  return ok;
}

bool RestorerPipeline::load_inpainter(const std::string& path, ExecutionProvider ep, int threads, std::string& err) {
  std::lock_guard<std::mutex> lock(mu_);
  bool ok = inp_session_.load(path, ep, threads, err);
  if (!ok) last_error_ = err;
  return ok;
}

bool RestorerPipeline::load_upscaler(const std::string& path, ExecutionProvider ep, int threads, std::string& err) {
  std::lock_guard<std::mutex> lock(mu_);
  bool ok = up_session_.load(path, ep, threads, err);
  if (!ok) last_error_ = err;
  return ok;
}

void RestorerPipeline::unload_all() {
  std::lock_guard<std::mutex> lock(mu_);
  seg_session_.unload();
  inp_session_.unload();
  up_session_.unload();
  mask_history_.clear();
}

void RestorerPipeline::reset_temporal_history() {
  std::lock_guard<std::mutex> lock(mu_);
  mask_history_.clear();
}

ModelStatus RestorerPipeline::status() const {
  std::lock_guard<std::mutex> lock(mu_);
  ModelStatus st;
  st.seg_loaded = seg_session_.is_loaded();
  st.inp_loaded = inp_session_.is_loaded();
  st.up_loaded = up_session_.is_loaded();
  st.seg_ep = seg_session_.active_provider();
  st.inp_ep = inp_session_.active_provider();
  st.up_ep = up_session_.active_provider();
  st.last_error = last_error_;
  return st;
}

MaskFrame RestorerPipeline::run_segmenter(const RgbFrame& frame, const PipelineConfig& cfg) {
  MaskFrame mask;
  mask.width = frame.width;
  mask.height = frame.height;
  mask.data.assign(static_cast<size_t>(frame.width) * static_cast<size_t>(frame.height), 0);

  if (!cfg.enable_segmenter || !seg_session_.is_loaded()) {
    return mask;
  }

  const int max_dim = std::max(frame.width, frame.height);
  const float scale = std::min(1.0f, static_cast<float>(cfg.seg_input_size) / static_cast<float>(max_dim));
  const int nw = std::max(16, (static_cast<int>(frame.width * scale) / 16) * 16);
  const int nh = std::max(16, (static_cast<int>(frame.height * scale) / 16) * 16);

  RgbFrame resized = resize_rgb_bilinear(frame, nw, nh);
  TensorF32 out;
  std::string err;
  if (!seg_session_.run({rgb_to_nchw(resized)}, out, err)) {
    last_error_ = err;
    return mask;
  }

  MaskFrame small_mask;
  small_mask.width = nw;
  small_mask.height = nh;
  small_mask.data.resize(static_cast<size_t>(nw) * static_cast<size_t>(nh));
  for (size_t i = 0; i < small_mask.data.size() && i < out.data.size(); ++i) {
    small_mask.data[i] = (out.data[i] >= cfg.mask_threshold) ? 255 : 0;
  }

  mask = resize_mask_nearest(small_mask, frame.width, frame.height);
  if (cfg.mask_dilate_px > 0) {
    mask = dilate_mask(mask, cfg.mask_dilate_px);
  }

  // Sliding temporal mask union to suppress frame-to-frame flicker on video.
  const int win = std::max(1, cfg.temporal_mask_window);
  if (win > 1) {
    if (!mask_history_.empty() &&
        (mask_history_.back().width != mask.width || mask_history_.back().height != mask.height)) {
      mask_history_.clear();
    }
    mask_history_.push_back(mask);
    while (static_cast<int>(mask_history_.size()) > win) {
      mask_history_.pop_front();
    }
    MaskFrame merged = mask;
    for (const auto& prev : mask_history_) {
      for (size_t i = 0; i < merged.data.size(); ++i) {
        merged.data[i] = std::max(merged.data[i], prev.data[i]);
      }
    }
    return merged;
  }
  return mask;
}

RgbFrame RestorerPipeline::run_inpainter_roi(const RgbFrame& frame, const MaskFrame& mask, const PipelineConfig& cfg) {
  if (!cfg.enable_inpainter || !inp_session_.is_loaded() || mask.empty()) {
    return frame;
  }

  // Find bounding box of active mask pixels.
  int min_x = frame.width, min_y = frame.height, max_x = -1, max_y = -1;
  for (int y = 0; y < frame.height; ++y) {
    for (int x = 0; x < frame.width; ++x) {
      if (mask.data[static_cast<size_t>(y) * frame.width + x] > 127) {
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
        max_x = std::max(max_x, x);
        max_y = std::max(max_y, y);
      }
    }
  }
  if (max_x < min_x) return frame;

  const int rw = max_x - min_x + 1;
  const int rh = max_y - min_y + 1;
  const int side = std::max(rw, rh) + 2 * cfg.roi_pad;
  const int cx = min_x + rw / 2;
  const int cy = min_y + rh / 2;

  int x1 = std::max(0, cx - side / 2);
  int y1 = std::max(0, cy - side / 2);
  int x2 = std::min(frame.width, x1 + side);
  int y2 = std::min(frame.height, y1 + side);
  x1 = std::max(0, x2 - side);
  y1 = std::max(0, y2 - side);

  const int bw = x2 - x1;
  const int bh = y2 - y1;

  RgbFrame patch;
  patch.width = bw;
  patch.height = bh;
  patch.data.resize(static_cast<size_t>(bw) * static_cast<size_t>(bh) * 3);
  MaskFrame patch_mask;
  patch_mask.width = bw;
  patch_mask.height = bh;
  patch_mask.data.resize(static_cast<size_t>(bw) * static_cast<size_t>(bh));

  for (int y = 0; y < bh; ++y) {
    std::memcpy(&patch.data[static_cast<size_t>(y) * bw * 3],
                &frame.data[(static_cast<size_t>(y1 + y) * frame.width + x1) * 3],
                static_cast<size_t>(bw) * 3);
    std::memcpy(&patch_mask.data[static_cast<size_t>(y) * bw],
                &mask.data[static_cast<size_t>(y1 + y) * frame.width + x1],
                static_cast<size_t>(bw));
  }

  const int sz = std::max(64, (cfg.roi_size / 16) * 16);
  RgbFrame roi_rgb = resize_rgb_bilinear(patch, sz, sz);
  MaskFrame roi_mask = resize_mask_nearest(patch_mask, sz, sz);

  TensorF32 mask_tensor;
  mask_tensor.shape = {1, 1, sz, sz};
  mask_tensor.data.resize(static_cast<size_t>(sz) * static_cast<size_t>(sz));
  for (size_t i = 0; i < mask_tensor.data.size(); ++i) {
    mask_tensor.data[i] = roi_mask.data[i] > 127 ? 1.0f : 0.0f;
  }

  TensorF32 out_tensor;
  std::string err;
  if (!inp_session_.run({rgb_to_nchw(roi_rgb), mask_tensor}, out_tensor, err)) {
    last_error_ = err;
    return frame;
  }

  RgbFrame restored_roi = resize_rgb_bilinear(nchw_to_rgb(out_tensor, frame.pts_ms, frame.frame_index), bw, bh);

  // Feathered alpha blend back into full frame.
  std::vector<float> alpha(static_cast<size_t>(bw) * static_cast<size_t>(bh));
  for (size_t i = 0; i < alpha.size(); ++i) {
    alpha[i] = static_cast<float>(patch_mask.data[i]) / 255.0f;
  }
  if (cfg.feather_px > 0) {
    alpha = blur_alpha(alpha, bw, bh, cfg.feather_px / 2);
  }

  RgbFrame out = frame;
  for (int y = 0; y < bh; ++y) {
    for (int x = 0; x < bw; ++x) {
      float a = std::clamp(alpha[static_cast<size_t>(y) * bw + x], 0.0f, 1.0f);
      size_t src_idx = (static_cast<size_t>(y) * bw + x) * 3;
      size_t dst_idx = (static_cast<size_t>(y1 + y) * frame.width + (x1 + x)) * 3;
      for (int c = 0; c < 3; ++c) {
        float v = restored_roi.data[src_idx + c] * a + frame.data[dst_idx + c] * (1.0f - a);
        out.data[dst_idx + c] = clamp_u8(v);
      }
    }
  }
  return out;
}

RgbFrame RestorerPipeline::run_upscaler_tiled(const RgbFrame& frame, const PipelineConfig& cfg) {
  if (!cfg.enable_upscaler || !up_session_.is_loaded()) {
    return frame;
  }

  const auto ys = tile_coords(frame.height, std::max(64, cfg.tile_size), std::max(0, cfg.tile_overlap));
  const auto xs = tile_coords(frame.width, std::max(64, cfg.tile_size), std::max(0, cfg.tile_overlap));

  int scale = 0;
  std::vector<float> acc;
  std::vector<float> w_acc;
  int out_w = 0, out_h = 0;

  for (auto [y1, y2] : ys) {
    for (auto [x1, x2] : xs) {
      const int tw = x2 - x1;
      const int th = y2 - y1;
      RgbFrame tile;
      tile.width = tw;
      tile.height = th;
      tile.data.resize(static_cast<size_t>(tw) * static_cast<size_t>(th) * 3);
      for (int y = 0; y < th; ++y) {
        std::memcpy(&tile.data[static_cast<size_t>(y) * tw * 3],
                    &frame.data[(static_cast<size_t>(y1 + y) * frame.width + x1) * 3],
                    static_cast<size_t>(tw) * 3);
      }

      TensorF32 sr_tensor;
      std::string err;
      if (!up_session_.run({rgb_to_nchw(tile)}, sr_tensor, err)) {
        last_error_ = err;
        return frame;
      }

      const int sr_h = static_cast<int>(sr_tensor.shape[2]);
      const int sr_w = static_cast<int>(sr_tensor.shape[3]);
      if (scale == 0) {
        scale = std::max(1, sr_w / std::max(1, tw));
        out_w = frame.width * scale;
        out_h = frame.height * scale;
        acc.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3, 0.0f);
        w_acc.assign(static_cast<size_t>(out_w) * static_cast<size_t>(out_h), 0.0f);
      }

      const int ramp = std::max(1, cfg.tile_overlap * scale);
      const size_t plane = static_cast<size_t>(sr_w) * static_cast<size_t>(sr_h);

      for (int y = 0; y < sr_h; ++y) {
        float wy = 1.0f;
        if (y1 > 0 && y < ramp) wy = std::min(wy, static_cast<float>(y + 1) / static_cast<float>(ramp));
        if (y2 < frame.height && y >= sr_h - ramp)
          wy = std::min(wy, static_cast<float>(sr_h - y) / static_cast<float>(ramp));

        const int oy = y1 * scale + y;
        if (oy >= out_h) continue;

        for (int x = 0; x < sr_w; ++x) {
          float wx = 1.0f;
          if (x1 > 0 && x < ramp) wx = std::min(wx, static_cast<float>(x + 1) / static_cast<float>(ramp));
          if (x2 < frame.width && x >= sr_w - ramp)
            wx = std::min(wx, static_cast<float>(sr_w - x) / static_cast<float>(ramp));

          const int ox = x1 * scale + x;
          if (ox >= out_w) continue;

          const float wt = std::max(0.05f, wx * wy);
          const size_t ti = static_cast<size_t>(y) * sr_w + x;
          const size_t oi = static_cast<size_t>(oy) * out_w + ox;

          acc[oi * 3 + 0] += std::clamp(sr_tensor.data[ti], 0.0f, 1.0f) * 255.0f * wt;
          acc[oi * 3 + 1] += std::clamp(sr_tensor.data[plane + ti], 0.0f, 1.0f) * 255.0f * wt;
          acc[oi * 3 + 2] += std::clamp(sr_tensor.data[plane * 2 + ti], 0.0f, 1.0f) * 255.0f * wt;
          w_acc[oi] += wt;
        }
      }
    }
  }

  if (scale == 0) return frame;
  RgbFrame out;
  out.width = out_w;
  out.height = out_h;
  out.pts_ms = frame.pts_ms;
  out.frame_index = frame.frame_index;
  out.data.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3);
  const size_t total = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
  for (size_t i = 0; i < total; ++i) {
    float inv = 1.0f / std::max(w_acc[i], 1e-6f);
    out.data[i * 3 + 0] = clamp_u8(acc[i * 3 + 0] * inv);
    out.data[i * 3 + 1] = clamp_u8(acc[i * 3 + 1] * inv);
    out.data[i * 3 + 2] = clamp_u8(acc[i * 3 + 2] * inv);
  }
  return out;
}

ProcessedFrame RestorerPipeline::process_frame(const RgbFrame& input, const PipelineConfig& cfg) {
  std::lock_guard<std::mutex> lock(mu_);
  ProcessedFrame result;
  result.original = input;

  auto t_all = Clock::now();

  auto t1 = Clock::now();
  result.mask = run_segmenter(input, cfg);
  result.timings.segment_ms = elapsed_ms(t1);

  auto t2 = Clock::now();
  RgbFrame inpainted = run_inpainter_roi(input, result.mask, cfg);
  result.timings.inpaint_ms = elapsed_ms(t2);

  auto t3 = Clock::now();
  result.restored = run_upscaler_tiled(inpainted, cfg);
  result.timings.upscale_ms = elapsed_ms(t3);

  result.timings.total_ms = elapsed_ms(t_all);
  return result;
}

}  // namespace clearview
