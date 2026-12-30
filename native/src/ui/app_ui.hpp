#pragma once

#include <SDL_opengl.h>
#include <array>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/frame.hpp"
#include "engine/stream_engine.hpp"

namespace clearview {

class AppUI {
 public:
  explicit AppUI(StreamEngine& engine);
  ~AppUI();

  void init_style();
  void set_initial_source(const std::string& uri);
  void render_frame();

 private:
  void autoload_available_models();
  void update_textures(const ProcessedFrame& pf);
  void paint_brush_at(int cx, int cy, int radius, uint8_t value);
  void render_top_bar(const EngineTelemetry& tele);
  void render_viewport(const EngineTelemetry& tele);
  void render_sidebar(const EngineTelemetry& tele);

  StreamEngine& engine_;
  PipelineConfig cfg_;

  // Text buffers for ImGui inputs
  std::array<char, 1024> uri_buf_{};
  std::array<char, 1024> seg_path_buf_{};
  std::array<char, 1024> inp_path_buf_{};
  std::array<char, 1024> up_path_buf_{};
  std::array<char, 1024> export_path_buf_{};
  std::array<char, 1024> image_export_path_buf_{};
  std::array<char, 1024> mask_export_path_buf_{};

  // Viewport OpenGL textures
  GLuint tex_orig_ = 0;
  GLuint tex_restored_ = 0;
  GLuint tex_mask_ = 0;
  int orig_w_ = 0, orig_h_ = 0;
  int rest_w_ = 0, rest_h_ = 0;
  int mask_w_ = 0, mask_h_ = 0;

  // Viewport state & Interactive Brush Masking
  int view_mode_ = 0;  // 0=Split Wipe, 1=Restored, 2=Original, 3=Side-by-Side
  float split_pos_ = 0.5f;
  bool show_mask_overlay_ = false;
  bool brush_mode_ = false;
  int brush_radius_ = 18;
  bool brush_dirty_ = false;
  MaskFrame manual_mask_;

  // In-app Batch Queue
  std::vector<std::string> batch_queue_;
  int batch_cursor_ = 0;

  ProcessedFrame last_processed_;
  StageTimingsMs last_timings_;
  std::string ui_notice_;
  bool ui_notice_is_error_ = false;
  int detector_idx_ = 0;  // index into the detector list in app_ui.cpp
};

}  // namespace clearview
