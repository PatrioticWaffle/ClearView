#include "ui/app_ui.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "imgui.h"
#include "media/image_writer.hpp"

namespace clearview {

namespace {

void copy_to_buf(const std::string& src, char* dst, size_t cap) {
  if (cap == 0) return;
  std::snprintf(dst, cap, "%s", src.c_str());
}

void upload_rgb_texture(GLuint& tex, int& cur_w, int& cur_h, const RgbFrame& frame) {
  if (frame.empty()) return;
  if (tex == 0) {
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  } else {
    glBindTexture(GL_TEXTURE_2D, tex);
  }

  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  if (cur_w != frame.width || cur_h != frame.height) {
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, frame.width, frame.height, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, frame.data.data());
    cur_w = frame.width;
    cur_h = frame.height;
  } else {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, frame.width, frame.height,
                    GL_RGB, GL_UNSIGNED_BYTE, frame.data.data());
  }
}

void upload_mask_overlay_texture(GLuint& tex, int& cur_w, int& cur_h, const MaskFrame& mask) {
  if (mask.empty()) return;
  std::vector<uint8_t> rgba(static_cast<size_t>(mask.width) * static_cast<size_t>(mask.height) * 4, 0);
  for (size_t i = 0; i < mask.data.size(); ++i) {
    if (mask.data[i] > 127) {
      rgba[i * 4 + 0] = 255;
      rgba[i * 4 + 1] = 60;
      rgba[i * 4 + 2] = 90;
      rgba[i * 4 + 3] = 120;
    }
  }

  if (tex == 0) {
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  } else {
    glBindTexture(GL_TEXTURE_2D, tex);
  }

  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  if (cur_w != mask.width || cur_h != mask.height) {
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, mask.width, mask.height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    cur_w = mask.width;
    cur_h = mask.height;
  } else {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, mask.width, mask.height,
                    GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
  }
}

}  // namespace

AppUI::AppUI(StreamEngine& engine) : engine_(engine) {
  cfg_ = engine_.config();
  copy_to_buf("../onnx_models/segmenter.onnx", seg_path_buf_.data(), seg_path_buf_.size());
  copy_to_buf("../onnx_models/inpainter.onnx", inp_path_buf_.data(), inp_path_buf_.size());
  copy_to_buf("../onnx_models/upscaler_4x.onnx", up_path_buf_.data(), up_path_buf_.size());
  copy_to_buf(cfg_.export_path, export_path_buf_.data(), export_path_buf_.size());
  copy_to_buf("clearview_restored.png", image_export_path_buf_.data(), image_export_path_buf_.size());
  copy_to_buf("clearview_mask.png", mask_export_path_buf_.data(), mask_export_path_buf_.size());
}

AppUI::~AppUI() {
  if (tex_orig_) glDeleteTextures(1, &tex_orig_);
  if (tex_restored_) glDeleteTextures(1, &tex_restored_);
  if (tex_mask_) glDeleteTextures(1, &tex_mask_);
}

void AppUI::init_style() {
  ImGui::StyleColorsDark();
  ImGuiStyle& s = ImGui::GetStyle();
  s.WindowRounding = 6.0f;
  s.FrameRounding = 5.0f;
  s.GrabRounding = 4.0f;
  s.WindowPadding = ImVec2(12.0f, 10.0f);
  s.FramePadding = ImVec2(8.0f, 5.0f);
  s.ItemSpacing = ImVec2(8.0f, 7.0f);

  ImVec4* c = s.Colors;
  c[ImGuiCol_WindowBg] = ImVec4(0.08f, 0.09f, 0.11f, 1.0f);
  c[ImGuiCol_ChildBg] = ImVec4(0.11f, 0.12f, 0.15f, 1.0f);
  c[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.18f, 0.22f, 1.0f);
  c[ImGuiCol_Button] = ImVec4(0.18f, 0.42f, 0.62f, 1.0f);
  c[ImGuiCol_ButtonHovered] = ImVec4(0.24f, 0.52f, 0.76f, 1.0f);
  c[ImGuiCol_ButtonActive] = ImVec4(0.14f, 0.34f, 0.52f, 1.0f);
  c[ImGuiCol_Header] = ImVec4(0.18f, 0.22f, 0.28f, 1.0f);
  c[ImGuiCol_SliderGrab] = ImVec4(0.26f, 0.68f, 0.88f, 1.0f);
}

void AppUI::set_initial_source(const std::string& uri) {
  copy_to_buf(uri, uri_buf_.data(), uri_buf_.size());
  std::string err;
  if (!engine_.open_source(uri, cfg_, err)) {
    ui_notice_ = err;
    ui_notice_is_error_ = true;
  }
}

void AppUI::update_textures(const ProcessedFrame& pf) {
  upload_rgb_texture(tex_orig_, orig_w_, orig_h_, pf.original);
  upload_rgb_texture(tex_restored_, rest_w_, rest_h_, pf.restored);
  upload_mask_overlay_texture(tex_mask_, mask_w_, mask_h_, pf.mask);
  last_timings_ = pf.timings;
  last_processed_ = pf;
}

void AppUI::render_top_bar(const EngineTelemetry& tele) {
  ImGui::BeginChild("TopBar", ImVec2(0, 78), true);

  ImGui::TextUnformatted("Source (Image / Video / RTSP / HLS):");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 320.0f);
  bool enter = ImGui::InputText("##uri", uri_buf_.data(), uri_buf_.size(), ImGuiInputTextFlags_EnterReturnsTrue);

  ImGui::SameLine();
  if (ImGui::Button("Open", ImVec2(66, 0)) || enter) {
    std::string err;
    if (engine_.open_source(uri_buf_.data(), cfg_, err)) {
      ui_notice_.clear();
    } else {
      ui_notice_ = err;
    }
  }
  ImGui::SameLine();
  if (ImGui::Button(tele.is_playing ? "Pause" : "Play", ImVec2(66, 0))) {
    engine_.set_playing(!tele.is_playing);
  }
  ImGui::SameLine();
  if (ImGui::Button("Step", ImVec2(54, 0))) {
    engine_.step_once();
  }
  ImGui::SameLine();
  if (ImGui::Button("Stop", ImVec2(54, 0))) {
    engine_.close_source();
  }
  ImGui::SameLine();
  if (ImGui::Checkbox("VAAPI Dec", &cfg_.use_vaapi_decode)) {
    engine_.update_config(cfg_);
  }

  // Timeline / Seek bar + Live badge
  if (tele.is_open && tele.media.is_live_stream) {
    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "[LIVE STREAM]");
    ImGui::SameLine();
    ImGui::Text("Codec: %s | %dx%d @ %.1f fps | Actual: %.1f fps",
                tele.media.codec_name.c_str(), tele.media.width, tele.media.height,
                tele.media.fps, tele.actual_fps);
  } else if (tele.is_open && tele.media.duration_sec > 0.0) {
    float pos = static_cast<float>(tele.current_sec);
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 165.0f);
    if (ImGui::SliderFloat("##seek", &pos, 0.0f, static_cast<float>(tele.media.duration_sec), "%.1fs")) {
      engine_.seek_seconds(static_cast<double>(pos));
    }
    ImGui::SameLine();
    ImGui::Text("/ %.1fs (%.1f fps)", tele.media.duration_sec, tele.actual_fps);
  } else {
    ImGui::TextDisabled("%s", tele.status_text.c_str());
  }

  ImGui::EndChild();
}

void AppUI::render_viewport(const EngineTelemetry& tele) {
  ImGui::BeginChild("ViewportPane", ImVec2(ImGui::GetContentRegionAvail().x - 360.0f, 0), true);

  // View mode toolbar
  const char* modes[] = {"Split Wipe", "Restored", "Original", "Side-by-Side"};
  ImGui::SetNextItemWidth(135.0f);
  ImGui::Combo("View", &view_mode_, modes, 4);
  ImGui::SameLine();
  ImGui::Checkbox("Mask Overlay", &show_mask_overlay_);
  if (view_mode_ == 0) {
    ImGui::SameLine();
    ImGui::SetNextItemWidth(140.0f);
    ImGui::SliderFloat("Split", &split_pos_, 0.0f, 1.0f, "%.2f");
  }
  ImGui::SameLine();
  ImGui::TextDisabled("  In: %dx%d -> Out: %dx%d | AI: %.1f ms (Seg %.1f / Inp %.1f / Up %.1f)",
                      orig_w_, orig_h_, rest_w_, rest_h_,
                      last_timings_.total_ms, last_timings_.segment_ms,
                      last_timings_.inpaint_ms, last_timings_.upscale_ms);

  ImGui::Separator();

  ImVec2 avail = ImGui::GetContentRegionAvail();
  ImVec2 origin = ImGui::GetCursorScreenPos();
  ImDrawList* dl = ImGui::GetWindowDrawList();

  if (tex_orig_ == 0 || orig_w_ <= 0 || orig_h_ <= 0) {
    ImVec2 center(origin.x + avail.x * 0.5f - 170.0f, origin.y + avail.y * 0.5f - 20.0f);
    ImGui::SetCursorScreenPos(center);
    ImGui::TextDisabled("No active video/stream.\nEnter a local path or RTSP/HLS URL above and click Open.");
  } else if (view_mode_ == 3) {
    // Side-by-Side comparison
    const float half_w = std::max(10.0f, (avail.x - 10.0f) * 0.5f);
    const float aspect = static_cast<float>(orig_w_) / static_cast<float>(orig_h_);
    float disp_w = half_w;
    float disp_h = disp_w / aspect;
    if (disp_h > avail.y) {
      disp_h = avail.y;
      disp_w = disp_h * aspect;
    }
    const float y0 = origin.y + (avail.y - disp_h) * 0.5f;
    ImVec2 l0(origin.x, y0), l1(origin.x + disp_w, y0 + disp_h);
    ImVec2 r0(origin.x + disp_w + 10.0f, y0), r1(r0.x + disp_w, y0 + disp_h);
    dl->AddImage((ImTextureID)(intptr_t)tex_orig_, l0, l1);
    dl->AddImage((ImTextureID)(intptr_t)tex_restored_, r0, r1);
    if (show_mask_overlay_ && tex_mask_) {
      dl->AddImage((ImTextureID)(intptr_t)tex_mask_, l0, l1);
    }
    dl->AddText(ImVec2(l0.x + 8, l0.y + 8), IM_COL32(255, 255, 255, 220), "ORIGINAL");
    dl->AddText(ImVec2(r0.x + 8, r0.y + 8), IM_COL32(80, 230, 255, 230), "RESTORED");
  } else {
    // Fit aspect ratio cleanly inside viewport
    const float aspect = static_cast<float>(orig_w_) / static_cast<float>(orig_h_);
    float disp_w = avail.x;
    float disp_h = disp_w / aspect;
    if (disp_h > avail.y) {
      disp_h = avail.y;
      disp_w = disp_h * aspect;
    }
    ImVec2 p0(origin.x + (avail.x - disp_w) * 0.5f, origin.y + (avail.y - disp_h) * 0.5f);
    ImVec2 p1(p0.x + disp_w, p0.y + disp_h);

    // Draggable split divider interaction
    ImGui::SetCursorScreenPos(p0);
    ImGui::InvisibleButton("##viewport_drag", ImVec2(disp_w, disp_h));
    if (view_mode_ == 0 && (ImGui::IsItemActive() || (ImGui::IsItemHovered() && ImGui::IsMouseDown(0)))) {
      float mx = ImGui::GetIO().MousePos.x;
      split_pos_ = std::clamp((mx - p0.x) / std::max(1.0f, disp_w), 0.0f, 1.0f);
    }

    if (view_mode_ == 1) {
      dl->AddImage((ImTextureID)(intptr_t)tex_restored_, p0, p1);
    } else if (view_mode_ == 2) {
      dl->AddImage((ImTextureID)(intptr_t)tex_orig_, p0, p1);
    } else {
      float split_x = p0.x + disp_w * split_pos_;
      dl->AddImage((ImTextureID)(intptr_t)tex_orig_, p0, ImVec2(split_x, p1.y), ImVec2(0, 0), ImVec2(split_pos_, 1));
      dl->AddImage((ImTextureID)(intptr_t)tex_restored_, ImVec2(split_x, p0.y), p1, ImVec2(split_pos_, 0), ImVec2(1, 1));
      dl->AddLine(ImVec2(split_x, p0.y), ImVec2(split_x, p1.y), IM_COL32(64, 210, 255, 255), 2.5f);
      dl->AddText(ImVec2(p0.x + 10, p0.y + 10), IM_COL32(255, 255, 255, 220), "BEFORE");
      dl->AddText(ImVec2(p1.x - 68, p0.y + 10), IM_COL32(80, 230, 255, 230), "AFTER");
    }

    if (show_mask_overlay_ && tex_mask_) {
      dl->AddImage((ImTextureID)(intptr_t)tex_mask_, p0, p1);
    }
  }

  (void)tele;
  ImGui::EndChild();
}

void AppUI::render_sidebar(const EngineTelemetry& tele) {
  ImGui::BeginChild("SidebarPane", ImVec2(0, 0), true);
  ModelStatus ms = engine_.pipeline().status();

  if (ImGui::CollapsingHeader("ONNX Runtime Models", ImGuiTreeNodeFlags_DefaultOpen)) {
    if (!OrtModelSession::compiled_with_onnxruntime()) {
      ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.25f, 1.0f),
                         "ORT SDK not linked (passthrough mode).\nRebuild with -DONNXRUNTIME_ROOT=...");
    }

    const char* eps[] = {"Auto (MIGraphX->ROCm->CPU)", "MIGraphX", "ROCm", "CPU"};
    int ep_idx = static_cast<int>(cfg_.provider);
    if (ImGui::Combo("Backend", &ep_idx, eps, 4)) {
      cfg_.provider = static_cast<ExecutionProvider>(ep_idx);
      engine_.update_config(cfg_);
    }

    ImGui::InputText("Seg .onnx", seg_path_buf_.data(), seg_path_buf_.size());
    ImGui::InputText("Inp .onnx", inp_path_buf_.data(), inp_path_buf_.size());
    ImGui::InputText("Up  .onnx", up_path_buf_.data(), up_path_buf_.size());

    if (ImGui::Button("Load Models", ImVec2(140, 0))) {
      std::string err;
      ui_notice_.clear();
      if (seg_path_buf_[0] != '\0') {
        if (!engine_.pipeline().load_segmenter(seg_path_buf_.data(), cfg_.provider, cfg_.cpu_threads, err)) {
          ui_notice_ = err;
        }
      }
      if (inp_path_buf_[0] != '\0') {
        if (!engine_.pipeline().load_inpainter(inp_path_buf_.data(), cfg_.provider, cfg_.cpu_threads, err)) {
          ui_notice_ = err;
        }
      }
      if (up_path_buf_[0] != '\0') {
        if (!engine_.pipeline().load_upscaler(up_path_buf_.data(), cfg_.provider, cfg_.cpu_threads, err)) {
          ui_notice_ = err;
        }
      }
      engine_.reprocess_current_frame();
    }
    ImGui::SameLine();
    if (ImGui::Button("Unload All", ImVec2(100, 0))) {
      engine_.pipeline().unload_all();
      engine_.reprocess_current_frame();
    }

    ImGui::Text("Seg: %s | Inp: %s | Up: %s",
                ms.seg_loaded ? ms.seg_ep.c_str() : "off",
                ms.inp_loaded ? ms.inp_ep.c_str() : "off",
                ms.up_loaded ? ms.up_ep.c_str() : "off");
  }

  bool changed = false;
  if (ImGui::CollapsingHeader("Pipeline Controls", ImGuiTreeNodeFlags_DefaultOpen)) {
    changed |= ImGui::Checkbox("Enable Segmenter", &cfg_.enable_segmenter);
    changed |= ImGui::SliderFloat("Mask Thresh", &cfg_.mask_threshold, 0.1f, 0.9f, "%.2f");
    changed |= ImGui::SliderInt("Mask Dilate", &cfg_.mask_dilate_px, 0, 24);
    changed |= ImGui::SliderInt("Temp Window", &cfg_.temporal_mask_window, 1, 7);

    ImGui::Separator();
    changed |= ImGui::Checkbox("Enable Inpainter", &cfg_.enable_inpainter);
    changed |= ImGui::SliderInt("ROI Size", &cfg_.roi_size, 128, 512);
    changed |= ImGui::SliderInt("ROI Pad", &cfg_.roi_pad, 16, 160);
    changed |= ImGui::SliderInt("Feather px", &cfg_.feather_px, 0, 31);

    ImGui::Separator();
    changed |= ImGui::Checkbox("Enable Upscaler", &cfg_.enable_upscaler);
    changed |= ImGui::SliderInt("Tile Size", &cfg_.tile_size, 128, 512);
    changed |= ImGui::SliderInt("Tile Overlap", &cfg_.tile_overlap, 0, 64);
    changed |= ImGui::Checkbox("Loop Local File", &cfg_.loop_file);

    if (changed) {
      engine_.update_config(cfg_);
    }
    if (ImGui::Button("Reprocess Current Frame", ImVec2(-1, 0))) {
      engine_.update_config(cfg_);
      engine_.reprocess_current_frame();
    }
  }

  if (ImGui::CollapsingHeader("Image Export (PNG / JPG)", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::InputText("Image Out", image_export_path_buf_.data(), image_export_path_buf_.size());
    if (ImGui::Button("Save Restored Image", ImVec2(-1, 0))) {
      std::string err;
      if (save_rgb_image(last_processed_.restored, image_export_path_buf_.data(), err)) {
        ui_notice_ = std::string("Saved image -> ") + image_export_path_buf_.data();
        ui_notice_is_error_ = false;
      } else {
        ui_notice_ = err;
        ui_notice_is_error_ = true;
      }
    }
    ImGui::InputText("Mask Out", mask_export_path_buf_.data(), mask_export_path_buf_.size());
    if (ImGui::Button("Save Mask PNG", ImVec2(-1, 0))) {
      std::string err;
      if (save_mask_image(last_processed_.mask, mask_export_path_buf_.data(), err)) {
        ui_notice_ = std::string("Saved mask -> ") + mask_export_path_buf_.data();
        ui_notice_is_error_ = false;
      } else {
        ui_notice_ = err;
        ui_notice_is_error_ = true;
      }
    }
  }

  if (ImGui::CollapsingHeader("Video / Stream Export (VAAPI)", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::InputText("Output", export_path_buf_.data(), export_path_buf_.size());
    const char* codecs[] = {"h264_vaapi", "hevc_vaapi", "libx264"};
    static int codec_idx = 0;
    if (ImGui::Combo("Codec", &codec_idx, codecs, 3)) {
      cfg_.export_codec = codecs[codec_idx];
      engine_.update_config(cfg_);
    }
    if (ImGui::SliderInt("QP / CRF", &cfg_.export_quality, 12, 35)) {
      engine_.update_config(cfg_);
    }

    if (!tele.is_recording) {
      if (ImGui::Button("Start Recording / Export", ImVec2(-1, 0))) {
        std::string err;
        if (!engine_.start_recording(export_path_buf_.data(), codecs[codec_idx], cfg_.export_quality, err)) {
          ui_notice_ = err;
          ui_notice_is_error_ = true;
        } else {
          ui_notice_.clear();
          engine_.set_playing(true);
        }
      }
    } else {
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.18f, 0.18f, 1.0f));
      if (ImGui::Button("Stop Recording", ImVec2(-1, 0))) {
        engine_.stop_recording();
      }
      ImGui::PopStyleColor();
      ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "REC: %llu frames (%s)",
                         static_cast<unsigned long long>(tele.exported_frames),
                         tele.active_export_codec.c_str());
    }
  }

  if (!ui_notice_.empty()) {
    ImGui::Separator();
    ImVec4 col = ui_notice_is_error_ ? ImVec4(1.0f, 0.45f, 0.35f, 1.0f) : ImVec4(0.35f, 0.90f, 0.55f, 1.0f);
    ImGui::TextColored(col, "%s", ui_notice_.c_str());
  }

  ImGui::EndChild();
}

void AppUI::render_frame() {
  if (auto pf = engine_.poll_latest_frame()) {
    update_textures(*pf);
  }
  EngineTelemetry tele = engine_.telemetry();

  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->Pos);
  ImGui::SetNextWindowSize(vp->Size);
  ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                           ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoBringToFrontOnFocus;

  ImGui::Begin("ClearViewRoot", nullptr, flags);
  render_top_bar(tele);
  render_viewport(tele);
  ImGui::SameLine();
  render_sidebar(tele);
  ImGui::End();
}

}  // namespace clearview
