#include <SDL.h>
#include <SDL_opengl.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "core/paths.hpp"
#include "engine/stream_engine.hpp"
#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "imgui_impl_sdl2.h"
#include "media/image_writer.hpp"
#include "media/video_reader.hpp"
#include "ui/app_ui.hpp"

namespace {

// clearview --detect <image> [detector.onnx] [mask_out.png]: run only the censor detector on one image and
// save its mask. Used to check the C++ YOLO decoding against the Python pipeline.
int run_detect(const char* image, const char* onnx, const char* mask_out) {
  const std::string model = onnx ? onnx : clearview::resolve_detector_path("kitsumed_2d_censor_seg_fp16.onnx");
  std::string err;
  clearview::VideoReader reader;
  clearview::RgbFrame frame;
  bool eof = false;
  if (!reader.open(image, false, err) || !reader.read_frame(frame, eof) || frame.empty()) {
    std::fprintf(stderr, "Cannot read %s: %s\n", image, err.c_str());
    return 1;
  }
  clearview::RestorerPipeline pipe;
  clearview::PipelineConfig cfg;
  if (!pipe.load_segmenter(model, cfg.provider, cfg.cpu_threads, err)) {
    std::fprintf(stderr, "Cannot load %s: %s\n", model.c_str(), err.c_str());
    return 1;
  }
  cfg.mask_dilate_px = 0;
  cfg.temporal_mask_window = 1;
  cfg.enable_inpainter = false;
  cfg.enable_upscaler = false;
  cfg.color_fix = clearview::ColorFixMode::None;
  const clearview::ProcessedFrame out = pipe.process_frame(frame, cfg);
  const clearview::ModelStatus st = pipe.status();
  if (!st.last_error.empty()) {
    std::fprintf(stderr, "Detector error: %s\n", st.last_error.c_str());
    return 1;
  }
  size_t on = 0;
  for (uint8_t v : out.mask.data) on += v > 127;
  std::printf("%s [%s on %s]: %dx%d, mask %.2f%% of frame, %.0f ms\n", model.c_str(), st.seg_kind.c_str(),
              st.seg_ep.c_str(), frame.width, frame.height, 100.0 * on / std::max<size_t>(1, out.mask.data.size()),
              out.timings.segment_ms);
  if (mask_out && !clearview::save_mask_image(out.mask, mask_out, err)) {
    std::fprintf(stderr, "Cannot save %s: %s\n", mask_out, err.c_str());
    return 1;
  }
  return 0;
}

int run_headless_self_test() {
  std::printf("=== ClearView Native Self-Test ===\n");
  std::printf("Repo root:          %s\n", clearview::repo_root_dir().string().c_str());
  std::printf("ONNX Runtime SDK:   %s\n",
              clearview::OrtModelSession::compiled_with_onnxruntime() ? "LINKED (HAVE_ONNXRUNTIME=1)"
                                                                      : "NOT LINKED (passthrough)");

  clearview::RestorerPipeline pipe;
  clearview::PipelineConfig cfg;
  cfg.tile_size = 128;
  cfg.tile_overlap = 16;
  cfg.roi_size = 256;

  const std::string seg_p = clearview::resolve_default_model_path("segmenter.onnx");
  const std::string inp_p = clearview::resolve_default_model_path("inpainter.onnx");
  const std::string up_p = clearview::resolve_default_model_path("upscaler_4x.onnx");

  if (clearview::OrtModelSession::compiled_with_onnxruntime()) {
    std::string err;
    if (std::filesystem::exists(seg_p)) {
      bool ok = pipe.load_segmenter(seg_p, cfg.provider, cfg.cpu_threads, err);
      std::printf("Load segmenter:     %s (%s)\n", ok ? "OK" : "FAIL",
                  ok ? pipe.status().seg_ep.c_str() : err.c_str());
      if (!ok) return 1;
    } else {
      std::printf("Load segmenter:     SKIP (%s not found)\n", seg_p.c_str());
    }

    if (std::filesystem::exists(inp_p)) {
      bool ok = pipe.load_inpainter(inp_p, cfg.provider, cfg.cpu_threads, err);
      std::printf("Load inpainter:     %s (%s)\n", ok ? "OK" : "FAIL",
                  ok ? pipe.status().inp_ep.c_str() : err.c_str());
      if (!ok) return 1;
    } else {
      std::printf("Load inpainter:     SKIP (%s not found)\n", inp_p.c_str());
    }

    if (std::filesystem::exists(up_p)) {
      bool ok = pipe.load_upscaler(up_p, cfg.provider, cfg.cpu_threads, err);
      std::printf("Load upscaler_4x:   %s (%s)\n", ok ? "OK" : "FAIL",
                  ok ? pipe.status().up_ep.c_str() : err.c_str());
      if (!ok) return 1;
    } else {
      std::printf("Load upscaler_4x:   SKIP (%s not found)\n", up_p.c_str());
    }
  }

  // Pretrained censor detector, if downloaded: must load as a YOLO model and not end up on ROCm/MIGraphX.
  const std::string det_p = clearview::resolve_detector_path("kitsumed_2d_censor_seg_fp16.onnx");
  if (clearview::OrtModelSession::compiled_with_onnxruntime() && std::filesystem::exists(det_p)) {
    clearview::RestorerPipeline det_pipe;
    std::string err;
    const bool ok = det_pipe.load_segmenter(det_p, cfg.provider, cfg.cpu_threads, err);
    const clearview::ModelStatus ds = det_pipe.status();
    std::printf("Load detector:      %s (%s, %s)\n", ok ? "OK" : "FAIL", ok ? ds.seg_kind.c_str() : err.c_str(),
                ds.seg_ep.c_str());
    if (!ok || ds.seg_kind.rfind("YOLO", 0) != 0) return 1;
  } else {
    std::printf("Load detector:      SKIP (%s not found)\n", det_p.c_str());
  }

  // Test a non-square 16:9 frame (160x96) + synthetic manual brush mask to verify dynamic HxW ONNX shapes,
  // ROI feathered inpainting, overlapping tiled upscaling, Wavelet color fix, and PNG export.
  clearview::RgbFrame test_in;
  test_in.width = 160;
  test_in.height = 96;
  test_in.data.resize(static_cast<size_t>(test_in.width) * test_in.height * 3);
  for (int y = 0; y < test_in.height; ++y) {
    for (int x = 0; x < test_in.width; ++x) {
      size_t i = (static_cast<size_t>(y) * test_in.width + x) * 3;
      test_in.data[i + 0] = static_cast<uint8_t>((x * 255) / test_in.width);
      test_in.data[i + 1] = static_cast<uint8_t>((y * 255) / test_in.height);
      test_in.data[i + 2] = 140;
    }
  }

  clearview::MaskFrame manual;
  manual.width = test_in.width;
  manual.height = test_in.height;
  manual.data.assign(static_cast<size_t>(manual.width) * manual.height, 0);
  for (int y = 32; y < 64; ++y) {
    for (int x = 60; x < 100; ++x) {
      manual.data[static_cast<size_t>(y) * manual.width + x] = 255;
    }
  }
  pipe.set_manual_mask(manual);

  clearview::ProcessedFrame out = pipe.process_frame(test_in, cfg);
  clearview::ModelStatus ms = pipe.status();
  if (!ms.last_error.empty()) {
    std::fprintf(stderr, "Pipeline error: %s\n", ms.last_error.c_str());
    return 1;
  }

  std::string img_err;
  const std::string out_png = "/tmp/clearview_selftest_out.png";
  if (!clearview::save_rgb_image(out.restored, out_png, img_err)) {
    std::fprintf(stderr, "Image save error: %s\n", img_err.c_str());
    return 1;
  }

  std::printf("Processed frame:    %dx%d -> %dx%d in %.1f ms (Seg %.1f / Inp %.1f / Up %.1f)\n",
              test_in.width, test_in.height, out.restored.width, out.restored.height,
              out.timings.total_ms, out.timings.segment_ms, out.timings.inpaint_ms, out.timings.upscale_ms);
  std::printf("Saved test PNG:     %s\n", out_png.c_str());
  std::printf("=== Self-Test PASSED ===\n");
  return 0;
}

// Open an input without the GUI, decode one frame, and print what was found.
int run_probe(const std::string& uri) {
  clearview::VideoReader reader;
  std::string err;
  if (!reader.open(uri, /*try_hw_decode=*/false, err)) {
    std::fprintf(stderr, "Probe FAILED: %s\n", err.c_str());
    return 1;
  }
  const auto& info = reader.info();
  std::printf("Opened:   %s\n", info.uri.c_str());
  std::printf("Video:    %dx%d %s @ %.2f fps, %.1f s%s\n", info.width, info.height, info.codec_name.c_str(),
              info.fps, info.duration_sec, info.is_live_stream ? " (live)" : "");
  clearview::RgbFrame frame;
  bool eof = false;
  if (!reader.read_frame(frame, eof)) {
    std::fprintf(stderr, "Probe FAILED: could not decode a frame%s\n", eof ? " (end of stream)" : "");
    return 1;
  }
  std::printf("Decoded:  first frame %dx%d\n=== Probe PASSED ===\n", frame.width, frame.height);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string initial_source;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--self-test") == 0) {
      return run_headless_self_test();
    }
    if (std::strcmp(argv[i], "--detect") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "--detect needs an image: --detect <image> [detector.onnx] [mask_out.png]\n");
        return 2;
      }
      return run_detect(argv[i + 1], i + 2 < argc ? argv[i + 2] : nullptr, i + 3 < argc ? argv[i + 3] : nullptr);
    }
    if (std::strcmp(argv[i], "--probe") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "--probe needs a file, stream, or page link\n");
        return 2;
      }
      return run_probe(argv[i + 1]);
    }
    if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      std::printf("Usage: clearview [image_or_video_or_stream_url_or_page_link] [--self-test] [--probe <input>] [--detect <image> [onnx] [mask.png]]\n");
      return 0;
    }
    if (argv[i][0] != '\0' && initial_source.empty()) {
      initial_source = argv[i];
    }
  }

  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
    std::fprintf(stderr, "SDL_Init error: %s\n"
                         "Tip: make sure you are running inside an active X11 or Wayland desktop session.\n",
                 SDL_GetError());
    return 1;
  }

  // Try OpenGL 3.3 Core Profile first (required by Mesa/NVIDIA Core Profile on Wayland & X11).
  const char* glsl_version = "#version 330";
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, 0);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);

  SDL_Window* window = SDL_CreateWindow(
      "ClearView Native — AI Video & Image Restorer",
      SDL_WINDOWPOS_CENTERED,
      SDL_WINDOWPOS_CENTERED,
      1460,
      880,
      SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
  if (!window) {
    std::fprintf(stderr, "SDL_CreateWindow error: %s\n", SDL_GetError());
    SDL_Quit();
    return 1;
  }

  SDL_GLContext gl_ctx = SDL_GL_CreateContext(window);
  if (!gl_ctx) {
    // Fallback to OpenGL 3.0 Compatibility profile for older drivers / XWayland setups.
    SDL_GL_ResetAttributes();
    glsl_version = "#version 130";
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    gl_ctx = SDL_GL_CreateContext(window);
  }
  if (!gl_ctx) {
    std::fprintf(stderr, "SDL_GL_CreateContext failed: %s\n", SDL_GetError());
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 1;
  }

  SDL_GL_MakeCurrent(window, gl_ctx);
  SDL_GL_SetSwapInterval(1);  // VSync

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

  ImGui_ImplSDL2_InitForOpenGL(window, gl_ctx);
  ImGui_ImplOpenGL3_Init(glsl_version);

  clearview::StreamEngine engine;
  clearview::AppUI ui(engine);
  ui.init_style();

  if (!initial_source.empty()) {
    ui.set_initial_source(initial_source);
  }

  bool running = true;
  while (running) {
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
      ImGui_ImplSDL2_ProcessEvent(&ev);
      if (ev.type == SDL_QUIT) running = false;
      if (ev.type == SDL_WINDOWEVENT && ev.window.event == SDL_WINDOWEVENT_CLOSE &&
          ev.window.windowID == SDL_GetWindowID(window)) {
        running = false;
      }
      if (ev.type == SDL_DROPFILE) {
        if (ev.drop.file) {
          ui.set_initial_source(ev.drop.file);
          SDL_free(ev.drop.file);
        }
      }
    }

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL2_NewFrame();
    ImGui::NewFrame();

    ui.render_frame();

    ImGui::Render();
    glViewport(0, 0, static_cast<int>(io.DisplaySize.x), static_cast<int>(io.DisplaySize.y));
    glClearColor(0.06f, 0.07f, 0.09f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    SDL_GL_SwapWindow(window);
  }

  engine.close_source();
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplSDL2_Shutdown();
  ImGui::DestroyContext();
  SDL_GL_DeleteContext(gl_ctx);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return 0;
}
