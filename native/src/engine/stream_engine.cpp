#include "engine/stream_engine.hpp"

#include <chrono>
#include <cmath>

namespace clearview {

namespace {
using Clock = std::chrono::steady_clock;
}

StreamEngine::StreamEngine() = default;
StreamEngine::~StreamEngine() { close_source(); }

void StreamEngine::update_config(const PipelineConfig& cfg) {
  std::lock_guard<std::mutex> lock(cfg_mu_);
  cfg_ = cfg;
}

PipelineConfig StreamEngine::config() const {
  std::lock_guard<std::mutex> lock(cfg_mu_);
  return cfg_;
}

bool StreamEngine::open_source(const std::string& uri, const PipelineConfig& cfg, std::string& out_error) {
  close_source();
  update_config(cfg);

  {
    std::lock_guard<std::mutex> rlock(reader_mu_);
    if (!reader_.open(uri, cfg.use_vaapi_decode, out_error)) {
      std::lock_guard<std::mutex> tlock(tele_mu_);
      telemetry_.status_text = out_error;
      return false;
    }
  }

  pipeline_.reset_temporal_history();
  display_queue_.clear();
  display_queue_.reopen();
  last_raw_frame_ = RgbFrame{};

  {
    std::lock_guard<std::mutex> tlock(tele_mu_);
    telemetry_ = EngineTelemetry{};
    telemetry_.is_open = true;
    telemetry_.media = reader_.info();
    telemetry_.is_playing = !telemetry_.media.is_still_image;
    telemetry_.status_text = telemetry_.media.is_live_stream
                                 ? "Streaming live source"
                                 : (telemetry_.media.is_still_image ? "Loaded image" : "Playing video");
  }

  stop_worker_ = false;
  playing_ = !reader_.info().is_still_image;
  step_requested_ = reader_.info().is_still_image;  // Decode & process still image immediately
  reprocess_requested_ = false;
  seek_requested_ = false;

  worker_ = std::thread(&StreamEngine::worker_loop, this);
  return true;
}

void StreamEngine::close_source() {
  stop_recording();
  stop_worker_ = true;
  playing_ = false;
  display_queue_.close();
  if (worker_.joinable()) {
    worker_.join();
  }
  {
    std::lock_guard<std::mutex> rlock(reader_mu_);
    reader_.close();
  }
  {
    std::lock_guard<std::mutex> tlock(tele_mu_);
    telemetry_.is_open = false;
    telemetry_.is_playing = false;
    telemetry_.actual_fps = 0.0;
    telemetry_.status_text = "Stopped";
  }
}

void StreamEngine::set_playing(bool playing) {
  playing_ = playing;
  std::lock_guard<std::mutex> tlock(tele_mu_);
  telemetry_.is_playing = playing;
  if (telemetry_.is_open) {
    telemetry_.status_text = playing ? "Playing" : "Paused";
  }
}

void StreamEngine::step_once() {
  playing_ = false;
  step_requested_ = true;
  std::lock_guard<std::mutex> tlock(tele_mu_);
  telemetry_.is_playing = false;
}

void StreamEngine::seek_seconds(double sec) {
  seek_target_sec_ = sec;
  seek_requested_ = true;
}

void StreamEngine::reprocess_current_frame() { reprocess_requested_ = true; }

bool StreamEngine::start_recording(const std::string& output_path,
                                   const std::string& codec,
                                   int quality,
                                   std::string& out_error) {
  stop_recording();
  MediaInfo mi;
  {
    std::lock_guard<std::mutex> tlock(tele_mu_);
    if (!telemetry_.is_open) {
      out_error = "Open a video or stream source before recording.";
      return false;
    }
    mi = telemetry_.media;
  }

  // Defer opening VideoWriter until we see the exact restored output dimensions if upscaling,
  // or open now using expected dimensions. Here we open lazily on first written frame in worker_loop
  // by storing requested parameters in cfg_ and setting recording_=true, OR open immediately if no upscaler.
  PipelineConfig cfg = config();
  cfg.export_path = output_path;
  cfg.export_codec = codec;
  cfg.export_quality = quality;
  update_config(cfg);

  {
    std::lock_guard<std::mutex> tlock(tele_mu_);
    telemetry_.exported_frames = 0;
    telemetry_.active_export_codec = "initializing...";
    telemetry_.is_recording = true;
    telemetry_.status_text = "Recording to " + output_path;
  }
  recording_ = true;
  return true;
}

void StreamEngine::stop_recording() {
  recording_ = false;
  {
    std::lock_guard<std::mutex> wlock(writer_mu_);
    writer_.close();
  }
  std::lock_guard<std::mutex> tlock(tele_mu_);
  if (telemetry_.is_recording) {
    telemetry_.is_recording = false;
    telemetry_.status_text = "Saved export (" + std::to_string(telemetry_.exported_frames) + " frames)";
  }
}

std::optional<ProcessedFrame> StreamEngine::poll_latest_frame() {
  return display_queue_.try_pop_latest();
}

EngineTelemetry StreamEngine::telemetry() const {
  std::lock_guard<std::mutex> tlock(tele_mu_);
  return telemetry_;
}

void StreamEngine::worker_loop() {
  auto fps_t0 = Clock::now();
  int fps_frames = 0;

  while (!stop_worker_) {
    PipelineConfig cfg = config();

    // Handle seek request.
    if (seek_requested_.exchange(false)) {
      double target = seek_target_sec_.load();
      std::lock_guard<std::mutex> rlock(reader_mu_);
      if (reader_.seek_seconds(target)) {
        pipeline_.reset_temporal_history();
        step_requested_ = true;
      }
    }

    // Handle reprocess request on paused frame / still image.
    if (reprocess_requested_.exchange(false) && !last_raw_frame_.empty()) {
      ProcessedFrame pf = pipeline_.process_frame(last_raw_frame_, cfg);
      display_queue_.push(std::move(pf), /*drop_oldest_if_full=*/true);
      continue;
    }

    const bool do_step = step_requested_.exchange(false);
    if (!playing_ && !do_step) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
      continue;
    }

    auto frame_start = Clock::now();
    RgbFrame raw;
    bool eof = false;
    bool ok = false;
    {
      std::lock_guard<std::mutex> rlock(reader_mu_);
      ok = reader_.read_frame(raw, eof);
      if (eof && !reader_.info().is_live_stream && !reader_.info().is_still_image) {
        if (cfg.loop_file && !recording_) {
          reader_.seek_seconds(0.0);
          pipeline_.reset_temporal_history();
          ok = reader_.read_frame(raw, eof);
        } else {
          playing_ = false;
          if (recording_) {
            stop_recording();
          }
          std::lock_guard<std::mutex> tlock(tele_mu_);
          telemetry_.is_playing = false;
          telemetry_.status_text = "Reached end of file";
          continue;
        }
      }
    }

    if (!ok || raw.empty()) {
      if (reader_.info().is_still_image) {
        playing_ = false;
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      continue;
    }

    double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - frame_start).count();
    last_raw_frame_ = raw;

    ProcessedFrame pf = pipeline_.process_frame(raw, cfg);
    pf.timings.decode_ms = decode_ms;

    // Optional live export / recording.
    if (recording_) {
      std::lock_guard<std::mutex> wlock(writer_mu_);
      if (!writer_.is_open()) {
        std::string werr;
        const double out_fps = reader_.info().fps > 0.0 ? reader_.info().fps : 30.0;
        if (!writer_.open(cfg.export_path, pf.restored.width, pf.restored.height, out_fps,
                          cfg.export_codec, cfg.export_quality, werr)) {
          recording_ = false;
          std::lock_guard<std::mutex> tlock(tele_mu_);
          telemetry_.is_recording = false;
          telemetry_.status_text = "Export error: " + werr;
        } else {
          std::lock_guard<std::mutex> tlock(tele_mu_);
          telemetry_.active_export_codec = writer_.active_codec();
        }
      }
      if (writer_.is_open()) {
        if (writer_.write_frame(pf.restored)) {
          std::lock_guard<std::mutex> tlock(tele_mu_);
          telemetry_.exported_frames++;
        }
      }
    }

    const int64_t pts_ms = raw.pts_ms;
    display_queue_.push(std::move(pf), /*drop_oldest_if_full=*/true);

    ++fps_frames;
    double elapsed_sec = std::chrono::duration<double>(Clock::now() - fps_t0).count();
    {
      std::lock_guard<std::mutex> tlock(tele_mu_);
      telemetry_.processed_frames++;
      telemetry_.current_sec = static_cast<double>(pts_ms) / 1000.0;
      if (elapsed_sec >= 0.5) {
        telemetry_.actual_fps = static_cast<double>(fps_frames) / elapsed_sec;
        fps_frames = 0;
        fps_t0 = Clock::now();
      }
    }

    // Pace local video playback (when not exporting) to target FPS so passthrough doesn't race at 300 FPS.
    if (!reader_.info().is_live_stream && !reader_.info().is_still_image && !recording_ && playing_) {
      const double target_ms = 1000.0 / std::max(1.0, reader_.info().fps);
      const double spent_ms = std::chrono::duration<double, std::milli>(Clock::now() - frame_start).count();
      if (spent_ms < target_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(target_ms - spent_ms)));
      }
    }
  }
}

}  // namespace clearview
