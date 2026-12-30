#pragma once

#include <atomic>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "ai/restorer_pipeline.hpp"
#include "core/config.hpp"
#include "core/frame.hpp"
#include "media/video_reader.hpp"
#include "media/video_writer.hpp"

namespace clearview {

struct EngineTelemetry {
  bool is_open = false;
  bool is_playing = false;
  bool is_recording = false;
  MediaInfo media;
  double current_sec = 0.0;
  double actual_fps = 0.0;
  uint64_t processed_frames = 0;
  uint64_t exported_frames = 0;
  std::string active_export_codec;
  std::string status_text = "Idle — enter a video, image, or RTSP/HLS stream URL";
};

class StreamEngine {
 public:
  StreamEngine();
  ~StreamEngine();

  StreamEngine(const StreamEngine&) = delete;
  StreamEngine& operator=(const StreamEngine&) = delete;

  bool open_source(const std::string& uri, const PipelineConfig& cfg, std::string& out_error);
  void close_source();

  void set_playing(bool playing);
  void step_once();
  void seek_seconds(double sec);
  void reprocess_current_frame();

  void update_config(const PipelineConfig& cfg);
  PipelineConfig config() const;

  bool start_recording(const std::string& output_path, const std::string& codec, int quality, std::string& out_error);
  void stop_recording();

  RestorerPipeline& pipeline() { return pipeline_; }
  const RestorerPipeline& pipeline() const { return pipeline_; }

  std::optional<ProcessedFrame> poll_latest_frame();
  EngineTelemetry telemetry() const;

 private:
  void worker_loop();

  RestorerPipeline pipeline_;
  VideoReader reader_;
  VideoWriter writer_;

  mutable std::mutex cfg_mu_;
  PipelineConfig cfg_;

  mutable std::mutex reader_mu_;
  mutable std::mutex writer_mu_;
  mutable std::mutex tele_mu_;
  EngineTelemetry telemetry_;

  RgbFrame last_raw_frame_;
  BoundedQueue<ProcessedFrame> display_queue_{2};

  std::thread worker_;
  std::atomic<bool> stop_worker_{false};
  std::atomic<bool> playing_{false};
  std::atomic<bool> step_requested_{false};
  std::atomic<bool> reprocess_requested_{false};
  std::atomic<bool> seek_requested_{false};
  std::atomic<double> seek_target_sec_{0.0};
  std::atomic<bool> recording_{false};
};

}  // namespace clearview
