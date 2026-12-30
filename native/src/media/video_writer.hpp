#pragma once

#include <cstdint>
#include <string>

#include "core/frame.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libswscale/swscale.h>
}

namespace clearview {

class VideoWriter {
 public:
  VideoWriter() = default;
  ~VideoWriter();

  VideoWriter(const VideoWriter&) = delete;
  VideoWriter& operator=(const VideoWriter&) = delete;

  bool open(const std::string& output_path,
            int width,
            int height,
            double fps,
            const std::string& preferred_codec,
            int quality,
            std::string& out_error);

  bool write_frame(const RgbFrame& frame);
  void close();

  bool is_open() const { return fmt_ctx_ != nullptr; }
  const std::string& active_codec() const { return active_codec_; }

 private:
  bool init_vaapi_frames(int width, int height);
  bool drain_packets();

  AVFormatContext* fmt_ctx_ = nullptr;
  AVCodecContext* codec_ctx_ = nullptr;
  AVStream* stream_ = nullptr;
  AVBufferRef* hw_device_ctx_ = nullptr;
  AVFrame* sw_frame_ = nullptr;
  AVFrame* hw_frame_ = nullptr;
  AVPacket* packet_ = nullptr;
  SwsContext* sws_ctx_ = nullptr;

  bool using_vaapi_ = false;
  int width_ = 0;
  int height_ = 0;
  int64_t next_pts_ = 0;
  std::string active_codec_;
};

}  // namespace clearview
