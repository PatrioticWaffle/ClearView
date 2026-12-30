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

struct MediaInfo {
  std::string uri;
  int width = 0;
  int height = 0;
  double fps = 30.0;
  double duration_sec = 0.0;
  bool is_live_stream = false;
  bool is_still_image = false;
  bool hw_vaapi_active = false;
  std::string codec_name;
};

class VideoReader {
 public:
  VideoReader() = default;
  ~VideoReader();

  VideoReader(const VideoReader&) = delete;
  VideoReader& operator=(const VideoReader&) = delete;

  bool open(const std::string& uri, bool try_vaapi_decode, std::string& out_error);
  void close();

  // Decodes the next RGB24 frame. Returns false on EOF or error (sets out_eof).
  bool read_frame(RgbFrame& out_frame, bool& out_eof);

  // Seek to a timestamp in seconds (for seekable local files).
  bool seek_seconds(double sec);

  bool is_open() const { return fmt_ctx_ != nullptr; }
  const MediaInfo& info() const { return info_; }

 private:
  bool decode_and_convert(AVFrame* decoded, RgbFrame& out_frame);

  AVFormatContext* fmt_ctx_ = nullptr;
  AVCodecContext* codec_ctx_ = nullptr;
  AVBufferRef* hw_device_ctx_ = nullptr;
  SwsContext* sws_ctx_ = nullptr;
  AVPacket* packet_ = nullptr;
  AVFrame* frame_ = nullptr;
  AVFrame* sw_frame_ = nullptr;

  int video_stream_idx_ = -1;
  int sws_src_w_ = 0;
  int sws_src_h_ = 0;
  AVPixelFormat sws_src_fmt_ = AV_PIX_FMT_NONE;

  uint64_t frame_counter_ = 0;
  MediaInfo info_;
};

}  // namespace clearview
