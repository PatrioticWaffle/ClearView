#include "media/video_writer.hpp"

#include <algorithm>
#include <cmath>

#include "core/paths.hpp"

extern "C" {
#include <libavutil/opt.h>
}

namespace clearview {

VideoWriter::~VideoWriter() { close(); }

bool VideoWriter::init_vaapi_frames(int width, int height) {
  if (av_hwdevice_ctx_create(&hw_device_ctx_, AV_HWDEVICE_TYPE_VAAPI, "/dev/dri/renderD128", nullptr, 0) < 0) {
    return false;
  }
  AVBufferRef* hw_frames_ref = av_hwframe_ctx_alloc(hw_device_ctx_);
  if (!hw_frames_ref) return false;

  auto* frames_ctx = reinterpret_cast<AVHWFramesContext*>(hw_frames_ref->data);
  frames_ctx->format = AV_PIX_FMT_VAAPI;
  frames_ctx->sw_format = AV_PIX_FMT_NV12;
  frames_ctx->width = width;
  frames_ctx->height = height;
  frames_ctx->initial_pool_size = 16;

  if (av_hwframe_ctx_init(hw_frames_ref) < 0) {
    av_buffer_unref(&hw_frames_ref);
    return false;
  }

  codec_ctx_->hw_frames_ctx = av_buffer_ref(hw_frames_ref);
  av_buffer_unref(&hw_frames_ref);
  return codec_ctx_->hw_frames_ctx != nullptr;
}

bool VideoWriter::open(const std::string& raw_output_path,
                       int width,
                       int height,
                       double fps,
                       const std::string& preferred_codec,
                       int quality,
                       std::string& out_error) {
  close();
  const std::string output_path = normalize_media_uri(raw_output_path);

  // Ensure even dimensions required by YUV420P / NV12 codecs.
  width_ = (width / 2) * 2;
  height_ = (height / 2) * 2;
  if (width_ <= 0 || height_ <= 0) {
    out_error = "Invalid output dimensions.";
    return false;
  }

  if (avformat_alloc_output_context2(&fmt_ctx_, nullptr, nullptr, output_path.c_str()) < 0 || !fmt_ctx_) {
    out_error = "Failed to allocate output format context for " + output_path;
    return false;
  }

  // Try preferred codec first; "auto" tries NVIDIA NVENC -> AMD/Intel VAAPI -> libx264 -> mpeg4.
  std::vector<std::string> candidates;
  if (preferred_codec.empty() || preferred_codec == "auto") {
    candidates = {"h264_nvenc", "h264_vaapi", "libx264", "mpeg4"};
  } else {
    candidates.push_back(preferred_codec);
    if (preferred_codec != "libx264") candidates.push_back("libx264");
    candidates.push_back("mpeg4");
  }

  const AVCodec* encoder = nullptr;
  bool opened = false;
  const int fps_num = std::max(1, static_cast<int>(std::lround(fps * 1000.0)));
  const int fps_den = 1000;

  for (const auto& name : candidates) {
    encoder = avcodec_find_encoder_by_name(name.c_str());
    if (!encoder) continue;

    codec_ctx_ = avcodec_alloc_context3(encoder);
    if (!codec_ctx_) continue;

    codec_ctx_->width = width_;
    codec_ctx_->height = height_;
    codec_ctx_->time_base = AVRational{fps_den, fps_num};
    codec_ctx_->framerate = AVRational{fps_num, fps_den};
    codec_ctx_->gop_size = std::max(12, static_cast<int>(std::lround(fps * 2.0)));
    if (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) {
      codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    const bool want_vaapi = name.size() > 6 && name.substr(name.size() - 6) == "_vaapi";
    const bool want_nvenc = name.size() > 6 && name.substr(name.size() - 6) == "_nvenc";
    if (want_vaapi) {
      codec_ctx_->pix_fmt = AV_PIX_FMT_VAAPI;
      av_opt_set_int(codec_ctx_->priv_data, "qp", std::clamp(quality, 10, 45), 0);
      if (!init_vaapi_frames(width_, height_)) {
        avcodec_free_context(&codec_ctx_);
        av_buffer_unref(&hw_device_ctx_);
        continue;
      }
      using_vaapi_ = true;
    } else if (want_nvenc) {
      codec_ctx_->pix_fmt = AV_PIX_FMT_YUV420P;
      av_opt_set(codec_ctx_->priv_data, "preset", "p5", 0);
      av_opt_set(codec_ctx_->priv_data, "rc", "vbr", 0);
      av_opt_set_int(codec_ctx_->priv_data, "cq", std::clamp(quality, 10, 45), 0);
      codec_ctx_->bit_rate = 0;
      using_vaapi_ = false;
    } else {
      codec_ctx_->pix_fmt = AV_PIX_FMT_YUV420P;
      if (name == "libx264" || name == "libx265") {
        av_opt_set(codec_ctx_->priv_data, "preset", "fast", 0);
        av_opt_set_int(codec_ctx_->priv_data, "crf", std::clamp(quality, 10, 45), 0);
      } else {
        codec_ctx_->bit_rate = static_cast<int64_t>(width_) * height_ * 8;
      }
      using_vaapi_ = false;
    }

    if (avcodec_open2(codec_ctx_, encoder, nullptr) == 0) {
      active_codec_ = name;
      opened = true;
      break;
    }

    avcodec_free_context(&codec_ctx_);
    av_buffer_unref(&hw_device_ctx_);
    using_vaapi_ = false;
  }

  if (!opened || !codec_ctx_) {
    out_error = "Could not open any video encoder (tried NVENC, VAAPI, libx264, mpeg4).";
    close();
    return false;
  }

  stream_ = avformat_new_stream(fmt_ctx_, nullptr);
  if (!stream_ || avcodec_parameters_from_context(stream_->codecpar, codec_ctx_) < 0) {
    out_error = "Failed to initialize output video stream.";
    close();
    return false;
  }
  stream_->time_base = codec_ctx_->time_base;

  if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE)) {
    if (avio_open(&fmt_ctx_->pb, output_path.c_str(), AVIO_FLAG_WRITE) < 0) {
      out_error = "Failed to open output file for writing: " + output_path;
      close();
      return false;
    }
  }

  if (avformat_write_header(fmt_ctx_, nullptr) < 0) {
    out_error = "Failed to write container header.";
    close();
    return false;
  }

  sw_frame_ = av_frame_alloc();
  sw_frame_->format = using_vaapi_ ? AV_PIX_FMT_NV12 : AV_PIX_FMT_YUV420P;
  sw_frame_->width = width_;
  sw_frame_->height = height_;
  if (av_frame_get_buffer(sw_frame_, 0) < 0) {
    out_error = "Failed to allocate encoder frame buffer.";
    close();
    return false;
  }

  if (using_vaapi_) {
    hw_frame_ = av_frame_alloc();
  }
  packet_ = av_packet_alloc();
  next_pts_ = 0;
  return true;
}

bool VideoWriter::drain_packets() {
  while (true) {
    int rc = avcodec_receive_packet(codec_ctx_, packet_);
    if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) {
      return true;
    }
    if (rc < 0) return false;
    av_packet_rescale_ts(packet_, codec_ctx_->time_base, stream_->time_base);
    packet_->stream_index = stream_->index;
    int wrc = av_interleaved_write_frame(fmt_ctx_, packet_);
    av_packet_unref(packet_);
    if (wrc < 0) return false;
  }
}

bool VideoWriter::write_frame(const RgbFrame& frame) {
  if (!fmt_ctx_ || !codec_ctx_ || frame.empty()) return false;

  const AVPixelFormat dst_fmt = using_vaapi_ ? AV_PIX_FMT_NV12 : AV_PIX_FMT_YUV420P;
  sws_ctx_ = sws_getCachedContext(sws_ctx_,
                                  frame.width, frame.height, AV_PIX_FMT_RGB24,
                                  width_, height_, dst_fmt,
                                  SWS_BILINEAR, nullptr, nullptr, nullptr);
  if (!sws_ctx_) return false;

  if (av_frame_make_writable(sw_frame_) < 0) return false;
  const uint8_t* src_data[4] = {frame.data.data(), nullptr, nullptr, nullptr};
  int src_linesize[4] = {frame.width * 3, 0, 0, 0};
  sws_scale(sws_ctx_, src_data, src_linesize, 0, frame.height, sw_frame_->data, sw_frame_->linesize);

  AVFrame* send_frame = sw_frame_;
  if (using_vaapi_) {
    av_frame_unref(hw_frame_);
    if (av_hwframe_get_buffer(codec_ctx_->hw_frames_ctx, hw_frame_, 0) < 0) return false;
    if (av_hwframe_transfer_data(hw_frame_, sw_frame_, 0) < 0) return false;
    send_frame = hw_frame_;
  }

  send_frame->pts = next_pts_++;
  if (avcodec_send_frame(codec_ctx_, send_frame) < 0) return false;
  return drain_packets();
}

void VideoWriter::close() {
  if (fmt_ctx_ && codec_ctx_) {
    avcodec_send_frame(codec_ctx_, nullptr);
    drain_packets();
    av_write_trailer(fmt_ctx_);
  }
  if (sws_ctx_) {
    sws_freeContext(sws_ctx_);
    sws_ctx_ = nullptr;
  }
  if (sw_frame_) av_frame_free(&sw_frame_);
  if (hw_frame_) av_frame_free(&hw_frame_);
  if (packet_) av_packet_free(&packet_);
  if (codec_ctx_) avcodec_free_context(&codec_ctx_);
  if (hw_device_ctx_) av_buffer_unref(&hw_device_ctx_);
  if (fmt_ctx_) {
    if (!(fmt_ctx_->oformat->flags & AVFMT_NOFILE) && fmt_ctx_->pb) {
      avio_closep(&fmt_ctx_->pb);
    }
    avformat_free_context(fmt_ctx_);
    fmt_ctx_ = nullptr;
  }
  stream_ = nullptr;
  using_vaapi_ = false;
  active_codec_.clear();
}

}  // namespace clearview
