#include "media/video_reader.hpp"

#include <algorithm>
#include <cstring>

#include "core/paths.hpp"
#include "media/url_resolver.hpp"

extern "C" {
#include <libavutil/imgutils.h>
}

namespace clearview {

namespace {

bool starts_with_ci(const std::string& s, const std::string& prefix) {
  if (s.size() < prefix.size()) return false;
  for (size_t i = 0; i < prefix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(s[i])) !=
        std::tolower(static_cast<unsigned char>(prefix[i]))) {
      return false;
    }
  }
  return true;
}

bool is_network_uri(const std::string& uri) {
  return starts_with_ci(uri, "rtsp://") || starts_with_ci(uri, "http://") ||
         starts_with_ci(uri, "https://") || starts_with_ci(uri, "udp://") ||
         starts_with_ci(uri, "srt://") || starts_with_ci(uri, "rtmp://");
}

bool has_image_ext(const std::string& uri) {
  auto dot = uri.find_last_of('.');
  if (dot == std::string::npos) return false;
  std::string ext = uri.substr(dot);
  for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp";
}

AVPixelFormat get_vaapi_format(AVCodecContext* /*ctx*/, const AVPixelFormat* pix_fmts) {
  for (const AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
    if (*p == AV_PIX_FMT_VAAPI) return *p;
  }
  return pix_fmts[0];
}

AVPixelFormat get_cuda_format(AVCodecContext* /*ctx*/, const AVPixelFormat* pix_fmts) {
  for (const AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
    if (*p == AV_PIX_FMT_CUDA) return *p;
  }
  return pix_fmts[0];
}

}  // namespace

VideoReader::~VideoReader() { close(); }

bool VideoReader::open(const std::string& raw_uri, bool try_hw_decode, std::string& out_error) {
  close();
  const std::string uri = is_network_uri(raw_uri) ? raw_uri : normalize_media_uri(raw_uri);
  if (uri.empty()) {
    out_error = "Please enter an image, video, or stream path/URL.";
    return false;
  }

  info_ = MediaInfo{};
  info_.uri = uri;
  info_.is_live_stream = is_network_uri(uri);
  info_.is_still_image = !info_.is_live_stream && has_image_ext(uri);

  // Open the input as-is (files, streams, direct media links).
  auto open_direct = [&]() -> int {
    AVDictionary* opts = nullptr;
    if (info_.is_live_stream) {
      av_dict_set(&opts, "rtsp_transport", "tcp", 0);
      av_dict_set(&opts, "rw_timeout", "5000000", 0);  // 5s I/O timeout
      av_dict_set(&opts, "reconnect", "1", 0);
      av_dict_set(&opts, "reconnect_streamed", "1", 0);
      av_dict_set(&opts, "fflags", "nobuffer", 0);
    }
    int r = avformat_open_input(&fmt_ctx_, uri.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    return r;
  };

  // A video-site page link: FFmpeg would get HTML (or a 403) back. Ask yt-dlp for the real stream
  // and open it with the headers the site expects. Returns 1 if yt-dlp itself failed.
  std::string resolve_error;
  bool resolved = false;
  auto open_resolved = [&]() -> int {
    ResolvedStream rs;
    if (!resolve_page_url(uri, rs, resolve_error)) return 1;
    resolved = true;
    AVDictionary* opts = nullptr;
    std::string headers;
    for (const auto& [name, value] : rs.headers) {
      if (name == "User-Agent") {
        av_dict_set(&opts, "user_agent", value.c_str(), 0);
      } else {
        headers += name + ": " + value + "\r\n";
      }
    }
    if (!headers.empty()) av_dict_set(&opts, "headers", headers.c_str(), 0);
    av_dict_set(&opts, "reconnect", "1", 0);
    av_dict_set(&opts, "reconnect_streamed", "1", 0);
    av_dict_set(&opts, "rw_timeout", "15000000", 0);  // 15s I/O timeout
    int r = avformat_open_input(&fmt_ctx_, rs.url.c_str(), nullptr, &opts);
    av_dict_free(&opts);
    if (r >= 0) {
      info_.is_live_stream = rs.is_live;  // a resolved video is seekable and has a duration
      info_.is_still_image = false;
    }
    return r;
  };

  const bool is_http = starts_with_ci(uri, "http://") || starts_with_ci(uri, "https://");
  int rc = 0;
  if (is_page_url(uri)) {
    rc = open_resolved();
    if (rc == 1) rc = open_direct();  // yt-dlp unavailable or failed: try FFmpeg anyway
  } else {
    rc = open_direct();
    // Some page links end in a media extension (e.g. .../File:clip.webm); and some direct links
    // refuse FFmpeg (403). Either way, let yt-dlp have a go.
    if (rc < 0 && is_http) {
      const int direct_rc = rc;
      rc = open_resolved();
      if (rc == 1) rc = direct_rc;
    }
  }
  if (rc < 0) {
    char buf[256];
    av_strerror(rc, buf, sizeof(buf));
    out_error = std::string("Failed to open '") + uri + "': " + buf;
    if (resolved) out_error += " (the video stream yt-dlp found was refused)";
    if (!resolve_error.empty()) out_error += ". " + resolve_error;
    close();
    return false;
  }

  rc = avformat_find_stream_info(fmt_ctx_, nullptr);
  if (rc < 0) {
    out_error = "Failed to probe stream info.";
    close();
    return false;
  }

  const AVCodec* decoder = nullptr;
  video_stream_idx_ = av_find_best_stream(fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, &decoder, 0);
  if (video_stream_idx_ < 0 || !decoder) {
    out_error = "No video/image stream found in input.";
    close();
    return false;
  }

  AVStream* stream = fmt_ctx_->streams[video_stream_idx_];
  codec_ctx_ = avcodec_alloc_context3(decoder);
  if (!codec_ctx_) {
    out_error = "Failed to allocate AVCodecContext.";
    close();
    return false;
  }

  if (avcodec_parameters_to_context(codec_ctx_, stream->codecpar) < 0) {
    out_error = "Failed to copy codec parameters.";
    close();
    return false;
  }

  // Optional GPU hardware decode: try NVIDIA NVDEC (CUDA) first, then AMD/Intel VAAPI.
  if (try_hw_decode && !info_.is_still_image) {
    if (av_hwdevice_ctx_create(&hw_device_ctx_, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0) == 0) {
      codec_ctx_->hw_device_ctx = av_buffer_ref(hw_device_ctx_);
      codec_ctx_->get_format = get_cuda_format;
      info_.hw_vaapi_active = true;
    } else if (av_hwdevice_ctx_create(&hw_device_ctx_, AV_HWDEVICE_TYPE_VAAPI, "/dev/dri/renderD128", nullptr, 0) == 0) {
      codec_ctx_->hw_device_ctx = av_buffer_ref(hw_device_ctx_);
      codec_ctx_->get_format = get_vaapi_format;
      info_.hw_vaapi_active = true;
    }
  }

  codec_ctx_->thread_count = 0;  // Auto threads
  if (avcodec_open2(codec_ctx_, decoder, nullptr) < 0) {
    if (info_.hw_vaapi_active) {
      av_buffer_unref(&codec_ctx_->hw_device_ctx);
      av_buffer_unref(&hw_device_ctx_);
      codec_ctx_->get_format = nullptr;
      info_.hw_vaapi_active = false;
      if (avcodec_open2(codec_ctx_, decoder, nullptr) < 0) {
        out_error = "Failed to open decoder.";
        close();
        return false;
      }
    } else {
      out_error = "Failed to open decoder.";
      close();
      return false;
    }
  }

  packet_ = av_packet_alloc();
  frame_ = av_frame_alloc();
  sw_frame_ = av_frame_alloc();

  info_.width = codec_ctx_->width;
  info_.height = codec_ctx_->height;
  info_.codec_name = decoder->name ? decoder->name : "unknown";

  AVRational fr = av_guess_frame_rate(fmt_ctx_, stream, nullptr);
  if (fr.num > 0 && fr.den > 0) {
    info_.fps = av_q2d(fr);
  } else {
    info_.fps = 30.0;
  }
  info_.fps = std::clamp(info_.fps, 1.0, 240.0);

  if (fmt_ctx_->duration != AV_NOPTS_VALUE && fmt_ctx_->duration > 0 && !info_.is_live_stream) {
    info_.duration_sec = static_cast<double>(fmt_ctx_->duration) / static_cast<double>(AV_TIME_BASE);
  }
  frame_counter_ = 0;
  return true;
}

void VideoReader::close() {
  if (sws_ctx_) {
    sws_freeContext(sws_ctx_);
    sws_ctx_ = nullptr;
  }
  if (frame_) av_frame_free(&frame_);
  if (sw_frame_) av_frame_free(&sw_frame_);
  if (packet_) av_packet_free(&packet_);
  if (codec_ctx_) avcodec_free_context(&codec_ctx_);
  if (hw_device_ctx_) av_buffer_unref(&hw_device_ctx_);
  if (fmt_ctx_) avformat_close_input(&fmt_ctx_);

  video_stream_idx_ = -1;
  sws_src_w_ = 0;
  sws_src_h_ = 0;
  sws_src_fmt_ = AV_PIX_FMT_NONE;
}

bool VideoReader::decode_and_convert(AVFrame* decoded, RgbFrame& out_frame) {
  AVFrame* src = decoded;
  if (decoded->format == AV_PIX_FMT_VAAPI || decoded->format == AV_PIX_FMT_CUDA) {
    av_frame_unref(sw_frame_);
    if (av_hwframe_transfer_data(sw_frame_, decoded, 0) < 0) {
      return false;
    }
    sw_frame_->pts = decoded->pts;
    src = sw_frame_;
  }

  const int w = src->width;
  const int h = src->height;
  const auto fmt = static_cast<AVPixelFormat>(src->format);
  if (w <= 0 || h <= 0 || fmt == AV_PIX_FMT_NONE) return false;

  if (!sws_ctx_ || sws_src_w_ != w || sws_src_h_ != h || sws_src_fmt_ != fmt) {
    if (sws_ctx_) sws_freeContext(sws_ctx_);
    sws_ctx_ = sws_getContext(w, h, fmt, w, h, AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
    sws_src_w_ = w;
    sws_src_h_ = h;
    sws_src_fmt_ = fmt;
  }
  if (!sws_ctx_) return false;

  out_frame.width = w;
  out_frame.height = h;
  out_frame.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);

  uint8_t* dst_data[4] = {out_frame.data.data(), nullptr, nullptr, nullptr};
  int dst_linesize[4] = {w * 3, 0, 0, 0};
  sws_scale(sws_ctx_, src->data, src->linesize, 0, h, dst_data, dst_linesize);

  AVStream* stream = fmt_ctx_->streams[video_stream_idx_];
  if (src->pts != AV_NOPTS_VALUE) {
    out_frame.pts_ms = static_cast<int64_t>(av_q2d(stream->time_base) * static_cast<double>(src->pts) * 1000.0);
  } else {
    out_frame.pts_ms = static_cast<int64_t>((static_cast<double>(frame_counter_) / info_.fps) * 1000.0);
  }
  out_frame.frame_index = frame_counter_++;
  return true;
}

bool VideoReader::read_frame(RgbFrame& out_frame, bool& out_eof) {
  out_eof = false;
  if (!fmt_ctx_ || !codec_ctx_) {
    out_eof = true;
    return false;
  }

  while (true) {
    int rc = avcodec_receive_frame(codec_ctx_, frame_);
    if (rc == 0) {
      bool ok = decode_and_convert(frame_, out_frame);
      av_frame_unref(frame_);
      return ok;
    }
    if (rc == AVERROR_EOF) {
      out_eof = true;
      return false;
    }
    if (rc != AVERROR(EAGAIN)) {
      return false;
    }

    int read_rc = av_read_frame(fmt_ctx_, packet_);
    if (read_rc < 0) {
      // Flush decoder on EOF.
      avcodec_send_packet(codec_ctx_, nullptr);
      continue;
    }

    if (packet_->stream_index == video_stream_idx_) {
      avcodec_send_packet(codec_ctx_, packet_);
    }
    av_packet_unref(packet_);
  }
}

bool VideoReader::seek_seconds(double sec) {
  if (!fmt_ctx_ || !codec_ctx_ || info_.is_live_stream || info_.is_still_image) return false;
  AVStream* stream = fmt_ctx_->streams[video_stream_idx_];
  int64_t target_ts = static_cast<int64_t>(sec / av_q2d(stream->time_base));
  if (av_seek_frame(fmt_ctx_, video_stream_idx_, std::max<int64_t>(0, target_ts), AVSEEK_FLAG_BACKWARD) < 0) {
    return false;
  }
  avcodec_flush_buffers(codec_ctx_);
  return true;
}

}  // namespace clearview
