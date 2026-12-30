#include "media/image_writer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>

#include "core/paths.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
}

namespace clearview {

namespace {

std::string lower_ext(const std::string& path) {
  auto dot = path.find_last_of('.');
  if (dot == std::string::npos) return "";
  std::string ext = path.substr(dot);
  for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext;
}

bool encode_single_frame(const uint8_t* src_data,
                         int src_stride,
                         int width,
                         int height,
                         AVPixelFormat src_fmt,
                         const std::string& raw_path,
                         std::string& out_error) {
  const std::string path = normalize_media_uri(raw_path);
  if (!src_data || width <= 0 || height <= 0 || path.empty()) {
    out_error = "No image data or output path available to save.";
    return false;
  }
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
  }

  const std::string ext = lower_ext(path);
  const bool want_jpg = (ext == ".jpg" || ext == ".jpeg");
  const AVCodecID codec_id = want_jpg ? AV_CODEC_ID_MJPEG : AV_CODEC_ID_PNG;
  const AVPixelFormat dst_fmt = want_jpg ? AV_PIX_FMT_YUVJ420P : src_fmt;

  const AVCodec* encoder = avcodec_find_encoder(codec_id);
  if (!encoder) {
    out_error = want_jpg ? "FFmpeg MJPEG encoder not available." : "FFmpeg PNG encoder not available.";
    return false;
  }

  AVCodecContext* ctx = avcodec_alloc_context3(encoder);
  if (!ctx) {
    out_error = "Failed to allocate image encoder context.";
    return false;
  }
  ctx->width = width;
  ctx->height = height;
  ctx->pix_fmt = dst_fmt;
  ctx->time_base = AVRational{1, 25};
  if (want_jpg) {
    ctx->flags |= AV_CODEC_FLAG_QSCALE;
    ctx->global_quality = FF_QP2LAMBDA * 2;  // High quality JPEG (~95%)
  }

  if (avcodec_open2(ctx, encoder, nullptr) < 0) {
    avcodec_free_context(&ctx);
    out_error = "Failed to open image encoder.";
    return false;
  }

  AVFrame* frame = av_frame_alloc();
  frame->format = dst_fmt;
  frame->width = width;
  frame->height = height;
  if (av_frame_get_buffer(frame, 0) < 0) {
    av_frame_free(&frame);
    avcodec_free_context(&ctx);
    out_error = "Failed to allocate image frame buffer.";
    return false;
  }

  SwsContext* sws = sws_getContext(width, height, src_fmt, width, height, dst_fmt,
                                   SWS_BILINEAR, nullptr, nullptr, nullptr);
  if (!sws) {
    av_frame_free(&frame);
    avcodec_free_context(&ctx);
    out_error = "Failed to initialize pixel format converter.";
    return false;
  }

  const uint8_t* src_planes[4] = {src_data, nullptr, nullptr, nullptr};
  int src_linesizes[4] = {src_stride, 0, 0, 0};
  sws_scale(sws, src_planes, src_linesizes, 0, height, frame->data, frame->linesize);
  sws_freeContext(sws);

  frame->pts = 0;
  AVPacket* pkt = av_packet_alloc();
  bool ok = false;

  if (avcodec_send_frame(ctx, frame) >= 0 && avcodec_send_frame(ctx, nullptr) >= 0) {
    if (avcodec_receive_packet(ctx, pkt) == 0) {
      std::FILE* fp = std::fopen(path.c_str(), "wb");
      if (!fp) {
        out_error = "Cannot open file for writing: " + path;
      } else {
        size_t written = std::fwrite(pkt->data, 1, static_cast<size_t>(pkt->size), fp);
        std::fclose(fp);
        if (written == static_cast<size_t>(pkt->size)) {
          ok = true;
        } else {
          out_error = "Short write while saving: " + path;
        }
      }
      av_packet_unref(pkt);
    } else {
      out_error = "Encoder did not emit image packet.";
    }
  } else {
    out_error = "Failed to encode image frame.";
  }

  av_packet_free(&pkt);
  av_frame_free(&frame);
  avcodec_free_context(&ctx);
  return ok;
}

}  // namespace

bool save_rgb_image(const RgbFrame& frame, const std::string& path, std::string& out_error) {
  if (frame.empty()) {
    out_error = "No restored image frame to save.";
    return false;
  }
  return encode_single_frame(frame.data.data(), frame.width * 3, frame.width, frame.height,
                             AV_PIX_FMT_RGB24, path, out_error);
}

bool save_mask_image(const MaskFrame& mask, const std::string& path, std::string& out_error) {
  if (mask.empty()) {
    out_error = "No mask available to save.";
    return false;
  }
  return encode_single_frame(mask.data.data(), mask.width, mask.width, mask.height,
                             AV_PIX_FMT_GRAY8, path, out_error);
}

}  // namespace clearview
