#pragma once

#include <string>

#include "core/frame.hpp"

namespace clearview {

// Save an RGB24 frame as PNG or JPEG (determined by file extension; defaults to PNG) via libavcodec.
bool save_rgb_image(const RgbFrame& frame, const std::string& path, std::string& out_error);

// Save a Gray8 mask frame as PNG via libavcodec.
bool save_mask_image(const MaskFrame& mask, const std::string& path, std::string& out_error);

}  // namespace clearview
