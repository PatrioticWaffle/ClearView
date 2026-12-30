#pragma once

#include <string>
#include <utility>
#include <vector>

namespace clearview {

// A direct media stream found behind a video-site page link, with the HTTP headers the site expects.
struct ResolvedStream {
  std::string url;
  std::string title;
  bool is_live = false;
  std::vector<std::pair<std::string, std::string>> headers;  // name, value
};

// True for http(s) links whose path doesn't end in a media extension FFmpeg can open directly.
bool is_page_url(const std::string& uri);

// Runs `scripts/clearview-python.sh -m media_restorer.url_input --resolve <url>` (yt-dlp) and parses
// its output. Returns false with out_error set if the helper is missing or yt-dlp fails.
bool resolve_page_url(const std::string& url, ResolvedStream& out, std::string& out_error);

}  // namespace clearview
