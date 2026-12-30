#pragma once

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace clearview {

inline std::filesystem::path executable_dir() {
#if defined(__linux__)
  char buf[4096];
  ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (len > 0) {
    buf[len] = '\0';
    return std::filesystem::path(buf).parent_path();
  }
#endif
  return std::filesystem::current_path();
}

// Locate the ClearView repository root relative to the compiled binary (e.g. <root>/native/build/clearview).
inline std::filesystem::path repo_root_dir() {
  namespace fs = std::filesystem;
  fs::path cur = executable_dir();
  for (int depth = 0; depth < 5; ++depth) {
    if (fs::exists(cur / "pyproject.toml") || fs::exists(cur / "onnx_models") || fs::exists(cur / "configs")) {
      return cur;
    }
    if (!cur.has_parent_path() || cur.parent_path() == cur) break;
    cur = cur.parent_path();
  }
  return fs::current_path();
}

inline std::string resolve_default_model_path(const std::string& filename) {
  namespace fs = std::filesystem;
  const fs::path root_candidate = repo_root_dir() / "onnx_models" / filename;
  if (fs::exists(root_candidate)) return root_candidate.string();
  const fs::path cwd_candidate = fs::current_path() / "onnx_models" / filename;
  if (fs::exists(cwd_candidate)) return cwd_candidate.string();
  return root_candidate.string();
}

// Trim quotes/whitespace/newlines, decode file:// URIs, and expand leading '~/'.
// Pretrained censor detectors downloaded by scripts/download_models.py (checkpoints/detectors).
inline std::string resolve_detector_path(const std::string& filename) {
  return (repo_root_dir() / "checkpoints" / "detectors" / filename).string();
}

inline std::string normalize_media_uri(const std::string& raw) {
  size_t start = 0;
  size_t end = raw.size();
  while (start < end && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
  while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
  if (end - start >= 2 && ((raw[start] == '"' && raw[end - 1] == '"') ||
                           (raw[start] == '\'' && raw[end - 1] == '\''))) {
    ++start;
    --end;
  }
  std::string s = raw.substr(start, end - start);
  if (s.empty()) return s;

  // Convert file:///path/to/foo%20bar.mp4 -> /path/to/foo bar.mp4
  const std::string file_prefix = "file://";
  if (s.rfind(file_prefix, 0) == 0) {
    s = s.substr(file_prefix.size());
    if (s.rfind("localhost/", 0) == 0) {
      s = s.substr(9);
    }
    std::string decoded;
    decoded.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
      if (s[i] == '%' && i + 2 < s.size() &&
          std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
          std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
        char hex[3] = {s[i + 1], s[i + 2], '\0'};
        decoded.push_back(static_cast<char>(std::strtol(hex, nullptr, 16)));
        i += 2;
      } else {
        decoded.push_back(s[i]);
      }
    }
    s = std::move(decoded);
  }

  // Expand ~/...
  if (s[0] == '~' && (s.size() == 1 || s[1] == '/')) {
    if (const char* home = std::getenv("HOME")) {
      s = std::string(home) + s.substr(1);
    }
  }
  return s;
}

// Open a native Linux desktop file picker via zenity (GNOME/GTK) or kdialog (KDE) if installed.
inline std::string pick_file_dialog(const std::string& title, const std::string& filter_glob = "") {
#if defined(__linux__)
  std::string cmd;
  if (std::system("command -v zenity >/dev/null 2>&1") == 0) {
    cmd = "zenity --file-selection --title=\"" + title + "\"";
    if (!filter_glob.empty()) {
      cmd += " --file-filter=\"" + filter_glob + "\"";
    }
    cmd += " 2>/dev/null";
  } else if (std::system("command -v kdialog >/dev/null 2>&1") == 0) {
    cmd = "kdialog --getopenfilename . \"" + filter_glob + "\" --title \"" + title + "\" 2>/dev/null";
  } else {
    return "";
  }

  FILE* pipe = ::popen(cmd.c_str(), "r");
  if (!pipe) return "";
  char buffer[2048];
  std::string result;
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    result += buffer;
  }
  int rc = ::pclose(pipe);
  if (rc != 0) return "";
  return normalize_media_uri(result);
#else
  (void)title;
  (void)filter_glob;
  return "";
#endif
}

}  // namespace clearview
