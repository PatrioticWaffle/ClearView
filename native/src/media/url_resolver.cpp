#include "media/url_resolver.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <sstream>

#include "core/paths.hpp"

#if defined(__linux__)
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

namespace clearview {

namespace {

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

#if defined(__linux__)
// Run argv (no shell) and capture stdout and stderr separately. Kills the child after timeout_ms.
bool run_capture(const std::vector<std::string>& argv, int timeout_ms, std::string& out, std::string& err,
                 int& exit_code) {
  int out_pipe[2];
  int err_pipe[2];
  if (::pipe(out_pipe) != 0) return false;
  if (::pipe(err_pipe) != 0) {
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    return false;
  }
  pid_t pid = ::fork();
  if (pid < 0) {
    for (int fd : {out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) ::close(fd);
    return false;
  }
  if (pid == 0) {
    ::dup2(out_pipe[1], STDOUT_FILENO);
    ::dup2(err_pipe[1], STDERR_FILENO);
    for (int fd : {out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) ::close(fd);
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    ::execv(args[0], args.data());
    ::_exit(127);
  }
  ::close(out_pipe[1]);
  ::close(err_pipe[1]);

  timespec start{};
  ::clock_gettime(CLOCK_MONOTONIC, &start);
  pollfd fds[2] = {{out_pipe[0], POLLIN, 0}, {err_pipe[0], POLLIN, 0}};
  int open_fds = 2;
  bool timed_out = false;
  char buf[4096];
  while (open_fds > 0) {
    timespec now{};
    ::clock_gettime(CLOCK_MONOTONIC, &now);
    long elapsed = (now.tv_sec - start.tv_sec) * 1000 + (now.tv_nsec - start.tv_nsec) / 1000000;
    if (elapsed >= timeout_ms) {
      timed_out = true;
      break;
    }
    if (::poll(fds, 2, static_cast<int>(timeout_ms - elapsed)) <= 0) continue;
    for (int i = 0; i < 2; ++i) {
      if (fds[i].fd < 0 || !(fds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
      ssize_t n = ::read(fds[i].fd, buf, sizeof(buf));
      if (n > 0) {
        (i == 0 ? out : err).append(buf, static_cast<size_t>(n));
      } else {
        ::close(fds[i].fd);
        fds[i].fd = -1;
        --open_fds;
      }
    }
  }
  for (auto& f : fds) {
    if (f.fd >= 0) ::close(f.fd);
  }
  if (timed_out) ::kill(pid, SIGKILL);
  int status = 0;
  ::waitpid(pid, &status, 0);
  exit_code = timed_out ? -1 : (WIFEXITED(status) ? WEXITSTATUS(status) : -1);
  return true;
}
#endif

}  // namespace

bool is_page_url(const std::string& uri) {
  const std::string l = lower(uri);
  if (l.rfind("http://", 0) != 0 && l.rfind("https://", 0) != 0) return false;
  std::string path = l.substr(l.find("//") + 2);
  path = path.substr(0, path.find_first_of("?#"));
  auto slash = path.find('/');
  path = slash == std::string::npos ? "" : path.substr(slash);
  auto dot = path.find_last_of('.');
  if (dot == std::string::npos || path.find('/', dot) != std::string::npos) return true;
  static const char* kDirect[] = {".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".flv", ".ts",
                                  ".m3u8", ".mpd", ".png", ".jpg", ".jpeg", ".webp", ".bmp"};
  const std::string ext = path.substr(dot);
  return std::none_of(std::begin(kDirect), std::end(kDirect), [&](const char* e) { return ext == e; });
}

bool resolve_page_url(const std::string& url, ResolvedStream& out, std::string& out_error) {
#if defined(__linux__)
  namespace fs = std::filesystem;
  const fs::path helper = repo_root_dir() / "scripts" / "clearview-python.sh";
  if (!fs::exists(helper)) {
    out_error = "Page links need yt-dlp via " + helper.string() + " (run scripts/setup.sh).";
    return false;
  }
  std::string so, se;
  int code = 0;
  const std::vector<std::string> argv = {"/bin/bash", helper.string(), "-m", "media_restorer.url_input",
                                         "--resolve", url};
  if (!run_capture(argv, 60000, so, se, code)) {
    out_error = "Could not start the yt-dlp helper.";
    return false;
  }
  if (code != 0) {
    std::string msg = se;
    auto pos = msg.rfind("ERROR\t");
    if (pos != std::string::npos) msg = msg.substr(pos + 6);
    while (!msg.empty() && std::isspace(static_cast<unsigned char>(msg.back()))) msg.pop_back();
    if (code == -1) msg = "timed out after 60 s";
    out_error = "yt-dlp could not resolve the link: " + (msg.empty() ? "exit code " + std::to_string(code) : msg);
    return false;
  }

  out = ResolvedStream{};
  std::istringstream lines(so);
  std::string line;
  while (std::getline(lines, line)) {
    auto t1 = line.find('\t');
    if (t1 == std::string::npos) continue;
    const std::string key = line.substr(0, t1);
    const std::string rest = line.substr(t1 + 1);
    if (key == "URL") {
      out.url = rest;
    } else if (key == "TITLE") {
      out.title = rest;
    } else if (key == "LIVE") {
      out.is_live = rest == "1";
    } else if (key == "HEADER") {
      auto t2 = rest.find('\t');
      if (t2 != std::string::npos) out.headers.emplace_back(rest.substr(0, t2), rest.substr(t2 + 1));
    }
  }
  if (out.url.empty()) {
    out_error = "yt-dlp returned no stream URL.";
    return false;
  }
  return true;
#else
  (void)url;
  (void)out;
  out_error = "Page links are only supported on Linux.";
  return false;
#endif
}

}  // namespace clearview
