#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <vector>

namespace clearview {

struct RgbFrame {
  int width = 0;
  int height = 0;
  int64_t pts_ms = 0;
  uint64_t frame_index = 0;
  std::vector<uint8_t> data;  // Interleaved RGB24 (width * height * 3)

  bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
};

struct MaskFrame {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> data;  // Gray8 {0, 255} (width * height)

  bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
};

struct StageTimingsMs {
  double decode_ms = 0.0;
  double segment_ms = 0.0;
  double inpaint_ms = 0.0;
  double upscale_ms = 0.0;
  double total_ms = 0.0;
};

struct ProcessedFrame {
  RgbFrame original;
  RgbFrame restored;
  MaskFrame mask;
  StageTimingsMs timings;
};

// Bounded thread-safe queue designed to keep RAM usage strictly capped on 16 GB unified memory.
template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t capacity = 3) : capacity_(capacity) {}

  bool push(T item, bool drop_oldest_if_full = false) {
    std::unique_lock<std::mutex> lock(mu_);
    if (closed_) return false;
    if (drop_oldest_if_full) {
      while (queue_.size() >= capacity_) {
        queue_.pop_front();
      }
    } else {
      cv_not_full_.wait(lock, [this] { return closed_ || queue_.size() < capacity_; });
      if (closed_) return false;
    }
    queue_.push_back(std::move(item));
    cv_not_empty_.notify_one();
    return true;
  }

  std::optional<T> pop() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_not_empty_.wait(lock, [this] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) return std::nullopt;
    T item = std::move(queue_.front());
    queue_.pop_front();
    cv_not_full_.notify_one();
    return item;
  }

  // Non-blocking pop that drains to the newest item (ideal for live UI display).
  std::optional<T> try_pop_latest() {
    std::lock_guard<std::mutex> lock(mu_);
    if (queue_.empty()) return std::nullopt;
    while (queue_.size() > 1) {
      queue_.pop_front();
    }
    T item = std::move(queue_.front());
    queue_.pop_front();
    cv_not_full_.notify_all();
    return item;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    queue_.clear();
    cv_not_full_.notify_all();
  }

  void close() {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    cv_not_empty_.notify_all();
    cv_not_full_.notify_all();
  }

  void reopen() {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = false;
  }

 private:
  size_t capacity_;
  std::deque<T> queue_;
  std::mutex mu_;
  std::condition_variable cv_not_empty_;
  std::condition_variable cv_not_full_;
  bool closed_ = false;
};

}  // namespace clearview
