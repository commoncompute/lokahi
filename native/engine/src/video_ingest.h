// Bounded local movie ingest on Apple Silicon. Frames are in presentation order.
#pragma once

#include "vision.h"

namespace lokahi {

struct MovieFrame {
  Image image;
  double seconds;
};

std::vector<MovieFrame> read_movie(const std::string& path, size_t max_frames, size_t max_pixels, int sample_fps);

}  // namespace lokahi
