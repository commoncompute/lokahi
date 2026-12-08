#pragma once

#include "vision.h"

namespace lokahi {

bool is_glm_ocr_vision(const Json& config);
std::unique_ptr<VisionEncoder> make_glm_ocr_vision_cpu(const std::string& directory, const Json& config,
                                                     unsigned threads);

}  // namespace lokahi
