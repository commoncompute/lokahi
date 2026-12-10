#pragma once

#include <cstdio>
#include <sstream>
#include <string>

#include "model.h"

namespace lokahi {

inline std::string json_string(const std::string& text) {
  std::string out = "\"";
  for (unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
          out += buffer;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out + "\"";
}

inline std::string json_sections(const Profiler& profiler) {
  std::ostringstream out;
  out << "[";
  bool first = true;
  for (const ProfileSection& section : profiler.sections()) {
    out << (first ? "" : ",") << "{\"name\":" << json_string(section.name) << ",\"seconds\":" << section.seconds
        << ",\"calls\":" << section.calls << ",\"bytes\":" << section.bytes
        << ",\"bytes_complete\":" << (section.bytes_complete ? "true" : "false") << "}";
    first = false;
  }
  out << "]";
  return out.str();
}

}  // namespace lokahi
