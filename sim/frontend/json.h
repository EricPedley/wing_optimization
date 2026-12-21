#pragma once

// json.h: the json::JsonObject interface of SimITL's
// tools/simitl-playback/json.h, parsed by nlohmann/json.
//
// SimITL's header is a minimal hand-rolled parser with no arrays, so a wing
// file with any array in it threw "json: unexpected character" and stopped
// wingsim at launch.  wingcfg.h (SimITL) and the frontend use this API
// (get / has / asNumber / asString / asVec3 / members / type), so this header
// keeps it and replaces only the parsing.  CMake puts sim/frontend, not
// simitl-playback, on the include path, so wingcfg.h's #include "json.h"
// resolves here too.

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "network/packets.h"

namespace json {

class JsonObject {
public:
  enum Type { Null, Number, String, Object, Bool, Array };

  Type   type         = Null;
  double numberValue  = 0.0;
  bool   boolValue    = false;
  std::string stringValue;
  std::vector<std::pair<std::string, JsonObject>> members;  // Object, in file order
  std::vector<JsonObject> elements;                         // Array

  bool has(const std::string& key) const {
    if (type != Object) return false;
    for (auto& m : members)
      if (m.first == key) return true;
    return false;
  }

  const JsonObject& get(const std::string& key) const {
    static const JsonObject kNull;
    if (type != Object) return kNull;
    for (auto& m : members)
      if (m.first == key) return m.second;
    return kNull;
  }

  void set(const std::string& key, JsonObject&& val) {
    members.emplace_back(key, std::move(val));
  }

  size_t size() const { return type == Array ? elements.size() : members.size(); }

  const JsonObject& at(size_t i) const {
    static const JsonObject kNull;
    return (type == Array && i < elements.size()) ? elements[i] : kNull;
  }

  // Booleans are not numbers: asNumber/asInt on true/false return the
  // default, as SimITL's parser did (it read booleans as null).
  double asNumber(double def = 0.0) const {
    return type == Number ? numberValue : def;
  }

  int asInt(int def = 0) const {
    return type == Number ? static_cast<int>(numberValue) : def;
  }

  bool asBool(bool def = false) const {
    return type == Bool ? boolValue : def;
  }

  std::string asString(const std::string& def = "") const {
    return type == String ? stringValue : def;
  }

  // {"x":..,"y":..,"z":..} or [x, y, z]
  Vec3F asVec3() const {
    Vec3F v{};
    if (type == Object) {
      v.x = static_cast<float>(get("x").asNumber(0.0));
      v.y = static_cast<float>(get("y").asNumber(0.0));
      v.z = static_cast<float>(get("z").asNumber(0.0));
    } else if (type == Array) {
      v.x = static_cast<float>(at(0).asNumber(0.0));
      v.y = static_cast<float>(at(1).asNumber(0.0));
      v.z = static_cast<float>(at(2).asNumber(0.0));
    }
    return v;
  }

  // {"x":..,"y":..,"z":..,"w":..} or [x, y, z, w]
  Vec4F asVec4() const {
    Vec4F v{};
    if (type == Object) {
      v.x = static_cast<float>(get("x").asNumber(0.0));
      v.y = static_cast<float>(get("y").asNumber(0.0));
      v.z = static_cast<float>(get("z").asNumber(0.0));
      v.w = static_cast<float>(get("w").asNumber(0.0));
    } else if (type == Array) {
      v.x = static_cast<float>(at(0).asNumber(0.0));
      v.y = static_cast<float>(at(1).asNumber(0.0));
      v.z = static_cast<float>(at(2).asNumber(0.0));
      v.w = static_cast<float>(at(3).asNumber(0.0));
    }
    return v;
  }
};

namespace detail {

// nlohmann::ordered_json keeps the file's key order, which `members` exposes.
inline JsonObject convert(const nlohmann::ordered_json& n) {
  JsonObject o;
  switch (n.type()) {
    case nlohmann::ordered_json::value_t::object:
      o.type = JsonObject::Object;
      o.members.reserve(n.size());
      for (auto it = n.begin(); it != n.end(); ++it)
        o.members.emplace_back(it.key(), convert(it.value()));
      break;
    case nlohmann::ordered_json::value_t::array:
      o.type = JsonObject::Array;
      o.elements.reserve(n.size());
      for (auto& e : n) o.elements.push_back(convert(e));
      break;
    case nlohmann::ordered_json::value_t::string:
      o.type = JsonObject::String;
      o.stringValue = n.get<std::string>();
      break;
    case nlohmann::ordered_json::value_t::boolean:
      o.type = JsonObject::Bool;
      o.boolValue = n.get<bool>();
      break;
    case nlohmann::ordered_json::value_t::number_integer:
    case nlohmann::ordered_json::value_t::number_unsigned:
    case nlohmann::ordered_json::value_t::number_float:
      o.type = JsonObject::Number;
      o.numberValue = n.get<double>();
      break;
    default:  // null, discarded, binary
      break;
  }
  return o;
}

inline JsonObject parseRoot(const std::string& text, const std::string& where) {
  nlohmann::ordered_json n;
  try {
    n = nlohmann::ordered_json::parse(text);
  } catch (const nlohmann::json::parse_error& e) {
    throw std::runtime_error("json: " + where + ": " + e.what());
  }
  if (!n.is_object())
    throw std::runtime_error("json: " + where + ": expected a top-level object");
  return convert(n);
}

}  // namespace detail

inline std::string readFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

inline JsonObject parseFile(const std::string& path) {
  return detail::parseRoot(readFile(path), path);
}

inline JsonObject parseString(const std::string& input) {
  return detail::parseRoot(input, "<string>");
}

}  // namespace json

inline void writeJsonValue(std::ostream& os, double val, int precision = 16) {
  os.precision(precision);
  os << val;
}

inline void writeVec3Json(std::ostream& os, const Vec3F& v) {
  os << "[" << v.x << ", " << v.y << ", " << v.z << "]";
}

inline void writeVec4Json(std::ostream& os, const Vec4F& v) {
  os << "[" << v.x << ", " << v.y << ", " << v.z << ", " << v.w << "]";
}
