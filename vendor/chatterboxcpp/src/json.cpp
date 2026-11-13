#include "chatterbox/json.hpp"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace chatterbox {
namespace {

class Parser {
 public:
  explicit Parser(const std::string& input) : input_(input) {}

  Json parse() {
    skip_ws();
    Json value = parse_value();
    skip_ws();
    if (pos_ != input_.size()) {
      fail("unexpected trailing input");
    }
    return value;
  }

 private:
  const std::string& input_;
  size_t pos_ = 0;

  [[noreturn]] void fail(const std::string& message) const {
    throw std::runtime_error("JSON parse error at byte " + std::to_string(pos_) +
                             ": " + message);
  }

  char peek() const {
    if (pos_ >= input_.size()) {
      return '\0';
    }
    return input_[pos_];
  }

  char get() {
    if (pos_ >= input_.size()) {
      fail("unexpected end of input");
    }
    return input_[pos_++];
  }

  void skip_ws() {
    while (pos_ < input_.size() &&
           std::isspace(static_cast<unsigned char>(input_[pos_]))) {
      ++pos_;
    }
  }

  bool consume(char expected) {
    if (peek() == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  void expect(char expected) {
    if (!consume(expected)) {
      fail(std::string("expected '") + expected + "'");
    }
  }

  Json parse_value() {
    skip_ws();
    switch (peek()) {
      case 'n':
        return parse_null();
      case 't':
      case 'f':
        return parse_bool();
      case '"':
        return Json(parse_string());
      case '[':
        return parse_array();
      case '{':
        return parse_object();
      default:
        if (peek() == '-' || std::isdigit(static_cast<unsigned char>(peek()))) {
          return parse_number();
        }
        fail("expected JSON value");
    }
  }

  Json parse_null() {
    if (input_.compare(pos_, 4, "null") != 0) {
      fail("invalid null literal");
    }
    pos_ += 4;
    return Json(nullptr);
  }

  Json parse_bool() {
    if (input_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      return Json(true);
    }
    if (input_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      return Json(false);
    }
    fail("invalid boolean literal");
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
      out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
      out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  }

  uint32_t parse_hex4() {
    uint32_t value = 0;
    for (int i = 0; i < 4; ++i) {
      char c = get();
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value += static_cast<uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value += static_cast<uint32_t>(10 + c - 'a');
      } else if (c >= 'A' && c <= 'F') {
        value += static_cast<uint32_t>(10 + c - 'A');
      } else {
        fail("invalid unicode escape");
      }
    }
    return value;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (true) {
      char c = get();
      if (c == '"') {
        break;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        fail("control character in string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }

      char esc = get();
      switch (esc) {
        case '"':
        case '\\':
        case '/':
          out.push_back(esc);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          uint32_t cp = parse_hex4();
          if (cp >= 0xd800 && cp <= 0xdbff) {
            if (get() != '\\' || get() != 'u') {
              fail("expected low surrogate");
            }
            uint32_t low = parse_hex4();
            if (low < 0xdc00 || low > 0xdfff) {
              fail("invalid low surrogate");
            }
            cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
          }
          append_utf8(out, cp);
          break;
        }
        default:
          fail("invalid string escape");
      }
    }
    return out;
  }

  Json parse_number() {
    size_t start = pos_;
    consume('-');
    if (consume('0')) {
      // no-op
    } else {
      if (!std::isdigit(static_cast<unsigned char>(peek()))) {
        fail("invalid number");
      }
      while (std::isdigit(static_cast<unsigned char>(peek()))) {
        ++pos_;
      }
    }
    if (consume('.')) {
      if (!std::isdigit(static_cast<unsigned char>(peek()))) {
        fail("invalid fractional number");
      }
      while (std::isdigit(static_cast<unsigned char>(peek()))) {
        ++pos_;
      }
    }
    if (peek() == 'e' || peek() == 'E') {
      ++pos_;
      if (peek() == '+' || peek() == '-') {
        ++pos_;
      }
      if (!std::isdigit(static_cast<unsigned char>(peek()))) {
        fail("invalid exponent");
      }
      while (std::isdigit(static_cast<unsigned char>(peek()))) {
        ++pos_;
      }
    }
    return Json(std::stod(input_.substr(start, pos_ - start)));
  }

  Json parse_array() {
    expect('[');
    Json::Array values;
    skip_ws();
    if (consume(']')) {
      return Json(values);
    }
    while (true) {
      values.push_back(parse_value());
      skip_ws();
      if (consume(']')) {
        break;
      }
      expect(',');
    }
    return Json(values);
  }

  Json parse_object() {
    expect('{');
    Json::Object values;
    skip_ws();
    if (consume('}')) {
      return Json(values);
    }
    while (true) {
      skip_ws();
      if (peek() != '"') {
        fail("expected object key");
      }
      std::string key = parse_string();
      skip_ws();
      expect(':');
      values.emplace(std::move(key), parse_value());
      skip_ws();
      if (consume('}')) {
        break;
      }
      expect(',');
    }
    return Json(values);
  }
};

}  // namespace

Json::Json() : value_(nullptr) {}
Json::Json(Value value) : value_(std::move(value)) {}

bool Json::is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
bool Json::is_bool() const { return std::holds_alternative<bool>(value_); }
bool Json::is_number() const { return std::holds_alternative<double>(value_); }
bool Json::is_string() const { return std::holds_alternative<std::string>(value_); }
bool Json::is_array() const { return std::holds_alternative<Array>(value_); }
bool Json::is_object() const { return std::holds_alternative<Object>(value_); }

bool Json::as_bool() const { return std::get<bool>(value_); }
double Json::as_number() const { return std::get<double>(value_); }
const std::string& Json::as_string() const { return std::get<std::string>(value_); }
const Json::Array& Json::as_array() const { return std::get<Array>(value_); }
const Json::Object& Json::as_object() const { return std::get<Object>(value_); }

const Json& Json::at(const std::string& key) const {
  const auto& object = as_object();
  auto it = object.find(key);
  if (it == object.end()) {
    throw std::out_of_range("missing JSON key: " + key);
  }
  return it->second;
}

const Json& Json::at(size_t index) const {
  const auto& array = as_array();
  if (index >= array.size()) {
    throw std::out_of_range("JSON array index out of range");
  }
  return array[index];
}

const Json* Json::find(const std::string& key) const {
  if (!is_object()) {
    return nullptr;
  }
  const auto& object = as_object();
  auto it = object.find(key);
  return it == object.end() ? nullptr : &it->second;
}

Json Json::parse(const std::string& input) {
  return Parser(input).parse();
}

Json Json::parse_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to open JSON file: " + path);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse(ss.str());
}

}  // namespace chatterbox
