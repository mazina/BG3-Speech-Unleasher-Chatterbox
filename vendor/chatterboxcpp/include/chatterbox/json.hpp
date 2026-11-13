#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace chatterbox {

class Json {
 public:
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json>;
  using Value = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

  Json();
  explicit Json(Value value);

  bool is_null() const;
  bool is_bool() const;
  bool is_number() const;
  bool is_string() const;
  bool is_array() const;
  bool is_object() const;

  bool as_bool() const;
  double as_number() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;

  const Json& at(const std::string& key) const;
  const Json& at(size_t index) const;
  const Json* find(const std::string& key) const;

  static Json parse(const std::string& input);
  static Json parse_file(const std::string& path);

 private:
  Value value_;
};

}  // namespace chatterbox
