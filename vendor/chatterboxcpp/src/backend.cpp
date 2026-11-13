#include "chatterbox/backend.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>

#include "chatterbox/json.hpp"

namespace chatterbox {
namespace {

std::string json_escape(const std::string& value) {
  std::ostringstream out;
  for (unsigned char c : value) {
    switch (c) {
      case '"':
        out << "\\\"";
        break;
      case '\\':
        out << "\\\\";
        break;
      case '\b':
        out << "\\b";
        break;
      case '\f':
        out << "\\f";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        if (c < 0x20) {
          out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
              << static_cast<int>(c) << std::dec;
        } else {
          out << static_cast<char>(c);
        }
        break;
    }
  }
  return out.str();
}

template <class Map, class Fn>
void write_map(std::ostream& out, const Map& map, Fn write_value) {
  out << "{\n";
  size_t index = 0;
  for (const auto& item : map) {
    out << "    \"" << json_escape(item.first) << "\": [";
    for (size_t i = 0; i < item.second.size(); ++i) {
      if (i) {
        out << ", ";
      }
      write_value(out, item.second[i]);
    }
    out << ']';
    if (++index != map.size()) {
      out << ',';
    }
    out << '\n';
  }
  out << "  }";
}

std::vector<float> float_array(const Json& json, const std::string& key) {
  std::vector<float> values;
  for (const Json& value : json.as_array()) {
    if (!value.is_number()) {
      throw Error("speaker embedding float array contains non-number: " + key);
    }
    values.push_back(static_cast<float>(value.as_number()));
  }
  return values;
}

std::vector<int64_t> int_array(const Json& json, const std::string& key) {
  std::vector<int64_t> values;
  for (const Json& value : json.as_array()) {
    if (!value.is_number()) {
      throw Error("speaker embedding integer array contains non-number: " + key);
    }
    values.push_back(static_cast<int64_t>(value.as_number()));
  }
  return values;
}

}  // namespace

std::vector<int64_t> drop_invalid_speech_tokens(const std::vector<int64_t>& tokens) {
  auto begin = tokens.begin();
  const auto sos = std::find(tokens.begin(), tokens.end(), kStartSpeechToken);
  if (sos != tokens.end()) {
    begin = std::next(sos);
  }

  auto end = tokens.end();
  const auto eos = std::find(begin, tokens.end(), kStopSpeechToken);
  if (eos != tokens.end()) {
    end = eos;
  }

  std::vector<int64_t> filtered;
  for (auto it = begin; it != end; ++it) {
    if (*it >= 0 && *it < kSpeechVocabSize) {
      filtered.push_back(*it);
    }
  }
  return filtered;
}

std::vector<int64_t> drop_invalid_tokens(const std::vector<int64_t>& tokens) {
  return drop_invalid_speech_tokens(tokens);
}

std::vector<int64_t> slice_speech_tokens(const std::vector<int64_t>& tokens) {
  auto begin = tokens.begin();
  const auto sos = std::find(tokens.begin(), tokens.end(), kStartSpeechToken);
  if (sos != tokens.end()) {
    begin = std::next(sos);
  }

  auto end = tokens.end();
  const auto eos = std::find(begin, tokens.end(), kStopSpeechToken);
  if (eos != tokens.end()) {
    end = eos;
  }

  return std::vector<int64_t>(begin, end);
}

Conditionals::Conditionals(const SpeakerEmbedding& speaker) {
  floats = speaker.floats;
  ints = speaker.ints;
  shapes = speaker.shapes;
}

Conditionals& Conditionals::to(const std::string&) {
  return *this;
}

void Conditionals::save(const std::filesystem::path& path) const {
  save_speaker_embedding(*this, path);
}

Conditionals Conditionals::load(const std::filesystem::path& path) {
  return Conditionals(load_speaker_embedding(path));
}

Conditionals Conditionals::load(const std::filesystem::path& path,
                                const std::string&) {
  return load(path);
}

void save_speaker_embedding(const SpeakerEmbedding& speaker,
                            const std::filesystem::path& path) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream out(path);
  if (!out) {
    throw Error("failed to write speaker embedding: " + path.string());
  }
  out << "{\n";
  out << "  \"format\": \"chatterboxcpp.speaker_embedding.v1\",\n";
  out << "  \"floats\": ";
  write_map(out, speaker.floats, [](std::ostream& stream, float value) {
    stream << std::setprecision(9) << value;
  });
  out << ",\n";
  out << "  \"ints\": ";
  write_map(out, speaker.ints, [](std::ostream& stream, int64_t value) {
    stream << value;
  });
  out << ",\n";
  out << "  \"shapes\": ";
  write_map(out, speaker.shapes, [](std::ostream& stream, int64_t value) {
    stream << value;
  });
  out << '\n';
  out << "}\n";
}

SpeakerEmbedding load_speaker_embedding(const std::filesystem::path& path) {
  if (!std::filesystem::exists(path)) {
    throw Error("speaker embedding does not exist: " + path.string());
  }
  const Json root = Json::parse_file(path.string());
  const Json* format = root.find("format");
  if (!format || !format->is_string() ||
      format->as_string() != "chatterboxcpp.speaker_embedding.v1") {
    throw Error("unsupported speaker embedding format: " + path.string());
  }

  SpeakerEmbedding speaker;
  for (const auto& item : root.at("floats").as_object()) {
    speaker.floats[item.first] = float_array(item.second, item.first);
  }
  for (const auto& item : root.at("ints").as_object()) {
    speaker.ints[item.first] = int_array(item.second, item.first);
  }
  for (const auto& item : root.at("shapes").as_object()) {
    speaker.shapes[item.first] = int_array(item.second, item.first);
  }
  return speaker;
}

}  // namespace chatterbox
