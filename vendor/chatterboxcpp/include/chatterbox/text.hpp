#pragma once

#include <string>
#include <filesystem>
#include <unordered_map>
#include <vector>

#include "chatterbox/types.hpp"

namespace chatterbox {

struct TextPreprocessingAssets {
  std::filesystem::path cangjie_path;
  std::filesystem::path chinese_segments_path;
  std::filesystem::path japanese_lexicon_path;
  std::filesystem::path hebrew_lexicon_path;
  std::filesystem::path russian_lexicon_path;
};

std::string normalize_punctuation(const std::string& text,
                                  PunctuationMode mode = PunctuationMode::English);
inline std::string punc_norm(const std::string& text,
                             PunctuationMode mode = PunctuationMode::English) {
  return normalize_punctuation(text, mode);
}
inline std::string punc_norm_turbo(const std::string& text) {
  return normalize_punctuation(text, PunctuationMode::Turbo);
}
inline std::string punc_norm_multilingual(const std::string& text) {
  return normalize_punctuation(text, PunctuationMode::Multilingual);
}

const std::unordered_map<std::string, std::string>& supported_languages();
// Access through supported_languages() after deferred initialization.
bool is_supported_language(const std::string& language_id);
bool is_kanji(const std::string& ch);
bool is_katakana(const std::string& ch);
std::string korean_normalize(const std::string& text);
std::string prepare_multilingual_text(const std::string& text,
                                      const std::string& language_id,
                                      const std::filesystem::path& cangjie_path = {});
std::string prepare_multilingual_text(const std::string& text,
                                      const std::string& language_id,
                                      const TextPreprocessingAssets& assets);

}  // namespace chatterbox
