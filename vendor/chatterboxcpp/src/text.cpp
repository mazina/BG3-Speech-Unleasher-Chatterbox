#include "chatterbox/text.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <unordered_map>

#include "chatterbox/json.hpp"

#ifdef CHATTERBOXCPP_WITH_ICU
#include <unicode/normalizer2.h>
#include <unicode/ustring.h>
#endif

namespace chatterbox {
namespace {

void replace_all(std::string& text, const std::string& from, const std::string& to) {
  if (from.empty()) {
    return;
  }
  size_t pos = 0;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    text.replace(pos, from.size(), to);
    pos += to.size();
  }
}

std::string collapse_spaces(const std::string& input) {
  std::istringstream iss(input);
  std::string word;
  std::string out;
  while (iss >> word) {
    if (!out.empty()) {
      out.push_back(' ');
    }
    out += word;
  }
  return out;
}

std::string trim_ascii_spaces(const std::string& input) {
  const size_t start = input.find_first_not_of(" \t\n\r\f\v");
  if (start == std::string::npos) {
    return {};
  }
  const size_t end = input.find_last_not_of(" \t\n\r\f\v");
  return input.substr(start, end - start + 1);
}

bool ends_with_any(const std::string& text, const std::vector<std::string>& suffixes) {
  return std::any_of(suffixes.begin(), suffixes.end(), [&](const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
  });
}

size_t utf8_char_len(unsigned char c) {
  if ((c & 0x80) == 0) return 1;
  if ((c & 0xe0) == 0xc0) return 2;
  if ((c & 0xf0) == 0xe0) return 3;
  if ((c & 0xf8) == 0xf0) return 4;
  return 1;
}

uint32_t utf8_codepoint(const std::string& s) {
  const auto b0 = static_cast<unsigned char>(s[0]);
  if (b0 < 0x80) return b0;
  if ((b0 & 0xe0) == 0xc0 && s.size() >= 2) {
    return ((b0 & 0x1f) << 6) | (static_cast<unsigned char>(s[1]) & 0x3f);
  }
  if ((b0 & 0xf0) == 0xe0 && s.size() >= 3) {
    return ((b0 & 0x0f) << 12) |
           ((static_cast<unsigned char>(s[1]) & 0x3f) << 6) |
           (static_cast<unsigned char>(s[2]) & 0x3f);
  }
  if ((b0 & 0xf8) == 0xf0 && s.size() >= 4) {
    return ((b0 & 0x07) << 18) |
           ((static_cast<unsigned char>(s[1]) & 0x3f) << 12) |
           ((static_cast<unsigned char>(s[2]) & 0x3f) << 6) |
           (static_cast<unsigned char>(s[3]) & 0x3f);
  }
  return b0;
}

std::string utf8_from_codepoint(uint32_t cp) {
  std::string out;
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
  return out;
}

std::vector<std::string> utf8_chars(const std::string& text) {
  std::vector<std::string> chars;
  for (size_t i = 0; i < text.size();) {
    size_t len = std::min(utf8_char_len(static_cast<unsigned char>(text[i])), text.size() - i);
    chars.push_back(text.substr(i, len));
    i += len;
  }
  return chars;
}

std::string to_lower_ascii(std::string value) {
  for (char& c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return value;
}

#ifdef CHATTERBOXCPP_WITH_ICU
void throw_icu_error(const std::string& operation, UErrorCode status) {
  throw Error(operation + " failed: " + u_errorName(status));
}

std::vector<UChar> utf8_to_uchar(const std::string& text) {
  UErrorCode status = U_ZERO_ERROR;
  int32_t length = 0;
  u_strFromUTF8(nullptr, 0, &length, text.data(), static_cast<int32_t>(text.size()), &status);
  if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
    throw_icu_error("UTF-8 conversion", status);
  }

  std::vector<UChar> out(static_cast<size_t>(length));
  status = U_ZERO_ERROR;
  u_strFromUTF8(out.data(), length, nullptr, text.data(), static_cast<int32_t>(text.size()),
                &status);
  if (U_FAILURE(status)) {
    throw_icu_error("UTF-8 conversion", status);
  }
  return out;
}

std::vector<UChar> icu_lower(const std::vector<UChar>& text) {
  UErrorCode status = U_ZERO_ERROR;
  const auto* src = text.empty() ? nullptr : text.data();
  const int32_t src_len = static_cast<int32_t>(text.size());
  int32_t length = u_strToLower(nullptr, 0, src, src_len, "", &status);
  if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
    throw_icu_error("Unicode lowercase", status);
  }

  std::vector<UChar> out(static_cast<size_t>(length));
  status = U_ZERO_ERROR;
  u_strToLower(out.data(), length, src, src_len, "", &status);
  if (U_FAILURE(status)) {
    throw_icu_error("Unicode lowercase", status);
  }
  return out;
}

std::vector<UChar> icu_nfkd(const std::vector<UChar>& text) {
  UErrorCode status = U_ZERO_ERROR;
  const UNormalizer2* normalizer = unorm2_getNFKDInstance(&status);
  if (U_FAILURE(status)) {
    throw_icu_error("NFKD normalizer lookup", status);
  }

  const auto* src = text.empty() ? nullptr : text.data();
  const int32_t src_len = static_cast<int32_t>(text.size());
  status = U_ZERO_ERROR;
  int32_t length = unorm2_normalize(normalizer, src, src_len, nullptr, 0, &status);
  if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
    throw_icu_error("NFKD normalization", status);
  }

  std::vector<UChar> out(static_cast<size_t>(length));
  status = U_ZERO_ERROR;
  unorm2_normalize(normalizer, src, src_len, out.data(), length, &status);
  if (U_FAILURE(status)) {
    throw_icu_error("NFKD normalization", status);
  }
  return out;
}

std::string uchar_to_utf8(const std::vector<UChar>& text) {
  UErrorCode status = U_ZERO_ERROR;
  const auto* src = text.empty() ? nullptr : text.data();
  const int32_t src_len = static_cast<int32_t>(text.size());
  int32_t length = 0;
  u_strToUTF8(nullptr, 0, &length, src, src_len, &status);
  if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
    throw_icu_error("UTF-8 conversion", status);
  }

  std::string out(static_cast<size_t>(length), '\0');
  status = U_ZERO_ERROR;
  u_strToUTF8(out.data(), length, nullptr, src, src_len, &status);
  if (U_FAILURE(status)) {
    throw_icu_error("UTF-8 conversion", status);
  }
  return out;
}

std::string unicode_lower_nfkd(const std::string& text) {
  return uchar_to_utf8(icu_nfkd(icu_lower(utf8_to_uchar(text))));
}
#else
std::string unicode_lower_nfkd(const std::string& text) {
  return to_lower_ascii(text);
}
#endif

struct CangjieMap {
  std::unordered_map<std::string, std::string> word_to_code;
  std::unordered_map<std::string, std::vector<std::string>> code_to_words;
};

using Lexicon = std::vector<std::pair<std::string, std::string>>;

bool starts_with_at(const std::string& text, size_t pos, const std::string& prefix) {
  return pos + prefix.size() <= text.size() &&
         text.compare(pos, prefix.size(), prefix) == 0;
}

Lexicon load_lexicon(const std::filesystem::path& path) {
  Lexicon lexicon;
  if (path.empty() || !std::filesystem::exists(path)) {
    return lexicon;
  }

  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const size_t tab = line.find('\t');
    if (tab == std::string::npos || tab == 0) {
      continue;
    }
    std::string key = unicode_lower_nfkd(line.substr(0, tab));
    std::string value = line.substr(tab + 1);
    if (!key.empty()) {
      lexicon.emplace_back(std::move(key), std::move(value));
    }
  }
  std::sort(lexicon.begin(), lexicon.end(), [](const auto& a, const auto& b) {
    return a.first.size() > b.first.size();
  });
  return lexicon;
}

std::string apply_lexicon(const std::string& text, const std::filesystem::path& path) {
  const Lexicon lexicon = load_lexicon(path);
  if (lexicon.empty()) {
    return text;
  }

  std::string out;
  for (size_t pos = 0; pos < text.size();) {
    const auto match = std::find_if(lexicon.begin(), lexicon.end(), [&](const auto& entry) {
      return starts_with_at(text, pos, entry.first);
    });
    if (match != lexicon.end()) {
      out += match->second;
      pos += match->first.size();
      continue;
    }

    const size_t len =
        std::min(utf8_char_len(static_cast<unsigned char>(text[pos])), text.size() - pos);
    out += text.substr(pos, len);
    pos += len;
  }
  return out;
}

std::vector<std::string> load_word_list(const std::filesystem::path& path) {
  std::vector<std::string> words;
  if (path.empty() || !std::filesystem::exists(path)) {
    return words;
  }

  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const size_t tab = line.find('\t');
    std::string word = unicode_lower_nfkd(line.substr(0, tab));
    if (!word.empty()) {
      words.push_back(std::move(word));
    }
  }
  std::sort(words.begin(), words.end(), [](const auto& a, const auto& b) {
    return a.size() > b.size();
  });
  return words;
}

std::string segment_with_word_list(const std::string& text, const std::filesystem::path& path) {
  const std::vector<std::string> words = load_word_list(path);
  if (words.empty()) {
    return text;
  }

  std::vector<std::string> segments;
  for (size_t pos = 0; pos < text.size();) {
    const auto match = std::find_if(words.begin(), words.end(), [&](const auto& word) {
      return starts_with_at(text, pos, word);
    });
    if (match != words.end()) {
      segments.push_back(*match);
      pos += match->size();
      continue;
    }

    const size_t len =
        std::min(utf8_char_len(static_cast<unsigned char>(text[pos])), text.size() - pos);
    segments.push_back(text.substr(pos, len));
    pos += len;
  }

  std::string out;
  for (size_t i = 0; i < segments.size(); ++i) {
    if (i > 0) {
      out.push_back(' ');
    }
    out += segments[i];
  }
  return out;
}

CangjieMap load_cangjie(const std::filesystem::path& path) {
  CangjieMap map;
  if (path.empty() || !std::filesystem::exists(path)) {
    return map;
  }

  const Json root = Json::parse_file(path.string());
  for (const Json& entry : root.as_array()) {
    const std::string line = entry.as_string();
    const size_t tab = line.find('\t');
    if (tab == std::string::npos) {
      continue;
    }
    const std::string word = line.substr(0, tab);
    const size_t next = line.find('\t', tab + 1);
    const std::string code = line.substr(tab + 1, next == std::string::npos ? next : next - tab - 1);
    map.word_to_code[word] = code;
    map.code_to_words[code].push_back(word);
  }
  return map;
}

std::string cangjie_encode(const std::string& text, const std::filesystem::path& path) {
  const auto map = load_cangjie(path);
  if (map.word_to_code.empty()) {
    return text;
  }

  std::string out;
  for (const std::string& ch : utf8_chars(text)) {
    auto it = map.word_to_code.find(ch);
    if (it == map.word_to_code.end()) {
      out += ch;
      continue;
    }
    std::string code = it->second;
    const auto words = map.code_to_words.find(code);
    if (words != map.code_to_words.end()) {
      const auto index = std::find(words->second.begin(), words->second.end(), ch);
      if (index != words->second.end() && index != words->second.begin()) {
        code += std::to_string(std::distance(words->second.begin(), index));
      }
    }
    for (char c : code) {
      out += "[cj_";
      out.push_back(c);
      out += "]";
    }
    out += "[cj_.]";
  }
  return out;
}

std::string korean_decompose(const std::string& text) {
  std::string out;
  for (const std::string& ch : utf8_chars(text)) {
    const uint32_t cp = utf8_codepoint(ch);
    if (cp < 0xac00 || cp > 0xd7af) {
      out += ch;
      continue;
    }
    const uint32_t base = cp - 0xac00;
    const uint32_t initial = 0x1100 + base / (21 * 28);
    const uint32_t medial = 0x1161 + (base % (21 * 28)) / 28;
    const uint32_t final = base % 28;
    out += utf8_from_codepoint(initial);
    out += utf8_from_codepoint(medial);
    if (final > 0) {
      out += utf8_from_codepoint(0x11a7 + final);
    }
  }
  return out;
}

}  // namespace

std::string normalize_punctuation(const std::string& raw, PunctuationMode mode) {
  if (raw.empty()) {
    return "You need to add some text for me to talk.";
  }

  std::string text = raw;
  if (!text.empty() && text[0] >= 'a' && text[0] <= 'z') {
    text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
  }

  text = collapse_spaces(text);

  if (mode != PunctuationMode::Turbo) {
    replace_all(text, "...", ", ");
    replace_all(text, " - ", ", ");
    replace_all(text, ";", ", ");
  }

  replace_all(text, "\xE2\x80\xA6", ", ");  // ellipsis
  replace_all(text, ":", ",");
  replace_all(text, "\xE2\x80\x94", "-");   // em dash
  replace_all(text, "\xE2\x80\x93", "-");   // en dash
  replace_all(text, " ,", ",");
  replace_all(text, "\xE2\x80\x9C", "\"");  // left double quote
  replace_all(text, "\xE2\x80\x9D", "\"");  // right double quote
  replace_all(text, "\xE2\x80\x98", "'");   // left single quote
  replace_all(text, "\xE2\x80\x99", "'");   // right single quote

  while (!text.empty() && text.back() == ' ') {
    text.pop_back();
  }

  std::vector<std::string> sentence_enders = {".", "!", "?", "-", ","};
  if (mode == PunctuationMode::Multilingual) {
    sentence_enders.insert(sentence_enders.end(), {
      "\xE3\x80\x81",  // ideographic comma
      "\xEF\xBC\x8C",  // fullwidth comma
      "\xE3\x80\x82",  // ideographic full stop
      "\xEF\xBC\x9F",  // fullwidth question mark
      "\xEF\xBC\x81",  // fullwidth exclamation mark
    });
  }

  if (!ends_with_any(text, sentence_enders)) {
    text.push_back('.');
  }
  return text;
}

const std::unordered_map<std::string, std::string>& supported_languages() {
  static const std::unordered_map<std::string, std::string> languages = {
      {"ar", "Arabic"},     {"da", "Danish"},     {"de", "German"},
      {"el", "Greek"},      {"en", "English"},    {"es", "Spanish"},
      {"fi", "Finnish"},    {"fr", "French"},     {"he", "Hebrew"},
      {"hi", "Hindi"},      {"it", "Italian"},    {"ja", "Japanese"},
      {"ko", "Korean"},     {"ms", "Malay"},      {"nl", "Dutch"},
      {"no", "Norwegian"},  {"pl", "Polish"},     {"pt", "Portuguese"},
      {"ru", "Russian"},    {"sv", "Swedish"},    {"sw", "Swahili"},
      {"tr", "Turkish"},    {"zh", "Chinese"},
  };
  return languages;
}

bool is_supported_language(const std::string& language_id) {
  return supported_languages().find(language_id) != supported_languages().end();
}

bool is_kanji(const std::string& ch) {
  if (ch.empty()) {
    return false;
  }
  const uint32_t cp = utf8_codepoint(ch);
  return cp >= 19968 && cp <= 40959;
}

bool is_katakana(const std::string& ch) {
  if (ch.empty()) {
    return false;
  }
  const uint32_t cp = utf8_codepoint(ch);
  return cp >= 12449 && cp <= 12538;
}

std::string korean_normalize(const std::string& text) {
  return trim_ascii_spaces(korean_decompose(text));
}

std::string prepare_multilingual_text(const std::string& text,
                                      const std::string& raw_language_id,
                                      const std::filesystem::path& cangjie_path) {
  TextPreprocessingAssets assets;
  assets.cangjie_path = cangjie_path;
  return prepare_multilingual_text(text, raw_language_id, assets);
}

std::string prepare_multilingual_text(const std::string& text,
                                      const std::string& raw_language_id,
                                      const TextPreprocessingAssets& assets) {
  const std::string language_id = to_lower_ascii(raw_language_id.empty() ? "en" : raw_language_id);
  if (!is_supported_language(language_id)) {
    std::string supported;
    for (const auto& lang : supported_languages()) {
      if (!supported.empty()) supported += ", ";
      supported += lang.first;
    }
    throw Error("Unsupported language_id '" + language_id + "'. Supported languages: " + supported);
  }

  std::string prepared = text;
  prepared = unicode_lower_nfkd(prepared);
  if (language_id == "zh") {
    prepared = segment_with_word_list(prepared, assets.chinese_segments_path);
    prepared = cangjie_encode(prepared, assets.cangjie_path);
  } else if (language_id == "ja") {
    prepared = apply_lexicon(prepared, assets.japanese_lexicon_path);
  } else if (language_id == "he") {
    prepared = apply_lexicon(prepared, assets.hebrew_lexicon_path);
  } else if (language_id == "ko") {
    prepared = korean_normalize(prepared);
  } else if (language_id == "ru") {
    prepared = apply_lexicon(prepared, assets.russian_lexicon_path);
  }
  return "[" + language_id + "]" + prepared;
}

}  // namespace chatterbox
