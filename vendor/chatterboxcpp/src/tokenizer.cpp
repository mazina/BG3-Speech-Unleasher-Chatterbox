#include "chatterbox/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#include "chatterbox/json.hpp"

namespace chatterbox {
namespace {

std::string merge_key(const std::string& a, const std::string& b) {
  return a + '\x1f' + b;
}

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

std::vector<std::string> split_once_space(const std::string& input) {
  const size_t pos = input.find(' ');
  if (pos == std::string::npos) {
    return {input};
  }
  return {input.substr(0, pos), input.substr(pos + 1)};
}

size_t utf8_char_len(unsigned char c) {
  if ((c & 0x80) == 0) {
    return 1;
  }
  if ((c & 0xe0) == 0xc0) {
    return 2;
  }
  if ((c & 0xf0) == 0xe0) {
    return 3;
  }
  if ((c & 0xf8) == 0xf0) {
    return 4;
  }
  return 1;
}

std::vector<std::string> utf8_chars(const std::string& text) {
  std::vector<std::string> chars;
  for (size_t i = 0; i < text.size();) {
    const size_t len = std::min(utf8_char_len(static_cast<unsigned char>(text[i])),
                                text.size() - i);
    chars.push_back(text.substr(i, len));
    i += len;
  }
  return chars;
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

std::string normalize_tokenizer_whitespace(const std::string& text) {
  std::string out;
  bool in_ws = false;
  for (unsigned char c : text) {
    if (std::isspace(c)) {
      if (!in_ws) {
        out.push_back(' ');
        in_ws = true;
      }
    } else {
      out.push_back(static_cast<char>(c));
      in_ws = false;
    }
  }
  return out;
}

bool json_bool_or(const Json& object, const std::string& key, bool fallback) {
  const Json* value = object.find(key);
  return value && value->is_bool() ? value->as_bool() : fallback;
}

bool is_multilingual_space_normalizer(const Json& root) {
  const Json* normalizer = root.find("normalizer");
  if (!normalizer || !normalizer->is_object()) {
    return false;
  }
  if (const Json* type = normalizer->find("type");
      type && type->is_string() && type->as_string() == "Sequence") {
    const Json* normalizers = normalizer->find("normalizers");
    if (!normalizers || !normalizers->is_array()) {
      return false;
    }
    for (const Json& entry : normalizers->as_array()) {
      const Json* content = entry.find("content");
      if (content && content->is_string() && content->as_string() == "[SPACE]") {
        return true;
      }
    }
  }
  return false;
}

std::unordered_map<unsigned char, std::string> gpt2_byte_encoder() {
  std::vector<int> bytes;
  for (int i = '!'; i <= '~'; ++i) {
    bytes.push_back(i);
  }
  for (int i = 0xa1; i <= 0xac; ++i) {
    bytes.push_back(i);
  }
  for (int i = 0xae; i <= 0xff; ++i) {
    bytes.push_back(i);
  }

  std::vector<int> chars = bytes;
  std::unordered_set<int> seen(bytes.begin(), bytes.end());
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (seen.find(b) == seen.end()) {
      bytes.push_back(b);
      chars.push_back(256 + n++);
    }
  }

  std::unordered_map<unsigned char, std::string> encoder;
  for (size_t i = 0; i < bytes.size(); ++i) {
    encoder[static_cast<unsigned char>(bytes[i])] =
        utf8_from_codepoint(static_cast<uint32_t>(chars[i]));
  }
  return encoder;
}

}  // namespace

BpeTokenizer BpeTokenizer::from_file(const std::string& tokenizer_json_path) {
  const Json root = Json::parse_file(tokenizer_json_path);
  BpeTokenizer tokenizer;

  const Json& model = root.at("model");
  if (const Json* pre = root.find("pre_tokenizer");
      pre && pre->is_object() && pre->find("type") &&
      pre->at("type").as_string() == "ByteLevel") {
    tokenizer.kind_ = Kind::ByteLevel;
    tokenizer.byte_encoder_ = gpt2_byte_encoder();
    for (const auto& item : tokenizer.byte_encoder_) {
      tokenizer.byte_decoder_[item.second] = item.first;
    }
  } else if (is_multilingual_space_normalizer(root)) {
    tokenizer.kind_ = Kind::Multilingual;
  }

  for (const auto& item : model.at("vocab").as_object()) {
    const int64_t id = static_cast<int64_t>(item.second.as_number());
    tokenizer.vocab_[item.first] = id;
    tokenizer.id_to_token_[id] = item.first;
  }

  int64_t rank = 0;
  for (const Json& merge : model.at("merges").as_array()) {
    std::vector<std::string> parts;
    if (merge.is_string()) {
      parts = split_once_space(merge.as_string());
    } else if (merge.is_array() && merge.as_array().size() == 2) {
      parts = {merge.at(0).as_string(), merge.at(1).as_string()};
    }
    if (parts.size() == 2) {
      tokenizer.merge_ranks_[merge_key(parts[0], parts[1])] = rank++;
    }
  }

  if (const Json* added = root.find("added_tokens")) {
    for (const Json& item : added->as_array()) {
      AddedToken token;
      token.id = static_cast<int64_t>(item.at("id").as_number());
      token.content = item.at("content").as_string();
      token.special = json_bool_or(item, "special", false);
      tokenizer.vocab_[token.content] = token.id;
      tokenizer.id_to_token_[token.id] = token.content;
      tokenizer.added_tokens_.push_back(std::move(token));
    }
  }

  if (const Json* post = root.find("post_processor");
      post && post->is_object() && post->find("special_tokens")) {
    for (const auto& item : post->at("special_tokens").as_object()) {
      const Json& spec = item.second;
      const Json* tokens = spec.find("tokens");
      const Json* ids = spec.find("ids");
      if (!tokens || !ids || !tokens->is_array() || !ids->is_array() ||
          tokens->as_array().empty() || ids->as_array().empty()) {
        continue;
      }
      tokenizer.special_ids_[tokens->at(0).as_string()] =
          static_cast<int64_t>(ids->at(0).as_number());
    }
  }

  std::sort(tokenizer.added_tokens_.begin(), tokenizer.added_tokens_.end(),
            [](const AddedToken& a, const AddedToken& b) {
              return a.content.size() > b.content.size();
            });

  if (tokenizer.vocab_.empty()) {
    throw Error("tokenizer vocab is empty: " + tokenizer_json_path);
  }
  return tokenizer;
}

int64_t BpeTokenizer::token_id(const std::string& token) const {
  auto special = special_ids_.find(token);
  if (special != special_ids_.end()) {
    return special->second;
  }
  auto it = vocab_.find(token);
  if (it != vocab_.end()) {
    return it->second;
  }
  auto unk = vocab_.find("[UNK]");
  if (unk == vocab_.end()) {
    throw Error("tokenizer is missing [UNK]");
  }
  return unk->second;
}

std::string BpeTokenizer::token_for_id(int64_t id) const {
  auto it = id_to_token_.find(id);
  if (it == id_to_token_.end()) {
    throw Error("tokenizer id is not in vocab: " + std::to_string(id));
  }
  return it->second;
}

std::vector<std::string> BpeTokenizer::bpe(const std::string& text) const {
  std::vector<std::string> symbols = utf8_chars(text);
  if (symbols.size() < 2) {
    return symbols;
  }

  while (symbols.size() > 1) {
    int64_t best_rank = std::numeric_limits<int64_t>::max();
    size_t best_index = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = merge_ranks_.find(merge_key(symbols[i], symbols[i + 1]));
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_index = i;
      }
    }
    if (best_index == std::numeric_limits<size_t>::max()) {
      break;
    }

    std::vector<std::string> next;
    next.reserve(symbols.size() - 1);
    for (size_t i = 0; i < symbols.size();) {
      if (i == best_index) {
        next.push_back(symbols[i] + symbols[i + 1]);
        i += 2;
      } else {
        next.push_back(symbols[i]);
        ++i;
      }
    }
    symbols.swap(next);
  }
  return symbols;
}

std::vector<std::string> BpeTokenizer::tokenize_without_postprocessing(
    const std::string& raw_text) const {
  std::string text = raw_text;
  if (kind_ == Kind::Chatterbox) {
    text = normalize_tokenizer_whitespace(raw_text);
  } else if (kind_ == Kind::Multilingual) {
    std::string replaced;
    replaced.reserve(raw_text.size());
    for (char c : raw_text) {
      if (c == ' ') {
        replaced += "[SPACE]";
      } else {
        replaced.push_back(c);
      }
    }
    text = std::move(replaced);
  }
  std::vector<std::string> tokens;

  size_t pos = 0;
  std::string ordinary;
  auto flush_ordinary = [&]() {
    if (!ordinary.empty()) {
      if (kind_ == Kind::ByteLevel) {
        for (const std::string& pretoken : byte_level_pretokenize(ordinary)) {
          std::vector<std::string> pieces = bpe(byte_level_encode(pretoken));
          tokens.insert(tokens.end(), pieces.begin(), pieces.end());
        }
      } else {
        std::vector<std::string> pieces = bpe(ordinary);
        tokens.insert(tokens.end(), pieces.begin(), pieces.end());
      }
      ordinary.clear();
    }
  };

  while (pos < text.size()) {
    const AddedToken* matched = nullptr;
    for (const AddedToken& special : added_tokens_) {
      if (!special.content.empty() &&
          text.compare(pos, special.content.size(), special.content) == 0) {
        matched = &special;
        break;
      }
    }

    if (matched) {
      flush_ordinary();
      tokens.push_back(matched->content);
      pos += matched->content.size();
      continue;
    }

    const size_t len = std::min(utf8_char_len(static_cast<unsigned char>(text[pos])),
                                text.size() - pos);
    ordinary += text.substr(pos, len);
    pos += len;
  }
  flush_ordinary();
  return tokens;
}

std::vector<std::string> BpeTokenizer::encode_tokens_for_debug(const std::string& text) const {
  std::vector<std::string> tokens;
  if (kind_ == Kind::ByteLevel) {
    // no prefix
  } else if (kind_ == Kind::Multilingual) {
    tokens.push_back("<EXAGGERATION>");
    tokens.push_back("<s>");
  } else {
    tokens.push_back("[EXAGGERATION]");
    tokens.push_back("[START]");
  }
  std::vector<std::string> body = tokenize_without_postprocessing(text);
  tokens.insert(tokens.end(), body.begin(), body.end());
  if (kind_ == Kind::ByteLevel) {
    tokens.push_back("<|endoftext|>");
    tokens.push_back("<|endoftext|>");
  } else if (kind_ == Kind::Multilingual) {
    tokens.push_back("</s>");
    tokens.push_back("<START_SPEECH>");
    tokens.push_back("<START_SPEECH>");
  } else {
    tokens.push_back("[STOP]");
    tokens.push_back("[START_SPEECH]");
    tokens.push_back("[START_SPEECH]");
  }
  return tokens;
}

std::vector<std::string> BpeTokenizer::byte_level_pretokenize(const std::string& text) const {
  std::vector<std::string> pieces;
  size_t i = 0;
  while (i < text.size()) {
    std::string prefix;
    if (text[i] == ' ') {
      prefix = " ";
      ++i;
      if (i >= text.size()) {
        pieces.push_back(prefix);
        break;
      }
    }

    const unsigned char c = static_cast<unsigned char>(text[i]);
    const bool word = std::isalnum(c) != 0;
    size_t j = i;
    if (word) {
      while (j < text.size() && std::isalnum(static_cast<unsigned char>(text[j]))) {
        ++j;
      }
    } else if (std::isspace(c)) {
      while (j < text.size() && std::isspace(static_cast<unsigned char>(text[j]))) {
        ++j;
      }
    } else {
      while (j < text.size() && !std::isalnum(static_cast<unsigned char>(text[j])) &&
             !std::isspace(static_cast<unsigned char>(text[j]))) {
        ++j;
      }
    }
    pieces.push_back(prefix + text.substr(i, j - i));
    i = j;
  }
  return pieces;
}

std::string BpeTokenizer::byte_level_encode(const std::string& token) const {
  std::string out;
  for (unsigned char c : token) {
    auto it = byte_encoder_.find(c);
    if (it == byte_encoder_.end()) {
      throw Error("byte-level tokenizer encoder is incomplete");
    }
    out += it->second;
  }
  return out;
}

std::string BpeTokenizer::byte_level_decode(const std::string& token) const {
  std::string out;
  for (size_t i = 0; i < token.size();) {
    const size_t len = std::min(utf8_char_len(static_cast<unsigned char>(token[i])),
                                token.size() - i);
    const std::string piece = token.substr(i, len);
    auto it = byte_decoder_.find(piece);
    if (it == byte_decoder_.end()) {
      out += piece;
    } else {
      out.push_back(static_cast<char>(it->second));
    }
    i += len;
  }
  return out;
}

bool BpeTokenizer::is_special_token(const std::string& token) const {
  for (const auto& added : added_tokens_) {
    if (added.special && added.content == token) {
      return true;
    }
  }
  return token == SOT || token == EOT || token == UNK || token == "[EXAGGERATION]" ||
         token == "[START_SPEECH]" || token == "<EXAGGERATION>" || token == "<s>" ||
         token == "</s>" || token == "<START_SPEECH>" || token == "<|endoftext|>";
}

EncodedText BpeTokenizer::encode(const std::string& text) const {
  EncodedText encoded;
  for (const std::string& token : encode_tokens_for_debug(text)) {
    encoded.input_ids.push_back(token_id(token));
  }
  encoded.attention_mask.assign(encoded.input_ids.size(), 1);
  return encoded;
}

EncodedText BpeTokenizer::text_to_tokens(const std::string& text) const {
  return encode(text);
}

std::string BpeTokenizer::decode(const std::vector<int64_t>& ids,
                                 bool skip_special_tokens) const {
  std::string decoded;
  for (const int64_t id : ids) {
    const std::string token = token_for_id(id);
    if (skip_special_tokens && is_special_token(token)) {
      continue;
    }
    decoded += kind_ == Kind::ByteLevel ? byte_level_decode(token) : token;
  }

  if (kind_ != Kind::ByteLevel) {
    replace_all(decoded, " ", "");
    replace_all(decoded, SPACE, " ");
  }
  for (const std::string& token : {std::string(EOT),
                                  std::string(UNK),
                                  std::string(SOT),
                                  std::string("[EXAGGERATION]"),
                                  std::string("[START_SPEECH]"),
                                  std::string("<EXAGGERATION>"),
                                  std::string("<s>"),
                                  std::string("</s>"),
                                  std::string("<START_SPEECH>"),
                                  std::string("<|endoftext|>")}) {
    replace_all(decoded, token, "");
  }
  return decoded;
}

}  // namespace chatterbox
