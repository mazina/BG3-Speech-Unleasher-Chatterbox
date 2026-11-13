#pragma once

#include <cstdint>
#include <array>
#include <string>
#include <unordered_map>
#include <vector>

#include "chatterbox/types.hpp"

namespace chatterbox {

inline constexpr const char SOT[] = "[START]";
inline constexpr const char EOT[] = "[STOP]";
inline constexpr const char UNK[] = "[UNK]";
inline constexpr const char SPACE[] = "[SPACE]";
inline constexpr std::array<const char*, 8> SPECIAL_TOKENS = {
    SOT, EOT, UNK, SPACE, "[PAD]", "[SEP]", "[CLS]", "[MASK]"};

class BpeTokenizer {
 public:
  BpeTokenizer() = default;

  static BpeTokenizer from_file(const std::string& tokenizer_json_path);

  EncodedText encode(const std::string& text) const;
  EncodedText text_to_tokens(const std::string& text) const;
  std::string decode(const std::vector<int64_t>& ids,
                     bool skip_special_tokens = false) const;
  std::vector<std::string> encode_tokens_for_debug(const std::string& text) const;

  int64_t token_id(const std::string& token) const;
  std::string token_for_id(int64_t id) const;
  bool empty() const { return vocab_.empty(); }

 private:
  enum class Kind {
    Chatterbox,
    Multilingual,
    ByteLevel,
  };

  struct AddedToken {
    std::string content;
    int64_t id = 0;
    bool special = false;
  };

  Kind kind_ = Kind::Chatterbox;
  std::unordered_map<std::string, int64_t> vocab_;
  std::unordered_map<int64_t, std::string> id_to_token_;
  std::unordered_map<std::string, int64_t> special_ids_;
  std::unordered_map<std::string, int64_t> merge_ranks_;
  std::vector<AddedToken> added_tokens_;
  std::unordered_map<unsigned char, std::string> byte_encoder_;
  std::unordered_map<std::string, unsigned char> byte_decoder_;

  std::vector<std::string> tokenize_without_postprocessing(const std::string& text) const;
  std::vector<std::string> bpe(const std::string& text) const;
  std::vector<std::string> byte_level_pretokenize(const std::string& text) const;
  std::string byte_level_encode(const std::string& token) const;
  std::string byte_level_decode(const std::string& token) const;
  bool is_special_token(const std::string& token) const;
};

}  // namespace chatterbox
