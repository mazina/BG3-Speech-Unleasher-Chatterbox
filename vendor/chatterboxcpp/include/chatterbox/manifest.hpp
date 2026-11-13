#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace chatterbox {

inline constexpr const char kEnglishRepoId[] = "ResembleAI/chatterbox";
inline constexpr const char kTurboRepoId[] = "ResembleAI/chatterbox-turbo";
inline constexpr const char kDefaultOnnxRepoId[] = "onnx-community/chatterbox-ONNX";
inline constexpr const char kDefaultMultilingualT3Model[] = "t3_mtl23ls_v2.safetensors";
inline constexpr const char DEFAULT_MULTILINGUAL_T3_MODEL[] = "t3_mtl23ls_v2.safetensors";

struct BundleManifest {
  std::filesystem::path root;
  std::string model_id = kDefaultOnnxRepoId;
  std::string backend = "onnx";
  std::string variant = "english";
  std::string t3_model;
  std::string embed_tokens = "onnx/embed_tokens.onnx";
  std::string speech_encoder = "onnx/speech_encoder.onnx";
  std::string language_model = "onnx/language_model_q4.onnx";
  std::string conditional_decoder = "onnx/conditional_decoder.onnx";
  std::string native_voice_encoder;
  std::string native_t3_model;
  std::string native_s3gen;
  std::string native_conditionals;
  std::string tokenizer = "tokenizer.json";
  std::string config = "config.json";
  std::string default_voice;
  std::string perth_encoder;
  std::string cangjie = "Cangjie5_TC.json";
  std::string chinese_segments;
  std::string japanese_lexicon;
  std::string hebrew_lexicon;
  std::string russian_lexicon;
  int sample_rate = 24000;
};

struct BundleValidationOptions {
  bool require_default_voice = false;
  bool require_perth = false;
  bool require_multilingual_assets = false;
  bool require_onnx_external_data = true;
  bool require_native_assets = false;
};

BundleManifest load_manifest(const std::filesystem::path& bundle_dir);
void write_default_manifest(const std::filesystem::path& bundle_dir);
std::vector<std::string> validate_bundle(const BundleManifest& manifest,
                                         const BundleValidationOptions& options = {});
const std::unordered_map<std::string, std::string>& multilingual_t3_models();
std::string resolve_multilingual_t3_model(const std::string& t3_model = {});
// Avoid dynamic initialization during NativeModLoader image loading.

}  // namespace chatterbox
