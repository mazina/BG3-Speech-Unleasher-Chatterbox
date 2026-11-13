#include "chatterbox/manifest.hpp"

#include <fstream>
#include <unordered_map>
#include <vector>

#include "chatterbox/json.hpp"
#include "chatterbox/types.hpp"

namespace chatterbox {
namespace {

std::string string_or(const Json& object, const std::string& key, const std::string& fallback) {
  const Json* value = object.find(key);
  return value && value->is_string() ? value->as_string() : fallback;
}

int int_or(const Json& object, const std::string& key, int fallback) {
  const Json* value = object.find(key);
  return value && value->is_number() ? static_cast<int>(value->as_number()) : fallback;
}

bool has_onnx_suffix(const std::filesystem::path& path) {
  return path.extension() == ".onnx";
}

bool ends_with_string(const std::string& value, const std::string& suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void require_file(std::vector<std::string>& issues,
                  const BundleManifest& manifest,
                  const std::string& field,
                  const std::string& path,
                  bool required,
                  bool require_external_data) {
  if (path.empty()) {
    if (required) {
      issues.push_back("manifest field '" + field + "' is empty");
    }
    return;
  }

  const std::filesystem::path full_path = manifest.root / path;
  if (!std::filesystem::exists(full_path)) {
    issues.push_back("missing " + field + ": " + full_path.string());
    return;
  }

  if (require_external_data && has_onnx_suffix(full_path)) {
    const std::filesystem::path sidecar = full_path.string() + "_data";
    if (!std::filesystem::exists(sidecar)) {
      issues.push_back("missing " + field + " external data: " + sidecar.string());
    }
  }
}

}  // namespace

const std::unordered_map<std::string, std::string>& multilingual_t3_models() {
  static const std::unordered_map<std::string, std::string> models = {
      {"v2", kDefaultMultilingualT3Model},
      {"t3_mtl23ls_v2", kDefaultMultilingualT3Model},
      {"v3", "t3_mtl23ls_v3.safetensors"},
      {"t3_mtl23ls_v3", "t3_mtl23ls_v3.safetensors"},
  };
  return models;
}

std::string resolve_multilingual_t3_model(const std::string& t3_model) {
  if (t3_model.empty()) {
    return kDefaultMultilingualT3Model;
  }
  const auto& aliases = multilingual_t3_models();
  const auto it = aliases.find(t3_model);
  if (it != aliases.end()) {
    return it->second;
  }
  if (ends_with_string(t3_model, ".safetensors")) {
    return t3_model;
  }
  throw Error("unknown multilingual t3_model '" + t3_model +
              "'; expected v2, t3_mtl23ls_v2, v3, t3_mtl23ls_v3, or a .safetensors filename");
}

BundleManifest load_manifest(const std::filesystem::path& bundle_dir) {
  BundleManifest manifest;
  manifest.root = bundle_dir;
  const std::filesystem::path manifest_path = bundle_dir / "chatterboxcpp.json";
  if (!std::filesystem::exists(manifest_path)) {
    return manifest;
  }

  const Json root = Json::parse_file(manifest_path.string());
  manifest.model_id = string_or(root, "model_id", manifest.model_id);
  manifest.backend = string_or(root, "backend", manifest.backend);
  manifest.variant = string_or(root, "variant", manifest.variant);
  manifest.t3_model = string_or(root, "t3_model", manifest.t3_model);
  manifest.embed_tokens = string_or(root, "embed_tokens", manifest.embed_tokens);
  manifest.speech_encoder = string_or(root, "speech_encoder", manifest.speech_encoder);
  manifest.language_model = string_or(root, "language_model", manifest.language_model);
  manifest.conditional_decoder =
      string_or(root, "conditional_decoder", manifest.conditional_decoder);
  manifest.native_voice_encoder =
      string_or(root, "native_voice_encoder", manifest.native_voice_encoder);
  manifest.native_t3_model = string_or(root, "native_t3_model", manifest.native_t3_model);
  manifest.native_s3gen = string_or(root, "native_s3gen", manifest.native_s3gen);
  manifest.native_conditionals =
      string_or(root, "native_conditionals", manifest.native_conditionals);
  manifest.tokenizer = string_or(root, "tokenizer", manifest.tokenizer);
  manifest.config = string_or(root, "config", manifest.config);
  manifest.default_voice = string_or(root, "default_voice", manifest.default_voice);
  manifest.perth_encoder = string_or(root, "perth_encoder", manifest.perth_encoder);
  manifest.cangjie = string_or(root, "cangjie", manifest.cangjie);
  manifest.chinese_segments = string_or(root, "chinese_segments", manifest.chinese_segments);
  manifest.japanese_lexicon = string_or(root, "japanese_lexicon", manifest.japanese_lexicon);
  manifest.hebrew_lexicon = string_or(root, "hebrew_lexicon", manifest.hebrew_lexicon);
  manifest.russian_lexicon = string_or(root, "russian_lexicon", manifest.russian_lexicon);
  manifest.sample_rate = int_or(root, "sample_rate", manifest.sample_rate);
  return manifest;
}

void write_default_manifest(const std::filesystem::path& bundle_dir) {
  std::filesystem::create_directories(bundle_dir);
  std::ofstream out(bundle_dir / "chatterboxcpp.json");
  out << "{\n";
  out << "  \"model_id\": \"onnx-community/chatterbox-ONNX\",\n";
  out << "  \"backend\": \"onnx\",\n";
  out << "  \"variant\": \"english\",\n";
  out << "  \"t3_model\": \"\",\n";
  out << "  \"sample_rate\": 24000,\n";
  out << "  \"tokenizer\": \"tokenizer.json\",\n";
  out << "  \"config\": \"config.json\",\n";
  out << "  \"embed_tokens\": \"onnx/embed_tokens.onnx\",\n";
  out << "  \"speech_encoder\": \"onnx/speech_encoder.onnx\",\n";
  out << "  \"language_model\": \"onnx/language_model_q4.onnx\",\n";
  out << "  \"conditional_decoder\": \"onnx/conditional_decoder.onnx\",\n";
  out << "  \"native_voice_encoder\": \"\",\n";
  out << "  \"native_t3_model\": \"\",\n";
  out << "  \"native_s3gen\": \"\",\n";
  out << "  \"native_conditionals\": \"\",\n";
  out << "  \"default_voice\": \"default_voice.wav\",\n";
  out << "  \"perth_encoder\": \"\",\n";
  out << "  \"cangjie\": \"Cangjie5_TC.json\",\n";
  out << "  \"chinese_segments\": \"\",\n";
  out << "  \"japanese_lexicon\": \"\",\n";
  out << "  \"hebrew_lexicon\": \"\",\n";
  out << "  \"russian_lexicon\": \"\"\n";
  out << "}\n";
}

std::vector<std::string> validate_bundle(const BundleManifest& manifest,
                                         const BundleValidationOptions& options) {
  std::vector<std::string> issues;

  const std::filesystem::path manifest_path = manifest.root / "chatterboxcpp.json";
  if (!std::filesystem::exists(manifest_path)) {
    issues.push_back("missing manifest: " + manifest_path.string());
  }

  if (manifest.sample_rate <= 0) {
    issues.push_back("manifest sample_rate must be positive");
  }
  if (manifest.variant != "english" && manifest.variant != "turbo" &&
      manifest.variant != "multilingual") {
    issues.push_back("unsupported variant: " + manifest.variant);
  }
  if (manifest.backend != "onnx" && manifest.backend != "native") {
    issues.push_back("unsupported backend: " + manifest.backend);
  }

  require_file(issues, manifest, "tokenizer", manifest.tokenizer, true, false);
  require_file(issues, manifest, "config", manifest.config, false, false);
  const bool needs_onnx = manifest.backend == "onnx";
  if (needs_onnx) {
    require_file(issues,
                 manifest,
                 "embed_tokens",
                 manifest.embed_tokens,
                 true,
                 options.require_onnx_external_data);
    require_file(issues,
                 manifest,
                 "speech_encoder",
                 manifest.speech_encoder,
                 true,
                 options.require_onnx_external_data);
    require_file(issues,
                 manifest,
                 "language_model",
                 manifest.language_model,
                 true,
                 options.require_onnx_external_data);
    require_file(issues,
                 manifest,
                 "conditional_decoder",
                 manifest.conditional_decoder,
                 true,
                 options.require_onnx_external_data);
  }

  const bool needs_native = manifest.backend == "native" || options.require_native_assets;
  require_file(issues,
               manifest,
               "native_voice_encoder",
               manifest.native_voice_encoder,
               needs_native,
               false);
  require_file(issues,
               manifest,
               "native_t3_model",
               manifest.native_t3_model,
               needs_native,
               false);
  require_file(issues,
               manifest,
               "native_s3gen",
               manifest.native_s3gen,
               needs_native,
               false);
  require_file(issues,
               manifest,
               "native_conditionals",
               manifest.native_conditionals,
               false,
               false);

  const bool native_has_default_conditionals =
      manifest.backend == "native" && !manifest.native_conditionals.empty() &&
      std::filesystem::exists(manifest.root / manifest.native_conditionals);
  const bool needs_default_voice =
      !native_has_default_conditionals &&
      (options.require_default_voice ||
       (options.require_multilingual_assets &&
        (manifest.variant == "english" || manifest.variant == "multilingual")));
  if (!manifest.default_voice.empty()) {
    require_file(issues, manifest, "default_voice", manifest.default_voice, true, false);
  } else if (needs_default_voice &&
             !std::filesystem::exists(manifest.root / "default_voice.wav")) {
    issues.push_back("missing default voice: " + (manifest.root / "default_voice.wav").string());
  }

  require_file(issues, manifest, "perth_encoder", manifest.perth_encoder,
               options.require_perth, false);

  const bool strict_multilingual =
      options.require_multilingual_assets && manifest.variant == "multilingual";
  if (manifest.variant == "multilingual") {
    require_file(issues, manifest, "cangjie", manifest.cangjie,
                 strict_multilingual, false);
    require_file(issues, manifest, "chinese_segments", manifest.chinese_segments,
                 strict_multilingual, false);
    require_file(issues, manifest, "japanese_lexicon", manifest.japanese_lexicon,
                 strict_multilingual, false);
    require_file(issues, manifest, "hebrew_lexicon", manifest.hebrew_lexicon,
                 strict_multilingual, false);
    require_file(issues, manifest, "russian_lexicon", manifest.russian_lexicon,
                 strict_multilingual, false);
  }

  return issues;
}

}  // namespace chatterbox
