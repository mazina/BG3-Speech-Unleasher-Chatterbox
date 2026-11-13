#include "chatterbox/chatterbox.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace chatterbox {
namespace {

class MissingBackend final : public Backend {
 public:
  SpeakerEmbedding encode_speaker(const Audio&) override {
    throw Error("chatterboxcpp was built without an inference backend. Reconfigure with "
                "-DCHATTERBOXCPP_WITH_ONNXRUNTIME=ON and set ONNXRUNTIME_ROOT.");
  }

  GenerationTrace generate_with_trace(const EncodedText&,
                                      const SpeakerEmbedding&,
                                      const GenerationOptions&) override {
    throw Error("chatterboxcpp was built without an inference backend. Reconfigure with "
                "-DCHATTERBOXCPP_WITH_ONNXRUNTIME=ON and set ONNXRUNTIME_ROOT.");
  }

  Audio synthesize_tokens(const std::vector<int64_t>&, const SpeakerEmbedding&) override {
    throw Error("chatterboxcpp was built without an inference backend. Reconfigure with "
                "-DCHATTERBOXCPP_WITH_ONNXRUNTIME=ON and set ONNXRUNTIME_ROOT.");
  }
};

constexpr const char kNativeT3SpeakerEmbeddingKey[] = "native_t3_speaker_embedding";
constexpr const char kNativePromptTokensKey[] = "native_prompt_tokens";
constexpr const char kNativeDecoderPromptTokenKey[] = "native_decoder_prompt_token";
constexpr const char kNativeDecoderPromptTokenTimeKey[] = "native_decoder_prompt_token_time";
constexpr const char kNativeDecoderPromptTokenLengthsKey[] =
    "native_decoder_prompt_token_lengths";
constexpr const char kNativeDecoderPromptFeatKey[] = "native_decoder_prompt_feat";
constexpr const char kNativeDecoderPromptFeatTimeKey[] = "native_decoder_prompt_feat_time";
constexpr const char kNativeDecoderEmbeddingKey[] = "native_decoder_embedding";
constexpr const char kNativeDecoderOriginalPromptTokenTimeKey[] =
    "native_decoder_original_prompt_token_time";
constexpr const char kNativeDecoderTrimmedPromptTokensKey[] =
    "native_decoder_trimmed_prompt_tokens";

std::unique_ptr<PerthWatermarker> load_watermarker(const BundleManifest& manifest) {
  if (manifest.perth_encoder.empty()) {
    return nullptr;
  }
  const std::filesystem::path path = manifest.root / manifest.perth_encoder;
  if (!std::filesystem::exists(path)) {
    throw Error("manifest perth_encoder does not exist: " + path.string());
  }
  return std::make_unique<PerthWatermarker>(PerthWatermarker::from_file(path));
}

std::filesystem::path manifest_asset(const BundleManifest& manifest, const std::string& path) {
  return path.empty() ? std::filesystem::path{} : manifest.root / path;
}

std::filesystem::path default_voice_path(const BundleManifest& manifest) {
  if (!manifest.default_voice.empty()) {
    const std::filesystem::path path = manifest.root / manifest.default_voice;
    if (std::filesystem::exists(path)) {
      return path;
    }
  }
  const std::filesystem::path fallback = manifest.root / "default_voice.wav";
  if (std::filesystem::exists(fallback)) {
    return fallback;
  }
  throw Error("bundle does not provide a default voice");
}

TextPreprocessingAssets text_assets(const BundleManifest& manifest) {
  TextPreprocessingAssets assets;
  assets.cangjie_path = manifest_asset(manifest, manifest.cangjie);
  assets.chinese_segments_path = manifest_asset(manifest, manifest.chinese_segments);
  assets.japanese_lexicon_path = manifest_asset(manifest, manifest.japanese_lexicon);
  assets.hebrew_lexicon_path = manifest_asset(manifest, manifest.hebrew_lexicon);
  assets.russian_lexicon_path = manifest_asset(manifest, manifest.russian_lexicon);
  return assets;
}

GenerationOptions effective_generation_options(const BundleManifest& manifest,
                                               GenerationOptions options) {
  if (manifest.variant == "turbo") {
    options.exaggeration = 0.0f;
    options.min_p = 0.0f;
    options.cfg_weight = 0.0f;
    options.top_k = 1000;
    options.top_p = 0.95f;
  }
  return options;
}

GenerationOptions with_language_id(GenerationOptions options, const std::string& language_id) {
  options.language_id = language_id;
  return options;
}

int64_t native_tts_batch_size(const GenerationOptions& options) {
  return options.cfg_weight == 0.0f ? 1 : 2;
}

template <class T>
std::vector<T> native_tts_repeat_sequence(const std::vector<T>& values,
                                          int64_t batch,
                                          const std::string& label) {
  if (batch <= 0) {
    throw Error("Native TTS batch must be positive");
  }
  if (values.empty()) {
    throw Error("Native TTS " + label + " must not be empty");
  }
  if (batch == 1) {
    return values;
  }
  std::vector<T> out;
  out.reserve(values.size() * static_cast<size_t>(batch));
  for (int64_t i = 0; i < batch; ++i) {
    out.insert(out.end(), values.begin(), values.end());
  }
  return out;
}

std::vector<int64_t> native_tts_prompt_tokens(const S3Token2MelReference& reference,
                                              int64_t batch) {
  if (reference.prompt_token_time < 0) {
    throw Error("Native TTS reference prompt_token_time must be non-negative");
  }
  const int64_t prompt_tokens =
      reference.prompt_token_time > 0
          ? reference.prompt_token_time
          : static_cast<int64_t>(reference.prompt_token.size());
  if (prompt_tokens == 0) {
    if (!reference.prompt_token.empty()) {
      throw Error("Native TTS reference prompt_token must be empty when prompt_token_time is zero");
    }
    return {};
  }
  if (reference.prompt_token.size() != static_cast<size_t>(prompt_tokens)) {
    throw Error("Native TTS reference prompt_token size must match prompt_token_time");
  }
  return native_tts_repeat_sequence(reference.prompt_token, batch, "reference prompt_token");
}

std::vector<int64_t> native_t3_prompt_tokens(const NativeTTSReference& reference,
                                             const T3Config& config) {
  std::vector<int64_t> tokens = reference.prompt_tokens;
  if (config.speech_cond_prompt_len > 0 &&
      tokens.size() > static_cast<size_t>(config.speech_cond_prompt_len)) {
    tokens.resize(static_cast<size_t>(config.speech_cond_prompt_len));
  }
  return tokens;
}

std::vector<float> native_tts_speaker_embedding_for_batch(
    const std::vector<float>& speaker_embedding,
    int64_t speaker_embed_size,
    int64_t batch) {
  if (speaker_embed_size <= 0) {
    throw Error("Native TTS speaker embedding size must be positive");
  }
  if (speaker_embedding.size() == static_cast<size_t>(speaker_embed_size * batch)) {
    return speaker_embedding;
  }
  if (speaker_embedding.size() != static_cast<size_t>(speaker_embed_size)) {
    throw Error("Native TTS speaker embedding size does not match T3 conditioning info");
  }
  return native_tts_repeat_sequence(speaker_embedding, batch, "speaker embedding");
}

Audio native_tts_resample_audio(const Audio& audio, int64_t sample_rate) {
  if (audio.samples.empty()) {
    throw Error("Native TTS reference audio must not be empty");
  }
  if (audio.sample_rate <= 0 || sample_rate <= 0) {
    throw Error("Native TTS reference sample rates must be positive");
  }
  if (audio.sample_rate == sample_rate) {
    return audio;
  }
  return resample_linear(audio, static_cast<int>(sample_rate));
}

std::vector<float> native_tts_frame_major_mels(const VoiceEncoderMatrix& mels) {
  if (mels.rows <= 0 || mels.cols <= 0) {
    throw Error("Native TTS voice mels must be non-empty");
  }
  std::vector<float> out(static_cast<size_t>(mels.rows * mels.cols), 0.0f);
  for (int64_t frame = 0; frame < mels.cols; ++frame) {
    for (int64_t mel = 0; mel < mels.rows; ++mel) {
      out[static_cast<size_t>(frame * mels.rows + mel)] = mels.at(mel, frame);
    }
  }
  return out;
}

std::vector<float> native_tts_voice_speaker_embedding(
    const Audio& reference_audio,
    const VoiceEncConfig& voice_config,
    const VoiceEncoderWeights& voice_weights) {
  const Audio voice_audio =
      native_tts_resample_audio(reference_audio, voice_config.sample_rate);
  const VoiceEncoderMatrix mel_matrix =
      melspectrogram(voice_audio.samples, voice_config);
  const std::vector<float> frame_major =
      native_tts_frame_major_mels(mel_matrix);
  const VoiceEncoderPartials partials =
      stride_as_partials(frame_major,
                         mel_matrix.cols,
                         mel_matrix.rows,
                         voice_config,
                         0.5,
                         1.3);
  const VoiceEncoderForwardResult encoded =
      voice_encoder_forward(partials.values,
                            partials.n_partials,
                            partials.frames_per_partial,
                            voice_weights,
                            voice_config);
  return utt_to_spk_embed(encoded.embeds,
                          encoded.batch,
                          encoded.embed_size);
}

std::vector<int64_t> native_tts_reference_prompt_tokens(
    const Audio& reference_audio,
    const S3TokenizerV2Info& tokenizer_info,
    const S3TokenizerV2Weights& tokenizer_weights,
    int64_t tokenizer_sample_rate) {
  const Audio tokenizer_audio =
      pad_s3_tokenizer_audio(native_tts_resample_audio(reference_audio,
                                                       tokenizer_sample_rate));
  const S3TokenizerMatrix mel_matrix =
      s3_log_mel_spectrogram(tokenizer_audio.samples,
                             tokenizer_info.conv.n_mels);
  FloatTensorData mel;
  mel.shape = {1, mel_matrix.rows, mel_matrix.cols};
  mel.values = mel_matrix.values;
  const S3TokenizerV2QuantizeResult quantized =
      s3_tokenizer_v2_quantize(tokenizer_info,
                               mel,
                               {mel_matrix.cols},
                               tokenizer_weights);
  if (quantized.code_lengths.empty() || quantized.code_lengths.at(0) <= 0) {
    throw Error("Native TTS reference tokenizer produced no prompt tokens");
  }
  const int64_t prompt_time = quantized.code_lengths.at(0);
  if (quantized.codes.size() < static_cast<size_t>(prompt_time)) {
    throw Error("Native TTS reference tokenizer code shape is invalid");
  }
  return std::vector<int64_t>(
      quantized.codes.begin(),
      quantized.codes.begin() + static_cast<std::ptrdiff_t>(prompt_time));
}

NativeTTSGenerationResult native_tts_decode_generation(
    T3AutoregressiveGenerateResult generation,
    const S3Token2WavTopology& s3_topology,
    const S3Token2WavWeights& s3_weights,
    const S3Token2MelReference& reference,
    const FloatTensorData& initial_noise,
    const NativeTTSDecodeOptions& decode_options) {
  NativeTTSGenerationResult result;
  result.decoder =
      s3_token2wav_forward_generated(s3_topology,
                                     generation.generated_ids,
                                     reference,
                                     s3_weights,
                                     initial_noise,
                                     decode_options.finalize,
                                     decode_options.skip_vocoder,
                                     decode_options.n_cfm_timesteps,
                                     nullptr,
                                     decode_options.drop_invalid_tokens);
  result.generation = std::move(generation);
  result.audio.sample_rate = kSampleRate;
  if (!result.decoder.returned_mel) {
    result.audio.samples = result.decoder.output.values;
    if (decode_options.trim_multilingual_output) {
      const size_t generated_frames =
          std::max<size_t>(1,
                           result.generation.speech_tokens.empty()
                               ? 0
                               : result.generation.speech_tokens.size() - 1);
      const size_t target_samples =
          generated_frames * static_cast<size_t>(kSamplesPerS3Token);
      if (result.audio.samples.size() > target_samples) {
        result.audio.samples.resize(target_samples);
      }
    }
  }
  return result;
}

bool has_manifest(const std::filesystem::path& bundle_dir) {
  return std::filesystem::exists(bundle_dir / "chatterboxcpp.json");
}

std::string lower_ascii(std::string value) {
  for (char& c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return value;
}

bool starts_with_string(const std::string& value, const std::string& prefix) {
  return value.size() >= prefix.size() &&
         value.compare(0, prefix.size(), prefix) == 0;
}

bool is_device_selector(const std::string& value) {
  const std::string lowered = lower_ascii(value);
  return lowered == "cpu" || lowered == "mps" || lowered == "cuda" ||
         starts_with_string(lowered, "cuda:");
}

bool is_device_selector_without_manifest(const std::string& value) {
  return is_device_selector(value) && !has_manifest(value);
}

void require_multilingual_t3_model(const BundleManifest& manifest,
                                   const std::string& requested_t3_model) {
  const std::string requested = resolve_multilingual_t3_model(requested_t3_model);
  const std::string bundle_model = manifest.t3_model.empty()
                                       ? std::string(kDefaultMultilingualT3Model)
                                       : resolve_multilingual_t3_model(manifest.t3_model);
  if (bundle_model != requested) {
    throw Error("multilingual bundle declares t3_model '" + bundle_model +
                "', but caller requested '" + requested + "'");
  }
}

struct SessionFiles {
  std::string embed_tokens;
  std::string speech_encoder;
  std::string language_model;
  std::string conditional_decoder;
};

struct PretrainedBundleSpec {
  std::string label;
  std::string variant;
  std::string model_id;
  std::string language_model = "q4";
  std::string quantization = "q4";
  std::filesystem::path cache_subdir;
};

const std::map<std::string, std::string>& language_model_files() {
  static const std::map<std::string, std::string> files = {
      {"q4", "onnx/language_model_q4.onnx"},
      {"q4f16", "onnx/language_model_q4f16.onnx"},
      {"fp16", "onnx/language_model_fp16.onnx"},
      {"fp32", "onnx/language_model.onnx"},
  };
  return files;
}

const std::map<std::string, SessionFiles>& turbo_session_files() {
  static const std::map<std::string, SessionFiles> files = {
      {"q4",
       {"onnx/embed_tokens_q4.onnx",
        "onnx/speech_encoder_q4.onnx",
        "onnx/language_model_q4.onnx",
        "onnx/conditional_decoder_q4.onnx"}},
      {"q4f16",
       {"onnx/embed_tokens_q4f16.onnx",
        "onnx/speech_encoder_q4f16.onnx",
        "onnx/language_model_q4f16.onnx",
        "onnx/conditional_decoder_q4f16.onnx"}},
      {"fp16",
       {"onnx/embed_tokens_fp16.onnx",
        "onnx/speech_encoder_fp16.onnx",
        "onnx/language_model_fp16.onnx",
        "onnx/conditional_decoder_fp16.onnx"}},
      {"fp32",
       {"onnx/embed_tokens.onnx",
        "onnx/speech_encoder.onnx",
        "onnx/language_model.onnx",
        "onnx/conditional_decoder.onnx"}},
  };
  return files;
}

bool env_flag_enabled(const char* name) {
  const char* value = std::getenv(name);
  if (!value) {
    return false;
  }
  const std::string text = value;
  return text == "1" || text == "true" || text == "TRUE" || text == "on" || text == "ON" ||
         text == "yes" || text == "YES";
}

std::string env_or(const char* name, const std::string& fallback) {
  const char* value = std::getenv(name);
  return value && *value ? std::string(value) : fallback;
}

std::string shell_quote(const std::string& value) {
  std::string out = "'";
  for (char c : value) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out.push_back('\'');
  return out;
}

std::string json_escape(const std::string& value) {
  std::string out;
  for (char c : value) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  return out;
}

std::vector<std::string> with_external_data(const std::string& path) {
  if (path.rfind("onnx/", 0) == 0 && path.size() >= 5 &&
      path.compare(path.size() - 5, 5, ".onnx") == 0) {
    return {path, path + "_data"};
  }
  return {path};
}

void run_download_command(const std::string& command, const std::string& redacted_command) {
  const int status = std::system(command.c_str());
  if (status != 0) {
    throw Error("download command failed: " + redacted_command);
  }
}

std::string hf_auth_header_argument(bool redacted) {
  const char* token = std::getenv("HF_TOKEN");
  if (!token || !*token) {
    return "";
  }
  const std::string header =
      redacted ? "Authorization: Bearer <HF_TOKEN>" : "Authorization: Bearer " + std::string(token);
  return " -H " + shell_quote(header);
}

void download_pretrained_file(const std::string& model_id,
                              const std::string& remote_path,
                              const std::filesystem::path& output_dir) {
  const std::filesystem::path output_path = output_dir / remote_path;
  std::filesystem::create_directories(output_path.parent_path());
  const std::string url =
      "https://huggingface.co/" + model_id + "/resolve/main/" + remote_path;
  const std::string command =
      "curl -L --fail --show-error --silent --retry 3 --create-dirs -o " +
      shell_quote(output_path.string()) + hf_auth_header_argument(false) + " " + shell_quote(url);
  const std::string redacted_command =
      "curl -L --fail --show-error --silent --retry 3 --create-dirs -o " +
      shell_quote(output_path.string()) + hf_auth_header_argument(true) + " " + shell_quote(url);
  std::cerr << "chatterboxcpp: download " << remote_path << '\n';
  run_download_command(command, redacted_command);
}

void write_manifest_field(std::ostream& out,
                          const std::string& key,
                          const std::string& value,
                          bool comma = true) {
  out << "  \"" << key << "\": \"" << json_escape(value) << "\"";
  if (comma) {
    out << ',';
  }
  out << '\n';
}

void write_pretrained_manifest(const std::filesystem::path& output_dir,
                               const PretrainedBundleSpec& spec,
                               const SessionFiles& sessions) {
  std::ofstream out(output_dir / "chatterboxcpp.json");
  if (!out) {
    throw Error("failed to write manifest: " + (output_dir / "chatterboxcpp.json").string());
  }
  out << "{\n";
  write_manifest_field(out, "model_id", spec.model_id);
  write_manifest_field(out, "backend", "onnx");
  write_manifest_field(out, "variant", spec.variant);
  write_manifest_field(out,
                       "t3_model",
                       spec.variant == "multilingual" ? kDefaultMultilingualT3Model : "");
  out << "  \"sample_rate\": 24000,\n";
  write_manifest_field(out, "tokenizer", "tokenizer.json");
  write_manifest_field(out, "config", spec.variant == "multilingual" ? "" : "config.json");
  write_manifest_field(
      out, "default_voice",
      (spec.variant == "english" || spec.variant == "multilingual") ? "default_voice.wav" : "");
  write_manifest_field(out, "cangjie", spec.variant == "multilingual" ? "Cangjie5_TC.json" : "");
  write_manifest_field(out, "perth_encoder", "");
  write_manifest_field(out, "chinese_segments", "");
  write_manifest_field(out, "japanese_lexicon", "");
  write_manifest_field(out, "hebrew_lexicon", "");
  write_manifest_field(out, "russian_lexicon", "");
  write_manifest_field(out, "embed_tokens", sessions.embed_tokens);
  write_manifest_field(out, "speech_encoder", sessions.speech_encoder);
  write_manifest_field(out, "language_model", sessions.language_model);
  write_manifest_field(out, "conditional_decoder", sessions.conditional_decoder);
  write_manifest_field(out, "native_voice_encoder", "");
  write_manifest_field(out, "native_t3_model", "");
  write_manifest_field(out, "native_s3gen", "");
  write_manifest_field(out, "native_conditionals", "", false);
  out << "}\n";
}

SessionFiles session_files_for(const PretrainedBundleSpec& spec) {
  if (spec.variant == "turbo") {
    const auto it = turbo_session_files().find(spec.quantization);
    if (it == turbo_session_files().end()) {
      throw Error("unsupported Turbo quantization: " + spec.quantization);
    }
    return it->second;
  }
  if (spec.variant == "english" || spec.variant == "multilingual") {
    const auto it = language_model_files().find(spec.language_model);
    if (it == language_model_files().end()) {
      throw Error("unsupported language model quantization: " + spec.language_model);
    }
    return {"onnx/embed_tokens.onnx",
            "onnx/speech_encoder.onnx",
            it->second,
            "onnx/conditional_decoder.onnx"};
  }
  throw Error("unsupported variant: " + spec.variant);
}

std::vector<std::string> bundle_files_for(const PretrainedBundleSpec& spec,
                                          const SessionFiles& sessions) {
  std::vector<std::string> files = {
      "generation_config.json",
      "tokenizer.json",
      "tokenizer_config.json",
      sessions.embed_tokens,
      sessions.speech_encoder,
      sessions.language_model,
      sessions.conditional_decoder,
  };
  if (spec.variant != "multilingual") {
    files.push_back("config.json");
    files.push_back("preprocessor_config.json");
  }
  if (spec.variant == "english" || spec.variant == "multilingual") {
    files.push_back("default_voice.wav");
  }
  if (spec.variant == "multilingual") {
    files.push_back("Cangjie5_TC.json");
  }
  return files;
}

std::filesystem::path default_cache_root() {
  const char* explicit_cache = std::getenv("CHATTERBOXCPP_CACHE_DIR");
  if (explicit_cache && *explicit_cache) {
    return explicit_cache;
  }
  const char* xdg_cache = std::getenv("XDG_CACHE_HOME");
  if (xdg_cache && *xdg_cache) {
    return std::filesystem::path(xdg_cache) / "chatterboxcpp";
  }
  const char* home = std::getenv("HOME");
  if (home && *home) {
    return std::filesystem::path(home) / ".cache" / "chatterboxcpp";
  }
  return std::filesystem::temp_directory_path() / "chatterboxcpp-cache";
}

std::filesystem::path cache_dir_for(const PretrainedBundleSpec& spec) {
  const std::string suffix = spec.variant == "turbo" ? spec.quantization : spec.language_model;
  return default_cache_root() / (spec.cache_subdir.string() + "-" + suffix);
}

bool auto_download_disabled() {
  return env_flag_enabled("CHATTERBOXCPP_OFFLINE") ||
         env_flag_enabled("CHATTERBOXCPP_DISABLE_AUTO_DOWNLOAD") ||
         env_flag_enabled("HF_HUB_OFFLINE");
}

std::filesystem::path download_pretrained_bundle(const PretrainedBundleSpec& spec) {
  const std::filesystem::path output_dir = cache_dir_for(spec);
  const SessionFiles sessions = session_files_for(spec);
  std::filesystem::create_directories(output_dir);
  for (const std::string& file : bundle_files_for(spec, sessions)) {
    for (const std::string& actual : with_external_data(file)) {
      download_pretrained_file(spec.model_id, actual, output_dir);
    }
  }
  write_pretrained_manifest(output_dir, spec, sessions);
  BundleValidationOptions validation;
  validation.require_default_voice = spec.variant == "english" || spec.variant == "multilingual";
  const std::vector<std::string> issues = validate_bundle(load_manifest(output_dir), validation);
  if (!issues.empty()) {
    std::ostringstream message;
    message << "downloaded " << spec.label << " bundle is incomplete:";
    for (const auto& issue : issues) {
      message << "\n- " << issue;
    }
    throw Error(message.str());
  }
  return output_dir;
}

std::filesystem::path resolve_pretrained_bundle(
    const PretrainedBundleSpec& spec,
    const std::vector<const char*>& env_names,
    const std::vector<std::filesystem::path>& default_dirs,
    const std::string& download_command) {
  for (const char* name : env_names) {
    const char* value = std::getenv(name);
    if (!value || !*value) {
      continue;
    }
    const std::filesystem::path bundle_dir = value;
    if (has_manifest(bundle_dir)) {
      return bundle_dir;
    }
    throw Error(std::string(name) + " points to '" + bundle_dir.string() +
                "', but no chatterboxcpp.json was found there");
  }

  for (const auto& bundle_dir : default_dirs) {
    if (has_manifest(bundle_dir)) {
      return bundle_dir;
    }
  }

  const std::filesystem::path cache_dir = cache_dir_for(spec);
  if (has_manifest(cache_dir)) {
    return cache_dir;
  }

  if (!auto_download_disabled()) {
    return download_pretrained_bundle(spec);
  }

  std::ostringstream message;
  message << "could not locate a local " << spec.label << " bundle. Set ";
  for (size_t i = 0; i < env_names.size(); ++i) {
    if (i) {
      message << " or ";
    }
    message << env_names[i];
  }
  message << ", or run `" << download_command << "`";
  throw Error(message.str());
}

std::filesystem::path resolve_english_bundle(const std::string& label) {
  return resolve_pretrained_bundle(
      {label,
       "english",
       env_or("CHATTERBOXCPP_ENGLISH_MODEL_ID", "onnx-community/chatterbox-ONNX"),
       env_or("CHATTERBOXCPP_LANGUAGE_MODEL", "q4"),
       "q4",
       "chatterbox-onnx"},
      {"CHATTERBOXCPP_ENGLISH_BUNDLE", "CHATTERBOXCPP_BUNDLE"},
      {"models/chatterbox-onnx", "chatterbox-onnx"},
      "chatterbox-download models/chatterbox-onnx --variant english");
}

std::filesystem::path resolve_turbo_bundle() {
  return resolve_pretrained_bundle(
      {"Turbo TTS",
       "turbo",
       env_or("CHATTERBOXCPP_TURBO_MODEL_ID", "ResembleAI/chatterbox-turbo-ONNX"),
       "q4",
       env_or("CHATTERBOXCPP_TURBO_QUANTIZATION", "q4"),
       "chatterbox-turbo-onnx"},
      {"CHATTERBOXCPP_TURBO_BUNDLE"},
      {"models/chatterbox-turbo-onnx", "chatterbox-turbo-onnx"},
      "chatterbox-download models/chatterbox-turbo-onnx --variant turbo");
}

std::filesystem::path resolve_multilingual_bundle() {
  return resolve_pretrained_bundle(
      {"multilingual TTS",
       "multilingual",
       env_or("CHATTERBOXCPP_MULTILINGUAL_MODEL_ID",
              "onnx-community/chatterbox-multilingual-ONNX"),
       env_or("CHATTERBOXCPP_LANGUAGE_MODEL", "q4"),
       "q4",
       "chatterbox-multilingual-onnx"},
      {"CHATTERBOXCPP_MULTILINGUAL_BUNDLE"},
      {"models/chatterbox-multilingual-onnx", "chatterbox-multilingual-onnx"},
      "chatterbox-download models/chatterbox-multilingual-onnx --variant multilingual");
}

std::filesystem::path resolve_vc_bundle() {
  return resolve_pretrained_bundle(
      {"voice-conversion",
       "english",
       env_or("CHATTERBOXCPP_ENGLISH_MODEL_ID", "onnx-community/chatterbox-ONNX"),
       env_or("CHATTERBOXCPP_LANGUAGE_MODEL", "q4"),
       "q4",
       "chatterbox-onnx"},
      {"CHATTERBOXCPP_VC_BUNDLE", "CHATTERBOXCPP_ENGLISH_BUNDLE", "CHATTERBOXCPP_BUNDLE"},
      {"models/chatterbox-onnx", "chatterbox-onnx"},
      "chatterbox-download models/chatterbox-onnx --variant english");
}

BundleManifest load_variant_manifest(const std::string& bundle_dir,
                                     const std::string& expected_variant,
                                     const std::string& class_name) {
  BundleManifest manifest = load_manifest(bundle_dir);
  if (manifest.variant != expected_variant) {
    throw Error(class_name + " requires a '" + expected_variant +
                "' bundle, got '" + manifest.variant + "'");
  }
  return manifest;
}

T3Config native_t3_config_for_variant(const std::string& variant) {
  if (variant == "english") {
    return T3Config::english_only();
  }
  if (variant == "multilingual") {
    return T3Config::multilingual();
  }
  if (variant == "turbo") {
    return T3Config::turbo();
  }
  throw Error("unsupported native manifest variant: " + variant);
}

std::filesystem::path required_native_manifest_asset(const BundleManifest& manifest,
                                                     const std::string& field,
                                                     const std::string& value) {
  if (value.empty()) {
    throw Error("native manifest missing " + field);
  }
  const std::filesystem::path path = manifest_asset(manifest, value);
  if (!std::filesystem::exists(path)) {
    throw Error("native manifest " + field + " does not exist: " + path.string());
  }
  return path;
}

int64_t native_shape_count(const std::vector<int64_t>& shape,
                           const std::string& label) {
  if (shape.empty()) {
    throw Error(label + " shape must not be empty");
  }
  int64_t count = 1;
  for (const int64_t dim : shape) {
    if (dim < 0) {
      throw Error(label + " shape contains a negative dimension");
    }
    if (dim == 0) {
      return 0;
    }
    if (count > std::numeric_limits<int64_t>::max() / dim) {
      throw Error(label + " shape is too large");
    }
    count *= dim;
  }
  return count;
}

const std::vector<float>& required_native_float(const SpeakerEmbedding& speaker,
                                                const std::string& key) {
  const auto it = speaker.floats.find(key);
  if (it == speaker.floats.end()) {
    throw Error("speaker embedding is missing native float tensor: " + key);
  }
  return it->second;
}

const std::vector<int64_t>& required_native_int(const SpeakerEmbedding& speaker,
                                                const std::string& key) {
  const auto it = speaker.ints.find(key);
  if (it == speaker.ints.end()) {
    throw Error("speaker embedding is missing native integer tensor: " + key);
  }
  return it->second;
}

const std::vector<int64_t>& required_native_shape(const SpeakerEmbedding& speaker,
                                                  const std::string& key) {
  const auto it = speaker.shapes.find(key);
  if (it == speaker.shapes.end()) {
    throw Error("speaker embedding is missing native tensor shape: " + key);
  }
  return it->second;
}

int64_t required_native_scalar(const SpeakerEmbedding& speaker,
                               const std::string& key) {
  const std::vector<int64_t>& values = required_native_int(speaker, key);
  if (values.size() != 1) {
    throw Error("native integer scalar must contain one value: " + key);
  }
  return values.front();
}

FloatTensorData required_native_float_tensor(const SpeakerEmbedding& speaker,
                                             const std::string& key) {
  FloatTensorData tensor;
  tensor.values = required_native_float(speaker, key);
  tensor.shape = required_native_shape(speaker, key);
  const int64_t count = native_shape_count(tensor.shape, key);
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error("native float tensor shape does not match values: " + key);
  }
  return tensor;
}

void store_native_float_tensor(SpeakerEmbedding& speaker,
                               const std::string& key,
                               const FloatTensorData& tensor) {
  const int64_t count = native_shape_count(tensor.shape, key);
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error("native float tensor shape does not match values: " + key);
  }
  speaker.floats[key] = tensor.values;
  speaker.shapes[key] = tensor.shape;
}

void store_native_int_vector(SpeakerEmbedding& speaker,
                             const std::string& key,
                             const std::vector<int64_t>& values) {
  speaker.ints[key] = values;
  speaker.shapes[key] = {static_cast<int64_t>(values.size())};
}

void store_native_int_scalar(SpeakerEmbedding& speaker,
                             const std::string& key,
                             int64_t value) {
  speaker.ints[key] = {value};
  speaker.shapes[key] = {1};
}

SpeakerEmbedding pack_native_tts_reference(const NativeTTSReference& reference) {
  SpeakerEmbedding speaker;
  speaker.floats[kNativeT3SpeakerEmbeddingKey] = reference.speaker_embedding;
  speaker.shapes[kNativeT3SpeakerEmbeddingKey] =
      {1, static_cast<int64_t>(reference.speaker_embedding.size())};
  store_native_int_vector(speaker, kNativePromptTokensKey, reference.prompt_tokens);

  const S3Token2MelReference& decoder = reference.decoder_reference;
  store_native_int_vector(speaker, kNativeDecoderPromptTokenKey, decoder.prompt_token);
  store_native_int_scalar(speaker,
                          kNativeDecoderPromptTokenTimeKey,
                          decoder.prompt_token_time);
  store_native_int_vector(speaker,
                          kNativeDecoderPromptTokenLengthsKey,
                          decoder.prompt_token_lengths);
  store_native_float_tensor(speaker, kNativeDecoderPromptFeatKey, decoder.prompt_feat);
  store_native_int_scalar(speaker,
                          kNativeDecoderPromptFeatTimeKey,
                          decoder.prompt_feat_time);
  store_native_float_tensor(speaker, kNativeDecoderEmbeddingKey, decoder.embedding);
  store_native_int_scalar(speaker,
                          kNativeDecoderOriginalPromptTokenTimeKey,
                          decoder.original_prompt_token_time);
  store_native_int_scalar(speaker,
                          kNativeDecoderTrimmedPromptTokensKey,
                          decoder.trimmed_prompt_tokens ? 1 : 0);

  store_native_int_vector(speaker, "audio_tokens", reference.prompt_tokens);
  return speaker;
}

NativeTTSReference unpack_native_tts_reference(const SpeakerEmbedding& speaker) {
  NativeTTSReference reference;
  reference.speaker_embedding =
      required_native_float(speaker, kNativeT3SpeakerEmbeddingKey);
  reference.prompt_tokens = required_native_int(speaker, kNativePromptTokensKey);

  S3Token2MelReference& decoder = reference.decoder_reference;
  decoder.prompt_token = required_native_int(speaker, kNativeDecoderPromptTokenKey);
  decoder.prompt_token_time =
      required_native_scalar(speaker, kNativeDecoderPromptTokenTimeKey);
  decoder.prompt_token_lengths =
      required_native_int(speaker, kNativeDecoderPromptTokenLengthsKey);
  decoder.prompt_feat =
      required_native_float_tensor(speaker, kNativeDecoderPromptFeatKey);
  decoder.prompt_feat_time =
      required_native_scalar(speaker, kNativeDecoderPromptFeatTimeKey);
  decoder.embedding =
      required_native_float_tensor(speaker, kNativeDecoderEmbeddingKey);
  decoder.original_prompt_token_time =
      required_native_scalar(speaker, kNativeDecoderOriginalPromptTokenTimeKey);
  decoder.trimmed_prompt_tokens =
      required_native_scalar(speaker, kNativeDecoderTrimmedPromptTokensKey) != 0;
  return reference;
}

bool native_conditionals_file_is_pytorch(const std::filesystem::path& path) {
  std::string extension = path.extension().string();
  std::transform(extension.begin(),
                 extension.end(),
                 extension.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  if (extension != ".pt" && extension != ".pth" && extension != ".ckpt") {
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return true;
  }
  char magic[2] = {0, 0};
  in.read(magic, sizeof(magic));
  return in.gcount() == 2 && magic[0] == 'P' && magic[1] == 'K';
}

const FloatTensorData& required_native_conditionals_tensor(
    const std::vector<NamedFloatTensor>& tensors,
    const char* name) {
  for (const NamedFloatTensor& tensor : tensors) {
    if (tensor.name == name) {
      return tensor.tensor;
    }
  }
  throw Error("native conditionals are missing tensor: " + std::string(name));
}

void validate_native_conditionals_tensor(const FloatTensorData& tensor,
                                         const std::string& name) {
  const int64_t count = native_shape_count(tensor.shape, name);
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error("native conditionals tensor shape does not match values: " + name);
  }
}

std::vector<int64_t> native_conditionals_int_values(const FloatTensorData& tensor,
                                                    const std::string& name) {
  validate_native_conditionals_tensor(tensor, name);
  std::vector<int64_t> values;
  values.reserve(tensor.values.size());
  for (const float value : tensor.values) {
    if (!std::isfinite(value)) {
      throw Error("native conditionals integer tensor contains a non-finite value: " + name);
    }
    const double rounded = std::round(static_cast<double>(value));
    if (std::fabs(static_cast<double>(value) - rounded) > 1e-3) {
      throw Error("native conditionals tensor is not integer-valued: " + name);
    }
    if (rounded < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
        rounded > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      throw Error("native conditionals integer tensor value is out of range: " + name);
    }
    values.push_back(static_cast<int64_t>(rounded));
  }
  return values;
}

int64_t native_conditionals_int_scalar(const FloatTensorData& tensor,
                                       const std::string& name) {
  const std::vector<int64_t> values = native_conditionals_int_values(tensor, name);
  if (values.size() != 1) {
    throw Error("native conditionals scalar tensor must contain one value: " + name);
  }
  return values.front();
}

FloatTensorData native_conditionals_float_tensor(const FloatTensorData& tensor,
                                                 const std::string& name) {
  validate_native_conditionals_tensor(tensor, name);
  return tensor;
}

NativeTTSReference native_tts_reference_from_conditionals_file(
    const std::filesystem::path& path) {
  const std::vector<NamedFloatTensor> tensors =
      load_pytorch_checkpoint_as_named_float_tensors_flat(path.string());
  NativeTTSReference reference;
  const FloatTensorData& speaker =
      required_native_conditionals_tensor(tensors, "t3.speaker_emb");
  validate_native_conditionals_tensor(speaker, "t3.speaker_emb");
  reference.speaker_embedding = speaker.values;
  reference.prompt_tokens =
      native_conditionals_int_values(
          required_native_conditionals_tensor(tensors, "t3.cond_prompt_speech_tokens"),
          "t3.cond_prompt_speech_tokens");

  S3Token2MelReference& decoder = reference.decoder_reference;
  decoder.prompt_token =
      native_conditionals_int_values(
          required_native_conditionals_tensor(tensors, "gen.prompt_token"),
          "gen.prompt_token");
  decoder.prompt_token_time =
      native_conditionals_int_scalar(
          required_native_conditionals_tensor(tensors, "gen.prompt_token_len"),
          "gen.prompt_token_len");
  if (decoder.prompt_token_time <= 0) {
    throw Error("native conditionals gen.prompt_token_len must be positive");
  }
  if (decoder.prompt_token.size() != static_cast<size_t>(decoder.prompt_token_time)) {
    throw Error("native conditionals gen.prompt_token size must match gen.prompt_token_len");
  }
  decoder.prompt_token_lengths = {decoder.prompt_token_time};
  decoder.prompt_feat =
      native_conditionals_float_tensor(
          required_native_conditionals_tensor(tensors, "gen.prompt_feat"),
          "gen.prompt_feat");
  if (decoder.prompt_feat.shape.size() < 2) {
    throw Error("native conditionals gen.prompt_feat must have a time dimension");
  }
  decoder.prompt_feat_time = decoder.prompt_feat.shape.at(1);
  decoder.embedding =
      native_conditionals_float_tensor(
          required_native_conditionals_tensor(tensors, "gen.embedding"),
          "gen.embedding");
  decoder.original_prompt_token_time = decoder.prompt_token_time;
  decoder.trimmed_prompt_tokens = false;
  return reference;
}

SpeakerEmbedding load_manifest_conditionals(const BundleManifest& manifest,
                                            const std::filesystem::path& path) {
  if (manifest.backend == "native" && native_conditionals_file_is_pytorch(path)) {
    return pack_native_tts_reference(native_tts_reference_from_conditionals_file(path));
  }
  return load_speaker_embedding(path);
}

std::unique_ptr<SpeakerEmbedding> load_default_manifest_conditionals(
    const BundleManifest& manifest) {
  if (manifest.backend != "native" || manifest.native_conditionals.empty()) {
    return nullptr;
  }
  const std::filesystem::path path = manifest.root / manifest.native_conditionals;
  if (!std::filesystem::exists(path)) {
    throw Error("manifest native_conditionals does not exist: " + path.string());
  }
  return std::make_unique<SpeakerEmbedding>(
      load_manifest_conditionals(manifest, path));
}

std::vector<int64_t> native_text_tokens_from_encoded(const EncodedText& text,
                                                     const T3Config& hp,
                                                     bool is_gpt) {
  std::vector<int64_t> tokens;
  tokens.reserve(text.input_ids.size());
  for (const int64_t token : text.input_ids) {
    if (token >= 0 && token < hp.text_tokens_dict_size) {
      tokens.push_back(token);
    }
  }
  if (tokens.empty()) {
    throw Error("native TTS text tokenizer produced no T3 text tokens");
  }
  if (!is_gpt) {
    ensure_BOT_EOT(tokens, 1, hp);
  }
  return tokens;
}

int64_t native_s3_noise_frames(const S3Token2WavTopology& topology,
                               const S3Token2MelReference& reference,
                               int64_t speech_token_count) {
  if (speech_token_count <= 0) {
    throw Error("native TTS generated speech tokens are empty");
  }
  if (reference.prompt_token_time <= 0) {
    throw Error("native TTS reference prompt token time must be positive");
  }
  const int64_t ratio = topology.token2mel.flow.token_mel_ratio;
  if (ratio <= 0) {
    throw Error("native TTS token-to-mel ratio must be positive");
  }
  const int64_t combined_tokens =
      reference.prompt_token_time + speech_token_count;
  if (combined_tokens <= 0 ||
      combined_tokens > std::numeric_limits<int64_t>::max() / ratio) {
    throw Error("native TTS S3 noise frame count is too large");
  }
  return combined_tokens * ratio;
}

FloatTensorData native_tts_initial_noise(const S3Token2WavTopology& topology,
                                         const S3Token2MelReference& reference,
                                         int64_t speech_token_count,
                                         uint64_t seed) {
  const int64_t channels = topology.token2mel.flow.output_size;
  if (channels <= 0) {
    throw Error("native TTS S3 output channel count must be positive");
  }
  const int64_t frames =
      native_s3_noise_frames(topology, reference, speech_token_count);
  if (channels > std::numeric_limits<int64_t>::max() / frames) {
    throw Error("native TTS S3 noise tensor is too large");
  }
  FloatTensorData noise;
  noise.shape = {1, channels, frames};
  noise.values.resize(static_cast<size_t>(channels * frames));
  std::mt19937 rng(seed == 0 ? std::random_device{}() : static_cast<uint32_t>(seed));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (float& value : noise.values) {
    value = dist(rng);
  }
  return noise;
}

class NativeBackend final : public Backend {
 public:
  explicit NativeBackend(const BundleManifest& manifest)
      : manifest_(manifest),
        t3_config_(native_t3_config_for_variant(manifest.variant)),
        use_gpt2_(manifest.variant == "turbo"),
        tokenizer_info_(s3_tokenizer_v2_info()),
        s3_topology_(s3_token2wav_topology(manifest.variant == "turbo")),
        speaker_info_(xvector_campplus_info()) {
    if (manifest.backend != "native") {
      throw Error("NativeBackend requires a native manifest backend");
    }
    if (manifest.sample_rate != kSampleRate) {
      throw Error("native manifest sample_rate must be 24000");
    }
  }

  SpeakerEmbedding encode_speaker(const Audio& reference_audio) override {
    ensure_voice_encoder();
    ensure_s3_tokenizer();
    ensure_speaker_encoder();
    return pack_native_tts_reference(
        native_tts_prepare_reference(reference_audio,
                                     voice_config_,
                                     voice_weights_,
                                     tokenizer_info_,
                                     tokenizer_weights_,
                                     s3_topology_.token2mel,
                                     speaker_info_,
                                     speaker_weights_));
  }

  GenerationTrace generate_with_trace(const EncodedText& text,
                                      const SpeakerEmbedding& speaker,
                                      const GenerationOptions& options) override {
    ensure_t3();
    ensure_s3();
    NativeTTSReference reference = unpack_native_tts_reference(speaker);
    const std::vector<int64_t> text_tokens =
        native_text_tokens_from_encoded(text, t3_config_, use_gpt2_);
    const std::vector<int64_t> initial_speech_tokens =
        {t3_config_.start_speech_token};
    const int64_t batch = native_tts_batch_size(options);

    T3AutoregressiveGenerateResult generation;
    if (use_gpt2_) {
      const std::vector<float> speaker_for_batch =
          native_tts_speaker_embedding_for_batch(
              reference.speaker_embedding,
              gpt2_info_.cond_enc.speaker_embed_size,
              batch);
      const std::vector<int64_t> t3_prompt_tokens =
          native_t3_prompt_tokens(reference, t3_config_);
      const std::vector<int64_t> prompt_tokens =
          native_tts_repeat_sequence(t3_prompt_tokens,
                                     batch,
                                     "reference prompt tokens");
      const int64_t prompt_token_count =
          static_cast<int64_t>(t3_prompt_tokens.size());
      generation = t3_gpt2_generate_from_conditioning(
                       gpt2_info_,
                       speaker_for_batch,
                       prompt_tokens,
                       prompt_token_count,
                       native_tts_repeat_sequence(text_tokens,
                                                  batch,
                                                  "text tokens"),
                       native_tts_repeat_sequence(initial_speech_tokens,
                                                  batch,
                                                  "initial speech tokens"),
                       batch,
                       gpt2_weights_,
                       options,
                       t3_config_)
                       .generation;
    } else {
      const std::vector<float> speaker_for_batch =
          native_tts_speaker_embedding_for_batch(
              reference.speaker_embedding,
              llama_info_.cond_enc.speaker_embed_size,
              batch);
      const std::vector<int64_t> t3_prompt_tokens =
          native_t3_prompt_tokens(reference, t3_config_);
      const std::vector<int64_t> prompt_tokens =
          native_tts_repeat_sequence(t3_prompt_tokens,
                                     batch,
                                     "reference prompt tokens");
      const int64_t prompt_token_count =
          static_cast<int64_t>(t3_prompt_tokens.size());
      const std::vector<float> emotion_adv =
          llama_info_.cond_enc.emotion_adv
              ? std::vector<float>(static_cast<size_t>(batch), options.exaggeration)
              : std::vector<float>{};
      generation = t3_llama_generate_from_conditioning(
                       llama_info_,
                       speaker_for_batch,
                       prompt_tokens,
                       prompt_token_count,
                       native_tts_repeat_sequence(text_tokens,
                                                  batch,
                                                  "text tokens"),
                       native_tts_repeat_sequence(initial_speech_tokens,
                                                  batch,
                                                  "initial speech tokens"),
                       batch,
                       llama_weights_,
                       options,
                       t3_config_,
                       emotion_adv)
                       .generation;
    }

    NativeTTSDecodeOptions decode_options;
    decode_options.trim_multilingual_output = manifest_.variant == "multilingual";
    const std::vector<int64_t>& decoded_tokens =
        decode_options.drop_invalid_tokens ? generation.speech_tokens
                                           : generation.generated_ids;
    FloatTensorData initial_noise =
        native_tts_initial_noise(s3_topology_,
                                 reference.decoder_reference,
                                 static_cast<int64_t>(decoded_tokens.size()),
                                 options.seed);
    NativeTTSGenerationResult result =
        native_tts_decode_generation(std::move(generation),
                                     s3_topology_,
                                     s3_weights_,
                                     reference.decoder_reference,
                                     initial_noise,
                                     decode_options);
    return GenerationTrace{std::move(result.audio),
                           std::move(result.generation.generated_ids),
                           std::move(result.generation.speech_tokens)};
  }

  Audio synthesize_tokens(const std::vector<int64_t>& speech_tokens,
                          const SpeakerEmbedding& speaker) override {
    ensure_s3();
    NativeTTSReference reference = unpack_native_tts_reference(speaker);
    FloatTensorData initial_noise =
        native_tts_initial_noise(s3_topology_,
                                 reference.decoder_reference,
                                 static_cast<int64_t>(speech_tokens.size()),
                                 0);
    const int64_t speech_token_time = static_cast<int64_t>(speech_tokens.size());
    S3Token2WavForwardResult decoder =
        s3_token2wav_forward(s3_topology_,
                             speech_tokens,
                             speech_token_time,
                             {speech_token_time},
                             reference.decoder_reference.prompt_token,
                             reference.decoder_reference.prompt_token_time,
                             reference.decoder_reference.prompt_token_lengths,
                             reference.decoder_reference.prompt_feat,
                             reference.decoder_reference.embedding,
                             s3_weights_,
                             initial_noise,
                             true,
                             false,
                             0);
    Audio audio;
    audio.sample_rate = kSampleRate;
    if (!decoder.returned_mel) {
      audio.samples = std::move(decoder.output.values);
    }
    return audio;
  }

 private:
  std::filesystem::path native_voice_encoder_path() const {
    return required_native_manifest_asset(manifest_,
                                          "native_voice_encoder",
                                          manifest_.native_voice_encoder);
  }

  std::filesystem::path native_t3_model_path() const {
    return required_native_manifest_asset(manifest_,
                                          "native_t3_model",
                                          manifest_.native_t3_model);
  }

  std::filesystem::path native_s3gen_path() const {
    return required_native_manifest_asset(manifest_,
                                          "native_s3gen",
                                          manifest_.native_s3gen);
  }

  void ensure_voice_encoder() {
    if (voice_loaded_) {
      return;
    }
    voice_weights_ =
        voice_encoder_weights_from_checkpoint(voice_config_,
                                              native_voice_encoder_path().string());
    voice_loaded_ = true;
  }

  void ensure_s3_tokenizer() {
    if (tokenizer_loaded_) {
      return;
    }
    tokenizer_weights_ =
        s3_tokenizer_v2_weights_from_checkpoint(tokenizer_info_,
                                                native_s3gen_path().string(),
                                                "tokenizer.encoder.",
                                                "tokenizer.quantizer._codebook.");
    tokenizer_loaded_ = true;
  }

  void ensure_speaker_encoder() {
    if (speaker_loaded_) {
      return;
    }
    speaker_weights_ =
        xvector_campplus_weights_from_checkpoint(speaker_info_,
                                                 native_s3gen_path().string(),
                                                 "speaker_encoder.");
    speaker_loaded_ = true;
  }

  void ensure_s3() {
    if (s3_loaded_) {
      return;
    }
    s3_weights_ =
        s3_token2wav_weights_from_checkpoint(s3_topology_,
                                             native_s3gen_path().string());
    s3_loaded_ = true;
  }

  void ensure_t3() {
    if (use_gpt2_) {
      if (t3_gpt2_loaded_) {
        return;
      }
      gpt2_info_ = t3_gpt2_runtime_info(t3_config_);
      gpt2_weights_ =
          t3_gpt2_runtime_weights_from_checkpoint(gpt2_info_,
                                                  native_t3_model_path().string(),
                                                  "",
                                                  "cond_enc",
                                                  "tfmr",
                                                  "");
      t3_gpt2_loaded_ = true;
      return;
    }
    if (t3_llama_loaded_) {
      return;
    }
    llama_info_ = t3_llama_runtime_info(t3_config_);
    llama_weights_ =
        t3_llama_runtime_weights_from_checkpoint(llama_info_,
                                                 native_t3_model_path().string(),
                                                 "",
                                                 "cond_enc",
                                                 "tfmr",
                                                 "");
    t3_llama_loaded_ = true;
  }

  BundleManifest manifest_;
  T3Config t3_config_;
  bool use_gpt2_ = false;
  VoiceEncConfig voice_config_;
  S3TokenizerV2Info tokenizer_info_;
  S3Token2WavTopology s3_topology_;
  XVectorCampPlusInfo speaker_info_;

  bool voice_loaded_ = false;
  VoiceEncoderWeights voice_weights_;
  bool tokenizer_loaded_ = false;
  S3TokenizerV2Weights tokenizer_weights_;
  bool speaker_loaded_ = false;
  XVectorCampPlusWeights speaker_weights_;
  bool s3_loaded_ = false;
  S3Token2WavWeights s3_weights_;
  bool t3_llama_loaded_ = false;
  T3LlamaRuntimeInfo llama_info_;
  T3LlamaRuntimeWeights llama_weights_;
  bool t3_gpt2_loaded_ = false;
  T3Gpt2RuntimeInfo gpt2_info_;
  T3Gpt2RuntimeWeights gpt2_weights_;
};

}  // namespace

std::unique_ptr<Backend> create_native_backend(const BundleManifest& manifest) {
  return std::make_unique<NativeBackend>(manifest);
}

#ifndef CHATTERBOXCPP_WITH_ONNXRUNTIME
std::unique_ptr<Backend> create_backend(const BundleManifest& manifest) {
  if (manifest.backend == "native") {
    return create_native_backend(manifest);
  }
  return std::make_unique<MissingBackend>();
}
#endif

NativeTTSReference native_tts_prepare_reference(
    const Audio& reference_audio,
    const VoiceEncConfig& voice_config,
    const VoiceEncoderWeights& voice_weights,
    const S3TokenizerV2Info& tokenizer_info,
    const S3TokenizerV2Weights& tokenizer_weights,
    const S3Token2MelTopology& s3_topology,
    const XVectorCampPlusInfo& speaker_info,
    const XVectorCampPlusWeights& speaker_weights,
    int64_t speaker_num_mel_bins) {
  NativeTTSReference result;
  result.speaker_embedding =
      native_tts_voice_speaker_embedding(reference_audio, voice_config, voice_weights);
  result.prompt_tokens =
      native_tts_reference_prompt_tokens(reference_audio,
                                         tokenizer_info,
                                         tokenizer_weights,
                                         s3_topology.tokenizer_sample_rate);
  result.decoder_reference =
      s3_token2mel_embed_ref(s3_topology,
                             reference_audio,
                             result.prompt_tokens,
                             static_cast<int64_t>(result.prompt_tokens.size()),
                             speaker_info,
                             speaker_weights,
                             speaker_num_mel_bins);
  return result;
}

NativeTTSGenerationResult native_tts_generate_llama(
    const T3LlamaRuntimeInfo& t3_info,
    const T3LlamaRuntimeWeights& t3_weights,
    const S3Token2WavTopology& s3_topology,
    const S3Token2WavWeights& s3_weights,
    const std::vector<float>& speaker_embedding,
    const S3Token2MelReference& reference,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    const FloatTensorData& initial_noise,
    const GenerationOptions& options,
    const T3Config& hp,
    const NativeTTSDecodeOptions& decode_options) {
  const int64_t batch = native_tts_batch_size(options);
  const std::vector<float> speaker_for_batch =
      native_tts_speaker_embedding_for_batch(
          speaker_embedding, t3_info.cond_enc.speaker_embed_size, batch);
  const std::vector<int64_t> prompt_tokens =
      native_tts_prompt_tokens(reference, batch);
  const int64_t prompt_token_count =
      batch == 0 ? 0 : static_cast<int64_t>(prompt_tokens.size() /
                                            static_cast<size_t>(batch));
  T3LlamaGenerateResult t3_result =
      t3_llama_generate_from_conditioning(t3_info,
                                          speaker_for_batch,
                                          prompt_tokens,
                                          prompt_token_count,
                                          native_tts_repeat_sequence(text_tokens,
                                                                     batch,
                                                                     "text tokens"),
                                          native_tts_repeat_sequence(initial_speech_tokens,
                                                                     batch,
                                                                     "initial speech tokens"),
                                          batch,
                                          t3_weights,
                                          options,
                                          hp);
  return native_tts_decode_generation(std::move(t3_result.generation),
                                      s3_topology,
                                      s3_weights,
                                      reference,
                                      initial_noise,
                                      decode_options);
}

NativeTTSGenerationResult native_tts_generate_gpt2(
    const T3Gpt2RuntimeInfo& t3_info,
    const T3Gpt2RuntimeWeights& t3_weights,
    const S3Token2WavTopology& s3_topology,
    const S3Token2WavWeights& s3_weights,
    const std::vector<float>& speaker_embedding,
    const S3Token2MelReference& reference,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    const FloatTensorData& initial_noise,
    const GenerationOptions& options,
    const T3Config& hp,
    const NativeTTSDecodeOptions& decode_options) {
  const int64_t batch = native_tts_batch_size(options);
  const std::vector<float> speaker_for_batch =
      native_tts_speaker_embedding_for_batch(
          speaker_embedding, t3_info.cond_enc.speaker_embed_size, batch);
  const std::vector<int64_t> prompt_tokens =
      native_tts_prompt_tokens(reference, batch);
  const int64_t prompt_token_count =
      batch == 0 ? 0 : static_cast<int64_t>(prompt_tokens.size() /
                                            static_cast<size_t>(batch));
  T3Gpt2GenerateResult t3_result =
      t3_gpt2_generate_from_conditioning(t3_info,
                                         speaker_for_batch,
                                         prompt_tokens,
                                         prompt_token_count,
                                         native_tts_repeat_sequence(text_tokens,
                                                                    batch,
                                                                    "text tokens"),
                                         native_tts_repeat_sequence(initial_speech_tokens,
                                                                    batch,
                                                                    "initial speech tokens"),
                                         batch,
                                         t3_weights,
                                         options,
                                         hp);
  return native_tts_decode_generation(std::move(t3_result.generation),
                                      s3_topology,
                                      s3_weights,
                                      reference,
                                      initial_noise,
                                      decode_options);
}

ChatterboxTTS::ChatterboxTTS(const BundleManifest& manifest)
    : ChatterboxTTS(manifest, create_backend(manifest)) {}

ChatterboxTTS::ChatterboxTTS(const BundleManifest& manifest, std::unique_ptr<Backend> backend)
    : manifest_(manifest),
      tokenizer_(BpeTokenizer::from_file((manifest.root / manifest.tokenizer).string())),
      backend_(std::move(backend)),
      watermarker_(load_watermarker(manifest)),
      cached_speaker_(load_default_manifest_conditionals(manifest)) {
  if (!backend_) {
    throw Error("ChatterboxTTS backend must not be null");
  }
}

ChatterboxTTS ChatterboxTTS::from_bundle(const std::string& bundle_dir) {
  return ChatterboxTTS(load_manifest(bundle_dir));
}

ChatterboxTTS ChatterboxTTS::from_local(const std::string& bundle_dir) {
  return from_bundle(bundle_dir);
}

ChatterboxTTS ChatterboxTTS::from_local(const std::string& bundle_dir,
                                        const std::string&) {
  return from_local(bundle_dir);
}

ChatterboxTTS ChatterboxTTS::from_pretrained() {
  return from_bundle(resolve_english_bundle("English TTS").string());
}

ChatterboxTTS ChatterboxTTS::from_pretrained(const std::string& bundle_dir_or_device) {
  if (is_device_selector_without_manifest(bundle_dir_or_device)) {
    return from_pretrained();
  }
  return from_bundle(bundle_dir_or_device);
}

ChatterboxTurboTTS ChatterboxTurboTTS::from_bundle(const std::string& bundle_dir) {
  return ChatterboxTurboTTS(load_variant_manifest(bundle_dir, "turbo", "ChatterboxTurboTTS"));
}

ChatterboxTurboTTS ChatterboxTurboTTS::from_local(const std::string& bundle_dir) {
  return from_bundle(bundle_dir);
}

ChatterboxTurboTTS ChatterboxTurboTTS::from_local(const std::string& bundle_dir,
                                                  const std::string&) {
  return from_local(bundle_dir);
}

ChatterboxTurboTTS ChatterboxTurboTTS::from_pretrained() {
  return from_bundle(resolve_turbo_bundle().string());
}

ChatterboxTurboTTS ChatterboxTurboTTS::from_pretrained(
    const std::string& bundle_dir_or_device) {
  if (is_device_selector_without_manifest(bundle_dir_or_device)) {
    return from_pretrained();
  }
  return from_bundle(bundle_dir_or_device);
}

GenerationOptions ChatterboxTurboTTS::default_generation_options() {
  GenerationOptions options;
  options.exaggeration = 0.0f;
  options.min_p = 0.0f;
  options.top_p = 0.95f;
  options.top_k = 1000;
  options.cfg_weight = 0.0f;
  return options;
}

Audio ChatterboxTurboTTS::norm_loudness(const Audio& audio, double target_lufs) {
  return normalize_loudness(audio, target_lufs);
}

Audio ChatterboxTurboTTS::prepare_reference_audio(const Audio& audio,
                                                  bool normalize_reference_loudness) {
  const double duration = audio.sample_rate <= 0
                              ? 0.0
                              : static_cast<double>(audio.samples.size()) / audio.sample_rate;
  if (duration <= MIN_PROMPT_SECONDS) {
    throw Error("Audio prompt must be longer than 5 seconds!");
  }
  return normalize_reference_loudness ? norm_loudness(audio) : audio;
}

void ChatterboxTurboTTS::prepare_conditionals(const Audio& reference_audio) {
  prepare_conditionals(reference_audio, true);
}

void ChatterboxTurboTTS::prepare_conditionals(const Audio& reference_audio,
                                              bool normalize_reference_loudness) {
  ChatterboxTTS::prepare_conditionals(
      prepare_reference_audio(reference_audio, normalize_reference_loudness));
}

void ChatterboxTurboTTS::prepare_conditionals(const Audio& reference_audio,
                                              double exaggeration) {
  prepare_conditionals(reference_audio, exaggeration, true);
}

void ChatterboxTurboTTS::prepare_conditionals(const Audio& reference_audio,
                                              double,
                                              bool normalize_reference_loudness) {
  prepare_conditionals(reference_audio, normalize_reference_loudness);
}

void ChatterboxTurboTTS::prepare_conditionals(const std::string& wav_path) {
  prepare_conditionals(wav_path, true);
}

void ChatterboxTurboTTS::prepare_conditionals(const std::string& wav_path,
                                              bool normalize_reference_loudness) {
  prepare_conditionals(read_wav_mono(wav_path), normalize_reference_loudness);
}

void ChatterboxTurboTTS::prepare_conditionals(const std::string& wav_path,
                                              double exaggeration) {
  prepare_conditionals(wav_path, exaggeration, true);
}

void ChatterboxTurboTTS::prepare_conditionals(const std::string& wav_path,
                                              double,
                                              bool normalize_reference_loudness) {
  prepare_conditionals(read_wav_mono(wav_path), normalize_reference_loudness);
}

void ChatterboxTurboTTS::prepare_conditionals(const SpeakerEmbedding& speaker) {
  ChatterboxTTS::prepare_conditionals(speaker);
}

void ChatterboxTurboTTS::prepare_conditionals(const Conditionals& conditionals) {
  ChatterboxTTS::prepare_conditionals(conditionals);
}

Audio ChatterboxTurboTTS::generate(const std::string& text) {
  return ChatterboxTTS::generate(text, default_generation_options());
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, options);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const Audio& reference_audio) {
  return generate(text, reference_audio, default_generation_options(), true);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const Audio& reference_audio,
                                   bool normalize_reference_loudness) {
  return generate(text,
                  reference_audio,
                  default_generation_options(),
                  normalize_reference_loudness);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const Audio& reference_audio,
                                   const GenerationOptions& options) {
  return generate(text, reference_audio, options, true);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const Audio& reference_audio,
                                   const GenerationOptions& options,
                                   bool normalize_reference_loudness) {
  return ChatterboxTTS::generate(
      text, prepare_reference_audio(reference_audio, normalize_reference_loudness), options);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const std::string& reference_wav_path) {
  return generate(text, read_wav_mono(reference_wav_path));
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const std::string& reference_wav_path,
                                   bool normalize_reference_loudness) {
  return generate(text, read_wav_mono(reference_wav_path), normalize_reference_loudness);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const std::string& reference_wav_path,
                                   const GenerationOptions& options) {
  return generate(text, read_wav_mono(reference_wav_path), options);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const std::string& reference_wav_path,
                                   const GenerationOptions& options,
                                   bool normalize_reference_loudness) {
  return generate(text,
                  read_wav_mono(reference_wav_path),
                  options,
                  normalize_reference_loudness);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const SpeakerEmbedding& speaker) {
  return ChatterboxTTS::generate(text, speaker, default_generation_options());
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const SpeakerEmbedding& speaker,
                                   const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, speaker, options);
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const Conditionals& conditionals) {
  return ChatterboxTTS::generate(
      text, static_cast<const SpeakerEmbedding&>(conditionals), default_generation_options());
}

Audio ChatterboxTurboTTS::generate(const std::string& text,
                                   const Conditionals& conditionals,
                                   const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, static_cast<const SpeakerEmbedding&>(conditionals), options);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(const std::string& text) {
  return ChatterboxTTS::generate_with_trace(text, default_generation_options());
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(text, options);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const Audio& reference_audio) {
  return generate_with_trace(text, reference_audio, default_generation_options(), true);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const Audio& reference_audio,
    bool normalize_reference_loudness) {
  return generate_with_trace(
      text, reference_audio, default_generation_options(), normalize_reference_loudness);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const Audio& reference_audio,
    const GenerationOptions& options) {
  return generate_with_trace(text, reference_audio, options, true);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const Audio& reference_audio,
    const GenerationOptions& options,
    bool normalize_reference_loudness) {
  return ChatterboxTTS::generate_with_trace(
      text, prepare_reference_audio(reference_audio, normalize_reference_loudness), options);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const std::string& reference_wav_path) {
  return generate_with_trace(text, read_wav_mono(reference_wav_path));
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const std::string& reference_wav_path,
    bool normalize_reference_loudness) {
  return generate_with_trace(text, read_wav_mono(reference_wav_path), normalize_reference_loudness);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const std::string& reference_wav_path,
    const GenerationOptions& options) {
  return generate_with_trace(text, read_wav_mono(reference_wav_path), options);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const std::string& reference_wav_path,
    const GenerationOptions& options,
    bool normalize_reference_loudness) {
  return generate_with_trace(
      text, read_wav_mono(reference_wav_path), options, normalize_reference_loudness);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const SpeakerEmbedding& speaker) {
  return ChatterboxTTS::generate_with_trace(text, speaker, default_generation_options());
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const SpeakerEmbedding& speaker,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(text, speaker, options);
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const Conditionals& conditionals) {
  return ChatterboxTTS::generate_with_trace(
      text, static_cast<const SpeakerEmbedding&>(conditionals), default_generation_options());
}

TTSGenerationTrace ChatterboxTurboTTS::generate_with_trace(
    const std::string& text,
    const Conditionals& conditionals,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(
      text, static_cast<const SpeakerEmbedding&>(conditionals), options);
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_bundle(
    const std::string& bundle_dir) {
  return ChatterboxMultilingualTTS(
      load_variant_manifest(bundle_dir, "multilingual", "ChatterboxMultilingualTTS"));
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_local(
    const std::string& bundle_dir) {
  return from_bundle(bundle_dir);
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_local(
    const std::string& bundle_dir,
    const std::string&) {
  return from_local(bundle_dir);
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_local(
    const std::string& bundle_dir,
    const std::string&,
    const std::string& t3_model) {
  BundleManifest manifest =
      load_variant_manifest(bundle_dir, "multilingual", "ChatterboxMultilingualTTS");
  require_multilingual_t3_model(manifest, t3_model);
  return ChatterboxMultilingualTTS(manifest);
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_pretrained() {
  return from_bundle(resolve_multilingual_bundle().string());
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_pretrained(
    const std::string& bundle_dir_or_device) {
  if (is_device_selector_without_manifest(bundle_dir_or_device)) {
    return from_pretrained();
  }
  return from_bundle(bundle_dir_or_device);
}

ChatterboxMultilingualTTS ChatterboxMultilingualTTS::from_pretrained(
    const std::string&,
    const std::string& t3_model) {
  const std::string requested = resolve_multilingual_t3_model(t3_model);
  if (requested != kDefaultMultilingualT3Model) {
    throw Error("multilingual t3_model '" + requested +
                "' requires a matching ONNX bundle; load it with from_local(bundle, device, "
                "t3_model)");
  }
  return from_pretrained();
}

const std::unordered_map<std::string, std::string>&
ChatterboxMultilingualTTS::get_supported_languages() {
  return supported_languages();
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id) {
  return ChatterboxTTS::generate(text, with_language_id(GenerationOptions{}, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, with_language_id(options, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const Audio& reference_audio) {
  return ChatterboxTTS::generate(
      text, reference_audio, with_language_id(GenerationOptions{}, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const Audio& reference_audio,
                                          const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, reference_audio, with_language_id(options, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const std::string& reference_wav_path) {
  return ChatterboxTTS::generate(
      text, reference_wav_path, with_language_id(GenerationOptions{}, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const std::string& reference_wav_path,
                                          const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, reference_wav_path, with_language_id(options, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const SpeakerEmbedding& speaker) {
  return ChatterboxTTS::generate(
      text, speaker, with_language_id(GenerationOptions{}, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const SpeakerEmbedding& speaker,
                                          const GenerationOptions& options) {
  return ChatterboxTTS::generate(text, speaker, with_language_id(options, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const Conditionals& conditionals) {
  return ChatterboxTTS::generate(
      text,
      static_cast<const SpeakerEmbedding&>(conditionals),
      with_language_id(GenerationOptions{}, language_id));
}

Audio ChatterboxMultilingualTTS::generate(const std::string& text,
                                          const std::string& language_id,
                                          const Conditionals& conditionals,
                                          const GenerationOptions& options) {
  return ChatterboxTTS::generate(
      text, static_cast<const SpeakerEmbedding&>(conditionals), with_language_id(options, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id) {
  return ChatterboxTTS::generate_with_trace(
      text, with_language_id(GenerationOptions{}, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(text, with_language_id(options, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const Audio& reference_audio) {
  return ChatterboxTTS::generate_with_trace(
      text, reference_audio, with_language_id(GenerationOptions{}, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const Audio& reference_audio,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(
      text, reference_audio, with_language_id(options, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const std::string& reference_wav_path) {
  return ChatterboxTTS::generate_with_trace(
      text, reference_wav_path, with_language_id(GenerationOptions{}, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const std::string& reference_wav_path,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(
      text, reference_wav_path, with_language_id(options, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const SpeakerEmbedding& speaker) {
  return ChatterboxTTS::generate_with_trace(
      text, speaker, with_language_id(GenerationOptions{}, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const SpeakerEmbedding& speaker,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(
      text, speaker, with_language_id(options, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const Conditionals& conditionals) {
  return ChatterboxTTS::generate_with_trace(
      text,
      static_cast<const SpeakerEmbedding&>(conditionals),
      with_language_id(GenerationOptions{}, language_id));
}

TTSGenerationTrace ChatterboxMultilingualTTS::generate_with_trace(
    const std::string& text,
    const std::string& language_id,
    const Conditionals& conditionals,
    const GenerationOptions& options) {
  return ChatterboxTTS::generate_with_trace(
      text, static_cast<const SpeakerEmbedding&>(conditionals), with_language_id(options, language_id));
}

SpeakerEmbedding ChatterboxTTS::encode_speaker(const Audio& reference_audio) {
  Audio audio = reference_audio.sample_rate == manifest_.sample_rate
                    ? reference_audio
                    : resample_linear(reference_audio, manifest_.sample_rate);
  return backend_->encode_speaker(audio);
}

void ChatterboxTTS::prepare_conditionals(const Audio& reference_audio) {
  cached_speaker_ = std::make_unique<SpeakerEmbedding>(encode_speaker(reference_audio));
}

void ChatterboxTTS::prepare_conditionals(const Audio& reference_audio, double) {
  prepare_conditionals(reference_audio);
}

void ChatterboxTTS::prepare_conditionals(const std::string& wav_path) {
  prepare_conditionals(read_wav_mono(wav_path));
}

void ChatterboxTTS::prepare_conditionals(const std::string& wav_path, double) {
  prepare_conditionals(wav_path);
}

void ChatterboxTTS::prepare_conditionals(const SpeakerEmbedding& speaker) {
  cached_speaker_ = std::make_unique<SpeakerEmbedding>(speaker);
}

void ChatterboxTTS::prepare_conditionals(const Conditionals& conditionals) {
  prepare_conditionals(static_cast<const SpeakerEmbedding&>(conditionals));
}

void ChatterboxTTS::save_conditionals(const std::string& path) const {
  if (!cached_speaker_) {
    throw Error("no prepared TTS conditionals to save");
  }
  save_speaker_embedding(*cached_speaker_, path);
}

void ChatterboxTTS::load_conditionals(const std::string& path) {
  cached_speaker_ =
      std::make_unique<SpeakerEmbedding>(load_manifest_conditionals(manifest_, path));
}

bool ChatterboxTTS::has_conditionals() const {
  return cached_speaker_ != nullptr;
}

void ChatterboxTTS::warmup_inference(const std::function<void(const std::string&)>& progress, bool stream) {
  if (!cached_speaker_) throw Error("Warmup requires prepared speaker conditionals");
  backend_->warmup_inference(*cached_speaker_, progress, stream);
}

Conditionals ChatterboxTTS::conditionals() const {
  if (!cached_speaker_) {
    throw Error("no prepared TTS conditionals");
  }
  return Conditionals(*cached_speaker_);
}

Audio ChatterboxTTS::generate(const std::string& raw_text,
                              const GenerationOptions& options) {
  if (cached_speaker_) {
    return generate(raw_text, *cached_speaker_, options);
  }
  prepare_conditionals(default_voice_path(manifest_).string());
  return generate(raw_text, *cached_speaker_, options);
}

Audio ChatterboxTTS::generate(const std::string& raw_text,
                              const Audio& reference_audio,
                              const GenerationOptions& options) {
  prepare_conditionals(reference_audio);
  return generate(raw_text, *cached_speaker_, options);
}

Audio ChatterboxTTS::generate(const std::string& raw_text,
                              const std::string& reference_wav_path,
                              const GenerationOptions& options) {
  prepare_conditionals(reference_wav_path);
  return generate(raw_text, *cached_speaker_, options);
}

Audio ChatterboxTTS::generate(const std::string& raw_text,
                              const SpeakerEmbedding& speaker,
                              const GenerationOptions& options) {
  return generate_with_trace(raw_text, speaker, options).audio;
}

Audio ChatterboxTTS::generate(const std::string& raw_text,
                              const Conditionals& conditionals,
                              const GenerationOptions& options) {
  return generate(raw_text, static_cast<const SpeakerEmbedding&>(conditionals), options);
}

TTSGenerationTrace ChatterboxTTS::generate_with_trace(const std::string& raw_text,
                                                      const GenerationOptions& options) {
  if (cached_speaker_) {
    return generate_with_trace(raw_text, *cached_speaker_, options);
  }
  prepare_conditionals(default_voice_path(manifest_).string());
  return generate_with_trace(raw_text, *cached_speaker_, options);
}

TTSGenerationTrace ChatterboxTTS::generate_with_trace(const std::string& raw_text,
                                                      const Audio& reference_audio,
                                                      const GenerationOptions& options) {
  prepare_conditionals(reference_audio);
  return generate_with_trace(raw_text, *cached_speaker_, options);
}

TTSGenerationTrace ChatterboxTTS::generate_with_trace(const std::string& raw_text,
                                                      const std::string& reference_wav_path,
                                                      const GenerationOptions& options) {
  prepare_conditionals(reference_wav_path);
  return generate_with_trace(raw_text, *cached_speaker_, options);
}

TTSGenerationTrace ChatterboxTTS::generate_with_trace(const std::string& raw_text,
                                                      const SpeakerEmbedding& speaker,
                                                      const GenerationOptions& options) {
  GenerationOptions effective_options = effective_generation_options(manifest_, options);
  PunctuationMode mode = PunctuationMode::English;
  if (manifest_.variant == "turbo") {
    mode = PunctuationMode::Turbo;
  } else if (manifest_.variant == "multilingual") {
    mode = PunctuationMode::Multilingual;
  }

  std::string text = normalize_punctuation(raw_text, mode);
  if (manifest_.variant == "multilingual") {
    text = prepare_multilingual_text(text,
                                     effective_options.language_id,
                                     text_assets(manifest_));
  }
  EncodedText encoded = tokenizer_.encode(text);
  GenerationTrace backend_trace = backend_->generate_with_trace(encoded, speaker, effective_options);
  if (watermarker_) {
    backend_trace.audio = watermarker_->apply(backend_trace.audio);
  }
  return TTSGenerationTrace{std::move(backend_trace.audio),
                            std::move(text),
                            std::move(encoded.input_ids),
                            std::move(backend_trace.generated_ids),
                            std::move(backend_trace.speech_tokens)};
}

TTSGenerationTrace ChatterboxTTS::generate_with_trace(const std::string& raw_text,
                                                      const Conditionals& conditionals,
                                                      const GenerationOptions& options) {
  return generate_with_trace(
      raw_text, static_cast<const SpeakerEmbedding&>(conditionals), options);
}

ChatterboxVC::ChatterboxVC(const BundleManifest& manifest)
    : ChatterboxVC(manifest, create_backend(manifest)) {}

ChatterboxVC::ChatterboxVC(const BundleManifest& manifest, std::unique_ptr<Backend> backend)
    : manifest_(manifest),
      backend_(std::move(backend)),
      watermarker_(load_watermarker(manifest)) {
  if (!backend_) {
    throw Error("ChatterboxVC backend must not be null");
  }
}

ChatterboxVC ChatterboxVC::from_bundle(const std::string& bundle_dir) {
  return ChatterboxVC(load_manifest(bundle_dir));
}

ChatterboxVC ChatterboxVC::from_local(const std::string& bundle_dir) {
  return from_bundle(bundle_dir);
}

ChatterboxVC ChatterboxVC::from_local(const std::string& bundle_dir,
                                      const std::string&) {
  return from_local(bundle_dir);
}

ChatterboxVC ChatterboxVC::from_pretrained() {
  return from_bundle(resolve_vc_bundle().string());
}

ChatterboxVC ChatterboxVC::from_pretrained(const std::string& bundle_dir_or_device) {
  if (is_device_selector_without_manifest(bundle_dir_or_device)) {
    return from_pretrained();
  }
  return from_bundle(bundle_dir_or_device);
}

SpeakerEmbedding ChatterboxVC::encode_speaker(const Audio& reference_audio) {
  Audio audio = reference_audio.sample_rate == manifest_.sample_rate
                    ? reference_audio
                    : resample_linear(reference_audio, manifest_.sample_rate);
  return backend_->encode_speaker(audio);
}

void ChatterboxVC::set_target_voice(const Audio& target_voice_audio) {
  cached_target_speaker_ =
      std::make_unique<SpeakerEmbedding>(encode_speaker(target_voice_audio));
}

void ChatterboxVC::set_target_voice(const std::string& wav_path) {
  set_target_voice(read_wav_mono(wav_path));
}

void ChatterboxVC::set_target_voice(const SpeakerEmbedding& speaker) {
  cached_target_speaker_ = std::make_unique<SpeakerEmbedding>(speaker);
}

void ChatterboxVC::set_target_voice(const Conditionals& conditionals) {
  set_target_voice(static_cast<const SpeakerEmbedding&>(conditionals));
}

void ChatterboxVC::save_target_voice(const std::string& path) const {
  if (!cached_target_speaker_) {
    throw Error("no prepared VC target voice to save");
  }
  save_speaker_embedding(*cached_target_speaker_, path);
}

void ChatterboxVC::load_target_voice(const std::string& path) {
  cached_target_speaker_ = std::make_unique<SpeakerEmbedding>(load_speaker_embedding(path));
}

bool ChatterboxVC::has_target_voice() const {
  return cached_target_speaker_ != nullptr;
}

Conditionals ChatterboxVC::target_voice() const {
  if (!cached_target_speaker_) {
    throw Error("no prepared VC target voice");
  }
  return Conditionals(*cached_target_speaker_);
}

Audio ChatterboxVC::generate(const Audio& source_audio) {
  return convert(source_audio);
}

Audio ChatterboxVC::generate(const Audio& source_audio, const Audio& target_voice_audio) {
  return convert(source_audio, target_voice_audio);
}

Audio ChatterboxVC::generate(const Audio& source_audio,
                             const SpeakerEmbedding& target_speaker) {
  return convert(source_audio, target_speaker);
}

Audio ChatterboxVC::generate(const Audio& source_audio, const Conditionals& target_voice) {
  return convert(source_audio, target_voice);
}

Audio ChatterboxVC::generate(const std::string& source_wav_path,
                             const std::string& target_voice_path) {
  if (target_voice_path.empty()) {
    return convert(read_wav_mono(source_wav_path));
  }
  return convert(read_wav_mono(source_wav_path), read_wav_mono(target_voice_path));
}

Audio ChatterboxVC::convert(const Audio& source_audio) {
  return convert_with_trace(source_audio).audio;
}

Audio ChatterboxVC::convert(const Audio& source_audio, const Audio& target_voice_audio) {
  return convert_with_trace(source_audio, target_voice_audio).audio;
}

Audio ChatterboxVC::convert(const Audio& source_audio,
                            const SpeakerEmbedding& target_speaker) {
  return convert_with_trace(source_audio, target_speaker).audio;
}

Audio ChatterboxVC::convert(const Audio& source_audio, const Conditionals& target_voice) {
  return convert(source_audio, static_cast<const SpeakerEmbedding&>(target_voice));
}

VCConversionTrace ChatterboxVC::convert_with_trace(const Audio& source_audio) {
  if (!cached_target_speaker_) {
    set_target_voice(default_voice_path(manifest_).string());
  }

  Audio source = source_audio.sample_rate == manifest_.sample_rate
                     ? source_audio
                     : resample_linear(source_audio, manifest_.sample_rate);
  SpeakerEmbedding source_tokens = backend_->encode_speaker(source);
  auto it = source_tokens.ints.find("audio_tokens");
  if (it == source_tokens.ints.end()) {
    throw Error("source audio encoder did not return audio_tokens");
  }
  std::vector<int64_t> speech_tokens = it->second;
  Audio converted = backend_->synthesize_tokens(speech_tokens, *cached_target_speaker_);
  if (watermarker_) {
    converted = watermarker_->apply(converted);
  }
  return VCConversionTrace{std::move(converted), it->second, std::move(speech_tokens)};
}

VCConversionTrace ChatterboxVC::convert_with_trace(const Audio& source_audio,
                                                   const Audio& target_voice_audio) {
  set_target_voice(target_voice_audio);
  return convert_with_trace(source_audio, *cached_target_speaker_);
}

VCConversionTrace ChatterboxVC::convert_with_trace(
    const Audio& source_audio,
    const SpeakerEmbedding& target_speaker) {
  Audio source = source_audio.sample_rate == manifest_.sample_rate
                     ? source_audio
                     : resample_linear(source_audio, manifest_.sample_rate);

  SpeakerEmbedding source_tokens = backend_->encode_speaker(source);
  auto it = source_tokens.ints.find("audio_tokens");
  if (it == source_tokens.ints.end()) {
    throw Error("source audio encoder did not return audio_tokens");
  }
  std::vector<int64_t> speech_tokens = it->second;
  Audio converted = backend_->synthesize_tokens(speech_tokens, target_speaker);
  if (watermarker_) {
    converted = watermarker_->apply(converted);
  }
  return VCConversionTrace{std::move(converted), it->second, std::move(speech_tokens)};
}

VCConversionTrace ChatterboxVC::convert_with_trace(
    const Audio& source_audio,
    const Conditionals& target_voice) {
  return convert_with_trace(source_audio, static_cast<const SpeakerEmbedding&>(target_voice));
}

}  // namespace chatterbox
