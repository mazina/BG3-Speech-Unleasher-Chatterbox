#pragma once

#include <string>
#include <memory>
#include <unordered_map>

#include "chatterbox/audio.hpp"
#include "chatterbox/backend.hpp"
#include "chatterbox/manifest.hpp"
#include "chatterbox/model_config.hpp"
#include "chatterbox/s3gen_utils.hpp"
#include "chatterbox/s3tokenizer.hpp"
#include "chatterbox/text.hpp"
#include "chatterbox/tokenizer.hpp"
#include "chatterbox/types.hpp"
#include "chatterbox/voice_encoder.hpp"
#include "chatterbox/watermark.hpp"

namespace chatterbox {

struct NativeTTSDecodeOptions {
  bool finalize = true;
  bool skip_vocoder = false;
  int64_t n_cfm_timesteps = 0;
  bool drop_invalid_tokens = true;
  bool trim_multilingual_output = false;
};

struct NativeTTSGenerationResult {
  Audio audio;
  T3AutoregressiveGenerateResult generation;
  S3Token2WavForwardResult decoder;
};

struct NativeTTSReference {
  std::vector<float> speaker_embedding;
  std::vector<int64_t> prompt_tokens;
  S3Token2MelReference decoder_reference;
};

NativeTTSReference native_tts_prepare_reference(
    const Audio& reference_audio,
    const VoiceEncConfig& voice_config,
    const VoiceEncoderWeights& voice_weights,
    const S3TokenizerV2Info& tokenizer_info,
    const S3TokenizerV2Weights& tokenizer_weights,
    const S3Token2MelTopology& s3_topology,
    const XVectorCampPlusInfo& speaker_info,
    const XVectorCampPlusWeights& speaker_weights,
    int64_t speaker_num_mel_bins = 80);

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
    const T3Config& hp = T3Config::english_only(),
    const NativeTTSDecodeOptions& decode_options = {});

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
    const T3Config& hp = T3Config::turbo(),
    const NativeTTSDecodeOptions& decode_options = {});

class ChatterboxTTS {
 public:
  static constexpr int64_t ENC_COND_LEN = 6 * kS3SampleRate;
  static constexpr int64_t DEC_COND_LEN = 10 * kSampleRate;

  explicit ChatterboxTTS(const BundleManifest& manifest);
  ChatterboxTTS(const BundleManifest& manifest, std::unique_ptr<Backend> backend);

  static ChatterboxTTS from_bundle(const std::string& bundle_dir);
  static ChatterboxTTS from_local(const std::string& bundle_dir);
  static ChatterboxTTS from_local(const std::string& bundle_dir, const std::string& device);
  static ChatterboxTTS from_pretrained();
  static ChatterboxTTS from_pretrained(const std::string& bundle_dir_or_device);

  SpeakerEmbedding encode_speaker(const Audio& reference_audio);
  void prepare_conditionals(const Audio& reference_audio);
  void prepare_conditionals(const Audio& reference_audio, double exaggeration);
  void prepare_conditionals(const std::string& wav_path);
  void prepare_conditionals(const std::string& wav_path, double exaggeration);
  void prepare_conditionals(const SpeakerEmbedding& speaker);
  void prepare_conditionals(const Conditionals& conditionals);
  void save_conditionals(const std::string& path) const;
  void load_conditionals(const std::string& path);
  bool has_conditionals() const;
  Conditionals conditionals() const;
  void warmup_inference(const std::function<void(const std::string&)>& progress, bool stream = false);
  Audio generate(const std::string& text, const GenerationOptions& options = {});
  Audio generate(const std::string& text,
                 const Audio& reference_audio,
                 const GenerationOptions& options = {});
  Audio generate(const std::string& text,
                 const std::string& reference_wav_path,
                 const GenerationOptions& options = {});
  Audio generate(const std::string& text,
                 const SpeakerEmbedding& speaker,
                 const GenerationOptions& options = {});
  Audio generate(const std::string& text,
                 const Conditionals& conditionals,
                 const GenerationOptions& options = {});
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const GenerationOptions& options = {});
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Audio& reference_audio,
                                         const GenerationOptions& options = {});
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& reference_wav_path,
                                         const GenerationOptions& options = {});
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const SpeakerEmbedding& speaker,
                                         const GenerationOptions& options = {});
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Conditionals& conditionals,
                                         const GenerationOptions& options = {});

  int sample_rate() const { return kSampleRate; }
  int sr() const { return sample_rate(); }
  const BundleManifest& manifest() const { return manifest_; }

 private:
  BundleManifest manifest_;
  BpeTokenizer tokenizer_;
  std::unique_ptr<Backend> backend_;
  std::unique_ptr<PerthWatermarker> watermarker_;
  std::unique_ptr<SpeakerEmbedding> cached_speaker_;
};

class ChatterboxTurboTTS : public ChatterboxTTS {
 public:
  static constexpr int64_t ENC_COND_LEN = 15 * kS3SampleRate;
  static constexpr int64_t DEC_COND_LEN = 10 * kSampleRate;
  static constexpr double MIN_PROMPT_SECONDS = 5.0;

  using ChatterboxTTS::ChatterboxTTS;
  using ChatterboxTTS::generate;
  using ChatterboxTTS::generate_with_trace;

  static ChatterboxTurboTTS from_bundle(const std::string& bundle_dir);
  static ChatterboxTurboTTS from_local(const std::string& bundle_dir);
  static ChatterboxTurboTTS from_local(const std::string& bundle_dir, const std::string& device);
  static ChatterboxTurboTTS from_pretrained();
  static ChatterboxTurboTTS from_pretrained(const std::string& bundle_dir_or_device);
  static GenerationOptions default_generation_options();
  static Audio norm_loudness(const Audio& audio, double target_lufs = -27.0);
  static Audio prepare_reference_audio(const Audio& audio, bool normalize_loudness = true);

  void prepare_conditionals(const Audio& reference_audio);
  void prepare_conditionals(const Audio& reference_audio, bool normalize_loudness);
  void prepare_conditionals(const Audio& reference_audio, double exaggeration);
  void prepare_conditionals(const Audio& reference_audio,
                            double exaggeration,
                            bool normalize_loudness);
  void prepare_conditionals(const std::string& wav_path);
  void prepare_conditionals(const std::string& wav_path, bool normalize_loudness);
  void prepare_conditionals(const std::string& wav_path, double exaggeration);
  void prepare_conditionals(const std::string& wav_path,
                            double exaggeration,
                            bool normalize_loudness);
  void prepare_conditionals(const SpeakerEmbedding& speaker);
  void prepare_conditionals(const Conditionals& conditionals);

  Audio generate(const std::string& text);
  Audio generate(const std::string& text, const GenerationOptions& options);
  Audio generate(const std::string& text, const Audio& reference_audio);
  Audio generate(const std::string& text,
                 const Audio& reference_audio,
                 bool normalize_loudness);
  Audio generate(const std::string& text,
                 const Audio& reference_audio,
                 const GenerationOptions& options);
  Audio generate(const std::string& text,
                 const Audio& reference_audio,
                 const GenerationOptions& options,
                 bool normalize_loudness);
  Audio generate(const std::string& text, const std::string& reference_wav_path);
  Audio generate(const std::string& text,
                 const std::string& reference_wav_path,
                 bool normalize_loudness);
  Audio generate(const std::string& text,
                 const std::string& reference_wav_path,
                 const GenerationOptions& options);
  Audio generate(const std::string& text,
                 const std::string& reference_wav_path,
                 const GenerationOptions& options,
                 bool normalize_loudness);
  Audio generate(const std::string& text, const SpeakerEmbedding& speaker);
  Audio generate(const std::string& text,
                 const SpeakerEmbedding& speaker,
                 const GenerationOptions& options);
  Audio generate(const std::string& text, const Conditionals& conditionals);
  Audio generate(const std::string& text,
                 const Conditionals& conditionals,
                 const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Audio& reference_audio);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Audio& reference_audio,
                                         bool normalize_loudness);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Audio& reference_audio,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Audio& reference_audio,
                                         const GenerationOptions& options,
                                         bool normalize_loudness);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& reference_wav_path);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& reference_wav_path,
                                         bool normalize_loudness);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& reference_wav_path,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& reference_wav_path,
                                         const GenerationOptions& options,
                                         bool normalize_loudness);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const SpeakerEmbedding& speaker);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const SpeakerEmbedding& speaker,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Conditionals& conditionals);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const Conditionals& conditionals,
                                         const GenerationOptions& options);
};

class ChatterboxMultilingualTTS : public ChatterboxTTS {
 public:
  static constexpr int64_t ENC_COND_LEN = 6 * kS3SampleRate;
  static constexpr int64_t DEC_COND_LEN = 10 * kSampleRate;

  using ChatterboxTTS::ChatterboxTTS;
  using ChatterboxTTS::generate;
  using ChatterboxTTS::generate_with_trace;

  static ChatterboxMultilingualTTS from_bundle(const std::string& bundle_dir);
  static ChatterboxMultilingualTTS from_local(const std::string& bundle_dir);
  static ChatterboxMultilingualTTS from_local(const std::string& bundle_dir,
                                             const std::string& device);
  static ChatterboxMultilingualTTS from_local(const std::string& bundle_dir,
                                             const std::string& device,
                                             const std::string& t3_model);
  static ChatterboxMultilingualTTS from_pretrained();
  static ChatterboxMultilingualTTS from_pretrained(const std::string& bundle_dir_or_device);
  static ChatterboxMultilingualTTS from_pretrained(const std::string& device,
                                                  const std::string& t3_model);
  static const std::unordered_map<std::string, std::string>& get_supported_languages();

  Audio generate(const std::string& text, const std::string& language_id);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const GenerationOptions& options);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const Audio& reference_audio);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const Audio& reference_audio,
                 const GenerationOptions& options);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const std::string& reference_wav_path);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const std::string& reference_wav_path,
                 const GenerationOptions& options);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const SpeakerEmbedding& speaker);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const SpeakerEmbedding& speaker,
                 const GenerationOptions& options);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const Conditionals& conditionals);
  Audio generate(const std::string& text,
                 const std::string& language_id,
                 const Conditionals& conditionals,
                 const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const Audio& reference_audio);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const Audio& reference_audio,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const std::string& reference_wav_path);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const std::string& reference_wav_path,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const SpeakerEmbedding& speaker);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const SpeakerEmbedding& speaker,
                                         const GenerationOptions& options);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const Conditionals& conditionals);
  TTSGenerationTrace generate_with_trace(const std::string& text,
                                         const std::string& language_id,
                                         const Conditionals& conditionals,
                                         const GenerationOptions& options);
};

class ChatterboxVC {
 public:
  static constexpr int64_t ENC_COND_LEN = 6 * kS3SampleRate;
  static constexpr int64_t DEC_COND_LEN = 10 * kSampleRate;

  explicit ChatterboxVC(const BundleManifest& manifest);
  ChatterboxVC(const BundleManifest& manifest, std::unique_ptr<Backend> backend);

  static ChatterboxVC from_bundle(const std::string& bundle_dir);
  static ChatterboxVC from_local(const std::string& bundle_dir);
  static ChatterboxVC from_local(const std::string& bundle_dir, const std::string& device);
  static ChatterboxVC from_pretrained();
  static ChatterboxVC from_pretrained(const std::string& bundle_dir_or_device);

  SpeakerEmbedding encode_speaker(const Audio& reference_audio);
  void set_target_voice(const Audio& target_voice_audio);
  void set_target_voice(const std::string& wav_path);
  void set_target_voice(const SpeakerEmbedding& speaker);
  void set_target_voice(const Conditionals& conditionals);
  void save_target_voice(const std::string& path) const;
  void load_target_voice(const std::string& path);
  bool has_target_voice() const;
  Conditionals target_voice() const;
  Audio generate(const Audio& source_audio);
  Audio generate(const Audio& source_audio, const Audio& target_voice_audio);
  Audio generate(const Audio& source_audio, const SpeakerEmbedding& target_speaker);
  Audio generate(const Audio& source_audio, const Conditionals& target_voice);
  Audio generate(const std::string& source_wav_path,
                 const std::string& target_voice_path = {});
  Audio convert(const Audio& source_audio);
  Audio convert(const Audio& source_audio, const Audio& target_voice_audio);
  Audio convert(const Audio& source_audio, const SpeakerEmbedding& target_speaker);
  Audio convert(const Audio& source_audio, const Conditionals& target_voice);
  VCConversionTrace convert_with_trace(const Audio& source_audio);
  VCConversionTrace convert_with_trace(const Audio& source_audio,
                                       const Audio& target_voice_audio);
  VCConversionTrace convert_with_trace(const Audio& source_audio,
                                       const SpeakerEmbedding& target_speaker);
  VCConversionTrace convert_with_trace(const Audio& source_audio,
                                       const Conditionals& target_voice);
  int sample_rate() const { return kSampleRate; }
  int sr() const { return sample_rate(); }
  const BundleManifest& manifest() const { return manifest_; }

 private:
  BundleManifest manifest_;
  std::unique_ptr<Backend> backend_;
  std::unique_ptr<PerthWatermarker> watermarker_;
  std::unique_ptr<SpeakerEmbedding> cached_target_speaker_;
};

}  // namespace chatterbox
