#pragma once

#include <memory>
#include <functional>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "chatterbox/manifest.hpp"
#include "chatterbox/types.hpp"

namespace chatterbox {

struct SpeakerEmbedding {
  std::unordered_map<std::string, std::vector<float>> floats;
  std::unordered_map<std::string, std::vector<int64_t>> ints;
  std::unordered_map<std::string, std::vector<int64_t>> shapes;
};

struct Conditionals : public SpeakerEmbedding {
  Conditionals() = default;
  explicit Conditionals(const SpeakerEmbedding& speaker);

  Conditionals& to(const std::string& device);
  void save(const std::filesystem::path& path) const;
  static Conditionals load(const std::filesystem::path& path);
  static Conditionals load(const std::filesystem::path& path,
                           const std::string& map_location);
};

void save_speaker_embedding(const SpeakerEmbedding& speaker,
                            const std::filesystem::path& path);
SpeakerEmbedding load_speaker_embedding(const std::filesystem::path& path);

class Backend {
 public:
  virtual ~Backend() = default;
  virtual void warmup_inference(const SpeakerEmbedding&,
                                const std::function<void(const std::string&)>&, bool stream = false) {}
  virtual SpeakerEmbedding encode_speaker(const Audio& reference_audio) = 0;
  virtual GenerationTrace generate_with_trace(const EncodedText& text,
                                              const SpeakerEmbedding& speaker,
                                              const GenerationOptions& options) = 0;
  virtual Audio generate(const EncodedText& text,
                         const SpeakerEmbedding& speaker,
                         const GenerationOptions& options) {
    return generate_with_trace(text, speaker, options).audio;
  }
  virtual Audio synthesize_tokens(const std::vector<int64_t>& speech_tokens,
                                  const SpeakerEmbedding& speaker) = 0;
};

std::unique_ptr<Backend> create_backend(const BundleManifest& manifest);
std::unique_ptr<Backend> create_native_backend(const BundleManifest& manifest);

}  // namespace chatterbox
