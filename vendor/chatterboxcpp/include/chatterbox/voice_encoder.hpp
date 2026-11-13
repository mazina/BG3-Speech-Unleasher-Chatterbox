#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chatterbox/model_config.hpp"

namespace chatterbox {

struct NamedFloatTensor;

struct VoiceEncoderPartials {
  std::vector<float> values;
  int64_t n_partials = 0;
  int64_t frames_per_partial = 0;
  int64_t num_mels = 0;
  int64_t target_frames = 0;
  int64_t frame_step = 0;
};

struct VoiceEncoderMatrix {
  std::vector<float> values;
  int64_t rows = 0;
  int64_t cols = 0;

  float at(int64_t row, int64_t col) const;
};

struct VoiceEncoderLstmLayerWeights {
  std::vector<float> weight_ih;
  std::vector<float> weight_hh;
  std::vector<float> bias_ih;
  std::vector<float> bias_hh;
};

struct VoiceEncoderWeights {
  std::vector<VoiceEncoderLstmLayerWeights> lstm_layers;
  std::vector<float> proj_weight;
  std::vector<float> proj_bias;
};

struct VoiceEncoderForwardResult {
  std::vector<float> raw_embeds;
  std::vector<float> embeds;
  int64_t batch = 0;
  int64_t embed_size = 0;
};

struct PackedSequence {
  std::vector<float> values;
  int64_t batch = 0;
  int64_t seq_len = 0;
  int64_t feature_size = 0;

  float at(int64_t batch_index, int64_t time_index, int64_t feature_index) const;
};

PackedSequence pack(const std::vector<std::vector<float>>& arrays,
                    int64_t feature_size,
                    std::optional<int64_t> seq_len = std::nullopt,
                    float pad_value = 0.0f);

std::pair<int64_t, int64_t> get_num_wins(
    int64_t n_frames,
    int64_t step,
    double min_coverage,
    const VoiceEncConfig& hp = VoiceEncConfig());

int64_t get_frame_step(
    double overlap,
    std::optional<double> rate = std::nullopt,
    const VoiceEncConfig& hp = VoiceEncConfig());

VoiceEncoderPartials stride_as_partials(
    const std::vector<float>& mel,
    int64_t n_frames,
    int64_t num_mels,
    const VoiceEncConfig& hp = VoiceEncConfig(),
    double overlap = 0.5,
    std::optional<double> rate = std::nullopt,
    double min_coverage = 0.8);

std::vector<float> utt_to_spk_embed(
    const std::vector<float>& utt_embeds,
    int64_t num_utterances,
    int64_t embed_size);

double voice_similarity(const std::vector<float>& embed_x,
                        const std::vector<float>& embed_y);

double voice_similarity(const std::vector<float>& embeds_x,
                        int64_t x_rows,
                        const std::vector<float>& embeds_y,
                        int64_t y_rows,
                        int64_t embed_size);

std::vector<float> preemphasis(const std::vector<float>& wav,
                               const VoiceEncConfig& hp = VoiceEncConfig());

std::vector<float> amp_to_db(const std::vector<float>& values,
                             const VoiceEncConfig& hp = VoiceEncConfig());

std::vector<float> db_to_amp(const std::vector<float>& values);

std::vector<float> normalize_mels(const std::vector<float>& values,
                                  const VoiceEncConfig& hp = VoiceEncConfig(),
                                  double headroom_db = 15.0);

VoiceEncoderMatrix mel_basis(const VoiceEncConfig& hp = VoiceEncConfig());

VoiceEncoderMatrix stft_magnitudes(const std::vector<float>& wav,
                                   const VoiceEncConfig& hp = VoiceEncConfig(),
                                   bool pad = true);

VoiceEncoderMatrix melspectrogram(const std::vector<float>& wav,
                                  const VoiceEncConfig& hp = VoiceEncConfig(),
                                  bool pad = true);

VoiceEncoderForwardResult voice_encoder_forward(
    const std::vector<float>& mels,
    int64_t batch,
    int64_t frames,
    const VoiceEncoderWeights& weights,
    const VoiceEncConfig& hp = VoiceEncConfig());

VoiceEncoderWeights voice_encoder_weights_from_state_dict(
    const VoiceEncConfig& hp,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

VoiceEncoderWeights voice_encoder_weights_from_checkpoint(
    const VoiceEncConfig& hp,
    const std::string& path,
    const std::string& prefix = "");

}  // namespace chatterbox
