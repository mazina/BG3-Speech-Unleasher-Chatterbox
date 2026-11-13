#include "chatterbox/voice_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "chatterbox/s3gen_utils.hpp"
#include "chatterbox/types.hpp"

namespace chatterbox {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void require_matrix_size(size_t size, int64_t rows, int64_t cols, const char* name) {
  if (rows <= 0 || cols <= 0) {
    throw Error(std::string(name) + " dimensions must be positive");
  }
  if (size != static_cast<size_t>(rows * cols)) {
    throw Error(std::string(name) + " size does not match shape");
  }
}

double l2_norm(const std::vector<float>& values) {
  double total = 0.0;
  for (float value : values) {
    total += static_cast<double>(value) * static_cast<double>(value);
  }
  return std::sqrt(total);
}

double sigmoid(double value) {
  return 1.0 / (1.0 + std::exp(-value));
}

const FloatTensorData* find_named_tensor(const std::vector<NamedFloatTensor>& tensors,
                                         const std::string& name) {
  for (const NamedFloatTensor& tensor : tensors) {
    if (tensor.name == name) {
      return &tensor.tensor;
    }
  }
  return nullptr;
}

std::vector<float> require_named_tensor_values(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& name,
    const std::vector<int64_t>& expected_shape,
    const char* owner) {
  const FloatTensorData* tensor = find_named_tensor(tensors, name);
  if (tensor == nullptr) {
    throw Error(std::string(owner) + " missing tensor: " + name);
  }
  if (tensor->shape != expected_shape) {
    throw Error(std::string(owner) + " tensor shape mismatch: " + name);
  }
  int64_t count = 1;
  for (const int64_t dim : expected_shape) {
    if (dim <= 0) {
      throw Error(std::string(owner) + " tensor shape dimensions must be positive");
    }
    if (count > std::numeric_limits<int64_t>::max() / dim) {
      throw Error(std::string(owner) + " tensor shape is too large");
    }
    count *= dim;
  }
  if (tensor->values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values: " + name);
  }
  return tensor->values;
}

bool has_any_lstm_layer_tensor(const std::vector<NamedFloatTensor>& tensors,
                               const std::string& prefix,
                               size_t layer) {
  const std::string suffix = std::to_string(layer);
  return find_named_tensor(tensors, prefix + "lstm.weight_ih_l" + suffix) != nullptr ||
         find_named_tensor(tensors, prefix + "lstm.weight_hh_l" + suffix) != nullptr ||
         find_named_tensor(tensors, prefix + "lstm.bias_ih_l" + suffix) != nullptr ||
         find_named_tensor(tensors, prefix + "lstm.bias_hh_l" + suffix) != nullptr;
}

int64_t positive_mod(int64_t value, int64_t modulus) {
  const int64_t rem = value % modulus;
  return rem < 0 ? rem + modulus : rem;
}

int64_t reflect_index(int64_t index, int64_t size) {
  if (size <= 0) {
    throw Error("cannot reflect-pad an empty waveform");
  }
  if (size == 1) {
    return 0;
  }
  const int64_t period = 2 * size - 2;
  const int64_t wrapped = positive_mod(index, period);
  return wrapped < size ? wrapped : period - wrapped;
}

std::vector<float> hann_window(int64_t win_size) {
  if (win_size <= 0) {
    throw Error("VoiceEncConfig.win_size must be positive");
  }
  std::vector<float> window(static_cast<size_t>(win_size));
  for (int64_t i = 0; i < win_size; ++i) {
    window[static_cast<size_t>(i)] =
        static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / win_size));
  }
  return window;
}

double hz_to_mel(double hz) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  if (hz < min_log_hz) {
    return hz / f_sp;
  }
  return min_log_mel + std::log(hz / min_log_hz) / logstep;
}

double mel_to_hz(double mel) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  if (mel < min_log_mel) {
    return mel * f_sp;
  }
  return min_log_hz * std::exp(logstep * (mel - min_log_mel));
}

}  // namespace

float VoiceEncoderMatrix::at(int64_t row, int64_t col) const {
  if (row < 0 || row >= rows || col < 0 || col >= cols) {
    throw Error("VoiceEncoderMatrix index out of range");
  }
  return values.at(static_cast<size_t>(row * cols + col));
}

float PackedSequence::at(int64_t batch_index,
                         int64_t time_index,
                         int64_t feature_index) const {
  if (batch_index < 0 || batch_index >= batch ||
      time_index < 0 || time_index >= seq_len ||
      feature_index < 0 || feature_index >= feature_size) {
    throw Error("PackedSequence index out of range");
  }
  return values.at(static_cast<size_t>(
      (batch_index * seq_len + time_index) * feature_size + feature_index));
}

PackedSequence pack(const std::vector<std::vector<float>>& arrays,
                    int64_t feature_size,
                    std::optional<int64_t> seq_len,
                    float pad_value) {
  if (arrays.empty()) {
    throw Error("arrays must not be empty");
  }
  if (feature_size <= 0) {
    throw Error("feature_size must be positive");
  }

  int64_t max_sequence_length = 0;
  for (const auto& array : arrays) {
    if (array.size() % static_cast<size_t>(feature_size) != 0) {
      throw Error("array size must be divisible by feature_size");
    }
    max_sequence_length = std::max(
        max_sequence_length,
        static_cast<int64_t>(array.size() / static_cast<size_t>(feature_size)));
  }

  const int64_t target_seq_len = seq_len.value_or(max_sequence_length);
  if (target_seq_len < max_sequence_length) {
    throw Error("seq_len must be at least the maximum input sequence length");
  }

  PackedSequence packed;
  packed.batch = static_cast<int64_t>(arrays.size());
  packed.seq_len = target_seq_len;
  packed.feature_size = feature_size;
  const auto batch_size = static_cast<size_t>(packed.batch);
  const auto seq_size = static_cast<size_t>(packed.seq_len);
  const auto feature_count = static_cast<size_t>(packed.feature_size);
  if (seq_size != 0 &&
      batch_size > std::numeric_limits<size_t>::max() / seq_size) {
    throw Error("packed sequence is too large");
  }
  const size_t batch_seq_size = batch_size * seq_size;
  if (feature_count != 0 &&
      batch_seq_size > std::numeric_limits<size_t>::max() / feature_count) {
    throw Error("packed sequence is too large");
  }
  packed.values.assign(batch_seq_size * feature_count, pad_value);

  for (int64_t batch_index = 0; batch_index < packed.batch; ++batch_index) {
    const auto& array = arrays[static_cast<size_t>(batch_index)];
    const int64_t source_seq_len =
        static_cast<int64_t>(array.size() / static_cast<size_t>(feature_size));
    for (int64_t time_index = 0; time_index < source_seq_len; ++time_index) {
      const size_t source_offset =
          static_cast<size_t>(time_index * feature_size);
      const size_t target_offset = static_cast<size_t>(
          (batch_index * packed.seq_len + time_index) * packed.feature_size);
      std::copy_n(array.begin() + source_offset,
                  static_cast<size_t>(feature_size),
                  packed.values.begin() + target_offset);
    }
  }

  return packed;
}

std::pair<int64_t, int64_t> get_num_wins(
    int64_t n_frames,
    int64_t step,
    double min_coverage,
    const VoiceEncConfig& hp) {
  if (n_frames <= 0) {
    throw Error("n_frames must be positive");
  }
  if (step <= 0) {
    throw Error("step must be positive");
  }
  if (!(min_coverage > 0.0 && min_coverage <= 1.0)) {
    throw Error("min_coverage must be in (0, 1]");
  }

  const int64_t win_size = hp.ve_partial_frames;
  if (win_size <= 0) {
    throw Error("VoiceEncConfig.ve_partial_frames must be positive");
  }

  const int64_t available = std::max<int64_t>(n_frames - win_size + step, 0);
  int64_t n_wins = available / step;
  const int64_t remainder = available % step;
  const double coverage =
      static_cast<double>(remainder + (win_size - step)) / static_cast<double>(win_size);
  if (n_wins == 0 || coverage >= min_coverage) {
    ++n_wins;
  }
  const int64_t target_n = win_size + step * (n_wins - 1);
  return {n_wins, target_n};
}

int64_t get_frame_step(double overlap,
                       std::optional<double> rate,
                       const VoiceEncConfig& hp) {
  if (!(overlap >= 0.0 && overlap < 1.0)) {
    throw Error("overlap must be in [0, 1)");
  }
  if (hp.ve_partial_frames <= 0) {
    throw Error("VoiceEncConfig.ve_partial_frames must be positive");
  }

  int64_t frame_step = 0;
  if (rate.has_value()) {
    if (!(rate.value() > 0.0)) {
      throw Error("rate must be positive");
    }
    frame_step = static_cast<int64_t>(
        std::llround((static_cast<double>(hp.sample_rate) / rate.value()) /
                     static_cast<double>(hp.ve_partial_frames)));
  } else {
    frame_step = static_cast<int64_t>(
        std::llround(static_cast<double>(hp.ve_partial_frames) * (1.0 - overlap)));
  }
  if (!(frame_step > 0 && frame_step <= hp.ve_partial_frames)) {
    throw Error("computed frame step is outside (0, ve_partial_frames]");
  }
  return frame_step;
}

VoiceEncoderPartials stride_as_partials(const std::vector<float>& mel,
                                        int64_t n_frames,
                                        int64_t num_mels,
                                        const VoiceEncConfig& hp,
                                        double overlap,
                                        std::optional<double> rate,
                                        double min_coverage) {
  require_matrix_size(mel.size(), n_frames, num_mels, "mel");
  if (num_mels != hp.num_mels) {
    throw Error("mel channel count does not match VoiceEncConfig.num_mels");
  }

  const int64_t frame_step = get_frame_step(overlap, rate, hp);
  const auto [n_partials, target_len] =
      get_num_wins(n_frames, frame_step, min_coverage, hp);

  std::vector<float> normalized(static_cast<size_t>(target_len * hp.num_mels), 0.0f);
  const int64_t copied_frames = std::min(n_frames, target_len);
  std::copy_n(mel.begin(), static_cast<size_t>(copied_frames * hp.num_mels),
              normalized.begin());

  VoiceEncoderPartials result;
  result.n_partials = n_partials;
  result.frames_per_partial = hp.ve_partial_frames;
  result.num_mels = hp.num_mels;
  result.target_frames = target_len;
  result.frame_step = frame_step;
  result.values.resize(
      static_cast<size_t>(n_partials * hp.ve_partial_frames * hp.num_mels));

  for (int64_t partial = 0; partial < n_partials; ++partial) {
    const int64_t source_frame = partial * frame_step;
    for (int64_t frame = 0; frame < hp.ve_partial_frames; ++frame) {
      const size_t source_offset =
          static_cast<size_t>((source_frame + frame) * hp.num_mels);
      const size_t target_offset =
          static_cast<size_t>((partial * hp.ve_partial_frames + frame) * hp.num_mels);
      std::copy_n(normalized.begin() + source_offset, static_cast<size_t>(hp.num_mels),
                  result.values.begin() + target_offset);
    }
  }

  return result;
}

std::vector<float> utt_to_spk_embed(const std::vector<float>& utt_embeds,
                                    int64_t num_utterances,
                                    int64_t embed_size) {
  require_matrix_size(utt_embeds.size(), num_utterances, embed_size, "utt_embeds");

  std::vector<float> speaker(static_cast<size_t>(embed_size), 0.0f);
  for (int64_t row = 0; row < num_utterances; ++row) {
    for (int64_t col = 0; col < embed_size; ++col) {
      speaker[static_cast<size_t>(col)] +=
          utt_embeds[static_cast<size_t>(row * embed_size + col)] /
          static_cast<float>(num_utterances);
    }
  }

  const double norm = l2_norm(speaker);
  if (norm == 0.0) {
    throw Error("speaker embedding norm is zero");
  }
  for (float& value : speaker) {
    value = static_cast<float>(static_cast<double>(value) / norm);
  }
  return speaker;
}

double voice_similarity(const std::vector<float>& embed_x,
                        const std::vector<float>& embed_y) {
  if (embed_x.empty() || embed_x.size() != embed_y.size()) {
    throw Error("embedding vectors must be non-empty and have the same size");
  }
  double similarity = 0.0;
  for (size_t i = 0; i < embed_x.size(); ++i) {
    similarity += static_cast<double>(embed_x[i]) * static_cast<double>(embed_y[i]);
  }
  return similarity;
}

double voice_similarity(const std::vector<float>& embeds_x,
                        int64_t x_rows,
                        const std::vector<float>& embeds_y,
                        int64_t y_rows,
                        int64_t embed_size) {
  const std::vector<float> speaker_x = utt_to_spk_embed(embeds_x, x_rows, embed_size);
  const std::vector<float> speaker_y = utt_to_spk_embed(embeds_y, y_rows, embed_size);
  return voice_similarity(speaker_x, speaker_y);
}

std::vector<float> preemphasis(const std::vector<float>& wav, const VoiceEncConfig& hp) {
  if (wav.empty()) {
    return {};
  }
  if (hp.preemphasis == 0.0) {
    throw Error("VoiceEncConfig.preemphasis must be non-zero");
  }

  std::vector<float> emphasized(wav.size(), 0.0f);
  emphasized[0] = std::clamp(wav[0], -1.0f, 1.0f);
  for (size_t i = 1; i < wav.size(); ++i) {
    const double value =
        static_cast<double>(wav[i]) - hp.preemphasis * static_cast<double>(wav[i - 1]);
    emphasized[i] = static_cast<float>(std::clamp(value, -1.0, 1.0));
  }
  return emphasized;
}

std::vector<float> amp_to_db(const std::vector<float>& values, const VoiceEncConfig& hp) {
  if (!(hp.stft_magnitude_min > 0.0)) {
    throw Error("VoiceEncConfig.stft_magnitude_min must be positive");
  }

  std::vector<float> db_values;
  db_values.reserve(values.size());
  for (float value : values) {
    const double magnitude =
        std::max(static_cast<double>(value), hp.stft_magnitude_min);
    db_values.push_back(static_cast<float>(20.0 * std::log10(magnitude)));
  }
  return db_values;
}

std::vector<float> db_to_amp(const std::vector<float>& values) {
  std::vector<float> amplitudes;
  amplitudes.reserve(values.size());
  for (float value : values) {
    amplitudes.push_back(static_cast<float>(std::pow(10.0, static_cast<double>(value) * 0.05)));
  }
  return amplitudes;
}

std::vector<float> normalize_mels(const std::vector<float>& values,
                                  const VoiceEncConfig& hp,
                                  double headroom_db) {
  if (!(hp.stft_magnitude_min > 0.0)) {
    throw Error("VoiceEncConfig.stft_magnitude_min must be positive");
  }

  const double min_level_db = 20.0 * std::log10(hp.stft_magnitude_min);
  const double denominator = -min_level_db + headroom_db;
  if (denominator == 0.0) {
    throw Error("mel normalization denominator is zero");
  }

  std::vector<float> normalized;
  normalized.reserve(values.size());
  for (float value : values) {
    normalized.push_back(
        static_cast<float>((static_cast<double>(value) - min_level_db) / denominator));
  }
  return normalized;
}

VoiceEncoderMatrix mel_basis(const VoiceEncConfig& hp) {
  if (hp.sample_rate <= 0) {
    throw Error("VoiceEncConfig.sample_rate must be positive");
  }
  if (hp.n_fft <= 0) {
    throw Error("VoiceEncConfig.n_fft must be positive");
  }
  if (hp.num_mels <= 0) {
    throw Error("VoiceEncConfig.num_mels must be positive");
  }
  if (hp.fmin < 0 || hp.fmax <= hp.fmin) {
    throw Error("VoiceEncConfig mel frequency range is invalid");
  }
  if (hp.fmax > hp.sample_rate / 2) {
    throw Error("VoiceEncConfig.fmax must be no greater than Nyquist");
  }

  const int64_t n_freqs = hp.n_fft / 2 + 1;
  std::vector<double> fft_freqs(static_cast<size_t>(n_freqs));
  for (int64_t i = 0; i < n_freqs; ++i) {
    fft_freqs[static_cast<size_t>(i)] =
        static_cast<double>(hp.sample_rate) * i / static_cast<double>(hp.n_fft);
  }

  const int64_t mel_count = hp.num_mels + 2;
  const double mel_min = hz_to_mel(static_cast<double>(hp.fmin));
  const double mel_max = hz_to_mel(static_cast<double>(hp.fmax));
  std::vector<double> mel_f(static_cast<size_t>(mel_count));
  for (int64_t i = 0; i < mel_count; ++i) {
    const double mel = mel_min +
                       (mel_max - mel_min) * static_cast<double>(i) /
                           static_cast<double>(mel_count - 1);
    mel_f[static_cast<size_t>(i)] = mel_to_hz(mel);
  }

  VoiceEncoderMatrix basis;
  basis.rows = hp.num_mels;
  basis.cols = n_freqs;
  basis.values.assign(static_cast<size_t>(basis.rows * basis.cols), 0.0f);

  for (int64_t mel_index = 0; mel_index < hp.num_mels; ++mel_index) {
    const double lower_hz = mel_f[static_cast<size_t>(mel_index)];
    const double center_hz = mel_f[static_cast<size_t>(mel_index + 1)];
    const double upper_hz = mel_f[static_cast<size_t>(mel_index + 2)];
    const double lower_width = center_hz - lower_hz;
    const double upper_width = upper_hz - center_hz;
    if (!(lower_width > 0.0 && upper_width > 0.0)) {
      throw Error("computed mel band has non-positive width");
    }
    const double enorm = 2.0 / (upper_hz - lower_hz);
    for (int64_t freq_index = 0; freq_index < n_freqs; ++freq_index) {
      const double freq = fft_freqs[static_cast<size_t>(freq_index)];
      const double lower = (freq - lower_hz) / lower_width;
      const double upper = (upper_hz - freq) / upper_width;
      const double weight = std::max(0.0, std::min(lower, upper)) * enorm;
      basis.values[static_cast<size_t>(mel_index * n_freqs + freq_index)] =
          static_cast<float>(weight);
    }
  }

  return basis;
}

VoiceEncoderMatrix stft_magnitudes(const std::vector<float>& wav,
                                   const VoiceEncConfig& hp,
                                   bool pad) {
  if (wav.empty()) {
    throw Error("waveform must not be empty");
  }
  if (hp.n_fft <= 0 || hp.hop_size <= 0 || hp.win_size <= 0) {
    throw Error("VoiceEncConfig STFT sizes must be positive");
  }
  if (hp.win_size > hp.n_fft) {
    throw Error("VoiceEncConfig.win_size must not exceed n_fft");
  }
  if (!pad && wav.size() < static_cast<size_t>(hp.n_fft)) {
    throw Error("waveform is shorter than n_fft with center padding disabled");
  }

  const int64_t pad_width = pad ? hp.n_fft / 2 : 0;
  const int64_t padded_len = static_cast<int64_t>(wav.size()) + 2 * pad_width;
  const int64_t frame_count = 1 + (padded_len - hp.n_fft) / hp.hop_size;
  if (frame_count <= 0) {
    throw Error("computed STFT frame count is not positive");
  }
  const int64_t n_freqs = hp.n_fft / 2 + 1;
  const std::vector<float> base_window = hann_window(hp.win_size);
  std::vector<double> window(static_cast<size_t>(hp.n_fft), 0.0);
  const int64_t window_offset = (hp.n_fft - hp.win_size) / 2;
  for (int64_t i = 0; i < hp.win_size; ++i) {
    window[static_cast<size_t>(window_offset + i)] =
        static_cast<double>(base_window[static_cast<size_t>(i)]);
  }

  std::vector<double> cos_table(static_cast<size_t>(n_freqs * hp.n_fft));
  std::vector<double> sin_table(static_cast<size_t>(n_freqs * hp.n_fft));
  for (int64_t freq = 0; freq < n_freqs; ++freq) {
    for (int64_t sample = 0; sample < hp.n_fft; ++sample) {
      const double angle = -2.0 * kPi * static_cast<double>(freq * sample) /
                           static_cast<double>(hp.n_fft);
      const size_t offset = static_cast<size_t>(freq * hp.n_fft + sample);
      cos_table[offset] = std::cos(angle);
      sin_table[offset] = std::sin(angle);
    }
  }

  VoiceEncoderMatrix magnitudes;
  magnitudes.rows = n_freqs;
  magnitudes.cols = frame_count;
  magnitudes.values.assign(static_cast<size_t>(n_freqs * frame_count), 0.0f);
  for (int64_t frame = 0; frame < frame_count; ++frame) {
    const int64_t frame_start = frame * hp.hop_size - pad_width;
    std::vector<double> frame_values(static_cast<size_t>(hp.n_fft), 0.0);
    for (int64_t sample = 0; sample < hp.n_fft; ++sample) {
      const int64_t source_index = frame_start + sample;
      const int64_t input_index =
          pad ? reflect_index(source_index, static_cast<int64_t>(wav.size()))
              : source_index;
      frame_values[static_cast<size_t>(sample)] =
          static_cast<double>(wav[static_cast<size_t>(input_index)]) *
          window[static_cast<size_t>(sample)];
    }

    for (int64_t freq = 0; freq < n_freqs; ++freq) {
      double real = 0.0;
      double imag = 0.0;
      for (int64_t sample = 0; sample < hp.n_fft; ++sample) {
        const size_t table_offset = static_cast<size_t>(freq * hp.n_fft + sample);
        const double value = frame_values[static_cast<size_t>(sample)];
        real += value * cos_table[table_offset];
        imag += value * sin_table[table_offset];
      }
      magnitudes.values[static_cast<size_t>(freq * frame_count + frame)] =
          static_cast<float>(std::sqrt(real * real + imag * imag));
    }
  }

  return magnitudes;
}

VoiceEncoderMatrix melspectrogram(const std::vector<float>& wav,
                                  const VoiceEncConfig& hp,
                                  bool pad) {
  std::vector<float> prepared = wav;
  if (hp.preemphasis > 0.0) {
    prepared = preemphasis(wav, hp);
  }

  VoiceEncoderMatrix spec = stft_magnitudes(prepared, hp, pad);
  if (hp.mel_power != 1.0) {
    for (float& value : spec.values) {
      value = static_cast<float>(std::pow(static_cast<double>(value), hp.mel_power));
    }
  }

  const VoiceEncoderMatrix basis = mel_basis(hp);
  VoiceEncoderMatrix mel;
  mel.rows = basis.rows;
  mel.cols = spec.cols;
  mel.values.assign(static_cast<size_t>(mel.rows * mel.cols), 0.0f);
  for (int64_t mel_index = 0; mel_index < mel.rows; ++mel_index) {
    for (int64_t frame = 0; frame < mel.cols; ++frame) {
      double total = 0.0;
      for (int64_t freq = 0; freq < basis.cols; ++freq) {
        total += static_cast<double>(basis.at(mel_index, freq)) *
                 static_cast<double>(spec.at(freq, frame));
      }
      mel.values[static_cast<size_t>(mel_index * mel.cols + frame)] =
          static_cast<float>(total);
    }
  }

  if (hp.mel_type == "db") {
    mel.values = amp_to_db(mel.values, hp);
  } else if (hp.mel_type != "amp") {
    throw Error("VoiceEncConfig.mel_type must be amp or db");
  }

  if (hp.normalized_mels) {
    mel.values = normalize_mels(mel.values, hp);
  }
  return mel;
}

VoiceEncoderForwardResult voice_encoder_forward(const std::vector<float>& mels,
                                                int64_t batch,
                                                int64_t frames,
                                                const VoiceEncoderWeights& weights,
                                                const VoiceEncConfig& hp) {
  if (batch <= 0 || frames <= 0) {
    throw Error("VoiceEncoder forward batch and frames must be positive");
  }
  if (hp.num_mels <= 0 || hp.ve_hidden_size <= 0 || hp.speaker_embed_size <= 0) {
    throw Error("VoiceEncoder forward dimensions must be positive");
  }
  if (mels.size() != static_cast<size_t>(batch * frames * hp.num_mels)) {
    throw Error("VoiceEncoder forward mel size does not match shape");
  }
  if (weights.lstm_layers.empty()) {
    throw Error("VoiceEncoder forward requires at least one LSTM layer");
  }
  if (hp.normalized_mels) {
    for (const float value : mels) {
      if (value < 0.0f || value > 1.0f) {
        throw Error("VoiceEncoder normalized mels must be in [0, 1]");
      }
    }
  }

  std::vector<float> layer_input = mels;
  int64_t input_size = hp.num_mels;
  std::vector<float> final_hidden(static_cast<size_t>(batch * hp.ve_hidden_size),
                                  0.0f);
  for (size_t layer = 0; layer < weights.lstm_layers.size(); ++layer) {
    const VoiceEncoderLstmLayerWeights& layer_weights = weights.lstm_layers.at(layer);
    if (hp.ve_hidden_size > std::numeric_limits<int64_t>::max() / 4) {
      throw Error("VoiceEncoder LSTM gate count is too large");
    }
    const int64_t gate_count = 4 * hp.ve_hidden_size;
    if (layer_weights.weight_ih.size() !=
            static_cast<size_t>(gate_count * input_size) ||
        layer_weights.weight_hh.size() !=
            static_cast<size_t>(gate_count * hp.ve_hidden_size) ||
        layer_weights.bias_ih.size() != static_cast<size_t>(gate_count) ||
        layer_weights.bias_hh.size() != static_cast<size_t>(gate_count)) {
      throw Error("VoiceEncoder LSTM layer weight size does not match metadata");
    }

    std::vector<float> h(static_cast<size_t>(batch * hp.ve_hidden_size), 0.0f);
    std::vector<float> c(static_cast<size_t>(batch * hp.ve_hidden_size), 0.0f);
    std::vector<float> layer_output(
        static_cast<size_t>(batch * frames * hp.ve_hidden_size), 0.0f);
    for (int64_t t = 0; t < frames; ++t) {
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t hidden = 0; hidden < hp.ve_hidden_size; ++hidden) {
          double gates[4] = {0.0, 0.0, 0.0, 0.0};
          for (int64_t gate = 0; gate < 4; ++gate) {
            const int64_t gate_row = gate * hp.ve_hidden_size + hidden;
            double value =
                static_cast<double>(layer_weights.bias_ih.at(
                    static_cast<size_t>(gate_row))) +
                static_cast<double>(layer_weights.bias_hh.at(
                    static_cast<size_t>(gate_row)));
            for (int64_t input = 0; input < input_size; ++input) {
              const float x = layer_input.at(static_cast<size_t>(
                  (b * frames + t) * input_size + input));
              value += static_cast<double>(layer_weights.weight_ih.at(
                           static_cast<size_t>(gate_row * input_size + input))) *
                       static_cast<double>(x);
            }
            for (int64_t prev = 0; prev < hp.ve_hidden_size; ++prev) {
              const float prev_h =
                  h.at(static_cast<size_t>(b * hp.ve_hidden_size + prev));
              value += static_cast<double>(layer_weights.weight_hh.at(
                           static_cast<size_t>(gate_row * hp.ve_hidden_size + prev))) *
                       static_cast<double>(prev_h);
            }
            gates[gate] = value;
          }
          const double input_gate = sigmoid(gates[0]);
          const double forget_gate = sigmoid(gates[1]);
          const double cell_gate = std::tanh(gates[2]);
          const double output_gate = sigmoid(gates[3]);
          const size_t hidden_offset =
              static_cast<size_t>(b * hp.ve_hidden_size + hidden);
          const double cell =
              forget_gate * static_cast<double>(c.at(hidden_offset)) +
              input_gate * cell_gate;
          const double hidden_value = output_gate * std::tanh(cell);
          c.at(hidden_offset) = static_cast<float>(cell);
          h.at(hidden_offset) = static_cast<float>(hidden_value);
          layer_output.at(static_cast<size_t>(
              (b * frames + t) * hp.ve_hidden_size + hidden)) =
              static_cast<float>(hidden_value);
        }
      }
    }
    final_hidden = h;
    layer_input = std::move(layer_output);
    input_size = hp.ve_hidden_size;
  }

  if (weights.proj_weight.size() !=
          static_cast<size_t>(hp.speaker_embed_size * hp.ve_hidden_size) ||
      weights.proj_bias.size() != static_cast<size_t>(hp.speaker_embed_size)) {
    throw Error("VoiceEncoder projection weight size does not match metadata");
  }

  VoiceEncoderForwardResult result;
  result.batch = batch;
  result.embed_size = hp.speaker_embed_size;
  result.raw_embeds.assign(static_cast<size_t>(batch * hp.speaker_embed_size), 0.0f);
  result.embeds.assign(static_cast<size_t>(batch * hp.speaker_embed_size), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t embed = 0; embed < hp.speaker_embed_size; ++embed) {
      double value = static_cast<double>(
          weights.proj_bias.at(static_cast<size_t>(embed)));
      for (int64_t hidden = 0; hidden < hp.ve_hidden_size; ++hidden) {
        value += static_cast<double>(weights.proj_weight.at(static_cast<size_t>(
                     embed * hp.ve_hidden_size + hidden))) *
                 static_cast<double>(final_hidden.at(
                     static_cast<size_t>(b * hp.ve_hidden_size + hidden)));
      }
      if (hp.ve_final_relu && value < 0.0) {
        value = 0.0;
      }
      result.raw_embeds.at(static_cast<size_t>(b * hp.speaker_embed_size + embed)) =
          static_cast<float>(value);
    }

    double norm = 0.0;
    for (int64_t embed = 0; embed < hp.speaker_embed_size; ++embed) {
      const float value = result.raw_embeds.at(
          static_cast<size_t>(b * hp.speaker_embed_size + embed));
      norm += static_cast<double>(value) * static_cast<double>(value);
    }
    norm = std::sqrt(norm);
    if (norm <= 0.0) {
      throw Error("VoiceEncoder embedding norm is zero");
    }
    for (int64_t embed = 0; embed < hp.speaker_embed_size; ++embed) {
      result.embeds.at(static_cast<size_t>(b * hp.speaker_embed_size + embed)) =
          static_cast<float>(
              static_cast<double>(result.raw_embeds.at(
                  static_cast<size_t>(b * hp.speaker_embed_size + embed))) /
              norm);
    }
  }
  return result;
}

VoiceEncoderWeights voice_encoder_weights_from_state_dict(
    const VoiceEncConfig& hp,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (hp.num_mels <= 0 || hp.ve_hidden_size <= 0 || hp.speaker_embed_size <= 0) {
    throw Error("VoiceEncoder state_dict dimensions must be positive");
  }

  VoiceEncoderWeights weights;
  for (size_t layer = 0;; ++layer) {
    if (!has_any_lstm_layer_tensor(tensors, prefix, layer)) {
      if (layer == 0) {
        throw Error("VoiceEncoder state_dict missing tensor: " +
                    prefix + "lstm.weight_ih_l0");
      }
      break;
    }

    const std::string suffix = std::to_string(layer);
    const int64_t input_size = layer == 0 ? hp.num_mels : hp.ve_hidden_size;
    if (hp.ve_hidden_size > std::numeric_limits<int64_t>::max() / 4) {
      throw Error("VoiceEncoder LSTM gate count is too large");
    }
    const int64_t gate_count = 4 * hp.ve_hidden_size;
    VoiceEncoderLstmLayerWeights layer_weights;
    layer_weights.weight_ih =
        require_named_tensor_values(tensors,
                                    prefix + "lstm.weight_ih_l" + suffix,
                                    {gate_count, input_size},
                                    "VoiceEncoder LSTM");
    layer_weights.weight_hh =
        require_named_tensor_values(tensors,
                                    prefix + "lstm.weight_hh_l" + suffix,
                                    {gate_count, hp.ve_hidden_size},
                                    "VoiceEncoder LSTM");
    layer_weights.bias_ih =
        require_named_tensor_values(tensors,
                                    prefix + "lstm.bias_ih_l" + suffix,
                                    {gate_count},
                                    "VoiceEncoder LSTM");
    layer_weights.bias_hh =
        require_named_tensor_values(tensors,
                                    prefix + "lstm.bias_hh_l" + suffix,
                                    {gate_count},
                                    "VoiceEncoder LSTM");
    weights.lstm_layers.push_back(std::move(layer_weights));
  }

  weights.proj_weight =
      require_named_tensor_values(tensors,
                                  prefix + "proj.weight",
                                  {hp.speaker_embed_size, hp.ve_hidden_size},
                                  "VoiceEncoder projection");
  weights.proj_bias =
      require_named_tensor_values(tensors,
                                  prefix + "proj.bias",
                                  {hp.speaker_embed_size},
                                  "VoiceEncoder projection");
  return weights;
}

VoiceEncoderWeights voice_encoder_weights_from_checkpoint(const VoiceEncConfig& hp,
                                                          const std::string& path,
                                                          const std::string& prefix) {
  return voice_encoder_weights_from_state_dict(
      hp, load_checkpoint_as_named_float_tensors(path), prefix);
}

}  // namespace chatterbox
