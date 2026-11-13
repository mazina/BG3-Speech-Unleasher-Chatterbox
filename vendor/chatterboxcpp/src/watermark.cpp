#include "chatterbox/watermark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#include "chatterbox/audio.hpp"

namespace chatterbox {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kPerthHeadroomDb = 15.0f;

uint32_t read_u32(std::istream& in) {
  std::array<unsigned char, 4> bytes{};
  in.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  if (!in) {
    throw Error("unexpected end of Perth encoder file");
  }
  return static_cast<uint32_t>(bytes[0]) |
         (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) |
         (static_cast<uint32_t>(bytes[3]) << 24);
}

int32_t read_i32(std::istream& in) {
  return static_cast<int32_t>(read_u32(in));
}

float read_f32(std::istream& in) {
  const uint32_t bits = read_u32(in);
  float value = 0.0f;
  static_assert(sizeof(bits) == sizeof(value), "float must be 32-bit");
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void read_f32_vector(std::istream& in, std::vector<float>& values) {
  for (float& value : values) {
    value = read_f32(in);
  }
}

PerthWatermarker::ConvLayer read_conv_layer(std::istream& in) {
  PerthWatermarker::ConvLayer layer;
  layer.output_channels = read_i32(in);
  layer.input_channels = read_i32(in);
  layer.kernel_size = read_i32(in);
  layer.activation = read_i32(in) != 0;
  if (layer.output_channels <= 0 || layer.input_channels <= 0 || layer.kernel_size <= 0 ||
      layer.kernel_size % 2 == 0) {
    throw Error("invalid PerTh convolution layer");
  }
  const size_t weight_count = static_cast<size_t>(layer.output_channels) *
                              static_cast<size_t>(layer.input_channels) *
                              static_cast<size_t>(layer.kernel_size);
  layer.weights.resize(weight_count);
  layer.bias.resize(static_cast<size_t>(layer.output_channels));
  read_f32_vector(in, layer.weights);
  read_f32_vector(in, layer.bias);
  return layer;
}

std::vector<PerthWatermarker::ConvLayer> read_layers(std::istream& in) {
  const int layer_count = read_i32(in);
  if (layer_count <= 0) {
    throw Error("invalid PerTh layer count");
  }
  std::vector<PerthWatermarker::ConvLayer> layers;
  layers.reserve(static_cast<size_t>(layer_count));
  for (int i = 0; i < layer_count; ++i) {
    layers.push_back(read_conv_layer(in));
  }
  return layers;
}

std::vector<float> hann_window(int size) {
  std::vector<float> window(static_cast<size_t>(size));
  for (int i = 0; i < size; ++i) {
    window[static_cast<size_t>(i)] =
        0.5f - 0.5f * std::cos(2.0f * kPi * static_cast<float>(i) / static_cast<float>(size));
  }
  return window;
}

size_t reflect_index(int64_t index, size_t size) {
  if (size <= 1) {
    return 0;
  }
  const int64_t max = static_cast<int64_t>(size) - 1;
  while (index < 0 || index > max) {
    if (index < 0) {
      index = -index;
    }
    if (index > max) {
      index = 2 * max - index;
    }
  }
  return static_cast<size_t>(index);
}

void fft(std::vector<std::complex<float>>& a, bool inverse) {
  const size_t n = a.size();
  for (size_t i = 1, j = 0; i < n; ++i) {
    size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      std::swap(a[i], a[j]);
    }
  }

  for (size_t len = 2; len <= n; len <<= 1) {
    const float angle = 2.0f * kPi / static_cast<float>(len) * (inverse ? 1.0f : -1.0f);
    const std::complex<float> wlen(std::cos(angle), std::sin(angle));
    for (size_t i = 0; i < n; i += len) {
      std::complex<float> w(1.0f, 0.0f);
      for (size_t j = 0; j < len / 2; ++j) {
        const std::complex<float> u = a[i + j];
        const std::complex<float> v = a[i + j + len / 2] * w;
        a[i + j] = u + v;
        a[i + j + len / 2] = u - v;
        w *= wlen;
      }
    }
  }

  if (inverse) {
    const float scale = 1.0f / static_cast<float>(n);
    for (auto& value : a) {
      value *= scale;
    }
  }
}

struct MagPhase {
  std::vector<float> magnitude;
  std::vector<float> phase;
  size_t freq_bins = 0;
  size_t frames = 0;
};

MagPhase signal_to_magphase(const std::vector<float>& signal,
                            int n_fft,
                            int hop_size,
                            float stft_magnitude_min) {
  if (signal.empty()) {
    return {};
  }

  const int pad = n_fft / 2;
  const size_t frames = signal.size() / static_cast<size_t>(hop_size) + 1;
  const size_t freq_bins = static_cast<size_t>(n_fft / 2 + 1);
  const std::vector<float> window = hann_window(n_fft);
  const float min_level_db = 20.0f * std::log10(stft_magnitude_min);
  const float denom = -min_level_db + kPerthHeadroomDb;

  MagPhase out;
  out.freq_bins = freq_bins;
  out.frames = frames;
  out.magnitude.assign(freq_bins * frames, 0.0f);
  out.phase.assign(freq_bins * frames, 0.0f);

  std::vector<std::complex<float>> buffer(static_cast<size_t>(n_fft));
  for (size_t frame = 0; frame < frames; ++frame) {
    const int64_t start = static_cast<int64_t>(frame * static_cast<size_t>(hop_size)) - pad;
    for (int i = 0; i < n_fft; ++i) {
      const size_t source = reflect_index(start + i, signal.size());
      buffer[static_cast<size_t>(i)] =
          std::complex<float>(signal[source] * window[static_cast<size_t>(i)], 0.0f);
    }

    fft(buffer, false);
    for (size_t freq = 0; freq < freq_bins; ++freq) {
      const float amp = std::max(std::abs(buffer[freq]), stft_magnitude_min);
      const float db = 20.0f * std::log10(amp);
      out.magnitude[freq * frames + frame] = (db - min_level_db) / denom;
      out.phase[freq * frames + frame] = std::atan2(buffer[freq].imag(), buffer[freq].real());
    }
  }
  return out;
}

std::vector<float> magphase_to_signal(const MagPhase& spec,
                                      int n_fft,
                                      int hop_size,
                                      float stft_magnitude_min) {
  if (spec.frames == 0 || spec.freq_bins == 0) {
    return {};
  }

  const size_t total = (spec.frames - 1) * static_cast<size_t>(hop_size) +
                       static_cast<size_t>(n_fft);
  const size_t crop_start = static_cast<size_t>(n_fft / 2);
  const size_t crop_len = (spec.frames - 1) * static_cast<size_t>(hop_size);
  const size_t freq_bins = static_cast<size_t>(n_fft / 2 + 1);
  const std::vector<float> window = hann_window(n_fft);
  const float min_level_db = 20.0f * std::log10(stft_magnitude_min);
  const float denom = -min_level_db + kPerthHeadroomDb;

  std::vector<float> ola(total, 0.0f);
  std::vector<float> envelope(total, 0.0f);
  std::vector<std::complex<float>> buffer(static_cast<size_t>(n_fft));

  for (size_t frame = 0; frame < spec.frames; ++frame) {
    std::fill(buffer.begin(), buffer.end(), std::complex<float>(0.0f, 0.0f));
    for (size_t freq = 0; freq < freq_bins; ++freq) {
      const float normalized_db = spec.magnitude[freq * spec.frames + frame] * denom + min_level_db;
      const float amp = std::pow(10.0f, std::min(normalized_db / 20.0f, 10.0f));
      const float phase = spec.phase[freq * spec.frames + frame];
      buffer[freq] = std::polar(amp, phase);
    }
    for (size_t freq = 1; freq + 1 < freq_bins; ++freq) {
      buffer[static_cast<size_t>(n_fft) - freq] = std::conj(buffer[freq]);
    }

    fft(buffer, true);
    const size_t offset = frame * static_cast<size_t>(hop_size);
    for (int i = 0; i < n_fft; ++i) {
      const size_t index = offset + static_cast<size_t>(i);
      const float win = window[static_cast<size_t>(i)];
      ola[index] += buffer[static_cast<size_t>(i)].real() * win;
      envelope[index] += win * win;
    }
  }

  std::vector<float> out(crop_len, 0.0f);
  for (size_t i = 0; i < crop_len && crop_start + i < ola.size(); ++i) {
    const float env = envelope[crop_start + i];
    out[i] = env > 1.0e-11f ? ola[crop_start + i] / env : 0.0f;
  }
  return out;
}

std::vector<float> conv1d(const std::vector<float>& input,
                          int input_channels,
                          size_t frames,
                          const PerthWatermarker::ConvLayer& layer) {
  if (input_channels != layer.input_channels) {
    throw Error("PerTh encoder layer channel mismatch");
  }
  std::vector<float> out(static_cast<size_t>(layer.output_channels) * frames, 0.0f);
  const int pad = layer.kernel_size / 2;
  for (int oc = 0; oc < layer.output_channels; ++oc) {
    for (size_t t = 0; t < frames; ++t) {
      float sum = layer.bias[static_cast<size_t>(oc)];
      for (int ic = 0; ic < layer.input_channels; ++ic) {
        for (int k = 0; k < layer.kernel_size; ++k) {
          const int64_t src_t = static_cast<int64_t>(t) + k - pad;
          if (src_t < 0 || src_t >= static_cast<int64_t>(frames)) {
            continue;
          }
          const size_t w_index =
              (static_cast<size_t>(oc) * static_cast<size_t>(layer.input_channels) +
               static_cast<size_t>(ic)) *
                  static_cast<size_t>(layer.kernel_size) +
              static_cast<size_t>(k);
          sum += input[static_cast<size_t>(ic) * frames + static_cast<size_t>(src_t)] *
                 layer.weights[w_index];
        }
      }
      if (layer.activation && sum < 0.0f) {
        sum *= 0.01f;
      }
      out[static_cast<size_t>(oc) * frames + t] = sum;
    }
  }
  return out;
}

std::vector<float> run_encoder_layers(const std::vector<float>& sub_mag,
                                      size_t frames,
                                      const std::vector<PerthWatermarker::ConvLayer>& layers) {
  std::vector<float> current = sub_mag;
  int channels = layers.empty() ? 0 : layers.front().input_channels;
  for (const auto& layer : layers) {
    current = conv1d(current, channels, frames, layer);
    channels = layer.output_channels;
  }
  return current;
}

std::vector<float> time_lerp(const std::vector<float>& input,
                             int channels,
                             size_t frames,
                             size_t output_frames) {
  if (frames == output_frames) {
    return input;
  }
  std::vector<float> out(static_cast<size_t>(channels) * output_frames, 0.0f);
  if (frames == 0 || output_frames == 0) {
    return out;
  }
  for (int c = 0; c < channels; ++c) {
    for (size_t t = 0; t < output_frames; ++t) {
      const double src = output_frames == 1
                             ? 0.0
                             : static_cast<double>(t) * static_cast<double>(frames - 1) /
                                   static_cast<double>(output_frames - 1);
      const size_t left = static_cast<size_t>(std::floor(src));
      const size_t right = std::min(left + 1, frames - 1);
      const double frac = src - static_cast<double>(left);
      const float a = input[static_cast<size_t>(c) * frames + left];
      const float b = input[static_cast<size_t>(c) * frames + right];
      out[static_cast<size_t>(c) * output_frames + t] =
          static_cast<float>(static_cast<double>(a) * (1.0 - frac) +
                             static_cast<double>(b) * frac);
    }
  }
  return out;
}

std::vector<float> time_nearest(const std::vector<float>& input,
                                size_t frames,
                                size_t output_frames) {
  std::vector<float> out(output_frames, 0.0f);
  if (frames == 0 || output_frames == 0) {
    return out;
  }
  for (size_t t = 0; t < output_frames; ++t) {
    const size_t src = std::min(static_cast<size_t>(
                                    std::floor(static_cast<double>(t) *
                                               static_cast<double>(frames) /
                                               static_cast<double>(output_frames))),
                                frames - 1);
    out[t] = input[src];
  }
  return out;
}

std::vector<float> magmask(const MagPhase& spec) {
  std::vector<float> mask(spec.frames, 0.0f);
  std::vector<float> energy(spec.frames, 0.0f);
  float max_energy = 0.0f;
  for (size_t t = 0; t < spec.frames; ++t) {
    float sum = 0.0f;
    for (size_t f = 0; f < spec.freq_bins; ++f) {
      sum += spec.magnitude[f * spec.frames + t];
    }
    energy[t] = sum;
    max_energy = std::max(max_energy, sum);
  }
  const float threshold = max_energy * 0.05f;
  for (size_t t = 0; t < spec.frames; ++t) {
    mask[t] = energy[t] > threshold ? 1.0f : 0.0f;
  }
  return mask;
}

std::vector<float> subband_magnitude(const MagPhase& spec, int subband) {
  std::vector<float> sub_mag(static_cast<size_t>(subband) * spec.frames);
  for (int f = 0; f < subband; ++f) {
    std::copy_n(spec.magnitude.begin() + static_cast<size_t>(f) * spec.frames,
                spec.frames,
                sub_mag.begin() + static_cast<size_t>(f) * spec.frames);
  }
  return sub_mag;
}

float masked_mean_channel(const std::vector<float>& values,
                          size_t channel,
                          size_t frames,
                          const std::vector<float>& mask) {
  double total = 0.0;
  double weight = 0.0;
  for (size_t t = 0; t < frames; ++t) {
    total += static_cast<double>(values[channel * frames + t]) * mask[t];
    weight += mask[t];
  }
  if (weight <= 0.0) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return static_cast<float>(total / weight);
}

std::pair<float, float> decoder_branch(const std::vector<float>& subband,
                                       size_t frames,
                                       size_t branch_frames,
                                       const std::vector<float>& mask,
                                       const std::vector<PerthWatermarker::ConvLayer>& layers) {
  std::vector<float> scaled = time_lerp(subband, layers.front().input_channels, frames,
                                        branch_frames);
  std::vector<float> out = run_encoder_layers(scaled, branch_frames, layers);
  if (out.size() != 2 * branch_frames) {
    throw Error("PerTh decoder branch produced unexpected shape");
  }
  std::vector<float> branch_mask = time_nearest(mask, frames, branch_frames);
  const float attn = masked_mean_channel(out, 0, branch_frames, branch_mask);
  const float watermark = masked_mean_channel(out, 1, branch_frames, branch_mask);
  return {attn, watermark};
}

}  // namespace

PerthWatermarker PerthWatermarker::from_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw Error("failed to open Perth encoder file: " + path.string());
  }

  std::array<char, 8> magic{};
  in.read(magic.data(), magic.size());
  if (!in || std::string(magic.data(), magic.size()) != "CBPERTH1") {
    throw Error("invalid Perth encoder file: " + path.string());
  }

  const int version = read_i32(in);
  if (version != 1 && version != 2) {
    throw Error("unsupported Perth encoder version: " + std::to_string(version));
  }

  PerthWatermarker watermarker;
  watermarker.sample_rate_ = read_i32(in);
  watermarker.n_fft_ = read_i32(in);
  watermarker.hop_size_ = read_i32(in);
  watermarker.window_size_ = read_i32(in);
  watermarker.subband_ = read_i32(in);
  watermarker.stft_magnitude_min_ = read_f32(in);

  if (watermarker.window_size_ != watermarker.n_fft_) {
    throw Error("PerTh encoder currently requires window_size == n_fft");
  }
  if (watermarker.n_fft_ <= 0 || (watermarker.n_fft_ & (watermarker.n_fft_ - 1)) != 0) {
    throw Error("PerTh encoder requires power-of-two n_fft");
  }
  if (watermarker.hop_size_ <= 0 || watermarker.subband_ <= 0) {
    throw Error("invalid PerTh encoder dimensions");
  }

  watermarker.encoder_layers_ = read_layers(in);
  if (version >= 2) {
    watermarker.decoder_slow_layers_ = read_layers(in);
    watermarker.decoder_normal_layers_ = read_layers(in);
    watermarker.decoder_fast_layers_ = read_layers(in);
  }

  return watermarker;
}

Audio PerthWatermarker::apply(const Audio& audio) const {
  if (audio.samples.empty()) {
    return audio;
  }

  Audio work = audio.sample_rate == sample_rate_ ? audio : resample_linear(audio, sample_rate_);
  if (work.samples.size() <= static_cast<size_t>(n_fft_ / 2)) {
    return audio;
  }

  MagPhase spec = signal_to_magphase(work.samples, n_fft_, hop_size_, stft_magnitude_min_);
  if (spec.frames == 0 || spec.freq_bins <= static_cast<size_t>(subband_)) {
    return audio;
  }

  std::vector<float> mask = magmask(spec);
  std::vector<float> sub_mag = subband_magnitude(spec, subband_);

  std::vector<float> residual = run_encoder_layers(sub_mag, spec.frames, encoder_layers_);
  if (residual.size() != sub_mag.size()) {
    throw Error("PerTh encoder produced unexpected residual shape");
  }

  for (int f = 0; f < subband_; ++f) {
    for (size_t t = 0; t < spec.frames; ++t) {
      spec.magnitude[static_cast<size_t>(f) * spec.frames + t] +=
          residual[static_cast<size_t>(f) * spec.frames + t] * mask[t];
    }
  }

  Audio watermarked;
  watermarked.sample_rate = sample_rate_;
  watermarked.samples = magphase_to_signal(spec, n_fft_, hop_size_, stft_magnitude_min_);
  if (audio.sample_rate != sample_rate_) {
    watermarked = resample_linear(watermarked, audio.sample_rate);
  }
  return watermarked;
}

float PerthWatermarker::detect(const Audio& audio) const {
  if (decoder_slow_layers_.empty() || decoder_normal_layers_.empty() ||
      decoder_fast_layers_.empty()) {
    throw Error("PerTh decoder weights are not present in this model file");
  }
  if (audio.samples.empty()) {
    return std::numeric_limits<float>::quiet_NaN();
  }

  Audio work = audio.sample_rate == sample_rate_ ? audio : resample_linear(audio, sample_rate_);
  if (work.samples.size() <= static_cast<size_t>(n_fft_ / 2)) {
    return std::numeric_limits<float>::quiet_NaN();
  }

  MagPhase spec = signal_to_magphase(work.samples, n_fft_, hop_size_, stft_magnitude_min_);
  if (spec.frames == 0 || spec.freq_bins <= static_cast<size_t>(subband_)) {
    return std::numeric_limits<float>::quiet_NaN();
  }

  const std::vector<float> mask = magmask(spec);
  const std::vector<float> sub_mag = subband_magnitude(spec, subband_);
  const size_t slow_frames = std::max<size_t>(1, static_cast<size_t>(spec.frames * 1.25));
  const size_t normal_frames = spec.frames;
  const size_t fast_frames = std::max<size_t>(1, static_cast<size_t>(spec.frames * 0.75));

  const auto slow = decoder_branch(sub_mag, spec.frames, slow_frames, mask,
                                   decoder_slow_layers_);
  const auto normal = decoder_branch(sub_mag, spec.frames, normal_frames, mask,
                                     decoder_normal_layers_);
  const auto fast = decoder_branch(sub_mag, spec.frames, fast_frames, mask,
                                   decoder_fast_layers_);

  const float max_attn = std::max({slow.first, normal.first, fast.first});
  const float slow_exp = std::exp(slow.first - max_attn);
  const float normal_exp = std::exp(normal.first - max_attn);
  const float fast_exp = std::exp(fast.first - max_attn);
  const float denom = slow_exp + normal_exp + fast_exp;
  const float confidence =
      (slow.second * slow_exp + normal.second * normal_exp + fast.second * fast_exp) / denom;
  return std::max(0.0f, std::min(1.0f, confidence));
}

}  // namespace chatterbox
