#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "chatterbox/types.hpp"

namespace chatterbox {

class PerthWatermarker {
 public:
  struct ConvLayer {
    int input_channels = 0;
    int output_channels = 0;
    int kernel_size = 0;
    bool activation = false;
    std::vector<float> weights;
    std::vector<float> bias;
  };

  static PerthWatermarker from_file(const std::filesystem::path& path);

  Audio apply(const Audio& audio) const;
  float detect(const Audio& audio) const;

 private:
  int sample_rate_ = 32000;
  int n_fft_ = 2048;
  int hop_size_ = 320;
  int window_size_ = 2048;
  int subband_ = 128;
  float stft_magnitude_min_ = 1.0e-9f;
  std::vector<ConvLayer> encoder_layers_;
  std::vector<ConvLayer> decoder_slow_layers_;
  std::vector<ConvLayer> decoder_normal_layers_;
  std::vector<ConvLayer> decoder_fast_layers_;
};

}  // namespace chatterbox
