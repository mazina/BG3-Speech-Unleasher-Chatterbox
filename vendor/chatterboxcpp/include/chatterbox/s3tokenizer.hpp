#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chatterbox/s3gen_utils.hpp"
#include "chatterbox/types.hpp"

namespace chatterbox {

struct S3TokenizerMatrix {
  std::vector<float> values;
  int64_t rows = 0;
  int64_t cols = 0;

  float at(int64_t row, int64_t col) const;
};

struct S3TokenizerFsqCodebookWeights {
  std::vector<float> project_down_weight;
  std::vector<float> project_down_bias;
};

struct S3TokenizerConv1dWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct S3TokenizerLinearWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct S3TokenizerLayerNormWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct S3TokenizerAudioEncoderConvInfo {
  int64_t n_mels = 128;
  int64_t n_state = 1280;
  int64_t stride = 2;
  int64_t kernel_size = 3;
  int64_t padding = 1;
};

struct S3TokenizerAudioEncoderConvWeights {
  S3TokenizerConv1dWeights conv1;
  S3TokenizerConv1dWeights conv2;
};

struct S3TokenizerAudioEncoderConvResult {
  FloatTensorData hidden;
  std::vector<int64_t> hidden_lengths;
  int64_t padded_time = 0;
};

struct S3TokenizerFsmnAttentionWeights {
  S3TokenizerLinearWeights query;
  S3TokenizerLinearWeights key;
  S3TokenizerLinearWeights value;
  S3TokenizerLinearWeights out;
  std::vector<float> fsmn_block_weight;
};

struct S3TokenizerResidualAttentionBlockInfo {
  int64_t n_state = 1280;
  int64_t n_head = 20;
  int64_t fsmn_kernel_size = 31;
  int64_t mlp_hidden_size = 5120;
  double layer_norm_eps = 1.0e-5;
  bool uses_rotary = true;
};

struct S3TokenizerResidualAttentionBlockWeights {
  S3TokenizerLayerNormWeights attn_ln;
  S3TokenizerFsmnAttentionWeights attn;
  S3TokenizerLayerNormWeights mlp_ln;
  S3TokenizerLinearWeights mlp_0;
  S3TokenizerLinearWeights mlp_2;
};

struct S3TokenizerV2Info {
  S3TokenizerAudioEncoderConvInfo conv;
  S3TokenizerResidualAttentionBlockInfo block;
  int64_t n_layer = 6;
  int64_t max_short_mel_frames = 3000;
  int64_t long_overlap_mel_frames = 400;
  int64_t long_overlap_seconds = 4;
  int64_t token_rate = 25;
};

struct S3TokenizerV2Weights {
  S3TokenizerAudioEncoderConvWeights conv;
  std::vector<S3TokenizerResidualAttentionBlockWeights> blocks;
  S3TokenizerFsqCodebookWeights fsq;
};

struct S3TokenizerV2EncoderResult {
  FloatTensorData hidden;
  std::vector<int64_t> hidden_lengths;
  int64_t padded_time = 0;
};

struct S3TokenizerV2QuantizeResult {
  std::vector<int64_t> codes;
  std::vector<int64_t> code_lengths;
  int64_t batch = 0;
  int64_t padded_code_time = 0;
};

int64_t s3_token_count_for_samples(int64_t sample_count,
                                   int sample_rate = kS3SampleRate);
int64_t s3_padded_sample_count(int64_t sample_count,
                               int sample_rate = kS3SampleRate);
Audio pad_s3_tokenizer_audio(const Audio& audio);
std::vector<Audio> pad_s3_tokenizer_audios(const std::vector<Audio>& audios);
int64_t s3_mel_frame_limit_for_tokens(int64_t max_tokens);
S3TokenizerMatrix s3_mel_filters(int64_t n_mels = 128);
S3TokenizerMatrix s3_log_mel_spectrogram(const std::vector<float>& audio,
                                         int64_t n_mels = 128,
                                         int64_t padding = 0);
std::vector<int64_t> s3_fsq_codebook_encode(
    const FloatTensorData& hidden,
    const S3TokenizerFsqCodebookWeights& weights);
S3TokenizerFsqCodebookWeights s3_fsq_codebook_weights_from_state_dict(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "quantizer._codebook.");
S3TokenizerAudioEncoderConvInfo s3_audio_encoder_conv_info(
    int64_t n_mels = 128,
    int64_t n_state = 1280,
    int64_t stride = 2);
S3TokenizerAudioEncoderConvResult s3_audio_encoder_conv_forward(
    const S3TokenizerAudioEncoderConvInfo& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerAudioEncoderConvWeights& weights);
S3TokenizerAudioEncoderConvWeights s3_audio_encoder_conv_weights_from_state_dict(
    const S3TokenizerAudioEncoderConvInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "encoder.");
S3TokenizerResidualAttentionBlockInfo s3_residual_attention_block_info(
    int64_t n_state = 1280,
    int64_t n_head = 20,
    int64_t fsmn_kernel_size = 31);
FloatTensorData s3_residual_attention_block_forward(
    const S3TokenizerResidualAttentionBlockInfo& info,
    const FloatTensorData& hidden,
    const std::vector<int64_t>& hidden_lengths,
    const S3TokenizerResidualAttentionBlockWeights& weights);
S3TokenizerResidualAttentionBlockWeights
s3_residual_attention_block_weights_from_state_dict(
    const S3TokenizerResidualAttentionBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "encoder.blocks.0.");
S3TokenizerV2Info s3_tokenizer_v2_info(int64_t n_mels = 128,
                                       int64_t n_state = 1280,
                                       int64_t n_head = 20,
                                       int64_t n_layer = 6,
                                       int64_t stride = 2,
                                       int64_t fsmn_kernel_size = 31);
S3TokenizerV2EncoderResult s3_tokenizer_v2_encoder_forward(
    const S3TokenizerV2Info& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerV2Weights& weights);
S3TokenizerV2QuantizeResult s3_tokenizer_v2_quantize_short(
    const S3TokenizerV2Info& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerV2Weights& weights);
S3TokenizerV2QuantizeResult s3_tokenizer_v2_quantize(
    const S3TokenizerV2Info& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerV2Weights& weights);
S3TokenizerV2Weights s3_tokenizer_v2_weights_from_state_dict(
    const S3TokenizerV2Info& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& encoder_prefix = "encoder.",
    const std::string& quantizer_prefix = "quantizer._codebook.");
S3TokenizerV2Weights s3_tokenizer_v2_weights_from_checkpoint(
    const S3TokenizerV2Info& info,
    const std::string& path,
    const std::string& encoder_prefix = "encoder.",
    const std::string& quantizer_prefix = "quantizer._codebook.");

}  // namespace chatterbox
