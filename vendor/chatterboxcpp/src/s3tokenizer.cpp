#include "chatterbox/s3tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

#include "chatterbox/voice_encoder.hpp"

namespace chatterbox {

namespace {

VoiceEncConfig s3_log_mel_config(int64_t n_mels) {
  if (n_mels <= 0) {
    throw Error("n_mels must be positive");
  }
  VoiceEncConfig hp;
  hp.num_mels = n_mels;
  hp.sample_rate = kS3SampleRate;
  hp.n_fft = 400;
  hp.hop_size = S3_HOP;
  hp.win_size = 400;
  hp.fmin = 0;
  hp.fmax = kS3SampleRate / 2;
  hp.preemphasis = 0.0;
  hp.mel_power = 2.0;
  hp.mel_type = "amp";
  hp.normalized_mels = false;
  return hp;
}

S3TokenizerMatrix to_s3_matrix(const VoiceEncoderMatrix& matrix) {
  S3TokenizerMatrix out;
  out.values = matrix.values;
  out.rows = matrix.rows;
  out.cols = matrix.cols;
  return out;
}

size_t checked_tensor_value_count(const std::vector<int64_t>& shape,
                                  const char* message) {
  size_t total = 1;
  for (const int64_t dim : shape) {
    if (dim < 0) {
      throw Error(message);
    }
    if (dim == 0) {
      return 0;
    }
    if (total > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      throw Error(message);
    }
    total *= static_cast<size_t>(dim);
  }
  return total;
}

const NamedFloatTensor* find_named_tensor(const std::vector<NamedFloatTensor>& tensors,
                                          const std::string& name) {
  for (const NamedFloatTensor& tensor : tensors) {
    if (tensor.name == name) {
      return &tensor;
    }
  }
  return nullptr;
}

std::vector<float> copy_required_tensor(const std::vector<NamedFloatTensor>& tensors,
                                        const std::string& name,
                                        const std::vector<int64_t>& shape,
                                        const char* owner) {
  const NamedFloatTensor* tensor = find_named_tensor(tensors, name);
  if (tensor == nullptr) {
    throw Error(std::string(owner) + " missing tensor: " + name);
  }
  if (tensor->tensor.shape != shape) {
    throw Error(std::string(owner) + " tensor shape mismatch: " + name);
  }
  const size_t expected = checked_tensor_value_count(
      shape, "S3 tokenizer tensor shape is too large");
  if (tensor->tensor.values.size() != expected) {
    throw Error(std::string(owner) + " tensor values do not match shape: " + name);
  }
  return tensor->tensor.values;
}

int64_t conv1d_output_length(int64_t input_length,
                             int64_t kernel_size,
                             int64_t stride,
                             int64_t padding) {
  if (input_length <= 0 || kernel_size <= 0 || stride <= 0 || padding < 0) {
    throw Error("S3 tokenizer Conv1d length arguments are invalid");
  }
  const int64_t numerator = input_length + 2 * padding - (kernel_size - 1) - 1;
  const int64_t output = numerator / stride + 1;
  if (output <= 0) {
    throw Error("S3 tokenizer Conv1d output length must be positive");
  }
  return output;
}

void apply_time_mask_nct(FloatTensorData& tensor,
                         const std::vector<int64_t>& lengths,
                         const char* owner) {
  if (tensor.shape.size() != 3) {
    throw Error(std::string(owner) + " tensor rank must be 3");
  }
  const size_t count = checked_tensor_value_count(
      tensor.shape, "S3 tokenizer mask tensor shape is too large");
  if (tensor.values.size() != count) {
    throw Error(std::string(owner) + " tensor values do not match shape");
  }
  const int64_t batch = tensor.shape.at(0);
  const int64_t channels = tensor.shape.at(1);
  const int64_t time = tensor.shape.at(2);
  if (lengths.size() != static_cast<size_t>(batch)) {
    throw Error(std::string(owner) + " length count must match batch");
  }
  for (int64_t b = 0; b < batch; ++b) {
    if (lengths.at(static_cast<size_t>(b)) < 0 ||
        lengths.at(static_cast<size_t>(b)) > time) {
      throw Error(std::string(owner) + " length is outside tensor time range");
    }
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = lengths.at(static_cast<size_t>(b)); t < time; ++t) {
        tensor.values.at(static_cast<size_t>((b * channels + c) * time + t)) = 0.0f;
      }
    }
  }
}

FloatTensorData conv1d_nct_forward(const FloatTensorData& input,
                                   int64_t in_channels,
                                   int64_t out_channels,
                                   int64_t kernel_size,
                                   int64_t stride,
                                   int64_t padding,
                                   const S3TokenizerConv1dWeights& weights,
                                   const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const size_t input_count = checked_tensor_value_count(
      input.shape, "S3 tokenizer Conv1d input shape is too large");
  if (input.values.size() != input_count) {
    throw Error(std::string(owner) + " input values do not match shape");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(2);
  if (input.shape.at(1) != in_channels || batch <= 0) {
    throw Error(std::string(owner) + " input channel count mismatch");
  }
  if (weights.weight.size() !=
          static_cast<size_t>(out_channels * in_channels * kernel_size) ||
      weights.bias.size() != static_cast<size_t>(out_channels)) {
    throw Error(std::string(owner) + " weight shape mismatch");
  }

  const int64_t output_time =
      conv1d_output_length(time, kernel_size, stride, padding);
  FloatTensorData output;
  output.shape = {batch, out_channels, output_time};
  const size_t output_count = checked_tensor_value_count(
      output.shape, "S3 tokenizer Conv1d output shape is too large");
  output.values.assign(output_count, 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t oc = 0; oc < out_channels; ++oc) {
      for (int64_t ot = 0; ot < output_time; ++ot) {
        double sum = static_cast<double>(weights.bias.at(static_cast<size_t>(oc)));
        for (int64_t ic = 0; ic < in_channels; ++ic) {
          for (int64_t k = 0; k < kernel_size; ++k) {
            const int64_t it = ot * stride + k - padding;
            if (it < 0 || it >= time) {
              continue;
            }
            const size_t input_offset =
                static_cast<size_t>((b * in_channels + ic) * time + it);
            const size_t weight_offset =
                static_cast<size_t>((oc * in_channels + ic) * kernel_size + k);
            sum += static_cast<double>(input.values.at(input_offset)) *
                   static_cast<double>(weights.weight.at(weight_offset));
          }
        }
        output.values.at(static_cast<size_t>((b * out_channels + oc) *
                                             output_time + ot)) =
            static_cast<float>(sum);
      }
    }
  }
  return output;
}

void gelu_in_place(FloatTensorData& tensor) {
  constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
  for (float& value : tensor.values) {
    const double x = static_cast<double>(value);
    value = static_cast<float>(0.5 * x * (1.0 + std::erf(x * kInvSqrt2)));
  }
}

FloatTensorData channels_time_to_time_channels(const FloatTensorData& input,
                                               const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " tensor rank must be 3");
  }
  const size_t count = checked_tensor_value_count(
      input.shape, "S3 tokenizer transpose shape is too large");
  if (input.values.size() != count) {
    throw Error(std::string(owner) + " tensor values do not match shape");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  FloatTensorData output;
  output.shape = {batch, time, channels};
  output.values.assign(count, 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < time; ++t) {
        output.values.at(static_cast<size_t>((b * time + t) * channels + c)) =
            input.values.at(static_cast<size_t>((b * channels + c) * time + t));
      }
    }
  }
  return output;
}

FloatTensorData s3_layer_norm_last_dim_forward(
    const FloatTensorData& input,
    const S3TokenizerLayerNormWeights& weights,
    double eps,
    const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " tensor rank must be 3");
  }
  const size_t count = checked_tensor_value_count(
      input.shape, "S3 tokenizer layer norm shape is too large");
  if (input.values.size() != count) {
    throw Error(std::string(owner) + " tensor values do not match shape");
  }
  if (eps <= 0.0) {
    throw Error(std::string(owner) + " eps must be positive");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  const int64_t channels = input.shape.at(2);
  if (batch <= 0 || time <= 0 || channels <= 0) {
    throw Error(std::string(owner) + " tensor dimensions are invalid");
  }
  if (weights.weight.size() != static_cast<size_t>(channels) ||
      weights.bias.size() != static_cast<size_t>(channels)) {
    throw Error(std::string(owner) + " weight shape mismatch");
  }

  FloatTensorData output = input;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      double mean = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        mean += static_cast<double>(input.values.at(
            static_cast<size_t>((b * time + t) * channels + c)));
      }
      mean /= static_cast<double>(channels);

      double variance = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        const double delta = static_cast<double>(input.values.at(
                                 static_cast<size_t>((b * time + t) * channels + c))) -
                             mean;
        variance += delta * delta;
      }
      variance /= static_cast<double>(channels);
      const double inv_std = 1.0 / std::sqrt(variance + eps);

      for (int64_t c = 0; c < channels; ++c) {
        const size_t offset = static_cast<size_t>((b * time + t) * channels + c);
        const double norm =
            (static_cast<double>(input.values.at(offset)) - mean) * inv_std;
        output.values.at(offset) = static_cast<float>(
            norm * static_cast<double>(weights.weight.at(static_cast<size_t>(c))) +
            static_cast<double>(weights.bias.at(static_cast<size_t>(c))));
      }
    }
  }
  return output;
}

FloatTensorData linear_last_dim_forward(const FloatTensorData& input,
                                        int64_t in_features,
                                        int64_t out_features,
                                        const S3TokenizerLinearWeights& weights,
                                        bool require_bias,
                                        const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const size_t input_count = checked_tensor_value_count(
      input.shape, "S3 tokenizer linear input shape is too large");
  if (input.values.size() != input_count) {
    throw Error(std::string(owner) + " input values do not match shape");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  if (batch <= 0 || time <= 0 || input.shape.at(2) != in_features ||
      in_features <= 0 || out_features <= 0) {
    throw Error(std::string(owner) + " input shape mismatch");
  }
  const size_t expected_weight = checked_tensor_value_count(
      {out_features, in_features}, "S3 tokenizer linear weight shape is too large");
  if (weights.weight.size() != expected_weight) {
    throw Error(std::string(owner) + " weight shape mismatch");
  }
  const bool use_bias = !weights.bias.empty();
  if (require_bias && !use_bias) {
    throw Error(std::string(owner) + " bias is required");
  }
  if (use_bias && weights.bias.size() != static_cast<size_t>(out_features)) {
    throw Error(std::string(owner) + " bias shape mismatch");
  }

  FloatTensorData output;
  output.shape = {batch, time, out_features};
  const size_t output_count = checked_tensor_value_count(
      output.shape, "S3 tokenizer linear output shape is too large");
  output.values.assign(output_count, 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      for (int64_t o = 0; o < out_features; ++o) {
        double sum = use_bias
                         ? static_cast<double>(weights.bias.at(static_cast<size_t>(o)))
                         : 0.0;
        for (int64_t i = 0; i < in_features; ++i) {
          const size_t input_offset =
              static_cast<size_t>((b * time + t) * in_features + i);
          const size_t weight_offset = static_cast<size_t>(o * in_features + i);
          sum += static_cast<double>(input.values.at(input_offset)) *
                 static_cast<double>(weights.weight.at(weight_offset));
        }
        output.values.at(static_cast<size_t>((b * time + t) * out_features + o)) =
            static_cast<float>(sum);
      }
    }
  }
  return output;
}

void apply_rotary_qk(FloatTensorData& q,
                     FloatTensorData& k,
                     int64_t n_head,
                     const char* owner) {
  if (q.shape != k.shape || q.shape.size() != 3) {
    throw Error(std::string(owner) + " rotary q/k shape mismatch");
  }
  const int64_t batch = q.shape.at(0);
  const int64_t time = q.shape.at(1);
  const int64_t channels = q.shape.at(2);
  if (batch <= 0 || time <= 0 || channels <= 0 || n_head <= 0 ||
      channels % n_head != 0) {
    throw Error(std::string(owner) + " rotary dimensions are invalid");
  }
  const int64_t head_dim = channels / n_head;
  if (head_dim % 2 != 0) {
    throw Error(std::string(owner) + " rotary head dimension must be even");
  }
  const int64_t half = head_dim / 2;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      for (int64_t h = 0; h < n_head; ++h) {
        for (int64_t i = 0; i < half; ++i) {
          const double angle =
              static_cast<double>(t) *
              std::pow(10000.0, -2.0 * static_cast<double>(i) /
                                      static_cast<double>(head_dim));
          const double cos_value = std::cos(angle);
          const double sin_value = std::sin(angle);
          const size_t left_offset =
              static_cast<size_t>((b * time + t) * channels + h * head_dim + i);
          const size_t right_offset = static_cast<size_t>(
              (b * time + t) * channels + h * head_dim + half + i);

          const double q_left = static_cast<double>(q.values.at(left_offset));
          const double q_right = static_cast<double>(q.values.at(right_offset));
          q.values.at(left_offset) =
              static_cast<float>(q_left * cos_value - q_right * sin_value);
          q.values.at(right_offset) =
              static_cast<float>(q_right * cos_value + q_left * sin_value);

          const double k_left = static_cast<double>(k.values.at(left_offset));
          const double k_right = static_cast<double>(k.values.at(right_offset));
          k.values.at(left_offset) =
              static_cast<float>(k_left * cos_value - k_right * sin_value);
          k.values.at(right_offset) =
              static_cast<float>(k_right * cos_value + k_left * sin_value);
        }
      }
    }
  }
}

FloatTensorData fsmn_memory_forward(const FloatTensorData& value,
                                    const std::vector<int64_t>& lengths,
                                    int64_t kernel_size,
                                    const std::vector<float>& fsmn_weight,
                                    const char* owner) {
  if (value.shape.size() != 3) {
    throw Error(std::string(owner) + " value rank must be 3");
  }
  const size_t count = checked_tensor_value_count(
      value.shape, "S3 tokenizer FSMN value shape is too large");
  if (value.values.size() != count) {
    throw Error(std::string(owner) + " value values do not match shape");
  }
  const int64_t batch = value.shape.at(0);
  const int64_t time = value.shape.at(1);
  const int64_t channels = value.shape.at(2);
  if (batch <= 0 || time <= 0 || channels <= 0 || kernel_size <= 0) {
    throw Error(std::string(owner) + " dimensions are invalid");
  }
  if (lengths.size() != static_cast<size_t>(batch)) {
    throw Error(std::string(owner) + " length count must match batch");
  }
  const size_t expected_weight = checked_tensor_value_count(
      {channels, 1, kernel_size}, "S3 tokenizer FSMN weight shape is too large");
  if (fsmn_weight.size() != expected_weight) {
    throw Error(std::string(owner) + " FSMN weight shape mismatch");
  }
  const int64_t left_padding = (kernel_size - 1) / 2;

  FloatTensorData output;
  output.shape = value.shape;
  output.values.assign(count, 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t length = lengths.at(static_cast<size_t>(b));
    if (length <= 0 || length > time) {
      throw Error(std::string(owner) + " length is outside tensor time range");
    }
    for (int64_t t = 0; t < time; ++t) {
      const bool valid_t = t < length;
      for (int64_t c = 0; c < channels; ++c) {
        double conv = 0.0;
        for (int64_t k = 0; k < kernel_size; ++k) {
          const int64_t source_t = t + k - left_padding;
          if (source_t < 0 || source_t >= length) {
            continue;
          }
          conv += static_cast<double>(fsmn_weight.at(
                      static_cast<size_t>((c * 1) * kernel_size + k))) *
                  static_cast<double>(value.values.at(static_cast<size_t>(
                      (b * time + source_t) * channels + c)));
        }
        const size_t offset = static_cast<size_t>((b * time + t) * channels + c);
        output.values.at(offset) =
            valid_t ? static_cast<float>(
                          conv + static_cast<double>(value.values.at(offset)))
                    : 0.0f;
      }
    }
  }
  return output;
}

FloatTensorData s3_fsmn_attention_forward(
    const S3TokenizerResidualAttentionBlockInfo& info,
    const FloatTensorData& input,
    const std::vector<int64_t>& lengths,
    const S3TokenizerFsmnAttentionWeights& weights) {
  if (input.shape.size() != 3) {
    throw Error("S3 tokenizer FSMN attention input rank must be 3");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  const int64_t channels = input.shape.at(2);
  if (batch <= 0 || time <= 0 || channels != info.n_state ||
      info.n_state <= 0 || info.n_head <= 0 || info.n_state % info.n_head != 0) {
    throw Error("S3 tokenizer FSMN attention shape mismatch");
  }
  if (lengths.size() != static_cast<size_t>(batch)) {
    throw Error("S3 tokenizer FSMN attention length count must match batch");
  }
  const int64_t head_dim = info.n_state / info.n_head;
  if (head_dim <= 0 || head_dim % 2 != 0) {
    throw Error("S3 tokenizer FSMN attention head dimension must be positive and even");
  }

  FloatTensorData q = linear_last_dim_forward(
      input, info.n_state, info.n_state, weights.query, true,
      "S3 tokenizer FSMN attention query");
  FloatTensorData k = linear_last_dim_forward(
      input, info.n_state, info.n_state, weights.key, false,
      "S3 tokenizer FSMN attention key");
  const FloatTensorData v = linear_last_dim_forward(
      input, info.n_state, info.n_state, weights.value, true,
      "S3 tokenizer FSMN attention value");
  if (info.uses_rotary) {
    apply_rotary_qk(q, k, info.n_head, "S3 tokenizer FSMN attention");
  }
  const FloatTensorData fsm_memory = fsmn_memory_forward(
      v, lengths, info.fsmn_kernel_size, weights.fsmn_block_weight,
      "S3 tokenizer FSMN attention");

  FloatTensorData attention;
  attention.shape = {batch, time, info.n_state};
  attention.values.assign(static_cast<size_t>(batch * time * info.n_state), 0.0f);
  const double scale = std::pow(static_cast<double>(head_dim), -0.25);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t length = lengths.at(static_cast<size_t>(b));
    if (length <= 0 || length > time) {
      throw Error("S3 tokenizer FSMN attention length is outside tensor time range");
    }
    for (int64_t h = 0; h < info.n_head; ++h) {
      for (int64_t qt = 0; qt < time; ++qt) {
        std::vector<double> scores(static_cast<size_t>(time), -1.0e10);
        double max_score = -std::numeric_limits<double>::infinity();
        for (int64_t kt = 0; kt < time; ++kt) {
          if (kt >= length) {
            continue;
          }
          double score = 0.0;
          for (int64_t d = 0; d < head_dim; ++d) {
            const size_t q_offset = static_cast<size_t>(
                (b * time + qt) * info.n_state + h * head_dim + d);
            const size_t k_offset = static_cast<size_t>(
                (b * time + kt) * info.n_state + h * head_dim + d);
            score += static_cast<double>(q.values.at(q_offset)) * scale *
                     static_cast<double>(k.values.at(k_offset)) * scale;
          }
          scores.at(static_cast<size_t>(kt)) = score;
          max_score = std::max(max_score, score);
        }
        double denominator = 0.0;
        for (int64_t kt = 0; kt < time; ++kt) {
          if (kt >= length) {
            continue;
          }
          const double weight =
              std::exp(scores.at(static_cast<size_t>(kt)) - max_score);
          scores.at(static_cast<size_t>(kt)) = weight;
          denominator += weight;
        }
        if (denominator <= 0.0) {
          throw Error("S3 tokenizer FSMN attention softmax denominator must be positive");
        }
        for (int64_t kt = 0; kt < length; ++kt) {
          const double attention_weight = scores.at(static_cast<size_t>(kt)) / denominator;
          for (int64_t d = 0; d < head_dim; ++d) {
            const size_t out_offset = static_cast<size_t>(
                (b * time + qt) * info.n_state + h * head_dim + d);
            const size_t v_offset = static_cast<size_t>(
                (b * time + kt) * info.n_state + h * head_dim + d);
            attention.values.at(out_offset) +=
                static_cast<float>(attention_weight *
                                   static_cast<double>(v.values.at(v_offset)));
          }
        }
      }
    }
  }

  FloatTensorData projected = linear_last_dim_forward(
      attention, info.n_state, info.n_state, weights.out, true,
      "S3 tokenizer FSMN attention out");
  for (size_t i = 0; i < projected.values.size(); ++i) {
    projected.values.at(i) += fsm_memory.values.at(i);
  }
  return projected;
}

struct S3TokenizerSegmentInfo {
  int64_t batch_index = 0;
  bool is_long_audio = false;
};

std::vector<int64_t> merge_tokenized_segments(
    const std::vector<std::vector<int64_t>>& tokenized_segments,
    int64_t overlap_seconds,
    int64_t token_rate) {
  if (overlap_seconds < 0 || token_rate <= 0) {
    throw Error("S3 tokenizer V2 merge arguments are invalid");
  }
  const int64_t overlap_tokens = (overlap_seconds / 2) * token_rate;
  std::vector<int64_t> merged;
  for (size_t i = 0; i < tokenized_segments.size(); ++i) {
    const std::vector<int64_t>& tokens = tokenized_segments.at(i);
    const int64_t size = static_cast<int64_t>(tokens.size());
    const int64_t left = i == 0 ? 0 : overlap_tokens;
    const int64_t right =
        i + 1 == tokenized_segments.size() ? size : size - overlap_tokens;
    if (left >= right || left >= size || right <= 0) {
      continue;
    }
    const int64_t clamped_left = std::max<int64_t>(0, left);
    const int64_t clamped_right = std::min<int64_t>(size, right);
    for (int64_t index = clamped_left; index < clamped_right; ++index) {
      merged.push_back(tokens.at(static_cast<size_t>(index)));
    }
  }
  return merged;
}

}  // namespace

float S3TokenizerMatrix::at(int64_t row, int64_t col) const {
  if (row < 0 || row >= rows || col < 0 || col >= cols) {
    throw Error("S3TokenizerMatrix index out of range");
  }
  return values.at(static_cast<size_t>(row * cols + col));
}

int64_t s3_token_count_for_samples(int64_t sample_count, int sample_rate) {
  if (sample_count < 0) {
    throw Error("sample_count must be non-negative");
  }
  if (sample_rate <= 0) {
    throw Error("sample_rate must be positive");
  }
  const double tokens =
      static_cast<double>(sample_count) / static_cast<double>(sample_rate) *
      static_cast<double>(kS3TokenRate);
  return static_cast<int64_t>(std::ceil(tokens));
}

int64_t s3_padded_sample_count(int64_t sample_count, int sample_rate) {
  const int64_t token_count = s3_token_count_for_samples(sample_count, sample_rate);
  const double intended_length =
      static_cast<double>(token_count) *
      (static_cast<double>(sample_rate) / static_cast<double>(kS3TokenRate));
  return static_cast<int64_t>(intended_length);
}

Audio pad_s3_tokenizer_audio(const Audio& audio) {
  const int64_t padded_count =
      s3_padded_sample_count(static_cast<int64_t>(audio.samples.size()), audio.sample_rate);
  if (padded_count < static_cast<int64_t>(audio.samples.size())) {
    throw Error("S3 tokenizer padded length is shorter than source audio");
  }

  Audio out = audio;
  out.samples.resize(static_cast<size_t>(padded_count), 0.0f);
  return out;
}

std::vector<Audio> pad_s3_tokenizer_audios(const std::vector<Audio>& audios) {
  std::vector<Audio> out;
  out.reserve(audios.size());
  for (const Audio& audio : audios) {
    out.push_back(pad_s3_tokenizer_audio(audio));
  }
  return out;
}

int64_t s3_mel_frame_limit_for_tokens(int64_t max_tokens) {
  if (max_tokens < 0) {
    throw Error("max_tokens must be non-negative");
  }
  return max_tokens * 4;
}

S3TokenizerMatrix s3_mel_filters(int64_t n_mels) {
  return to_s3_matrix(mel_basis(s3_log_mel_config(n_mels)));
}

S3TokenizerMatrix s3_log_mel_spectrogram(const std::vector<float>& audio,
                                         int64_t n_mels,
                                         int64_t padding) {
  if (audio.empty()) {
    throw Error("audio must not be empty");
  }
  if (padding < 0) {
    throw Error("padding must be non-negative");
  }

  const VoiceEncConfig hp = s3_log_mel_config(n_mels);
  if (static_cast<size_t>(padding) >
      std::numeric_limits<size_t>::max() - audio.size()) {
    throw Error("padded audio is too large");
  }
  std::vector<float> prepared = audio;
  prepared.resize(audio.size() + static_cast<size_t>(padding), 0.0f);

  const VoiceEncoderMatrix spec = stft_magnitudes(prepared, hp, true);
  const int64_t feature_frames = spec.cols - 1;
  if (feature_frames <= 0) {
    throw Error("S3 tokenizer log-mel spectrogram has no frames after final-frame drop");
  }
  const VoiceEncoderMatrix filters = mel_basis(hp);

  S3TokenizerMatrix out;
  out.rows = filters.rows;
  out.cols = feature_frames;
  out.values.assign(static_cast<size_t>(out.rows * out.cols), 0.0f);

  float max_log = -std::numeric_limits<float>::infinity();
  for (int64_t mel = 0; mel < out.rows; ++mel) {
    for (int64_t frame = 0; frame < out.cols; ++frame) {
      double mel_spec = 0.0;
      for (int64_t freq = 0; freq < filters.cols; ++freq) {
        const double magnitude = static_cast<double>(spec.at(freq, frame));
        mel_spec += static_cast<double>(filters.at(mel, freq)) * magnitude * magnitude;
      }
      const float log_value = static_cast<float>(
          std::log10(std::max(mel_spec, 1.0e-10)));
      out.values[static_cast<size_t>(mel * out.cols + frame)] = log_value;
      max_log = std::max(max_log, log_value);
    }
  }

  const float floor = max_log - 8.0f;
  for (float& value : out.values) {
    value = (std::max(value, floor) + 4.0f) / 4.0f;
  }

  return out;
}

std::vector<int64_t> s3_fsq_codebook_encode(
    const FloatTensorData& hidden,
    const S3TokenizerFsqCodebookWeights& weights) {
  if (hidden.shape.size() != 3) {
    throw Error("S3 tokenizer FSQ hidden tensor rank must be 3");
  }
  const int64_t batch = hidden.shape.at(0);
  const int64_t time = hidden.shape.at(1);
  const int64_t dim = hidden.shape.at(2);
  if (batch <= 0 || time < 0 || dim <= 0) {
    throw Error("S3 tokenizer FSQ hidden dimensions are invalid");
  }
  const size_t hidden_count = checked_tensor_value_count(
      hidden.shape, "S3 tokenizer FSQ hidden shape is too large");
  if (hidden.values.size() != hidden_count) {
    throw Error("S3 tokenizer FSQ hidden values do not match shape");
  }
  if (weights.project_down_weight.size() != static_cast<size_t>(8 * dim) ||
      weights.project_down_bias.size() != static_cast<size_t>(8)) {
    throw Error("S3 tokenizer FSQ project_down weight shape mismatch");
  }

  constexpr double kFsqlScale = 0.9990000128746033;
  constexpr int64_t kLevel = 3;
  int64_t powers[8];
  powers[0] = 1;
  for (int64_t i = 1; i < 8; ++i) {
    powers[i] = powers[i - 1] * kLevel;
  }

  std::vector<int64_t> tokens(static_cast<size_t>(batch * time), 0);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      int64_t token = 0;
      for (int64_t q = 0; q < 8; ++q) {
        double projected =
            static_cast<double>(weights.project_down_bias.at(static_cast<size_t>(q)));
        for (int64_t d = 0; d < dim; ++d) {
          const size_t hidden_offset =
              static_cast<size_t>((b * time + t) * dim + d);
          const size_t weight_offset = static_cast<size_t>(q * dim + d);
          projected += static_cast<double>(hidden.values.at(hidden_offset)) *
                       static_cast<double>(weights.project_down_weight.at(weight_offset));
        }
        const int64_t digit =
            static_cast<int64_t>(std::round(std::tanh(projected) * kFsqlScale)) + 1;
        if (digit < 0 || digit >= kLevel) {
          throw Error("S3 tokenizer FSQ digit out of range");
        }
        token += digit * powers[q];
      }
      tokens.at(static_cast<size_t>(b * time + t)) = token;
    }
  }
  return tokens;
}

S3TokenizerFsqCodebookWeights s3_fsq_codebook_weights_from_state_dict(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  S3TokenizerFsqCodebookWeights weights;
  const NamedFloatTensor* weight =
      find_named_tensor(tensors, prefix + "project_down.weight");
  if (weight == nullptr) {
    throw Error("S3 tokenizer FSQ missing tensor: " + prefix + "project_down.weight");
  }
  if (weight->tensor.shape.size() != 2 || weight->tensor.shape.at(0) != 8 ||
      weight->tensor.shape.at(1) <= 0) {
    throw Error("S3 tokenizer FSQ project_down.weight shape mismatch");
  }
  const int64_t dim = weight->tensor.shape.at(1);
  weights.project_down_weight =
      copy_required_tensor(tensors,
                           prefix + "project_down.weight",
                           {8, dim},
                           "S3 tokenizer FSQ");
  weights.project_down_bias =
      copy_required_tensor(tensors,
                           prefix + "project_down.bias",
                           {8},
                           "S3 tokenizer FSQ");
  return weights;
}

S3TokenizerAudioEncoderConvInfo s3_audio_encoder_conv_info(
    int64_t n_mels,
    int64_t n_state,
    int64_t stride) {
  if (n_mels <= 0 || n_state <= 0 || stride <= 0) {
    throw Error("S3 tokenizer audio encoder conv dimensions must be positive");
  }
  S3TokenizerAudioEncoderConvInfo info;
  info.n_mels = n_mels;
  info.n_state = n_state;
  info.stride = stride;
  info.kernel_size = 3;
  info.padding = 1;
  return info;
}

S3TokenizerAudioEncoderConvResult s3_audio_encoder_conv_forward(
    const S3TokenizerAudioEncoderConvInfo& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerAudioEncoderConvWeights& weights) {
  if (mel.shape.size() != 3) {
    throw Error("S3 tokenizer audio encoder mel rank must be 3");
  }
  const int64_t batch = mel.shape.at(0);
  const int64_t channels = mel.shape.at(1);
  const int64_t time = mel.shape.at(2);
  if (batch <= 0 || channels != info.n_mels || time <= 0) {
    throw Error("S3 tokenizer audio encoder mel shape mismatch");
  }
  if (mel_lengths.size() != static_cast<size_t>(batch)) {
    throw Error("S3 tokenizer audio encoder mel length count must match batch");
  }
  for (const int64_t length : mel_lengths) {
    if (length <= 0 || length > time) {
      throw Error("S3 tokenizer audio encoder mel length is outside tensor time range");
    }
  }

  FloatTensorData hidden = mel;
  apply_time_mask_nct(hidden, mel_lengths, "S3 tokenizer audio encoder input mask");
  hidden = conv1d_nct_forward(hidden,
                              info.n_mels,
                              info.n_state,
                              info.kernel_size,
                              info.stride,
                              info.padding,
                              weights.conv1,
                              "S3 tokenizer audio encoder conv1");
  gelu_in_place(hidden);

  std::vector<int64_t> hidden_lengths;
  hidden_lengths.reserve(mel_lengths.size());
  for (const int64_t length : mel_lengths) {
    hidden_lengths.push_back(
        conv1d_output_length(length, info.kernel_size, info.stride, info.padding));
  }
  apply_time_mask_nct(hidden, hidden_lengths, "S3 tokenizer audio encoder conv1 mask");
  hidden = conv1d_nct_forward(hidden,
                              info.n_state,
                              info.n_state,
                              info.kernel_size,
                              2,
                              info.padding,
                              weights.conv2,
                              "S3 tokenizer audio encoder conv2");
  gelu_in_place(hidden);

  std::vector<int64_t> output_lengths;
  output_lengths.reserve(hidden_lengths.size());
  for (const int64_t length : hidden_lengths) {
    output_lengths.push_back(
        conv1d_output_length(length, info.kernel_size, 2, info.padding));
  }

  S3TokenizerAudioEncoderConvResult result;
  result.padded_time = hidden.shape.at(2);
  result.hidden_lengths = std::move(output_lengths);
  result.hidden = channels_time_to_time_channels(hidden, "S3 tokenizer audio encoder");
  return result;
}

S3TokenizerAudioEncoderConvWeights s3_audio_encoder_conv_weights_from_state_dict(
    const S3TokenizerAudioEncoderConvInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  S3TokenizerAudioEncoderConvWeights weights;
  weights.conv1.weight = copy_required_tensor(tensors,
                                              prefix + "conv1.weight",
                                              {info.n_state,
                                               info.n_mels,
                                               info.kernel_size},
                                              "S3 tokenizer audio encoder");
  weights.conv1.bias = copy_required_tensor(tensors,
                                            prefix + "conv1.bias",
                                            {info.n_state},
                                            "S3 tokenizer audio encoder");
  weights.conv2.weight = copy_required_tensor(tensors,
                                              prefix + "conv2.weight",
                                              {info.n_state,
                                               info.n_state,
                                               info.kernel_size},
                                              "S3 tokenizer audio encoder");
  weights.conv2.bias = copy_required_tensor(tensors,
                                            prefix + "conv2.bias",
                                            {info.n_state},
                                            "S3 tokenizer audio encoder");
  return weights;
}

S3TokenizerResidualAttentionBlockInfo s3_residual_attention_block_info(
    int64_t n_state,
    int64_t n_head,
    int64_t fsmn_kernel_size) {
  if (n_state <= 0 || n_head <= 0 || fsmn_kernel_size <= 0) {
    throw Error("S3 tokenizer residual attention block dimensions must be positive");
  }
  if (n_state % n_head != 0) {
    throw Error("S3 tokenizer residual attention block n_head must divide n_state");
  }
  if ((n_state / n_head) % 2 != 0) {
    throw Error("S3 tokenizer residual attention block head dimension must be even");
  }
  if (n_state > std::numeric_limits<int64_t>::max() / 4) {
    throw Error("S3 tokenizer residual attention block MLP size is too large");
  }
  S3TokenizerResidualAttentionBlockInfo info;
  info.n_state = n_state;
  info.n_head = n_head;
  info.fsmn_kernel_size = fsmn_kernel_size;
  info.mlp_hidden_size = n_state * 4;
  info.layer_norm_eps = 1.0e-5;
  info.uses_rotary = true;
  return info;
}

FloatTensorData s3_residual_attention_block_forward(
    const S3TokenizerResidualAttentionBlockInfo& info,
    const FloatTensorData& hidden,
    const std::vector<int64_t>& hidden_lengths,
    const S3TokenizerResidualAttentionBlockWeights& weights) {
  if (hidden.shape.size() != 3) {
    throw Error("S3 tokenizer residual attention block hidden rank must be 3");
  }
  const int64_t batch = hidden.shape.at(0);
  const int64_t time = hidden.shape.at(1);
  const int64_t channels = hidden.shape.at(2);
  if (batch <= 0 || time <= 0 || channels != info.n_state ||
      info.n_state <= 0 || info.n_head <= 0 || info.n_state % info.n_head != 0 ||
      info.mlp_hidden_size <= 0 || info.fsmn_kernel_size <= 0) {
    throw Error("S3 tokenizer residual attention block hidden shape mismatch");
  }
  const size_t hidden_count = checked_tensor_value_count(
      hidden.shape, "S3 tokenizer residual attention block hidden shape is too large");
  if (hidden.values.size() != hidden_count) {
    throw Error("S3 tokenizer residual attention block hidden values do not match shape");
  }
  if (hidden_lengths.size() != static_cast<size_t>(batch)) {
    throw Error("S3 tokenizer residual attention block length count must match batch");
  }
  for (const int64_t length : hidden_lengths) {
    if (length <= 0 || length > time) {
      throw Error("S3 tokenizer residual attention block length is outside tensor time range");
    }
  }

  const FloatTensorData attn_norm = s3_layer_norm_last_dim_forward(
      hidden, weights.attn_ln, info.layer_norm_eps,
      "S3 tokenizer residual attention block attn_ln");
  const FloatTensorData attn = s3_fsmn_attention_forward(
      info, attn_norm, hidden_lengths, weights.attn);

  FloatTensorData residual = hidden;
  for (size_t i = 0; i < residual.values.size(); ++i) {
    residual.values.at(i) += attn.values.at(i);
  }

  FloatTensorData mlp_norm = s3_layer_norm_last_dim_forward(
      residual, weights.mlp_ln, info.layer_norm_eps,
      "S3 tokenizer residual attention block mlp_ln");
  FloatTensorData mlp_hidden = linear_last_dim_forward(
      mlp_norm, info.n_state, info.mlp_hidden_size, weights.mlp_0, true,
      "S3 tokenizer residual attention block mlp.0");
  gelu_in_place(mlp_hidden);
  const FloatTensorData mlp_out = linear_last_dim_forward(
      mlp_hidden, info.mlp_hidden_size, info.n_state, weights.mlp_2, true,
      "S3 tokenizer residual attention block mlp.2");
  for (size_t i = 0; i < residual.values.size(); ++i) {
    residual.values.at(i) += mlp_out.values.at(i);
  }
  return residual;
}

S3TokenizerResidualAttentionBlockWeights
s3_residual_attention_block_weights_from_state_dict(
    const S3TokenizerResidualAttentionBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  S3TokenizerResidualAttentionBlockWeights weights;
  weights.attn_ln.weight = copy_required_tensor(tensors,
                                                prefix + "attn_ln.weight",
                                                {info.n_state},
                                                "S3 tokenizer residual block");
  weights.attn_ln.bias = copy_required_tensor(tensors,
                                              prefix + "attn_ln.bias",
                                              {info.n_state},
                                              "S3 tokenizer residual block");
  weights.attn.query.weight = copy_required_tensor(tensors,
                                                   prefix + "attn.query.weight",
                                                   {info.n_state, info.n_state},
                                                   "S3 tokenizer residual block");
  weights.attn.query.bias = copy_required_tensor(tensors,
                                                 prefix + "attn.query.bias",
                                                 {info.n_state},
                                                 "S3 tokenizer residual block");
  weights.attn.key.weight = copy_required_tensor(tensors,
                                                 prefix + "attn.key.weight",
                                                 {info.n_state, info.n_state},
                                                 "S3 tokenizer residual block");
  weights.attn.value.weight = copy_required_tensor(tensors,
                                                   prefix + "attn.value.weight",
                                                   {info.n_state, info.n_state},
                                                   "S3 tokenizer residual block");
  weights.attn.value.bias = copy_required_tensor(tensors,
                                                 prefix + "attn.value.bias",
                                                 {info.n_state},
                                                 "S3 tokenizer residual block");
  weights.attn.out.weight = copy_required_tensor(tensors,
                                                 prefix + "attn.out.weight",
                                                 {info.n_state, info.n_state},
                                                 "S3 tokenizer residual block");
  weights.attn.out.bias = copy_required_tensor(tensors,
                                               prefix + "attn.out.bias",
                                               {info.n_state},
                                               "S3 tokenizer residual block");
  weights.attn.fsmn_block_weight = copy_required_tensor(
      tensors,
      prefix + "attn.fsmn_block.weight",
      {info.n_state, 1, info.fsmn_kernel_size},
      "S3 tokenizer residual block");
  weights.mlp_ln.weight = copy_required_tensor(tensors,
                                               prefix + "mlp_ln.weight",
                                               {info.n_state},
                                               "S3 tokenizer residual block");
  weights.mlp_ln.bias = copy_required_tensor(tensors,
                                             prefix + "mlp_ln.bias",
                                             {info.n_state},
                                             "S3 tokenizer residual block");
  weights.mlp_0.weight = copy_required_tensor(tensors,
                                              prefix + "mlp.0.weight",
                                              {info.mlp_hidden_size, info.n_state},
                                              "S3 tokenizer residual block");
  weights.mlp_0.bias = copy_required_tensor(tensors,
                                            prefix + "mlp.0.bias",
                                            {info.mlp_hidden_size},
                                            "S3 tokenizer residual block");
  weights.mlp_2.weight = copy_required_tensor(tensors,
                                              prefix + "mlp.2.weight",
                                              {info.n_state, info.mlp_hidden_size},
                                              "S3 tokenizer residual block");
  weights.mlp_2.bias = copy_required_tensor(tensors,
                                            prefix + "mlp.2.bias",
                                            {info.n_state},
                                            "S3 tokenizer residual block");
  return weights;
}

S3TokenizerV2Info s3_tokenizer_v2_info(int64_t n_mels,
                                       int64_t n_state,
                                       int64_t n_head,
                                       int64_t n_layer,
                                       int64_t stride,
                                       int64_t fsmn_kernel_size) {
  if (n_layer <= 0) {
    throw Error("S3 tokenizer V2 layer count must be positive");
  }
  S3TokenizerV2Info info;
  info.conv = s3_audio_encoder_conv_info(n_mels, n_state, stride);
  info.block = s3_residual_attention_block_info(n_state, n_head, fsmn_kernel_size);
  info.n_layer = n_layer;
  info.max_short_mel_frames = 3000;
  info.long_overlap_mel_frames = 400;
  info.long_overlap_seconds = 4;
  info.token_rate = 25;
  return info;
}

S3TokenizerV2EncoderResult s3_tokenizer_v2_encoder_forward(
    const S3TokenizerV2Info& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerV2Weights& weights) {
  if (info.n_layer <= 0) {
    throw Error("S3 tokenizer V2 layer count must be positive");
  }
  if (weights.blocks.size() != static_cast<size_t>(info.n_layer)) {
    throw Error("S3 tokenizer V2 block weight count must match layer count");
  }
  S3TokenizerAudioEncoderConvResult conv = s3_audio_encoder_conv_forward(
      info.conv, mel, mel_lengths, weights.conv);
  FloatTensorData hidden = conv.hidden;
  for (int64_t layer = 0; layer < info.n_layer; ++layer) {
    hidden = s3_residual_attention_block_forward(
        info.block,
        hidden,
        conv.hidden_lengths,
        weights.blocks.at(static_cast<size_t>(layer)));
  }

  S3TokenizerV2EncoderResult result;
  result.hidden = std::move(hidden);
  result.hidden_lengths = std::move(conv.hidden_lengths);
  result.padded_time = result.hidden.shape.at(1);
  return result;
}

S3TokenizerV2QuantizeResult s3_tokenizer_v2_quantize_short(
    const S3TokenizerV2Info& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerV2Weights& weights) {
  if (info.max_short_mel_frames <= 0) {
    throw Error("S3 tokenizer V2 max short mel frames must be positive");
  }
  for (const int64_t length : mel_lengths) {
    if (length > info.max_short_mel_frames) {
      throw Error("S3 tokenizer V2 long-audio quantize path is not implemented");
    }
  }
  const S3TokenizerV2EncoderResult encoded =
      s3_tokenizer_v2_encoder_forward(info, mel, mel_lengths, weights);
  S3TokenizerV2QuantizeResult result;
  result.codes = s3_fsq_codebook_encode(encoded.hidden, weights.fsq);
  result.code_lengths = encoded.hidden_lengths;
  result.batch = encoded.hidden.shape.at(0);
  result.padded_code_time = encoded.hidden.shape.at(1);
  return result;
}

S3TokenizerV2QuantizeResult s3_tokenizer_v2_quantize(
    const S3TokenizerV2Info& info,
    const FloatTensorData& mel,
    const std::vector<int64_t>& mel_lengths,
    const S3TokenizerV2Weights& weights) {
  if (mel.shape.size() != 3) {
    throw Error("S3 tokenizer V2 mel rank must be 3");
  }
  const int64_t batch = mel.shape.at(0);
  const int64_t channels = mel.shape.at(1);
  const int64_t time = mel.shape.at(2);
  if (batch <= 0 || channels != info.conv.n_mels || time <= 0) {
    throw Error("S3 tokenizer V2 mel shape mismatch");
  }
  const size_t mel_count = checked_tensor_value_count(
      mel.shape, "S3 tokenizer V2 mel shape is too large");
  if (mel.values.size() != mel_count) {
    throw Error("S3 tokenizer V2 mel values do not match shape");
  }
  if (mel_lengths.size() != static_cast<size_t>(batch)) {
    throw Error("S3 tokenizer V2 mel length count must match batch");
  }
  if (info.max_short_mel_frames <= 0 || info.long_overlap_mel_frames < 0 ||
      info.long_overlap_mel_frames >= info.max_short_mel_frames ||
      info.long_overlap_seconds < 0 || info.token_rate <= 0) {
    throw Error("S3 tokenizer V2 long-audio settings are invalid");
  }

  bool has_long_audio = false;
  for (const int64_t length : mel_lengths) {
    if (length <= 0 || length > time) {
      throw Error("S3 tokenizer V2 mel length is outside tensor time range");
    }
    has_long_audio = has_long_audio || length > info.max_short_mel_frames;
  }
  if (!has_long_audio) {
    return s3_tokenizer_v2_quantize_short(info, mel, mel_lengths, weights);
  }

  const int64_t frames_per_window = info.max_short_mel_frames;
  const int64_t frames_per_stride = frames_per_window - info.long_overlap_mel_frames;
  std::vector<S3TokenizerSegmentInfo> segment_info;
  std::vector<int64_t> segment_lengths;
  std::vector<float> segment_values;

  auto append_segment = [&](int64_t batch_index,
                            int64_t start,
                            int64_t length,
                            bool is_long_audio) {
    if (start < 0 || length <= 0 || start + length > time ||
        length > frames_per_window) {
      throw Error("S3 tokenizer V2 segment range is invalid");
    }
    S3TokenizerSegmentInfo info_item;
    info_item.batch_index = batch_index;
    info_item.is_long_audio = is_long_audio;
    segment_info.push_back(info_item);
    segment_lengths.push_back(length);
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < frames_per_window; ++t) {
        float value = 0.0f;
        if (t < length) {
          value = mel.values.at(static_cast<size_t>(
              (batch_index * channels + c) * time + start + t));
        }
        segment_values.push_back(value);
      }
    }
  };

  for (int64_t b = 0; b < batch; ++b) {
    const int64_t length = mel_lengths.at(static_cast<size_t>(b));
    if (length <= frames_per_window) {
      append_segment(b, 0, length, false);
      continue;
    }
    for (int64_t start = 0; start < length; start += frames_per_stride) {
      const int64_t end = std::min(start + frames_per_window, length);
      append_segment(b, start, end - start, true);
    }
  }

  if (segment_info.empty()) {
    S3TokenizerV2QuantizeResult empty;
    empty.batch = batch;
    empty.padded_code_time = 0;
    empty.code_lengths.assign(static_cast<size_t>(batch), 0);
    return empty;
  }

  FloatTensorData segment_mel;
  segment_mel.shape = {static_cast<int64_t>(segment_info.size()),
                       channels,
                       frames_per_window};
  segment_mel.values = std::move(segment_values);
  const S3TokenizerV2QuantizeResult segment_quantized =
      s3_tokenizer_v2_quantize_short(info, segment_mel, segment_lengths, weights);

  std::vector<std::vector<int64_t>> short_results(static_cast<size_t>(batch));
  std::vector<std::vector<std::vector<int64_t>>> long_segments(
      static_cast<size_t>(batch));
  for (size_t segment = 0; segment < segment_info.size(); ++segment) {
    const S3TokenizerSegmentInfo& item = segment_info.at(segment);
    const int64_t code_length = segment_quantized.code_lengths.at(segment);
    std::vector<int64_t> tokens;
    tokens.reserve(static_cast<size_t>(code_length));
    for (int64_t t = 0; t < code_length; ++t) {
      tokens.push_back(segment_quantized.codes.at(
          segment * static_cast<size_t>(segment_quantized.padded_code_time) +
          static_cast<size_t>(t)));
    }
    if (item.is_long_audio) {
      long_segments.at(static_cast<size_t>(item.batch_index)).push_back(std::move(tokens));
    } else {
      short_results.at(static_cast<size_t>(item.batch_index)) = std::move(tokens);
    }
  }

  std::vector<std::vector<int64_t>> results(static_cast<size_t>(batch));
  for (int64_t b = 0; b < batch; ++b) {
    if (mel_lengths.at(static_cast<size_t>(b)) > frames_per_window) {
      results.at(static_cast<size_t>(b)) =
          merge_tokenized_segments(long_segments.at(static_cast<size_t>(b)),
                                   info.long_overlap_seconds,
                                   info.token_rate);
    } else {
      results.at(static_cast<size_t>(b)) =
          std::move(short_results.at(static_cast<size_t>(b)));
    }
  }

  int64_t max_code_len = 0;
  for (const std::vector<int64_t>& result : results) {
    max_code_len = std::max(max_code_len, static_cast<int64_t>(result.size()));
  }
  S3TokenizerV2QuantizeResult output;
  output.batch = batch;
  output.padded_code_time = max_code_len;
  output.code_lengths.assign(static_cast<size_t>(batch), 0);
  output.codes.assign(static_cast<size_t>(batch * max_code_len), 0);
  for (int64_t b = 0; b < batch; ++b) {
    const std::vector<int64_t>& tokens = results.at(static_cast<size_t>(b));
    output.code_lengths.at(static_cast<size_t>(b)) =
        static_cast<int64_t>(tokens.size());
    for (int64_t t = 0; t < static_cast<int64_t>(tokens.size()); ++t) {
      output.codes.at(static_cast<size_t>(b * max_code_len + t)) =
          tokens.at(static_cast<size_t>(t));
    }
  }
  return output;
}

S3TokenizerV2Weights s3_tokenizer_v2_weights_from_state_dict(
    const S3TokenizerV2Info& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& encoder_prefix,
    const std::string& quantizer_prefix) {
  if (info.n_layer <= 0) {
    throw Error("S3 tokenizer V2 layer count must be positive");
  }
  S3TokenizerV2Weights weights;
  weights.conv = s3_audio_encoder_conv_weights_from_state_dict(
      info.conv, tensors, encoder_prefix);
  weights.blocks.reserve(static_cast<size_t>(info.n_layer));
  for (int64_t layer = 0; layer < info.n_layer; ++layer) {
    weights.blocks.push_back(s3_residual_attention_block_weights_from_state_dict(
        info.block,
        tensors,
        encoder_prefix + "blocks." + std::to_string(layer) + "."));
  }
  weights.fsq = s3_fsq_codebook_weights_from_state_dict(tensors, quantizer_prefix);
  return weights;
}

S3TokenizerV2Weights s3_tokenizer_v2_weights_from_checkpoint(
    const S3TokenizerV2Info& info,
    const std::string& path,
    const std::string& encoder_prefix,
    const std::string& quantizer_prefix) {
  return s3_tokenizer_v2_weights_from_state_dict(info,
                                                 load_checkpoint_as_named_float_tensors(path),
                                                 encoder_prefix,
                                                 quantizer_prefix);
}

}  // namespace chatterbox
