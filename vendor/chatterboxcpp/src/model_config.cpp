#include "chatterbox/model_config.hpp"

#include "chatterbox/s3gen_utils.hpp"
#include "chatterbox/sampler.hpp"
#include "chatterbox/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>

#ifdef CHATTERBOXCPP_WITH_CBLAS
#include <cblas.h>
#endif

namespace chatterbox {

namespace {

void require_vector_size(size_t actual, int64_t expected, const std::string& name) {
  if (expected < 0) {
    throw Error(name + " expected size must be non-negative");
  }
  if (actual != static_cast<size_t>(expected)) {
    throw Error(name + " size does not match expected shape");
  }
}

void require_t3_linear_weights(const T3LinearLayerInfo& layer,
                               const std::vector<float>& weight,
                               const std::vector<float>& bias,
                               const std::string& name) {
  require_vector_size(weight.size(),
                      layer.out_features * layer.in_features,
                      name + " weight");
  if (layer.bias) {
    require_vector_size(bias.size(), layer.out_features, name + " bias");
  } else if (!bias.empty()) {
    throw Error(name + " bias provided for bias-free layer");
  }
}

std::vector<float> layer_norm_3d(const std::vector<float>& values,
                                 int64_t batch,
                                 int64_t length,
                                 int64_t channels,
                                 const std::vector<float>& weight,
                                 const std::vector<float>& bias,
                                 double eps,
                                 const std::string& name) {
  require_vector_size(values.size(), batch * length * channels, name + " input");
  require_vector_size(weight.size(), channels, name + " layer_norm_weight");
  require_vector_size(bias.size(), channels, name + " layer_norm_bias");
  if (eps <= 0.0) {
    throw Error(name + " layer_norm eps must be positive");
  }

  std::vector<float> out(values.size(), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < length; ++t) {
      const size_t base = static_cast<size_t>((b * length + t) * channels);
      double mean = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        mean += static_cast<double>(values[base + static_cast<size_t>(c)]);
      }
      mean /= static_cast<double>(channels);

      double variance = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        const double delta = static_cast<double>(values[base + static_cast<size_t>(c)]) - mean;
        variance += delta * delta;
      }
      variance /= static_cast<double>(channels);
      const double inv_std = 1.0 / std::sqrt(variance + eps);

      for (int64_t c = 0; c < channels; ++c) {
        const size_t index = base + static_cast<size_t>(c);
        const double normalized =
            (static_cast<double>(values[index]) - mean) * inv_std;
        out[index] = static_cast<float>(
            normalized * static_cast<double>(weight[static_cast<size_t>(c)]) +
            static_cast<double>(bias[static_cast<size_t>(c)]));
      }
    }
  }
  return out;
}

std::vector<float> linear_3d(const std::vector<float>& values,
                             int64_t batch,
                             int64_t length,
                             const T3LinearLayerInfo& layer,
                             const std::vector<float>& weight,
                             const std::vector<float>& bias,
                             const std::string& name) {
  if (batch <= 0 || length <= 0) {
    throw Error(name + " batch and length must be positive");
  }
  if (layer.in_features <= 0 || layer.out_features <= 0) {
    throw Error(name + " dimensions must be positive");
  }
  require_vector_size(values.size(), batch * length * layer.in_features, name + " input");
  require_t3_linear_weights(layer, weight, bias, name);

  const int64_t rows = batch * length;
  std::vector<float> out(
      static_cast<size_t>(batch * length * layer.out_features), 0.0f);

#ifdef CHATTERBOXCPP_WITH_CBLAS
  if (rows <= std::numeric_limits<int>::max() &&
      layer.in_features <= std::numeric_limits<int>::max() &&
      layer.out_features <= std::numeric_limits<int>::max()) {
    if (rows == 1) {
      // Single-row case (autoregressive decode): use sgemv which is much faster
      // weight is (out_features, in_features) row-major, so y = W * x
      cblas_sgemv(CblasRowMajor,
                  CblasNoTrans,
                  static_cast<int>(layer.out_features),
                  static_cast<int>(layer.in_features),
                  1.0f,
                  weight.data(),
                  static_cast<int>(layer.in_features),
                  values.data(),
                  1,
                  0.0f,
                  out.data(),
                  1);
    } else {
      // Multi-row case (prefill): use sgemm
      cblas_sgemm(CblasRowMajor,
                  CblasNoTrans,
                  CblasTrans,
                  static_cast<int>(rows),
                  static_cast<int>(layer.out_features),
                  static_cast<int>(layer.in_features),
                  1.0f,
                  values.data(),
                  static_cast<int>(layer.in_features),
                  weight.data(),
                  static_cast<int>(layer.in_features),
                  0.0f,
                  out.data(),
                  static_cast<int>(layer.out_features));
    }
    if (layer.bias) {
      for (int64_t row = 0; row < rows; ++row) {
        const size_t base = static_cast<size_t>(row * layer.out_features);
        for (int64_t out_feature = 0; out_feature < layer.out_features; ++out_feature) {
          out[base + static_cast<size_t>(out_feature)] +=
              bias[static_cast<size_t>(out_feature)];
        }
      }
    }
    return out;
  }
#endif

  for (int64_t row = 0; row < rows; ++row) {
    for (int64_t out_feature = 0; out_feature < layer.out_features; ++out_feature) {
        double value = layer.bias
                           ? static_cast<double>(
                                 bias[static_cast<size_t>(out_feature)])
                           : 0.0;
        for (int64_t in_feature = 0; in_feature < layer.in_features; ++in_feature) {
          value +=
              static_cast<double>(values[static_cast<size_t>(
                  row * layer.in_features + in_feature)]) *
              static_cast<double>(weight[static_cast<size_t>(
                  out_feature * layer.in_features + in_feature)]);
        }
        out[static_cast<size_t>(
            row * layer.out_features + out_feature)] =
            static_cast<float>(value);
    }
  }
  return out;
}

const NamedFloatTensor* find_t3_named_tensor(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& name) {
  for (const NamedFloatTensor& tensor : tensors) {
    if (tensor.name == name) {
      return &tensor;
    }
  }
  return nullptr;
}

std::vector<float> copy_required_t3_tensor(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& name,
    const std::vector<int64_t>& shape,
    const std::string& label) {
  const NamedFloatTensor* tensor = find_t3_named_tensor(tensors, name);
  if (tensor == nullptr) {
    throw Error("state_dict missing tensor: " + name);
  }
  if (tensor->tensor.shape != shape) {
    throw Error(label + " state_dict tensor shape mismatch: " + name);
  }
  return tensor->tensor.values;
}

void reject_t3_tensor_if_present(const std::vector<NamedFloatTensor>& tensors,
                                 const std::string& name,
                                 const std::string& label) {
  if (find_t3_named_tensor(tensors, name) != nullptr) {
    throw Error(label + " state_dict unexpected tensor: " + name);
  }
}

double t3_silu(double x) {
  return x / (1.0 + std::exp(-x));
}

double t3_gelu_new(double x) {
  static constexpr double kSqrtTwoOverPi = 0.7978845608028654;
  return 0.5 * x *
         (1.0 + std::tanh(kSqrtTwoOverPi * (x + 0.044715 * x * x * x)));
}

void require_t3_gpt2_conv1d_weights(const T3Gpt2Conv1DInfo& info,
                                    const T3Gpt2Conv1DWeights& weights,
                                    const std::string& name) {
  require_vector_size(weights.weight.size(),
                      info.in_features * info.out_features,
                      name + " weight");
  if (info.bias) {
    require_vector_size(weights.bias.size(), info.out_features, name + " bias");
  } else if (!weights.bias.empty()) {
    throw Error(name + " bias provided for bias-free layer");
  }
}

std::vector<float> gpt2_conv1d_3d(const std::vector<float>& values,
                                  int64_t batch,
                                  int64_t length,
                                  const T3Gpt2Conv1DInfo& info,
                                  const T3Gpt2Conv1DWeights& weights,
                                  const std::string& name) {
  if (batch <= 0 || length <= 0) {
    throw Error(name + " batch and length must be positive");
  }
  if (info.in_features <= 0 || info.out_features <= 0) {
    throw Error(name + " dimensions must be positive");
  }
  require_vector_size(values.size(), batch * length * info.in_features, name + " input");
  require_t3_gpt2_conv1d_weights(info, weights, name);

  const int64_t rows = batch * length;
  std::vector<float> out(static_cast<size_t>(batch * length * info.out_features),
                         0.0f);

#ifdef CHATTERBOXCPP_WITH_CBLAS
  if (rows <= std::numeric_limits<int>::max() &&
      info.in_features <= std::numeric_limits<int>::max() &&
      info.out_features <= std::numeric_limits<int>::max()) {
    cblas_sgemm(CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                static_cast<int>(rows),
                static_cast<int>(info.out_features),
                static_cast<int>(info.in_features),
                1.0f,
                values.data(),
                static_cast<int>(info.in_features),
                weights.weight.data(),
                static_cast<int>(info.out_features),
                0.0f,
                out.data(),
                static_cast<int>(info.out_features));
    if (info.bias) {
      for (int64_t row = 0; row < rows; ++row) {
        const size_t base = static_cast<size_t>(row * info.out_features);
        for (int64_t out_feature = 0; out_feature < info.out_features; ++out_feature) {
          out[base + static_cast<size_t>(out_feature)] +=
              weights.bias[static_cast<size_t>(out_feature)];
        }
      }
    }
    return out;
  }
#endif

  for (int64_t row = 0; row < rows; ++row) {
    const size_t out_base = static_cast<size_t>(row * info.out_features);
    if (info.bias) {
      std::copy(weights.bias.begin(), weights.bias.end(), out.begin() + out_base);
    }
    const size_t in_base = static_cast<size_t>(row * info.in_features);
    for (int64_t in_feature = 0; in_feature < info.in_features; ++in_feature) {
      const float input = values[in_base + static_cast<size_t>(in_feature)];
      const size_t weight_base =
          static_cast<size_t>(in_feature * info.out_features);
      for (int64_t out_feature = 0; out_feature < info.out_features; ++out_feature) {
        out[out_base + static_cast<size_t>(out_feature)] +=
            input * weights.weight[weight_base + static_cast<size_t>(out_feature)];
      }
    }
  }
  return out;
}

size_t t3_3d_offset(int64_t batch,
                    int64_t time,
                    int64_t channel,
                    int64_t length,
                    int64_t channels) {
  return static_cast<size_t>((batch * length + time) * channels + channel);
}

size_t t3_head_offset(int64_t batch,
                      int64_t head,
                      int64_t time,
                      int64_t channel,
                      int64_t heads,
                      int64_t length,
                      int64_t head_dim) {
  return static_cast<size_t>(((batch * heads + head) * length + time) * head_dim +
                             channel);
}

std::vector<float> split_t3_heads(const std::vector<float>& values,
                                  int64_t batch,
                                  int64_t length,
                                  int64_t heads,
                                  int64_t head_dim,
                                  const std::string& name) {
  require_vector_size(values.size(), batch * length * heads * head_dim, name);
  std::vector<float> out(values.size(), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < length; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t d = 0; d < head_dim; ++d) {
          out[t3_head_offset(b, h, t, d, heads, length, head_dim)] =
              values[t3_3d_offset(b, t, h * head_dim + d, length,
                                  heads * head_dim)];
        }
      }
    }
  }
  return out;
}

std::vector<float> combine_t3_heads(const std::vector<float>& values,
                                    int64_t batch,
                                    int64_t length,
                                    int64_t heads,
                                    int64_t head_dim,
                                    const std::string& name) {
  require_vector_size(values.size(), batch * heads * length * head_dim, name);
  std::vector<float> out(
      static_cast<size_t>(batch * length * heads * head_dim), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < length; ++t) {
      for (int64_t h = 0; h < heads; ++h) {
        for (int64_t d = 0; d < head_dim; ++d) {
          out[t3_3d_offset(b, t, h * head_dim + d, length, heads * head_dim)] =
              values[t3_head_offset(b, h, t, d, heads, length, head_dim)];
        }
      }
    }
  }
  return out;
}

std::vector<float> apply_t3_llama_rope(const std::vector<float>& values,
                                       int64_t batch,
                                       int64_t heads,
                                       int64_t length,
                                       int64_t head_dim,
                                       double rope_theta,
                                       const std::string& name,
                                       int64_t position_offset = 0) {
  require_vector_size(values.size(), batch * heads * length * head_dim, name);
  if (head_dim <= 0 || head_dim % 2 != 0) {
    throw Error(name + " head_dim must be positive and even");
  }
  if (!(rope_theta > 0.0)) {
    throw Error(name + " rope_theta must be positive");
  }
  if (position_offset < 0) {
    throw Error(name + " position_offset must be non-negative");
  }

  const int64_t half = head_dim / 2;
  std::vector<double> inv_freq(static_cast<size_t>(half), 0.0);
  for (int64_t i = 0; i < half; ++i) {
    inv_freq[static_cast<size_t>(i)] =
        1.0 /
        std::pow(rope_theta,
                 static_cast<double>(2 * i) / static_cast<double>(head_dim));
  }

  std::vector<float> out = values;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t t = 0; t < length; ++t) {
        for (int64_t d = 0; d < head_dim; ++d) {
          const int64_t freq_index = d % half;
          const double angle = static_cast<double>(position_offset + t) *
                               inv_freq[static_cast<size_t>(freq_index)];
          const double cos_value = std::cos(angle);
          const double sin_value = std::sin(angle);
          const size_t index = t3_head_offset(b, h, t, d, heads, length, head_dim);
          const size_t rotated_index =
              d < half
                  ? t3_head_offset(b, h, t, d + half, heads, length, head_dim)
                  : t3_head_offset(b, h, t, d - half, heads, length, head_dim);
          const double rotated =
              d < half ? -static_cast<double>(values[rotated_index])
                       : static_cast<double>(values[rotated_index]);
          out[index] = static_cast<float>(
              static_cast<double>(values[index]) * cos_value + rotated * sin_value);
        }
      }
    }
  }
  return out;
}

bool t3_attention_mask_allows(const std::vector<uint8_t>& mask,
                              int64_t batch,
                              int64_t heads,
                              int64_t length,
                              int64_t b,
                              int64_t h,
                              int64_t q,
                              int64_t k) {
  if (mask.empty()) {
    return true;
  }
  const size_t ll = static_cast<size_t>(length * length);
  if (mask.size() == ll) {
    return mask[static_cast<size_t>(q * length + k)] != 0;
  }
  const size_t bll = static_cast<size_t>(batch * length * length);
  if (mask.size() == bll) {
    return mask[static_cast<size_t>((b * length + q) * length + k)] != 0;
  }
  const size_t bhll = static_cast<size_t>(batch * heads * length * length);
  if (mask.size() == bhll) {
    return mask[static_cast<size_t>(((b * heads + h) * length + q) * length + k)] !=
           0;
  }
  throw Error("T3 Llama attention mask size does not match supported shapes");
}

bool t3_llama_cached_attention_mask_allows(const std::vector<uint8_t>& mask,
                                           int64_t batch,
                                           int64_t heads,
                                           int64_t query_length,
                                           int64_t key_length,
                                           int64_t b,
                                           int64_t h,
                                           int64_t q,
                                           int64_t k) {
  if (mask.empty()) {
    return true;
  }
  const size_t qk = static_cast<size_t>(query_length * key_length);
  if (mask.size() == qk) {
    return mask[static_cast<size_t>(q * key_length + k)] != 0;
  }
  const size_t kk = static_cast<size_t>(key_length * key_length);
  if (mask.size() == kk) {
    const int64_t absolute_q = key_length - query_length + q;
    return mask[static_cast<size_t>(absolute_q * key_length + k)] != 0;
  }
  const size_t bk = static_cast<size_t>(batch * key_length);
  if (mask.size() == bk) {
    return mask[static_cast<size_t>(b * key_length + k)] != 0;
  }
  const size_t bqk = static_cast<size_t>(batch * query_length * key_length);
  if (mask.size() == bqk) {
    return mask[static_cast<size_t>((b * query_length + q) * key_length + k)] != 0;
  }
  const size_t bkk = static_cast<size_t>(batch * key_length * key_length);
  if (mask.size() == bkk) {
    const int64_t absolute_q = key_length - query_length + q;
    return mask[static_cast<size_t>((b * key_length + absolute_q) * key_length + k)] !=
           0;
  }
  const size_t bhqk =
      static_cast<size_t>(batch * heads * query_length * key_length);
  if (mask.size() == bhqk) {
    return mask[static_cast<size_t>(((b * heads + h) * query_length + q) *
                                   key_length + k)] != 0;
  }
  const size_t bhkk =
      static_cast<size_t>(batch * heads * key_length * key_length);
  if (mask.size() == bhkk) {
    const int64_t absolute_q = key_length - query_length + q;
    return mask[static_cast<size_t>(((b * heads + h) * key_length + absolute_q) *
                                   key_length + k)] != 0;
  }
  throw Error("T3 Llama cached attention mask size does not match supported shapes");
}

bool t3_gpt2_attention_mask_allows(const std::vector<uint8_t>& mask,
                                   int64_t batch,
                                   int64_t heads,
                                   int64_t length,
                                   int64_t b,
                                   int64_t h,
                                   int64_t q,
                                   int64_t k) {
  if (mask.empty()) {
    return true;
  }
  const size_t ll = static_cast<size_t>(length * length);
  if (mask.size() == ll) {
    return mask[static_cast<size_t>(q * length + k)] != 0;
  }
  const size_t bll = static_cast<size_t>(batch * length * length);
  if (mask.size() == bll) {
    return mask[static_cast<size_t>((b * length + q) * length + k)] != 0;
  }
  const size_t bhll = static_cast<size_t>(batch * heads * length * length);
  if (mask.size() == bhll) {
    return mask[static_cast<size_t>(((b * heads + h) * length + q) * length + k)] !=
           0;
  }
  throw Error("T3 GPT-2 attention mask size does not match supported shapes");
}

bool t3_gpt2_cached_attention_mask_allows(const std::vector<uint8_t>& mask,
                                          int64_t batch,
                                          int64_t heads,
                                          int64_t query_length,
                                          int64_t key_length,
                                          int64_t b,
                                          int64_t h,
                                          int64_t q,
                                          int64_t k) {
  if (mask.empty()) {
    return true;
  }
  const size_t qk = static_cast<size_t>(query_length * key_length);
  if (mask.size() == qk) {
    return mask[static_cast<size_t>(q * key_length + k)] != 0;
  }
  const size_t kk = static_cast<size_t>(key_length * key_length);
  if (mask.size() == kk) {
    const int64_t absolute_q = key_length - query_length + q;
    return mask[static_cast<size_t>(absolute_q * key_length + k)] != 0;
  }
  const size_t bk = static_cast<size_t>(batch * key_length);
  if (mask.size() == bk) {
    return mask[static_cast<size_t>(b * key_length + k)] != 0;
  }
  const size_t bqk = static_cast<size_t>(batch * query_length * key_length);
  if (mask.size() == bqk) {
    return mask[static_cast<size_t>((b * query_length + q) * key_length + k)] != 0;
  }
  const size_t bkk = static_cast<size_t>(batch * key_length * key_length);
  if (mask.size() == bkk) {
    const int64_t absolute_q = key_length - query_length + q;
    return mask[static_cast<size_t>((b * key_length + absolute_q) * key_length + k)] != 0;
  }
  const size_t bhqk =
      static_cast<size_t>(batch * heads * query_length * key_length);
  if (mask.size() == bhqk) {
    return mask[static_cast<size_t>(((b * heads + h) * query_length + q) *
                                   key_length + k)] != 0;
  }
  const size_t bhkk =
      static_cast<size_t>(batch * heads * key_length * key_length);
  if (mask.size() == bhkk) {
    const int64_t absolute_q = key_length - query_length + q;
    return mask[static_cast<size_t>(((b * heads + h) * key_length + absolute_q) *
                                   key_length + k)] != 0;
  }
  throw Error("T3 GPT-2 cached attention mask size does not match supported shapes");
}

template <typename MaskAllows>
void scaled_dot_product_attention_split_heads(
    const std::vector<float>& q_heads,
    const std::vector<float>& k_heads,
    const std::vector<float>& v_heads,
    int64_t batch,
    int64_t query_heads,
    int64_t key_value_heads,
    int64_t query_length,
    int64_t key_length,
    int64_t head_dim,
    double scale,
    bool causal,
    int64_t query_position_offset,
    const MaskAllows& mask_allows,
    std::vector<float>& context,
    const std::string& name) {
  if (batch <= 0 || query_heads <= 0 || key_value_heads <= 0 ||
      query_length <= 0 || key_length <= 0 || head_dim <= 0) {
    throw Error(name + " dimensions must be positive");
  }
  if (query_heads % key_value_heads != 0) {
    throw Error(name + " query heads must be divisible by key/value heads");
  }
  if (scale <= 0.0) {
    throw Error(name + " scale must be positive");
  }
  if (query_position_offset < 0) {
    throw Error(name + " query_position_offset must be non-negative");
  }
  require_vector_size(q_heads.size(),
                      batch * query_heads * query_length * head_dim,
                      name + " q");
  require_vector_size(k_heads.size(),
                      batch * key_value_heads * key_length * head_dim,
                      name + " k");
  require_vector_size(v_heads.size(),
                      batch * key_value_heads * key_length * head_dim,
                      name + " v");

  context.assign(static_cast<size_t>(batch * query_heads * query_length *
                                     head_dim),
                 0.0f);
  const int64_t kv_group_size = query_heads / key_value_heads;
  const double negative_infinity = -std::numeric_limits<double>::infinity();

#if defined(CHATTERBOXCPP_WITH_CBLAS) && \
    defined(CHATTERBOXCPP_WITH_CBLAS_ATTENTION)
  // Current Chatterbox T3 attention uses many small per-head matrices; OpenBLAS
  // call/thread overhead regresses those shapes, so keep this experimental.
  constexpr int64_t kMinBlasAttentionOps = 32 * 1024 * 1024;
  const bool attention_blas_size_ok =
      query_length <= std::numeric_limits<int>::max() &&
      key_length <= std::numeric_limits<int>::max() &&
      head_dim <= std::numeric_limits<int>::max() &&
      query_length >= 32 &&
      key_length >= 32 &&
      query_length <= std::numeric_limits<int64_t>::max() / key_length &&
      query_length * key_length <=
          std::numeric_limits<int64_t>::max() / head_dim &&
      query_length * key_length * head_dim >= kMinBlasAttentionOps;
  if (attention_blas_size_ok) {
    std::vector<float> probabilities(
        static_cast<size_t>(query_length * key_length), 0.0f);
    std::vector<float> head_context(
        static_cast<size_t>(query_length * head_dim), 0.0f);

    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h = 0; h < query_heads; ++h) {
        const int64_t kv_head = h / kv_group_size;
        const float* q_ptr =
            q_heads.data() +
            t3_head_offset(b, h, 0, 0, query_heads, query_length, head_dim);
        const float* k_ptr =
            k_heads.data() +
            t3_head_offset(b, kv_head, 0, 0, key_value_heads, key_length,
                           head_dim);
        const float* v_ptr =
            v_heads.data() +
            t3_head_offset(b, kv_head, 0, 0, key_value_heads, key_length,
                           head_dim);

        cblas_sgemm(CblasRowMajor,
                    CblasNoTrans,
                    CblasTrans,
                    static_cast<int>(query_length),
                    static_cast<int>(key_length),
                    static_cast<int>(head_dim),
                    1.0f,
                    q_ptr,
                    static_cast<int>(head_dim),
                    k_ptr,
                    static_cast<int>(head_dim),
                    0.0f,
                    probabilities.data(),
                    static_cast<int>(key_length));

        for (int64_t q_pos = 0; q_pos < query_length; ++q_pos) {
          float* row =
              probabilities.data() + static_cast<size_t>(q_pos * key_length);
          const int64_t absolute_q = query_position_offset + q_pos;
          double max_score = negative_infinity;
          int64_t valid_count = 0;
          for (int64_t k_pos = 0; k_pos < key_length; ++k_pos) {
            const bool allowed =
                (!causal || k_pos <= absolute_q) &&
                mask_allows(b, h, q_pos, k_pos);
            if (!allowed) {
              row[static_cast<size_t>(k_pos)] = 0.0f;
              continue;
            }
            const double score =
                static_cast<double>(row[static_cast<size_t>(k_pos)]) * scale;
            row[static_cast<size_t>(k_pos)] = static_cast<float>(score);
            max_score = std::max(max_score, score);
            ++valid_count;
          }
          if (valid_count == 0) {
            throw Error(name + " mask hides all keys");
          }

          double denom = 0.0;
          for (int64_t k_pos = 0; k_pos < key_length; ++k_pos) {
            const bool allowed =
                (!causal || k_pos <= absolute_q) &&
                mask_allows(b, h, q_pos, k_pos);
            if (!allowed) {
              row[static_cast<size_t>(k_pos)] = 0.0f;
              continue;
            }
            const double exp_score =
                std::exp(static_cast<double>(row[static_cast<size_t>(k_pos)]) -
                         max_score);
            row[static_cast<size_t>(k_pos)] = static_cast<float>(exp_score);
            denom += exp_score;
          }
          if (!(denom > 0.0)) {
            throw Error(name + " softmax denominator is invalid");
          }
          const double inv_denom = 1.0 / denom;
          for (int64_t k_pos = 0; k_pos < key_length; ++k_pos) {
            row[static_cast<size_t>(k_pos)] = static_cast<float>(
                static_cast<double>(row[static_cast<size_t>(k_pos)]) *
                inv_denom);
          }
        }

        cblas_sgemm(CblasRowMajor,
                    CblasNoTrans,
                    CblasNoTrans,
                    static_cast<int>(query_length),
                    static_cast<int>(head_dim),
                    static_cast<int>(key_length),
                    1.0f,
                    probabilities.data(),
                    static_cast<int>(key_length),
                    v_ptr,
                    static_cast<int>(head_dim),
                    0.0f,
                    head_context.data(),
                    static_cast<int>(head_dim));

        std::copy(head_context.begin(),
                  head_context.end(),
                  context.begin() +
                      static_cast<std::ptrdiff_t>(t3_head_offset(b,
                                                                 h,
                                                                 0,
                                                                 0,
                                                                 query_heads,
                                                                 query_length,
                                                                 head_dim)));
      }
    }
    return;
  }
#endif

  std::vector<double> scores(static_cast<size_t>(key_length), 0.0);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < query_heads; ++h) {
      const int64_t kv_head = h / kv_group_size;
      for (int64_t q_pos = 0; q_pos < query_length; ++q_pos) {
        const int64_t absolute_q = query_position_offset + q_pos;
        double max_score = negative_infinity;
        int64_t valid_count = 0;
        for (int64_t k_pos = 0; k_pos < key_length; ++k_pos) {
          const bool allowed =
              (!causal || k_pos <= absolute_q) &&
              mask_allows(b, h, q_pos, k_pos);
          if (!allowed) {
            scores[static_cast<size_t>(k_pos)] = negative_infinity;
            continue;
          }
          double score = 0.0;
          for (int64_t d = 0; d < head_dim; ++d) {
            score +=
                static_cast<double>(
                    q_heads[t3_head_offset(b,
                                           h,
                                           q_pos,
                                           d,
                                           query_heads,
                                           query_length,
                                           head_dim)]) *
                static_cast<double>(
                    k_heads[t3_head_offset(b,
                                           kv_head,
                                           k_pos,
                                           d,
                                           key_value_heads,
                                           key_length,
                                           head_dim)]);
          }
          score *= scale;
          scores[static_cast<size_t>(k_pos)] = score;
          max_score = std::max(max_score, score);
          ++valid_count;
        }
        if (valid_count == 0) {
          throw Error(name + " mask hides all keys");
        }

        double denom = 0.0;
        for (int64_t k_pos = 0; k_pos < key_length; ++k_pos) {
          if (std::isfinite(scores[static_cast<size_t>(k_pos)])) {
            const double exp_score =
                std::exp(scores[static_cast<size_t>(k_pos)] - max_score);
            scores[static_cast<size_t>(k_pos)] = exp_score;
            denom += exp_score;
          } else {
            scores[static_cast<size_t>(k_pos)] = 0.0;
          }
        }
        if (!(denom > 0.0)) {
          throw Error(name + " softmax denominator is invalid");
        }

        for (int64_t d = 0; d < head_dim; ++d) {
          double value = 0.0;
          for (int64_t k_pos = 0; k_pos < key_length; ++k_pos) {
            const double prob = scores[static_cast<size_t>(k_pos)] / denom;
            value +=
                prob *
                static_cast<double>(
                    v_heads[t3_head_offset(b,
                                           kv_head,
                                           k_pos,
                                           d,
                                           key_value_heads,
                                           key_length,
                                           head_dim)]);
          }
          context[t3_head_offset(b,
                                 h,
                                 q_pos,
                                 d,
                                 query_heads,
                                 query_length,
                                 head_dim)] = static_cast<float>(value);
        }
      }
    }
  }
}

T3Tensor3D t3_project_speech_logits_from_hidden(
    const T3ForwardPostprocessInfo& info,
    const T3Tensor3D& hidden_states,
    const T3ForwardPostprocessWeights& weights,
    const std::string& label) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error(label + " hidden_states shape must be positive");
  }
  if (info.hidden_size <= 0 || info.speech_vocab_size <= 0) {
    throw Error(label + " postprocess info dimensions must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error(label + " hidden size mismatch");
  }
  if (info.speech_head.in_features != info.hidden_size ||
      info.speech_head.out_features != info.speech_vocab_size) {
    throw Error(label + " speech_head info mismatch");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      label + " hidden_states");

  T3Tensor3D logits;
  logits.batch = hidden_states.batch;
  logits.length = hidden_states.length;
  logits.channels = info.speech_vocab_size;
  logits.values = linear_3d(hidden_states.values,
                            hidden_states.batch,
                            hidden_states.length,
                            info.speech_head,
                            weights.speech_head_weight,
                            weights.speech_head_bias,
                            label + " speech_head");
  return logits;
}

std::vector<float> t3_resolve_emotion_adv(const T3CondEncInfo& info,
                                          int64_t batch,
                                          const std::vector<float>& emotion_adv) {
  if (!info.emotion_adv || !emotion_adv.empty()) {
    return emotion_adv;
  }
  if (batch <= 0) {
    throw Error("T3 conditioning batch must be positive");
  }
  return std::vector<float>(static_cast<size_t>(batch), 0.5f);
}

T3Tensor3D t3_runtime_conditioning_from_tokens(
    const T3CondEncInfo& cond_info,
    const std::vector<float>& speaker_emb,
    const std::vector<int64_t>& cond_prompt_speech_tokens,
    int64_t prompt_token_count,
    int64_t batch,
    const T3InputEmbeddingInfo& embedding_info,
    const T3InputEmbeddingWeights& embedding_weights,
    const T3CondEncWeights& cond_weights,
    const std::vector<float>& emotion_adv) {
  const std::vector<float> resolved_emotion_adv =
      t3_resolve_emotion_adv(cond_info, batch, emotion_adv);
  const T3PerceiverWeights* perceiver_weights =
      cond_info.use_perceiver_resampler && prompt_token_count > 0
          ? &cond_weights.perceiver
          : nullptr;
  T3CondEncForwardResult cond =
      t3_cond_enc_forward_from_tokens(cond_info,
                                      speaker_emb,
                                      batch,
                                      cond_weights.speaker_weight,
                                      cond_weights.speaker_bias,
                                      cond_prompt_speech_tokens,
                                      prompt_token_count,
                                      embedding_info,
                                      embedding_weights,
                                      resolved_emotion_adv,
                                      cond_weights.emotion_adv_weight,
                                      perceiver_weights);
  T3Tensor3D out;
  out.values = std::move(cond.values);
  out.batch = cond.batch;
  out.length = cond.token_count;
  out.channels = cond.channels;
  return out;
}

}  // namespace

const std::unordered_map<std::string, TransformerConfig>& LLAMA_CONFIGS() {
  static const std::unordered_map<std::string, TransformerConfig> configs = {
      {"Llama_520M",
       TransformerConfig{
           8,       // vocab_size
           131072,  // max_position_embeddings
           1024,    // hidden_size
           4096,    // intermediate_size
           30,      // num_hidden_layers
           16,      // num_attention_heads
           64,      // head_dim
           16,      // num_key_value_heads
           "llama",
       }},
      {"GPT2_medium",
       TransformerConfig{
           50276,  // vocab_size
           8196,   // max_position_embeddings
           1024,   // hidden_size
           0,      // intermediate_size is not named in upstream GPT-2 config
           24,     // num_hidden_layers
           16,     // num_attention_heads
           64,     // head_dim
           0,      // num_key_value_heads is not named in upstream GPT-2 config
           "gpt2",
       }},
  };
  return configs;
}

T3Config::T3Config(int64_t text_tokens_dict_size_value)
    : text_tokens_dict_size(text_tokens_dict_size_value) {}

int64_t T3Config::n_channels() const {
  const auto& configs = LLAMA_CONFIGS();
  const auto it = configs.find(llama_config_name);
  if (it == configs.end()) {
    throw Error("unknown T3 llama_config_name: " + llama_config_name);
  }
  return it->second.hidden_size;
}

bool T3Config::is_multilingual() const {
  return text_tokens_dict_size == 2454;
}

T3Config T3Config::english_only() {
  return T3Config(704);
}

T3Config T3Config::multilingual() {
  return T3Config(2454);
}

T3Config T3Config::turbo() {
  T3Config config(50276);
  config.llama_config_name = "GPT2_medium";
  config.speech_tokens_dict_size = kStopSpeechToken + 1;
  config.input_pos_emb.reset();
  config.speech_cond_prompt_len = 375;
  config.use_perceiver_resampler = false;
  config.emotion_adv = false;
  return config;
}

T3InputEmbeddingInfo t3_input_embedding_info(const T3Config& hp) {
  T3InputEmbeddingInfo info;
  info.text_vocab_size = hp.text_tokens_dict_size;
  info.speech_vocab_size = hp.speech_tokens_dict_size;
  info.hidden_size = hp.n_channels();
  info.max_text_tokens = hp.max_text_tokens;
  info.max_speech_tokens = hp.max_speech_tokens;
  if (hp.input_pos_emb.has_value()) {
    if (*hp.input_pos_emb != "learned") {
      throw Error("unsupported T3 input_pos_emb");
    }
    info.learned_position_embeddings = true;
    info.text_position =
        learned_position_embeddings_info(hp.max_text_tokens + 2, info.hidden_size);
    info.speech_position =
        learned_position_embeddings_info(hp.max_speech_tokens + 4, info.hidden_size);
  }
  return info;
}

const CFMParams& CFM_PARAMS() {
  static const CFMParams params;
  return params;
}

T3LinearLayerInfo t3_linear_layer_info(int64_t in_features,
                                       int64_t out_features,
                                       bool bias) {
  if (in_features <= 0) {
    throw Error("T3 Linear in_features must be positive");
  }
  if (out_features <= 0) {
    throw Error("T3 Linear out_features must be positive");
  }

  T3LinearLayerInfo info;
  info.in_features = in_features;
  info.out_features = out_features;
  info.bias = bias;
  return info;
}

LearnedPositionEmbeddingsInfo learned_position_embeddings_info(int64_t seq_len,
                                                               int64_t model_dim,
                                                               double init_std) {
  if (seq_len <= 0) {
    throw Error("LearnedPositionEmbeddings seq_len must be positive");
  }
  if (model_dim <= 0) {
    throw Error("LearnedPositionEmbeddings model_dim must be positive");
  }
  if (init_std <= 0.0) {
    throw Error("LearnedPositionEmbeddings init_std must be positive");
  }

  LearnedPositionEmbeddingsInfo info;
  info.seq_len = seq_len;
  info.model_dim = model_dim;
  info.init_std = init_std;
  info.embedding_shape = {seq_len, model_dim};
  return info;
}

T3Tensor3D learned_position_embeddings_forward(
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& embedding_weight,
    int64_t sequence_length) {
  if (info.seq_len <= 0 || info.model_dim <= 0) {
    throw Error("LearnedPositionEmbeddings dimensions must be positive");
  }
  if (sequence_length < 0) {
    throw Error("LearnedPositionEmbeddings sequence_length must be nonnegative");
  }
  if (sequence_length > info.seq_len) {
    throw Error("LearnedPositionEmbeddings sequence_length exceeds seq_len");
  }
  require_vector_size(embedding_weight.size(),
                      info.seq_len * info.model_dim,
                      "LearnedPositionEmbeddings weight");

  T3Tensor3D out;
  out.batch = 1;
  out.length = sequence_length;
  out.channels = info.model_dim;
  out.values.assign(static_cast<size_t>(sequence_length * info.model_dim), 0.0f);
  for (int64_t token = 0; token < sequence_length; ++token) {
    for (int64_t channel = 0; channel < info.model_dim; ++channel) {
      out.values[static_cast<size_t>(token * info.model_dim + channel)] =
          embedding_weight[static_cast<size_t>(token * info.model_dim + channel)];
    }
  }
  return out;
}

T3Tensor3D learned_position_embeddings_fixed(
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& embedding_weight,
    const std::vector<int64_t>& indices,
    int64_t batch) {
  if (info.seq_len <= 0 || info.model_dim <= 0) {
    throw Error("LearnedPositionEmbeddings dimensions must be positive");
  }
  if (batch <= 0) {
    throw Error("LearnedPositionEmbeddings fixed batch must be positive");
  }
  if (indices.empty()) {
    throw Error("LearnedPositionEmbeddings fixed indices must not be empty");
  }
  if (indices.size() % static_cast<size_t>(batch) != 0) {
    throw Error("LearnedPositionEmbeddings fixed indices size must be divisible by batch");
  }
  require_vector_size(embedding_weight.size(),
                      info.seq_len * info.model_dim,
                      "LearnedPositionEmbeddings weight");

  const int64_t length = static_cast<int64_t>(indices.size() / static_cast<size_t>(batch));
  T3Tensor3D out;
  out.batch = batch;
  out.length = length;
  out.channels = info.model_dim;
  out.values.assign(static_cast<size_t>(batch * length * info.model_dim), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t token = 0; token < length; ++token) {
      const int64_t index = indices[static_cast<size_t>(b * length + token)];
      if (index < 0 || index >= info.seq_len) {
        throw Error("LearnedPositionEmbeddings fixed index out of range");
      }
      for (int64_t channel = 0; channel < info.model_dim; ++channel) {
        out.values[static_cast<size_t>((b * length + token) * info.model_dim + channel)] =
            embedding_weight[static_cast<size_t>(index * info.model_dim + channel)];
      }
    }
  }
  return out;
}

T3RelativePositionBiasInfo t3_relative_position_bias_info(double scale,
                                                          bool causal,
                                                          int64_t num_buckets,
                                                          int64_t max_distance,
                                                          int64_t heads) {
  if (scale <= 0.0) {
    throw Error("RelativePositionBias scale must be positive");
  }
  if (num_buckets < 2) {
    throw Error("RelativePositionBias num_buckets must be at least 2");
  }
  if (!causal && num_buckets < 4) {
    throw Error("RelativePositionBias non-causal mode requires at least 4 buckets");
  }
  if (max_distance <= num_buckets / 2) {
    throw Error("RelativePositionBias max_distance must be greater than num_buckets / 2");
  }
  if (heads <= 0) {
    throw Error("RelativePositionBias heads must be positive");
  }

  T3RelativePositionBiasInfo info;
  info.scale = scale;
  info.causal = causal;
  info.num_buckets = num_buckets;
  info.max_distance = max_distance;
  info.heads = heads;
  info.embedding_shape = {num_buckets, heads};
  return info;
}

T3AttentionQKVInfo t3_attention_qkv_info(int64_t n_heads,
                                         int64_t head_dim,
                                         double dropout_rate,
                                         double scale,
                                         bool flash) {
  if (n_heads <= 0) {
    throw Error("AttentionQKV n_heads must be positive");
  }
  if (head_dim <= 0) {
    throw Error("AttentionQKV head_dim must be positive");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error("AttentionQKV dropout_rate must be in [0, 1)");
  }
  if (scale < 0.0) {
    throw Error("AttentionQKV scale must be non-negative");
  }

  T3AttentionQKVInfo info;
  info.n_heads = n_heads;
  info.head_dim = head_dim;
  info.scale = scale == 0.0 ? std::pow(static_cast<double>(head_dim), -0.5) : scale;
  info.flash = flash;
  info.dropout_rate = dropout_rate;
  info.has_flash_config = flash;
  info.flash_enable_flash = flash;
  info.flash_enable_math = true;
  info.flash_enable_mem_efficient = flash;
  return info;
}

float T3Tensor3D::at(int64_t batch_index,
                     int64_t time_index,
                     int64_t channel_index) const {
  if (batch_index < 0 || batch_index >= batch ||
      time_index < 0 || time_index >= length ||
      channel_index < 0 || channel_index >= channels) {
    throw Error("T3Tensor3D index out of range");
  }
  return values.at(static_cast<size_t>(
      (batch_index * length + time_index) * channels + channel_index));
}

T3Tensor3D t3_token_embedding_forward(int64_t num_embeddings,
                                      int64_t embedding_dim,
                                      const std::vector<float>& embedding_weight,
                                      const std::vector<int64_t>& token_ids,
                                      int64_t batch) {
  if (num_embeddings <= 0) {
    throw Error("T3 token embedding num_embeddings must be positive");
  }
  if (embedding_dim <= 0) {
    throw Error("T3 token embedding embedding_dim must be positive");
  }
  if (batch <= 0) {
    throw Error("T3 token embedding batch must be positive");
  }
  if (token_ids.empty()) {
    throw Error("T3 token embedding token_ids must not be empty");
  }
  if (token_ids.size() % static_cast<size_t>(batch) != 0) {
    throw Error("T3 token embedding token_ids size must be divisible by batch");
  }
  require_vector_size(embedding_weight.size(),
                      num_embeddings * embedding_dim,
                      "T3 token embedding weight");

  const int64_t length = static_cast<int64_t>(token_ids.size() / static_cast<size_t>(batch));
  T3Tensor3D out;
  out.batch = batch;
  out.length = length;
  out.channels = embedding_dim;
  out.values.assign(static_cast<size_t>(batch * length * embedding_dim), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t token = 0; token < length; ++token) {
      const int64_t token_id = token_ids[static_cast<size_t>(b * length + token)];
      if (token_id < 0 || token_id >= num_embeddings) {
        throw Error("T3 token embedding token id out of range");
      }
      for (int64_t channel = 0; channel < embedding_dim; ++channel) {
        out.values[static_cast<size_t>((b * length + token) * embedding_dim + channel)] =
            embedding_weight[static_cast<size_t>(token_id * embedding_dim + channel)];
      }
    }
  }
  return out;
}

T3Tensor3D t3_add_learned_position_embeddings(
    const T3Tensor3D& token_embeddings,
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& position_weight) {
  if (token_embeddings.batch <= 0 || token_embeddings.length < 0 ||
      token_embeddings.channels <= 0) {
    throw Error("T3 learned position add token embedding shape must be valid");
  }
  if (token_embeddings.channels != info.model_dim) {
    throw Error("T3 learned position add model_dim must match token embedding channels");
  }
  require_vector_size(token_embeddings.values.size(),
                      token_embeddings.batch * token_embeddings.length *
                          token_embeddings.channels,
                      "T3 learned position add token embeddings");
  const T3Tensor3D positions =
      learned_position_embeddings_forward(info, position_weight, token_embeddings.length);

  T3Tensor3D out = token_embeddings;
  for (int64_t b = 0; b < out.batch; ++b) {
    for (int64_t token = 0; token < out.length; ++token) {
      for (int64_t channel = 0; channel < out.channels; ++channel) {
        out.values[static_cast<size_t>((b * out.length + token) * out.channels + channel)] +=
            positions.values[static_cast<size_t>(token * out.channels + channel)];
      }
    }
  }
  return out;
}

T3Tensor3D t3_add_fixed_position_embeddings(
    const T3Tensor3D& token_embeddings,
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& position_weight,
    const std::vector<int64_t>& position_indices) {
  if (token_embeddings.batch <= 0 || token_embeddings.length <= 0 ||
      token_embeddings.channels <= 0) {
    throw Error("T3 fixed position add token embedding shape must be valid");
  }
  if (token_embeddings.channels != info.model_dim) {
    throw Error("T3 fixed position add model_dim must match token embedding channels");
  }
  require_vector_size(token_embeddings.values.size(),
                      token_embeddings.batch * token_embeddings.length *
                          token_embeddings.channels,
                      "T3 fixed position add token embeddings");
  const T3Tensor3D positions = learned_position_embeddings_fixed(
      info, position_weight, position_indices, token_embeddings.batch);
  if (positions.length != token_embeddings.length) {
    throw Error("T3 fixed position add indices length must match token embedding length");
  }

  T3Tensor3D out = token_embeddings;
  for (size_t i = 0; i < out.values.size(); ++i) {
    out.values[i] += positions.values[i];
  }
  return out;
}

T3InputEmbeddingWeights t3_input_embedding_weights_from_state_dict(
    const T3InputEmbeddingInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.text_vocab_size <= 0 || info.speech_vocab_size <= 0 ||
      info.hidden_size <= 0) {
    throw Error("T3 input embedding state_dict info is invalid");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };

  T3InputEmbeddingWeights weights;
  weights.text_embedding_weight =
      copy_required_t3_tensor(tensors,
                              key("text_emb.weight"),
                              {info.text_vocab_size, info.hidden_size},
                              "T3 input embedding text_emb");
  weights.speech_embedding_weight =
      copy_required_t3_tensor(tensors,
                              key("speech_emb.weight"),
                              {info.speech_vocab_size, info.hidden_size},
                              "T3 input embedding speech_emb");
  if (info.learned_position_embeddings) {
    if (info.text_position.seq_len <= 0 ||
        info.text_position.model_dim != info.hidden_size ||
        info.speech_position.seq_len <= 0 ||
        info.speech_position.model_dim != info.hidden_size) {
      throw Error("T3 input embedding position info mismatch");
    }
    weights.text_position_weight =
        copy_required_t3_tensor(tensors,
                                key("text_pos_emb.emb.weight"),
                                {info.text_position.seq_len, info.hidden_size},
                                "T3 input embedding text_pos_emb");
    weights.speech_position_weight =
        copy_required_t3_tensor(tensors,
                                key("speech_pos_emb.emb.weight"),
                                {info.speech_position.seq_len, info.hidden_size},
                                "T3 input embedding speech_pos_emb");
  } else {
    reject_t3_tensor_if_present(tensors,
                                key("text_pos_emb.emb.weight"),
                                "T3 input embedding");
    reject_t3_tensor_if_present(tensors,
                                key("speech_pos_emb.emb.weight"),
                                "T3 input embedding");
  }
  return weights;
}

T3Tensor3D t3_text_tokens_to_embeds(
    const T3InputEmbeddingInfo& info,
    const std::vector<int64_t>& text_tokens,
    int64_t batch,
    const T3InputEmbeddingWeights& weights) {
  if (info.text_vocab_size <= 0 || info.hidden_size <= 0) {
    throw Error("T3 text token embeds info dimensions must be positive");
  }
  T3Tensor3D out =
      t3_token_embedding_forward(info.text_vocab_size,
                                 info.hidden_size,
                                 weights.text_embedding_weight,
                                 text_tokens,
                                 batch);
  if (info.learned_position_embeddings) {
    if (info.text_position.seq_len <= 0 ||
        info.text_position.model_dim != info.hidden_size) {
      throw Error("T3 text token embeds position info mismatch");
    }
    out = t3_add_learned_position_embeddings(
        out, info.text_position, weights.text_position_weight);
  }
  return out;
}

T3Tensor3D t3_speech_tokens_to_embeds(
    const T3InputEmbeddingInfo& info,
    const std::vector<int64_t>& speech_tokens,
    int64_t batch,
    const T3InputEmbeddingWeights& weights,
    const std::vector<int64_t>& position_indices) {
  if (info.speech_vocab_size <= 0 || info.hidden_size <= 0) {
    throw Error("T3 speech token embeds info dimensions must be positive");
  }
  T3Tensor3D out =
      t3_token_embedding_forward(info.speech_vocab_size,
                                 info.hidden_size,
                                 weights.speech_embedding_weight,
                                 speech_tokens,
                                 batch);
  if (info.learned_position_embeddings) {
    if (info.speech_position.seq_len <= 0 ||
        info.speech_position.model_dim != info.hidden_size) {
      throw Error("T3 speech token embeds position info mismatch");
    }
    if (position_indices.empty()) {
      out = t3_add_learned_position_embeddings(
          out, info.speech_position, weights.speech_position_weight);
    } else {
      out = t3_add_fixed_position_embeddings(
          out, info.speech_position, weights.speech_position_weight, position_indices);
    }
  } else if (!position_indices.empty()) {
    if (position_indices.size() != speech_tokens.size()) {
      throw Error("T3 speech token embeds position count must match token count");
    }
  }
  return out;
}

T3InputEmbedsResult t3_prepare_input_embeds(const T3Tensor3D& cond_emb,
                                            const T3Tensor3D& text_emb,
                                            const T3Tensor3D& speech_emb,
                                            double cfg_weight,
                                            bool is_gpt) {
  if (cond_emb.batch <= 0 || text_emb.batch <= 0 || speech_emb.batch <= 0) {
    throw Error("T3 prepare_input_embeds batches must be positive");
  }
  if (cond_emb.length < 0 || text_emb.length < 0 || speech_emb.length < 0) {
    throw Error("T3 prepare_input_embeds lengths must be nonnegative");
  }
  if (cond_emb.channels <= 0 || text_emb.channels <= 0 || speech_emb.channels <= 0) {
    throw Error("T3 prepare_input_embeds channels must be positive");
  }
  if (text_emb.batch != speech_emb.batch) {
    throw Error("T3 prepare_input_embeds text and speech batch sizes must match");
  }
  if (cond_emb.batch != 1 && cond_emb.batch != text_emb.batch) {
    throw Error("T3 prepare_input_embeds conditioning batch must be 1 or match text batch");
  }
  if (cond_emb.channels != text_emb.channels || speech_emb.channels != text_emb.channels) {
    throw Error("T3 prepare_input_embeds channel counts must match");
  }
  require_vector_size(cond_emb.values.size(),
                      cond_emb.batch * cond_emb.length * cond_emb.channels,
                      "T3 prepare_input_embeds cond_emb");
  require_vector_size(text_emb.values.size(),
                      text_emb.batch * text_emb.length * text_emb.channels,
                      "T3 prepare_input_embeds text_emb");
  require_vector_size(speech_emb.values.size(),
                      speech_emb.batch * speech_emb.length * speech_emb.channels,
                      "T3 prepare_input_embeds speech_emb");
  if (cfg_weight > 0.0 && !is_gpt && text_emb.batch < 2) {
    throw Error("T3 prepare_input_embeds CFG text zeroing requires at least two batches");
  }

  T3InputEmbedsResult result;
  result.cond_length = cond_emb.length;
  result.embeddings.batch = text_emb.batch;
  result.embeddings.length = cond_emb.length + text_emb.length + speech_emb.length;
  result.embeddings.channels = text_emb.channels;
  result.embeddings.values.assign(
      static_cast<size_t>(result.embeddings.batch * result.embeddings.length *
                          result.embeddings.channels),
      0.0f);

  auto set_value = [&](int64_t b, int64_t token, int64_t channel, float value) {
    result.embeddings.values[static_cast<size_t>(
        (b * result.embeddings.length + token) * result.embeddings.channels + channel)] = value;
  };

  for (int64_t b = 0; b < result.embeddings.batch; ++b) {
    const int64_t cond_batch = cond_emb.batch == 1 ? 0 : b;
    for (int64_t token = 0; token < cond_emb.length; ++token) {
      for (int64_t channel = 0; channel < cond_emb.channels; ++channel) {
        set_value(b,
                  token,
                  channel,
                  cond_emb.values[static_cast<size_t>(
                      (cond_batch * cond_emb.length + token) * cond_emb.channels + channel)]);
      }
    }

    int64_t token_offset = cond_emb.length;
    for (int64_t token = 0; token < text_emb.length; ++token) {
      for (int64_t channel = 0; channel < text_emb.channels; ++channel) {
        float value =
            text_emb.values[static_cast<size_t>(
                (b * text_emb.length + token) * text_emb.channels + channel)];
        if (cfg_weight > 0.0 && !is_gpt && b == 1) {
          value = 0.0f;
        }
        set_value(b, token_offset + token, channel, value);
      }
    }

    token_offset += text_emb.length;
    for (int64_t token = 0; token < speech_emb.length; ++token) {
      for (int64_t channel = 0; channel < speech_emb.channels; ++channel) {
        set_value(b,
                  token_offset + token,
                  channel,
                  speech_emb.values[static_cast<size_t>(
                      (b * speech_emb.length + token) * speech_emb.channels + channel)]);
      }
    }
  }

  return result;
}

T3InputEmbedsResult t3_prepare_input_embeds_from_ids(
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& speech_tokens,
    int64_t batch,
    const T3InputEmbeddingInfo& info,
    const T3InputEmbeddingWeights& weights,
    double cfg_weight,
    bool is_gpt) {
  const T3Tensor3D text_emb =
      t3_text_tokens_to_embeds(info, text_tokens, batch, weights);
  const T3Tensor3D speech_emb =
      t3_speech_tokens_to_embeds(info, speech_tokens, batch, weights);
  return t3_prepare_input_embeds(cond_emb,
                                 text_emb,
                                 speech_emb,
                                 cfg_weight,
                                 is_gpt);
}

T3Tensor3D t3_attention_qkv_forward(const T3AttentionQKVInfo& info,
                                    const std::vector<float>& q,
                                    const std::vector<float>& k,
                                    const std::vector<float>& v,
                                    int64_t batch,
                                    int64_t query_length,
                                    int64_t key_length,
                                    const std::vector<uint8_t>& mask) {
  if (batch <= 0) {
    throw Error("T3 AttentionQKV batch must be positive");
  }
  if (query_length <= 0) {
    throw Error("T3 AttentionQKV query_length must be positive");
  }
  if (key_length <= 0) {
    throw Error("T3 AttentionQKV key_length must be positive");
  }
  if (info.n_heads <= 0 || info.head_dim <= 0) {
    throw Error("T3 AttentionQKV dimensions must be positive");
  }
  if (info.scale <= 0.0) {
    throw Error("T3 AttentionQKV scale must be positive");
  }

  const int64_t channels = info.n_heads * info.head_dim;
  require_vector_size(q.size(), batch * query_length * channels, "T3 AttentionQKV q");
  require_vector_size(k.size(), batch * key_length * channels, "T3 AttentionQKV k");
  require_vector_size(v.size(), batch * key_length * channels, "T3 AttentionQKV v");

  const int64_t broadcast_mask_size = query_length * key_length;
  const int64_t batch_mask_size = batch * query_length * key_length;
  const int64_t head_mask_size = batch * info.n_heads * query_length * key_length;
  int mask_rank = 0;
  if (!mask.empty()) {
    if (mask.size() == static_cast<size_t>(broadcast_mask_size)) {
      mask_rank = 2;
    } else if (mask.size() == static_cast<size_t>(batch_mask_size)) {
      mask_rank = 3;
    } else if (mask.size() == static_cast<size_t>(head_mask_size)) {
      mask_rank = 4;
    } else {
      throw Error("T3 AttentionQKV mask size does not match supported shapes");
    }
  }

  auto mask_allows = [&](int64_t b, int64_t h, int64_t query, int64_t key) {
    if (mask_rank == 0) {
      return true;
    }
    if (mask_rank == 2) {
      return mask[static_cast<size_t>(query * key_length + key)] != 0;
    }
    if (mask_rank == 3) {
      return mask[static_cast<size_t>((b * query_length + query) * key_length + key)] != 0;
    }
    return mask[static_cast<size_t>(
               ((b * info.n_heads + h) * query_length + query) * key_length + key)] != 0;
  };

  auto q_at = [&](int64_t b, int64_t query, int64_t h, int64_t d) {
    return q[static_cast<size_t>(
        (b * query_length + query) * channels + h * info.head_dim + d)];
  };
  auto kv_at = [&](const std::vector<float>& values, int64_t b, int64_t key, int64_t h,
                   int64_t d) {
    return values[static_cast<size_t>(
        (b * key_length + key) * channels + h * info.head_dim + d)];
  };

  T3Tensor3D out;
  out.batch = batch;
  out.length = query_length;
  out.channels = channels;
  out.values.assign(static_cast<size_t>(batch * query_length * channels), 0.0f);

  std::vector<double> scores(static_cast<size_t>(key_length));
  const double negative_infinity = -std::numeric_limits<double>::infinity();
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.n_heads; ++h) {
      for (int64_t query = 0; query < query_length; ++query) {
        std::fill(scores.begin(), scores.end(), negative_infinity);
        double max_score = negative_infinity;
        bool any_key_visible = false;
        for (int64_t key = 0; key < key_length; ++key) {
          if (!mask_allows(b, h, query, key)) {
            continue;
          }
          double dot = 0.0;
          for (int64_t d = 0; d < info.head_dim; ++d) {
            dot += static_cast<double>(q_at(b, query, h, d)) *
                   static_cast<double>(kv_at(k, b, key, h, d));
          }
          const double score = dot * info.scale;
          scores[static_cast<size_t>(key)] = score;
          max_score = std::max(max_score, score);
          any_key_visible = true;
        }
        if (!any_key_visible) {
          throw Error("T3 AttentionQKV attention mask hides all keys");
        }

        double denominator = 0.0;
        for (const double score : scores) {
          if (score != negative_infinity) {
            denominator += std::exp(score - max_score);
          }
        }

        for (int64_t d = 0; d < info.head_dim; ++d) {
          double value = 0.0;
          for (int64_t key = 0; key < key_length; ++key) {
            const double score = scores[static_cast<size_t>(key)];
            if (score == negative_infinity) {
              continue;
            }
            const double probability = std::exp(score - max_score) / denominator;
            value += probability * static_cast<double>(kv_at(v, b, key, h, d));
          }
          out.values[static_cast<size_t>(
              (b * query_length + query) * channels + h * info.head_dim + d)] =
              static_cast<float>(value);
        }
      }
    }
  }

  return out;
}

T3AttentionBlockInfo t3_attention_block_info(int64_t channels,
                                             int64_t num_heads,
                                             int64_t num_head_channels,
                                             bool relative_pos_embeddings,
                                             bool flash_attention,
                                             double dropout_rate,
                                             double scale) {
  if (channels <= 0) {
    throw Error("AttentionBlock2 channels must be positive");
  }
  if (num_heads <= 0) {
    throw Error("AttentionBlock2 num_heads must be positive");
  }
  if (num_head_channels == 0 || num_head_channels < -1) {
    throw Error("AttentionBlock2 num_head_channels must be -1 or positive");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error("AttentionBlock2 dropout_rate must be in [0, 1)");
  }
  if (scale < 0.0) {
    throw Error("AttentionBlock2 scale must be non-negative");
  }

  int64_t resolved_heads = num_heads;
  if (num_head_channels != -1) {
    if (channels % num_head_channels != 0) {
      throw Error("AttentionBlock2 channels must be divisible by num_head_channels");
    }
    resolved_heads = channels / num_head_channels;
  }
  if (channels % resolved_heads != 0) {
    throw Error("AttentionBlock2 channels must be divisible by num_heads");
  }
  const int64_t head_dim = channels / resolved_heads;

  T3AttentionBlockInfo info;
  info.channels = channels;
  info.num_heads_argument = num_heads;
  info.num_head_channels_argument = num_head_channels;
  info.num_heads = resolved_heads;
  info.head_dim = head_dim;
  info.relative_pos_embeddings = relative_pos_embeddings;
  info.flash_attention = flash_attention;
  info.dropout_rate = dropout_rate;
  info.scale = scale == 0.0 ? std::pow(static_cast<double>(head_dim), -0.5) : scale;
  info.layer_norm_shape = channels;
  info.layer_norm_eps = 1e-5;
  info.to_q = t3_linear_layer_info(channels, channels);
  info.to_k = t3_linear_layer_info(channels, channels);
  info.to_v = t3_linear_layer_info(channels, channels);
  info.attention = t3_attention_qkv_info(resolved_heads,
                                         head_dim,
                                         dropout_rate,
                                         scale,
                                         flash_attention);
  info.proj_out = t3_linear_layer_info(channels, channels);
  if (relative_pos_embeddings) {
    info.relative_position_bias = t3_relative_position_bias_info(
        std::sqrt(static_cast<double>(head_dim)), false, 32, 64, num_heads);
  }
  return info;
}

T3Tensor3D t3_attention_block_forward(const T3AttentionBlockInfo& info,
                                      const std::vector<float>& x1,
                                      const std::vector<float>& x2,
                                      int64_t batch,
                                      int64_t query_length,
                                      int64_t key_length,
                                      const T3AttentionBlockWeights& weights,
                                      const std::vector<uint8_t>& mask) {
  if (batch <= 0) {
    throw Error("T3 AttentionBlock2 batch must be positive");
  }
  if (query_length <= 0) {
    throw Error("T3 AttentionBlock2 query_length must be positive");
  }
  if (key_length <= 0) {
    throw Error("T3 AttentionBlock2 key_length must be positive");
  }
  if (info.channels <= 0 || info.layer_norm_shape != info.channels) {
    throw Error("T3 AttentionBlock2 dimensions must be positive and self-consistent");
  }
  if (info.to_q.in_features != info.channels || info.to_q.out_features != info.channels ||
      info.to_k.in_features != info.channels || info.to_k.out_features != info.channels ||
      info.to_v.in_features != info.channels || info.to_v.out_features != info.channels ||
      info.proj_out.in_features != info.channels ||
      info.proj_out.out_features != info.channels) {
    throw Error("T3 AttentionBlock2 linear layers must preserve channel count");
  }
  if (info.attention.n_heads * info.attention.head_dim != info.channels) {
    throw Error("T3 AttentionBlock2 attention dimensions must match channels");
  }

  require_vector_size(x1.size(), batch * query_length * info.channels, "T3 AttentionBlock2 x1");
  require_vector_size(x2.size(), batch * key_length * info.channels, "T3 AttentionBlock2 x2");

  const std::vector<float> x1_norm = layer_norm_3d(x1,
                                                  batch,
                                                  query_length,
                                                  info.channels,
                                                  weights.layer_norm_weight,
                                                  weights.layer_norm_bias,
                                                  info.layer_norm_eps,
                                                  "T3 AttentionBlock2 x1");
  const std::vector<float> x2_norm = layer_norm_3d(x2,
                                                  batch,
                                                  key_length,
                                                  info.channels,
                                                  weights.layer_norm_weight,
                                                  weights.layer_norm_bias,
                                                  info.layer_norm_eps,
                                                  "T3 AttentionBlock2 x2");
  const std::vector<float> q = linear_3d(x1_norm,
                                        batch,
                                        query_length,
                                        info.to_q,
                                        weights.to_q_weight,
                                        weights.to_q_bias,
                                        "T3 AttentionBlock2 to_q");
  const std::vector<float> k = linear_3d(x2_norm,
                                        batch,
                                        key_length,
                                        info.to_k,
                                        weights.to_k_weight,
                                        weights.to_k_bias,
                                        "T3 AttentionBlock2 to_k");
  const std::vector<float> v = linear_3d(x2_norm,
                                        batch,
                                        key_length,
                                        info.to_v,
                                        weights.to_v_weight,
                                        weights.to_v_bias,
                                        "T3 AttentionBlock2 to_v");
  const T3Tensor3D attention =
      t3_attention_qkv_forward(info.attention, q, k, v, batch, query_length, key_length, mask);
  const std::vector<float> projected = linear_3d(attention.values,
                                                batch,
                                                query_length,
                                                info.proj_out,
                                                weights.proj_out_weight,
                                                weights.proj_out_bias,
                                                "T3 AttentionBlock2 proj_out");

  T3Tensor3D out;
  out.batch = batch;
  out.length = query_length;
  out.channels = info.channels;
  out.values.assign(static_cast<size_t>(batch * query_length * info.channels), 0.0f);
  for (size_t i = 0; i < out.values.size(); ++i) {
    out.values[i] = x1[i] + projected[i];
  }
  return out;
}

T3AttentionBlockWeights t3_attention_block_weights_from_state_dict(
    const T3AttentionBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.channels <= 0 || info.layer_norm_shape != info.channels) {
    throw Error("T3 AttentionBlock2 state_dict info is invalid");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };
  T3AttentionBlockWeights weights;
  weights.layer_norm_weight =
      copy_required_t3_tensor(tensors,
                              key("norm.weight"),
                              {info.channels},
                              "T3 AttentionBlock2 norm");
  weights.layer_norm_bias =
      copy_required_t3_tensor(tensors,
                              key("norm.bias"),
                              {info.channels},
                              "T3 AttentionBlock2 norm");
  weights.to_q_weight =
      copy_required_t3_tensor(tensors,
                              key("to_q.weight"),
                              {info.to_q.out_features, info.to_q.in_features},
                              "T3 AttentionBlock2 to_q");
  weights.to_q_bias =
      copy_required_t3_tensor(tensors,
                              key("to_q.bias"),
                              {info.to_q.out_features},
                              "T3 AttentionBlock2 to_q");
  weights.to_k_weight =
      copy_required_t3_tensor(tensors,
                              key("to_k.weight"),
                              {info.to_k.out_features, info.to_k.in_features},
                              "T3 AttentionBlock2 to_k");
  weights.to_k_bias =
      copy_required_t3_tensor(tensors,
                              key("to_k.bias"),
                              {info.to_k.out_features},
                              "T3 AttentionBlock2 to_k");
  weights.to_v_weight =
      copy_required_t3_tensor(tensors,
                              key("to_v.weight"),
                              {info.to_v.out_features, info.to_v.in_features},
                              "T3 AttentionBlock2 to_v");
  weights.to_v_bias =
      copy_required_t3_tensor(tensors,
                              key("to_v.bias"),
                              {info.to_v.out_features},
                              "T3 AttentionBlock2 to_v");
  weights.proj_out_weight =
      copy_required_t3_tensor(tensors,
                              key("proj_out.weight"),
                              {info.proj_out.out_features, info.proj_out.in_features},
                              "T3 AttentionBlock2 proj_out");
  weights.proj_out_bias =
      copy_required_t3_tensor(tensors,
                              key("proj_out.bias"),
                              {info.proj_out.out_features},
                              "T3 AttentionBlock2 proj_out");
  return weights;
}

T3PerceiverInfo t3_perceiver_info(int64_t pre_attention_query_token,
                                  int64_t pre_attention_query_size,
                                  int64_t embedding_dim,
                                  int64_t num_attn_heads) {
  if (pre_attention_query_token <= 0) {
    throw Error("Perceiver pre_attention_query_token must be positive");
  }
  if (pre_attention_query_size <= 0) {
    throw Error("Perceiver pre_attention_query_size must be positive");
  }
  if (embedding_dim <= 0) {
    throw Error("Perceiver embedding_dim must be positive");
  }
  if (num_attn_heads <= 0) {
    throw Error("Perceiver num_attn_heads must be positive");
  }

  T3PerceiverInfo info;
  info.pre_attention_query_token = pre_attention_query_token;
  info.pre_attention_query_size = pre_attention_query_size;
  info.embedding_dim = embedding_dim;
  info.num_attn_heads = num_attn_heads;
  info.pre_attention_query_shape = {1, pre_attention_query_token, pre_attention_query_size};
  info.pre_attention_query_uniform_bound =
      std::sqrt(3.0) *
      std::sqrt(2.0 / static_cast<double>(pre_attention_query_token + pre_attention_query_token));
  info.attention_block = t3_attention_block_info(embedding_dim, num_attn_heads);
  info.forward_cross_attention_calls = 1;
  info.forward_self_attention_calls = 1;
  return info;
}

T3Tensor3D t3_perceiver_forward(const T3PerceiverInfo& info,
                                const std::vector<float>& h,
                                int64_t batch,
                                int64_t input_length,
                                const T3PerceiverWeights& weights,
                                const std::vector<uint8_t>& cross_mask,
                                const std::vector<uint8_t>& self_mask) {
  if (batch <= 0) {
    throw Error("T3 Perceiver batch must be positive");
  }
  if (input_length <= 0) {
    throw Error("T3 Perceiver input_length must be positive");
  }
  if (info.pre_attention_query_token <= 0 || info.embedding_dim <= 0) {
    throw Error("T3 Perceiver dimensions must be positive");
  }
  if (info.pre_attention_query_size != info.embedding_dim) {
    throw Error("T3 Perceiver pre_attention_query_size must match embedding_dim");
  }
  if (info.attention_block.channels != info.embedding_dim ||
      info.attention_block.num_heads != info.num_attn_heads) {
    throw Error("T3 Perceiver attention block must match Perceiver dimensions");
  }
  if (info.forward_cross_attention_calls != 1 || info.forward_self_attention_calls != 1) {
    throw Error("T3 Perceiver forward expects one cross-attention and one self-attention call");
  }

  require_vector_size(h.size(),
                      batch * input_length * info.embedding_dim,
                      "T3 Perceiver input");
  require_vector_size(weights.pre_attention_query.size(),
                      info.pre_attention_query_token * info.embedding_dim,
                      "T3 Perceiver pre_attention_query");

  std::vector<float> expanded_query(
      static_cast<size_t>(batch * info.pre_attention_query_token * info.embedding_dim), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t token = 0; token < info.pre_attention_query_token; ++token) {
      for (int64_t channel = 0; channel < info.embedding_dim; ++channel) {
        expanded_query[static_cast<size_t>(
            (b * info.pre_attention_query_token + token) * info.embedding_dim + channel)] =
            weights.pre_attention_query[static_cast<size_t>(
                token * info.embedding_dim + channel)];
      }
    }
  }

  const T3Tensor3D cross_attention =
      t3_attention_block_forward(info.attention_block,
                                 expanded_query,
                                 h,
                                 batch,
                                 info.pre_attention_query_token,
                                 input_length,
                                 weights.attention,
                                 cross_mask);
  return t3_attention_block_forward(info.attention_block,
                                    cross_attention.values,
                                    cross_attention.values,
                                    batch,
                                    info.pre_attention_query_token,
                                    info.pre_attention_query_token,
                                    weights.attention,
                                    self_mask);
}

T3PerceiverWeights t3_perceiver_weights_from_state_dict(
    const T3PerceiverInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.pre_attention_query_token <= 0 || info.embedding_dim <= 0 ||
      info.pre_attention_query_size != info.embedding_dim) {
    throw Error("T3 Perceiver state_dict info is invalid");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };

  T3PerceiverWeights weights;
  weights.pre_attention_query =
      copy_required_t3_tensor(tensors,
                              key("pre_attention_query"),
                              {1, info.pre_attention_query_token, info.embedding_dim},
                              "T3 Perceiver pre_attention_query");
  weights.attention =
      t3_attention_block_weights_from_state_dict(info.attention_block,
                                                 tensors,
                                                 key("attn"));
  return weights;
}

T3CondEncInfo t3_cond_enc_info(const T3Config& hp) {
  if (hp.encoder_type != "voice_encoder") {
    throw Error("unsupported T3 conditioning encoder_type");
  }
  const int64_t n_channels = hp.n_channels();

  T3CondEncInfo info;
  info.encoder_type = hp.encoder_type;
  info.speaker_embed_size = hp.speaker_embed_size;
  info.n_channels = n_channels;
  info.speaker_projection = t3_linear_layer_info(hp.speaker_embed_size, n_channels);
  info.emotion_adv = hp.emotion_adv;
  if (hp.emotion_adv) {
    info.emotion_adv_projection = t3_linear_layer_info(1, n_channels, false);
    info.emotion_token_count = 1;
  } else {
    info.emotion_token_count = 0;
  }
  info.use_perceiver_resampler = hp.use_perceiver_resampler;
  if (hp.use_perceiver_resampler) {
    info.perceiver = t3_perceiver_info();
    info.perceiver_prompt_token_count = info.perceiver.pre_attention_query_token;
  } else {
    info.perceiver_prompt_token_count = 0;
  }
  info.clap_implemented = false;
  info.speaker_token_count = 1;
  info.clap_token_count = 0;
  return info;
}

float T3CondEncForwardResult::at(int64_t batch_index,
                                 int64_t token_index,
                                 int64_t channel_index) const {
  if (batch_index < 0 || batch_index >= batch ||
      token_index < 0 || token_index >= token_count ||
      channel_index < 0 || channel_index >= channels) {
    throw Error("T3CondEncForwardResult index out of range");
  }
  return values.at(static_cast<size_t>(
      (batch_index * token_count + token_index) * channels + channel_index));
}

T3CondEncForwardResult t3_cond_enc_forward(
    const T3CondEncInfo& info,
    const std::vector<float>& speaker_emb,
    int64_t batch,
    const std::vector<float>& speaker_weight,
    const std::vector<float>& speaker_bias,
    const std::vector<float>& cond_prompt_speech_emb,
    int64_t prompt_token_count,
    const std::vector<float>& emotion_adv,
    const std::vector<float>& emotion_adv_weight,
    const T3PerceiverWeights* perceiver_weights) {
  if (batch <= 0) {
    throw Error("T3CondEnc forward batch must be positive");
  }
  if (info.encoder_type != "voice_encoder") {
    throw Error("unsupported T3 conditioning encoder_type");
  }
  if (info.speaker_embed_size <= 0 || info.n_channels <= 0) {
    throw Error("T3CondEnc forward dimensions must be positive");
  }
  if (info.speaker_token_count != 1) {
    throw Error("T3CondEnc forward expects exactly one speaker token");
  }
  if (info.emotion_adv && info.emotion_token_count != 1) {
    throw Error("T3CondEnc forward expects exactly one emotion token");
  }
  if (!info.emotion_adv && info.emotion_token_count != 0) {
    throw Error("T3CondEnc forward emotion token count must be zero when disabled");
  }
  if (prompt_token_count < 0) {
    throw Error("T3CondEnc forward prompt_token_count must be non-negative");
  }

  require_vector_size(speaker_emb.size(),
                      batch * info.speaker_embed_size,
                      "T3CondEnc speaker_emb");
  require_vector_size(speaker_weight.size(),
                      info.n_channels * info.speaker_embed_size,
                      "T3CondEnc speaker_weight");
  require_vector_size(speaker_bias.size(),
                      info.n_channels,
                      "T3CondEnc speaker_bias");
  if (prompt_token_count > 0) {
    require_vector_size(cond_prompt_speech_emb.size(),
                        batch * prompt_token_count * info.n_channels,
                        "T3CondEnc cond_prompt_speech_emb");
    if (info.use_perceiver_resampler) {
      if (perceiver_weights == nullptr) {
        throw Error("T3CondEnc forward prompt Perceiver resampler requires weights");
      }
      if (info.perceiver_prompt_token_count != info.perceiver.pre_attention_query_token) {
        throw Error("T3CondEnc forward Perceiver prompt token count drifted");
      }
      if (info.perceiver.embedding_dim != info.n_channels) {
        throw Error("T3CondEnc forward Perceiver embedding_dim must match n_channels");
      }
    }
  } else if (!cond_prompt_speech_emb.empty()) {
    throw Error("T3CondEnc cond_prompt_speech_emb requires prompt_token_count");
  }

  if (info.emotion_adv) {
    require_vector_size(emotion_adv.size(), batch, "T3CondEnc emotion_adv");
    require_vector_size(emotion_adv_weight.size(),
                        info.n_channels,
                        "T3CondEnc emotion_adv_weight");
  } else {
    if (!emotion_adv.empty() || !emotion_adv_weight.empty()) {
      throw Error("T3CondEnc emotion inputs provided when emotion_adv is disabled");
    }
  }

  std::vector<float> prompt_values;
  int64_t prompt_output_tokens = prompt_token_count;
  if (prompt_token_count > 0 && info.use_perceiver_resampler) {
    const T3Tensor3D prompt =
        t3_perceiver_forward(info.perceiver,
                             cond_prompt_speech_emb,
                             batch,
                             prompt_token_count,
                             *perceiver_weights);
    prompt_output_tokens = prompt.length;
    prompt_values = prompt.values;
  } else {
    prompt_values = cond_prompt_speech_emb;
  }

  const int64_t output_tokens =
      info.speaker_token_count + prompt_output_tokens + info.emotion_token_count;
  T3CondEncForwardResult out;
  out.batch = batch;
  out.token_count = output_tokens;
  out.channels = info.n_channels;
  out.values.assign(static_cast<size_t>(batch * output_tokens * info.n_channels), 0.0f);

  auto set_value = [&](int64_t b, int64_t token, int64_t channel, float value) {
    out.values[static_cast<size_t>((b * output_tokens + token) * info.n_channels + channel)] =
        value;
  };

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t channel = 0; channel < info.n_channels; ++channel) {
      double value = static_cast<double>(speaker_bias[static_cast<size_t>(channel)]);
      for (int64_t feature = 0; feature < info.speaker_embed_size; ++feature) {
        value += static_cast<double>(
                     speaker_emb[static_cast<size_t>(b * info.speaker_embed_size + feature)]) *
                 static_cast<double>(
                     speaker_weight[static_cast<size_t>(channel * info.speaker_embed_size +
                                                        feature)]);
      }
      set_value(b, 0, channel, static_cast<float>(value));
    }
  }

  int64_t token_offset = info.speaker_token_count;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t token = 0; token < prompt_output_tokens; ++token) {
      for (int64_t channel = 0; channel < info.n_channels; ++channel) {
        const size_t source = static_cast<size_t>(
            (b * prompt_output_tokens + token) * info.n_channels + channel);
        set_value(b, token_offset + token, channel, prompt_values[source]);
      }
    }
  }
  token_offset += prompt_output_tokens;

  if (info.emotion_adv) {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t channel = 0; channel < info.n_channels; ++channel) {
        const double value =
            static_cast<double>(emotion_adv[static_cast<size_t>(b)]) *
            static_cast<double>(emotion_adv_weight[static_cast<size_t>(channel)]);
        set_value(b, token_offset, channel, static_cast<float>(value));
      }
    }
  }

  return out;
}

T3CondEncForwardResult t3_cond_enc_forward_from_tokens(
    const T3CondEncInfo& info,
    const std::vector<float>& speaker_emb,
    int64_t batch,
    const std::vector<float>& speaker_weight,
    const std::vector<float>& speaker_bias,
    const std::vector<int64_t>& cond_prompt_speech_tokens,
    int64_t prompt_token_count,
    const T3InputEmbeddingInfo& embedding_info,
    const T3InputEmbeddingWeights& embedding_weights,
    const std::vector<float>& emotion_adv,
    const std::vector<float>& emotion_adv_weight,
    const T3PerceiverWeights* perceiver_weights) {
  if (prompt_token_count < 0) {
    throw Error("T3CondEnc forward from tokens prompt_token_count must be non-negative");
  }
  if (batch <= 0) {
    throw Error("T3CondEnc forward from tokens batch must be positive");
  }
  std::vector<float> prompt_values;
  if (prompt_token_count > 0) {
    require_vector_size(cond_prompt_speech_tokens.size(),
                        batch * prompt_token_count,
                        "T3CondEnc prompt speech tokens");
    const T3Tensor3D prompt_emb =
        t3_speech_tokens_to_embeds(embedding_info,
                                   cond_prompt_speech_tokens,
                                   batch,
                                   embedding_weights);
    prompt_values = prompt_emb.values;
  } else if (!cond_prompt_speech_tokens.empty()) {
    throw Error("T3CondEnc prompt speech tokens require prompt_token_count");
  }
  return t3_cond_enc_forward(info,
                             speaker_emb,
                             batch,
                             speaker_weight,
                             speaker_bias,
                             prompt_values,
                             prompt_token_count,
                             emotion_adv,
                             emotion_adv_weight,
                             perceiver_weights);
}

T3CondEncWeights t3_cond_enc_weights_from_state_dict(
    const T3CondEncInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.encoder_type != "voice_encoder") {
    throw Error("unsupported T3 conditioning encoder_type");
  }
  if (info.speaker_embed_size <= 0 || info.n_channels <= 0 ||
      info.speaker_projection.in_features != info.speaker_embed_size ||
      info.speaker_projection.out_features != info.n_channels ||
      !info.speaker_projection.bias) {
    throw Error("T3CondEnc state_dict speaker projection info mismatch");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };

  T3CondEncWeights weights;
  weights.speaker_weight =
      copy_required_t3_tensor(tensors,
                              key("spkr_enc.weight"),
                              {info.n_channels, info.speaker_embed_size},
                              "T3CondEnc spkr_enc");
  weights.speaker_bias =
      copy_required_t3_tensor(tensors,
                              key("spkr_enc.bias"),
                              {info.n_channels},
                              "T3CondEnc spkr_enc");
  if (info.emotion_adv) {
    if (info.emotion_adv_projection.in_features != 1 ||
        info.emotion_adv_projection.out_features != info.n_channels ||
        info.emotion_adv_projection.bias) {
      throw Error("T3CondEnc state_dict emotion_adv projection info mismatch");
    }
    weights.emotion_adv_weight =
        copy_required_t3_tensor(tensors,
                                key("emotion_adv_fc.weight"),
                                {info.n_channels, 1},
                                "T3CondEnc emotion_adv_fc");
  } else {
    reject_t3_tensor_if_present(tensors,
                                key("emotion_adv_fc.weight"),
                                "T3CondEnc");
  }

  if (info.use_perceiver_resampler) {
    if (info.perceiver_prompt_token_count != info.perceiver.pre_attention_query_token ||
        info.perceiver.embedding_dim != info.n_channels) {
      throw Error("T3CondEnc state_dict Perceiver info mismatch");
    }
    weights.perceiver =
        t3_perceiver_weights_from_state_dict(info.perceiver, tensors, key("perceiver"));
  } else {
    reject_t3_tensor_if_present(tensors,
                                key("perceiver.pre_attention_query"),
                                "T3CondEnc");
  }

  return weights;
}

T3ForwardPostprocessInfo t3_forward_postprocess_info(const T3Config& hp,
                                                     bool is_gpt) {
  T3ForwardPostprocessInfo info;
  info.hidden_size = hp.n_channels();
  info.text_vocab_size = hp.text_tokens_dict_size;
  info.speech_vocab_size = hp.speech_tokens_dict_size;
  info.text_head =
      t3_linear_layer_info(info.hidden_size, info.text_vocab_size, false);
  info.speech_head =
      t3_linear_layer_info(info.hidden_size, info.speech_vocab_size, is_gpt);
  return info;
}

T3ForwardPostprocessResult t3_forward_postprocess(
    const T3ForwardPostprocessInfo& info,
    const T3Tensor3D& hidden_states,
    int64_t cond_length,
    int64_t text_length,
    int64_t speech_length,
    const std::vector<int64_t>& text_token_lens,
    const std::vector<int64_t>& speech_token_lens,
    const T3ForwardPostprocessWeights& weights) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 forward postprocess hidden_states shape must be positive");
  }
  if (info.hidden_size <= 0 || info.text_vocab_size <= 0 ||
      info.speech_vocab_size <= 0) {
    throw Error("T3 forward postprocess info dimensions must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 forward postprocess hidden size mismatch");
  }
  if (cond_length < 0 || text_length <= 0 || speech_length <= 0) {
    throw Error("T3 forward postprocess lengths are invalid");
  }
  if (hidden_states.length < cond_length + text_length + speech_length) {
    throw Error("T3 forward postprocess hidden_states length is too short");
  }
  if (text_token_lens.size() != static_cast<size_t>(hidden_states.batch) ||
      speech_token_lens.size() != static_cast<size_t>(hidden_states.batch)) {
    throw Error("T3 forward postprocess token length count must match batch");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 forward postprocess hidden_states");
  if (info.text_head.in_features != info.hidden_size ||
      info.text_head.out_features != info.text_vocab_size ||
      info.text_head.bias) {
    throw Error("T3 forward postprocess text_head info mismatch");
  }
  if (info.speech_head.in_features != info.hidden_size ||
      info.speech_head.out_features != info.speech_vocab_size) {
    throw Error("T3 forward postprocess speech_head info mismatch");
  }

  T3ForwardPostprocessResult result;
  result.hidden_states = hidden_states;
  result.text_latents.batch = hidden_states.batch;
  result.text_latents.length = text_length;
  result.text_latents.channels = info.hidden_size;
  result.text_latents.values.assign(
      static_cast<size_t>(hidden_states.batch * text_length * info.hidden_size), 0.0f);
  result.speech_latents.batch = hidden_states.batch;
  result.speech_latents.length = speech_length;
  result.speech_latents.channels = info.hidden_size;
  result.speech_latents.values.assign(
      static_cast<size_t>(hidden_states.batch * speech_length * info.hidden_size), 0.0f);

  const int64_t speech_start = cond_length + text_length;
  for (int64_t b = 0; b < hidden_states.batch; ++b) {
    const int64_t text_tokens = text_token_lens.at(static_cast<size_t>(b));
    const int64_t speech_tokens = speech_token_lens.at(static_cast<size_t>(b));
    if (text_tokens < 0 || text_tokens > text_length ||
        speech_tokens < 0 || speech_tokens > speech_length) {
      throw Error("T3 forward postprocess token length is outside padded range");
    }
    for (int64_t t = 0; t < text_tokens; ++t) {
      for (int64_t c = 0; c < info.hidden_size; ++c) {
        result.text_latents.values.at(static_cast<size_t>(
            (b * text_length + t) * info.hidden_size + c)) =
            hidden_states.values.at(static_cast<size_t>(
                (b * hidden_states.length + cond_length + t) * info.hidden_size + c));
      }
    }
    for (int64_t t = 0; t < speech_tokens; ++t) {
      for (int64_t c = 0; c < info.hidden_size; ++c) {
        result.speech_latents.values.at(static_cast<size_t>(
            (b * speech_length + t) * info.hidden_size + c)) =
            hidden_states.values.at(static_cast<size_t>(
                (b * hidden_states.length + speech_start + t) * info.hidden_size + c));
      }
    }
  }

  result.text_logits.batch = hidden_states.batch;
  result.text_logits.length = text_length;
  result.text_logits.channels = info.text_vocab_size;
  result.text_logits.values = linear_3d(result.text_latents.values,
                                        hidden_states.batch,
                                        text_length,
                                        info.text_head,
                                        weights.text_head_weight,
                                        {},
                                        "T3 forward postprocess text_head");
  result.speech_logits.batch = hidden_states.batch;
  result.speech_logits.length = speech_length;
  result.speech_logits.channels = info.speech_vocab_size;
  result.speech_logits.values = linear_3d(result.speech_latents.values,
                                          hidden_states.batch,
                                          speech_length,
                                          info.speech_head,
                                          weights.speech_head_weight,
                                          weights.speech_head_bias,
                                          "T3 forward postprocess speech_head");
  return result;
}

T3ForwardPostprocessWeights t3_forward_postprocess_weights_from_state_dict(
    const T3ForwardPostprocessInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.hidden_size <= 0 || info.text_vocab_size <= 0 ||
      info.speech_vocab_size <= 0 ||
      info.text_head.in_features != info.hidden_size ||
      info.text_head.out_features != info.text_vocab_size ||
      info.text_head.bias ||
      info.speech_head.in_features != info.hidden_size ||
      info.speech_head.out_features != info.speech_vocab_size) {
    throw Error("T3 forward postprocess state_dict info mismatch");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };

  T3ForwardPostprocessWeights weights;
  weights.text_head_weight =
      copy_required_t3_tensor(tensors,
                              key("text_head.weight"),
                              {info.text_vocab_size, info.hidden_size},
                              "T3 forward postprocess text_head");
  reject_t3_tensor_if_present(tensors,
                              key("text_head.bias"),
                              "T3 forward postprocess");
  weights.speech_head_weight =
      copy_required_t3_tensor(tensors,
                              key("speech_head.weight"),
                              {info.speech_vocab_size, info.hidden_size},
                              "T3 forward postprocess speech_head");
  if (info.speech_head.bias) {
    weights.speech_head_bias =
        copy_required_t3_tensor(tensors,
                                key("speech_head.bias"),
                                {info.speech_vocab_size},
                                "T3 forward postprocess speech_head");
  } else {
    reject_t3_tensor_if_present(tensors,
                                key("speech_head.bias"),
                                "T3 forward postprocess");
  }
  return weights;
}

T3LlamaRmsNormInfo t3_llama_rms_norm_info(int64_t hidden_size, double eps) {
  if (hidden_size <= 0) {
    throw Error("T3 Llama RMSNorm hidden_size must be positive");
  }
  if (eps <= 0.0) {
    throw Error("T3 Llama RMSNorm eps must be positive");
  }

  T3LlamaRmsNormInfo info;
  info.hidden_size = hidden_size;
  info.eps = eps;
  info.weight_shape = {hidden_size};
  return info;
}

T3Tensor3D t3_llama_rms_norm_forward(
    const T3LlamaRmsNormInfo& info,
    const T3Tensor3D& hidden_states,
    const std::vector<float>& weight) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 Llama RMSNorm hidden_states shape must be positive");
  }
  if (info.hidden_size <= 0 || hidden_states.channels != info.hidden_size) {
    throw Error("T3 Llama RMSNorm hidden size mismatch");
  }
  if (info.eps <= 0.0) {
    throw Error("T3 Llama RMSNorm eps must be positive");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 Llama RMSNorm hidden_states");
  require_vector_size(weight.size(), info.hidden_size, "T3 Llama RMSNorm weight");

  T3Tensor3D out;
  out.batch = hidden_states.batch;
  out.length = hidden_states.length;
  out.channels = hidden_states.channels;
  out.values.assign(hidden_states.values.size(), 0.0f);
  for (int64_t b = 0; b < out.batch; ++b) {
    for (int64_t t = 0; t < out.length; ++t) {
      double mean_square = 0.0;
      for (int64_t c = 0; c < out.channels; ++c) {
        const double value = static_cast<double>(
            hidden_states.values[t3_3d_offset(b, t, c, out.length, out.channels)]);
        mean_square += value * value;
      }
      mean_square /= static_cast<double>(out.channels);
      const double inv_rms = 1.0 / std::sqrt(mean_square + info.eps);
      for (int64_t c = 0; c < out.channels; ++c) {
        const size_t index = t3_3d_offset(b, t, c, out.length, out.channels);
        out.values[index] = static_cast<float>(
            static_cast<double>(hidden_states.values[index]) * inv_rms *
            static_cast<double>(weight[static_cast<size_t>(c)]));
      }
    }
  }
  return out;
}

T3LlamaAttentionInfo t3_llama_attention_info(int64_t hidden_size,
                                             int64_t num_attention_heads,
                                             int64_t num_key_value_heads,
                                             int64_t head_dim,
                                             bool attention_bias,
                                             double rope_theta) {
  if (hidden_size <= 0) {
    throw Error("T3 Llama attention hidden_size must be positive");
  }
  if (num_attention_heads <= 0 || num_key_value_heads <= 0) {
    throw Error("T3 Llama attention head counts must be positive");
  }
  if (head_dim <= 0 || head_dim % 2 != 0) {
    throw Error("T3 Llama attention head_dim must be positive and even");
  }
  if (hidden_size != num_attention_heads * head_dim) {
    throw Error("T3 Llama attention hidden_size must equal heads * head_dim");
  }
  if (num_attention_heads % num_key_value_heads != 0) {
    throw Error("T3 Llama attention heads must be divisible by key/value heads");
  }
  if (!(rope_theta > 0.0)) {
    throw Error("T3 Llama attention rope_theta must be positive");
  }

  T3LlamaAttentionInfo info;
  info.hidden_size = hidden_size;
  info.num_attention_heads = num_attention_heads;
  info.num_key_value_heads = num_key_value_heads;
  info.head_dim = head_dim;
  info.rope_theta = rope_theta;
  info.scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  info.attention_bias = attention_bias;
  info.causal = true;
  info.q_proj = t3_linear_layer_info(hidden_size, num_attention_heads * head_dim,
                                     attention_bias);
  info.k_proj = t3_linear_layer_info(hidden_size, num_key_value_heads * head_dim,
                                     attention_bias);
  info.v_proj = t3_linear_layer_info(hidden_size, num_key_value_heads * head_dim,
                                     attention_bias);
  info.o_proj = t3_linear_layer_info(num_attention_heads * head_dim, hidden_size,
                                     attention_bias);
  return info;
}

T3Tensor3D t3_llama_attention_forward(
    const T3LlamaAttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaAttentionWeights& weights,
    const std::vector<uint8_t>& attention_mask) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 Llama attention hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size ||
      info.hidden_size != info.num_attention_heads * info.head_dim) {
    throw Error("T3 Llama attention hidden size mismatch");
  }
  if (info.num_attention_heads <= 0 || info.num_key_value_heads <= 0 ||
      info.head_dim <= 0 || info.num_attention_heads % info.num_key_value_heads != 0) {
    throw Error("T3 Llama attention head configuration is invalid");
  }
  if (info.scale <= 0.0) {
    throw Error("T3 Llama attention scale must be positive");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 Llama attention hidden_states");

  const std::vector<float> q = linear_3d(hidden_states.values,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.q_proj,
                                         weights.q_proj_weight,
                                         weights.q_proj_bias,
                                         "T3 Llama attention q_proj");
  const std::vector<float> k = linear_3d(hidden_states.values,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.k_proj,
                                         weights.k_proj_weight,
                                         weights.k_proj_bias,
                                         "T3 Llama attention k_proj");
  const std::vector<float> v = linear_3d(hidden_states.values,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.v_proj,
                                         weights.v_proj_weight,
                                         weights.v_proj_bias,
                                         "T3 Llama attention v_proj");
  const std::vector<float> q_heads =
      apply_t3_llama_rope(split_t3_heads(q,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.num_attention_heads,
                                         info.head_dim,
                                         "T3 Llama attention q"),
                          hidden_states.batch,
                          info.num_attention_heads,
                          hidden_states.length,
                          info.head_dim,
                          info.rope_theta,
                          "T3 Llama attention q RoPE");
  const std::vector<float> k_heads =
      apply_t3_llama_rope(split_t3_heads(k,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.num_key_value_heads,
                                         info.head_dim,
                                         "T3 Llama attention k"),
                          hidden_states.batch,
                          info.num_key_value_heads,
                          hidden_states.length,
                          info.head_dim,
                          info.rope_theta,
                          "T3 Llama attention k RoPE");
  const std::vector<float> v_heads = split_t3_heads(v,
                                                    hidden_states.batch,
                                                    hidden_states.length,
                                                    info.num_key_value_heads,
                                                    info.head_dim,
                                                    "T3 Llama attention v");

  const int64_t batch = hidden_states.batch;
  const int64_t length = hidden_states.length;
  std::vector<float> context;
  const auto mask_allows = [&](int64_t b,
                               int64_t h,
                               int64_t q_pos,
                               int64_t k_pos) {
    return t3_attention_mask_allows(attention_mask,
                                    batch,
                                    info.num_attention_heads,
                                    length,
                                    b,
                                    h,
                                    q_pos,
                                    k_pos);
  };
  scaled_dot_product_attention_split_heads(q_heads,
                                           k_heads,
                                           v_heads,
                                           batch,
                                           info.num_attention_heads,
                                           info.num_key_value_heads,
                                           length,
                                           length,
                                           info.head_dim,
                                           info.scale,
                                           info.causal,
                                           0,
                                           mask_allows,
                                           context,
                                           "T3 Llama attention");

  const std::vector<float> combined = combine_t3_heads(context,
                                                       batch,
                                                       length,
                                                       info.num_attention_heads,
                                                       info.head_dim,
                                                       "T3 Llama attention context");
  T3Tensor3D out;
  out.batch = batch;
  out.length = length;
  out.channels = info.hidden_size;
  out.values = linear_3d(combined,
                         batch,
                         length,
                         info.o_proj,
                         weights.o_proj_weight,
                         weights.o_proj_bias,
                         "T3 Llama attention o_proj");
  return out;
}

T3LlamaAttentionForwardResult t3_llama_attention_forward_cached(
    const T3LlamaAttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaAttentionWeights& weights,
    const T3LlamaKvCache* past_key_value,
    const std::vector<uint8_t>& attention_mask,
    int64_t position_offset) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 Llama cached attention hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size ||
      info.hidden_size != info.num_attention_heads * info.head_dim) {
    throw Error("T3 Llama cached attention hidden size mismatch");
  }
  if (info.num_attention_heads <= 0 || info.num_key_value_heads <= 0 ||
      info.head_dim <= 0 || info.num_attention_heads % info.num_key_value_heads != 0) {
    throw Error("T3 Llama cached attention head configuration is invalid");
  }
  if (info.scale <= 0.0) {
    throw Error("T3 Llama cached attention scale must be positive");
  }

  int64_t past_length = 0;
  if (past_key_value != nullptr) {
    past_length = past_key_value->length;
    if (past_length < 0) {
      throw Error("T3 Llama cached attention past length must be non-negative");
    }
    if (past_length == 0 &&
        (!past_key_value->key.empty() || !past_key_value->value.empty())) {
      throw Error("T3 Llama cached attention empty past cache has tensor data");
    }
    if (past_length > 0) {
      if (past_key_value->batch != hidden_states.batch ||
          past_key_value->num_key_value_heads != info.num_key_value_heads ||
          past_key_value->head_dim != info.head_dim) {
        throw Error("T3 Llama cached attention past cache shape mismatch");
      }
      require_vector_size(past_key_value->key.size(),
                          past_key_value->batch *
                              past_key_value->num_key_value_heads *
                              past_key_value->length * past_key_value->head_dim,
                          "T3 Llama cached attention past key");
      require_vector_size(past_key_value->value.size(),
                          past_key_value->batch *
                              past_key_value->num_key_value_heads *
                              past_key_value->length * past_key_value->head_dim,
                          "T3 Llama cached attention past value");
    }
  }
  if (position_offset < 0) {
    position_offset = past_length;
  }
  if (position_offset < 0) {
    throw Error("T3 Llama cached attention position_offset must be non-negative");
  }

  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 Llama cached attention hidden_states");

  const std::vector<float> q = linear_3d(hidden_states.values,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.q_proj,
                                         weights.q_proj_weight,
                                         weights.q_proj_bias,
                                         "T3 Llama cached attention q_proj");
  const std::vector<float> k = linear_3d(hidden_states.values,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.k_proj,
                                         weights.k_proj_weight,
                                         weights.k_proj_bias,
                                         "T3 Llama cached attention k_proj");
  const std::vector<float> v = linear_3d(hidden_states.values,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.v_proj,
                                         weights.v_proj_weight,
                                         weights.v_proj_bias,
                                         "T3 Llama cached attention v_proj");
  const std::vector<float> q_heads =
      apply_t3_llama_rope(split_t3_heads(q,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.num_attention_heads,
                                         info.head_dim,
                                         "T3 Llama cached attention q"),
                          hidden_states.batch,
                          info.num_attention_heads,
                          hidden_states.length,
                          info.head_dim,
                          info.rope_theta,
                          "T3 Llama cached attention q RoPE",
                          position_offset);
  const std::vector<float> k_heads =
      apply_t3_llama_rope(split_t3_heads(k,
                                         hidden_states.batch,
                                         hidden_states.length,
                                         info.num_key_value_heads,
                                         info.head_dim,
                                         "T3 Llama cached attention k"),
                          hidden_states.batch,
                          info.num_key_value_heads,
                          hidden_states.length,
                          info.head_dim,
                          info.rope_theta,
                          "T3 Llama cached attention k RoPE",
                          position_offset);
  const std::vector<float> v_heads =
      split_t3_heads(v,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_key_value_heads,
                     info.head_dim,
                     "T3 Llama cached attention v");

  const int64_t batch = hidden_states.batch;
  const int64_t query_length = hidden_states.length;
  const int64_t total_length = past_length + query_length;
  T3LlamaKvCache present;
  present.batch = batch;
  present.num_key_value_heads = info.num_key_value_heads;
  present.length = total_length;
  present.head_dim = info.head_dim;
  const size_t total_cache_size = static_cast<size_t>(
      batch * info.num_key_value_heads * total_length * info.head_dim);
  present.key.resize(total_cache_size);
  present.value.resize(total_cache_size);

  // Optimized KV-cache update: use memcpy for contiguous head slices
  const size_t head_stride_past = static_cast<size_t>(past_length * info.head_dim);
  const size_t head_stride_total = static_cast<size_t>(total_length * info.head_dim);
  const size_t head_stride_query = static_cast<size_t>(query_length * info.head_dim);

  if (past_key_value != nullptr && past_length > 0) {
    // When time dimension is contiguous within each (batch, head) slice,
    // copy entire past time slices at once
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h = 0; h < info.num_key_value_heads; ++h) {
        const size_t src_base = static_cast<size_t>(
            (b * info.num_key_value_heads + h)) * head_stride_past;
        const size_t dst_base = static_cast<size_t>(
            (b * info.num_key_value_heads + h)) * head_stride_total;
        // Copy past_length * head_dim floats contiguously
        std::memcpy(present.key.data() + dst_base,
                    past_key_value->key.data() + src_base,
                    head_stride_past * sizeof(float));
        std::memcpy(present.value.data() + dst_base,
                    past_key_value->value.data() + src_base,
                    head_stride_past * sizeof(float));
      }
    }
  }
  // Append new K/V entries
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.num_key_value_heads; ++h) {
      const size_t src_base = static_cast<size_t>(
          (b * info.num_key_value_heads + h)) * head_stride_query;
      const size_t dst_base = static_cast<size_t>(
          (b * info.num_key_value_heads + h)) * head_stride_total +
          static_cast<size_t>(past_length * info.head_dim);
      std::memcpy(present.key.data() + dst_base,
                  k_heads.data() + src_base,
                  head_stride_query * sizeof(float));
      std::memcpy(present.value.data() + dst_base,
                  v_heads.data() + src_base,
                  head_stride_query * sizeof(float));
    }
  }

  std::vector<float> context;
  const auto mask_allows = [&](int64_t b,
                               int64_t h,
                               int64_t q_pos,
                               int64_t k_pos) {
    return t3_llama_cached_attention_mask_allows(attention_mask,
                                                 batch,
                                                 info.num_attention_heads,
                                                 query_length,
                                                 total_length,
                                                 b,
                                                 h,
                                                 q_pos,
                                                 k_pos);
  };
  scaled_dot_product_attention_split_heads(q_heads,
                                           present.key,
                                           present.value,
                                           batch,
                                           info.num_attention_heads,
                                           info.num_key_value_heads,
                                           query_length,
                                           total_length,
                                           info.head_dim,
                                           info.scale,
                                           info.causal,
                                           past_length,
                                           mask_allows,
                                           context,
                                           "T3 Llama cached attention");

  const std::vector<float> combined = combine_t3_heads(
      context,
      batch,
      query_length,
      info.num_attention_heads,
      info.head_dim,
      "T3 Llama cached attention context");
  T3LlamaAttentionForwardResult result;
  result.hidden_states.batch = batch;
  result.hidden_states.length = query_length;
  result.hidden_states.channels = info.hidden_size;
  result.hidden_states.values = linear_3d(combined,
                                          batch,
                                          query_length,
                                          info.o_proj,
                                          weights.o_proj_weight,
                                          weights.o_proj_bias,
                                          "T3 Llama cached attention o_proj");
  result.present = std::move(present);
  return result;
}

T3LlamaMlpInfo t3_llama_mlp_info(int64_t hidden_size,
                                 int64_t intermediate_size,
                                 bool mlp_bias,
                                 const std::string& hidden_act) {
  if (hidden_size <= 0) {
    throw Error("T3 Llama MLP hidden_size must be positive");
  }
  if (intermediate_size <= 0) {
    throw Error("T3 Llama MLP intermediate_size must be positive");
  }
  if (hidden_act != "silu" && hidden_act != "swish") {
    throw Error("T3 Llama MLP hidden_act must be silu");
  }

  T3LlamaMlpInfo info;
  info.hidden_size = hidden_size;
  info.intermediate_size = intermediate_size;
  info.mlp_bias = mlp_bias;
  info.hidden_act = hidden_act;
  info.gate_proj = t3_linear_layer_info(hidden_size, intermediate_size, mlp_bias);
  info.up_proj = t3_linear_layer_info(hidden_size, intermediate_size, mlp_bias);
  info.down_proj = t3_linear_layer_info(intermediate_size, hidden_size, mlp_bias);
  return info;
}

T3Tensor3D t3_llama_mlp_forward(const T3LlamaMlpInfo& info,
                                const T3Tensor3D& hidden_states,
                                const T3LlamaMlpWeights& weights) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 Llama MLP hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 Llama MLP hidden size mismatch");
  }
  if (info.hidden_act != "silu" && info.hidden_act != "swish") {
    throw Error("T3 Llama MLP hidden_act must be silu");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 Llama MLP hidden_states");

  const std::vector<float> gate = linear_3d(hidden_states.values,
                                            hidden_states.batch,
                                            hidden_states.length,
                                            info.gate_proj,
                                            weights.gate_proj_weight,
                                            weights.gate_proj_bias,
                                            "T3 Llama MLP gate_proj");
  const std::vector<float> up = linear_3d(hidden_states.values,
                                          hidden_states.batch,
                                          hidden_states.length,
                                          info.up_proj,
                                          weights.up_proj_weight,
                                          weights.up_proj_bias,
                                          "T3 Llama MLP up_proj");
  std::vector<float> gated(gate.size(), 0.0f);
  for (size_t i = 0; i < gated.size(); ++i) {
    gated[i] = static_cast<float>(t3_silu(static_cast<double>(gate[i])) *
                                  static_cast<double>(up[i]));
  }

  T3Tensor3D out;
  out.batch = hidden_states.batch;
  out.length = hidden_states.length;
  out.channels = info.hidden_size;
  out.values = linear_3d(gated,
                         hidden_states.batch,
                         hidden_states.length,
                         info.down_proj,
                         weights.down_proj_weight,
                         weights.down_proj_bias,
                         "T3 Llama MLP down_proj");
  return out;
}

T3LlamaDecoderLayerInfo t3_llama_decoder_layer_info(
    const TransformerConfig& config) {
  if (config.model_type != "llama") {
    throw Error("T3 Llama decoder layer requires a llama TransformerConfig");
  }
  if (config.hidden_size <= 0 || config.intermediate_size <= 0 ||
      config.num_attention_heads <= 0 || config.num_key_value_heads <= 0 ||
      config.head_dim <= 0) {
    throw Error("T3 Llama decoder layer config dimensions must be positive");
  }

  T3LlamaDecoderLayerInfo info;
  info.hidden_size = config.hidden_size;
  info.intermediate_size = config.intermediate_size;
  info.num_attention_heads = config.num_attention_heads;
  info.num_key_value_heads = config.num_key_value_heads;
  info.head_dim = config.head_dim;
  info.rms_norm_eps = 1e-5;
  info.rope_theta = 500000.0;
  info.input_layernorm = t3_llama_rms_norm_info(info.hidden_size, info.rms_norm_eps);
  info.self_attn = t3_llama_attention_info(info.hidden_size,
                                           info.num_attention_heads,
                                           info.num_key_value_heads,
                                           info.head_dim,
                                           false,
                                           info.rope_theta);
  info.post_attention_layernorm =
      t3_llama_rms_norm_info(info.hidden_size, info.rms_norm_eps);
  info.mlp = t3_llama_mlp_info(info.hidden_size, info.intermediate_size, false);
  return info;
}

T3LlamaDecoderLayerInfo t3_llama_decoder_layer_info(const T3Config& hp) {
  const auto& configs = LLAMA_CONFIGS();
  const auto it = configs.find(hp.llama_config_name);
  if (it == configs.end()) {
    throw Error("unknown T3 llama_config_name: " + hp.llama_config_name);
  }
  return t3_llama_decoder_layer_info(it->second);
}

T3Tensor3D t3_llama_decoder_layer_forward(
    const T3LlamaDecoderLayerInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaDecoderLayerWeights& weights,
    const std::vector<uint8_t>& attention_mask) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 Llama decoder layer hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 Llama decoder layer hidden size mismatch");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 Llama decoder layer hidden_states");

  const T3Tensor3D attn_input = t3_llama_rms_norm_forward(
      info.input_layernorm, hidden_states, weights.input_layernorm_weight);
  const T3Tensor3D attn_out =
      t3_llama_attention_forward(info.self_attn, attn_input, weights.self_attn,
                                 attention_mask);
  T3Tensor3D after_attention = hidden_states;
  for (size_t i = 0; i < after_attention.values.size(); ++i) {
    after_attention.values[i] += attn_out.values[i];
  }

  const T3Tensor3D mlp_input = t3_llama_rms_norm_forward(
      info.post_attention_layernorm,
      after_attention,
      weights.post_attention_layernorm_weight);
  const T3Tensor3D mlp_out =
      t3_llama_mlp_forward(info.mlp, mlp_input, weights.mlp);
  T3Tensor3D out = after_attention;
  for (size_t i = 0; i < out.values.size(); ++i) {
    out.values[i] += mlp_out.values[i];
  }
  return out;
}

T3LlamaDecoderLayerForwardResult t3_llama_decoder_layer_forward_cached(
    const T3LlamaDecoderLayerInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaDecoderLayerWeights& weights,
    const T3LlamaKvCache* past_key_value,
    const std::vector<uint8_t>& attention_mask,
    int64_t position_offset) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 Llama cached decoder layer hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 Llama cached decoder layer hidden size mismatch");
  }
  require_vector_size(hidden_states.values.size(),
                      hidden_states.batch * hidden_states.length *
                          hidden_states.channels,
                      "T3 Llama cached decoder layer hidden_states");

  const T3Tensor3D attn_input = t3_llama_rms_norm_forward(
      info.input_layernorm, hidden_states, weights.input_layernorm_weight);
  const T3LlamaAttentionForwardResult attn =
      t3_llama_attention_forward_cached(info.self_attn,
                                        attn_input,
                                        weights.self_attn,
                                        past_key_value,
                                        attention_mask,
                                        position_offset);
  T3Tensor3D after_attention = hidden_states;
  for (size_t i = 0; i < after_attention.values.size(); ++i) {
    after_attention.values[i] += attn.hidden_states.values[i];
  }

  const T3Tensor3D mlp_input = t3_llama_rms_norm_forward(
      info.post_attention_layernorm,
      after_attention,
      weights.post_attention_layernorm_weight);
  const T3Tensor3D mlp_out =
      t3_llama_mlp_forward(info.mlp, mlp_input, weights.mlp);
  T3LlamaDecoderLayerForwardResult result;
  result.hidden_states = after_attention;
  for (size_t i = 0; i < result.hidden_states.values.size(); ++i) {
    result.hidden_states.values[i] += mlp_out.values[i];
  }
  result.present = attn.present;
  return result;
}

T3LlamaDecoderLayerWeights t3_llama_decoder_layer_weights_from_state_dict(
    const T3LlamaDecoderLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.hidden_size <= 0 || info.intermediate_size <= 0 ||
      info.num_attention_heads <= 0 || info.num_key_value_heads <= 0 ||
      info.head_dim <= 0) {
    throw Error("T3 Llama decoder layer state_dict info is invalid");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };
  const auto maybe_bias = [&](const T3LinearLayerInfo& layer,
                              const std::string& name,
                              const std::string& label) {
    if (layer.bias) {
      return copy_required_t3_tensor(tensors, key(name), {layer.out_features}, label);
    }
    if (find_t3_named_tensor(tensors, key(name)) != nullptr) {
      throw Error(label + " state_dict unexpected bias tensor: " + key(name));
    }
    return std::vector<float>{};
  };

  T3LlamaDecoderLayerWeights weights;
  weights.input_layernorm_weight = copy_required_t3_tensor(
      tensors,
      key("input_layernorm.weight"),
      {info.hidden_size},
      "T3 Llama decoder layer input_layernorm");
  weights.self_attn.q_proj_weight = copy_required_t3_tensor(
      tensors,
      key("self_attn.q_proj.weight"),
      {info.self_attn.q_proj.out_features, info.self_attn.q_proj.in_features},
      "T3 Llama decoder layer q_proj");
  weights.self_attn.q_proj_bias =
      maybe_bias(info.self_attn.q_proj, "self_attn.q_proj.bias",
                 "T3 Llama decoder layer q_proj");
  weights.self_attn.k_proj_weight = copy_required_t3_tensor(
      tensors,
      key("self_attn.k_proj.weight"),
      {info.self_attn.k_proj.out_features, info.self_attn.k_proj.in_features},
      "T3 Llama decoder layer k_proj");
  weights.self_attn.k_proj_bias =
      maybe_bias(info.self_attn.k_proj, "self_attn.k_proj.bias",
                 "T3 Llama decoder layer k_proj");
  weights.self_attn.v_proj_weight = copy_required_t3_tensor(
      tensors,
      key("self_attn.v_proj.weight"),
      {info.self_attn.v_proj.out_features, info.self_attn.v_proj.in_features},
      "T3 Llama decoder layer v_proj");
  weights.self_attn.v_proj_bias =
      maybe_bias(info.self_attn.v_proj, "self_attn.v_proj.bias",
                 "T3 Llama decoder layer v_proj");
  weights.self_attn.o_proj_weight = copy_required_t3_tensor(
      tensors,
      key("self_attn.o_proj.weight"),
      {info.self_attn.o_proj.out_features, info.self_attn.o_proj.in_features},
      "T3 Llama decoder layer o_proj");
  weights.self_attn.o_proj_bias =
      maybe_bias(info.self_attn.o_proj, "self_attn.o_proj.bias",
                 "T3 Llama decoder layer o_proj");
  weights.post_attention_layernorm_weight = copy_required_t3_tensor(
      tensors,
      key("post_attention_layernorm.weight"),
      {info.hidden_size},
      "T3 Llama decoder layer post_attention_layernorm");
  weights.mlp.gate_proj_weight = copy_required_t3_tensor(
      tensors,
      key("mlp.gate_proj.weight"),
      {info.mlp.gate_proj.out_features, info.mlp.gate_proj.in_features},
      "T3 Llama decoder layer gate_proj");
  weights.mlp.gate_proj_bias =
      maybe_bias(info.mlp.gate_proj, "mlp.gate_proj.bias",
                 "T3 Llama decoder layer gate_proj");
  weights.mlp.up_proj_weight = copy_required_t3_tensor(
      tensors,
      key("mlp.up_proj.weight"),
      {info.mlp.up_proj.out_features, info.mlp.up_proj.in_features},
      "T3 Llama decoder layer up_proj");
  weights.mlp.up_proj_bias =
      maybe_bias(info.mlp.up_proj, "mlp.up_proj.bias",
                 "T3 Llama decoder layer up_proj");
  weights.mlp.down_proj_weight = copy_required_t3_tensor(
      tensors,
      key("mlp.down_proj.weight"),
      {info.mlp.down_proj.out_features, info.mlp.down_proj.in_features},
      "T3 Llama decoder layer down_proj");
  weights.mlp.down_proj_bias =
      maybe_bias(info.mlp.down_proj, "mlp.down_proj.bias",
                 "T3 Llama decoder layer down_proj");
  return weights;
}

T3LlamaModelInfo t3_llama_model_info(const TransformerConfig& config) {
  if (config.model_type != "llama") {
    throw Error("T3 Llama model requires a llama TransformerConfig");
  }
  if (config.hidden_size <= 0 || config.num_hidden_layers <= 0) {
    throw Error("T3 Llama model config dimensions must be positive");
  }

  T3LlamaModelInfo info;
  info.hidden_size = config.hidden_size;
  info.num_hidden_layers = config.num_hidden_layers;
  info.final_norm = t3_llama_rms_norm_info(config.hidden_size, 1e-5);
  const T3LlamaDecoderLayerInfo layer_info =
      t3_llama_decoder_layer_info(config);
  info.layers.assign(static_cast<size_t>(config.num_hidden_layers), layer_info);
  return info;
}

T3LlamaModelInfo t3_llama_model_info(const T3Config& hp) {
  const auto& configs = LLAMA_CONFIGS();
  const auto it = configs.find(hp.llama_config_name);
  if (it == configs.end()) {
    throw Error("unknown T3 llama_config_name: " + hp.llama_config_name);
  }
  return t3_llama_model_info(it->second);
}

T3LlamaModelForwardResult t3_llama_model_forward(
    const T3LlamaModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3LlamaModelWeights& weights,
    const std::vector<uint8_t>& attention_mask,
    bool output_hidden_states) {
  if (inputs_embeds.batch <= 0 || inputs_embeds.length <= 0 ||
      inputs_embeds.channels <= 0) {
    throw Error("T3 Llama model inputs_embeds shape must be positive");
  }
  if (info.hidden_size <= 0 || inputs_embeds.channels != info.hidden_size) {
    throw Error("T3 Llama model hidden size mismatch");
  }
  if (info.layers.empty() ||
      info.num_hidden_layers != static_cast<int64_t>(info.layers.size())) {
    throw Error("T3 Llama model layer metadata is invalid");
  }
  if (weights.layers.size() != info.layers.size()) {
    throw Error("T3 Llama model layer weight count mismatch");
  }
  require_vector_size(inputs_embeds.values.size(),
                      inputs_embeds.batch * inputs_embeds.length *
                          inputs_embeds.channels,
                      "T3 Llama model inputs_embeds");

  T3Tensor3D hidden = inputs_embeds;
  T3LlamaModelForwardResult result;
  if (output_hidden_states) {
    result.hidden_states.reserve(info.layers.size() + 1);
  }
  for (size_t layer_index = 0; layer_index < info.layers.size(); ++layer_index) {
    if (output_hidden_states) {
      result.hidden_states.push_back(hidden);
    }
    hidden = t3_llama_decoder_layer_forward(info.layers[layer_index],
                                            hidden,
                                            weights.layers[layer_index],
                                            attention_mask);
  }
  result.last_hidden_state =
      t3_llama_rms_norm_forward(info.final_norm, hidden, weights.final_norm_weight);
  if (output_hidden_states) {
    result.hidden_states.push_back(result.last_hidden_state);
  }
  return result;
}

T3LlamaModelCachedForwardResult t3_llama_model_forward_cached(
    const T3LlamaModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3LlamaModelWeights& weights,
    const T3LlamaModelCache* past_key_values,
    const std::vector<uint8_t>& attention_mask,
    bool output_hidden_states,
    int64_t position_offset) {
  if (inputs_embeds.batch <= 0 || inputs_embeds.length <= 0 ||
      inputs_embeds.channels <= 0) {
    throw Error("T3 Llama cached model inputs_embeds shape must be positive");
  }
  if (info.hidden_size <= 0 || inputs_embeds.channels != info.hidden_size) {
    throw Error("T3 Llama cached model hidden size mismatch");
  }
  if (info.layers.empty() ||
      info.num_hidden_layers != static_cast<int64_t>(info.layers.size())) {
    throw Error("T3 Llama cached model layer metadata is invalid");
  }
  if (weights.layers.size() != info.layers.size()) {
    throw Error("T3 Llama cached model layer weight count mismatch");
  }
  int64_t inferred_offset = 0;
  if (past_key_values != nullptr) {
    if (past_key_values->layers.size() != info.layers.size()) {
      throw Error("T3 Llama cached model past cache layer count mismatch");
    }
    if (!past_key_values->layers.empty()) {
      inferred_offset = past_key_values->layers.front().length;
      for (const T3LlamaKvCache& cache : past_key_values->layers) {
        if (cache.length != inferred_offset) {
          throw Error("T3 Llama cached model past cache lengths must match");
        }
      }
    }
  }
  if (position_offset < 0) {
    position_offset = inferred_offset;
  }
  if (position_offset < 0) {
    throw Error("T3 Llama cached model position_offset must be non-negative");
  }
  require_vector_size(inputs_embeds.values.size(),
                      inputs_embeds.batch * inputs_embeds.length *
                          inputs_embeds.channels,
                      "T3 Llama cached model inputs_embeds");

  T3Tensor3D hidden = inputs_embeds;
  T3LlamaModelCachedForwardResult result;
  result.past_key_values.layers.reserve(info.layers.size());
  if (output_hidden_states) {
    result.hidden_states.reserve(info.layers.size() + 1);
  }
  for (size_t layer_index = 0; layer_index < info.layers.size(); ++layer_index) {
    if (output_hidden_states) {
      result.hidden_states.push_back(hidden);
    }
    const T3LlamaKvCache* past =
        past_key_values == nullptr ? nullptr : &past_key_values->layers[layer_index];
    const T3LlamaDecoderLayerForwardResult layer =
        t3_llama_decoder_layer_forward_cached(info.layers[layer_index],
                                              hidden,
                                              weights.layers[layer_index],
                                              past,
                                              attention_mask,
                                              position_offset);
    hidden = layer.hidden_states;
    result.past_key_values.layers.push_back(layer.present);
  }
  result.last_hidden_state =
      t3_llama_rms_norm_forward(info.final_norm, hidden, weights.final_norm_weight);
  if (output_hidden_states) {
    result.hidden_states.push_back(result.last_hidden_state);
  }
  return result;
}

T3LlamaGenerateStepResult t3_llama_generate_step(
    const T3LlamaModelInfo& model_info,
    const T3Tensor3D& inputs_embeds,
    const T3LlamaModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const T3LlamaModelCache* past_key_values,
    const std::vector<uint8_t>& attention_mask,
    double cfg_weight,
    int64_t position_offset) {
  const T3LlamaModelCachedForwardResult model =
      t3_llama_model_forward_cached(model_info,
                                    inputs_embeds,
                                    model_weights,
                                    past_key_values,
                                    attention_mask,
                                    false,
                                    position_offset);
  T3LlamaGenerateStepResult result;
  result.last_hidden_state = model.last_hidden_state;
  result.past_key_values = model.past_key_values;
  result.speech_logits = t3_project_speech_logits_from_hidden(
      postprocess_info,
      result.last_hidden_state,
      postprocess_weights,
      "T3 Llama generate step");
  result.logits = t3_last_logits_row(result.speech_logits, cfg_weight);
  return result;
}

T3LlamaGenerateResult t3_llama_generate_from_embeds(
    const T3LlamaModelInfo& model_info,
    const T3Tensor3D& prompt_embeds,
    const T3LlamaModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const std::vector<int64_t>& prompt_ids,
    const GenerationOptions& options,
    const T3NextEmbeddingCallback& next_embedding,
    const T3Config& hp,
    const std::vector<uint8_t>& attention_mask) {
  if (prompt_ids.empty()) {
    throw Error("T3 Llama generate prompt_ids must not be empty");
  }
  const T3LlamaGenerateStepResult initial =
      t3_llama_generate_step(model_info,
                             prompt_embeds,
                             model_weights,
                             postprocess_info,
                             postprocess_weights,
                             nullptr,
                             attention_mask,
                             options.cfg_weight,
                             -1);
  T3LlamaModelCache cache = initial.past_key_values;
  auto next_logits = [&](int64_t token, const std::vector<int64_t>& all_ids) {
    if (!next_embedding) {
      throw Error("T3 Llama generate requires a next embedding callback");
    }
    const T3Tensor3D next_embeds = next_embedding(token, all_ids);
    const T3LlamaGenerateStepResult step =
        t3_llama_generate_step(model_info,
                               next_embeds,
                               model_weights,
                               postprocess_info,
                               postprocess_weights,
                               &cache,
                               attention_mask,
                               options.cfg_weight,
                               -1);
    cache = step.past_key_values;
    return step.logits;
  };

  T3LlamaGenerateResult result;
  result.generation = t3_autoregressive_generate(
      prompt_ids, initial.logits, options, next_logits, hp);
  result.past_key_values = std::move(cache);
  return result;
}

T3LlamaGenerateResult t3_llama_generate_from_ids(
    const T3LlamaModelInfo& model_info,
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3InputEmbeddingInfo& embedding_info,
    const T3InputEmbeddingWeights& embedding_weights,
    const T3LlamaModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const GenerationOptions& options,
    const T3Config& hp,
    const std::vector<uint8_t>& attention_mask) {
  if (batch <= 0) {
    throw Error("T3 Llama generate from ids batch must be positive");
  }
  if (initial_speech_tokens.empty()) {
    throw Error("T3 Llama generate from ids initial_speech_tokens must not be empty");
  }
  if (initial_speech_tokens.size() % static_cast<size_t>(batch) != 0) {
    throw Error("T3 Llama generate from ids speech token count must be divisible by batch");
  }
  const int64_t speech_length =
      static_cast<int64_t>(initial_speech_tokens.size() / static_cast<size_t>(batch));
  std::vector<int64_t> prompt_ids(
      initial_speech_tokens.begin(),
      initial_speech_tokens.begin() + speech_length);
  T3InputEmbedsResult prompt =
      t3_prepare_input_embeds_from_ids(cond_emb,
                                       text_tokens,
                                       initial_speech_tokens,
                                       batch,
                                       embedding_info,
                                       embedding_weights,
                                       options.cfg_weight,
                                       false);
  // Upstream T3.inference concatenates a second start-of-speech token (the BOS)
  // to the prompt embeddings after prepare_input_embeds, at learned speech
  // position 0 (t3.py:303-313). The first generated token is predicted from
  // that BOS position. prompt_ids keeps only the initial speech token so the
  // autoregressive history used for repetition penalty matches upstream. The
  // start-of-speech token is always embeddable for real Llama checkpoints
  // (6561 < speech_tokens_dict_size); degenerate synthetic configs skip this.
  if (hp.start_speech_token >= 0 &&
      hp.start_speech_token < embedding_info.speech_vocab_size) {
    const std::vector<int64_t> bos_tokens(static_cast<size_t>(batch),
                                          hp.start_speech_token);
    const std::vector<int64_t> bos_positions(static_cast<size_t>(batch),
                                             int64_t{0});
    const T3Tensor3D bos_embed =
        t3_speech_tokens_to_embeds(embedding_info,
                                   bos_tokens,
                                   batch,
                                   embedding_weights,
                                   bos_positions);
    const T3Tensor3D& base = prompt.embeddings;
    if (bos_embed.batch != base.batch ||
        bos_embed.channels != base.channels ||
        bos_embed.length <= 0) {
      throw Error("T3 Llama BOS embedding shape mismatch");
    }
    T3Tensor3D with_bos;
    with_bos.batch = base.batch;
    with_bos.length = base.length + bos_embed.length;
    with_bos.channels = base.channels;
    with_bos.values.assign(
        static_cast<size_t>(with_bos.batch * with_bos.length * with_bos.channels),
        0.0f);
    for (int64_t b = 0; b < base.batch; ++b) {
      for (int64_t t = 0; t < base.length; ++t) {
        for (int64_t c = 0; c < base.channels; ++c) {
          with_bos.values[static_cast<size_t>(
              ((b * with_bos.length) + t) * with_bos.channels + c)] =
              base.values[static_cast<size_t>(
                  ((b * base.length) + t) * base.channels + c)];
        }
      }
      for (int64_t e = 0; e < bos_embed.length; ++e) {
        for (int64_t c = 0; c < base.channels; ++c) {
          with_bos.values[static_cast<size_t>(
              ((b * with_bos.length) + base.length + e) * with_bos.channels + c)] =
              bos_embed.values[static_cast<size_t>(
                  ((b * bos_embed.length) + e) * bos_embed.channels + c)];
        }
      }
    }
    prompt.embeddings = std::move(with_bos);
  }
  auto next_embedding =
      [&](int64_t token, const std::vector<int64_t>& all_ids) {
        const int64_t position = t3_next_speech_position_id(all_ids, hp);
        std::vector<int64_t> token_ids(static_cast<size_t>(batch), token);
        std::vector<int64_t> position_ids(static_cast<size_t>(batch), position);
        return t3_speech_tokens_to_embeds(embedding_info,
                                          token_ids,
                                          batch,
                                          embedding_weights,
                                          position_ids);
      };
  return t3_llama_generate_from_embeds(model_info,
                                       prompt.embeddings,
                                       model_weights,
                                       postprocess_info,
                                       postprocess_weights,
                                       prompt_ids,
                                       options,
                                       next_embedding,
                                       hp,
                                       attention_mask);
}

T3LlamaModelWeights t3_llama_model_weights_from_state_dict(
    const T3LlamaModelInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.hidden_size <= 0 || info.layers.empty()) {
    throw Error("T3 Llama model state_dict info is invalid");
  }

  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };

  T3LlamaModelWeights weights;
  weights.layers.reserve(info.layers.size());
  for (size_t layer_index = 0; layer_index < info.layers.size(); ++layer_index) {
    weights.layers.push_back(t3_llama_decoder_layer_weights_from_state_dict(
        info.layers[layer_index],
        tensors,
        key("layers." + std::to_string(layer_index))));
  }
  weights.final_norm_weight =
      copy_required_t3_tensor(tensors,
                              key("norm.weight"),
                              {info.hidden_size},
                              "T3 Llama model final norm");
  return weights;
}

T3LlamaRuntimeInfo t3_llama_runtime_info(const T3Config& hp) {
  T3LlamaRuntimeInfo info;
  info.input_embedding = t3_input_embedding_info(hp);
  info.cond_enc = t3_cond_enc_info(hp);
  info.model = t3_llama_model_info(hp);
  info.postprocess = t3_forward_postprocess_info(hp, false);
  return info;
}

T3LlamaRuntimeWeights t3_llama_runtime_weights_from_state_dict(
    const T3LlamaRuntimeInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& input_embedding_prefix,
    const std::string& cond_enc_prefix,
    const std::string& model_prefix,
    const std::string& postprocess_prefix) {
  T3LlamaRuntimeWeights weights;
  weights.input_embedding =
      t3_input_embedding_weights_from_state_dict(info.input_embedding,
                                                 tensors,
                                                 input_embedding_prefix);
  weights.cond_enc =
      t3_cond_enc_weights_from_state_dict(info.cond_enc, tensors, cond_enc_prefix);
  weights.model =
      t3_llama_model_weights_from_state_dict(info.model, tensors, model_prefix);
  weights.postprocess =
      t3_forward_postprocess_weights_from_state_dict(info.postprocess,
                                                     tensors,
                                                     postprocess_prefix);
  return weights;
}

T3LlamaRuntimeWeights t3_llama_runtime_weights_from_checkpoint(
    const T3LlamaRuntimeInfo& info,
    const std::string& path,
    const std::string& input_embedding_prefix,
    const std::string& cond_enc_prefix,
    const std::string& model_prefix,
    const std::string& postprocess_prefix) {
  return t3_llama_runtime_weights_from_state_dict(
      info,
      load_checkpoint_as_named_float_tensors(path),
      input_embedding_prefix,
      cond_enc_prefix,
      model_prefix,
      postprocess_prefix);
}

T3LlamaGenerateResult t3_llama_generate_from_ids(
    const T3LlamaRuntimeInfo& info,
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3LlamaRuntimeWeights& weights,
    const GenerationOptions& options,
    const T3Config& hp,
    const std::vector<uint8_t>& attention_mask) {
  return t3_llama_generate_from_ids(info.model,
                                    cond_emb,
                                    text_tokens,
                                    initial_speech_tokens,
                                    batch,
                                    info.input_embedding,
                                    weights.input_embedding,
                                    weights.model,
                                    info.postprocess,
                                    weights.postprocess,
                                    options,
                                    hp,
                                    attention_mask);
}

T3LlamaGenerateResult t3_llama_generate_from_conditioning(
    const T3LlamaRuntimeInfo& info,
    const std::vector<float>& speaker_emb,
    const std::vector<int64_t>& cond_prompt_speech_tokens,
    int64_t prompt_token_count,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3LlamaRuntimeWeights& weights,
    const GenerationOptions& options,
    const T3Config& hp,
    const std::vector<float>& emotion_adv,
    const std::vector<uint8_t>& attention_mask) {
  const T3Tensor3D cond_emb =
      t3_runtime_conditioning_from_tokens(info.cond_enc,
                                          speaker_emb,
                                          cond_prompt_speech_tokens,
                                          prompt_token_count,
                                          batch,
                                          info.input_embedding,
                                          weights.input_embedding,
                                          weights.cond_enc,
                                          emotion_adv);
  return t3_llama_generate_from_ids(info,
                                    cond_emb,
                                    text_tokens,
                                    initial_speech_tokens,
                                    batch,
                                    weights,
                                    options,
                                    hp,
                                    attention_mask);
}

T3Gpt2LayerNormInfo t3_gpt2_layer_norm_info(int64_t hidden_size, double eps) {
  if (hidden_size <= 0) {
    throw Error("T3 GPT-2 LayerNorm hidden_size must be positive");
  }
  if (eps <= 0.0) {
    throw Error("T3 GPT-2 LayerNorm eps must be positive");
  }

  T3Gpt2LayerNormInfo info;
  info.hidden_size = hidden_size;
  info.eps = eps;
  info.weight_shape = {hidden_size};
  info.bias_shape = {hidden_size};
  return info;
}

T3Tensor3D t3_gpt2_layer_norm_forward(
    const T3Gpt2LayerNormInfo& info,
    const T3Tensor3D& hidden_states,
    const std::vector<float>& weight,
    const std::vector<float>& bias) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 LayerNorm hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 GPT-2 LayerNorm hidden size mismatch");
  }
  T3Tensor3D out;
  out.batch = hidden_states.batch;
  out.length = hidden_states.length;
  out.channels = hidden_states.channels;
  out.values = layer_norm_3d(hidden_states.values,
                             hidden_states.batch,
                             hidden_states.length,
                             hidden_states.channels,
                             weight,
                             bias,
                             info.eps,
                             "T3 GPT-2 LayerNorm");
  return out;
}

T3Gpt2Conv1DInfo t3_gpt2_conv1d_info(int64_t in_features,
                                      int64_t out_features,
                                      bool bias) {
  if (in_features <= 0 || out_features <= 0) {
    throw Error("T3 GPT-2 Conv1D dimensions must be positive");
  }
  T3Gpt2Conv1DInfo info;
  info.in_features = in_features;
  info.out_features = out_features;
  info.bias = bias;
  return info;
}

T3Tensor3D t3_gpt2_conv1d_forward(const T3Gpt2Conv1DInfo& info,
                                  const T3Tensor3D& hidden_states,
                                  const T3Gpt2Conv1DWeights& weights) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 Conv1D hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.in_features) {
    throw Error("T3 GPT-2 Conv1D input size mismatch");
  }
  T3Tensor3D out;
  out.batch = hidden_states.batch;
  out.length = hidden_states.length;
  out.channels = info.out_features;
  out.values = gpt2_conv1d_3d(hidden_states.values,
                              hidden_states.batch,
                              hidden_states.length,
                              info,
                              weights,
                              "T3 GPT-2 Conv1D");
  return out;
}

T3Gpt2AttentionInfo t3_gpt2_attention_info(int64_t hidden_size,
                                           int64_t num_heads) {
  if (hidden_size <= 0 || num_heads <= 0) {
    throw Error("T3 GPT-2 attention dimensions must be positive");
  }
  if (hidden_size % num_heads != 0) {
    throw Error("T3 GPT-2 attention hidden_size must be divisible by num_heads");
  }

  T3Gpt2AttentionInfo info;
  info.hidden_size = hidden_size;
  info.num_heads = num_heads;
  info.head_dim = hidden_size / num_heads;
  info.scale = 1.0 / std::sqrt(static_cast<double>(info.head_dim));
  info.causal = true;
  info.c_attn = t3_gpt2_conv1d_info(hidden_size, hidden_size * 3);
  info.c_proj = t3_gpt2_conv1d_info(hidden_size, hidden_size);
  return info;
}

T3Tensor3D t3_gpt2_attention_forward(
    const T3Gpt2AttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2AttentionWeights& weights,
    const std::vector<uint8_t>& attention_mask) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 attention hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size ||
      info.hidden_size != info.num_heads * info.head_dim) {
    throw Error("T3 GPT-2 attention hidden size mismatch");
  }
  if (info.scale <= 0.0) {
    throw Error("T3 GPT-2 attention scale must be positive");
  }

  const T3Tensor3D qkv =
      t3_gpt2_conv1d_forward(info.c_attn, hidden_states, weights.c_attn);
  std::vector<float> q(static_cast<size_t>(hidden_states.batch *
                                           hidden_states.length *
                                           info.hidden_size),
                       0.0f);
  std::vector<float> k = q;
  std::vector<float> v = q;
  for (int64_t b = 0; b < hidden_states.batch; ++b) {
    for (int64_t t = 0; t < hidden_states.length; ++t) {
      for (int64_t c = 0; c < info.hidden_size; ++c) {
        q[t3_3d_offset(b, t, c, hidden_states.length, info.hidden_size)] =
            qkv.values[t3_3d_offset(b, t, c, hidden_states.length,
                                    info.hidden_size * 3)];
        k[t3_3d_offset(b, t, c, hidden_states.length, info.hidden_size)] =
            qkv.values[t3_3d_offset(b, t, info.hidden_size + c,
                                    hidden_states.length, info.hidden_size * 3)];
        v[t3_3d_offset(b, t, c, hidden_states.length, info.hidden_size)] =
            qkv.values[t3_3d_offset(b, t, 2 * info.hidden_size + c,
                                    hidden_states.length, info.hidden_size * 3)];
      }
    }
  }

  const std::vector<float> q_heads =
      split_t3_heads(q,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_heads,
                     info.head_dim,
                     "T3 GPT-2 attention q");
  const std::vector<float> k_heads =
      split_t3_heads(k,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_heads,
                     info.head_dim,
                     "T3 GPT-2 attention k");
  const std::vector<float> v_heads =
      split_t3_heads(v,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_heads,
                     info.head_dim,
                     "T3 GPT-2 attention v");

  const int64_t batch = hidden_states.batch;
  const int64_t length = hidden_states.length;
  std::vector<float> context;
  const auto mask_allows = [&](int64_t b,
                               int64_t h,
                               int64_t q_pos,
                               int64_t k_pos) {
    return t3_gpt2_attention_mask_allows(attention_mask,
                                         batch,
                                         info.num_heads,
                                         length,
                                         b,
                                         h,
                                         q_pos,
                                         k_pos);
  };
  scaled_dot_product_attention_split_heads(q_heads,
                                           k_heads,
                                           v_heads,
                                           batch,
                                           info.num_heads,
                                           info.num_heads,
                                           length,
                                           length,
                                           info.head_dim,
                                           info.scale,
                                           info.causal,
                                           0,
                                           mask_allows,
                                           context,
                                           "T3 GPT-2 attention");

  T3Tensor3D combined;
  combined.batch = batch;
  combined.length = length;
  combined.channels = info.hidden_size;
  combined.values = combine_t3_heads(context,
                                     batch,
                                     length,
                                     info.num_heads,
                                     info.head_dim,
                                     "T3 GPT-2 attention context");
  return t3_gpt2_conv1d_forward(info.c_proj, combined, weights.c_proj);
}

T3Gpt2AttentionForwardResult t3_gpt2_attention_forward_cached(
    const T3Gpt2AttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2AttentionWeights& weights,
    const T3Gpt2KvCache* past_key_value,
    const std::vector<uint8_t>& attention_mask) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 cached attention hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size ||
      info.hidden_size != info.num_heads * info.head_dim) {
    throw Error("T3 GPT-2 cached attention hidden size mismatch");
  }
  if (info.scale <= 0.0) {
    throw Error("T3 GPT-2 cached attention scale must be positive");
  }

  int64_t past_length = 0;
  if (past_key_value != nullptr) {
    past_length = past_key_value->length;
    if (past_length < 0) {
      throw Error("T3 GPT-2 cached attention past length must be non-negative");
    }
    if (past_length == 0 &&
        (!past_key_value->key.empty() || !past_key_value->value.empty())) {
      throw Error("T3 GPT-2 cached attention empty past cache has tensor data");
    }
    if (past_length > 0) {
      if (past_key_value->batch != hidden_states.batch ||
          past_key_value->num_heads != info.num_heads ||
          past_key_value->head_dim != info.head_dim) {
        throw Error("T3 GPT-2 cached attention past cache shape mismatch");
      }
      require_vector_size(past_key_value->key.size(),
                          past_key_value->batch * past_key_value->num_heads *
                              past_key_value->length * past_key_value->head_dim,
                          "T3 GPT-2 cached attention past key");
      require_vector_size(past_key_value->value.size(),
                          past_key_value->batch * past_key_value->num_heads *
                              past_key_value->length * past_key_value->head_dim,
                          "T3 GPT-2 cached attention past value");
    }
  }

  const T3Tensor3D qkv =
      t3_gpt2_conv1d_forward(info.c_attn, hidden_states, weights.c_attn);
  std::vector<float> q(static_cast<size_t>(hidden_states.batch *
                                           hidden_states.length *
                                           info.hidden_size),
                       0.0f);
  std::vector<float> k = q;
  std::vector<float> v = q;
  for (int64_t b = 0; b < hidden_states.batch; ++b) {
    for (int64_t t = 0; t < hidden_states.length; ++t) {
      for (int64_t c = 0; c < info.hidden_size; ++c) {
        q[t3_3d_offset(b, t, c, hidden_states.length, info.hidden_size)] =
            qkv.values[t3_3d_offset(b, t, c, hidden_states.length,
                                    info.hidden_size * 3)];
        k[t3_3d_offset(b, t, c, hidden_states.length, info.hidden_size)] =
            qkv.values[t3_3d_offset(b, t, info.hidden_size + c,
                                    hidden_states.length, info.hidden_size * 3)];
        v[t3_3d_offset(b, t, c, hidden_states.length, info.hidden_size)] =
            qkv.values[t3_3d_offset(b, t, 2 * info.hidden_size + c,
                                    hidden_states.length, info.hidden_size * 3)];
      }
    }
  }

  const std::vector<float> q_heads =
      split_t3_heads(q,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_heads,
                     info.head_dim,
                     "T3 GPT-2 cached attention q");
  const std::vector<float> k_heads =
      split_t3_heads(k,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_heads,
                     info.head_dim,
                     "T3 GPT-2 cached attention k");
  const std::vector<float> v_heads =
      split_t3_heads(v,
                     hidden_states.batch,
                     hidden_states.length,
                     info.num_heads,
                     info.head_dim,
                     "T3 GPT-2 cached attention v");

  const int64_t batch = hidden_states.batch;
  const int64_t query_length = hidden_states.length;
  const int64_t total_length = past_length + query_length;
  T3Gpt2KvCache present;
  present.batch = batch;
  present.num_heads = info.num_heads;
  present.length = total_length;
  present.head_dim = info.head_dim;
  const size_t total_cache_size = static_cast<size_t>(
      batch * info.num_heads * total_length * info.head_dim);
  present.key.resize(total_cache_size);
  present.value.resize(total_cache_size);

  // Optimized KV-cache update: use memcpy for contiguous head slices
  const size_t head_stride_past = static_cast<size_t>(past_length * info.head_dim);
  const size_t head_stride_total = static_cast<size_t>(total_length * info.head_dim);
  const size_t head_stride_query = static_cast<size_t>(query_length * info.head_dim);

  if (past_key_value != nullptr && past_length > 0) {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h = 0; h < info.num_heads; ++h) {
        const size_t src_base = static_cast<size_t>(
            (b * info.num_heads + h)) * head_stride_past;
        const size_t dst_base = static_cast<size_t>(
            (b * info.num_heads + h)) * head_stride_total;
        std::memcpy(present.key.data() + dst_base,
                    past_key_value->key.data() + src_base,
                    head_stride_past * sizeof(float));
        std::memcpy(present.value.data() + dst_base,
                    past_key_value->value.data() + src_base,
                    head_stride_past * sizeof(float));
      }
    }
  }
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.num_heads; ++h) {
      const size_t src_base = static_cast<size_t>(
          (b * info.num_heads + h)) * head_stride_query;
      const size_t dst_base = static_cast<size_t>(
          (b * info.num_heads + h)) * head_stride_total +
          static_cast<size_t>(past_length * info.head_dim);
      std::memcpy(present.key.data() + dst_base,
                  k_heads.data() + src_base,
                  head_stride_query * sizeof(float));
      std::memcpy(present.value.data() + dst_base,
                  v_heads.data() + src_base,
                  head_stride_query * sizeof(float));
    }
  }

  std::vector<float> context;
  const auto mask_allows = [&](int64_t b,
                               int64_t h,
                               int64_t q_pos,
                               int64_t k_pos) {
    return t3_gpt2_cached_attention_mask_allows(attention_mask,
                                                batch,
                                                info.num_heads,
                                                query_length,
                                                total_length,
                                                b,
                                                h,
                                                q_pos,
                                                k_pos);
  };
  scaled_dot_product_attention_split_heads(q_heads,
                                           present.key,
                                           present.value,
                                           batch,
                                           info.num_heads,
                                           info.num_heads,
                                           query_length,
                                           total_length,
                                           info.head_dim,
                                           info.scale,
                                           info.causal,
                                           past_length,
                                           mask_allows,
                                           context,
                                           "T3 GPT-2 cached attention");

  T3Tensor3D combined;
  combined.batch = batch;
  combined.length = query_length;
  combined.channels = info.hidden_size;
  combined.values = combine_t3_heads(context,
                                     batch,
                                     query_length,
                                     info.num_heads,
                                     info.head_dim,
                                     "T3 GPT-2 cached attention context");
  T3Gpt2AttentionForwardResult result;
  result.hidden_states =
      t3_gpt2_conv1d_forward(info.c_proj, combined, weights.c_proj);
  result.present = std::move(present);
  return result;
}

T3Gpt2MlpInfo t3_gpt2_mlp_info(int64_t hidden_size,
                               int64_t intermediate_size,
                               const std::string& activation_function) {
  if (hidden_size <= 0) {
    throw Error("T3 GPT-2 MLP hidden_size must be positive");
  }
  if (intermediate_size == 0) {
    intermediate_size = 4 * hidden_size;
  }
  if (intermediate_size <= 0) {
    throw Error("T3 GPT-2 MLP intermediate_size must be positive");
  }
  if (activation_function != "gelu_new") {
    throw Error("T3 GPT-2 MLP activation_function must be gelu_new");
  }

  T3Gpt2MlpInfo info;
  info.hidden_size = hidden_size;
  info.intermediate_size = intermediate_size;
  info.activation_function = activation_function;
  info.c_fc = t3_gpt2_conv1d_info(hidden_size, intermediate_size);
  info.c_proj = t3_gpt2_conv1d_info(intermediate_size, hidden_size);
  return info;
}

T3Tensor3D t3_gpt2_mlp_forward(const T3Gpt2MlpInfo& info,
                               const T3Tensor3D& hidden_states,
                               const T3Gpt2MlpWeights& weights) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 MLP hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 GPT-2 MLP hidden size mismatch");
  }
  if (info.activation_function != "gelu_new") {
    throw Error("T3 GPT-2 MLP activation_function must be gelu_new");
  }
  T3Tensor3D hidden = t3_gpt2_conv1d_forward(info.c_fc, hidden_states, weights.c_fc);
  for (float& value : hidden.values) {
    value = static_cast<float>(t3_gelu_new(static_cast<double>(value)));
  }
  return t3_gpt2_conv1d_forward(info.c_proj, hidden, weights.c_proj);
}

T3Gpt2BlockInfo t3_gpt2_block_info(const TransformerConfig& config) {
  if (config.model_type != "gpt2") {
    throw Error("T3 GPT-2 block requires a gpt2 TransformerConfig");
  }
  if (config.hidden_size <= 0 || config.num_attention_heads <= 0 ||
      config.head_dim <= 0) {
    throw Error("T3 GPT-2 block config dimensions must be positive");
  }
  if (config.hidden_size != config.num_attention_heads * config.head_dim) {
    throw Error("T3 GPT-2 block hidden_size must equal heads * head_dim");
  }

  T3Gpt2BlockInfo info;
  info.hidden_size = config.hidden_size;
  info.num_heads = config.num_attention_heads;
  info.head_dim = config.head_dim;
  info.intermediate_size =
      config.intermediate_size > 0 ? config.intermediate_size : 4 * config.hidden_size;
  info.layer_norm_eps = 1e-5;
  info.ln_1 = t3_gpt2_layer_norm_info(info.hidden_size, info.layer_norm_eps);
  info.attn = t3_gpt2_attention_info(info.hidden_size, info.num_heads);
  info.ln_2 = t3_gpt2_layer_norm_info(info.hidden_size, info.layer_norm_eps);
  info.mlp = t3_gpt2_mlp_info(info.hidden_size, info.intermediate_size);
  return info;
}

T3Gpt2BlockInfo t3_gpt2_block_info(const T3Config& hp) {
  const auto& configs = LLAMA_CONFIGS();
  const auto it = configs.find(hp.llama_config_name);
  if (it == configs.end()) {
    throw Error("unknown T3 llama_config_name: " + hp.llama_config_name);
  }
  return t3_gpt2_block_info(it->second);
}

T3Tensor3D t3_gpt2_block_forward(
    const T3Gpt2BlockInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2BlockWeights& weights,
    const std::vector<uint8_t>& attention_mask) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 block hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 GPT-2 block hidden size mismatch");
  }

  const T3Tensor3D attn_input =
      t3_gpt2_layer_norm_forward(info.ln_1,
                                 hidden_states,
                                 weights.ln_1_weight,
                                 weights.ln_1_bias);
  const T3Tensor3D attn =
      t3_gpt2_attention_forward(info.attn, attn_input, weights.attn, attention_mask);
  T3Tensor3D after_attn = hidden_states;
  for (size_t i = 0; i < after_attn.values.size(); ++i) {
    after_attn.values[i] += attn.values[i];
  }

  const T3Tensor3D mlp_input =
      t3_gpt2_layer_norm_forward(info.ln_2,
                                 after_attn,
                                 weights.ln_2_weight,
                                 weights.ln_2_bias);
  const T3Tensor3D mlp = t3_gpt2_mlp_forward(info.mlp, mlp_input, weights.mlp);
  T3Tensor3D out = after_attn;
  for (size_t i = 0; i < out.values.size(); ++i) {
    out.values[i] += mlp.values[i];
  }
  return out;
}

T3Gpt2BlockForwardResult t3_gpt2_block_forward_cached(
    const T3Gpt2BlockInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2BlockWeights& weights,
    const T3Gpt2KvCache* past_key_value,
    const std::vector<uint8_t>& attention_mask) {
  if (hidden_states.batch <= 0 || hidden_states.length <= 0 ||
      hidden_states.channels <= 0) {
    throw Error("T3 GPT-2 cached block hidden_states shape must be positive");
  }
  if (hidden_states.channels != info.hidden_size) {
    throw Error("T3 GPT-2 cached block hidden size mismatch");
  }

  const T3Tensor3D attn_input =
      t3_gpt2_layer_norm_forward(info.ln_1,
                                 hidden_states,
                                 weights.ln_1_weight,
                                 weights.ln_1_bias);
  const T3Gpt2AttentionForwardResult attn =
      t3_gpt2_attention_forward_cached(info.attn,
                                       attn_input,
                                       weights.attn,
                                       past_key_value,
                                       attention_mask);
  T3Tensor3D after_attn = hidden_states;
  for (size_t i = 0; i < after_attn.values.size(); ++i) {
    after_attn.values[i] += attn.hidden_states.values[i];
  }

  const T3Tensor3D mlp_input =
      t3_gpt2_layer_norm_forward(info.ln_2,
                                 after_attn,
                                 weights.ln_2_weight,
                                 weights.ln_2_bias);
  const T3Tensor3D mlp = t3_gpt2_mlp_forward(info.mlp, mlp_input, weights.mlp);
  T3Gpt2BlockForwardResult result;
  result.hidden_states = after_attn;
  for (size_t i = 0; i < result.hidden_states.values.size(); ++i) {
    result.hidden_states.values[i] += mlp.values[i];
  }
  result.present = attn.present;
  return result;
}

T3Gpt2BlockWeights t3_gpt2_block_weights_from_state_dict(
    const T3Gpt2BlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.hidden_size <= 0 || info.intermediate_size <= 0) {
    throw Error("T3 GPT-2 block state_dict info is invalid");
  }
  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };
  const auto conv = [&](const T3Gpt2Conv1DInfo& conv_info,
                        const std::string& weight_name,
                        const std::string& bias_name,
                        const std::string& label) {
    T3Gpt2Conv1DWeights weights;
    weights.weight = copy_required_t3_tensor(
        tensors,
        key(weight_name),
        {conv_info.in_features, conv_info.out_features},
        label);
    weights.bias = copy_required_t3_tensor(
        tensors,
        key(bias_name),
        {conv_info.out_features},
        label);
    return weights;
  };

  T3Gpt2BlockWeights weights;
  weights.ln_1_weight =
      copy_required_t3_tensor(tensors, key("ln_1.weight"), {info.hidden_size},
                              "T3 GPT-2 block ln_1");
  weights.ln_1_bias =
      copy_required_t3_tensor(tensors, key("ln_1.bias"), {info.hidden_size},
                              "T3 GPT-2 block ln_1");
  weights.attn.c_attn = conv(info.attn.c_attn,
                             "attn.c_attn.weight",
                             "attn.c_attn.bias",
                             "T3 GPT-2 block attn.c_attn");
  weights.attn.c_proj = conv(info.attn.c_proj,
                             "attn.c_proj.weight",
                             "attn.c_proj.bias",
                             "T3 GPT-2 block attn.c_proj");
  weights.ln_2_weight =
      copy_required_t3_tensor(tensors, key("ln_2.weight"), {info.hidden_size},
                              "T3 GPT-2 block ln_2");
  weights.ln_2_bias =
      copy_required_t3_tensor(tensors, key("ln_2.bias"), {info.hidden_size},
                              "T3 GPT-2 block ln_2");
  weights.mlp.c_fc = conv(info.mlp.c_fc,
                          "mlp.c_fc.weight",
                          "mlp.c_fc.bias",
                          "T3 GPT-2 block mlp.c_fc");
  weights.mlp.c_proj = conv(info.mlp.c_proj,
                            "mlp.c_proj.weight",
                            "mlp.c_proj.bias",
                            "T3 GPT-2 block mlp.c_proj");
  return weights;
}

T3Gpt2ModelInfo t3_gpt2_model_info(const TransformerConfig& config) {
  if (config.model_type != "gpt2") {
    throw Error("T3 GPT-2 model requires a gpt2 TransformerConfig");
  }
  if (config.hidden_size <= 0 || config.num_hidden_layers <= 0) {
    throw Error("T3 GPT-2 model config dimensions must be positive");
  }
  if (config.max_position_embeddings <= 0) {
    throw Error("T3 GPT-2 model max_position_embeddings must be positive");
  }

  T3Gpt2ModelInfo info;
  info.hidden_size = config.hidden_size;
  info.num_hidden_layers = config.num_hidden_layers;
  info.max_position_embeddings = config.max_position_embeddings;
  info.wpe = learned_position_embeddings_info(config.max_position_embeddings,
                                             config.hidden_size);
  info.ln_f = t3_gpt2_layer_norm_info(config.hidden_size, 1e-5);
  const T3Gpt2BlockInfo block_info = t3_gpt2_block_info(config);
  info.h.assign(static_cast<size_t>(config.num_hidden_layers), block_info);
  return info;
}

T3Gpt2ModelInfo t3_gpt2_model_info(const T3Config& hp) {
  const auto& configs = LLAMA_CONFIGS();
  const auto it = configs.find(hp.llama_config_name);
  if (it == configs.end()) {
    throw Error("unknown T3 llama_config_name: " + hp.llama_config_name);
  }
  return t3_gpt2_model_info(it->second);
}

T3Gpt2ModelForwardResult t3_gpt2_model_forward(
    const T3Gpt2ModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3Gpt2ModelWeights& weights,
    const std::vector<uint8_t>& attention_mask,
    bool output_hidden_states,
    int64_t position_offset) {
  if (inputs_embeds.batch <= 0 || inputs_embeds.length <= 0 ||
      inputs_embeds.channels <= 0) {
    throw Error("T3 GPT-2 model inputs_embeds shape must be positive");
  }
  if (info.hidden_size <= 0 || inputs_embeds.channels != info.hidden_size) {
    throw Error("T3 GPT-2 model hidden size mismatch");
  }
  if (info.h.empty() ||
      info.num_hidden_layers != static_cast<int64_t>(info.h.size())) {
    throw Error("T3 GPT-2 model block metadata is invalid");
  }
  if (weights.h.size() != info.h.size()) {
    throw Error("T3 GPT-2 model block weight count mismatch");
  }
  if (position_offset < 0) {
    throw Error("T3 GPT-2 model position_offset must be non-negative");
  }
  if (position_offset + inputs_embeds.length > info.max_position_embeddings) {
    throw Error("T3 GPT-2 model position range exceeds max_position_embeddings");
  }
  require_vector_size(inputs_embeds.values.size(),
                      inputs_embeds.batch * inputs_embeds.length *
                          inputs_embeds.channels,
                      "T3 GPT-2 model inputs_embeds");

  T3Tensor3D hidden = inputs_embeds;
  std::vector<int64_t> position_ids;
  position_ids.reserve(static_cast<size_t>(inputs_embeds.length));
  for (int64_t i = 0; i < inputs_embeds.length; ++i) {
    position_ids.push_back(position_offset + i);
  }
  const T3Tensor3D position_embeds =
      learned_position_embeddings_fixed(info.wpe,
                                        weights.wpe_weight,
                                        position_ids,
                                        inputs_embeds.batch);
  for (size_t i = 0; i < hidden.values.size(); ++i) {
    hidden.values[i] += position_embeds.values[i];
  }
  T3Gpt2ModelForwardResult result;
  if (output_hidden_states) {
    result.hidden_states.reserve(info.h.size() + 1);
  }
  for (size_t block_index = 0; block_index < info.h.size(); ++block_index) {
    if (output_hidden_states) {
      result.hidden_states.push_back(hidden);
    }
    hidden = t3_gpt2_block_forward(info.h[block_index],
                                   hidden,
                                   weights.h[block_index],
                                   attention_mask);
  }
  result.last_hidden_state =
      t3_gpt2_layer_norm_forward(info.ln_f,
                                 hidden,
                                 weights.ln_f_weight,
                                 weights.ln_f_bias);
  if (output_hidden_states) {
    result.hidden_states.push_back(result.last_hidden_state);
  }
  return result;
}

T3Gpt2ModelCachedForwardResult t3_gpt2_model_forward_cached(
    const T3Gpt2ModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3Gpt2ModelWeights& weights,
    const T3Gpt2ModelCache* past_key_values,
    const std::vector<uint8_t>& attention_mask,
    bool output_hidden_states,
    int64_t position_offset) {
  if (inputs_embeds.batch <= 0 || inputs_embeds.length <= 0 ||
      inputs_embeds.channels <= 0) {
    throw Error("T3 GPT-2 cached model inputs_embeds shape must be positive");
  }
  if (info.hidden_size <= 0 || inputs_embeds.channels != info.hidden_size) {
    throw Error("T3 GPT-2 cached model hidden size mismatch");
  }
  if (info.h.empty() ||
      info.num_hidden_layers != static_cast<int64_t>(info.h.size())) {
    throw Error("T3 GPT-2 cached model block metadata is invalid");
  }
  if (weights.h.size() != info.h.size()) {
    throw Error("T3 GPT-2 cached model block weight count mismatch");
  }
  int64_t inferred_offset = 0;
  if (past_key_values != nullptr) {
    if (past_key_values->h.size() != info.h.size()) {
      throw Error("T3 GPT-2 cached model past cache block count mismatch");
    }
    if (!past_key_values->h.empty()) {
      inferred_offset = past_key_values->h.front().length;
      for (const T3Gpt2KvCache& cache : past_key_values->h) {
        if (cache.length != inferred_offset) {
          throw Error("T3 GPT-2 cached model past cache lengths must match");
        }
      }
    }
  }
  if (position_offset < 0) {
    position_offset = inferred_offset;
  }
  if (position_offset < 0) {
    throw Error("T3 GPT-2 cached model position_offset must be non-negative");
  }
  if (position_offset + inputs_embeds.length > info.max_position_embeddings) {
    throw Error("T3 GPT-2 cached model position range exceeds max_position_embeddings");
  }
  require_vector_size(inputs_embeds.values.size(),
                      inputs_embeds.batch * inputs_embeds.length *
                          inputs_embeds.channels,
                      "T3 GPT-2 cached model inputs_embeds");

  T3Tensor3D hidden = inputs_embeds;
  std::vector<int64_t> position_ids;
  position_ids.reserve(static_cast<size_t>(inputs_embeds.length));
  for (int64_t i = 0; i < inputs_embeds.length; ++i) {
    position_ids.push_back(position_offset + i);
  }
  const T3Tensor3D position_embeds =
      learned_position_embeddings_fixed(info.wpe,
                                        weights.wpe_weight,
                                        position_ids,
                                        inputs_embeds.batch);
  for (size_t i = 0; i < hidden.values.size(); ++i) {
    hidden.values[i] += position_embeds.values[i];
  }

  T3Gpt2ModelCachedForwardResult result;
  result.past_key_values.h.reserve(info.h.size());
  if (output_hidden_states) {
    result.hidden_states.reserve(info.h.size() + 1);
  }
  for (size_t block_index = 0; block_index < info.h.size(); ++block_index) {
    if (output_hidden_states) {
      result.hidden_states.push_back(hidden);
    }
    const T3Gpt2KvCache* past =
        past_key_values == nullptr ? nullptr : &past_key_values->h[block_index];
    const T3Gpt2BlockForwardResult block =
        t3_gpt2_block_forward_cached(info.h[block_index],
                                     hidden,
                                     weights.h[block_index],
                                     past,
                                     attention_mask);
    hidden = block.hidden_states;
    result.past_key_values.h.push_back(block.present);
  }
  result.last_hidden_state =
      t3_gpt2_layer_norm_forward(info.ln_f,
                                 hidden,
                                 weights.ln_f_weight,
                                 weights.ln_f_bias);
  if (output_hidden_states) {
    result.hidden_states.push_back(result.last_hidden_state);
  }
  return result;
}

T3Gpt2GenerateStepResult t3_gpt2_generate_step(
    const T3Gpt2ModelInfo& model_info,
    const T3Tensor3D& inputs_embeds,
    const T3Gpt2ModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const T3Gpt2ModelCache* past_key_values,
    const std::vector<uint8_t>& attention_mask,
    double cfg_weight,
    int64_t position_offset) {
  const T3Gpt2ModelCachedForwardResult model =
      t3_gpt2_model_forward_cached(model_info,
                                   inputs_embeds,
                                   model_weights,
                                   past_key_values,
                                   attention_mask,
                                   false,
                                   position_offset);
  T3Gpt2GenerateStepResult result;
  result.last_hidden_state = model.last_hidden_state;
  result.past_key_values = model.past_key_values;
  result.speech_logits = t3_project_speech_logits_from_hidden(
      postprocess_info,
      result.last_hidden_state,
      postprocess_weights,
      "T3 GPT-2 generate step");
  result.logits = t3_last_logits_row(result.speech_logits, cfg_weight);
  return result;
}

T3Gpt2GenerateResult t3_gpt2_generate_from_embeds(
    const T3Gpt2ModelInfo& model_info,
    const T3Tensor3D& prompt_embeds,
    const T3Gpt2ModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const std::vector<int64_t>& prompt_ids,
    const GenerationOptions& options,
    const T3NextEmbeddingCallback& next_embedding,
    const T3Config& hp,
    const std::vector<uint8_t>& attention_mask) {
  if (prompt_ids.empty()) {
    throw Error("T3 GPT-2 generate prompt_ids must not be empty");
  }
  const T3Gpt2GenerateStepResult initial =
      t3_gpt2_generate_step(model_info,
                            prompt_embeds,
                            model_weights,
                            postprocess_info,
                            postprocess_weights,
                            nullptr,
                            attention_mask,
                            options.cfg_weight,
                            -1);
  T3Gpt2ModelCache cache = initial.past_key_values;
  auto next_logits = [&](int64_t token, const std::vector<int64_t>& all_ids) {
    if (!next_embedding) {
      throw Error("T3 GPT-2 generate requires a next embedding callback");
    }
    const T3Tensor3D next_embeds = next_embedding(token, all_ids);
    const T3Gpt2GenerateStepResult step =
        t3_gpt2_generate_step(model_info,
                              next_embeds,
                              model_weights,
                              postprocess_info,
                              postprocess_weights,
                              &cache,
                              attention_mask,
                              options.cfg_weight,
                              -1);
    cache = step.past_key_values;
    return step.logits;
  };

  T3Gpt2GenerateResult result;
  result.generation = t3_autoregressive_generate(
      prompt_ids, initial.logits, options, next_logits, hp);
  result.past_key_values = std::move(cache);
  return result;
}

T3Gpt2GenerateResult t3_gpt2_generate_from_ids(
    const T3Gpt2ModelInfo& model_info,
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3InputEmbeddingInfo& embedding_info,
    const T3InputEmbeddingWeights& embedding_weights,
    const T3Gpt2ModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const GenerationOptions& options,
    const T3Config& hp,
    const std::vector<uint8_t>& attention_mask) {
  if (batch <= 0) {
    throw Error("T3 GPT-2 generate from ids batch must be positive");
  }
  if (initial_speech_tokens.empty()) {
    throw Error("T3 GPT-2 generate from ids initial_speech_tokens must not be empty");
  }
  if (initial_speech_tokens.size() % static_cast<size_t>(batch) != 0) {
    throw Error("T3 GPT-2 generate from ids speech token count must be divisible by batch");
  }
  const int64_t speech_length =
      static_cast<int64_t>(initial_speech_tokens.size() / static_cast<size_t>(batch));
  std::vector<int64_t> prompt_ids(
      initial_speech_tokens.begin(),
      initial_speech_tokens.begin() + speech_length);
  const T3InputEmbedsResult prompt =
      t3_prepare_input_embeds_from_ids(cond_emb,
                                       text_tokens,
                                       initial_speech_tokens,
                                       batch,
                                       embedding_info,
                                       embedding_weights,
                                       options.cfg_weight,
                                       true);
  auto next_embedding =
      [&](int64_t token, const std::vector<int64_t>& all_ids) {
        const int64_t position = t3_next_speech_position_id(all_ids, hp);
        std::vector<int64_t> token_ids(static_cast<size_t>(batch), token);
        std::vector<int64_t> position_ids(static_cast<size_t>(batch), position);
        return t3_speech_tokens_to_embeds(embedding_info,
                                          token_ids,
                                          batch,
                                          embedding_weights,
                                          position_ids);
      };
  return t3_gpt2_generate_from_embeds(model_info,
                                      prompt.embeddings,
                                      model_weights,
                                      postprocess_info,
                                      postprocess_weights,
                                      prompt_ids,
                                      options,
                                      next_embedding,
                                      hp,
                                      attention_mask);
}

T3Gpt2ModelWeights t3_gpt2_model_weights_from_state_dict(
    const T3Gpt2ModelInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.hidden_size <= 0 || info.h.empty()) {
    throw Error("T3 GPT-2 model state_dict info is invalid");
  }
  if (info.max_position_embeddings <= 0) {
    throw Error("T3 GPT-2 model state_dict max_position_embeddings is invalid");
  }

  const auto key = [&](const std::string& suffix) {
    return prefix.empty() ? suffix : prefix + "." + suffix;
  };

  T3Gpt2ModelWeights weights;
  weights.wpe_weight =
      copy_required_t3_tensor(tensors,
                              key("wpe.weight"),
                              {info.max_position_embeddings, info.hidden_size},
                              "T3 GPT-2 model wpe");
  weights.h.reserve(info.h.size());
  for (size_t block_index = 0; block_index < info.h.size(); ++block_index) {
    weights.h.push_back(t3_gpt2_block_weights_from_state_dict(
        info.h[block_index],
        tensors,
        key("h." + std::to_string(block_index))));
  }
  weights.ln_f_weight =
      copy_required_t3_tensor(tensors,
                              key("ln_f.weight"),
                              {info.hidden_size},
                              "T3 GPT-2 model ln_f");
  weights.ln_f_bias =
      copy_required_t3_tensor(tensors,
                              key("ln_f.bias"),
                              {info.hidden_size},
                              "T3 GPT-2 model ln_f");
  return weights;
}

T3Gpt2RuntimeInfo t3_gpt2_runtime_info(const T3Config& hp) {
  T3Gpt2RuntimeInfo info;
  info.input_embedding = t3_input_embedding_info(hp);
  info.cond_enc = t3_cond_enc_info(hp);
  info.model = t3_gpt2_model_info(hp);
  info.postprocess = t3_forward_postprocess_info(hp, true);
  return info;
}

T3Gpt2RuntimeWeights t3_gpt2_runtime_weights_from_state_dict(
    const T3Gpt2RuntimeInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& input_embedding_prefix,
    const std::string& cond_enc_prefix,
    const std::string& model_prefix,
    const std::string& postprocess_prefix) {
  T3Gpt2RuntimeWeights weights;
  weights.input_embedding =
      t3_input_embedding_weights_from_state_dict(info.input_embedding,
                                                 tensors,
                                                 input_embedding_prefix);
  weights.cond_enc =
      t3_cond_enc_weights_from_state_dict(info.cond_enc, tensors, cond_enc_prefix);
  weights.model =
      t3_gpt2_model_weights_from_state_dict(info.model, tensors, model_prefix);
  weights.postprocess =
      t3_forward_postprocess_weights_from_state_dict(info.postprocess,
                                                     tensors,
                                                     postprocess_prefix);
  return weights;
}

T3Gpt2RuntimeWeights t3_gpt2_runtime_weights_from_checkpoint(
    const T3Gpt2RuntimeInfo& info,
    const std::string& path,
    const std::string& input_embedding_prefix,
    const std::string& cond_enc_prefix,
    const std::string& model_prefix,
    const std::string& postprocess_prefix) {
  return t3_gpt2_runtime_weights_from_state_dict(
      info,
      load_checkpoint_as_named_float_tensors(path),
      input_embedding_prefix,
      cond_enc_prefix,
      model_prefix,
      postprocess_prefix);
}

T3Gpt2GenerateResult t3_gpt2_generate_from_ids(
    const T3Gpt2RuntimeInfo& info,
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3Gpt2RuntimeWeights& weights,
    const GenerationOptions& options,
    const T3Config& hp,
    const std::vector<uint8_t>& attention_mask) {
  return t3_gpt2_generate_from_ids(info.model,
                                   cond_emb,
                                   text_tokens,
                                   initial_speech_tokens,
                                   batch,
                                   info.input_embedding,
                                   weights.input_embedding,
                                   weights.model,
                                   info.postprocess,
                                   weights.postprocess,
                                   options,
                                   hp,
                                   attention_mask);
}

T3Gpt2GenerateResult t3_gpt2_generate_from_conditioning(
    const T3Gpt2RuntimeInfo& info,
    const std::vector<float>& speaker_emb,
    const std::vector<int64_t>& cond_prompt_speech_tokens,
    int64_t prompt_token_count,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3Gpt2RuntimeWeights& weights,
    const GenerationOptions& options,
    const T3Config& hp,
    const std::vector<float>& emotion_adv,
    const std::vector<uint8_t>& attention_mask) {
  const T3Tensor3D cond_emb =
      t3_runtime_conditioning_from_tokens(info.cond_enc,
                                          speaker_emb,
                                          cond_prompt_speech_tokens,
                                          prompt_token_count,
                                          batch,
                                          info.input_embedding,
                                          weights.input_embedding,
                                          weights.cond_enc,
                                          emotion_adv);
  return t3_gpt2_generate_from_ids(info,
                                   cond_emb,
                                   text_tokens,
                                   initial_speech_tokens,
                                   batch,
                                   weights,
                                   options,
                                   hp,
                                   attention_mask);
}

std::vector<float> t3_last_logits_row(const T3Tensor3D& logits,
                                      double cfg_weight) {
  if (logits.batch <= 0 || logits.length <= 0 || logits.channels <= 0) {
    throw Error("T3 logits shape must be positive");
  }
  require_vector_size(logits.values.size(),
                      logits.batch * logits.length * logits.channels,
                      "T3 logits");
  const int64_t last_time = logits.length - 1;
  std::vector<float> out(static_cast<size_t>(logits.channels), 0.0f);
  if (cfg_weight == 0.0) {
    for (int64_t c = 0; c < logits.channels; ++c) {
      out[static_cast<size_t>(c)] =
          logits.values[t3_3d_offset(0, last_time, c, logits.length, logits.channels)];
    }
    return out;
  }
  if (logits.batch < 2) {
    throw Error("T3 CFG logits expected at least two batches");
  }
  for (int64_t c = 0; c < logits.channels; ++c) {
    const size_t index = static_cast<size_t>(c);
    const float cond =
        logits.values[t3_3d_offset(0, last_time, c, logits.length, logits.channels)];
    const float uncond =
        logits.values[t3_3d_offset(1, last_time, c, logits.length, logits.channels)];
    out[index] = static_cast<float>(
        static_cast<double>(cond) + cfg_weight *
                                       (static_cast<double>(cond) -
                                        static_cast<double>(uncond)));
  }
  return out;
}

T3AutoregressiveGenerateResult t3_autoregressive_generate(
    const std::vector<int64_t>& prompt_ids,
    const std::vector<float>& initial_logits,
    const GenerationOptions& options,
    const T3NextLogitsCallback& next_logits,
    const T3Config& hp) {
  if (prompt_ids.empty()) {
    throw Error("T3 autoregressive generation prompt_ids must not be empty");
  }
  if (options.max_new_tokens < 0) {
    throw Error("T3 autoregressive generation max_new_tokens must be non-negative");
  }

  T3AutoregressiveGenerateResult result;
  result.all_ids = prompt_ids;
  if (options.max_new_tokens == 0) {
    return result;
  }
  if (initial_logits.empty()) {
    throw Error("T3 autoregressive generation initial_logits must not be empty");
  }

  Sampler sampler(options, t3_sampler_style(hp));
  std::vector<float> logits = initial_logits;
  while (static_cast<int64_t>(result.generated_ids.size()) < options.max_new_tokens) {
    const int64_t next = sampler.sample(logits, result.all_ids);
    result.generated_ids.push_back(next);
    result.all_ids.push_back(next);
    if (next == 2 || next == hp.stop_speech_token) {
      result.stopped = true;
      result.generated_ids.pop_back();
      break;
    }
    if (static_cast<int64_t>(result.generated_ids.size()) >= options.max_new_tokens) {
      break;
    }
    if (!next_logits) {
      throw Error("T3 autoregressive generation requires a next logits callback");
    }
    logits = next_logits(next, result.all_ids);
    if (logits.empty()) {
      throw Error("T3 autoregressive generation next logits must not be empty");
    }
  }

  result.speech_tokens = drop_invalid_speech_tokens(result.generated_ids);
  return result;
}

void ensure_BOT_EOT(const std::vector<int64_t>& text_tokens,
                    int64_t batch_size,
                    const T3Config& hp) {
  if (batch_size <= 0) {
    throw Error("batch_size must be positive");
  }

  int64_t start_count = 0;
  int64_t stop_count = 0;
  for (const int64_t token : text_tokens) {
    if (token == hp.start_text_token) {
      ++start_count;
    }
    if (token == hp.stop_text_token) {
      ++stop_count;
    }
  }

  if (start_count < batch_size) {
    throw Error("missing start_text_token");
  }
  if (stop_count < batch_size) {
    throw Error("missing stop_text_token");
  }
}

std::vector<int64_t> learned_position_indices(int64_t sequence_length) {
  if (sequence_length < 0) {
    throw Error("sequence_length must be nonnegative");
  }
  std::vector<int64_t> indices(static_cast<size_t>(sequence_length));
  std::iota(indices.begin(), indices.end(), int64_t{0});
  return indices;
}

std::vector<int64_t> fixed_position_indices(int64_t index) {
  return {index};
}

std::vector<int64_t> fixed_position_indices(const std::vector<int64_t>& indices) {
  return indices;
}

SamplerStyle t3_sampler_style(const T3Config& hp) {
  const auto& configs = LLAMA_CONFIGS();
  const auto it = configs.find(hp.llama_config_name);
  if (it != configs.end() && it->second.model_type == "gpt2") {
    return SamplerStyle::Gpt2;
  }
  return SamplerStyle::Llama;
}

std::vector<int64_t> t3_prompt_position_ids(const std::vector<int64_t>& ids,
                                            const T3Config& hp) {
  std::vector<int64_t> out;
  out.reserve(ids.size());
  int64_t position = 0;
  for (const int64_t id : ids) {
    if (id >= hp.start_speech_token) {
      out.push_back(0);
    } else {
      out.push_back(position++);
    }
  }
  return out;
}

int64_t t3_next_speech_position_id(const std::vector<int64_t>& all_ids,
                                   const T3Config& hp) {
  if (all_ids.empty()) {
    throw Error("all_ids must not be empty");
  }
  for (size_t i = all_ids.size(); i > 0; --i) {
    if (all_ids[i - 1] == hp.start_speech_token) {
      return static_cast<int64_t>(all_ids.size() - (i - 1) - 1);
    }
  }
  return static_cast<int64_t>(all_ids.size() - 1);
}

int64_t relative_position_bucket(int64_t relative_position,
                                 bool causal,
                                 int64_t num_buckets,
                                 int64_t max_distance) {
  if (num_buckets < 2) {
    throw Error("num_buckets must be at least 2");
  }
  if (relative_position == std::numeric_limits<int64_t>::min()) {
    throw Error("relative_position is too small");
  }

  int64_t ret = 0;
  int64_t n = -relative_position;
  if (!causal) {
    if (num_buckets < 4) {
      throw Error("non-causal relative position bias requires at least 4 buckets");
    }
    num_buckets /= 2;
    if (n < 0) {
      ret += num_buckets;
    }
    n = std::llabs(n);
  } else {
    n = std::max<int64_t>(n, 0);
  }

  const int64_t max_exact = num_buckets / 2;
  if (max_distance <= max_exact) {
    throw Error("max_distance must be greater than num_buckets / 2");
  }
  if (n < max_exact) {
    return ret + n;
  }

  const double log_ratio =
      std::log(static_cast<double>(n) / static_cast<double>(max_exact)) /
      std::log(static_cast<double>(max_distance) / static_cast<double>(max_exact));
  const auto large_bucket = static_cast<int64_t>(
      static_cast<double>(max_exact) +
      log_ratio * static_cast<double>(num_buckets - max_exact));
  return ret + std::min<int64_t>(large_bucket, num_buckets - 1);
}

std::vector<int64_t> relative_position_bucket_matrix(int64_t query_length,
                                                     int64_t key_length,
                                                     bool causal,
                                                     int64_t num_buckets,
                                                     int64_t max_distance) {
  if (query_length < 0) {
    throw Error("query_length must be nonnegative");
  }
  if (key_length < 0) {
    throw Error("key_length must be nonnegative");
  }
  const auto query_size = static_cast<size_t>(query_length);
  const auto key_size = static_cast<size_t>(key_length);
  if (key_size != 0 &&
      query_size > std::numeric_limits<size_t>::max() / key_size) {
    throw Error("relative position bucket matrix is too large");
  }
  std::vector<int64_t> buckets;
  buckets.reserve(query_size * key_size);
  for (int64_t query = 0; query < query_length; ++query) {
    for (int64_t key = 0; key < key_length; ++key) {
      buckets.push_back(relative_position_bucket(key - query,
                                                 causal,
                                                 num_buckets,
                                                 max_distance));
    }
  }
  return buckets;
}

}  // namespace chatterbox
