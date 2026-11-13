#include "chatterbox/s3gen_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <utility>

#include "chatterbox/audio.hpp"
#include "chatterbox/json.hpp"
#include "chatterbox/types.hpp"
#include "chatterbox/voice_encoder.hpp"

#if defined(CHATTERBOXCPP_WITH_ZLIB)
#include <zlib.h>
#endif

#if defined(CHATTERBOXCPP_WITH_CBLAS)
#include <cblas.h>
#endif

namespace chatterbox {

namespace {

template <typename Fn>
void parallel_for_chunks(size_t count, size_t min_items_per_thread, Fn fn) {
  if (count == 0) {
    return;
  }
  const unsigned int hardware_threads = std::thread::hardware_concurrency();
  const size_t max_threads = hardware_threads == 0 ? 1 : hardware_threads;
  const size_t requested_threads =
      min_items_per_thread == 0
          ? max_threads
          : std::min(max_threads,
                     std::max<size_t>(1, count / min_items_per_thread));
  if (requested_threads <= 1) {
    fn(0, count);
    return;
  }

  std::vector<std::thread> workers;
  workers.reserve(requested_threads - 1);
  const size_t chunk = (count + requested_threads - 1) / requested_threads;
  for (size_t thread_index = 1; thread_index < requested_threads; ++thread_index) {
    const size_t begin = std::min(count, thread_index * chunk);
    const size_t end = std::min(count, begin + chunk);
    if (begin >= end) {
      break;
    }
    workers.emplace_back([&, begin, end]() { fn(begin, end); });
  }
  fn(0, std::min(count, chunk));
  for (std::thread& worker : workers) {
    worker.join();
  }
}

size_t matrix_offset(int64_t rows, int64_t cols, int64_t row, int64_t col) {
  if (row < 0 || row >= rows || col < 0 || col >= cols) {
    throw Error("BoolMatrix index out of range");
  }
  return static_cast<size_t>(row * cols + col);
}

int64_t checked_mul_positive(int64_t lhs, int64_t rhs, const char* message) {
  if (lhs < 0 || rhs < 0) {
    throw Error(message);
  }
  if (lhs == 0 || rhs == 0) {
    return 0;
  }
  if (lhs > std::numeric_limits<int64_t>::max() / rhs) {
    throw Error(message);
  }
  return lhs * rhs;
}

int64_t checked_add_positive(int64_t lhs, int64_t rhs, const char* message) {
  if (rhs > std::numeric_limits<int64_t>::max() - lhs) {
    throw Error(message);
  }
  return lhs + rhs;
}

int64_t floor_div_positive_denominator(int64_t numerator, int64_t denominator) {
  if (denominator <= 0) {
    throw Error("floor division denominator must be positive");
  }
  if (numerator >= 0) {
    return numerator / denominator;
  }
  return -(((-numerator) + denominator - 1) / denominator);
}

int64_t ceil_div_positive_denominator(int64_t numerator, int64_t denominator) {
  if (denominator <= 0) {
    throw Error("ceil division denominator must be positive");
  }
  if (numerator >= 0) {
    return (numerator + denominator - 1) / denominator;
  }
  return -((-numerator) / denominator);
}

void validate_cosyvoice_activation(const std::string& activation_fn,
                                   const char* owner) {
  const auto& names = COSYVOICE_ACTIVATION_CLASS_NAMES();
  if (std::find(names.begin(), names.end(), activation_fn) == names.end()) {
    throw Error(std::string(owner) + " activation_fn is not a CosyVoice activation key");
  }
}

void validate_cosyvoice_attention(const std::string& attention_type,
                                  const char* owner) {
  const auto& names = COSYVOICE_ATTENTION_CLASS_NAMES();
  if (std::find(names.begin(), names.end(), attention_type) == names.end()) {
    throw Error(std::string(owner) + " self_attention_type is not a CosyVoice attention key");
  }
}

void validate_cosyvoice_embedding(const std::string& registry_key,
                                  const char* owner) {
  const auto& names = COSYVOICE_EMB_CLASS_NAMES();
  if (std::find(names.begin(), names.end(), registry_key) == names.end()) {
    throw Error(std::string(owner) + " registry_key is not a CosyVoice embedding key");
  }
}

void validate_cosyvoice_subsample(const std::string& registry_key,
                                  const char* owner) {
  const auto& names = COSYVOICE_SUBSAMPLE_CLASS_NAMES();
  if (std::find(names.begin(), names.end(), registry_key) == names.end()) {
    throw Error(std::string(owner) + " registry_key is not a CosyVoice subsample key");
  }
}

int64_t checked_shape_count(const std::vector<int64_t>& shape, const char* message) {
  if (shape.empty()) {
    throw Error("shape must not be empty");
  }
  int64_t total = 1;
  for (const int64_t dim : shape) {
    if (dim <= 0) {
      throw Error("shape dimensions must be positive");
    }
    total = checked_mul_positive(total, dim, message);
  }
  return total;
}

const FloatTensorData* find_named_tensor(const std::vector<NamedFloatTensor>& tensors,
                                         const std::string& name) {
  for (const NamedFloatTensor& item : tensors) {
    if (item.name == name) {
      return &item.tensor;
    }
  }
  return nullptr;
}

const FloatTensorData& require_named_tensor(const std::vector<NamedFloatTensor>& tensors,
                                            const std::string& name) {
  const FloatTensorData* tensor = find_named_tensor(tensors, name);
  if (tensor == nullptr) {
    throw Error("state_dict missing tensor: " + name);
  }
  return *tensor;
}

std::vector<float> require_named_tensor_values(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& name,
    const std::vector<int64_t>& expected_shape,
    const char* owner) {
  const FloatTensorData& tensor = require_named_tensor(tensors, name);
  if (tensor.shape != expected_shape) {
    throw Error(std::string(owner) + " state_dict tensor shape mismatch: " + name);
  }
  const int64_t count =
      checked_shape_count(expected_shape, "state_dict tensor shape is too large");
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " state_dict tensor shape does not match values: " + name);
  }
  return tensor.values;
}

struct S3LinearStateDictWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

S3LinearStateDictWeights s3_linear_weights_from_state_dict(
    const S3LinearLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_features <= 0 || info.out_features <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  S3LinearStateDictWeights weights;
  weights.weight = require_named_tensor_values(tensors,
                                               prefix + "weight",
                                               {info.out_features, info.in_features},
                                               owner);
  if (info.bias) {
    weights.bias = require_named_tensor_values(tensors,
                                               prefix + "bias",
                                               {info.out_features},
                                               owner);
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error(std::string(owner) + " bias tensor present for bias-free layer: " +
                prefix + "bias");
  }
  return weights;
}

S3LinearStateDictWeights matcha_linear_weights_from_state_dict(
    const MatchaLinearLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_features <= 0 || info.out_features <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  S3LinearStateDictWeights weights;
  weights.weight = require_named_tensor_values(tensors,
                                               prefix + "weight",
                                               {info.out_features, info.in_features},
                                               owner);
  if (info.bias) {
    weights.bias = require_named_tensor_values(tensors,
                                               prefix + "bias",
                                               {info.out_features},
                                               owner);
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error(std::string(owner) + " bias tensor present for bias-free layer: " +
                prefix + "bias");
  }
  return weights;
}

struct S3Conv1dStateDictWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

S3Conv1dStateDictWeights s3_conv1d_weights_from_state_dict(
    const S3Conv1dLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  if (info.groups <= 0 || (info.in_channels % info.groups) != 0 ||
      (info.out_channels % info.groups) != 0) {
    throw Error(std::string(owner) +
                " state_dict channels must be divisible by groups");
  }
  const int64_t channels_per_group = info.in_channels / info.groups;
  const std::vector<int64_t> weight_shape = {
      info.out_channels, channels_per_group, info.kernel_size};
  S3Conv1dStateDictWeights weights;
  weights.weight = require_named_tensor_values(tensors,
                                               prefix + "weight",
                                               weight_shape,
                                               owner);
  if (info.bias) {
    weights.bias = require_named_tensor_values(tensors,
                                               prefix + "bias",
                                               {info.out_channels},
                                               owner);
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error(std::string(owner) + " bias tensor present for bias-free layer: " +
                prefix + "bias");
  }
  return weights;
}

S3Conv1dStateDictWeights matcha_conv1d_weights_from_state_dict(
    const MatchaConv1dLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  const std::vector<int64_t> weight_shape =
      info.transposed
          ? std::vector<int64_t>{info.in_channels, info.out_channels,
                                 info.kernel_size}
          : std::vector<int64_t>{info.out_channels, info.in_channels,
                                 info.kernel_size};
  S3Conv1dStateDictWeights weights;
  weights.weight =
      require_named_tensor_values(tensors,
                                  prefix + "weight",
                                  weight_shape,
                                  owner);
  weights.bias =
      require_named_tensor_values(tensors,
                                  prefix + "bias",
                                  {info.out_channels},
                                  owner);
  return weights;
}

S3Conv1dStateDictWeights s3_causal_conv1d_weights_from_state_dict(
    const S3CausalConv1dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  if (info.groups != 1) {
    throw Error(std::string(owner) +
                " state_dict loader currently supports groups=1");
  }
  S3Conv1dStateDictWeights weights;
  weights.weight =
      require_named_tensor_values(tensors,
                                  prefix + "weight",
                                  {info.out_channels, info.in_channels,
                                   info.kernel_size},
                                  owner);
  if (info.bias) {
    weights.bias =
        require_named_tensor_values(tensors,
                                    prefix + "bias",
                                    {info.out_channels},
                                    owner);
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error(std::string(owner) + " bias tensor present for bias-free layer: " +
                prefix + "bias");
  }
  return weights;
}

S3CausalBlock1DWeights s3_causal_block1d_weights_from_state_dict(
    const S3CausalBlock1DInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.layer_norm_shape <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  S3CausalBlock1DWeights weights;
  const S3Conv1dStateDictWeights conv =
      s3_causal_conv1d_weights_from_state_dict(info.conv,
                                               tensors,
                                               prefix + "block.0.",
                                               owner);
  weights.conv_weight = conv.weight;
  weights.conv_bias = conv.bias;
  weights.layer_norm_weight =
      require_named_tensor_values(tensors,
                                  prefix + "block.2.weight",
                                  {info.layer_norm_shape},
                                  owner);
  weights.layer_norm_bias =
      require_named_tensor_values(tensors,
                                  prefix + "block.2.bias",
                                  {info.layer_norm_shape},
                                  owner);
  return weights;
}

S3CausalResnetBlock1DWeights s3_causal_resnet_block1d_weights_from_state_dict(
    const S3CausalResnetBlock1DInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.time_emb_dim <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  S3CausalResnetBlock1DWeights weights;
  weights.block1 =
      s3_causal_block1d_weights_from_state_dict(info.block1,
                                                tensors,
                                                prefix + "block1.",
                                                owner);
  const S3LinearStateDictWeights time_linear =
      matcha_linear_weights_from_state_dict(info.time_linear,
                                            tensors,
                                            prefix + "mlp.1.",
                                            owner);
  weights.time_linear_weight = time_linear.weight;
  weights.time_linear_bias = time_linear.bias;
  weights.block2 =
      s3_causal_block1d_weights_from_state_dict(info.block2,
                                                tensors,
                                                prefix + "block2.",
                                                owner);
  const S3Conv1dStateDictWeights res_conv =
      matcha_conv1d_weights_from_state_dict(info.res_conv,
                                            tensors,
                                            prefix + "res_conv.",
                                            owner);
  weights.res_conv_weight = res_conv.weight;
  weights.res_conv_bias = res_conv.bias;
  return weights;
}

MatchaBlock1DWeights matcha_block1d_weights_from_state_dict(
    const MatchaBlock1DInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.group_norm_channels <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  MatchaBlock1DWeights weights;
  const S3Conv1dStateDictWeights conv =
      matcha_conv1d_weights_from_state_dict(info.conv,
                                            tensors,
                                            prefix + "block.0.",
                                            owner);
  weights.conv_weight = conv.weight;
  weights.conv_bias = conv.bias;
  weights.group_norm_weight =
      require_named_tensor_values(tensors,
                                  prefix + "block.1.weight",
                                  {info.group_norm_channels},
                                  owner);
  weights.group_norm_bias =
      require_named_tensor_values(tensors,
                                  prefix + "block.1.bias",
                                  {info.group_norm_channels},
                                  owner);
  return weights;
}

MatchaResnetBlock1DWeights matcha_resnet_block1d_weights_from_state_dict(
    const MatchaResnetBlock1DInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.time_emb_dim <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  MatchaResnetBlock1DWeights weights;
  weights.block1 =
      matcha_block1d_weights_from_state_dict(info.block1,
                                             tensors,
                                             prefix + "block1.",
                                             owner);
  const S3LinearStateDictWeights time_linear =
      matcha_linear_weights_from_state_dict(info.time_linear,
                                            tensors,
                                            prefix + "mlp.1.",
                                            owner);
  weights.time_linear_weight = time_linear.weight;
  weights.time_linear_bias = time_linear.bias;
  weights.block2 =
      matcha_block1d_weights_from_state_dict(info.block2,
                                             tensors,
                                             prefix + "block2.",
                                             owner);
  const S3Conv1dStateDictWeights res_conv =
      matcha_conv1d_weights_from_state_dict(info.res_conv,
                                            tensors,
                                            prefix + "res_conv.",
                                            owner);
  weights.res_conv_weight = res_conv.weight;
  weights.res_conv_bias = res_conv.bias;
  return weights;
}

MatchaTimestepEmbeddingWeights matcha_timestep_embedding_weights_from_state_dict(
    const MatchaTimestepEmbeddingInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_channels <= 0 || info.time_embed_dim <= 0 ||
      info.time_embed_dim_out <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  MatchaTimestepEmbeddingWeights weights;
  const S3LinearStateDictWeights linear_1 =
      matcha_linear_weights_from_state_dict(info.linear_1,
                                            tensors,
                                            prefix + "linear_1.",
                                            owner);
  weights.linear_1_weight = linear_1.weight;
  weights.linear_1_bias = linear_1.bias;
  if (info.has_cond_proj) {
    const S3LinearStateDictWeights cond_proj =
        matcha_linear_weights_from_state_dict(info.cond_proj,
                                              tensors,
                                              prefix + "cond_proj.",
                                              owner);
    weights.cond_proj_weight = cond_proj.weight;
  }
  const S3LinearStateDictWeights linear_2 =
      matcha_linear_weights_from_state_dict(info.linear_2,
                                            tensors,
                                            prefix + "linear_2.",
                                            owner);
  weights.linear_2_weight = linear_2.weight;
  weights.linear_2_bias = linear_2.bias;
  return weights;
}

MatchaFeedForwardWeights matcha_feed_forward_weights_from_state_dict(
    const MatchaFeedForwardInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.inner_dim <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  MatchaFeedForwardWeights weights;
  int64_t proj_in_out = info.inner_dim;
  if (info.activation == MatchaFeedForwardActivationKind::Geglu) {
    proj_in_out = checked_mul_positive(
        info.inner_dim, 2, "Matcha feed-forward GEGLU projection is too large");
  }
  const MatchaLinearLayerInfo proj_in =
      matcha_linear_layer_info(info.dim, proj_in_out, true, false);
  const S3LinearStateDictWeights proj_in_weights =
      matcha_linear_weights_from_state_dict(proj_in,
                                            tensors,
                                            prefix + "net.0.proj.",
                                            owner);
  weights.proj_in_weight = proj_in_weights.weight;
  weights.proj_in_bias = proj_in_weights.bias;
  if (info.uses_snake_beta) {
    weights.snake_alpha =
        require_named_tensor_values(tensors,
                                    prefix + "net.0.alpha",
                                    {info.inner_dim},
                                    owner);
    weights.snake_beta =
        require_named_tensor_values(tensors,
                                    prefix + "net.0.beta",
                                    {info.inner_dim},
                                    owner);
  }
  const MatchaLinearLayerInfo proj_out =
      matcha_linear_layer_info(info.inner_dim, info.dim_out, true, false);
  const S3LinearStateDictWeights proj_out_weights =
      matcha_linear_weights_from_state_dict(proj_out,
                                            tensors,
                                            prefix + "net.2.",
                                            owner);
  weights.proj_out_weight = proj_out_weights.weight;
  weights.proj_out_bias = proj_out_weights.bias;
  return weights;
}

MatchaAttentionWeights matcha_attention_weights_from_state_dict(
    const MatchaAttentionInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.query_dim <= 0 || info.heads <= 0 || info.dim_head <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  if (info.cross_attention_dim < 0) {
    throw Error(std::string(owner) + " state_dict cross_attention_dim must be non-negative");
  }
  const int64_t inner_dim =
      checked_mul_positive(info.heads, info.dim_head,
                           "Matcha attention inner dim is too large");
  const int64_t context_dim =
      info.cross_attention_dim > 0 ? info.cross_attention_dim : info.query_dim;

  MatchaAttentionWeights weights;
  const S3LinearStateDictWeights to_q =
      matcha_linear_weights_from_state_dict(
          matcha_linear_layer_info(info.query_dim, inner_dim, info.bias, false),
          tensors,
          prefix + "to_q.",
          owner);
  weights.to_q_weight = to_q.weight;
  weights.to_q_bias = to_q.bias;
  const S3LinearStateDictWeights to_k =
      matcha_linear_weights_from_state_dict(
          matcha_linear_layer_info(context_dim, inner_dim, info.bias, false),
          tensors,
          prefix + "to_k.",
          owner);
  weights.to_k_weight = to_k.weight;
  weights.to_k_bias = to_k.bias;
  const S3LinearStateDictWeights to_v =
      matcha_linear_weights_from_state_dict(
          matcha_linear_layer_info(context_dim, inner_dim, info.bias, false),
          tensors,
          prefix + "to_v.",
          owner);
  weights.to_v_weight = to_v.weight;
  weights.to_v_bias = to_v.bias;
  const S3LinearStateDictWeights to_out =
      matcha_linear_weights_from_state_dict(
          matcha_linear_layer_info(inner_dim, info.query_dim, true, false),
          tensors,
          prefix + "to_out.0.",
          owner);
  weights.to_out_weight = to_out.weight;
  weights.to_out_bias = to_out.bias;
  return weights;
}

void matcha_layer_norm_weights_from_state_dict(
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    int64_t channels,
    bool elementwise_affine,
    const char* owner,
    std::vector<float>& weight,
    std::vector<float>& bias) {
  if (channels <= 0) {
    throw Error(std::string(owner) + " LayerNorm channels must be positive");
  }
  if (elementwise_affine) {
    weight =
        require_named_tensor_values(tensors, prefix + "weight", {channels}, owner);
    bias =
        require_named_tensor_values(tensors, prefix + "bias", {channels}, owner);
  } else {
    if (find_named_tensor(tensors, prefix + "weight") != nullptr ||
        find_named_tensor(tensors, prefix + "bias") != nullptr) {
      throw Error(std::string(owner) +
                  " LayerNorm affine tensor present for affine-free layer: " +
                  prefix);
    }
    weight.clear();
    bias.clear();
  }
}

MatchaTransformerBlockWeights matcha_transformer_block_weights_from_state_dict(
    const MatchaTransformerBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.dim <= 0 || info.num_attention_heads <= 0 || info.attention_head_dim <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  if (info.norm1 != MatchaTransformerNormKind::LayerNorm ||
      info.norm3 != MatchaTransformerNormKind::LayerNorm ||
      (info.has_norm2 && info.norm2 != MatchaTransformerNormKind::LayerNorm) ||
      info.use_ada_layer_norm || info.use_ada_layer_norm_zero) {
    throw Error(std::string(owner) +
                " state_dict loader currently supports layer_norm only");
  }

  MatchaTransformerBlockWeights weights;
  matcha_layer_norm_weights_from_state_dict(tensors,
                                            prefix + "norm1.",
                                            info.dim,
                                            info.norm_elementwise_affine,
                                            owner,
                                            weights.norm1_weight,
                                            weights.norm1_bias);
  weights.attn1 =
      matcha_attention_weights_from_state_dict(info.attn1,
                                               tensors,
                                               prefix + "attn1.",
                                               owner);
  if (info.has_attn2) {
    matcha_layer_norm_weights_from_state_dict(tensors,
                                              prefix + "norm2.",
                                              info.dim,
                                              info.norm_elementwise_affine,
                                              owner,
                                              weights.norm2_weight,
                                              weights.norm2_bias);
    weights.attn2 =
        matcha_attention_weights_from_state_dict(info.attn2,
                                                 tensors,
                                                 prefix + "attn2.",
                                                 owner);
  }
  matcha_layer_norm_weights_from_state_dict(tensors,
                                            prefix + "norm3.",
                                            info.dim,
                                            info.norm_elementwise_affine,
                                            owner,
                                            weights.norm3_weight,
                                            weights.norm3_bias);
  weights.feed_forward =
      matcha_feed_forward_weights_from_state_dict(info.feed_forward,
                                                  tensors,
                                                  prefix + "ff.",
                                                  owner);
  return weights;
}

S3ConditionalDecoderStageWeights s3_conditional_decoder_stage_weights_from_state_dict(
    const S3ConditionalDecoderStageInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.block_count < 0) {
    throw Error(std::string(owner) + " state_dict block_count must be non-negative");
  }

  S3ConditionalDecoderStageWeights weights;
  if (info.uses_causal_resnet) {
    weights.causal_resnet =
        s3_causal_resnet_block1d_weights_from_state_dict(info.causal_resnet,
                                                         tensors,
                                                         prefix + "0.",
                                                         owner);
  } else {
    weights.resnet =
        matcha_resnet_block1d_weights_from_state_dict(info.resnet,
                                                      tensors,
                                                      prefix + "0.",
                                                      owner);
  }

  weights.blocks.reserve(static_cast<size_t>(info.block_count));
  for (int64_t i = 0; i < info.block_count; ++i) {
    weights.blocks.push_back(
        matcha_transformer_block_weights_from_state_dict(
            info.transformer_block,
            tensors,
            prefix + "1." + std::to_string(i) + ".",
            owner));
  }

  if (info.sampling != MatchaDecoderSamplingKind::None) {
    if (!info.sampling_conv.uses_convolution && !info.uses_causal_sampling_conv) {
      throw Error(std::string(owner) + " state_dict sampler has no convolution");
    }
    S3Conv1dStateDictWeights sampling;
    if (info.uses_causal_sampling_conv) {
      sampling =
          s3_causal_conv1d_weights_from_state_dict(info.causal_sampling_conv,
                                                   tensors,
                                                   prefix + "2.",
                                                   owner);
    } else {
      const MatchaConv1dLayerInfo sampling_conv = matcha_conv1d_layer_info(
          info.resnet_output_channels,
          info.resnet_output_channels,
          info.sampling_conv.kernel_size,
          info.sampling_conv.stride,
          info.sampling_conv.padding,
          info.sampling_conv.transposed,
          false,
          true);
      const std::string sampling_prefix =
          (info.sampling == MatchaDecoderSamplingKind::Downsample ||
           info.sampling == MatchaDecoderSamplingKind::Upsample)
              ? prefix + "2.conv."
              : prefix + "2.";
      sampling = matcha_conv1d_weights_from_state_dict(sampling_conv,
                                                       tensors,
                                                       sampling_prefix,
                                                       owner);
    }
    weights.sampling_weight = sampling.weight;
    weights.sampling_bias = sampling.bias;
  }

  return weights;
}

uint64_t read_le_u64(const unsigned char* data) {
  uint64_t value = 0;
  for (int i = 7; i >= 0; --i) {
    value <<= 8;
    value |= static_cast<uint64_t>(data[i]);
  }
  return value;
}

uint32_t read_le_u32(const unsigned char* data) {
  uint32_t value = 0;
  for (int i = 3; i >= 0; --i) {
    value <<= 8;
    value |= static_cast<uint32_t>(data[i]);
  }
  return value;
}

uint16_t read_le_u16(const unsigned char* data) {
  return static_cast<uint16_t>(data[0]) |
         static_cast<uint16_t>(static_cast<uint16_t>(data[1]) << 8);
}

float float32_from_le(const unsigned char* data) {
  const uint32_t bits = read_le_u32(data);
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

double float64_from_le(const unsigned char* data) {
  uint64_t bits = 0;
  for (int i = 7; i >= 0; --i) {
    bits <<= 8;
    bits |= static_cast<uint64_t>(data[i]);
  }
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

int16_t int16_from_le(const unsigned char* data) {
  const uint16_t bits = read_le_u16(data);
  int16_t value = 0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

int32_t int32_from_le(const unsigned char* data) {
  const uint32_t bits = read_le_u32(data);
  int32_t value = 0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

int64_t int64_from_le(const unsigned char* data) {
  const uint64_t bits = read_le_u64(data);
  int64_t value = 0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float float16_to_float(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exp = static_cast<uint32_t>((bits >> 10) & 0x1fu);
  const uint32_t mant = static_cast<uint32_t>(bits & 0x03ffu);
  uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int shift = 0;
      uint32_t normalized = mant;
      while ((normalized & 0x0400u) == 0) {
        normalized <<= 1;
        ++shift;
      }
      normalized &= 0x03ffu;
      const uint32_t out_exp = static_cast<uint32_t>(127 - 15 - shift);
      out = sign | (out_exp << 23) | (normalized << 13);
    }
  } else if (exp == 0x1fu) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

float bfloat16_to_float(uint16_t bits) {
  const uint32_t out = static_cast<uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &out, sizeof(value));
  return value;
}

std::vector<unsigned char> read_binary_file(const std::string& path,
                                            const char* owner) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw Error(std::string("failed to open ") + owner + " file: " + path);
  }
  return std::vector<unsigned char>((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
}

bool ends_with_string(const std::string& value, const std::string& suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

struct ZipEntryView {
  std::string name;
  uint16_t compression_method = 0;
  size_t compressed_size = 0;
  size_t uncompressed_size = 0;
  size_t local_header_offset = 0;
};

struct ZipCentralDirectoryInfo {
  size_t entry_count = 0;
  size_t size = 0;
  size_t offset = 0;
};

size_t checked_zip_size(uint64_t value,
                        const std::string& path,
                        const char* owner) {
  if (value > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw Error(std::string(owner) + " is too large: " + path);
  }
  return static_cast<size_t>(value);
}

uint64_t read_zip64_extra_field_value(const unsigned char* data,
                                      size_t data_size,
                                      size_t& pos,
                                      const std::string& entry_name) {
  if (data_size - pos < 8) {
    throw Error("PyTorch checkpoint ZIP64 extra field is truncated: " + entry_name);
  }
  const uint64_t value = read_le_u64(data + pos);
  pos += 8;
  return value;
}

void apply_zip64_central_extra(ZipEntryView& entry,
                               uint32_t compressed_size_u32,
                               uint32_t uncompressed_size_u32,
                               uint32_t local_header_offset_u32,
                               uint16_t disk_start_u16,
                               const unsigned char* extra,
                               size_t extra_len,
                               const std::string& path) {
  const bool needs_uncompressed = uncompressed_size_u32 == 0xffffffffu;
  const bool needs_compressed = compressed_size_u32 == 0xffffffffu;
  const bool needs_offset = local_header_offset_u32 == 0xffffffffu;
  const bool needs_disk = disk_start_u16 == 0xffffu;
  if (!needs_uncompressed && !needs_compressed && !needs_offset && !needs_disk) {
    return;
  }

  bool found_zip64 = false;
  size_t cursor = 0;
  while (cursor + 4 <= extra_len) {
    const uint16_t header_id = read_le_u16(extra + cursor);
    const uint16_t data_size = read_le_u16(extra + cursor + 2);
    cursor += 4;
    if (data_size > extra_len - cursor) {
      throw Error("PyTorch checkpoint ZIP central extra field exceeds entry: " +
                  entry.name);
    }
    if (header_id == 0x0001u) {
      found_zip64 = true;
      size_t pos = 0;
      if (needs_uncompressed) {
        entry.uncompressed_size = checked_zip_size(
            read_zip64_extra_field_value(extra + cursor,
                                         data_size,
                                         pos,
                                         entry.name),
            path,
            "PyTorch checkpoint ZIP64 uncompressed size");
      }
      if (needs_compressed) {
        entry.compressed_size = checked_zip_size(
            read_zip64_extra_field_value(extra + cursor,
                                         data_size,
                                         pos,
                                         entry.name),
            path,
            "PyTorch checkpoint ZIP64 compressed size");
      }
      if (needs_offset) {
        entry.local_header_offset = checked_zip_size(
            read_zip64_extra_field_value(extra + cursor,
                                         data_size,
                                         pos,
                                         entry.name),
            path,
            "PyTorch checkpoint ZIP64 local header offset");
      }
      if (needs_disk) {
        if (data_size - pos < 4) {
          throw Error("PyTorch checkpoint ZIP64 disk field is truncated: " +
                      entry.name);
        }
        if (read_le_u32(extra + cursor + pos) != 0) {
          throw Error("multi-disk PyTorch checkpoint ZIP archives are not supported: " +
                      path);
        }
      }
      break;
    }
    cursor += data_size;
  }
  if (!found_zip64) {
    throw Error("PyTorch checkpoint ZIP64 central extra field is missing: " +
                entry.name);
  }
}

ZipCentralDirectoryInfo read_zip64_central_directory_info(
    const std::vector<unsigned char>& bytes,
    size_t eocd,
    const std::string& path) {
  if (eocd < 20 || read_le_u32(bytes.data() + eocd - 20) != 0x07064b50u) {
    throw Error("PyTorch checkpoint ZIP64 locator not found: " + path);
  }
  const size_t locator = eocd - 20;
  const uint32_t zip64_eocd_disk = read_le_u32(bytes.data() + locator + 4);
  const uint64_t zip64_eocd_offset_u64 = read_le_u64(bytes.data() + locator + 8);
  const uint32_t total_disks = read_le_u32(bytes.data() + locator + 16);
  if (zip64_eocd_disk != 0 || total_disks != 1) {
    throw Error("multi-disk PyTorch checkpoint ZIP archives are not supported: " +
                path);
  }
  const size_t zip64_eocd_offset = checked_zip_size(
      zip64_eocd_offset_u64, path, "PyTorch checkpoint ZIP64 EOCD offset");
  if (zip64_eocd_offset > bytes.size() || bytes.size() - zip64_eocd_offset < 56 ||
      read_le_u32(bytes.data() + zip64_eocd_offset) != 0x06064b50u) {
    throw Error("PyTorch checkpoint ZIP64 EOCD is invalid: " + path);
  }
  const uint64_t zip64_record_size = read_le_u64(bytes.data() + zip64_eocd_offset + 4);
  if (zip64_record_size < 44 ||
      zip64_record_size > static_cast<uint64_t>(bytes.size() - zip64_eocd_offset - 12)) {
    throw Error("PyTorch checkpoint ZIP64 EOCD size is invalid: " + path);
  }
  const uint32_t disk_number = read_le_u32(bytes.data() + zip64_eocd_offset + 16);
  const uint32_t central_disk = read_le_u32(bytes.data() + zip64_eocd_offset + 20);
  if (disk_number != 0 || central_disk != 0) {
    throw Error("multi-disk PyTorch checkpoint ZIP archives are not supported: " +
                path);
  }
  const uint64_t entries_on_disk = read_le_u64(bytes.data() + zip64_eocd_offset + 24);
  const uint64_t entries_total = read_le_u64(bytes.data() + zip64_eocd_offset + 32);
  if (entries_on_disk != entries_total) {
    throw Error("multi-disk PyTorch checkpoint ZIP archives are not supported: " +
                path);
  }
  ZipCentralDirectoryInfo info;
  info.entry_count = checked_zip_size(
      entries_total, path, "PyTorch checkpoint ZIP64 entry count");
  info.size = checked_zip_size(
      read_le_u64(bytes.data() + zip64_eocd_offset + 40),
      path,
      "PyTorch checkpoint ZIP64 central directory size");
  info.offset = checked_zip_size(
      read_le_u64(bytes.data() + zip64_eocd_offset + 48),
      path,
      "PyTorch checkpoint ZIP64 central directory offset");
  return info;
}

std::vector<ZipEntryView> parse_zip_entries(
    const std::vector<unsigned char>& bytes,
    const std::string& path) {
  if (bytes.size() < 22) {
    throw Error("PyTorch checkpoint ZIP is too small: " + path);
  }
  const size_t min_eocd = 22;
  const size_t max_comment = 65535;
  const size_t search_start =
      bytes.size() > min_eocd + max_comment ? bytes.size() - min_eocd - max_comment : 0;
  size_t eocd = std::numeric_limits<size_t>::max();
  for (size_t i = bytes.size() - min_eocd + 1; i-- > search_start;) {
    if (read_le_u32(bytes.data() + i) == 0x06054b50u) {
      eocd = i;
      break;
    }
    if (i == 0) {
      break;
    }
  }
  if (eocd == std::numeric_limits<size_t>::max()) {
    throw Error("PyTorch checkpoint ZIP end-of-central-directory not found: " + path);
  }
  if (eocd + min_eocd > bytes.size()) {
    throw Error("PyTorch checkpoint ZIP end-of-central-directory is truncated: " + path);
  }
  const uint16_t disk_number = read_le_u16(bytes.data() + eocd + 4);
  const uint16_t central_disk = read_le_u16(bytes.data() + eocd + 6);
  if (disk_number != 0 || central_disk != 0) {
    throw Error("multi-disk PyTorch checkpoint ZIP archives are not supported: " + path);
  }
  const uint16_t entry_count = read_le_u16(bytes.data() + eocd + 10);
  const uint32_t central_size_u32 = read_le_u32(bytes.data() + eocd + 12);
  const uint32_t central_offset_u32 = read_le_u32(bytes.data() + eocd + 16);
  ZipCentralDirectoryInfo central;
  if (entry_count == 0xffffu || central_size_u32 == 0xffffffffu ||
      central_offset_u32 == 0xffffffffu) {
    central = read_zip64_central_directory_info(bytes, eocd, path);
  } else {
    central.entry_count = static_cast<size_t>(entry_count);
    central.size = static_cast<size_t>(central_size_u32);
    central.offset = static_cast<size_t>(central_offset_u32);
  }
  if (central.offset > bytes.size() || central.size > bytes.size() - central.offset) {
    throw Error("PyTorch checkpoint ZIP central directory exceeds file size: " + path);
  }

  std::vector<ZipEntryView> entries;
  size_t cursor = central.offset;
  for (size_t i = 0; i < central.entry_count; ++i) {
    if (cursor + 46 > bytes.size() ||
        read_le_u32(bytes.data() + cursor) != 0x02014b50u) {
      throw Error("PyTorch checkpoint ZIP central directory entry is invalid: " + path);
    }
    ZipEntryView entry;
    entry.compression_method = read_le_u16(bytes.data() + cursor + 10);
    const uint32_t compressed_size_u32 = read_le_u32(bytes.data() + cursor + 20);
    const uint32_t uncompressed_size_u32 = read_le_u32(bytes.data() + cursor + 24);
    entry.compressed_size = static_cast<size_t>(compressed_size_u32);
    entry.uncompressed_size = static_cast<size_t>(uncompressed_size_u32);
    const uint16_t name_len = read_le_u16(bytes.data() + cursor + 28);
    const uint16_t extra_len = read_le_u16(bytes.data() + cursor + 30);
    const uint16_t comment_len = read_le_u16(bytes.data() + cursor + 32);
    const uint16_t disk_start = read_le_u16(bytes.data() + cursor + 34);
    const uint32_t local_header_offset_u32 = read_le_u32(bytes.data() + cursor + 42);
    entry.local_header_offset = static_cast<size_t>(local_header_offset_u32);
    const size_t name_offset = cursor + 46;
    if (name_offset > bytes.size() || name_len > bytes.size() - name_offset) {
      throw Error("PyTorch checkpoint ZIP entry name exceeds file size: " + path);
    }
    const size_t extra_offset = name_offset + name_len;
    if (extra_offset > bytes.size() || extra_len > bytes.size() - extra_offset) {
      throw Error("PyTorch checkpoint ZIP entry extra field exceeds file size: " +
                  path);
    }
    const size_t comment_offset = extra_offset + extra_len;
    if (comment_offset > bytes.size() || comment_len > bytes.size() - comment_offset) {
      throw Error("PyTorch checkpoint ZIP entry comment exceeds file size: " + path);
    }
    entry.name.assign(reinterpret_cast<const char*>(bytes.data() + name_offset),
                      name_len);
    if (disk_start != 0 && disk_start != 0xffffu) {
      throw Error("multi-disk PyTorch checkpoint ZIP archives are not supported: " +
                  path);
    }
    apply_zip64_central_extra(entry,
                              compressed_size_u32,
                              uncompressed_size_u32,
                              local_header_offset_u32,
                              disk_start,
                              bytes.data() + extra_offset,
                              extra_len,
                              path);
    entries.push_back(std::move(entry));
    const size_t advance =
        static_cast<size_t>(46) + name_len + extra_len + comment_len;
    if (advance > bytes.size() - cursor) {
      throw Error("PyTorch checkpoint ZIP central directory entry exceeds file size: " +
                  path);
    }
    cursor += advance;
  }
  return entries;
}

std::vector<unsigned char> inflate_zip_deflate_payload(
    const unsigned char* compressed,
    size_t compressed_size,
    size_t uncompressed_size,
    const std::string& entry_name) {
#if defined(CHATTERBOXCPP_WITH_ZLIB)
  std::vector<unsigned char> output(uncompressed_size);
  if (compressed_size == 0 && uncompressed_size == 0) {
    return output;
  }
  z_stream stream{};
  int status = inflateInit2(&stream, -MAX_WBITS);
  if (status != Z_OK) {
    throw Error("failed to initialize deflate reader for PyTorch checkpoint ZIP entry: " +
                entry_name);
  }

  size_t input_pos = 0;
  size_t output_pos = 0;
  while (status != Z_STREAM_END) {
    if (stream.avail_in == 0 && input_pos < compressed_size) {
      const size_t chunk =
          std::min(compressed_size - input_pos,
                   static_cast<size_t>(std::numeric_limits<uInt>::max()));
      stream.next_in =
          const_cast<Bytef*>(reinterpret_cast<const Bytef*>(compressed + input_pos));
      stream.avail_in = static_cast<uInt>(chunk);
      input_pos += chunk;
    }
    if (stream.avail_out == 0 && output_pos < output.size()) {
      const size_t chunk =
          std::min(output.size() - output_pos,
                   static_cast<size_t>(std::numeric_limits<uInt>::max()));
      stream.next_out = reinterpret_cast<Bytef*>(output.data() + output_pos);
      stream.avail_out = static_cast<uInt>(chunk);
      output_pos += chunk;
    }
    const uInt before_in = stream.avail_in;
    const uInt before_out = stream.avail_out;
    status = inflate(&stream, Z_NO_FLUSH);
    if (status == Z_STREAM_END) {
      break;
    }
    if (status != Z_OK) {
      inflateEnd(&stream);
      throw Error("failed to inflate PyTorch checkpoint ZIP entry: " + entry_name);
    }
    if (before_in == stream.avail_in && before_out == stream.avail_out) {
      inflateEnd(&stream);
      throw Error("deflated PyTorch checkpoint ZIP entry made no progress: " +
                  entry_name);
    }
  }
  const uint64_t total_in = stream.total_in;
  const uint64_t total_out = stream.total_out;
  inflateEnd(&stream);
  if (total_in != compressed_size || total_out != uncompressed_size) {
    throw Error("deflated PyTorch checkpoint ZIP entry size mismatch: " + entry_name);
  }
  return output;
#else
  (void)compressed;
  (void)compressed_size;
  (void)uncompressed_size;
  throw Error("deflated PyTorch checkpoint ZIP entries require zlib support: " +
              entry_name);
#endif
}

std::vector<unsigned char> zip_entry_payload(
    const std::vector<unsigned char>& bytes,
    const std::vector<ZipEntryView>& entries,
    const std::string& suffix,
    const std::string& path) {
  const ZipEntryView* match = nullptr;
  for (const ZipEntryView& entry : entries) {
    if (entry.name == suffix || ends_with_string(entry.name, "/" + suffix)) {
      if (match != nullptr) {
        throw Error("PyTorch checkpoint ZIP contains multiple entries ending in: " +
                    suffix);
      }
      match = &entry;
    }
  }
  if (match == nullptr) {
    throw Error("PyTorch checkpoint ZIP missing entry: " + suffix + " in " + path);
  }
  if (match->local_header_offset > bytes.size() ||
      bytes.size() - match->local_header_offset < 30 ||
      read_le_u32(bytes.data() + match->local_header_offset) != 0x04034b50u) {
    throw Error("PyTorch checkpoint ZIP local entry header is invalid: " + match->name);
  }
  const size_t local = match->local_header_offset;
  const uint16_t name_len = read_le_u16(bytes.data() + local + 26);
  const uint16_t extra_len = read_le_u16(bytes.data() + local + 28);
  const size_t data_offset = local + 30 + name_len + extra_len;
  if (data_offset > bytes.size() ||
      match->compressed_size > bytes.size() - data_offset) {
    throw Error("PyTorch checkpoint ZIP entry payload exceeds file size: " +
                match->name);
  }
  const unsigned char* payload = bytes.data() + data_offset;
  if (match->compression_method == 0) {
    if (match->compressed_size != match->uncompressed_size) {
      throw Error("PyTorch checkpoint ZIP stored entry size mismatch: " +
                  match->name);
    }
    return std::vector<unsigned char>(
        bytes.begin() + static_cast<ptrdiff_t>(data_offset),
        bytes.begin() +
            static_cast<ptrdiff_t>(data_offset + match->uncompressed_size));
  }
  if (match->compression_method == 8) {
    return inflate_zip_deflate_payload(payload,
                                       match->compressed_size,
                                       match->uncompressed_size,
                                       match->name);
  }
  throw Error("unsupported PyTorch checkpoint ZIP compression method " +
              std::to_string(match->compression_method) + ": " + match->name);
}

struct TorchStorageRef {
  std::string storage_type;
  std::string key;
  int64_t size = 0;
};

struct TorchTensorSpec {
  TorchStorageRef storage;
  int64_t storage_offset = 0;
  std::vector<int64_t> shape;
  std::vector<int64_t> stride;
};

struct TorchStateDictItem {
  std::string name;
  TorchTensorSpec tensor;
};

struct PickleValue {
  enum class Kind {
    Mark,
    None,
    String,
    Int,
    Bool,
    Global,
    Tuple,
    Dict,
    StorageRef,
    Tensor,
  };

  Kind kind = Kind::None;
  std::string text;
  int64_t integer = 0;
  bool boolean = false;
  std::vector<PickleValue> items;
  std::vector<TorchStateDictItem> state_items;
  std::vector<std::pair<std::string, PickleValue>> dict_items;
  TorchStorageRef storage;
  TorchTensorSpec tensor;
};

PickleValue pickle_string(std::string value) {
  PickleValue out;
  out.kind = PickleValue::Kind::String;
  out.text = std::move(value);
  return out;
}

PickleValue pickle_int(int64_t value) {
  PickleValue out;
  out.kind = PickleValue::Kind::Int;
  out.integer = value;
  return out;
}

PickleValue pickle_global(std::string value) {
  PickleValue out;
  out.kind = PickleValue::Kind::Global;
  out.text = std::move(value);
  return out;
}

PickleValue pickle_tuple(std::vector<PickleValue> values) {
  PickleValue out;
  out.kind = PickleValue::Kind::Tuple;
  out.items = std::move(values);
  return out;
}

PickleValue pickle_dict() {
  PickleValue out;
  out.kind = PickleValue::Kind::Dict;
  return out;
}

int64_t pickle_as_int(const PickleValue& value, const char* owner) {
  if (value.kind != PickleValue::Kind::Int) {
    throw Error(std::string(owner) + " must be an integer");
  }
  return value.integer;
}

std::string pickle_as_string(const PickleValue& value, const char* owner) {
  if (value.kind != PickleValue::Kind::String) {
    throw Error(std::string(owner) + " must be a string");
  }
  return value.text;
}

std::vector<int64_t> pickle_tuple_as_ints(const PickleValue& value,
                                          const char* owner) {
  if (value.kind != PickleValue::Kind::Tuple) {
    throw Error(std::string(owner) + " must be a tuple");
  }
  std::vector<int64_t> values;
  values.reserve(value.items.size());
  for (const PickleValue& item : value.items) {
    values.push_back(pickle_as_int(item, owner));
  }
  return values;
}

TorchStorageRef pickle_storage_ref_from_persistent_id(const PickleValue& value) {
  if (value.kind != PickleValue::Kind::Tuple || value.items.size() < 5) {
    throw Error("PyTorch checkpoint persistent storage id must be a tuple");
  }
  if (pickle_as_string(value.items.at(0), "PyTorch checkpoint storage tag") !=
      "storage") {
    throw Error("PyTorch checkpoint persistent id is not a storage reference");
  }
  if (value.items.at(1).kind != PickleValue::Kind::Global) {
    throw Error("PyTorch checkpoint storage type must be a global");
  }
  const std::string global = value.items.at(1).text;
  const std::string torch_prefix = "torch ";
  if (!ends_with_string(global, "Storage") ||
      global.compare(0, torch_prefix.size(), torch_prefix) != 0) {
    throw Error("unsupported PyTorch checkpoint storage type: " + global);
  }
  TorchStorageRef ref;
  ref.storage_type = global.substr(torch_prefix.size());
  ref.key = pickle_as_string(value.items.at(2),
                             "PyTorch checkpoint storage key");
  ref.size = pickle_as_int(value.items.at(4),
                           "PyTorch checkpoint storage size");
  if (ref.size <= 0) {
    throw Error("PyTorch checkpoint storage size must be positive: " + ref.key);
  }
  return ref;
}

TorchTensorSpec pickle_tensor_from_reduce(const PickleValue& args) {
  if (args.kind != PickleValue::Kind::Tuple || args.items.size() < 4) {
    throw Error("PyTorch checkpoint tensor rebuild args are invalid");
  }
  if (args.items.at(0).kind != PickleValue::Kind::StorageRef) {
    throw Error("PyTorch checkpoint tensor storage arg is invalid");
  }
  TorchTensorSpec spec;
  spec.storage = args.items.at(0).storage;
  spec.storage_offset =
      pickle_as_int(args.items.at(1), "PyTorch checkpoint tensor storage offset");
  if (spec.storage_offset < 0) {
    throw Error("PyTorch checkpoint tensor storage offset must be non-negative");
  }
  spec.shape = pickle_tuple_as_ints(args.items.at(2),
                                    "PyTorch checkpoint tensor shape");
  spec.stride = pickle_tuple_as_ints(args.items.at(3),
                                     "PyTorch checkpoint tensor stride");
  if (spec.shape.size() != spec.stride.size()) {
    throw Error("PyTorch checkpoint tensor shape/stride rank mismatch");
  }
  for (const int64_t dim : spec.shape) {
    if (dim <= 0) {
      throw Error("PyTorch checkpoint tensor shape dimensions must be positive");
    }
  }
  for (const int64_t stride : spec.stride) {
    if (stride <= 0) {
      throw Error("PyTorch checkpoint tensor strides must be positive");
    }
  }
  return spec;
}

int64_t torch_tensor_element_count(const std::vector<int64_t>& shape) {
  if (shape.empty()) {
    return 1;
  }
  return checked_shape_count(shape, "PyTorch checkpoint tensor shape is too large");
}

class TorchPickleStateDictParser {
 public:
  explicit TorchPickleStateDictParser(const std::vector<unsigned char>& data)
      : data_(data) {}

  std::vector<TorchStateDictItem> parse() {
    return parse_impl(false);
  }

  std::vector<TorchStateDictItem> parse_flat() {
    return parse_impl(true);
  }

 private:
  std::vector<TorchStateDictItem> parse_impl(bool flatten) {
    while (pos_ < data_.size()) {
      const unsigned char op = read_u8();
      switch (op) {
        case 0x80:  // PROTO
          (void)read_u8();
          break;
        case 0x95:  // FRAME
          skip(8);
          break;
        case '}':  // EMPTY_DICT
          stack_.push_back(pickle_dict());
          break;
        case ')':  // EMPTY_TUPLE
          stack_.push_back(pickle_tuple({}));
          break;
        case '(':
          {
            PickleValue value;
            value.kind = PickleValue::Kind::Mark;
            stack_.push_back(std::move(value));
          }
          break;
        case 'X':
          stack_.push_back(pickle_string(read_string(read_u32())));
          break;
        case 0x8c:  // SHORT_BINUNICODE
          stack_.push_back(pickle_string(read_string(read_u8())));
          break;
        case 'c':
          {
            const std::string module = read_line();
            const std::string name = read_line();
            stack_.push_back(pickle_global(module + " " + name));
          }
          break;
        case 0x93:  // STACK_GLOBAL
          handle_stack_global();
          break;
        case 'q':  // BINPUT
          memo_set(read_u8());
          break;
        case 'r':  // LONG_BINPUT
          memo_set(read_u32());
          break;
        case 'h':  // BINGET
          memo_get(read_u8());
          break;
        case 'j':  // LONG_BINGET
          memo_get(read_u32());
          break;
        case 0x94:  // MEMOIZE
          if (stack_.empty()) {
            throw Error("PyTorch checkpoint pickle MEMOIZE stack underflow");
          }
          memo_.push_back(stack_.back());
          break;
        case 'K':  // BININT1
          stack_.push_back(pickle_int(read_u8()));
          break;
        case 'M':  // BININT2
          stack_.push_back(pickle_int(read_u16()));
          break;
        case 'J': {  // BININT
          const uint32_t raw = read_u32();
          int32_t signed_value = 0;
          std::memcpy(&signed_value, &raw, sizeof(signed_value));
          stack_.push_back(pickle_int(signed_value));
          break;
        }
        case 0x8a:  // LONG1
          stack_.push_back(pickle_int(read_long1()));
          break;
        case 0x85:  // TUPLE1
          make_fixed_tuple(1);
          break;
        case 0x86:  // TUPLE2
          make_fixed_tuple(2);
          break;
        case 0x87:  // TUPLE3
          make_fixed_tuple(3);
          break;
        case 't':  // TUPLE
          make_mark_tuple();
          break;
        case 'Q':  // BINPERSID
          handle_binpersid();
          break;
        case 'R':  // REDUCE
          handle_reduce();
          break;
        case 'b':  // BUILD
          handle_build();
          break;
        case 0x89: {  // NEWFALSE
          PickleValue value;
          value.kind = PickleValue::Kind::Bool;
          value.boolean = false;
          stack_.push_back(value);
          break;
        }
        case 0x88: {  // NEWTRUE
          PickleValue value;
          value.kind = PickleValue::Kind::Bool;
          value.boolean = true;
          stack_.push_back(value);
          break;
        }
        case 'N': {
          PickleValue value;
          value.kind = PickleValue::Kind::None;
          stack_.push_back(value);
          break;
        }
        case 'u':  // SETITEMS
          handle_setitems();
          break;
        case 's':  // SETITEM
          handle_setitem();
          break;
        case '.':  // STOP
          return flatten ? finish_flat() : finish();
        default:
          throw Error("unsupported PyTorch checkpoint pickle opcode: " +
                      std::to_string(static_cast<int>(op)));
      }
    }
    throw Error("PyTorch checkpoint pickle ended without STOP");
  }

  unsigned char read_u8() {
    if (pos_ >= data_.size()) {
      throw Error("PyTorch checkpoint pickle is truncated");
    }
    return data_.at(pos_++);
  }

  uint16_t read_u16() {
    if (data_.size() - pos_ < 2) {
      throw Error("PyTorch checkpoint pickle is truncated");
    }
    const uint16_t out = read_le_u16(data_.data() + pos_);
    pos_ += 2;
    return out;
  }

  uint32_t read_u32() {
    if (data_.size() - pos_ < 4) {
      throw Error("PyTorch checkpoint pickle is truncated");
    }
    const uint32_t out = read_le_u32(data_.data() + pos_);
    pos_ += 4;
    return out;
  }

  void skip(size_t count) {
    if (count > data_.size() - pos_) {
      throw Error("PyTorch checkpoint pickle is truncated");
    }
    pos_ += count;
  }

  std::string read_string(size_t size) {
    if (size > data_.size() - pos_) {
      throw Error("PyTorch checkpoint pickle string exceeds file size");
    }
    std::string out(reinterpret_cast<const char*>(data_.data() + pos_), size);
    pos_ += size;
    return out;
  }

  std::string read_line() {
    const size_t start = pos_;
    while (pos_ < data_.size() && data_.at(pos_) != '\n') {
      ++pos_;
    }
    if (pos_ >= data_.size()) {
      throw Error("PyTorch checkpoint pickle line is unterminated");
    }
    std::string out(reinterpret_cast<const char*>(data_.data() + start),
                    pos_ - start);
    ++pos_;
    return out;
  }

  int64_t read_long1() {
    const size_t size = read_u8();
    if (size == 0 || size > 8 || size > data_.size() - pos_) {
      throw Error("unsupported PyTorch checkpoint pickle LONG1 integer");
    }
    uint64_t raw = 0;
    for (size_t i = 0; i < size; ++i) {
      raw |= static_cast<uint64_t>(data_.at(pos_ + i)) << (8 * i);
    }
    const bool negative = (data_.at(pos_ + size - 1) & 0x80u) != 0;
    pos_ += size;
    if (!negative) {
      if (raw > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw Error("PyTorch checkpoint pickle LONG1 integer is too large");
      }
      return static_cast<int64_t>(raw);
    }
    if (size < 8) {
      raw |= (~uint64_t{0}) << (8 * size);
    }
    int64_t signed_value = 0;
    std::memcpy(&signed_value, &raw, sizeof(signed_value));
    return signed_value;
  }

  void memo_set(size_t index) {
    if (stack_.empty()) {
      throw Error("PyTorch checkpoint pickle memo stack underflow");
    }
    if (index >= memo_.size()) {
      memo_.resize(index + 1);
    }
    memo_.at(index) = stack_.back();
  }

  void memo_get(size_t index) {
    if (index >= memo_.size()) {
      throw Error("PyTorch checkpoint pickle memo index out of range");
    }
    stack_.push_back(memo_.at(index));
  }

  PickleValue pop() {
    if (stack_.empty()) {
      throw Error("PyTorch checkpoint pickle stack underflow");
    }
    PickleValue value = std::move(stack_.back());
    stack_.pop_back();
    return value;
  }

  size_t last_mark_index() const {
    for (size_t i = stack_.size(); i-- > 0;) {
      if (stack_.at(i).kind == PickleValue::Kind::Mark) {
        return i;
      }
    }
    throw Error("PyTorch checkpoint pickle mark not found");
  }

  void handle_stack_global() {
    const PickleValue name = pop();
    const PickleValue module = pop();
    stack_.push_back(pickle_global(pickle_as_string(module, "STACK_GLOBAL module") +
                                   " " +
                                   pickle_as_string(name, "STACK_GLOBAL name")));
  }

  void make_fixed_tuple(size_t count) {
    if (stack_.size() < count) {
      throw Error("PyTorch checkpoint pickle tuple stack underflow");
    }
    std::vector<PickleValue> values(count);
    for (size_t i = 0; i < count; ++i) {
      values.at(count - 1 - i) = pop();
    }
    stack_.push_back(pickle_tuple(std::move(values)));
  }

  void make_mark_tuple() {
    const size_t mark = last_mark_index();
    std::vector<PickleValue> values;
    values.reserve(stack_.size() - mark - 1);
    for (size_t i = mark + 1; i < stack_.size(); ++i) {
      values.push_back(std::move(stack_.at(i)));
    }
    stack_.erase(stack_.begin() + static_cast<ptrdiff_t>(mark), stack_.end());
    stack_.push_back(pickle_tuple(std::move(values)));
  }

  void handle_binpersid() {
    PickleValue pid = pop();
    PickleValue value;
    value.kind = PickleValue::Kind::StorageRef;
    value.storage = pickle_storage_ref_from_persistent_id(pid);
    stack_.push_back(std::move(value));
  }

  void handle_reduce() {
    const PickleValue args = pop();
    const PickleValue callable = pop();
    if (callable.kind != PickleValue::Kind::Global) {
      throw Error("PyTorch checkpoint pickle REDUCE callable must be a global");
    }
    if (callable.text == "collections OrderedDict") {
      stack_.push_back(pickle_dict());
      return;
    }
    if (callable.text == "torch._utils _rebuild_tensor_v2" ||
        callable.text == "torch._utils _rebuild_tensor") {
      PickleValue value;
      value.kind = PickleValue::Kind::Tensor;
      value.tensor = pickle_tensor_from_reduce(args);
      stack_.push_back(std::move(value));
      return;
    }
    if (callable.text == "torch._utils _rebuild_parameter" ||
        callable.text == "torch._utils _rebuild_parameter_with_state") {
      if (args.kind != PickleValue::Kind::Tuple || args.items.empty() ||
          args.items.at(0).kind != PickleValue::Kind::Tensor) {
        throw Error("PyTorch checkpoint parameter rebuild args are invalid");
      }
      stack_.push_back(args.items.at(0));
      return;
    }
    throw Error("unsupported PyTorch checkpoint pickle REDUCE callable: " +
                callable.text);
  }

  void handle_build() {
    const PickleValue state = pop();
    if (stack_.empty()) {
      throw Error("PyTorch checkpoint pickle BUILD target stack underflow");
    }
    if (stack_.back().kind != PickleValue::Kind::Dict) {
      throw Error("PyTorch checkpoint pickle BUILD target must be a dict");
    }
    if (state.kind != PickleValue::Kind::Dict &&
        state.kind != PickleValue::Kind::None) {
      throw Error("PyTorch checkpoint pickle BUILD state must be a dict");
    }
    // PyTorch state_dict OrderedDict objects carry Python-side metadata through
    // BUILD. Tensor entries are already in the dict; metadata is not a tensor.
  }

  void add_dict_item(PickleValue& target,
                     const PickleValue& key,
                     const PickleValue& value) {
    if (target.kind != PickleValue::Kind::Dict) {
      throw Error("PyTorch checkpoint pickle SETITEM target must be a dict");
    }
    if (key.kind != PickleValue::Kind::String) {
      throw Error("PyTorch checkpoint state_dict key must be a string");
    }
    if (value.kind == PickleValue::Kind::Tensor) {
      target.state_items.push_back({key.text, value.tensor});
      return;
    }
    if (value.kind == PickleValue::Kind::Dict) {
      target.dict_items.push_back({key.text, value});
      return;
    }
  }

  void handle_setitem() {
    const PickleValue value = pop();
    const PickleValue key = pop();
    if (stack_.empty()) {
      throw Error("PyTorch checkpoint pickle SETITEM target stack underflow");
    }
    add_dict_item(stack_.back(), key, value);
  }

  void handle_setitems() {
    const size_t mark = last_mark_index();
    if (mark == 0) {
      throw Error("PyTorch checkpoint pickle SETITEMS missing target dict");
    }
    if (((stack_.size() - mark - 1) % 2) != 0) {
      throw Error("PyTorch checkpoint pickle SETITEMS requires key/value pairs");
    }
    PickleValue& target = stack_.at(mark - 1);
    for (size_t i = mark + 1; i < stack_.size(); i += 2) {
      add_dict_item(target, stack_.at(i), stack_.at(i + 1));
    }
    stack_.erase(stack_.begin() + static_cast<ptrdiff_t>(mark), stack_.end());
  }

  const std::vector<TorchStateDictItem>* find_state_items(
      const PickleValue& value) const {
    if (!value.state_items.empty()) {
      return &value.state_items;
    }
    const char* const preferred_keys[] = {
        "state_dict",
        "model_state_dict",
        "model",
        "module",
        "net",
        "weights",
    };
    for (const char* preferred_key : preferred_keys) {
      for (const auto& item : value.dict_items) {
        if (item.first == preferred_key) {
          const std::vector<TorchStateDictItem>* nested =
              find_state_items(item.second);
          if (nested != nullptr) {
            return nested;
          }
        }
      }
    }
    for (const auto& item : value.dict_items) {
      const std::vector<TorchStateDictItem>* nested = find_state_items(item.second);
      if (nested != nullptr) {
        return nested;
      }
    }
    return nullptr;
  }

  std::vector<TorchStateDictItem> finish() {
    if (stack_.empty()) {
      throw Error("PyTorch checkpoint pickle produced no object");
    }
    if (stack_.back().kind != PickleValue::Kind::Dict) {
      throw Error("PyTorch checkpoint root object must be a state_dict");
    }
    const std::vector<TorchStateDictItem>* state_items =
        find_state_items(stack_.back());
    if (state_items == nullptr || state_items->empty()) {
      throw Error("PyTorch checkpoint state_dict is empty");
    }
    return *state_items;
  }

  void append_flat_items(const PickleValue& value,
                         const std::string& prefix,
                         std::vector<TorchStateDictItem>& out) const {
    for (const TorchStateDictItem& item : value.state_items) {
      out.push_back({prefix.empty() ? item.name : prefix + "." + item.name,
                     item.tensor});
    }
    for (const auto& item : value.dict_items) {
      append_flat_items(item.second,
                        prefix.empty() ? item.first : prefix + "." + item.first,
                        out);
    }
  }

  std::vector<TorchStateDictItem> finish_flat() {
    if (stack_.empty()) {
      throw Error("PyTorch checkpoint pickle produced no object");
    }
    if (stack_.back().kind != PickleValue::Kind::Dict) {
      throw Error("PyTorch checkpoint root object must be a state_dict");
    }
    std::vector<TorchStateDictItem> out;
    append_flat_items(stack_.back(), "", out);
    if (out.empty()) {
      throw Error("PyTorch checkpoint state_dict is empty");
    }
    return out;
  }

  const std::vector<unsigned char>& data_;
  size_t pos_ = 0;
  std::vector<PickleValue> stack_;
  std::vector<PickleValue> memo_;
};

size_t torch_storage_element_size(const std::string& storage_type) {
  if (storage_type == "FloatStorage") {
    return 4;
  }
  if (storage_type == "DoubleStorage") {
    return 8;
  }
  if (storage_type == "HalfStorage" || storage_type == "BFloat16Storage") {
    return 2;
  }
  if (storage_type == "LongStorage") {
    return 8;
  }
  if (storage_type == "IntStorage") {
    return 4;
  }
  if (storage_type == "ShortStorage") {
    return 2;
  }
  if (storage_type == "CharStorage" || storage_type == "ByteStorage" ||
      storage_type == "BoolStorage") {
    return 1;
  }
  throw Error("unsupported PyTorch checkpoint numeric storage type: " +
              storage_type);
}

std::vector<float> decode_torch_storage_values(
    const std::string& storage_type,
    const std::vector<unsigned char>& data,
    int64_t element_count,
    const std::string& key) {
  if (element_count <= 0) {
    throw Error("PyTorch checkpoint storage element count must be positive: " + key);
  }
  const size_t count = static_cast<size_t>(element_count);
  const size_t element_size = torch_storage_element_size(storage_type);
  if (count > std::numeric_limits<size_t>::max() / element_size ||
      data.size() != count * element_size) {
    throw Error("PyTorch checkpoint storage byte length does not match metadata: " +
                key);
  }
  std::vector<float> values;
  values.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const unsigned char* ptr = data.data() + i * element_size;
    if (storage_type == "FloatStorage") {
      values.push_back(float32_from_le(ptr));
    } else if (storage_type == "DoubleStorage") {
      values.push_back(static_cast<float>(float64_from_le(ptr)));
    } else if (storage_type == "HalfStorage") {
      values.push_back(float16_to_float(read_le_u16(ptr)));
    } else if (storage_type == "BFloat16Storage") {
      values.push_back(bfloat16_to_float(read_le_u16(ptr)));
    } else if (storage_type == "LongStorage") {
      values.push_back(static_cast<float>(int64_from_le(ptr)));
    } else if (storage_type == "IntStorage") {
      values.push_back(static_cast<float>(int32_from_le(ptr)));
    } else if (storage_type == "ShortStorage") {
      values.push_back(static_cast<float>(int16_from_le(ptr)));
    } else if (storage_type == "CharStorage") {
      int8_t value = 0;
      std::memcpy(&value, ptr, sizeof(value));
      values.push_back(static_cast<float>(value));
    } else if (storage_type == "ByteStorage") {
      values.push_back(static_cast<float>(*ptr));
    } else if (storage_type == "BoolStorage") {
      values.push_back(*ptr == 0 ? 0.0f : 1.0f);
    } else {
      throw Error("unsupported PyTorch checkpoint numeric storage type: " +
                  storage_type);
    }
  }
  return values;
}

FloatTensorData materialize_torch_tensor(
    const TorchTensorSpec& spec,
    const std::vector<float>& storage_values,
    const std::string& name) {
  const int64_t count = torch_tensor_element_count(spec.shape);
  FloatTensorData tensor;
  tensor.shape = spec.shape;
  tensor.values.assign(static_cast<size_t>(count), 0.0f);
  for (int64_t linear = 0; linear < count; ++linear) {
    int64_t rem = linear;
    int64_t storage_index = spec.storage_offset;
    for (size_t reverse_dim = spec.shape.size(); reverse_dim-- > 0;) {
      const int64_t dim = spec.shape.at(reverse_dim);
      const int64_t index = rem % dim;
      rem /= dim;
      storage_index += index * spec.stride.at(reverse_dim);
    }
    if (storage_index < 0 ||
        static_cast<size_t>(storage_index) >= storage_values.size()) {
      throw Error("PyTorch checkpoint tensor storage index out of range: " +
                  name);
    }
    tensor.values.at(static_cast<size_t>(linear)) =
        storage_values.at(static_cast<size_t>(storage_index));
  }
  return tensor;
}

int64_t json_int64(const Json& value, const std::string& owner) {
  if (!value.is_number()) {
    throw Error(owner + " must be a number");
  }
  const double number = value.as_number();
  const double rounded = std::floor(number);
  if (rounded != number ||
      number < static_cast<double>(std::numeric_limits<int64_t>::min()) ||
      number > static_cast<double>(std::numeric_limits<int64_t>::max())) {
    throw Error(owner + " must be an integer");
  }
  return static_cast<int64_t>(number);
}

size_t safetensors_shape_count(const std::vector<int64_t>& shape) {
  size_t total = 1;
  for (const int64_t dim : shape) {
    if (dim < 0) {
      throw Error("safetensors tensor shape dimensions must be non-negative");
    }
    if (dim == 0) {
      return 0;
    }
    if (total > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      throw Error("safetensors tensor shape is too large");
    }
    total *= static_cast<size_t>(dim);
  }
  return total;
}

int64_t python_floor_div(int64_t value, int64_t divisor) {
  if (divisor <= 0) {
    throw Error("divisor must be positive");
  }
  int64_t quotient = value / divisor;
  const int64_t remainder = value % divisor;
  if (remainder != 0 && ((remainder < 0) != (divisor < 0))) {
    --quotient;
  }
  return quotient;
}

int64_t positive_mod(int64_t value, int64_t modulus) {
  const int64_t rem = value % modulus;
  return rem < 0 ? rem + modulus : rem;
}

int64_t reflect_index(int64_t index, int64_t size) {
  if (size <= 0) {
    throw Error("cannot reflect-pad an empty tensor");
  }
  if (size == 1) {
    return 0;
  }
  const int64_t period = 2 * size - 2;
  const int64_t wrapped = positive_mod(index, period);
  return wrapped < size ? wrapped : period - wrapped;
}

void validate_s3_positional_encoding_args(int64_t d_model,
                                          double dropout_rate,
                                          int64_t max_len,
                                          const char* owner,
                                          bool require_even_d_model = true,
                                          bool require_max_len = true) {
  if (d_model <= 0) {
    throw Error(std::string(owner) + " d_model must be positive");
  }
  if (require_even_d_model && d_model % 2 != 0) {
    throw Error(std::string(owner) + " d_model must be even");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error(std::string(owner) + " dropout_rate must be in [0, 1)");
  }
  if (require_max_len && max_len <= 0) {
    throw Error(std::string(owner) + " max_len must be positive");
  }
}

FloatTensorData multiply_rank3_by_mask(const FloatTensorData& x,
                                       const FloatTensorData& mask,
                                       const char* owner) {
  if (x.shape.size() != 3 || mask.shape.size() != 3) {
    throw Error(std::string(owner) + " tensors must have rank 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "rank-3 tensor shape is too large");
  const int64_t mask_count =
      checked_shape_count(mask.shape, "rank-3 mask shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count) ||
      mask.values.size() != static_cast<size_t>(mask_count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  if (mask.shape.at(0) != x.shape.at(0) || mask.shape.at(2) != x.shape.at(2)) {
    throw Error(std::string(owner) + " mask batch/time dimensions must match input");
  }
  if (mask.shape.at(1) != 1 && mask.shape.at(1) != x.shape.at(1)) {
    throw Error(std::string(owner) + " mask channels must be 1 or match input");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t channels = x.shape.at(1);
  const int64_t time = x.shape.at(2);
  const int64_t mask_channels = mask.shape.at(1);
  FloatTensorData output;
  output.shape = x.shape;
  output.values.resize(x.values.size());
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      const int64_t mask_c = mask_channels == 1 ? 0 : c;
      for (int64_t t = 0; t < time; ++t) {
        const size_t x_offset =
            static_cast<size_t>((b * channels + c) * time + t);
        const size_t mask_offset =
            static_cast<size_t>((b * mask_channels + mask_c) * time + t);
        output.values.at(x_offset) =
            x.values.at(x_offset) * mask.values.at(mask_offset);
      }
    }
  }
  return output;
}

}  // namespace

bool BoolMatrix::at(int64_t row, int64_t col) const {
  return values.at(matrix_offset(rows, cols, row, col)) != 0;
}

float FloatMatrix::at(int64_t row, int64_t col) const {
  return values.at(matrix_offset(rows, cols, row, col));
}

std::vector<NamedFloatTensor> load_safetensors_as_named_float_tensors(
    const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw Error("failed to open safetensors file: " + path);
  }
  const std::vector<unsigned char> bytes(
      (std::istreambuf_iterator<char>(in)),
      std::istreambuf_iterator<char>());
  if (bytes.size() < 8) {
    throw Error("safetensors file is too small: " + path);
  }
  const uint64_t header_len_u64 = read_le_u64(bytes.data());
  if (header_len_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw Error("safetensors header is too large: " + path);
  }
  const size_t header_len = static_cast<size_t>(header_len_u64);
  if (header_len == 0 || bytes.size() < 8 + header_len) {
    throw Error("safetensors header length exceeds file size: " + path);
  }
  const size_t data_start = 8 + header_len;
  const std::string header(reinterpret_cast<const char*>(bytes.data() + 8),
                           header_len);
  const Json root = Json::parse(header);
  if (!root.is_object()) {
    throw Error("safetensors header must be a JSON object: " + path);
  }

  std::vector<NamedFloatTensor> tensors;
  for (const auto& item : root.as_object()) {
    const std::string& name = item.first;
    if (name == "__metadata__") {
      continue;
    }
    const Json& spec = item.second;
    if (!spec.is_object()) {
      throw Error("safetensors tensor entry must be an object: " + name);
    }
    const std::string dtype = spec.at("dtype").as_string();
    const Json::Array& shape_json = spec.at("shape").as_array();
    const Json::Array& offsets_json = spec.at("data_offsets").as_array();
    if (offsets_json.size() != 2) {
      throw Error("safetensors data_offsets must contain two values: " + name);
    }
    std::vector<int64_t> shape;
    shape.reserve(shape_json.size());
    for (size_t i = 0; i < shape_json.size(); ++i) {
      shape.push_back(json_int64(shape_json.at(i),
                                 "safetensors shape dimension for " + name));
    }
    const size_t element_count = safetensors_shape_count(shape);
    const int64_t begin_i64 =
        json_int64(offsets_json.at(0), "safetensors data offset for " + name);
    const int64_t end_i64 =
        json_int64(offsets_json.at(1), "safetensors data offset for " + name);
    if (begin_i64 < 0 || end_i64 < begin_i64) {
      throw Error("safetensors data_offsets are invalid: " + name);
    }
    const size_t begin = static_cast<size_t>(begin_i64);
    const size_t end = static_cast<size_t>(end_i64);
    if (begin > bytes.size() - data_start || end > bytes.size() - data_start) {
      throw Error("safetensors data_offsets exceed file size: " + name);
    }

    size_t element_size = 0;
    bool float_tensor = true;
    if (dtype == "F32") {
      element_size = 4;
    } else if (dtype == "F64") {
      element_size = 8;
    } else if (dtype == "F16" || dtype == "BF16") {
      element_size = 2;
    } else if (dtype == "I64" || dtype == "U64") {
      element_size = 8;
      float_tensor = false;
    } else if (dtype == "I32" || dtype == "U32") {
      element_size = 4;
      float_tensor = false;
    } else if (dtype == "I16" || dtype == "U16") {
      element_size = 2;
      float_tensor = false;
    } else if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") {
      element_size = 1;
      float_tensor = false;
    } else {
      throw Error("unsupported safetensors dtype for float tensor: " + dtype);
    }
    if (element_count > std::numeric_limits<size_t>::max() / element_size ||
        end - begin != element_count * element_size) {
      throw Error("safetensors tensor byte length does not match shape: " + name);
    }
    if (!float_tensor) {
      continue;
    }

    NamedFloatTensor tensor;
    tensor.name = name;
    tensor.tensor.shape = std::move(shape);
    tensor.tensor.values.reserve(element_count);
    const unsigned char* data = bytes.data() + data_start + begin;
    for (size_t i = 0; i < element_count; ++i) {
      if (dtype == "F32") {
        tensor.tensor.values.push_back(float32_from_le(data + i * element_size));
      } else if (dtype == "F64") {
        tensor.tensor.values.push_back(
            static_cast<float>(float64_from_le(data + i * element_size)));
      } else if (dtype == "F16") {
        tensor.tensor.values.push_back(
            float16_to_float(read_le_u16(data + i * element_size)));
      } else {
        tensor.tensor.values.push_back(
            bfloat16_to_float(read_le_u16(data + i * element_size)));
      }
    }
    tensors.push_back(std::move(tensor));
  }
  return tensors;
}

std::vector<NamedFloatTensor> load_pytorch_checkpoint_as_named_float_tensors(
    const std::string& path) {
  const std::vector<unsigned char> bytes =
      read_binary_file(path, "PyTorch checkpoint");
  const std::vector<ZipEntryView> entries = parse_zip_entries(bytes, path);
  bool has_byteorder = false;
  for (const ZipEntryView& entry : entries) {
    if (entry.name == "byteorder" || ends_with_string(entry.name, "/byteorder")) {
      has_byteorder = true;
      break;
    }
  }
  if (has_byteorder) {
    const std::vector<unsigned char> byteorder =
        zip_entry_payload(bytes, entries, "byteorder", path);
    const std::string byteorder_text(
        reinterpret_cast<const char*>(byteorder.data()), byteorder.size());
    if (byteorder_text != "little") {
      throw Error("only little-endian PyTorch checkpoints are supported: " + path);
    }
  }
  const std::vector<unsigned char> pickle =
      zip_entry_payload(bytes, entries, "data.pkl", path);
  TorchPickleStateDictParser parser(pickle);
  const std::vector<TorchStateDictItem> specs = parser.parse();

  std::map<std::string, std::vector<float>> decoded_storages;
  std::vector<NamedFloatTensor> tensors;
  tensors.reserve(specs.size());
  for (const TorchStateDictItem& item : specs) {
    const TorchStorageRef& storage = item.tensor.storage;
    const auto existing = decoded_storages.find(storage.key);
    if (existing == decoded_storages.end()) {
      const std::vector<unsigned char> payload =
          zip_entry_payload(bytes, entries, "data/" + storage.key, path);
      decoded_storages.emplace(
          storage.key,
          decode_torch_storage_values(storage.storage_type,
                                      payload,
                                      storage.size,
                                      storage.key));
    }
    const std::vector<float>& storage_values = decoded_storages.at(storage.key);
    NamedFloatTensor tensor;
    tensor.name = item.name;
    tensor.tensor = materialize_torch_tensor(item.tensor, storage_values, item.name);
    tensors.push_back(std::move(tensor));
  }
  return tensors;
}

std::vector<NamedFloatTensor> load_pytorch_checkpoint_as_named_float_tensors_flat(
    const std::string& path) {
  const std::vector<unsigned char> bytes =
      read_binary_file(path, "PyTorch checkpoint");
  const std::vector<ZipEntryView> entries = parse_zip_entries(bytes, path);
  bool has_byteorder = false;
  for (const ZipEntryView& entry : entries) {
    if (entry.name == "byteorder" || ends_with_string(entry.name, "/byteorder")) {
      has_byteorder = true;
      break;
    }
  }
  if (has_byteorder) {
    const std::vector<unsigned char> byteorder =
        zip_entry_payload(bytes, entries, "byteorder", path);
    const std::string byteorder_text(
        reinterpret_cast<const char*>(byteorder.data()), byteorder.size());
    if (byteorder_text != "little") {
      throw Error("only little-endian PyTorch checkpoints are supported: " + path);
    }
  }
  const std::vector<unsigned char> pickle =
      zip_entry_payload(bytes, entries, "data.pkl", path);
  TorchPickleStateDictParser parser(pickle);
  const std::vector<TorchStateDictItem> specs = parser.parse_flat();

  std::map<std::string, std::vector<float>> decoded_storages;
  std::vector<NamedFloatTensor> tensors;
  tensors.reserve(specs.size());
  for (const TorchStateDictItem& item : specs) {
    const TorchStorageRef& storage = item.tensor.storage;
    const auto existing = decoded_storages.find(storage.key);
    if (existing == decoded_storages.end()) {
      const std::vector<unsigned char> payload =
          zip_entry_payload(bytes, entries, "data/" + storage.key, path);
      decoded_storages.emplace(
          storage.key,
          decode_torch_storage_values(storage.storage_type,
                                      payload,
                                      storage.size,
                                      storage.key));
    }
    const std::vector<float>& storage_values = decoded_storages.at(storage.key);
    NamedFloatTensor tensor;
    tensor.name = item.name;
    tensor.tensor = materialize_torch_tensor(item.tensor, storage_values, item.name);
    tensors.push_back(std::move(tensor));
  }
  return tensors;
}

std::vector<NamedFloatTensor> load_checkpoint_as_named_float_tensors(
    const std::string& path) {
  if (ends_with_string(path, ".safetensors")) {
    return load_safetensors_as_named_float_tensors(path);
  }
  if (ends_with_string(path, ".pt") || ends_with_string(path, ".pth") ||
      ends_with_string(path, ".ckpt")) {
    return load_pytorch_checkpoint_as_named_float_tensors(path);
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw Error("failed to open model checkpoint file: " + path);
  }
  char magic[2] = {0, 0};
  in.read(magic, sizeof(magic));
  if (in.gcount() == 2 && magic[0] == 'P' && magic[1] == 'K') {
    return load_pytorch_checkpoint_as_named_float_tensors(path);
  }
  throw Error("unsupported model checkpoint tensor file extension: " + path);
}

std::string to_string(NonlinearLayerKind kind) {
  switch (kind) {
    case NonlinearLayerKind::Relu:
      return "relu";
    case NonlinearLayerKind::PRelu:
      return "prelu";
    case NonlinearLayerKind::BatchNorm:
      return "batchnorm";
    case NonlinearLayerKind::BatchNormNoAffine:
      return "batchnorm_";
  }
  throw Error("unknown nonlinear layer kind");
}

std::string to_string(MatchaDecoderBlockKind kind) {
  switch (kind) {
    case MatchaDecoderBlockKind::Transformer:
      return "transformer";
    case MatchaDecoderBlockKind::Conformer:
      return "conformer";
  }
  throw Error("unknown Matcha decoder block kind");
}

std::string to_string(MatchaDecoderStageKind kind) {
  switch (kind) {
    case MatchaDecoderStageKind::Down:
      return "down";
    case MatchaDecoderStageKind::Mid:
      return "mid";
    case MatchaDecoderStageKind::Up:
      return "up";
  }
  throw Error("unknown Matcha decoder stage kind");
}

std::string to_string(MatchaDecoderSamplingKind kind) {
  switch (kind) {
    case MatchaDecoderSamplingKind::None:
      return "none";
    case MatchaDecoderSamplingKind::Downsample:
      return "downsample";
    case MatchaDecoderSamplingKind::Upsample:
      return "upsample";
    case MatchaDecoderSamplingKind::Conv1d:
      return "conv1d";
  }
  throw Error("unknown Matcha decoder sampling kind");
}

std::string to_string(MatchaFeedForwardActivationKind kind) {
  switch (kind) {
    case MatchaFeedForwardActivationKind::Gelu:
      return "gelu";
    case MatchaFeedForwardActivationKind::GeluApproximate:
      return "gelu-approximate";
    case MatchaFeedForwardActivationKind::Geglu:
      return "geglu";
    case MatchaFeedForwardActivationKind::GegluApproximate:
      return "geglu-approximate";
    case MatchaFeedForwardActivationKind::SnakeBeta:
      return "snakebeta";
  }
  throw Error("unknown Matcha feed-forward activation kind");
}

std::string to_string(MatchaTransformerNormKind kind) {
  switch (kind) {
    case MatchaTransformerNormKind::LayerNorm:
      return "layer_norm";
    case MatchaTransformerNormKind::AdaLayerNorm:
      return "ada_norm";
    case MatchaTransformerNormKind::AdaLayerNormZero:
      return "ada_norm_zero";
  }
  throw Error("unknown Matcha transformer norm kind");
}

std::string to_string(S3PositionalEncodingKind kind) {
  switch (kind) {
    case S3PositionalEncodingKind::Absolute:
      return "absolute";
    case S3PositionalEncodingKind::Relative:
      return "relative";
    case S3PositionalEncodingKind::Whisper:
      return "whisper";
    case S3PositionalEncodingKind::Learnable:
      return "learnable";
    case S3PositionalEncodingKind::None:
      return "none";
    case S3PositionalEncodingKind::EspnetRelative:
      return "espnet_relative";
  }
  throw Error("unknown S3 positional encoding kind");
}

std::string to_string(S3SubsamplingKind kind) {
  switch (kind) {
    case S3SubsamplingKind::EmbeddingNoSubsampling:
      return "embedding_no_subsampling";
    case S3SubsamplingKind::LinearNoSubsampling:
      return "linear_no_subsampling";
    case S3SubsamplingKind::LegacyLinearNoSubsampling:
      return "legacy_linear_no_subsampling";
    case S3SubsamplingKind::Conv1dSubsampling2:
      return "conv1d_subsampling2";
    case S3SubsamplingKind::Conv2dSubsampling4:
      return "conv2d_subsampling4";
    case S3SubsamplingKind::Conv2dSubsampling6:
      return "conv2d_subsampling6";
    case S3SubsamplingKind::Conv2dSubsampling8:
      return "conv2d_subsampling8";
    case S3SubsamplingKind::Identity:
      return "identity";
  }
  throw Error("unknown S3 subsampling kind");
}

std::string to_string(S3TensorDType dtype) {
  switch (dtype) {
    case S3TensorDType::Bool:
      return "bool";
    case S3TensorDType::Int64:
      return "int64";
    case S3TensorDType::Float16:
      return "float16";
    case S3TensorDType::Float32:
      return "float32";
    case S3TensorDType::Float64:
      return "float64";
  }
  throw Error("unknown S3 tensor dtype");
}

bool s3_tensor_dtype_is_floating_point(S3TensorDType dtype) {
  switch (dtype) {
    case S3TensorDType::Float16:
    case S3TensorDType::Float32:
    case S3TensorDType::Float64:
      return true;
    case S3TensorDType::Bool:
    case S3TensorDType::Int64:
      return false;
  }
  throw Error("unknown S3 tensor dtype");
}

std::vector<S3CastAllPlanItem> s3_cast_all_plan(
    const std::vector<S3TensorDType>& input_dtypes,
    S3TensorDType target_dtype) {
  std::vector<S3CastAllPlanItem> plan;
  plan.reserve(input_dtypes.size());
  for (const S3TensorDType input_dtype : input_dtypes) {
    S3CastAllPlanItem item;
    item.input_dtype = input_dtype;
    item.input_is_floating_point = s3_tensor_dtype_is_floating_point(input_dtype);
    item.casts_to_target_dtype =
        item.input_is_floating_point && input_dtype != target_dtype;
    item.output_dtype = item.casts_to_target_dtype ? target_dtype : input_dtype;
    plan.push_back(item);
  }
  return plan;
}

MatchaDecoderBlockKind matcha_decoder_block_kind(const std::string& block_type) {
  if (block_type == "transformer") {
    return MatchaDecoderBlockKind::Transformer;
  }
  if (block_type == "conformer") {
    return MatchaDecoderBlockKind::Conformer;
  }
  throw Error("unknown Matcha decoder block type: " + block_type);
}

MatchaTransformerNormKind matcha_transformer_norm_kind(
    const std::string& norm_type,
    int64_t num_embeds_ada_norm) {
  if (num_embeds_ada_norm < 0) {
    throw Error("num_embeds_ada_norm must be non-negative");
  }
  if (norm_type == "ada_norm") {
    if (num_embeds_ada_norm == 0) {
      throw Error("norm_type ada_norm requires num_embeds_ada_norm");
    }
    return MatchaTransformerNormKind::AdaLayerNorm;
  }
  if (norm_type == "ada_norm_zero") {
    if (num_embeds_ada_norm == 0) {
      throw Error("norm_type ada_norm_zero requires num_embeds_ada_norm");
    }
    return MatchaTransformerNormKind::AdaLayerNormZero;
  }
  return MatchaTransformerNormKind::LayerNorm;
}

MatchaFeedForwardActivationKind matcha_feed_forward_activation_kind(
    const std::string& activation_fn) {
  if (activation_fn == "gelu") {
    return MatchaFeedForwardActivationKind::Gelu;
  }
  if (activation_fn == "gelu-approximate") {
    return MatchaFeedForwardActivationKind::GeluApproximate;
  }
  if (activation_fn == "geglu") {
    return MatchaFeedForwardActivationKind::Geglu;
  }
  if (activation_fn == "geglu-approximate") {
    return MatchaFeedForwardActivationKind::GegluApproximate;
  }
  if (activation_fn == "snakebeta") {
    return MatchaFeedForwardActivationKind::SnakeBeta;
  }
  throw Error("unknown Matcha feed-forward activation: " + activation_fn);
}

MatchaSnakeBetaInfo matcha_snake_beta_info(int64_t in_features,
                                           int64_t out_features,
                                           double alpha,
                                           bool alpha_trainable,
                                           bool alpha_logscale) {
  return matcha_snake_beta_info(in_features,
                                std::vector<int64_t>({out_features}),
                                alpha,
                                alpha_trainable,
                                alpha_logscale);
}

MatchaSnakeBetaInfo matcha_snake_beta_info(int64_t in_features,
                                           const std::vector<int64_t>& out_features,
                                           double alpha,
                                           bool alpha_trainable,
                                           bool alpha_logscale) {
  if (in_features <= 0) {
    throw Error("SnakeBeta in_features must be positive");
  }
  const int64_t parameter_count =
      checked_shape_count(out_features, "SnakeBeta parameter shape is too large");

  MatchaSnakeBetaInfo info;
  info.in_features = in_features;
  info.out_features = out_features;
  info.projection_in_features = in_features;
  info.projection_out_features = out_features;
  info.parameter_shape = out_features;
  info.parameter_count = parameter_count;
  info.alpha = alpha;
  info.alpha_trainable = alpha_trainable;
  info.alpha_logscale = alpha_logscale;
  info.no_div_by_zero = 1e-9;

  const double initial_value = alpha_logscale ? 0.0 : alpha;
  const double runtime_value = alpha_logscale ? 1.0 : alpha;
  info.alpha_initial_values.assign(static_cast<size_t>(parameter_count), initial_value);
  info.beta_initial_values.assign(static_cast<size_t>(parameter_count), initial_value);
  info.alpha_runtime_values.assign(static_cast<size_t>(parameter_count), runtime_value);
  info.beta_runtime_values.assign(static_cast<size_t>(parameter_count), runtime_value);
  return info;
}

MatchaFeedForwardInfo matcha_feed_forward_info(int64_t dim,
                                               int64_t dim_out,
                                               int64_t mult,
                                               double dropout,
                                               const std::string& activation_fn,
                                               bool final_dropout) {
  if (dim <= 0) {
    throw Error("feed-forward dim must be positive");
  }
  if (dim_out < 0) {
    throw Error("feed-forward dim_out must be non-negative");
  }
  if (mult <= 0) {
    throw Error("feed-forward mult must be positive");
  }
  if (dropout < 0.0) {
    throw Error("feed-forward dropout must be non-negative");
  }

  MatchaFeedForwardInfo info;
  info.dim = dim;
  info.dim_out = dim_out == 0 ? dim : dim_out;
  info.mult = mult;
  info.inner_dim = checked_mul_positive(dim, mult, "feed-forward inner dim is too large");
  info.dropout = dropout;
  info.activation = matcha_feed_forward_activation_kind(activation_fn);
  info.activation_fn = activation_fn;
  info.final_dropout = final_dropout;
  info.approximate = info.activation == MatchaFeedForwardActivationKind::GeluApproximate ||
                     info.activation == MatchaFeedForwardActivationKind::GegluApproximate;
  if (info.activation == MatchaFeedForwardActivationKind::SnakeBeta) {
    info.uses_snake_beta = true;
    info.snake_beta = matcha_snake_beta_info(dim, info.inner_dim);
  }
  return info;
}

MatchaAttentionInfo matcha_attention_info(int64_t query_dim,
                                          int64_t heads,
                                          int64_t dim_head,
                                          double dropout,
                                          bool bias,
                                          int64_t cross_attention_dim,
                                          bool upcast_attention) {
  if (query_dim <= 0) {
    throw Error("attention query_dim must be positive");
  }
  if (heads <= 0) {
    throw Error("attention heads must be positive");
  }
  if (dim_head <= 0) {
    throw Error("attention dim_head must be positive");
  }
  if (dropout < 0.0) {
    throw Error("attention dropout must be non-negative");
  }
  if (cross_attention_dim < 0) {
    throw Error("attention cross_attention_dim must be non-negative");
  }

  MatchaAttentionInfo info;
  info.query_dim = query_dim;
  info.cross_attention_dim = cross_attention_dim;
  info.heads = heads;
  info.dim_head = dim_head;
  info.dropout = dropout;
  info.bias = bias;
  info.upcast_attention = upcast_attention;
  info.uses_cross_attention = cross_attention_dim > 0;
  return info;
}

namespace {

double matcha_gelu(double x, bool approximate) {
  if (approximate) {
    constexpr double sqrt_two_over_pi = 0.7978845608028654;
    return 0.5 * x *
           (1.0 + std::tanh(sqrt_two_over_pi * (x + 0.044715 * x * x * x)));
  }
  return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
}

double matcha_sigmoid(double x) {
  if (x >= 0.0) {
    const double exp_neg = std::exp(-x);
    return 1.0 / (1.0 + exp_neg);
  }
  const double exp_pos = std::exp(x);
  return exp_pos / (1.0 + exp_pos);
}

FloatTensorData matcha_linear_last_dim(const FloatTensorData& input,
                                       int64_t in_features,
                                       int64_t out_features,
                                       const std::vector<float>& weight,
                                       const std::vector<float>& bias,
                                       const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  if (in_features <= 0 || out_features <= 0) {
    throw Error(std::string(owner) + " linear dimensions must be positive");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "feed-forward input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (input.shape.at(2) != in_features) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }
  const int64_t weight_count =
      checked_mul_positive(out_features, in_features,
                           "feed-forward linear weight shape is too large");
  if (weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " linear weight size does not match layer");
  }
  if (bias.size() != static_cast<size_t>(out_features)) {
    throw Error(std::string(owner) + " linear bias size does not match layer");
  }

  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  FloatTensorData output;
  output.shape = {batch, time, out_features};
  const int64_t rows = batch * time;
  output.values.assign(static_cast<size_t>(rows * out_features), 0.0f);

#ifdef CHATTERBOXCPP_WITH_CBLAS
  // Use CBLAS sgemm: output = input * weight^T + bias
  // weight is (out_features, in_features) row-major, we want input @ weight^T
  if (rows <= std::numeric_limits<int>::max() &&
      in_features <= std::numeric_limits<int>::max() &&
      out_features <= std::numeric_limits<int>::max()) {
    if (rows == 1) {
      // Single-row: use sgemv for much lower overhead
      cblas_sgemv(CblasRowMajor,
                  CblasNoTrans,
                  static_cast<int>(out_features),
                  static_cast<int>(in_features),
                  1.0f,
                  weight.data(),
                  static_cast<int>(in_features),
                  input.values.data(),
                  1,
                  0.0f,
                  output.values.data(),
                  1);
    } else {
      cblas_sgemm(CblasRowMajor,
                  CblasNoTrans,
                  CblasTrans,
                  static_cast<int>(rows),
                  static_cast<int>(out_features),
                  static_cast<int>(in_features),
                  1.0f,
                  input.values.data(),
                  static_cast<int>(in_features),
                  weight.data(),
                  static_cast<int>(in_features),
                  0.0f,
                  output.values.data(),
                  static_cast<int>(out_features));
    }
    // Add bias
    float* output_values = output.values.data();
    const float* bias_values = bias.data();
    const size_t output_stride = static_cast<size_t>(out_features);
    for (int64_t row = 0; row < rows; ++row) {
      float* row_ptr = output_values + static_cast<size_t>(row) * output_stride;
      for (int64_t j = 0; j < out_features; ++j) {
        row_ptr[j] += bias_values[j];
      }
    }
    return output;
  }
#endif

  const size_t urows = static_cast<size_t>(rows);
  const size_t input_stride = static_cast<size_t>(in_features);
  const size_t output_stride = static_cast<size_t>(out_features);
  const float* input_values = input.values.data();
  const float* weight_values = weight.data();
  const float* bias_values = bias.data();
  float* output_values = output.values.data();
  parallel_for_chunks(urows, 8, [&](size_t begin, size_t end) {
    for (size_t row = begin; row < end; ++row) {
      const float* input_row = input_values + row * input_stride;
      int64_t out = 0;
      for (; out + 3 < out_features; out += 4) {
        float sum0 = bias_values[static_cast<size_t>(out)];
        float sum1 = bias_values[static_cast<size_t>(out + 1)];
        float sum2 = bias_values[static_cast<size_t>(out + 2)];
        float sum3 = bias_values[static_cast<size_t>(out + 3)];
        const float* weight_row0 =
            weight_values + static_cast<size_t>(out) * input_stride;
        const float* weight_row1 =
            weight_values + static_cast<size_t>(out + 1) * input_stride;
        const float* weight_row2 =
            weight_values + static_cast<size_t>(out + 2) * input_stride;
        const float* weight_row3 =
            weight_values + static_cast<size_t>(out + 3) * input_stride;
        for (int64_t in = 0; in < in_features; ++in) {
          const float value = input_row[static_cast<size_t>(in)];
          sum0 += value * weight_row0[static_cast<size_t>(in)];
          sum1 += value * weight_row1[static_cast<size_t>(in)];
          sum2 += value * weight_row2[static_cast<size_t>(in)];
          sum3 += value * weight_row3[static_cast<size_t>(in)];
        }
        float* output_row = output_values + row * output_stride;
        output_row[static_cast<size_t>(out)] = sum0;
        output_row[static_cast<size_t>(out + 1)] = sum1;
        output_row[static_cast<size_t>(out + 2)] = sum2;
        output_row[static_cast<size_t>(out + 3)] = sum3;
      }
      for (; out < out_features; ++out) {
        float sum = bias_values[static_cast<size_t>(out)];
        const float* weight_row =
            weight_values + static_cast<size_t>(out) * input_stride;
        for (int64_t in = 0; in < in_features; ++in) {
          sum += input_row[static_cast<size_t>(in)] *
                 weight_row[static_cast<size_t>(in)];
        }
        output_values[row * output_stride + static_cast<size_t>(out)] = sum;
      }
    }
  });
  return output;
}

FloatTensorData matcha_linear_last_dim_optional_bias(const FloatTensorData& input,
                                                     int64_t in_features,
                                                     int64_t out_features,
                                                     const std::vector<float>& weight,
                                                     const std::vector<float>* bias,
                                                     bool bias_required,
                                                     const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  if (in_features <= 0 || out_features <= 0) {
    throw Error(std::string(owner) + " linear dimensions must be positive");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "attention input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (input.shape.at(2) != in_features) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }
  const int64_t weight_count =
      checked_mul_positive(out_features, in_features,
                           "attention linear weight shape is too large");
  if (weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " linear weight size does not match layer");
  }
  if (bias_required) {
    if (bias == nullptr || bias->size() != static_cast<size_t>(out_features)) {
      throw Error(std::string(owner) + " linear bias size does not match layer");
    }
  } else if (bias != nullptr && !bias->empty() &&
             bias->size() != static_cast<size_t>(out_features)) {
    throw Error(std::string(owner) + " linear bias size does not match layer");
  }
  const bool has_bias = bias != nullptr && !bias->empty();

  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  FloatTensorData output;
  output.shape = {batch, time, out_features};
  output.values.assign(static_cast<size_t>(batch * time * out_features), 0.0f);
  const size_t rows = static_cast<size_t>(batch * time);
  const size_t input_stride = static_cast<size_t>(in_features);
  const size_t output_stride = static_cast<size_t>(out_features);
  const float* input_values = input.values.data();
  const float* weight_values = weight.data();
  const float* bias_values = has_bias ? bias->data() : nullptr;
  float* output_values = output.values.data();

#ifdef CHATTERBOXCPP_WITH_CBLAS
  if (rows <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
      in_features <= std::numeric_limits<int>::max() &&
      out_features <= std::numeric_limits<int>::max()) {
    if (rows == 1) {
      cblas_sgemv(CblasRowMajor,
                  CblasNoTrans,
                  static_cast<int>(out_features),
                  static_cast<int>(in_features),
                  1.0f,
                  weight_values,
                  static_cast<int>(in_features),
                  input_values,
                  1,
                  0.0f,
                  output_values,
                  1);
    } else {
      cblas_sgemm(CblasRowMajor,
                  CblasNoTrans,
                  CblasTrans,
                  static_cast<int>(rows),
                  static_cast<int>(out_features),
                  static_cast<int>(in_features),
                  1.0f,
                  input_values,
                  static_cast<int>(in_features),
                  weight_values,
                  static_cast<int>(in_features),
                  0.0f,
                  output_values,
                  static_cast<int>(out_features));
    }
    if (has_bias) {
      for (size_t row = 0; row < rows; ++row) {
        float* row_ptr = output_values + row * output_stride;
        for (int64_t j = 0; j < out_features; ++j) {
          row_ptr[j] += bias_values[j];
        }
      }
    }
    return output;
  }
#endif

  parallel_for_chunks(rows, 8, [&](size_t begin, size_t end) {
    for (size_t row = begin; row < end; ++row) {
      const float* input_row = input_values + row * input_stride;
      int64_t out = 0;
      for (; out + 3 < out_features; out += 4) {
        float sum0 = has_bias ? bias_values[static_cast<size_t>(out)] : 0.0f;
        float sum1 = has_bias ? bias_values[static_cast<size_t>(out + 1)] : 0.0f;
        float sum2 = has_bias ? bias_values[static_cast<size_t>(out + 2)] : 0.0f;
        float sum3 = has_bias ? bias_values[static_cast<size_t>(out + 3)] : 0.0f;
        const float* weight_row0 =
            weight_values + static_cast<size_t>(out) * input_stride;
        const float* weight_row1 =
            weight_values + static_cast<size_t>(out + 1) * input_stride;
        const float* weight_row2 =
            weight_values + static_cast<size_t>(out + 2) * input_stride;
        const float* weight_row3 =
            weight_values + static_cast<size_t>(out + 3) * input_stride;
        for (int64_t in = 0; in < in_features; ++in) {
          const float value = input_row[static_cast<size_t>(in)];
          sum0 += value * weight_row0[static_cast<size_t>(in)];
          sum1 += value * weight_row1[static_cast<size_t>(in)];
          sum2 += value * weight_row2[static_cast<size_t>(in)];
          sum3 += value * weight_row3[static_cast<size_t>(in)];
        }
        float* output_row = output_values + row * output_stride;
        output_row[static_cast<size_t>(out)] = sum0;
        output_row[static_cast<size_t>(out + 1)] = sum1;
        output_row[static_cast<size_t>(out + 2)] = sum2;
        output_row[static_cast<size_t>(out + 3)] = sum3;
      }
      for (; out < out_features; ++out) {
        float sum = has_bias ? bias_values[static_cast<size_t>(out)] : 0.0f;
        const float* weight_row =
            weight_values + static_cast<size_t>(out) * input_stride;
        for (int64_t in = 0; in < in_features; ++in) {
          sum += input_row[static_cast<size_t>(in)] *
                 weight_row[static_cast<size_t>(in)];
        }
        output_values[row * output_stride + static_cast<size_t>(out)] = sum;
      }
    }
  });
  return output;
}

FloatTensorData matcha_layer_norm_last_dim(const FloatTensorData& input,
                                           int64_t channels,
                                           const std::vector<float>& weight,
                                           const std::vector<float>& bias,
                                           bool elementwise_affine,
                                           double eps,
                                           const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " LayerNorm input rank must be 3");
  }
  if (channels <= 0) {
    throw Error(std::string(owner) + " LayerNorm channels must be positive");
  }
  if (eps <= 0.0) {
    throw Error(std::string(owner) + " LayerNorm eps must be positive");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "transformer block LayerNorm input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " LayerNorm input shape does not match values");
  }
  if (input.shape.at(2) != channels) {
    throw Error(std::string(owner) + " LayerNorm channel count does not match layer");
  }
  if (elementwise_affine) {
    if (weight.size() != static_cast<size_t>(channels) ||
        bias.size() != static_cast<size_t>(channels)) {
      throw Error(std::string(owner) + " LayerNorm weight/bias size must match channels");
    }
  } else if (!weight.empty() || !bias.empty()) {
    throw Error(std::string(owner) +
                " LayerNorm affine weights must be empty when affine is disabled");
  }

  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  FloatTensorData output;
  output.shape = input.shape;
  output.values.resize(input.values.size());
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      double mean = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        mean += static_cast<double>(
            input.values.at(static_cast<size_t>((b * time + t) * channels + c)));
      }
      mean /= static_cast<double>(channels);

      double variance = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        const double centered =
            static_cast<double>(
                input.values.at(static_cast<size_t>((b * time + t) * channels + c))) -
            mean;
        variance += centered * centered;
      }
      variance /= static_cast<double>(channels);

      const double inv_std = 1.0 / std::sqrt(variance + eps);
      for (int64_t c = 0; c < channels; ++c) {
        const size_t offset = static_cast<size_t>((b * time + t) * channels + c);
        double normalized = (static_cast<double>(input.values.at(offset)) - mean) * inv_std;
        if (elementwise_affine) {
          normalized = normalized *
                           static_cast<double>(weight.at(static_cast<size_t>(c))) +
                       static_cast<double>(bias.at(static_cast<size_t>(c)));
        }
        output.values.at(offset) = static_cast<float>(normalized);
      }
    }
  }
  return output;
}

FloatTensorData matcha_add_rank3_last_dim(const FloatTensorData& lhs,
                                          const FloatTensorData& rhs,
                                          const char* owner) {
  if (lhs.shape.size() != 3 || rhs.shape.size() != 3) {
    throw Error(std::string(owner) + " residual tensors must have rank 3");
  }
  if (lhs.shape != rhs.shape) {
    throw Error(std::string(owner) + " residual tensor shapes must match");
  }
  const int64_t count =
      checked_shape_count(lhs.shape, "transformer block residual shape is too large");
  if (lhs.values.size() != static_cast<size_t>(count) ||
      rhs.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " residual tensor shape does not match values");
  }

  FloatTensorData output;
  output.shape = lhs.shape;
  output.values.resize(lhs.values.size());
  const float* lhs_values = lhs.values.data();
  const float* rhs_values = rhs.values.data();
  float* output_values = output.values.data();
  parallel_for_chunks(lhs.values.size(), 1024, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      output_values[i] = lhs_values[i] + rhs_values[i];
    }
  });
  return output;
}

FloatTensorData matcha_channels_time_to_time_channels(const FloatTensorData& input,
                                                      int64_t channels,
                                                      const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t total =
      checked_shape_count(input.shape, "decoder block input shape is too large");
  if (input.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (input.shape.at(1) != channels) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(2);
  FloatTensorData output;
  output.shape = {batch, time, channels};
  output.values.assign(static_cast<size_t>(batch * time * channels), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      for (int64_t c = 0; c < channels; ++c) {
        const size_t src = static_cast<size_t>((b * channels + c) * time + t);
        const size_t dst = static_cast<size_t>((b * time + t) * channels + c);
        output.values.at(dst) = input.values.at(src);
      }
    }
  }
  return output;
}

FloatTensorData matcha_time_channels_to_channels_time(const FloatTensorData& input,
                                                      int64_t channels,
                                                      const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " output rank must be 3");
  }
  const int64_t total =
      checked_shape_count(input.shape, "decoder block output shape is too large");
  if (input.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " output shape does not match values");
  }
  if (input.shape.at(2) != channels) {
    throw Error(std::string(owner) + " output channel count does not match layer");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(1);
  FloatTensorData output;
  output.shape = {batch, channels, time};
  output.values.assign(static_cast<size_t>(batch * channels * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < time; ++t) {
        const size_t src = static_cast<size_t>((b * time + t) * channels + c);
        const size_t dst = static_cast<size_t>((b * channels + c) * time + t);
        output.values.at(dst) = input.values.at(src);
      }
    }
  }
  return output;
}

FloatTensorData matcha_decoder_block_attention_mask(const FloatTensorData& mask,
                                                    int64_t batch,
                                                    int64_t time) {
  if (mask.shape.size() != 3) {
    throw Error("decoder block mask rank must be 3");
  }
  const int64_t total =
      checked_shape_count(mask.shape, "decoder block mask shape is too large");
  if (mask.values.size() != static_cast<size_t>(total)) {
    throw Error("decoder block mask shape does not match values");
  }
  if (mask.shape.at(0) != batch || mask.shape.at(1) != 1 || mask.shape.at(2) != time) {
    throw Error("decoder block mask shape must be [batch, 1, time]");
  }

  FloatTensorData output;
  output.shape = {batch, time};
  output.values.assign(static_cast<size_t>(batch * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      output.values.at(static_cast<size_t>(b * time + t)) =
          mask.values.at(static_cast<size_t>(b * time + t));
    }
  }
  return output;
}

FloatTensorData matcha_decoder_stage_stride2_mask(const FloatTensorData& mask) {
  if (mask.shape.size() != 3) {
    throw Error("decoder stage mask rank must be 3");
  }
  const int64_t total =
      checked_shape_count(mask.shape, "decoder stage mask shape is too large");
  if (mask.values.size() != static_cast<size_t>(total)) {
    throw Error("decoder stage mask shape does not match values");
  }
  if (mask.shape.at(1) != 1) {
    throw Error("decoder stage mask shape must be [batch, 1, time]");
  }

  const int64_t batch = mask.shape.at(0);
  const int64_t time = mask.shape.at(2);
  const int64_t output_time = (time + 1) / 2;
  FloatTensorData output;
  output.shape = {batch, 1, output_time};
  output.values.assign(static_cast<size_t>(batch * output_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < output_time; ++t) {
      output.values.at(static_cast<size_t>(b * output_time + t)) =
          mask.values.at(static_cast<size_t>(b * time + t * 2));
    }
  }
  return output;
}

FloatTensorData s3_conditional_decoder_attention_mask(const FloatTensorData& mask,
                                                      int64_t batch,
                                                      int64_t time,
                                                      int64_t static_chunk_size) {
  if (static_chunk_size < 0) {
    throw Error("conditional decoder static_chunk_size must be non-negative");
  }
  if (mask.shape.size() != 3) {
    throw Error("conditional decoder stage mask rank must be 3");
  }
  const int64_t total =
      checked_shape_count(mask.shape, "conditional decoder stage mask shape is too large");
  if (mask.values.size() != static_cast<size_t>(total)) {
    throw Error("conditional decoder stage mask shape does not match values");
  }
  if (mask.shape.at(0) != batch || mask.shape.at(1) != 1 || mask.shape.at(2) != time) {
    throw Error("conditional decoder stage mask shape must be [batch, 1, time]");
  }

  FloatTensorData output;
  output.shape = {batch, 1, time, time};
  output.values.assign(static_cast<size_t>(batch * time * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t query = 0; query < time; ++query) {
      int64_t row_true_count = 0;
      for (int64_t key = 0; key < time; ++key) {
        bool keep =
            mask.values.at(static_cast<size_t>(b * time + key)) > 0.0f;
        if (static_chunk_size > 0) {
          const int64_t block_value = ((query / static_chunk_size) + 1) *
                                      static_chunk_size;
          keep = keep && key < block_value;
        }
        const size_t offset =
            static_cast<size_t>((b * time + query) * time + key);
        output.values.at(offset) = keep ? 0.0f : -1.0e10f;
        row_true_count += keep ? 1 : 0;
      }
      if (row_true_count == 0) {
        for (int64_t key = 0; key < time; ++key) {
          output.values.at(
              static_cast<size_t>((b * time + query) * time + key)) = 0.0f;
        }
      }
    }
  }
  return output;
}

bool rank3_time_mask_all_active(const FloatTensorData& mask,
                                int64_t batch,
                                int64_t time,
                                const char* owner) {
  if (mask.shape.size() != 3) {
    throw Error(std::string(owner) + " mask rank must be 3");
  }
  const int64_t total =
      checked_shape_count(mask.shape, "rank-3 time mask shape is too large");
  if (mask.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " mask shape does not match values");
  }
  if (mask.shape.at(0) != batch || mask.shape.at(1) != 1 ||
      mask.shape.at(2) != time) {
    throw Error(std::string(owner) + " mask shape must be [batch, 1, time]");
  }
  for (const float value : mask.values) {
    if (value <= 0.0f) {
      return false;
    }
  }
  return true;
}

FloatTensorData concat_rank3_channels(const std::vector<const FloatTensorData*>& inputs,
                                      const char* owner) {
  if (inputs.empty()) {
    throw Error(std::string(owner) + " inputs must not be empty");
  }
  if (inputs.front() == nullptr || inputs.front()->shape.size() != 3) {
    throw Error(std::string(owner) + " tensors must have rank 3");
  }

  const int64_t batch = inputs.front()->shape.at(0);
  const int64_t time = inputs.front()->shape.at(2);
  int64_t total_channels = 0;
  for (const FloatTensorData* input : inputs) {
    if (input == nullptr || input->shape.size() != 3) {
      throw Error(std::string(owner) + " tensors must have rank 3");
    }
    const int64_t count =
        checked_shape_count(input->shape, "rank-3 concat input shape is too large");
    if (input->values.size() != static_cast<size_t>(count)) {
      throw Error(std::string(owner) + " tensor shape does not match values");
    }
    if (input->shape.at(0) != batch || input->shape.at(2) != time) {
      throw Error(std::string(owner) + " tensor batch/time dimensions must match");
    }
    total_channels = checked_add_positive(total_channels,
                                          input->shape.at(1),
                                          "rank-3 concat channel count is too large");
  }

  FloatTensorData output;
  output.shape = {batch, total_channels, time};
  output.values.assign(static_cast<size_t>(batch * total_channels * time), 0.0f);
  int64_t channel_offset = 0;
  for (const FloatTensorData* input : inputs) {
    const int64_t channels = input->shape.at(1);
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t c = 0; c < channels; ++c) {
        for (int64_t t = 0; t < time; ++t) {
          output.values.at(static_cast<size_t>((b * total_channels + channel_offset + c) *
                                               time + t)) =
              input->values.at(static_cast<size_t>((b * channels + c) * time + t));
        }
      }
    }
    channel_offset += channels;
  }
  return output;
}

FloatTensorData repeat_rank2_channels_to_time(const FloatTensorData& input,
                                              int64_t time,
                                              const char* owner) {
  if (input.shape.size() != 2) {
    throw Error(std::string(owner) + " input rank must be 2");
  }
  if (time <= 0) {
    throw Error(std::string(owner) + " time must be positive");
  }
  const int64_t count =
      checked_shape_count(input.shape, "rank-2 repeat input shape is too large");
  if (input.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }

  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  FloatTensorData output;
  output.shape = {batch, channels, time};
  output.values.assign(static_cast<size_t>(batch * channels * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      const float value = input.values.at(static_cast<size_t>(b * channels + c));
      for (int64_t t = 0; t < time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * time + t)) = value;
      }
    }
  }
  return output;
}

FloatTensorData concat_rank2_features(const std::vector<const FloatTensorData*>& inputs,
                                      const char* owner) {
  if (inputs.empty()) {
    throw Error(std::string(owner) + " inputs must not be empty");
  }
  if (inputs.front() == nullptr || inputs.front()->shape.size() != 2) {
    throw Error(std::string(owner) + " tensors must have rank 2");
  }

  const int64_t batch = inputs.front()->shape.at(0);
  int64_t total_features = 0;
  for (const FloatTensorData* input : inputs) {
    if (input == nullptr || input->shape.size() != 2) {
      throw Error(std::string(owner) + " tensors must have rank 2");
    }
    const int64_t count =
        checked_shape_count(input->shape, "rank-2 concat input shape is too large");
    if (input->values.size() != static_cast<size_t>(count)) {
      throw Error(std::string(owner) + " tensor shape does not match values");
    }
    if (input->shape.at(0) != batch) {
      throw Error(std::string(owner) + " tensor batch dimensions must match");
    }
    total_features = checked_add_positive(total_features,
                                          input->shape.at(1),
                                          "rank-2 concat feature count is too large");
  }

  FloatTensorData output;
  output.shape = {batch, total_features};
  output.values.assign(static_cast<size_t>(batch * total_features), 0.0f);
  int64_t feature_offset = 0;
  for (const FloatTensorData* input : inputs) {
    const int64_t features = input->shape.at(1);
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t f = 0; f < features; ++f) {
        output.values.at(static_cast<size_t>(b * total_features + feature_offset + f)) =
            input->values.at(static_cast<size_t>(b * features + f));
      }
    }
    feature_offset += features;
  }
  return output;
}

FloatTensorData slice_rank3_time_prefix(const FloatTensorData& input,
                                        int64_t output_time,
                                        const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  if (output_time <= 0) {
    throw Error(std::string(owner) + " output time must be positive");
  }
  const int64_t count =
      checked_shape_count(input.shape, "rank-3 time slice input shape is too large");
  if (input.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  if (output_time > time) {
    throw Error(std::string(owner) + " output time exceeds input time");
  }
  if (output_time == time) {
    return input;
  }

  FloatTensorData output;
  output.shape = {batch, channels, output_time};
  output.values.assign(static_cast<size_t>(batch * channels * output_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < output_time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * output_time + t)) =
            input.values.at(static_cast<size_t>((b * channels + c) * time + t));
      }
    }
  }
  return output;
}

FloatTensorData pad_rank3_time_left(const FloatTensorData& input,
                                    int64_t pad_left,
                                    const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  if (pad_left < 0) {
    throw Error(std::string(owner) + " left padding must be non-negative");
  }
  const int64_t count =
      checked_shape_count(input.shape, "rank-3 left-pad input shape is too large");
  if (input.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (pad_left == 0) {
    return input;
  }

  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  const int64_t output_time =
      checked_add_positive(time, pad_left, "rank-3 left-pad output time is too large");
  FloatTensorData output;
  output.shape = {batch, channels, output_time};
  output.values.assign(static_cast<size_t>(batch * channels * output_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * output_time +
                                             pad_left + t)) =
            input.values.at(static_cast<size_t>((b * channels + c) * time + t));
      }
    }
  }
  return output;
}

FloatTensorData pad_rank3_time_right(const FloatTensorData& input,
                                     int64_t pad_right,
                                     const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  if (pad_right < 0) {
    throw Error(std::string(owner) + " right padding must be non-negative");
  }
  const int64_t count =
      checked_shape_count(input.shape, "rank-3 right-pad input shape is too large");
  if (input.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (pad_right == 0) {
    return input;
  }

  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  const int64_t output_time =
      checked_add_positive(time, pad_right, "rank-3 right-pad output time is too large");
  FloatTensorData output;
  output.shape = {batch, channels, output_time};
  output.values.assign(static_cast<size_t>(batch * channels * output_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * output_time + t)) =
            input.values.at(static_cast<size_t>((b * channels + c) * time + t));
      }
    }
  }
  return output;
}

FloatTensorData matcha_linear_rank2(const FloatTensorData& input,
                                    int64_t in_features,
                                    int64_t out_features,
                                    const std::vector<float>& weight,
                                    const std::vector<float>* bias,
                                    const char* owner) {
  if (input.shape.size() != 2) {
    throw Error(std::string(owner) + " input rank must be 2");
  }
  if (in_features <= 0 || out_features <= 0) {
    throw Error(std::string(owner) + " linear dimensions must be positive");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "rank-2 linear input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (input.shape.at(1) != in_features) {
    throw Error(std::string(owner) + " input feature count does not match layer");
  }
  const int64_t weight_count =
      checked_mul_positive(out_features, in_features,
                           "rank-2 linear weight shape is too large");
  if (weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " linear weight size does not match layer");
  }
  if (bias != nullptr && bias->size() != static_cast<size_t>(out_features)) {
    throw Error(std::string(owner) + " linear bias size does not match layer");
  }

  const int64_t batch = input.shape.at(0);
  FloatTensorData output;
  output.shape = {batch, out_features};
  output.values.assign(static_cast<size_t>(batch * out_features), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t out = 0; out < out_features; ++out) {
      double sum = bias == nullptr ? 0.0 : static_cast<double>(bias->at(static_cast<size_t>(out)));
      for (int64_t in = 0; in < in_features; ++in) {
        const size_t input_offset = static_cast<size_t>(b * in_features + in);
        const size_t weight_offset = static_cast<size_t>(out * in_features + in);
        sum += static_cast<double>(input.values.at(input_offset)) *
               static_cast<double>(weight.at(weight_offset));
      }
      output.values.at(static_cast<size_t>(b * out_features + out)) =
          static_cast<float>(sum);
    }
  }
  return output;
}

FloatTensorData matcha_conv1d_layer_forward(const MatchaConv1dLayerInfo& info,
                                            const FloatTensorData& x,
                                            const std::vector<float>& weight,
                                            const std::vector<float>& bias,
                                            const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0 ||
      info.stride <= 0) {
    throw Error(std::string(owner) + " Conv1d dimensions must be positive");
  }
  if (info.padding < 0) {
    throw Error(std::string(owner) + " Conv1d padding must be non-negative");
  }
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t total =
      checked_shape_count(x.shape, "Conv1d tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }
  const int64_t weight_count = checked_mul_positive(
      checked_mul_positive(info.out_channels,
                           info.in_channels,
                           "Conv1d weight shape is too large"),
      info.kernel_size,
      "Conv1d weight shape is too large");
  if (weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " Conv1d weight size does not match layer");
  }
  if (bias.size() != static_cast<size_t>(info.out_channels)) {
    throw Error(std::string(owner) + " Conv1d bias size does not match layer");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t input_length = x.shape.at(2);
  int64_t output_length = 0;
  if (info.transposed) {
    if (input_length > (std::numeric_limits<int64_t>::max() - 1) / info.stride) {
      throw Error(std::string(owner) + " Conv1d output length is too large");
    }
    output_length = (input_length - 1) * info.stride;
    if (info.padding > std::numeric_limits<int64_t>::max() / 2) {
      throw Error(std::string(owner) + " Conv1d output length is too large");
    }
    output_length -= info.padding * 2;
    if (output_length > std::numeric_limits<int64_t>::max() - info.kernel_size) {
      throw Error(std::string(owner) + " Conv1d output length is too large");
    }
    output_length += info.kernel_size;
  } else {
    if (info.padding > std::numeric_limits<int64_t>::max() / 2) {
      throw Error(std::string(owner) + " Conv1d padded length is too large");
    }
    const int64_t padded_length =
        checked_add_positive(input_length,
                             info.padding * 2,
                             "Conv1d padded length is too large");
    const int64_t numerator = padded_length - info.kernel_size;
    if (numerator < 0) {
      throw Error(std::string(owner) + " Conv1d output length must be positive");
    }
    output_length = numerator / info.stride + 1;
  }
  if (output_length <= 0) {
    throw Error(std::string(owner) + " Conv1d output length must be positive");
  }

  FloatTensorData output;
  output.shape = {batch, info.out_channels, output_length};
  const int64_t output_count =
      checked_shape_count(output.shape, "Conv1d output shape is too large");
  output.values.assign(static_cast<size_t>(output_count), 0.0f);

  if (info.transposed) {
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t oc = 0; oc < info.out_channels; ++oc) {
        for (int64_t t = 0; t < output_length; ++t) {
          output.values.at(static_cast<size_t>((b * info.out_channels + oc) *
                                               output_length + t)) =
              bias.at(static_cast<size_t>(oc));
        }
      }
    }
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t ic = 0; ic < info.in_channels; ++ic) {
        for (int64_t t = 0; t < input_length; ++t) {
          const float input_value =
              x.values.at(static_cast<size_t>((b * info.in_channels + ic) *
                                              input_length + t));
          for (int64_t oc = 0; oc < info.out_channels; ++oc) {
            for (int64_t k = 0; k < info.kernel_size; ++k) {
              const int64_t output_t = t * info.stride + k - info.padding;
              if (output_t < 0 || output_t >= output_length) {
                continue;
              }
              const size_t weight_offset =
                  static_cast<size_t>((ic * info.out_channels + oc) *
                                      info.kernel_size + k);
              const size_t output_offset =
                  static_cast<size_t>((b * info.out_channels + oc) *
                                      output_length + output_t);
              output.values.at(output_offset) +=
                  input_value * weight.at(weight_offset);
            }
          }
        }
      }
    }
  } else {
    const int64_t channel_groups = (info.out_channels + 3) / 4;
    const size_t work_items =
        static_cast<size_t>(batch * channel_groups * output_length);
    const float* x_values = x.values.data();
    const float* weight_values = weight.data();
    const float* bias_values = bias.data();
    float* output_values = output.values.data();
    parallel_for_chunks(work_items, 64, [&](size_t begin, size_t end) {
      for (size_t item = begin; item < end; ++item) {
        const int64_t t =
            static_cast<int64_t>(item % static_cast<size_t>(output_length));
        const size_t group_item = item / static_cast<size_t>(output_length);
        const int64_t group =
            static_cast<int64_t>(group_item % static_cast<size_t>(channel_groups));
        const int64_t b =
            static_cast<int64_t>(group_item / static_cast<size_t>(channel_groups));
        const int64_t oc0 = group * 4;
        const int64_t lanes = std::min<int64_t>(4, info.out_channels - oc0);
        float sums[4] = {
            bias_values[static_cast<size_t>(oc0)],
            lanes > 1 ? bias_values[static_cast<size_t>(oc0 + 1)] : 0.0f,
            lanes > 2 ? bias_values[static_cast<size_t>(oc0 + 2)] : 0.0f,
            lanes > 3 ? bias_values[static_cast<size_t>(oc0 + 3)] : 0.0f};
        const int64_t input_t0 = t * info.stride - info.padding;
        const int64_t k_begin = std::max<int64_t>(0, -input_t0);
        const int64_t k_end =
            std::min<int64_t>(info.kernel_size, input_length - input_t0);
        if (k_begin < k_end) {
          for (int64_t ic = 0; ic < info.in_channels; ++ic) {
            const size_t input_base =
                static_cast<size_t>((b * info.in_channels + ic) * input_length);
            for (int64_t k = k_begin; k < k_end; ++k) {
              const float input_value =
                  x_values[input_base + static_cast<size_t>(input_t0 + k)];
              for (int64_t lane = 0; lane < lanes; ++lane) {
                const int64_t oc = oc0 + lane;
                const size_t weight_offset =
                    static_cast<size_t>((oc * info.in_channels + ic) *
                                        info.kernel_size + k);
                sums[static_cast<size_t>(lane)] +=
                    input_value * weight_values[weight_offset];
              }
            }
          }
        }
        for (int64_t lane = 0; lane < lanes; ++lane) {
          const int64_t oc = oc0 + lane;
          output_values[static_cast<size_t>((b * info.out_channels + oc) *
                                            output_length + t)] =
              sums[static_cast<size_t>(lane)];
          }
      }
    });
  }

  return output;
}

FloatTensorData hifigan_conv1d_forward_internal(const HifiganConv1dInfo& info,
                                                const FloatTensorData& x,
                                                const HifiganConv1dWeights& weights,
                                                const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0 ||
      info.stride <= 0 || info.dilation <= 0) {
    throw Error(std::string(owner) + " Conv1d dimensions must be positive");
  }
  if (info.padding < 0) {
    throw Error(std::string(owner) + " Conv1d padding must be non-negative");
  }
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t total =
      checked_shape_count(x.shape, "HiFi-GAN Conv1d tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }

  const int64_t weight_count = checked_mul_positive(
      checked_mul_positive(info.out_channels,
                           info.in_channels,
                           "HiFi-GAN Conv1d weight shape is too large"),
      info.kernel_size,
      "HiFi-GAN Conv1d weight shape is too large");
  if (weights.weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " Conv1d weight size does not match layer");
  }
  if (info.bias) {
    if (weights.bias.size() != static_cast<size_t>(info.out_channels)) {
      throw Error(std::string(owner) + " Conv1d bias size does not match layer");
    }
  } else if (!weights.bias.empty()) {
    throw Error(std::string(owner) + " Conv1d bias must be empty for bias-free layer");
  }

  int64_t effective_kernel = 1;
  if (info.kernel_size > 1) {
    effective_kernel = checked_add_positive(
        checked_mul_positive(info.dilation,
                             info.kernel_size - 1,
                             "HiFi-GAN Conv1d effective kernel is too large"),
        1,
        "HiFi-GAN Conv1d effective kernel is too large");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t input_length = x.shape.at(2);
  int64_t output_length = 0;
  if (info.transposed) {
    if (input_length > 1 &&
        info.stride > std::numeric_limits<int64_t>::max() / (input_length - 1)) {
      throw Error(std::string(owner) + " Conv1d output length is too large");
    }
    int64_t base = (input_length - 1) * info.stride;
    if (info.padding > std::numeric_limits<int64_t>::max() / 2) {
      throw Error(std::string(owner) + " Conv1d output length is too large");
    }
    base -= info.padding * 2;
    if (base > std::numeric_limits<int64_t>::max() - effective_kernel) {
      throw Error(std::string(owner) + " Conv1d output length is too large");
    }
    output_length = base + effective_kernel;
  } else {
    if (info.padding > std::numeric_limits<int64_t>::max() / 2) {
      throw Error(std::string(owner) + " Conv1d padded length is too large");
    }
    const int64_t padded_length =
        checked_add_positive(input_length,
                             info.padding * 2,
                             "HiFi-GAN Conv1d padded length is too large");
    const int64_t numerator = padded_length - effective_kernel;
    if (numerator < 0) {
      throw Error(std::string(owner) + " Conv1d output length must be positive");
    }
    output_length = numerator / info.stride + 1;
  }
  if (output_length <= 0) {
    throw Error(std::string(owner) + " Conv1d output length must be positive");
  }

  FloatTensorData output;
  output.shape = {batch, info.out_channels, output_length};
  const int64_t output_count =
      checked_shape_count(output.shape, "HiFi-GAN Conv1d output shape is too large");
  output.values.resize(static_cast<size_t>(output_count));
  const float* x_values = x.values.data();
  const float* weight_values = weights.weight.data();
  const float* bias_values = info.bias ? weights.bias.data() : nullptr;
  float* output_values = output.values.data();

  if (info.transposed) {
    const int64_t channel_groups = (info.out_channels + 3) / 4;
    const size_t work_items =
        static_cast<size_t>(batch * channel_groups * output_length);
    parallel_for_chunks(work_items, 64, [&](size_t begin, size_t end) {
      for (size_t item = begin; item < end; ++item) {
        const int64_t t =
            static_cast<int64_t>(item % static_cast<size_t>(output_length));
        const size_t group_item = item / static_cast<size_t>(output_length);
        const int64_t group =
            static_cast<int64_t>(group_item % static_cast<size_t>(channel_groups));
        const int64_t b =
            static_cast<int64_t>(group_item / static_cast<size_t>(channel_groups));
        const int64_t oc0 = group * 4;
        const int64_t lanes = std::min<int64_t>(4, info.out_channels - oc0);
        float sums[4] = {
            info.bias ? bias_values[static_cast<size_t>(oc0)] : 0.0f,
            info.bias && lanes > 1 ? bias_values[static_cast<size_t>(oc0 + 1)] : 0.0f,
            info.bias && lanes > 2 ? bias_values[static_cast<size_t>(oc0 + 2)] : 0.0f,
            info.bias && lanes > 3 ? bias_values[static_cast<size_t>(oc0 + 3)] : 0.0f};
        const int64_t base = t + info.padding;
        for (int64_t ic = 0; ic < info.in_channels; ++ic) {
          if (info.dilation == 1) {
            int64_t input_begin = ceil_div_positive_denominator(
                base - (info.kernel_size - 1), info.stride);
            int64_t input_end =
                floor_div_positive_denominator(base, info.stride);
            input_begin = std::max<int64_t>(input_begin, 0);
            input_end = std::min<int64_t>(input_end, input_length - 1);
            for (int64_t input_t = input_begin; input_t <= input_end; ++input_t) {
              const int64_t k = base - input_t * info.stride;
              const float input_value =
                  x_values[static_cast<size_t>((b * info.in_channels + ic) *
                                               input_length + input_t)];
              for (int64_t lane = 0; lane < lanes; ++lane) {
                const int64_t oc = oc0 + lane;
                const size_t weight_offset =
                    static_cast<size_t>((ic * info.out_channels + oc) *
                                        info.kernel_size + k);
                sums[static_cast<size_t>(lane)] +=
                    input_value * weight_values[weight_offset];
              }
            }
          } else {
            for (int64_t input_t = 0; input_t < input_length; ++input_t) {
              const int64_t remainder = base - input_t * info.stride;
              if (remainder < 0 || remainder % info.dilation != 0) {
                continue;
              }
              const int64_t k = remainder / info.dilation;
              if (k < 0 || k >= info.kernel_size) {
                continue;
              }
              const float input_value =
                  x_values[static_cast<size_t>((b * info.in_channels + ic) *
                                               input_length + input_t)];
              for (int64_t lane = 0; lane < lanes; ++lane) {
                const int64_t oc = oc0 + lane;
                const size_t weight_offset =
                    static_cast<size_t>((ic * info.out_channels + oc) *
                                        info.kernel_size + k);
                sums[static_cast<size_t>(lane)] +=
                    input_value * weight_values[weight_offset];
              }
            }
          }
        }
        for (int64_t lane = 0; lane < lanes; ++lane) {
          const int64_t oc = oc0 + lane;
          output_values[static_cast<size_t>((b * info.out_channels + oc) *
                                            output_length + t)] =
              sums[static_cast<size_t>(lane)];
        }
      }
    });
  } else {
    const int64_t channel_groups = (info.out_channels + 3) / 4;
    const size_t work_items =
        static_cast<size_t>(batch * channel_groups * output_length);
    parallel_for_chunks(work_items, 64, [&](size_t begin, size_t end) {
      for (size_t item = begin; item < end; ++item) {
        const int64_t t =
            static_cast<int64_t>(item % static_cast<size_t>(output_length));
        const size_t group_item = item / static_cast<size_t>(output_length);
        const int64_t group =
            static_cast<int64_t>(group_item % static_cast<size_t>(channel_groups));
        const int64_t b =
            static_cast<int64_t>(group_item / static_cast<size_t>(channel_groups));
        const int64_t oc0 = group * 4;
        const int64_t lanes = std::min<int64_t>(4, info.out_channels - oc0);
        float sums[4] = {
            info.bias ? bias_values[static_cast<size_t>(oc0)] : 0.0f,
            info.bias && lanes > 1 ? bias_values[static_cast<size_t>(oc0 + 1)] : 0.0f,
            info.bias && lanes > 2 ? bias_values[static_cast<size_t>(oc0 + 2)] : 0.0f,
            info.bias && lanes > 3 ? bias_values[static_cast<size_t>(oc0 + 3)] : 0.0f};
        const int64_t input_t0 = t * info.stride - info.padding;
        for (int64_t ic = 0; ic < info.in_channels; ++ic) {
          const size_t input_base =
              static_cast<size_t>((b * info.in_channels + ic) * input_length);
          for (int64_t k = 0; k < info.kernel_size; ++k) {
            const int64_t input_t = input_t0 + k * info.dilation;
            if (input_t < 0 || input_t >= input_length) {
              continue;
            }
            const float input_value =
                x_values[input_base + static_cast<size_t>(input_t)];
            for (int64_t lane = 0; lane < lanes; ++lane) {
              const int64_t oc = oc0 + lane;
              const size_t weight_offset =
                  static_cast<size_t>((oc * info.in_channels + ic) *
                                      info.kernel_size + k);
              sums[static_cast<size_t>(lane)] +=
                  input_value * weight_values[weight_offset];
            }
          }
        }
        for (int64_t lane = 0; lane < lanes; ++lane) {
          const int64_t oc = oc0 + lane;
          output_values[static_cast<size_t>((b * info.out_channels + oc) *
                                            output_length + t)] =
              sums[static_cast<size_t>(lane)];
        }
      }
    });
  }

  return output;
}

FloatTensorData hifigan_add_rank3_tensors(const FloatTensorData& lhs,
                                          const FloatTensorData& rhs,
                                          const char* owner) {
  if (lhs.shape.size() != 3 || rhs.shape.size() != 3) {
    throw Error(std::string(owner) + " residual tensors must have rank 3");
  }
  if (lhs.shape != rhs.shape) {
    throw Error(std::string(owner) + " residual tensor shapes must match");
  }
  const int64_t count =
      checked_shape_count(lhs.shape, "HiFi-GAN residual shape is too large");
  if (lhs.values.size() != static_cast<size_t>(count) ||
      rhs.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " residual tensor shape does not match values");
  }
  FloatTensorData output;
  output.shape = lhs.shape;
  output.values.resize(lhs.values.size());
  for (size_t i = 0; i < lhs.values.size(); ++i) {
    output.values.at(i) = lhs.values.at(i) + rhs.values.at(i);
  }
  return output;
}

FloatTensorData hifigan_reflection_pad1d(const FloatTensorData& input,
                                         int64_t left,
                                         int64_t right,
                                         const char* owner) {
  if (left < 0 || right < 0) {
    throw Error(std::string(owner) + " reflection padding must be non-negative");
  }
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "HiFi-GAN reflection-pad input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  const int64_t output_time = checked_add_positive(
      checked_add_positive(time, left, "HiFi-GAN reflection-pad output is too large"),
      right,
      "HiFi-GAN reflection-pad output is too large");
  FloatTensorData output;
  output.shape = {batch, channels, output_time};
  output.values.assign(static_cast<size_t>(batch * channels * output_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < output_time; ++t) {
        const int64_t source_t = reflect_index(t - left, time);
        const size_t src =
            static_cast<size_t>((b * channels + c) * time + source_t);
        const size_t dst =
            static_cast<size_t>((b * channels + c) * output_time + t);
        output.values.at(dst) = input.values.at(src);
      }
    }
  }
  return output;
}

FloatTensorData nearest_upsample1d_forward(const FloatTensorData& input,
                                           const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "nearest upsample input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t input_length = input.shape.at(2);
  const int64_t output_length = upsample1d_output_length(input_length);
  FloatTensorData output;
  output.shape = {batch, channels, output_length};
  output.values.assign(
      static_cast<size_t>(batch * channels * output_length), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < input_length; ++t) {
        const float value =
            input.values.at(static_cast<size_t>((b * channels + c) * input_length + t));
        output.values.at(static_cast<size_t>((b * channels + c) *
                                             output_length + t * 2)) = value;
        output.values.at(static_cast<size_t>((b * channels + c) *
                                             output_length + t * 2 + 1)) = value;
      }
    }
  }
  return output;
}

FloatTensorData nearest_upsample1d_forward_scale(const FloatTensorData& input,
                                                 int64_t scale,
                                                 const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  if (scale <= 0) {
    throw Error(std::string(owner) + " nearest scale must be positive");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "nearest upsample input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t input_length = input.shape.at(2);
  const int64_t output_length =
      checked_mul_positive(input_length, scale, "nearest upsample output length is too large");
  FloatTensorData output;
  output.shape = {batch, channels, output_length};
  output.values.assign(
      static_cast<size_t>(batch * channels * output_length), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < input_length; ++t) {
        const float value =
            input.values.at(static_cast<size_t>((b * channels + c) * input_length + t));
        for (int64_t repeat = 0; repeat < scale; ++repeat) {
          output.values.at(static_cast<size_t>((b * channels + c) * output_length +
                                               t * scale + repeat)) = value;
        }
      }
    }
  }
  return output;
}

FloatTensorData hifigan_upsample_f0_to_time_channels(const FloatTensorData& f0,
                                                      int64_t scale) {
  if (f0.shape.size() != 2) {
    throw Error("HiFTGenerator f0 predictor output rank must be 2");
  }
  const int64_t f0_count =
      checked_shape_count(f0.shape, "HiFTGenerator f0 shape is too large");
  if (f0.values.size() != static_cast<size_t>(f0_count)) {
    throw Error("HiFTGenerator f0 shape does not match values");
  }
  const int64_t batch = f0.shape.at(0);
  const int64_t time = f0.shape.at(1);
  FloatTensorData f0_channels_time;
  f0_channels_time.shape = {batch, 1, time};
  f0_channels_time.values = f0.values;
  return matcha_channels_time_to_time_channels(
      nearest_upsample1d_forward_scale(f0_channels_time, scale, "HiFTGenerator f0"),
      1,
      "HiFTGenerator f0");
}

void hifigan_apply_cache_source(FloatTensorData& source,
                                const FloatTensorData& cache_source) {
  const bool has_cache =
      !cache_source.shape.empty() || !cache_source.values.empty();
  if (!has_cache) {
    return;
  }
  if (cache_source.shape.size() != 3 || cache_source.shape.at(1) != 1) {
    throw Error("HiFTGenerator cache_source rank must be [B, 1, T]");
  }
  if (source.shape.size() != 3 || source.shape.at(1) != 1) {
    throw Error("HiFTGenerator source rank must be [B, 1, T]");
  }
  const int64_t cache_batch = cache_source.shape.at(0);
  const int64_t cache_time = cache_source.shape.at(2);
  if (cache_batch != source.shape.at(0)) {
    throw Error("HiFTGenerator cache_source batch must match source");
  }
  if (cache_time < 0) {
    throw Error("HiFTGenerator cache_source time must be non-negative");
  }
  if (cache_time == 0) {
    if (!cache_source.values.empty()) {
      throw Error("HiFTGenerator empty cache_source must not contain values");
    }
    return;
  }
  const int64_t cache_count =
      checked_shape_count(cache_source.shape,
                          "HiFTGenerator cache_source shape is too large");
  if (cache_source.values.size() != static_cast<size_t>(cache_count)) {
    throw Error("HiFTGenerator cache_source shape does not match values");
  }
  if (cache_time > source.shape.at(2)) {
    throw Error("HiFTGenerator cache_source time exceeds generated source");
  }
  const int64_t source_time = source.shape.at(2);
  for (int64_t b = 0; b < source.shape.at(0); ++b) {
    for (int64_t t = 0; t < cache_time; ++t) {
      source.values.at(static_cast<size_t>(b * source_time + t)) =
          cache_source.values.at(static_cast<size_t>(b * cache_time + t));
    }
  }
}

FloatTensorData matcha_group_norm_rank3(const FloatTensorData& x,
                                        int64_t groups,
                                        int64_t channels,
                                        const std::vector<float>& weight,
                                        const std::vector<float>& bias,
                                        double eps,
                                        const char* owner) {
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " GroupNorm input rank must be 3");
  }
  if (groups <= 0 || channels <= 0) {
    throw Error(std::string(owner) + " GroupNorm dimensions must be positive");
  }
  if (channels % groups != 0) {
    throw Error(std::string(owner) + " GroupNorm channels must be divisible by groups");
  }
  if (eps <= 0.0) {
    throw Error(std::string(owner) + " GroupNorm eps must be positive");
  }
  const int64_t total =
      checked_shape_count(x.shape, "GroupNorm tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " GroupNorm tensor shape does not match values");
  }
  if (x.shape.at(1) != channels) {
    throw Error(std::string(owner) + " GroupNorm channel count does not match layer");
  }
  if (weight.size() != static_cast<size_t>(channels) ||
      bias.size() != static_cast<size_t>(channels)) {
    throw Error(std::string(owner) + " GroupNorm weight/bias size must match channels");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t time = x.shape.at(2);
  const int64_t channels_per_group = channels / groups;
  const double group_count = static_cast<double>(channels_per_group * time);
  FloatTensorData output;
  output.shape = x.shape;
  output.values.resize(x.values.size());

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t group = 0; group < groups; ++group) {
      const int64_t channel_begin = group * channels_per_group;
      const int64_t channel_end = channel_begin + channels_per_group;
      double mean = 0.0;
      for (int64_t c = channel_begin; c < channel_end; ++c) {
        for (int64_t t = 0; t < time; ++t) {
          mean += static_cast<double>(
              x.values.at(static_cast<size_t>((b * channels + c) * time + t)));
        }
      }
      mean /= group_count;

      double variance = 0.0;
      for (int64_t c = channel_begin; c < channel_end; ++c) {
        for (int64_t t = 0; t < time; ++t) {
          const double centered =
              static_cast<double>(
                  x.values.at(static_cast<size_t>((b * channels + c) * time + t))) -
              mean;
          variance += centered * centered;
        }
      }
      variance /= group_count;
      const double inv_std = 1.0 / std::sqrt(variance + eps);

      for (int64_t c = channel_begin; c < channel_end; ++c) {
        for (int64_t t = 0; t < time; ++t) {
          const size_t offset = static_cast<size_t>((b * channels + c) * time + t);
          const double normalized = (static_cast<double>(x.values.at(offset)) - mean) * inv_std;
          output.values.at(offset) = static_cast<float>(
              normalized * static_cast<double>(weight.at(static_cast<size_t>(c))) +
              static_cast<double>(bias.at(static_cast<size_t>(c))));
        }
      }
    }
  }

  return output;
}

double matcha_timestep_activation(double x,
                                  const std::string& activation_fn,
                                  const char* owner) {
  if (activation_fn.empty()) {
    return x;
  }
  if (activation_fn == "silu" || activation_fn == "swish") {
    return silu(x);
  }
  if (activation_fn == "mish") {
    return mish(x);
  }
  if (activation_fn == "gelu") {
    return matcha_gelu(x, false);
  }
  if (activation_fn == "gelu-approximate") {
    return matcha_gelu(x, true);
  }
  if (activation_fn == "relu") {
    return std::max(0.0, x);
  }
  throw Error(std::string(owner) + " unsupported activation: " + activation_fn);
}

void apply_matcha_timestep_activation(FloatTensorData& tensor,
                                      const std::string& activation_fn,
                                      const char* owner) {
  if (activation_fn.empty()) {
    return;
  }
  for (float& value : tensor.values) {
    value = static_cast<float>(
        matcha_timestep_activation(static_cast<double>(value), activation_fn, owner));
  }
}

double s3_activation_value(double x, const std::string& activation_fn, const char* owner) {
  if (activation_fn == "swish") {
    return silu(x);
  }
  if (activation_fn == "relu") {
    return std::max(0.0, x);
  }
  if (activation_fn == "gelu") {
    return matcha_gelu(x, false);
  }
  if (activation_fn == "tanh") {
    return std::tanh(x);
  }
  if (activation_fn == "hardtanh") {
    return std::max(-1.0, std::min(1.0, x));
  }
  if (activation_fn == "selu") {
    constexpr double scale = 1.0507009873554805;
    constexpr double alpha = 1.6732632423543772;
    return scale * (x > 0.0 ? x : alpha * (std::exp(x) - 1.0));
  }
  throw Error(std::string(owner) + " unsupported activation: " + activation_fn);
}

void apply_s3_activation(FloatTensorData& tensor,
                         const std::string& activation_fn,
                         const char* owner) {
  for (float& value : tensor.values) {
    value = static_cast<float>(
        s3_activation_value(static_cast<double>(value), activation_fn, owner));
  }
}

bool s3_convolution_mask_keep(const FloatTensorData* mask_pad,
                              int64_t batch,
                              int64_t time,
                              int64_t b,
                              int64_t t) {
  if (mask_pad == nullptr || mask_pad->shape.empty()) {
    return true;
  }
  if (mask_pad->shape.size() != 3) {
    throw Error("S3 ConvolutionModule mask_pad rank must be 3");
  }
  if (mask_pad->shape.at(2) == 0) {
    return true;
  }
  const int64_t mask_count =
      checked_shape_count(mask_pad->shape, "S3 ConvolutionModule mask_pad shape is too large");
  if (mask_pad->values.size() != static_cast<size_t>(mask_count)) {
    throw Error("S3 ConvolutionModule mask_pad shape does not match values");
  }
  if (mask_pad->shape.at(0) != batch || mask_pad->shape.at(1) != 1 ||
      mask_pad->shape.at(2) != time) {
    throw Error("S3 ConvolutionModule mask_pad shape must be [B, 1, T]");
  }
  return mask_pad->values.at(static_cast<size_t>(b * time + t)) != 0.0f;
}

void s3_convolution_apply_mask(FloatTensorData& channels_time,
                               const FloatTensorData* mask_pad,
                               const char* owner) {
  if (mask_pad == nullptr || mask_pad->shape.empty() ||
      (mask_pad->shape.size() == 3 && mask_pad->shape.at(2) == 0)) {
    return;
  }
  if (channels_time.shape.size() != 3) {
    throw Error(std::string(owner) + " tensor rank must be 3");
  }
  const int64_t count =
      checked_shape_count(channels_time.shape,
                          "S3 ConvolutionModule masked tensor shape is too large");
  if (channels_time.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  const int64_t batch = channels_time.shape.at(0);
  const int64_t channels = channels_time.shape.at(1);
  const int64_t time = channels_time.shape.at(2);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      if (s3_convolution_mask_keep(mask_pad, batch, time, b, t)) {
        continue;
      }
      for (int64_t c = 0; c < channels; ++c) {
        channels_time.values.at(static_cast<size_t>((b * channels + c) * time + t)) =
            0.0f;
      }
    }
  }
}

FloatTensorData s3_conv1d_layer_forward_internal(const S3Conv1dLayerInfo& info,
                                                 const FloatTensorData& x,
                                                 const std::vector<float>& weight,
                                                 const std::vector<float>& bias,
                                                 const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0 ||
      info.stride <= 0 || info.groups <= 0) {
    throw Error(std::string(owner) + " Conv1d dimensions must be positive");
  }
  if (info.padding < 0) {
    throw Error(std::string(owner) + " Conv1d padding must be non-negative");
  }
  if ((info.in_channels % info.groups) != 0 ||
      (info.out_channels % info.groups) != 0) {
    throw Error(std::string(owner) + " Conv1d channels must be divisible by groups");
  }
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "S3 Conv1d input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error(std::string(owner) + " input shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }
  const int64_t channels_per_group = info.in_channels / info.groups;
  const int64_t outputs_per_group = info.out_channels / info.groups;
  const int64_t weight_count = checked_mul_positive(
      checked_mul_positive(info.out_channels,
                           channels_per_group,
                           "S3 Conv1d weight shape is too large"),
      info.kernel_size,
      "S3 Conv1d weight shape is too large");
  if (weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " Conv1d weight size does not match layer");
  }
  if (info.bias) {
    if (bias.size() != static_cast<size_t>(info.out_channels)) {
      throw Error(std::string(owner) + " Conv1d bias size does not match layer");
    }
  } else if (!bias.empty()) {
    throw Error(std::string(owner) + " Conv1d bias must be empty when bias is disabled");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t input_length = x.shape.at(2);
  if (info.padding > std::numeric_limits<int64_t>::max() / 2) {
    throw Error(std::string(owner) + " Conv1d padded length is too large");
  }
  const int64_t padded_length =
      checked_add_positive(input_length,
                           info.padding * 2,
                           "S3 Conv1d padded length is too large");
  const int64_t numerator = padded_length - info.kernel_size;
  if (numerator < 0) {
    throw Error(std::string(owner) + " Conv1d output length must be positive");
  }
  const int64_t output_length = numerator / info.stride + 1;
  if (output_length <= 0) {
    throw Error(std::string(owner) + " Conv1d output length must be positive");
  }

  FloatTensorData output;
  output.shape = {batch, info.out_channels, output_length};
  output.values.assign(static_cast<size_t>(batch * info.out_channels * output_length),
                       0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t oc = 0; oc < info.out_channels; ++oc) {
      const int64_t group = oc / outputs_per_group;
      const int64_t input_channel_base = group * channels_per_group;
      for (int64_t t = 0; t < output_length; ++t) {
        double sum = info.bias ? static_cast<double>(bias.at(static_cast<size_t>(oc)))
                               : 0.0;
        for (int64_t group_ic = 0; group_ic < channels_per_group; ++group_ic) {
          const int64_t ic = input_channel_base + group_ic;
          for (int64_t k = 0; k < info.kernel_size; ++k) {
            const int64_t input_t = t * info.stride + k - info.padding;
            if (input_t < 0 || input_t >= input_length) {
              continue;
            }
            const size_t input_offset =
                static_cast<size_t>((b * info.in_channels + ic) * input_length + input_t);
            const size_t weight_offset =
                static_cast<size_t>((oc * channels_per_group + group_ic) *
                                        info.kernel_size +
                                    k);
            sum += static_cast<double>(x.values.at(input_offset)) *
                   static_cast<double>(weight.at(weight_offset));
          }
        }
        output.values.at(static_cast<size_t>((b * info.out_channels + oc) *
                                             output_length + t)) =
            static_cast<float>(sum);
      }
    }
  }
  return output;
}

FloatTensorData s3_batch_norm1d_eval(const FloatTensorData& input,
                                     const std::vector<float>& weight,
                                     const std::vector<float>& bias,
                                     const std::vector<float>& running_mean,
                                     const std::vector<float>& running_var,
                                     double eps,
                                     const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " BatchNorm input rank must be 3");
  }
  if (eps <= 0.0) {
    throw Error(std::string(owner) + " BatchNorm eps must be positive");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "S3 BatchNorm input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " BatchNorm input shape does not match values");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  if (weight.size() != static_cast<size_t>(channels) ||
      bias.size() != static_cast<size_t>(channels) ||
      running_mean.size() != static_cast<size_t>(channels) ||
      running_var.size() != static_cast<size_t>(channels)) {
    throw Error(std::string(owner) + " BatchNorm weights must match channels");
  }

  FloatTensorData output;
  output.shape = input.shape;
  output.values.resize(input.values.size());
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      const double scale =
          static_cast<double>(weight.at(static_cast<size_t>(c))) /
          std::sqrt(static_cast<double>(running_var.at(static_cast<size_t>(c))) + eps);
      const double offset = static_cast<double>(bias.at(static_cast<size_t>(c))) -
                            static_cast<double>(running_mean.at(static_cast<size_t>(c))) *
                                scale;
      for (int64_t t = 0; t < time; ++t) {
        const size_t value_offset =
            static_cast<size_t>((b * channels + c) * time + t);
        output.values.at(value_offset) =
            static_cast<float>(static_cast<double>(input.values.at(value_offset)) *
                                   scale +
                               offset);
      }
    }
  }
  return output;
}

FloatTensorData s3_glu_channels(const FloatTensorData& input,
                                int64_t channels,
                                const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " GLU input rank must be 3");
  }
  const int64_t count =
      checked_shape_count(input.shape, "S3 GLU input shape is too large");
  if (input.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " GLU input shape does not match values");
  }
  if (channels <= 0 || input.shape.at(1) != checked_mul_positive(2, channels,
                                                                 "S3 GLU channel count is too large")) {
    throw Error(std::string(owner) + " GLU channel count does not match layer");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t time = input.shape.at(2);
  FloatTensorData output;
  output.shape = {batch, channels, time};
  output.values.assign(static_cast<size_t>(batch * channels * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < time; ++t) {
        const size_t lhs_offset =
            static_cast<size_t>((b * input.shape.at(1) + c) * time + t);
        const size_t rhs_offset =
            static_cast<size_t>((b * input.shape.at(1) + channels + c) * time + t);
        const double gate =
            1.0 / (1.0 + std::exp(-static_cast<double>(input.values.at(rhs_offset))));
        output.values.at(static_cast<size_t>((b * channels + c) * time + t)) =
            static_cast<float>(static_cast<double>(input.values.at(lhs_offset)) * gate);
      }
    }
  }
  return output;
}

FloatTensorData s3_concat_rank3_time(const FloatTensorData& lhs,
                                     const FloatTensorData& rhs,
                                     const char* owner) {
  if (lhs.shape.size() != 3 || rhs.shape.size() != 3) {
    throw Error(std::string(owner) + " cache concat tensors must have rank 3");
  }
  const int64_t lhs_count =
      checked_shape_count(lhs.shape, "S3 cache concat lhs shape is too large");
  const int64_t rhs_count =
      checked_shape_count(rhs.shape, "S3 cache concat rhs shape is too large");
  if (lhs.values.size() != static_cast<size_t>(lhs_count) ||
      rhs.values.size() != static_cast<size_t>(rhs_count)) {
    throw Error(std::string(owner) + " cache concat tensor shape does not match values");
  }
  if (lhs.shape.at(0) != rhs.shape.at(0) || lhs.shape.at(1) != rhs.shape.at(1)) {
    throw Error(std::string(owner) + " cache concat batch/channel dimensions must match");
  }
  const int64_t batch = lhs.shape.at(0);
  const int64_t channels = lhs.shape.at(1);
  const int64_t lhs_time = lhs.shape.at(2);
  const int64_t rhs_time = rhs.shape.at(2);
  const int64_t output_time =
      checked_add_positive(lhs_time, rhs_time, "S3 cache concat time is too large");
  FloatTensorData output;
  output.shape = {batch, channels, output_time};
  output.values.assign(static_cast<size_t>(batch * channels * output_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < lhs_time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * output_time + t)) =
            lhs.values.at(static_cast<size_t>((b * channels + c) * lhs_time + t));
      }
      for (int64_t t = 0; t < rhs_time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * output_time +
                                             lhs_time + t)) =
            rhs.values.at(static_cast<size_t>((b * channels + c) * rhs_time + t));
      }
    }
  }
  return output;
}

FloatTensorData s3_slice_rank3_time_suffix(const FloatTensorData& input,
                                           int64_t output_time,
                                           const char* owner) {
  if (input.shape.size() != 3) {
    throw Error(std::string(owner) + " suffix input rank must be 3");
  }
  if (output_time < 0) {
    throw Error(std::string(owner) + " suffix output time must be non-negative");
  }
  const int64_t count =
      checked_shape_count(input.shape, "S3 suffix input shape is too large");
  if (input.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " suffix input shape does not match values");
  }
  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  if (output_time > time) {
    throw Error(std::string(owner) + " suffix output time exceeds input time");
  }
  FloatTensorData output;
  output.shape = {batch, channels, output_time};
  output.values.assign(static_cast<size_t>(batch * channels * output_time), 0.0f);
  const int64_t start = time - output_time;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < output_time; ++t) {
        output.values.at(static_cast<size_t>((b * channels + c) * output_time + t)) =
            input.values.at(static_cast<size_t>((b * channels + c) * time + start + t));
      }
    }
  }
  return output;
}

bool s3_attention_mask_is_valid(const FloatTensorData& mask,
                                int64_t batch,
                                int64_t query_time,
                                int64_t key_time,
                                int64_t b,
                                int64_t tq,
                                int64_t tk) {
  if (mask.shape.size() != 3) {
    throw Error("S3 attention mask rank must be 3");
  }
  if (mask.shape.at(0) != batch || mask.shape.at(2) != key_time) {
    throw Error("S3 attention mask dimensions must match scores");
  }
  if (mask.shape.at(1) != 1 && mask.shape.at(1) != query_time) {
    throw Error("S3 attention mask query dimension must be 1 or match query time");
  }
  const int64_t mask_query = mask.shape.at(1) == 1 ? 0 : tq;
  return mask.values.at(static_cast<size_t>((b * mask.shape.at(1) + mask_query) *
                                                key_time +
                                            tk)) != 0.0f;
}

std::vector<double> s3_rel_shift_scores(const std::vector<double>& input,
                                        int64_t batch,
                                        int64_t heads,
                                        int64_t query_time,
                                        int64_t pos_time,
                                        int64_t keep_time) {
  if (keep_time <= 0 || keep_time > pos_time) {
    throw Error("S3 relative attention shift keep_time is out of range");
  }
  std::vector<double> output(
      static_cast<size_t>(batch * heads * query_time * keep_time), 0.0);
  const int64_t padded_cols = pos_time + 1;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      std::vector<double> padded(
          static_cast<size_t>(query_time * padded_cols), 0.0);
      for (int64_t tq = 0; tq < query_time; ++tq) {
        for (int64_t p = 0; p < pos_time; ++p) {
          padded.at(static_cast<size_t>(tq * padded_cols + p + 1)) =
              input.at(static_cast<size_t>(((b * heads + h) * query_time + tq) *
                                               pos_time +
                                           p));
        }
      }

      std::vector<double> shifted(
          static_cast<size_t>(query_time * pos_time), 0.0);
      for (int64_t flat = 0; flat < query_time * pos_time; ++flat) {
        const int64_t viewed_row = 1 + flat / query_time;
        const int64_t viewed_col = flat % query_time;
        shifted.at(static_cast<size_t>(flat)) =
            padded.at(static_cast<size_t>(viewed_row * query_time + viewed_col));
      }

      for (int64_t tq = 0; tq < query_time; ++tq) {
        for (int64_t tk = 0; tk < keep_time; ++tk) {
          output.at(static_cast<size_t>(((b * heads + h) * query_time + tq) *
                                           keep_time +
                                       tk)) =
              shifted.at(static_cast<size_t>(tq * pos_time + tk));
        }
      }
    }
  }
  return output;
}

struct S3AttentionCacheState {
  FloatTensorData key;
  FloatTensorData value;
  FloatTensorData cache;
};

bool s3_attention_cache_is_empty(const FloatTensorData* cache) {
  if (cache == nullptr) {
    return true;
  }
  if (cache->shape.empty()) {
    if (!cache->values.empty()) {
      throw Error("S3 attention empty cache shape must not contain values");
    }
    return true;
  }
  if (cache->shape.size() != 4) {
    throw Error("S3 attention cache rank must be 4");
  }
  for (const int64_t dim : cache->shape) {
    if (dim < 0) {
      throw Error("S3 attention cache dimensions must be non-negative");
    }
  }
  if (cache->shape.at(0) == 0) {
    if (!cache->values.empty()) {
      throw Error("S3 attention empty cache must not contain values");
    }
    return true;
  }
  return false;
}

FloatTensorData s3_attention_cache_from_projected(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& key_projection,
    const FloatTensorData& value_projection,
    const char* owner) {
  if (key_projection.shape.size() != 3 || value_projection.shape.size() != 3) {
    throw Error(std::string(owner) + " projection tensors must have rank 3");
  }
  if (key_projection.shape != value_projection.shape) {
    throw Error(std::string(owner) + " key/value projection shapes must match");
  }
  const int64_t projection_count =
      checked_shape_count(key_projection.shape,
                          "S3 attention projection shape is too large");
  if (key_projection.values.size() != static_cast<size_t>(projection_count) ||
      value_projection.values.size() != static_cast<size_t>(projection_count)) {
    throw Error(std::string(owner) + " projection shape does not match values");
  }
  const int64_t batch = key_projection.shape.at(0);
  const int64_t time = key_projection.shape.at(1);
  const int64_t inner_dim =
      checked_mul_positive(info.n_head, info.d_k, "S3 attention inner dim is too large");
  if (key_projection.shape.at(2) != inner_dim) {
    throw Error(std::string(owner) + " projection channel count does not match layer");
  }

  FloatTensorData output;
  output.shape = {batch,
                  info.n_head,
                  time,
                  checked_mul_positive(2, info.d_k,
                                       "S3 attention cache width is too large")};
  output.values.assign(
      static_cast<size_t>(batch * info.n_head * time * output.shape.at(3)),
      0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.n_head; ++h) {
      for (int64_t t = 0; t < time; ++t) {
        for (int64_t d = 0; d < info.d_k; ++d) {
          const int64_t channel = h * info.d_k + d;
          const size_t projection_offset =
              static_cast<size_t>((b * time + t) * inner_dim + channel);
          const size_t cache_base =
              static_cast<size_t>(((b * info.n_head + h) * time + t) *
                                  output.shape.at(3));
          output.values.at(cache_base + static_cast<size_t>(d)) =
              key_projection.values.at(projection_offset);
          output.values.at(cache_base + static_cast<size_t>(info.d_k + d)) =
              value_projection.values.at(projection_offset);
        }
      }
    }
  }
  return output;
}

S3AttentionCacheState s3_attention_apply_cache(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& current_key,
    const FloatTensorData& current_value,
    const FloatTensorData* cache,
    const char* owner) {
  if (current_key.shape.size() != 3 || current_value.shape.size() != 3 ||
      current_key.shape != current_value.shape) {
    throw Error(std::string(owner) + " key/value projection shapes must match");
  }
  const int64_t current_count =
      checked_shape_count(current_key.shape,
                          "S3 attention current projection shape is too large");
  if (current_key.values.size() != static_cast<size_t>(current_count) ||
      current_value.values.size() != static_cast<size_t>(current_count)) {
    throw Error(std::string(owner) + " current projection shape does not match values");
  }
  const int64_t batch = current_key.shape.at(0);
  const int64_t current_time = current_key.shape.at(1);
  const int64_t inner_dim =
      checked_mul_positive(info.n_head, info.d_k, "S3 attention inner dim is too large");
  if (current_key.shape.at(2) != inner_dim) {
    throw Error(std::string(owner) + " current projection channel count does not match layer");
  }

  S3AttentionCacheState state;
  if (s3_attention_cache_is_empty(cache)) {
    state.key = current_key;
    state.value = current_value;
    state.cache =
        s3_attention_cache_from_projected(info, state.key, state.value, owner);
    return state;
  }

  if (cache->shape.at(0) != batch || cache->shape.at(1) != info.n_head ||
      cache->shape.at(3) != checked_mul_positive(2, info.d_k,
                                                 "S3 attention cache width is too large")) {
    throw Error(std::string(owner) + " cache shape must be [B, H, T, 2*d_k]");
  }
  const int64_t cache_time = cache->shape.at(2);
  const int64_t cache_width = cache->shape.at(3);
  int64_t cache_value_count = 0;
  if (cache_time > 0) {
    cache_value_count =
        checked_mul_positive(checked_mul_positive(cache->shape.at(0),
                                                  cache->shape.at(1),
                                                  "S3 attention cache shape is too large"),
                             checked_mul_positive(cache_time,
                                                  cache_width,
                                                  "S3 attention cache shape is too large"),
                             "S3 attention cache shape is too large");
  }
  if (cache->values.size() != static_cast<size_t>(cache_value_count)) {
    throw Error(std::string(owner) + " cache shape does not match values");
  }

  const int64_t output_time =
      checked_add_positive(cache_time,
                           current_time,
                           "S3 attention cache time is too large");
  state.key.shape = {batch, output_time, inner_dim};
  state.value.shape = {batch, output_time, inner_dim};
  state.key.values.assign(static_cast<size_t>(batch * output_time * inner_dim), 0.0f);
  state.value.values.assign(static_cast<size_t>(batch * output_time * inner_dim), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.n_head; ++h) {
      for (int64_t t = 0; t < cache_time; ++t) {
        for (int64_t d = 0; d < info.d_k; ++d) {
          const int64_t channel = h * info.d_k + d;
          const size_t cache_base =
              static_cast<size_t>(((b * info.n_head + h) * cache_time + t) *
                                  cache_width);
          const size_t output_offset =
              static_cast<size_t>((b * output_time + t) * inner_dim + channel);
          state.key.values.at(output_offset) =
              cache->values.at(cache_base + static_cast<size_t>(d));
          state.value.values.at(output_offset) =
              cache->values.at(cache_base + static_cast<size_t>(info.d_k + d));
        }
      }
      for (int64_t t = 0; t < current_time; ++t) {
        for (int64_t d = 0; d < info.d_k; ++d) {
          const int64_t channel = h * info.d_k + d;
          const size_t current_offset =
              static_cast<size_t>((b * current_time + t) * inner_dim + channel);
          const size_t output_offset =
              static_cast<size_t>((b * output_time + cache_time + t) *
                                      inner_dim +
                                  channel);
          state.key.values.at(output_offset) = current_key.values.at(current_offset);
          state.value.values.at(output_offset) =
              current_value.values.at(current_offset);
        }
      }
    }
  }
  state.cache = s3_attention_cache_from_projected(info, state.key, state.value, owner);
  return state;
}

S3MultiHeadedAttentionForwardResult s3_attention_from_scores(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& value_projection,
    const std::vector<double>& scores,
    const S3MultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask,
    const char* owner) {
  if (value_projection.shape.size() != 3) {
    throw Error(std::string(owner) + " value projection rank must be 3");
  }
  const int64_t batch = value_projection.shape.at(0);
  const int64_t key_time = value_projection.shape.at(1);
  const int64_t inner_dim =
      checked_mul_positive(info.n_head, info.d_k, "S3 attention inner dim is too large");
  if (value_projection.shape.at(2) != inner_dim) {
    throw Error(std::string(owner) + " value projection shape does not match layer");
  }
  const int64_t value_count =
      checked_shape_count(value_projection.shape, "S3 attention value shape is too large");
  if (value_projection.values.size() != static_cast<size_t>(value_count)) {
    throw Error(std::string(owner) + " value projection shape does not match values");
  }
  if (scores.size() % static_cast<size_t>(batch * info.n_head * key_time) != 0) {
    throw Error(std::string(owner) + " score tensor size does not match layer");
  }
  const int64_t query_time = static_cast<int64_t>(
      scores.size() / static_cast<size_t>(batch * info.n_head * key_time));
  if (query_time <= 0) {
    throw Error(std::string(owner) + " query time must be positive");
  }
  if (mask != nullptr) {
    const int64_t mask_count =
        checked_shape_count(mask->shape, "S3 attention mask shape is too large");
    if (mask->values.size() != static_cast<size_t>(mask_count)) {
      throw Error(std::string(owner) + " mask shape does not match values");
    }
  }

  S3MultiHeadedAttentionForwardResult result;
  result.attention.shape = {batch, info.n_head, query_time, key_time};
  result.attention.values.assign(
      static_cast<size_t>(batch * info.n_head * query_time * key_time), 0.0f);

  FloatTensorData head_output;
  head_output.shape = {batch, query_time, inner_dim};
  head_output.values.assign(static_cast<size_t>(batch * query_time * inner_dim),
                            0.0f);

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.n_head; ++h) {
      for (int64_t tq = 0; tq < query_time; ++tq) {
        std::vector<uint8_t> valid(static_cast<size_t>(key_time), 1);
        double max_score = -std::numeric_limits<double>::infinity();
        int64_t valid_count = 0;
        for (int64_t tk = 0; tk < key_time; ++tk) {
          if (mask != nullptr &&
              !s3_attention_mask_is_valid(*mask, batch, query_time, key_time,
                                          b, tq, tk)) {
            valid.at(static_cast<size_t>(tk)) = 0;
            continue;
          }
          const double score = scores.at(
              static_cast<size_t>(((b * info.n_head + h) * query_time + tq) *
                                      key_time +
                                  tk));
          max_score = std::max(max_score, score);
          ++valid_count;
        }
        if (valid_count == 0) {
          throw Error(std::string(owner) + " attention mask removed all keys");
        }

        double denom = 0.0;
        std::vector<double> probs(static_cast<size_t>(key_time), 0.0);
        for (int64_t tk = 0; tk < key_time; ++tk) {
          if (valid.at(static_cast<size_t>(tk)) == 0) {
            continue;
          }
          const double score = scores.at(
              static_cast<size_t>(((b * info.n_head + h) * query_time + tq) *
                                      key_time +
                                  tk));
          const double exp_score = std::exp(score - max_score);
          probs.at(static_cast<size_t>(tk)) = exp_score;
          denom += exp_score;
        }
        if (denom <= 0.0) {
          throw Error(std::string(owner) + " attention softmax denominator must be positive");
        }

        for (int64_t tk = 0; tk < key_time; ++tk) {
          if (valid.at(static_cast<size_t>(tk)) == 0) {
            continue;
          }
          const float prob =
              static_cast<float>(probs.at(static_cast<size_t>(tk)) / denom);
          result.attention.values.at(
              static_cast<size_t>(((b * info.n_head + h) * query_time + tq) *
                                      key_time +
                                  tk)) = prob;
          for (int64_t d = 0; d < info.d_k; ++d) {
            const int64_t channel = h * info.d_k + d;
            const size_t v_offset =
                static_cast<size_t>((b * key_time + tk) * inner_dim + channel);
            const size_t out_offset =
                static_cast<size_t>((b * query_time + tq) * inner_dim + channel);
            head_output.values.at(out_offset) += prob * value_projection.values.at(v_offset);
          }
        }
      }
    }
  }

  result.output = matcha_linear_last_dim_optional_bias(
      head_output,
      inner_dim,
      info.n_feat,
      weights.linear_out_weight,
      &weights.linear_out_bias,
      true,
      owner);
  return result;
}

}  // namespace

FloatTensorData matcha_feed_forward_forward(
    const MatchaFeedForwardInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaFeedForwardWeights& weights) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.inner_dim <= 0) {
    throw Error("feed-forward dimensions must be positive");
  }

  int64_t proj_in_out = info.inner_dim;
  if (info.activation == MatchaFeedForwardActivationKind::Geglu) {
    proj_in_out = checked_mul_positive(
        info.inner_dim, 2, "feed-forward GEGLU projection is too large");
  }
  FloatTensorData projected = matcha_linear_last_dim(
      hidden_states,
      info.dim,
      proj_in_out,
      weights.proj_in_weight,
      weights.proj_in_bias,
      "feed-forward projection input");

  FloatTensorData activated;
  activated.shape = {projected.shape.at(0), projected.shape.at(1), info.inner_dim};
  activated.values.assign(
      static_cast<size_t>(projected.shape.at(0) * projected.shape.at(1) * info.inner_dim),
      0.0f);

  const int64_t batch = projected.shape.at(0);
  const int64_t time = projected.shape.at(1);
  if (info.activation == MatchaFeedForwardActivationKind::SnakeBeta) {
    if (weights.snake_alpha.size() != static_cast<size_t>(info.inner_dim) ||
        weights.snake_beta.size() != static_cast<size_t>(info.inner_dim)) {
      throw Error("feed-forward SnakeBeta parameter size does not match layer");
    }
  }

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      for (int64_t c = 0; c < info.inner_dim; ++c) {
        const size_t dst =
            static_cast<size_t>((b * time + t) * info.inner_dim + c);
        const size_t projected_offset =
            static_cast<size_t>((b * time + t) * proj_in_out + c);
        double value = 0.0;
        switch (info.activation) {
          case MatchaFeedForwardActivationKind::Gelu:
            value = matcha_gelu(projected.values.at(projected_offset), false);
            break;
          case MatchaFeedForwardActivationKind::GeluApproximate:
            value = matcha_gelu(projected.values.at(projected_offset), true);
            break;
          case MatchaFeedForwardActivationKind::Geglu: {
            const size_t gate_offset =
                static_cast<size_t>((b * time + t) * proj_in_out + info.inner_dim + c);
            value = static_cast<double>(projected.values.at(projected_offset)) *
                    matcha_gelu(projected.values.at(gate_offset), false);
            break;
          }
          case MatchaFeedForwardActivationKind::GegluApproximate: {
            const double x = static_cast<double>(projected.values.at(projected_offset));
            value = x * matcha_sigmoid(1.702 * x);
            break;
          }
          case MatchaFeedForwardActivationKind::SnakeBeta: {
            double alpha = static_cast<double>(weights.snake_alpha.at(static_cast<size_t>(c)));
            double beta = static_cast<double>(weights.snake_beta.at(static_cast<size_t>(c)));
            if (info.snake_beta.alpha_logscale) {
              alpha = std::exp(alpha);
              beta = std::exp(beta);
            }
            value = snake_beta(projected.values.at(projected_offset),
                               alpha,
                               beta,
                               info.snake_beta.no_div_by_zero);
            break;
          }
        }
        activated.values.at(dst) = static_cast<float>(value);
      }
    }
  }

  return matcha_linear_last_dim(activated,
                                info.inner_dim,
                                info.dim_out,
                                weights.proj_out_weight,
                                weights.proj_out_bias,
                                "feed-forward projection output");
}

MatchaAttentionForwardResult matcha_attention_forward_impl(
    const MatchaAttentionInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaAttentionWeights& weights,
    const FloatTensorData* encoder_hidden_states,
    const FloatTensorData* attention_mask,
    bool capture_attention) {
  if (info.query_dim <= 0 || info.heads <= 0 || info.dim_head <= 0) {
    throw Error("attention dimensions must be positive");
  }
  if (info.cross_attention_dim < 0) {
    throw Error("attention cross_attention_dim must be non-negative");
  }
  if (hidden_states.shape.size() != 3) {
    throw Error("attention hidden_states rank must be 3");
  }
  const int64_t hidden_count =
      checked_shape_count(hidden_states.shape,
                          "attention hidden_states shape is too large");
  if (hidden_states.values.size() != static_cast<size_t>(hidden_count)) {
    throw Error("attention hidden_states shape does not match values");
  }
  if (hidden_states.shape.at(2) != info.query_dim) {
    throw Error("attention hidden_states channel count does not match layer");
  }
  if (info.uses_cross_attention && encoder_hidden_states == nullptr) {
    throw Error("attention encoder_hidden_states are required for cross-attention");
  }

  const FloatTensorData& context =
      encoder_hidden_states == nullptr ? hidden_states : *encoder_hidden_states;
  if (context.shape.size() != 3) {
    throw Error("attention encoder_hidden_states rank must be 3");
  }
  const int64_t context_count =
      checked_shape_count(context.shape, "attention context shape is too large");
  if (context.values.size() != static_cast<size_t>(context_count)) {
    throw Error("attention encoder_hidden_states shape does not match values");
  }
  if (context.shape.at(0) != hidden_states.shape.at(0)) {
    throw Error("attention batch sizes must match");
  }
  const int64_t context_dim =
      encoder_hidden_states == nullptr || info.cross_attention_dim == 0
          ? info.query_dim
          : info.cross_attention_dim;
  if (context.shape.at(2) != context_dim) {
    throw Error("attention encoder_hidden_states channel count does not match layer");
  }

  const int64_t inner_dim =
      checked_mul_positive(info.heads, info.dim_head, "attention inner dim is too large");
  const FloatTensorData query = matcha_linear_last_dim_optional_bias(
      hidden_states,
      info.query_dim,
      inner_dim,
      weights.to_q_weight,
      &weights.to_q_bias,
      info.bias,
      "attention to_q");
  const FloatTensorData key = matcha_linear_last_dim_optional_bias(
      context,
      context_dim,
      inner_dim,
      weights.to_k_weight,
      &weights.to_k_bias,
      info.bias,
      "attention to_k");
  const FloatTensorData value = matcha_linear_last_dim_optional_bias(
      context,
      context_dim,
      inner_dim,
      weights.to_v_weight,
      &weights.to_v_bias,
      info.bias,
      "attention to_v");

  const int64_t batch = hidden_states.shape.at(0);
  const int64_t query_time = hidden_states.shape.at(1);
  const int64_t key_time = context.shape.at(1);
  MatchaAttentionForwardResult result;
  if (capture_attention) {
    result.attention.shape = {batch, info.heads, query_time, key_time};
    result.attention.values.assign(
        static_cast<size_t>(batch * info.heads * query_time * key_time), 0.0f);
  }

  FloatTensorData head_output;
  head_output.shape = {batch, query_time, inner_dim};
  head_output.values.assign(static_cast<size_t>(batch * query_time * inner_dim),
                            0.0f);
  int64_t mask_rank = 0;
  int64_t mask_heads = 0;
  const float* mask_values = nullptr;
  if (attention_mask != nullptr) {
    const int64_t mask_count =
        checked_shape_count(attention_mask->shape,
                            "attention mask shape is too large");
    if (attention_mask->values.size() != static_cast<size_t>(mask_count)) {
      throw Error("attention mask shape does not match values");
    }
    mask_rank = static_cast<int64_t>(attention_mask->shape.size());
    mask_values = attention_mask->values.data();
    if (mask_rank == 2) {
      if (attention_mask->shape.at(0) != batch ||
          attention_mask->shape.at(1) != key_time) {
        throw Error("attention rank-2 mask dimensions must match batch/key length");
      }
    } else if (mask_rank == 3) {
      if (attention_mask->shape.at(0) != batch ||
          attention_mask->shape.at(1) != query_time ||
          attention_mask->shape.at(2) != key_time) {
        throw Error("attention rank-3 mask dimensions must match scores");
      }
    } else if (mask_rank == 4) {
      if (attention_mask->shape.at(0) != batch ||
          attention_mask->shape.at(2) != query_time ||
          attention_mask->shape.at(3) != key_time) {
        throw Error("attention rank-4 mask dimensions must match scores");
      }
      mask_heads = attention_mask->shape.at(1);
      if (mask_heads != 1 && mask_heads != info.heads) {
        throw Error("attention rank-4 mask heads must be 1 or match attention heads");
      }
    } else {
      throw Error("attention mask rank must be 2, 3, or 4");
    }
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(info.dim_head));
  const float* query_values = query.values.data();
  const float* key_values = key.values.data();
  const float* value_values = value.values.data();
  float* attention_values =
      capture_attention ? result.attention.values.data() : nullptr;
  float* head_output_values = head_output.values.data();
  const size_t work_items =
      static_cast<size_t>(batch * info.heads * query_time);
  parallel_for_chunks(work_items, 32, [&](size_t begin, size_t end) {
    std::vector<float> scores(static_cast<size_t>(key_time), 0.0f);
    for (size_t item = begin; item < end; ++item) {
      const int64_t tq =
          static_cast<int64_t>(item % static_cast<size_t>(query_time));
      const size_t head_item = item / static_cast<size_t>(query_time);
      const int64_t h =
          static_cast<int64_t>(head_item % static_cast<size_t>(info.heads));
      const int64_t b =
          static_cast<int64_t>(head_item / static_cast<size_t>(info.heads));
      float max_score = -std::numeric_limits<float>::infinity();
      for (int64_t tk = 0; tk < key_time; ++tk) {
        float score = 0.0f;
        for (int64_t d = 0; d < info.dim_head; ++d) {
          const int64_t channel = h * info.dim_head + d;
          const size_t q_offset =
              static_cast<size_t>((b * query_time + tq) * inner_dim + channel);
          const size_t k_offset =
              static_cast<size_t>((b * key_time + tk) * inner_dim + channel);
          score += query_values[q_offset] * key_values[k_offset];
        }
        score *= scale;
        if (attention_mask != nullptr) {
          if (mask_rank == 2) {
            const float keep =
                mask_values[static_cast<size_t>(b * key_time + tk)];
            score += keep > 0.0f ? 0.0f : -1.0e10f;
          } else if (mask_rank == 3) {
            score += mask_values[static_cast<size_t>((b * query_time + tq) *
                                                     key_time + tk)];
          } else {
            const int64_t mask_head = mask_heads == 1 ? 0 : h;
            score += mask_values[static_cast<size_t>(((b * mask_heads + mask_head) *
                                                          query_time +
                                                      tq) *
                                                         key_time +
                                                     tk)];
          }
        }
        scores[static_cast<size_t>(tk)] = score;
        max_score = std::max(max_score, score);
      }

      float denom = 0.0f;
      for (float& score : scores) {
        score = std::exp(score - max_score);
        denom += score;
      }
      if (denom <= 0.0f) {
        throw Error("attention softmax denominator must be positive");
      }

      for (int64_t tk = 0; tk < key_time; ++tk) {
        const float prob = scores[static_cast<size_t>(tk)] / denom;
        if (attention_values != nullptr) {
          attention_values[static_cast<size_t>(((b * info.heads + h) *
                                                    query_time +
                                                tq) *
                                                   key_time +
                                               tk)] = prob;
        }
        for (int64_t d = 0; d < info.dim_head; ++d) {
          const int64_t channel = h * info.dim_head + d;
          const size_t v_offset =
              static_cast<size_t>((b * key_time + tk) * inner_dim + channel);
          const size_t out_offset =
              static_cast<size_t>((b * query_time + tq) * inner_dim + channel);
          head_output_values[out_offset] += prob * value_values[v_offset];
        }
      }
    }
  });

  result.output = matcha_linear_last_dim_optional_bias(
      head_output,
      inner_dim,
      info.query_dim,
      weights.to_out_weight,
      &weights.to_out_bias,
      false,
      "attention to_out");
  return result;
}

MatchaAttentionForwardResult matcha_attention_forward(
    const MatchaAttentionInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaAttentionWeights& weights,
    const FloatTensorData* encoder_hidden_states,
    const FloatTensorData* attention_mask) {
  return matcha_attention_forward_impl(info,
                                       hidden_states,
                                       weights,
                                       encoder_hidden_states,
                                       attention_mask,
                                       true);
}

FloatTensorData s3_positionwise_feed_forward_forward(
    const S3PositionwiseFeedForwardInfo& info,
    const FloatTensorData& xs,
    const S3PositionwiseFeedForwardWeights& weights) {
  if (info.idim <= 0 || info.hidden_units <= 0) {
    throw Error("S3 PositionwiseFeedForward dimensions must be positive");
  }
  FloatTensorData hidden = matcha_linear_last_dim(xs,
                                                  info.idim,
                                                  info.hidden_units,
                                                  weights.w_1_weight,
                                                  weights.w_1_bias,
                                                  "S3 PositionwiseFeedForward w_1");
  apply_s3_activation(hidden, info.activation_fn, "S3 PositionwiseFeedForward");
  return matcha_linear_last_dim(hidden,
                                info.hidden_units,
                                info.idim,
                                weights.w_2_weight,
                                weights.w_2_bias,
                                "S3 PositionwiseFeedForward w_2");
}

S3MultiHeadedAttentionForwardResult s3_multi_headed_attention_forward(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const S3MultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask,
    const FloatTensorData* cache) {
  if (info.n_head <= 0 || info.n_feat <= 0 || info.d_k <= 0) {
    throw Error("S3 MultiHeadedAttention dimensions must be positive");
  }
  if (query.shape.size() != 3 || key.shape.size() != 3 || value.shape.size() != 3) {
    throw Error("S3 MultiHeadedAttention inputs must have rank 3");
  }
  if (query.shape.at(0) != key.shape.at(0) || query.shape.at(0) != value.shape.at(0) ||
      key.shape.at(1) != value.shape.at(1)) {
    throw Error("S3 MultiHeadedAttention input batch/time dimensions must match");
  }
  if (query.shape.at(2) != info.n_feat || key.shape.at(2) != info.n_feat ||
      value.shape.at(2) != info.n_feat) {
    throw Error("S3 MultiHeadedAttention input feature dimensions must match layer");
  }
  const int64_t inner_dim =
      checked_mul_positive(info.n_head, info.d_k, "S3 attention inner dim is too large");

  const FloatTensorData q = matcha_linear_last_dim_optional_bias(query,
                                                                info.n_feat,
                                                                inner_dim,
                                                                weights.linear_q_weight,
                                                                &weights.linear_q_bias,
                                                                true,
                                                                "S3 attention linear_q");
  const FloatTensorData k = matcha_linear_last_dim_optional_bias(key,
                                                                info.n_feat,
                                                                inner_dim,
                                                                weights.linear_k_weight,
                                                                &weights.linear_k_bias,
                                                                info.key_bias,
                                                                "S3 attention linear_k");
  const FloatTensorData v = matcha_linear_last_dim_optional_bias(value,
                                                                info.n_feat,
                                                                inner_dim,
                                                                weights.linear_v_weight,
                                                                &weights.linear_v_bias,
                                                                true,
                                                                "S3 attention linear_v");
  const S3AttentionCacheState cache_state =
      s3_attention_apply_cache(info, k, v, cache, "S3 attention");

  const int64_t batch = query.shape.at(0);
  const int64_t query_time = query.shape.at(1);
  const int64_t key_time = cache_state.key.shape.at(1);
  std::vector<double> scores(
      static_cast<size_t>(batch * info.n_head * query_time * key_time), 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(info.d_k));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.n_head; ++h) {
      for (int64_t tq = 0; tq < query_time; ++tq) {
        for (int64_t tk = 0; tk < key_time; ++tk) {
          double score = 0.0;
          for (int64_t d = 0; d < info.d_k; ++d) {
            const int64_t channel = h * info.d_k + d;
            score += static_cast<double>(
                         q.values.at(static_cast<size_t>((b * query_time + tq) *
                                                            inner_dim +
                                                        channel))) *
                     static_cast<double>(
                         cache_state.key.values.at(
                             static_cast<size_t>((b * key_time + tk) *
                                                 inner_dim +
                                                 channel)));
          }
          scores.at(static_cast<size_t>(((b * info.n_head + h) * query_time + tq) *
                                            key_time +
                                        tk)) = score * scale;
        }
      }
    }
  }

  S3MultiHeadedAttentionForwardResult result =
      s3_attention_from_scores(info,
                               cache_state.value,
                               scores,
                               weights,
                               mask,
                               "S3 attention");
  result.cache = cache_state.cache;
  return result;
}

S3MultiHeadedAttentionForwardResult s3_multi_headed_attention_forward(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const S3MultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask) {
  return s3_multi_headed_attention_forward(info,
                                           query,
                                           key,
                                           value,
                                           weights,
                                           mask,
                                           nullptr);
}

S3MultiHeadedAttentionForwardResult s3_rel_position_multi_headed_attention_forward(
    const S3RelPositionMultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const FloatTensorData& pos_emb,
    const S3RelPositionMultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask,
    const FloatTensorData* cache) {
  const S3MultiHeadedAttentionInfo& base = info.base;
  if (base.n_head <= 0 || base.n_feat <= 0 || base.d_k <= 0) {
    throw Error("S3 RelPositionMultiHeadedAttention dimensions must be positive");
  }
  if (query.shape.size() != 3 || key.shape.size() != 3 || value.shape.size() != 3 ||
      pos_emb.shape.size() != 3) {
    throw Error("S3 RelPositionMultiHeadedAttention inputs must have rank 3");
  }
  if (query.shape.at(0) != key.shape.at(0) || query.shape.at(0) != value.shape.at(0) ||
      key.shape.at(1) != value.shape.at(1)) {
    throw Error("S3 RelPositionMultiHeadedAttention input batch/time dimensions must match");
  }
  if (pos_emb.shape.at(0) != 1 && pos_emb.shape.at(0) != query.shape.at(0)) {
    throw Error("S3 RelPositionMultiHeadedAttention pos_emb batch must be 1 or match input");
  }
  if (query.shape.at(2) != base.n_feat || key.shape.at(2) != base.n_feat ||
      value.shape.at(2) != base.n_feat || pos_emb.shape.at(2) != base.n_feat) {
    throw Error("S3 RelPositionMultiHeadedAttention feature dimensions must match layer");
  }
  if (weights.pos_bias_u.size() != static_cast<size_t>(base.n_head * base.d_k) ||
      weights.pos_bias_v.size() != static_cast<size_t>(base.n_head * base.d_k)) {
    throw Error("S3 RelPositionMultiHeadedAttention positional bias size must match layer");
  }

  const int64_t inner_dim =
      checked_mul_positive(base.n_head, base.d_k, "S3 relative attention inner dim is too large");
  const FloatTensorData q = matcha_linear_last_dim_optional_bias(
      query,
      base.n_feat,
      inner_dim,
      weights.base.linear_q_weight,
      &weights.base.linear_q_bias,
      true,
      "S3 relative attention linear_q");
  const FloatTensorData k = matcha_linear_last_dim_optional_bias(
      key,
      base.n_feat,
      inner_dim,
      weights.base.linear_k_weight,
      &weights.base.linear_k_bias,
      base.key_bias,
      "S3 relative attention linear_k");
  const FloatTensorData v = matcha_linear_last_dim_optional_bias(
      value,
      base.n_feat,
      inner_dim,
      weights.base.linear_v_weight,
      &weights.base.linear_v_bias,
      true,
      "S3 relative attention linear_v");
  const FloatTensorData p = matcha_linear_last_dim_optional_bias(
      pos_emb,
      base.n_feat,
      inner_dim,
      weights.linear_pos_weight,
      nullptr,
      false,
      "S3 relative attention linear_pos");
  const S3AttentionCacheState cache_state =
      s3_attention_apply_cache(base, k, v, cache, "S3 relative attention");

  const int64_t batch = query.shape.at(0);
  const int64_t query_time = query.shape.at(1);
  const int64_t key_time = cache_state.key.shape.at(1);
  const int64_t pos_time = pos_emb.shape.at(1);
  std::vector<double> matrix_ac(
      static_cast<size_t>(batch * base.n_head * query_time * key_time), 0.0);
  std::vector<double> matrix_bd(
      static_cast<size_t>(batch * base.n_head * query_time * pos_time), 0.0);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t pos_batch = pos_emb.shape.at(0) == 1 ? 0 : b;
    for (int64_t h = 0; h < base.n_head; ++h) {
      for (int64_t tq = 0; tq < query_time; ++tq) {
        for (int64_t tk = 0; tk < key_time; ++tk) {
          double score = 0.0;
          for (int64_t d = 0; d < base.d_k; ++d) {
            const int64_t channel = h * base.d_k + d;
            const double q_with_bias =
                static_cast<double>(q.values.at(
                    static_cast<size_t>((b * query_time + tq) * inner_dim + channel))) +
                static_cast<double>(weights.pos_bias_u.at(
                    static_cast<size_t>(h * base.d_k + d)));
            score += q_with_bias *
                     static_cast<double>(cache_state.key.values.at(
                         static_cast<size_t>((b * key_time + tk) * inner_dim + channel)));
          }
          matrix_ac.at(static_cast<size_t>(((b * base.n_head + h) * query_time + tq) *
                                              key_time +
                                          tk)) = score;
        }
        for (int64_t tp = 0; tp < pos_time; ++tp) {
          double score = 0.0;
          for (int64_t d = 0; d < base.d_k; ++d) {
            const int64_t channel = h * base.d_k + d;
            const double q_with_bias =
                static_cast<double>(q.values.at(
                    static_cast<size_t>((b * query_time + tq) * inner_dim + channel))) +
                static_cast<double>(weights.pos_bias_v.at(
                    static_cast<size_t>(h * base.d_k + d)));
            score += q_with_bias *
                     static_cast<double>(p.values.at(
                         static_cast<size_t>((pos_batch * pos_time + tp) *
                                                inner_dim +
                                            channel)));
          }
          matrix_bd.at(static_cast<size_t>(((b * base.n_head + h) * query_time + tq) *
                                              pos_time +
                                          tp)) = score;
        }
      }
    }
  }

  std::vector<double> shifted_bd;
  if (pos_time == key_time) {
    shifted_bd = std::move(matrix_bd);
  } else {
    shifted_bd = s3_rel_shift_scores(matrix_bd,
                                     batch,
                                     base.n_head,
                                     query_time,
                                     pos_time,
                                     key_time);
  }

  std::vector<double> scores(
      static_cast<size_t>(batch * base.n_head * query_time * key_time), 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(base.d_k));
  for (size_t i = 0; i < scores.size(); ++i) {
    scores.at(i) = (matrix_ac.at(i) + shifted_bd.at(i)) * scale;
  }

  S3MultiHeadedAttentionForwardResult result =
      s3_attention_from_scores(base,
                               cache_state.value,
                               scores,
                               weights.base,
                               mask,
                               "S3 relative attention");
  result.cache = cache_state.cache;
  return result;
}

S3MultiHeadedAttentionForwardResult s3_rel_position_multi_headed_attention_forward(
    const S3RelPositionMultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const FloatTensorData& pos_emb,
    const S3RelPositionMultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask) {
  return s3_rel_position_multi_headed_attention_forward(info,
                                                        query,
                                                        key,
                                                        value,
                                                        pos_emb,
                                                        weights,
                                                        mask,
                                                        nullptr);
}

MatchaTransformerBlockInfo matcha_transformer_block_info(
    int64_t dim,
    int64_t num_attention_heads,
    int64_t attention_head_dim,
    double dropout,
    int64_t cross_attention_dim,
    const std::string& activation_fn,
    int64_t num_embeds_ada_norm,
    bool attention_bias,
    bool only_cross_attention,
    bool double_self_attention,
    bool upcast_attention,
    bool norm_elementwise_affine,
    const std::string& norm_type,
    bool final_dropout) {
  if (dim <= 0) {
    throw Error("transformer block dim must be positive");
  }
  if (num_attention_heads <= 0) {
    throw Error("transformer block num_attention_heads must be positive");
  }
  if (attention_head_dim <= 0) {
    throw Error("transformer block attention_head_dim must be positive");
  }
  if (dropout < 0.0) {
    throw Error("transformer block dropout must be non-negative");
  }
  if (cross_attention_dim < 0) {
    throw Error("transformer block cross_attention_dim must be non-negative");
  }
  if (num_embeds_ada_norm < 0) {
    throw Error("num_embeds_ada_norm must be non-negative");
  }

  const MatchaTransformerNormKind norm1 =
      matcha_transformer_norm_kind(norm_type, num_embeds_ada_norm);
  const bool use_ada_layer_norm = norm1 == MatchaTransformerNormKind::AdaLayerNorm;
  const bool use_ada_layer_norm_zero =
      norm1 == MatchaTransformerNormKind::AdaLayerNormZero;

  const auto make_attention = [&](int64_t attention_cross_dim) {
    return matcha_attention_info(dim,
                                 num_attention_heads,
                                 attention_head_dim,
                                 dropout,
                                 attention_bias,
                                 attention_cross_dim,
                                 upcast_attention);
  };

  MatchaTransformerBlockInfo info;
  info.dim = dim;
  info.num_attention_heads = num_attention_heads;
  info.attention_head_dim = attention_head_dim;
  info.dropout = dropout;
  info.cross_attention_dim = cross_attention_dim;
  info.activation_fn = activation_fn;
  info.num_embeds_ada_norm = num_embeds_ada_norm;
  info.attention_bias = attention_bias;
  info.only_cross_attention = only_cross_attention;
  info.double_self_attention = double_self_attention;
  info.upcast_attention = upcast_attention;
  info.norm_elementwise_affine = norm_elementwise_affine;
  info.norm_type = norm_type;
  info.final_dropout = final_dropout;
  info.use_ada_layer_norm_zero = use_ada_layer_norm_zero;
  info.use_ada_layer_norm = use_ada_layer_norm;
  info.norm1 = norm1;
  info.norm3 = MatchaTransformerNormKind::LayerNorm;
  info.attn1 = make_attention(only_cross_attention ? cross_attention_dim : 0);
  info.has_attn2 = cross_attention_dim > 0 || double_self_attention;
  info.has_norm2 = info.has_attn2;
  if (info.has_attn2) {
    info.norm2 = use_ada_layer_norm ? MatchaTransformerNormKind::AdaLayerNorm
                                    : MatchaTransformerNormKind::LayerNorm;
    info.attn2 = make_attention(double_self_attention ? 0 : cross_attention_dim);
  }
  info.feed_forward = matcha_feed_forward_info(dim, 0, 4, dropout, activation_fn,
                                               final_dropout);
  info.chunk_size = 0;
  info.chunk_dim = 0;
  return info;
}

MatchaTransformerBlockInfo matcha_transformer_block_set_chunk_feed_forward(
    MatchaTransformerBlockInfo info,
    int64_t chunk_size,
    int64_t chunk_dim) {
  if (chunk_size < 0) {
    throw Error("chunk_size must be non-negative");
  }
  if (chunk_dim < 0) {
    throw Error("chunk_dim must be non-negative");
  }
  info.chunk_size = chunk_size;
  info.chunk_dim = chunk_dim;
  return info;
}

int64_t matcha_feed_forward_chunk_count(int64_t dimension_size, int64_t chunk_size) {
  if (dimension_size < 0) {
    throw Error("dimension_size must be non-negative");
  }
  if (chunk_size <= 0) {
    throw Error("chunk_size must be positive");
  }
  if (dimension_size % chunk_size != 0) {
    throw Error("feed-forward chunk dimension must be divisible by chunk size");
  }
  return dimension_size / chunk_size;
}

static MatchaTransformerBlockForwardResult matcha_transformer_block_forward_impl(
    const MatchaTransformerBlockInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaTransformerBlockWeights& weights,
    const FloatTensorData* attention_mask,
    const FloatTensorData* encoder_hidden_states,
    const FloatTensorData* encoder_attention_mask,
    bool capture_attention) {
  if (info.dim <= 0 || info.num_attention_heads <= 0 || info.attention_head_dim <= 0) {
    throw Error("transformer block dimensions must be positive");
  }
  if (info.norm1 != MatchaTransformerNormKind::LayerNorm ||
      info.norm3 != MatchaTransformerNormKind::LayerNorm ||
      (info.has_norm2 && info.norm2 != MatchaTransformerNormKind::LayerNorm) ||
      info.use_ada_layer_norm || info.use_ada_layer_norm_zero) {
    throw Error("transformer block forward currently supports layer_norm only");
  }
  if (hidden_states.shape.size() != 3) {
    throw Error("transformer block hidden_states rank must be 3");
  }
  const int64_t hidden_count =
      checked_shape_count(hidden_states.shape,
                          "transformer block hidden_states shape is too large");
  if (hidden_states.values.size() != static_cast<size_t>(hidden_count)) {
    throw Error("transformer block hidden_states shape does not match values");
  }
  if (hidden_states.shape.at(2) != info.dim) {
    throw Error("transformer block hidden_states channel count does not match layer");
  }
  if (info.only_cross_attention && encoder_hidden_states == nullptr) {
    throw Error("transformer block encoder_hidden_states are required for only-cross attention");
  }
  if (info.chunk_size > 0) {
    if (info.chunk_dim < 0 || info.chunk_dim >= static_cast<int64_t>(hidden_states.shape.size())) {
      throw Error("transformer block chunk_dim is out of range");
    }
    const int64_t chunk_dimension = hidden_states.shape.at(static_cast<size_t>(info.chunk_dim));
    if (chunk_dimension % info.chunk_size != 0) {
      throw Error("transformer block chunk dimension must be divisible by chunk size");
    }
    if (info.chunk_dim == 2 && info.chunk_size != chunk_dimension) {
      throw Error("transformer block feed-forward channel chunking is not supported");
    }
  }

  MatchaTransformerBlockForwardResult result;
  FloatTensorData hidden = hidden_states;

  FloatTensorData norm_hidden = matcha_layer_norm_last_dim(
      hidden,
      info.dim,
      weights.norm1_weight,
      weights.norm1_bias,
      info.norm_elementwise_affine,
      1e-5,
      "transformer block norm1");
  const FloatTensorData* attn1_context =
      info.only_cross_attention ? encoder_hidden_states : nullptr;
  const FloatTensorData* attn1_mask =
      info.only_cross_attention ? encoder_attention_mask : attention_mask;
  const MatchaAttentionForwardResult attn1_out =
      matcha_attention_forward_impl(info.attn1,
                                    norm_hidden,
                                    weights.attn1,
                                    attn1_context,
                                    attn1_mask,
                                    capture_attention);
  if (capture_attention) {
    result.attn1_attention = attn1_out.attention;
  }
  hidden = matcha_add_rank3_last_dim(attn1_out.output, hidden, "transformer block attn1");

  if (info.has_attn2) {
    if (!info.has_norm2) {
      throw Error("transformer block attn2 requires norm2 metadata");
    }
    norm_hidden = matcha_layer_norm_last_dim(hidden,
                                             info.dim,
                                             weights.norm2_weight,
                                             weights.norm2_bias,
                                             info.norm_elementwise_affine,
                                             1e-5,
                                             "transformer block norm2");
    const FloatTensorData* attn2_context =
        info.double_self_attention ? nullptr : encoder_hidden_states;
    const MatchaAttentionForwardResult attn2_out =
        matcha_attention_forward_impl(info.attn2,
                                      norm_hidden,
                                      weights.attn2,
                                      attn2_context,
                                      encoder_attention_mask,
                                      capture_attention);
    if (capture_attention) {
      result.attn2_attention = attn2_out.attention;
    }
    hidden = matcha_add_rank3_last_dim(attn2_out.output, hidden, "transformer block attn2");
  }

  norm_hidden = matcha_layer_norm_last_dim(hidden,
                                           info.dim,
                                           weights.norm3_weight,
                                           weights.norm3_bias,
                                           info.norm_elementwise_affine,
                                           1e-5,
                                           "transformer block norm3");
  const FloatTensorData ff_out =
      matcha_feed_forward_forward(info.feed_forward, norm_hidden, weights.feed_forward);
  result.output = matcha_add_rank3_last_dim(ff_out, hidden, "transformer block ff");
  return result;
}

MatchaTransformerBlockForwardResult matcha_transformer_block_forward(
    const MatchaTransformerBlockInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaTransformerBlockWeights& weights,
    const FloatTensorData* attention_mask,
    const FloatTensorData* encoder_hidden_states,
    const FloatTensorData* encoder_attention_mask) {
  return matcha_transformer_block_forward_impl(info,
                                               hidden_states,
                                               weights,
                                               attention_mask,
                                               encoder_hidden_states,
                                               encoder_attention_mask,
                                               true);
}

MatchaConv1dLayerInfo matcha_conv1d_layer_info(int64_t in_channels,
                                               int64_t out_channels,
                                               int64_t kernel_size,
                                               int64_t stride,
                                               int64_t padding,
                                               bool transposed,
                                               bool zero_initialized,
                                               bool kaiming_relu_initialized) {
  if (in_channels <= 0) {
    throw Error("Conv1d layer in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("Conv1d layer out_channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("Conv1d layer kernel_size must be positive");
  }
  if (stride <= 0) {
    throw Error("Conv1d layer stride must be positive");
  }
  if (padding < 0) {
    throw Error("Conv1d layer padding must be non-negative");
  }

  MatchaConv1dLayerInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.stride = stride;
  info.padding = padding;
  info.transposed = transposed;
  info.zero_initialized = zero_initialized;
  info.kaiming_relu_initialized = kaiming_relu_initialized;
  return info;
}

MatchaLinearLayerInfo matcha_linear_layer_info(int64_t in_features,
                                               int64_t out_features,
                                               bool bias,
                                               bool kaiming_relu_initialized) {
  if (in_features <= 0) {
    throw Error("Linear layer in_features must be positive");
  }
  if (out_features <= 0) {
    throw Error("Linear layer out_features must be positive");
  }

  MatchaLinearLayerInfo info;
  info.in_features = in_features;
  info.out_features = out_features;
  info.bias = bias;
  info.kaiming_relu_initialized = kaiming_relu_initialized;
  return info;
}

MatchaBlock1DInfo matcha_block1d_info(int64_t dim, int64_t dim_out, int64_t groups) {
  if (dim <= 0) {
    throw Error("Block1D dim must be positive");
  }
  if (dim_out <= 0) {
    throw Error("Block1D dim_out must be positive");
  }
  if (groups <= 0) {
    throw Error("Block1D groups must be positive");
  }
  if (dim_out % groups != 0) {
    throw Error("Block1D dim_out must be divisible by groups");
  }

  MatchaBlock1DInfo info;
  info.dim = dim;
  info.dim_out = dim_out;
  info.groups = groups;
  info.conv = matcha_conv1d_layer_info(dim, dim_out, 3, 1, 1, false, false, true);
  info.group_norm_groups = groups;
  info.group_norm_channels = dim_out;
  info.group_norm_eps = 1e-5;
  info.group_norm_weight_initial_value = 1.0;
  info.group_norm_bias_initial_value = 0.0;
  info.activation_fn = "mish";
  return info;
}

FloatTensorData matcha_block1d_forward(
    const MatchaBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const MatchaBlock1DWeights& weights) {
  if (info.dim <= 0 || info.dim_out <= 0) {
    throw Error("Block1D dimensions must be positive");
  }
  FloatTensorData hidden = multiply_rank3_by_mask(x, mask, "Block1D");
  hidden = matcha_conv1d_layer_forward(
      info.conv, hidden, weights.conv_weight, weights.conv_bias, "Block1D");
  hidden = matcha_group_norm_rank3(hidden,
                                   info.group_norm_groups,
                                   info.group_norm_channels,
                                   weights.group_norm_weight,
                                   weights.group_norm_bias,
                                   info.group_norm_eps,
                                   "Block1D");
  apply_matcha_timestep_activation(hidden, info.activation_fn, "Block1D activation");
  return multiply_rank3_by_mask(hidden, mask, "Block1D output");
}

MatchaResnetBlock1DInfo matcha_resnet_block1d_info(int64_t dim,
                                                   int64_t dim_out,
                                                   int64_t time_emb_dim,
                                                   int64_t groups) {
  if (time_emb_dim <= 0) {
    throw Error("ResnetBlock1D time_emb_dim must be positive");
  }

  MatchaResnetBlock1DInfo info;
  info.dim = dim;
  info.dim_out = dim_out;
  info.time_emb_dim = time_emb_dim;
  info.groups = groups;
  info.time_activation_fn = "mish";
  info.time_linear = matcha_linear_layer_info(time_emb_dim, dim_out, true, true);
  info.block1 = matcha_block1d_info(dim, dim_out, groups);
  info.block2 = matcha_block1d_info(dim_out, dim_out, groups);
  info.res_conv = matcha_conv1d_layer_info(dim, dim_out, 1, 1, 0, false, false, true);
  return info;
}

FloatTensorData matcha_resnet_block1d_forward(
    const MatchaResnetBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const MatchaResnetBlock1DWeights& weights) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.time_emb_dim <= 0) {
    throw Error("ResnetBlock1D dimensions must be positive");
  }
  if (time_emb.shape.size() != 2) {
    throw Error("ResnetBlock1D time_emb rank must be 2");
  }
  const int64_t time_emb_count =
      checked_shape_count(time_emb.shape, "ResnetBlock1D time_emb shape is too large");
  if (time_emb.values.size() != static_cast<size_t>(time_emb_count)) {
    throw Error("ResnetBlock1D time_emb shape does not match values");
  }
  if (x.shape.size() != 3) {
    throw Error("ResnetBlock1D input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "ResnetBlock1D input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("ResnetBlock1D input shape does not match values");
  }
  if (x.shape.at(1) != info.dim) {
    throw Error("ResnetBlock1D input channel count does not match layer");
  }
  if (time_emb.shape.at(0) != x.shape.at(0)) {
    throw Error("ResnetBlock1D time_emb batch does not match input");
  }
  if (time_emb.shape.at(1) != info.time_emb_dim) {
    throw Error("ResnetBlock1D time_emb feature count does not match layer");
  }

  FloatTensorData hidden = matcha_block1d_forward(info.block1, x, mask, weights.block1);

  FloatTensorData activated_time = time_emb;
  apply_matcha_timestep_activation(activated_time,
                                   info.time_activation_fn,
                                   "ResnetBlock1D time activation");
  const FloatTensorData time_projection =
      matcha_linear_rank2(activated_time,
                          info.time_emb_dim,
                          info.dim_out,
                          weights.time_linear_weight,
                          &weights.time_linear_bias,
                          "ResnetBlock1D time linear");
  const int64_t batch = hidden.shape.at(0);
  const int64_t time = hidden.shape.at(2);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < info.dim_out; ++c) {
      const float value =
          time_projection.values.at(static_cast<size_t>(b * info.dim_out + c));
      for (int64_t t = 0; t < time; ++t) {
        hidden.values.at(static_cast<size_t>((b * info.dim_out + c) * time + t)) += value;
      }
    }
  }

  hidden = matcha_block1d_forward(info.block2, hidden, mask, weights.block2);
  FloatTensorData residual_input = multiply_rank3_by_mask(x, mask, "ResnetBlock1D residual");
  FloatTensorData residual = matcha_conv1d_layer_forward(info.res_conv,
                                                         residual_input,
                                                         weights.res_conv_weight,
                                                         weights.res_conv_bias,
                                                         "ResnetBlock1D residual");
  if (residual.shape != hidden.shape) {
    throw Error("ResnetBlock1D residual shape does not match hidden shape");
  }
  for (size_t i = 0; i < hidden.values.size(); ++i) {
    hidden.values.at(i) += residual.values.at(i);
  }
  return hidden;
}

MatchaTimestepEmbeddingInfo matcha_timestep_embedding_info(
    int64_t in_channels,
    int64_t time_embed_dim,
    const std::string& act_fn,
    int64_t out_dim,
    const std::string& post_act_fn,
    int64_t cond_proj_dim) {
  if (in_channels <= 0) {
    throw Error("TimestepEmbedding in_channels must be positive");
  }
  if (time_embed_dim <= 0) {
    throw Error("TimestepEmbedding time_embed_dim must be positive");
  }
  if (out_dim < 0) {
    throw Error("TimestepEmbedding out_dim must be non-negative");
  }
  if (cond_proj_dim < 0) {
    throw Error("TimestepEmbedding cond_proj_dim must be non-negative");
  }

  MatchaTimestepEmbeddingInfo info;
  info.in_channels = in_channels;
  info.time_embed_dim = time_embed_dim;
  info.act_fn = act_fn;
  info.out_dim = out_dim;
  info.time_embed_dim_out = out_dim == 0 ? time_embed_dim : out_dim;
  info.post_act_fn = post_act_fn;
  info.cond_proj_dim = cond_proj_dim;
  info.has_cond_proj = cond_proj_dim > 0;
  info.has_post_act = !post_act_fn.empty();
  info.linear_1 = matcha_linear_layer_info(in_channels, time_embed_dim, true, true);
  if (info.has_cond_proj) {
    info.cond_proj = matcha_linear_layer_info(cond_proj_dim, in_channels, false, true);
  }
  info.linear_2 = matcha_linear_layer_info(time_embed_dim,
                                           info.time_embed_dim_out,
                                           true,
                                           true);
  return info;
}

FloatTensorData matcha_timestep_embedding_forward(
    const MatchaTimestepEmbeddingInfo& info,
    const FloatTensorData& sample,
    const MatchaTimestepEmbeddingWeights& weights,
    const FloatTensorData* condition) {
  if (info.in_channels <= 0 || info.time_embed_dim <= 0 ||
      info.time_embed_dim_out <= 0) {
    throw Error("TimestepEmbedding dimensions must be positive");
  }
  if (sample.shape.size() != 2) {
    throw Error("TimestepEmbedding sample input rank must be 2");
  }
  const int64_t sample_count =
      checked_shape_count(sample.shape, "TimestepEmbedding sample shape is too large");
  if (sample.values.size() != static_cast<size_t>(sample_count)) {
    throw Error("TimestepEmbedding sample shape does not match values");
  }
  if (sample.shape.at(1) != info.in_channels) {
    throw Error("TimestepEmbedding sample feature count does not match layer");
  }

  FloatTensorData projected_sample = sample;
  if (condition != nullptr) {
    if (!info.has_cond_proj) {
      throw Error("TimestepEmbedding condition was provided without cond_proj");
    }
    if (condition->shape.size() != 2) {
      throw Error("TimestepEmbedding condition input rank must be 2");
    }
    const int64_t condition_count =
        checked_shape_count(condition->shape, "TimestepEmbedding condition shape is too large");
    if (condition->values.size() != static_cast<size_t>(condition_count)) {
      throw Error("TimestepEmbedding condition shape does not match values");
    }
    if (condition->shape.at(0) != sample.shape.at(0)) {
      throw Error("TimestepEmbedding condition batch does not match sample");
    }
    if (condition->shape.at(1) != info.cond_proj_dim) {
      throw Error("TimestepEmbedding condition feature count does not match cond_proj");
    }

    FloatTensorData cond_projection =
        matcha_linear_rank2(*condition,
                            info.cond_proj_dim,
                            info.in_channels,
                            weights.cond_proj_weight,
                            nullptr,
                            "TimestepEmbedding cond_proj");
    projected_sample.values.resize(sample.values.size());
    for (size_t i = 0; i < projected_sample.values.size(); ++i) {
      projected_sample.values.at(i) =
          sample.values.at(i) + cond_projection.values.at(i);
    }
  }

  FloatTensorData hidden =
      matcha_linear_rank2(projected_sample,
                          info.in_channels,
                          info.time_embed_dim,
                          weights.linear_1_weight,
                          &weights.linear_1_bias,
                          "TimestepEmbedding linear_1");
  apply_matcha_timestep_activation(hidden, info.act_fn, "TimestepEmbedding act");
  FloatTensorData output =
      matcha_linear_rank2(hidden,
                          info.time_embed_dim,
                          info.time_embed_dim_out,
                          weights.linear_2_weight,
                          &weights.linear_2_bias,
                          "TimestepEmbedding linear_2");
  if (info.has_post_act) {
    apply_matcha_timestep_activation(output,
                                     info.post_act_fn,
                                     "TimestepEmbedding post_act");
  }
  return output;
}

S3TransposeInfo s3_transpose_info(int64_t dim0, int64_t dim1) {
  if (dim0 < 0 || dim1 < 0) {
    throw Error("Transpose dimensions must be non-negative");
  }
  if (dim0 == dim1) {
    throw Error("Transpose dimensions must differ");
  }

  S3TransposeInfo info;
  info.dim0 = dim0;
  info.dim1 = dim1;
  return info;
}

S3CausalConv1dInfo s3_causal_conv1d_info(int64_t in_channels,
                                         int64_t out_channels,
                                         int64_t kernel_size,
                                         int64_t stride,
                                         int64_t dilation,
                                         int64_t groups,
                                         bool bias,
                                         const std::string& padding_mode) {
  if (in_channels <= 0) {
    throw Error("CausalConv1d in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("CausalConv1d out_channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("CausalConv1d kernel_size must be positive");
  }
  if (stride != 1) {
    throw Error("CausalConv1d stride must be 1");
  }
  if (dilation <= 0) {
    throw Error("CausalConv1d dilation must be positive");
  }
  if (groups <= 0) {
    throw Error("CausalConv1d groups must be positive");
  }
  if (in_channels % groups != 0 || out_channels % groups != 0) {
    throw Error("CausalConv1d channels must be divisible by groups");
  }
  if (padding_mode.empty()) {
    throw Error("CausalConv1d padding_mode must not be empty");
  }

  S3CausalConv1dInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.stride = stride;
  info.dilation = dilation;
  info.groups = groups;
  info.bias = bias;
  info.padding_mode = padding_mode;
  info.conv_padding = 0;
  info.causal_padding_left = kernel_size - 1;
  info.causal_padding_right = 0;
  info.kaiming_relu_initialized = true;
  info.zero_bias_initialized = bias;
  return info;
}

S3CausalBlock1DInfo s3_causal_block1d_info(int64_t dim, int64_t dim_out) {
  if (dim <= 0) {
    throw Error("CausalBlock1D dim must be positive");
  }
  if (dim_out <= 0) {
    throw Error("CausalBlock1D dim_out must be positive");
  }

  S3CausalBlock1DInfo info;
  info.dim = dim;
  info.dim_out = dim_out;
  info.conv = s3_causal_conv1d_info(dim, dim_out, 3);
  info.pre_norm_transpose = s3_transpose_info(1, 2);
  info.layer_norm_shape = dim_out;
  info.layer_norm_eps = 1e-5;
  info.post_norm_transpose = s3_transpose_info(1, 2);
  info.activation_fn = "mish";
  return info;
}

FloatTensorData s3_causal_conv1d_forward(const S3CausalConv1dInfo& info,
                                         const FloatTensorData& x,
                                         const std::vector<float>& weight,
                                         const std::vector<float>& bias) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0) {
    throw Error("CausalConv1d dimensions must be positive");
  }
  if (info.stride != 1) {
    throw Error("CausalConv1d forward requires stride 1");
  }
  if (info.dilation != 1) {
    throw Error("CausalConv1d forward currently supports dilation 1");
  }
  if (info.groups != 1) {
    throw Error("CausalConv1d forward currently supports groups 1");
  }
  if (info.padding_mode != "zeros") {
    throw Error("CausalConv1d forward currently supports zero padding");
  }

  const std::vector<float> zero_bias(static_cast<size_t>(info.out_channels), 0.0f);
  const std::vector<float>& conv_bias = info.bias ? bias : zero_bias;
  if (info.bias && bias.size() != static_cast<size_t>(info.out_channels)) {
    throw Error("CausalConv1d bias size does not match layer");
  }
  if (!info.bias && !bias.empty()) {
    throw Error("CausalConv1d bias must be empty when bias is disabled");
  }

  const FloatTensorData padded =
      pad_rank3_time_left(x, info.causal_padding_left, "CausalConv1d");
  const MatchaConv1dLayerInfo conv =
      matcha_conv1d_layer_info(info.in_channels,
                               info.out_channels,
                               info.kernel_size,
                               info.stride,
                               info.conv_padding,
                               false,
                               false,
                               true);
  return matcha_conv1d_layer_forward(conv, padded, weight, conv_bias, "CausalConv1d");
}

FloatTensorData s3_causal_block1d_forward(const S3CausalBlock1DInfo& info,
                                          const FloatTensorData& x,
                                          const FloatTensorData& mask,
                                          const S3CausalBlock1DWeights& weights) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.layer_norm_shape <= 0) {
    throw Error("CausalBlock1D dimensions must be positive");
  }
  if (info.activation_fn != "mish") {
    throw Error("CausalBlock1D forward currently supports Mish activation only");
  }

  const FloatTensorData masked = multiply_rank3_by_mask(x, mask, "CausalBlock1D");
  FloatTensorData hidden =
      s3_causal_conv1d_forward(info.conv,
                               masked,
                               weights.conv_weight,
                               weights.conv_bias);
  hidden = matcha_text_layer_norm_forward(hidden,
                                          weights.layer_norm_weight,
                                          weights.layer_norm_bias,
                                          info.layer_norm_eps);
  for (float& value : hidden.values) {
    value = static_cast<float>(mish(static_cast<double>(value)));
  }
  return multiply_rank3_by_mask(hidden, mask, "CausalBlock1D output");
}

S3CausalResnetBlock1DInfo s3_causal_resnet_block1d_info(int64_t dim,
                                                        int64_t dim_out,
                                                        int64_t time_emb_dim,
                                                        int64_t groups) {
  if (time_emb_dim <= 0) {
    throw Error("CausalResnetBlock1D time_emb_dim must be positive");
  }
  if (groups <= 0) {
    throw Error("CausalResnetBlock1D groups must be positive");
  }

  S3CausalResnetBlock1DInfo info;
  info.dim = dim;
  info.dim_out = dim_out;
  info.time_emb_dim = time_emb_dim;
  info.groups_argument = groups;
  info.time_activation_fn = "mish";
  info.time_linear = matcha_linear_layer_info(time_emb_dim, dim_out, true, true);
  info.block1 = s3_causal_block1d_info(dim, dim_out);
  info.block2 = s3_causal_block1d_info(dim_out, dim_out);
  info.res_conv = matcha_conv1d_layer_info(dim, dim_out, 1, 1, 0, false, false, true);
  return info;
}

FloatTensorData s3_causal_resnet_block1d_forward(
    const S3CausalResnetBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const S3CausalResnetBlock1DWeights& weights) {
  if (info.dim <= 0 || info.dim_out <= 0 || info.time_emb_dim <= 0) {
    throw Error("CausalResnetBlock1D dimensions must be positive");
  }
  if (time_emb.shape.size() != 2) {
    throw Error("CausalResnetBlock1D time embedding rank must be 2");
  }
  const int64_t time_count =
      checked_shape_count(time_emb.shape, "CausalResnetBlock1D time embedding shape is too large");
  if (time_emb.values.size() != static_cast<size_t>(time_count)) {
    throw Error("CausalResnetBlock1D time embedding shape does not match values");
  }
  if (time_emb.shape.at(1) != info.time_emb_dim) {
    throw Error("CausalResnetBlock1D time embedding feature count does not match layer");
  }

  FloatTensorData hidden = s3_causal_block1d_forward(info.block1, x, mask, weights.block1);
  FloatTensorData activated_time = time_emb;
  for (float& value : activated_time.values) {
    value = static_cast<float>(mish(static_cast<double>(value)));
  }
  const FloatTensorData time_proj = matcha_linear_rank2(activated_time,
                                                        info.time_emb_dim,
                                                        info.dim_out,
                                                        weights.time_linear_weight,
                                                        &weights.time_linear_bias,
                                                        "CausalResnetBlock1D time");
  if (time_proj.shape.at(0) != hidden.shape.at(0)) {
    throw Error("CausalResnetBlock1D time embedding batch does not match input");
  }

  const int64_t batch = hidden.shape.at(0);
  const int64_t channels = hidden.shape.at(1);
  const int64_t time = hidden.shape.at(2);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      const float value = time_proj.values.at(static_cast<size_t>(b * channels + c));
      for (int64_t t = 0; t < time; ++t) {
        hidden.values.at(static_cast<size_t>((b * channels + c) * time + t)) += value;
      }
    }
  }

  hidden = s3_causal_block1d_forward(info.block2, hidden, mask, weights.block2);
  const FloatTensorData residual_input =
      multiply_rank3_by_mask(x, mask, "CausalResnetBlock1D residual");
  const FloatTensorData residual = matcha_conv1d_layer_forward(info.res_conv,
                                                               residual_input,
                                                               weights.res_conv_weight,
                                                               weights.res_conv_bias,
                                                               "CausalResnetBlock1D residual");
  return matcha_add_rank3_last_dim(hidden, residual, "CausalResnetBlock1D");
}

IntMeanflowTimeMixerInfo intmeanflow_time_mixer_info(int64_t dims) {
  if (dims <= 0) {
    throw Error("dims must be positive");
  }

  IntMeanflowTimeMixerInfo info;
  info.in_features = checked_mul_positive(dims, 2, "IntMeanFlow time mixer input is too large");
  info.out_features = dims;
  info.bias = false;
  info.initialized_as_left_identity = true;
  return info;
}

MatchaTextLayerNormInfo matcha_text_layer_norm_info(int64_t channels, double eps) {
  if (channels <= 0) {
    throw Error("text LayerNorm channels must be positive");
  }
  if (eps <= 0.0) {
    throw Error("text LayerNorm eps must be positive");
  }

  MatchaTextLayerNormInfo info;
  info.channels = channels;
  info.eps = eps;
  info.parameter_shape = {channels};
  info.gamma_initial_value = 1.0;
  info.beta_initial_value = 0.0;
  return info;
}

FloatTensorData matcha_text_layer_norm_forward(const FloatTensorData& x,
                                               const std::vector<float>& gamma,
                                               const std::vector<float>& beta,
                                               double eps) {
  if (x.shape.size() < 2) {
    throw Error("text LayerNorm input rank must be at least 2");
  }
  if (eps <= 0.0) {
    throw Error("text LayerNorm eps must be positive");
  }

  const int64_t total =
      checked_shape_count(x.shape, "text LayerNorm tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(total)) {
    throw Error("text LayerNorm tensor shape does not match values");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t channels = x.shape.at(1);
  if (gamma.size() != static_cast<size_t>(channels) ||
      beta.size() != static_cast<size_t>(channels)) {
    throw Error("text LayerNorm gamma/beta size must match channel count");
  }

  int64_t inner = 1;
  for (size_t dim = 2; dim < x.shape.size(); ++dim) {
    inner = checked_mul_positive(inner, x.shape.at(dim),
                                 "text LayerNorm inner shape is too large");
  }

  FloatTensorData output;
  output.shape = x.shape;
  output.values.resize(x.values.size());

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t i = 0; i < inner; ++i) {
      double mean = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        const size_t offset = static_cast<size_t>((b * channels + c) * inner + i);
        mean += static_cast<double>(x.values.at(offset));
      }
      mean /= static_cast<double>(channels);

      double variance = 0.0;
      for (int64_t c = 0; c < channels; ++c) {
        const size_t offset = static_cast<size_t>((b * channels + c) * inner + i);
        const double centered = static_cast<double>(x.values.at(offset)) - mean;
        variance += centered * centered;
      }
      variance /= static_cast<double>(channels);

      const double inv_std = 1.0 / std::sqrt(variance + eps);
      for (int64_t c = 0; c < channels; ++c) {
        const size_t offset = static_cast<size_t>((b * channels + c) * inner + i);
        const double normalized =
            (static_cast<double>(x.values.at(offset)) - mean) * inv_std;
        output.values.at(offset) = static_cast<float>(
            normalized * static_cast<double>(gamma.at(static_cast<size_t>(c))) +
            static_cast<double>(beta.at(static_cast<size_t>(c))));
      }
    }
  }

  return output;
}

MatchaTextConv1dInfo matcha_text_conv1d_info(int64_t in_channels,
                                             int64_t out_channels,
                                             int64_t kernel_size,
                                             bool zero_initialized) {
  if (in_channels <= 0) {
    throw Error("text Conv1d in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("text Conv1d out_channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("text Conv1d kernel_size must be positive");
  }

  MatchaTextConv1dInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.padding = kernel_size / 2;
  info.zero_initialized = zero_initialized;
  return info;
}

FloatTensorData matcha_text_conv1d_forward(const MatchaTextConv1dInfo& info,
                                           const FloatTensorData& x,
                                           const std::vector<float>& weight,
                                           const std::vector<float>& bias) {
  if (info.in_channels <= 0 || info.out_channels <= 0) {
    throw Error("text Conv1d channels must be positive");
  }
  if (info.kernel_size <= 0) {
    throw Error("text Conv1d kernel_size must be positive");
  }
  if (info.padding < 0) {
    throw Error("text Conv1d padding must be non-negative");
  }
  if (x.shape.size() != 3) {
    throw Error("text Conv1d input rank must be 3");
  }
  const int64_t total =
      checked_shape_count(x.shape, "text Conv1d tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(total)) {
    throw Error("text Conv1d tensor shape does not match values");
  }
  const int64_t batch = x.shape.at(0);
  const int64_t input_channels = x.shape.at(1);
  const int64_t input_length = x.shape.at(2);
  if (input_channels != info.in_channels) {
    throw Error("text Conv1d input channel count does not match layer");
  }

  const int64_t kernel_values =
      checked_mul_positive(
          checked_mul_positive(info.out_channels, info.in_channels,
                               "text Conv1d weight shape is too large"),
          info.kernel_size,
          "text Conv1d weight shape is too large");
  if (weight.size() != static_cast<size_t>(kernel_values)) {
    throw Error("text Conv1d weight size does not match layer");
  }
  if (bias.size() != static_cast<size_t>(info.out_channels)) {
    throw Error("text Conv1d bias size does not match layer");
  }

  if (info.padding > (std::numeric_limits<int64_t>::max() / 2)) {
    throw Error("text Conv1d padded length is too large");
  }
  const int64_t double_padding = info.padding * 2;
  if (double_padding > std::numeric_limits<int64_t>::max() - input_length) {
    throw Error("text Conv1d padded length is too large");
  }
  const int64_t padded_length = input_length + double_padding;
  const int64_t output_length = padded_length - info.kernel_size + 1;
  if (output_length <= 0) {
    throw Error("text Conv1d output length must be positive");
  }

  FloatTensorData output;
  output.shape = {batch, info.out_channels, output_length};
  const int64_t output_count =
      checked_shape_count(output.shape, "text Conv1d output shape is too large");
  output.values.resize(static_cast<size_t>(output_count));

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t oc = 0; oc < info.out_channels; ++oc) {
      for (int64_t t = 0; t < output_length; ++t) {
        double sum = static_cast<double>(bias.at(static_cast<size_t>(oc)));
        for (int64_t ic = 0; ic < info.in_channels; ++ic) {
          for (int64_t k = 0; k < info.kernel_size; ++k) {
            const int64_t input_t = t + k - info.padding;
            if (input_t < 0 || input_t >= input_length) {
              continue;
            }
            const size_t input_offset =
                static_cast<size_t>((b * info.in_channels + ic) * input_length + input_t);
            const size_t weight_offset =
                static_cast<size_t>((oc * info.in_channels + ic) *
                                        info.kernel_size +
                                    k);
            sum += static_cast<double>(x.values.at(input_offset)) *
                   static_cast<double>(weight.at(weight_offset));
          }
        }
        const size_t output_offset =
            static_cast<size_t>((b * info.out_channels + oc) * output_length + t);
        output.values.at(output_offset) = static_cast<float>(sum);
      }
    }
  }

  return output;
}

MatchaConvReluNormInfo matcha_conv_relu_norm_info(int64_t in_channels,
                                                  int64_t hidden_channels,
                                                  int64_t out_channels,
                                                  int64_t kernel_size,
                                                  int64_t n_layers,
                                                  double p_dropout) {
  if (hidden_channels <= 0) {
    throw Error("ConvReluNorm hidden_channels must be positive");
  }
  if (n_layers <= 0) {
    throw Error("ConvReluNorm n_layers must be positive");
  }
  if (p_dropout < 0.0) {
    throw Error("ConvReluNorm dropout must be non-negative");
  }

  MatchaConvReluNormInfo info;
  info.in_channels = in_channels;
  info.hidden_channels = hidden_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.n_layers = n_layers;
  info.p_dropout = p_dropout;
  info.residual = true;
  info.conv_layers.reserve(static_cast<size_t>(n_layers));
  info.norm_layers.reserve(static_cast<size_t>(n_layers));
  info.conv_layers.push_back(
      matcha_text_conv1d_info(in_channels, hidden_channels, kernel_size));
  info.norm_layers.push_back(matcha_text_layer_norm_info(hidden_channels));
  for (int64_t i = 1; i < n_layers; ++i) {
    info.conv_layers.push_back(
        matcha_text_conv1d_info(hidden_channels, hidden_channels, kernel_size));
    info.norm_layers.push_back(matcha_text_layer_norm_info(hidden_channels));
  }
  info.projection = matcha_text_conv1d_info(hidden_channels, out_channels, 1, true);
  return info;
}

FloatTensorData matcha_conv_relu_norm_forward(
    const MatchaConvReluNormInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const MatchaConvReluNormWeights& weights) {
  if (info.n_layers <= 0) {
    throw Error("ConvReluNorm n_layers must be positive");
  }
  if (info.conv_layers.size() != static_cast<size_t>(info.n_layers) ||
      info.norm_layers.size() != static_cast<size_t>(info.n_layers)) {
    throw Error("ConvReluNorm layer metadata count does not match n_layers");
  }
  if (weights.conv_weights.size() != static_cast<size_t>(info.n_layers) ||
      weights.conv_biases.size() != static_cast<size_t>(info.n_layers) ||
      weights.norm_gammas.size() != static_cast<size_t>(info.n_layers) ||
      weights.norm_betas.size() != static_cast<size_t>(info.n_layers)) {
    throw Error("ConvReluNorm weight layer count does not match n_layers");
  }
  if (x.shape.size() != 3) {
    throw Error("ConvReluNorm input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "ConvReluNorm input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("ConvReluNorm input shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error("ConvReluNorm input channel count does not match layer");
  }
  if (info.out_channels != info.in_channels) {
    throw Error("ConvReluNorm output channels must match input channels");
  }

  FloatTensorData hidden = x;
  for (int64_t layer = 0; layer < info.n_layers; ++layer) {
    hidden = multiply_rank3_by_mask(hidden, x_mask, "ConvReluNorm");
    hidden = matcha_text_conv1d_forward(
        info.conv_layers.at(static_cast<size_t>(layer)),
        hidden,
        weights.conv_weights.at(static_cast<size_t>(layer)),
        weights.conv_biases.at(static_cast<size_t>(layer)));
    hidden = matcha_text_layer_norm_forward(
        hidden,
        weights.norm_gammas.at(static_cast<size_t>(layer)),
        weights.norm_betas.at(static_cast<size_t>(layer)),
        info.norm_layers.at(static_cast<size_t>(layer)).eps);
    for (float& value : hidden.values) {
      value = std::max(value, 0.0f);
    }
  }

  const FloatTensorData projection =
      matcha_text_conv1d_forward(info.projection,
                                 hidden,
                                 weights.projection_weight,
                                 weights.projection_bias);
  if (projection.shape != x.shape) {
    throw Error("ConvReluNorm projection shape must match residual input");
  }

  FloatTensorData residual;
  residual.shape = x.shape;
  residual.values.resize(x.values.size());
  for (size_t i = 0; i < x.values.size(); ++i) {
    residual.values.at(i) = x.values.at(i) + projection.values.at(i);
  }
  return multiply_rank3_by_mask(residual, x_mask, "ConvReluNorm");
}

MatchaDurationPredictorInfo matcha_duration_predictor_info(
    int64_t in_channels,
    int64_t filter_channels,
    int64_t kernel_size,
    double p_dropout) {
  if (filter_channels <= 0) {
    throw Error("DurationPredictor filter_channels must be positive");
  }
  if (p_dropout < 0.0) {
    throw Error("DurationPredictor dropout must be non-negative");
  }

  MatchaDurationPredictorInfo info;
  info.in_channels = in_channels;
  info.filter_channels = filter_channels;
  info.kernel_size = kernel_size;
  info.p_dropout = p_dropout;
  info.conv_1 = matcha_text_conv1d_info(in_channels, filter_channels, kernel_size);
  info.norm_1 = matcha_text_layer_norm_info(filter_channels);
  info.conv_2 = matcha_text_conv1d_info(filter_channels, filter_channels, kernel_size);
  info.norm_2 = matcha_text_layer_norm_info(filter_channels);
  info.projection = matcha_text_conv1d_info(filter_channels, 1, 1);
  return info;
}

FloatTensorData matcha_duration_predictor_forward(
    const MatchaDurationPredictorInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const MatchaDurationPredictorWeights& weights) {
  if (info.in_channels <= 0) {
    throw Error("DurationPredictor in_channels must be positive");
  }
  if (info.filter_channels <= 0) {
    throw Error("DurationPredictor filter_channels must be positive");
  }
  if (x.shape.size() != 3) {
    throw Error("DurationPredictor input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "DurationPredictor input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("DurationPredictor input shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error("DurationPredictor input channel count does not match layer");
  }

  FloatTensorData hidden = multiply_rank3_by_mask(x, x_mask, "DurationPredictor");
  hidden = matcha_text_conv1d_forward(
      info.conv_1, hidden, weights.conv_1_weight, weights.conv_1_bias);
  for (float& value : hidden.values) {
    value = std::max(value, 0.0f);
  }
  hidden = matcha_text_layer_norm_forward(
      hidden, weights.norm_1_gamma, weights.norm_1_beta, info.norm_1.eps);

  hidden = multiply_rank3_by_mask(hidden, x_mask, "DurationPredictor");
  hidden = matcha_text_conv1d_forward(
      info.conv_2, hidden, weights.conv_2_weight, weights.conv_2_bias);
  for (float& value : hidden.values) {
    value = std::max(value, 0.0f);
  }
  hidden = matcha_text_layer_norm_forward(
      hidden, weights.norm_2_gamma, weights.norm_2_beta, info.norm_2.eps);

  hidden = multiply_rank3_by_mask(hidden, x_mask, "DurationPredictor");
  hidden = matcha_text_conv1d_forward(
      info.projection, hidden, weights.projection_weight, weights.projection_bias);
  return multiply_rank3_by_mask(hidden, x_mask, "DurationPredictor");
}

MatchaTextFfnInfo matcha_text_ffn_info(int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t filter_channels,
                                       int64_t kernel_size,
                                       double p_dropout) {
  if (filter_channels <= 0) {
    throw Error("text FFN filter_channels must be positive");
  }
  if (p_dropout < 0.0) {
    throw Error("text FFN dropout must be non-negative");
  }

  MatchaTextFfnInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.filter_channels = filter_channels;
  info.kernel_size = kernel_size;
  info.p_dropout = p_dropout;
  info.conv_1 = matcha_text_conv1d_info(in_channels, filter_channels, kernel_size);
  info.conv_2 = matcha_text_conv1d_info(filter_channels, out_channels, kernel_size);
  return info;
}

FloatTensorData matcha_text_ffn_forward(const MatchaTextFfnInfo& info,
                                        const FloatTensorData& x,
                                        const FloatTensorData& x_mask,
                                        const MatchaTextFfnWeights& weights) {
  if (info.in_channels <= 0) {
    throw Error("text FFN in_channels must be positive");
  }
  if (info.filter_channels <= 0) {
    throw Error("text FFN filter_channels must be positive");
  }
  if (info.out_channels <= 0) {
    throw Error("text FFN out_channels must be positive");
  }
  if (x.shape.size() != 3) {
    throw Error("text FFN input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "text FFN input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("text FFN input shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error("text FFN input channel count does not match layer");
  }

  FloatTensorData hidden = multiply_rank3_by_mask(x, x_mask, "text FFN");
  hidden = matcha_text_conv1d_forward(
      info.conv_1, hidden, weights.conv_1_weight, weights.conv_1_bias);
  for (float& value : hidden.values) {
    value = std::max(value, 0.0f);
  }
  hidden = multiply_rank3_by_mask(hidden, x_mask, "text FFN");
  hidden = matcha_text_conv1d_forward(
      info.conv_2, hidden, weights.conv_2_weight, weights.conv_2_bias);
  return multiply_rank3_by_mask(hidden, x_mask, "text FFN");
}

namespace {

std::vector<float> matcha_attention_channels_to_heads(const FloatTensorData& x,
                                                      int64_t heads,
                                                      const char* owner) {
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " tensor rank must be 3");
  }
  const int64_t total =
      checked_shape_count(x.shape, "text attention tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(total)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  if (heads <= 0 || x.shape.at(1) % heads != 0) {
    throw Error(std::string(owner) + " channels must be divisible by heads");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t channels = x.shape.at(1);
  const int64_t time = x.shape.at(2);
  const int64_t channels_per_head = channels / heads;
  std::vector<float> output(
      static_cast<size_t>(batch * heads * time * channels_per_head), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t t = 0; t < time; ++t) {
        for (int64_t c = 0; c < channels_per_head; ++c) {
          const int64_t source_channel = h * channels_per_head + c;
          const size_t src =
              static_cast<size_t>((b * channels + source_channel) * time + t);
          const size_t dst =
              static_cast<size_t>(((b * heads + h) * time + t) *
                                      channels_per_head +
                                  c);
          output.at(dst) = x.values.at(src);
        }
      }
    }
  }
  return output;
}

FloatTensorData matcha_attention_heads_to_channels(const std::vector<float>& values,
                                                   int64_t batch,
                                                   int64_t heads,
                                                   int64_t time,
                                                   int64_t channels_per_head) {
  if (batch <= 0 || heads <= 0 || time <= 0 || channels_per_head <= 0) {
    throw Error("text attention output shape dimensions must be positive");
  }
  if (values.size() !=
      static_cast<size_t>(batch * heads * time * channels_per_head)) {
    throw Error("text attention output size does not match shape");
  }

  const int64_t channels =
      checked_mul_positive(heads, channels_per_head,
                           "text attention output channels are too large");
  FloatTensorData output;
  output.shape = {batch, channels, time};
  output.values.assign(static_cast<size_t>(batch * channels * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t c = 0; c < channels_per_head; ++c) {
        const int64_t output_channel = h * channels_per_head + c;
        for (int64_t t = 0; t < time; ++t) {
          const size_t src =
              static_cast<size_t>(((b * heads + h) * time + t) *
                                      channels_per_head +
                                  c);
          const size_t dst =
              static_cast<size_t>((b * channels + output_channel) * time + t);
          output.values.at(dst) = values.at(src);
        }
      }
    }
  }
  return output;
}

float matcha_attention_mask_value(const FloatTensorData& mask,
                                  int64_t batch,
                                  int64_t heads,
                                  int64_t query_time,
                                  int64_t key_time,
                                  int64_t b,
                                  int64_t h,
                                  int64_t tq,
                                  int64_t tk) {
  if (mask.shape.size() != 4) {
    throw Error("text MultiHeadAttention mask rank must be 4");
  }
  if (mask.shape.at(0) != batch || mask.shape.at(2) != query_time ||
      mask.shape.at(3) != key_time) {
    throw Error("text MultiHeadAttention mask batch/time dimensions must match scores");
  }
  if (mask.shape.at(1) != 1 && mask.shape.at(1) != heads) {
    throw Error("text MultiHeadAttention mask heads must be 1 or match attention heads");
  }
  const int64_t mask_total =
      checked_shape_count(mask.shape, "text MultiHeadAttention mask shape is too large");
  if (mask.values.size() != static_cast<size_t>(mask_total)) {
    throw Error("text MultiHeadAttention mask shape does not match values");
  }
  const int64_t mask_head = mask.shape.at(1) == 1 ? 0 : h;
  const size_t offset =
      static_cast<size_t>(((b * mask.shape.at(1) + mask_head) * query_time + tq) *
                              key_time +
                          tk);
  return mask.values.at(offset);
}

FloatTensorData matcha_add_rank3_tensors(const FloatTensorData& lhs,
                                         const FloatTensorData& rhs,
                                         const char* owner) {
  if (lhs.shape.size() != 3 || rhs.shape.size() != 3) {
    throw Error(std::string(owner) + " residual tensors must have rank 3");
  }
  if (lhs.shape != rhs.shape) {
    throw Error(std::string(owner) + " residual tensor shapes must match");
  }
  const int64_t count =
      checked_shape_count(lhs.shape, "text Encoder residual shape is too large");
  if (lhs.values.size() != static_cast<size_t>(count) ||
      rhs.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " residual tensor shape does not match values");
  }

  FloatTensorData output;
  output.shape = lhs.shape;
  output.values.resize(lhs.values.size());
  for (size_t i = 0; i < lhs.values.size(); ++i) {
    output.values.at(i) = lhs.values.at(i) + rhs.values.at(i);
  }
  return output;
}

FloatTensorData matcha_text_encoder_attention_mask(const FloatTensorData& x_mask,
                                                   int64_t batch,
                                                   int64_t time) {
  if (x_mask.shape.size() != 3) {
    throw Error("text Encoder mask rank must be 3");
  }
  if (x_mask.shape.at(0) != batch || x_mask.shape.at(2) != time) {
    throw Error("text Encoder mask batch/time dimensions must match input");
  }
  if (x_mask.shape.at(1) != 1) {
    throw Error("text Encoder mask channels must be 1");
  }
  const int64_t mask_count =
      checked_shape_count(x_mask.shape, "text Encoder mask shape is too large");
  if (x_mask.values.size() != static_cast<size_t>(mask_count)) {
    throw Error("text Encoder mask shape does not match values");
  }

  FloatTensorData attn_mask;
  attn_mask.shape = {batch, 1, time, time};
  attn_mask.values.assign(static_cast<size_t>(batch * time * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t tq = 0; tq < time; ++tq) {
      const size_t query_offset = static_cast<size_t>((b * 1 + 0) * time + tq);
      for (int64_t tk = 0; tk < time; ++tk) {
        const size_t key_offset = static_cast<size_t>((b * 1 + 0) * time + tk);
        const size_t dst = static_cast<size_t>((b * time + tq) * time + tk);
        attn_mask.values.at(dst) =
            x_mask.values.at(query_offset) * x_mask.values.at(key_offset);
      }
    }
  }
  return attn_mask;
}

FloatTensorData matcha_text_lengths_mask(const std::vector<int64_t>& lengths,
                                         int64_t batch,
                                         int64_t time) {
  if (batch <= 0 || time <= 0) {
    throw Error("TextEncoder token shape dimensions must be positive");
  }
  if (lengths.size() != static_cast<size_t>(batch)) {
    throw Error("TextEncoder lengths size must match batch");
  }

  FloatTensorData mask;
  mask.shape = {batch, 1, time};
  mask.values.assign(static_cast<size_t>(batch * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t length = lengths.at(static_cast<size_t>(b));
    if (length < 0) {
      throw Error("TextEncoder lengths must be non-negative");
    }
    if (length > time) {
      throw Error("TextEncoder lengths must not exceed token length");
    }
    for (int64_t t = 0; t < time; ++t) {
      mask.values.at(static_cast<size_t>(b * time + t)) =
          t < length ? 1.0f : 0.0f;
    }
  }
  return mask;
}

FloatTensorData matcha_text_embedding_forward(const MatchaTextEncoderInfo& info,
                                              const std::vector<int64_t>& token_ids,
                                              int64_t batch,
                                              const std::vector<float>& embedding_weight) {
  if (info.n_vocab <= 0 || info.n_channels <= 0) {
    throw Error("TextEncoder embedding dimensions must be positive");
  }
  if (batch <= 0) {
    throw Error("TextEncoder batch must be positive");
  }
  if (token_ids.empty()) {
    throw Error("TextEncoder token_ids must not be empty");
  }
  if (token_ids.size() % static_cast<size_t>(batch) != 0) {
    throw Error("TextEncoder token_ids size must be divisible by batch");
  }
  const int64_t embedding_count =
      checked_mul_positive(info.n_vocab,
                           info.n_channels,
                           "TextEncoder embedding weight is too large");
  if (embedding_weight.size() != static_cast<size_t>(embedding_count)) {
    throw Error("TextEncoder embedding weight size does not match layer");
  }

  const int64_t time =
      static_cast<int64_t>(token_ids.size() / static_cast<size_t>(batch));
  FloatTensorData output;
  output.shape = {batch, info.n_channels, time};
  output.values.assign(static_cast<size_t>(batch * info.n_channels * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      const int64_t token_id = token_ids.at(static_cast<size_t>(b * time + t));
      if (token_id < 0 || token_id >= info.n_vocab) {
        throw Error("TextEncoder token id out of range");
      }
      for (int64_t channel = 0; channel < info.n_channels; ++channel) {
        const size_t src =
            static_cast<size_t>(token_id * info.n_channels + channel);
        const size_t dst =
            static_cast<size_t>((b * info.n_channels + channel) * time + t);
        output.values.at(dst) =
            embedding_weight.at(src) * static_cast<float>(info.embedding_scale);
      }
    }
  }
  return output;
}

FloatTensorData matcha_text_concat_speaker(const FloatTensorData& x,
                                           const FloatTensorData& speaker_embeddings,
                                           int64_t spk_emb_dim) {
  if (x.shape.size() != 3) {
    throw Error("TextEncoder speaker concat input rank must be 3");
  }
  if (speaker_embeddings.shape.size() != 2) {
    throw Error("TextEncoder speaker embedding rank must be 2");
  }
  if (spk_emb_dim <= 0) {
    throw Error("TextEncoder speaker embedding dim must be positive");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "TextEncoder speaker concat input shape is too large");
  const int64_t speaker_count =
      checked_shape_count(speaker_embeddings.shape,
                          "TextEncoder speaker embedding shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count) ||
      speaker_embeddings.values.size() != static_cast<size_t>(speaker_count)) {
    throw Error("TextEncoder speaker concat tensor shape does not match values");
  }
  if (speaker_embeddings.shape.at(0) != x.shape.at(0)) {
    throw Error("TextEncoder speaker embedding batch must match input");
  }
  if (speaker_embeddings.shape.at(1) != spk_emb_dim) {
    throw Error("TextEncoder speaker embedding dim must match layer");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t channels = x.shape.at(1);
  const int64_t time = x.shape.at(2);
  FloatTensorData output;
  output.shape = {batch, channels + spk_emb_dim, time};
  output.values.assign(
      static_cast<size_t>(batch * (channels + spk_emb_dim) * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < time; ++t) {
        const size_t src = static_cast<size_t>((b * channels + c) * time + t);
        const size_t dst =
            static_cast<size_t>((b * (channels + spk_emb_dim) + c) * time + t);
        output.values.at(dst) = x.values.at(src);
      }
    }
    for (int64_t c = 0; c < spk_emb_dim; ++c) {
      const float value =
          speaker_embeddings.values.at(static_cast<size_t>(b * spk_emb_dim + c));
      for (int64_t t = 0; t < time; ++t) {
        const size_t dst = static_cast<size_t>(
            (b * (channels + spk_emb_dim) + channels + c) * time + t);
        output.values.at(dst) = value;
      }
    }
  }
  return output;
}

}  // namespace

MatchaTextMultiHeadAttentionForwardResult matcha_text_multi_head_attention_forward(
    const MatchaTextMultiHeadAttentionInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& c,
    const MatchaTextMultiHeadAttentionWeights& weights,
    const FloatTensorData* attn_mask) {
  if (info.channels <= 0 || info.out_channels <= 0 || info.n_heads <= 0 ||
      info.k_channels <= 0) {
    throw Error("text MultiHeadAttention dimensions must be positive");
  }
  if (info.channels % info.n_heads != 0 ||
      info.k_channels != info.channels / info.n_heads) {
    throw Error("text MultiHeadAttention channels must be divisible by heads");
  }
  if (x.shape.size() != 3 || c.shape.size() != 3) {
    throw Error("text MultiHeadAttention inputs must have rank 3");
  }
  if (x.shape.at(0) != c.shape.at(0)) {
    throw Error("text MultiHeadAttention batch sizes must match");
  }
  if (x.shape.at(1) != info.channels || c.shape.at(1) != info.channels) {
    throw Error("text MultiHeadAttention channel counts must match layer");
  }
  const int64_t batch = x.shape.at(0);
  const int64_t query_time = x.shape.at(2);
  const int64_t key_time = c.shape.at(2);

  const FloatTensorData q = matcha_text_conv1d_forward(
      info.conv_q, x, weights.conv_q_weight, weights.conv_q_bias);
  const FloatTensorData k = matcha_text_conv1d_forward(
      info.conv_k, c, weights.conv_k_weight, weights.conv_k_bias);
  const FloatTensorData v = matcha_text_conv1d_forward(
      info.conv_v, c, weights.conv_v_weight, weights.conv_v_bias);

  std::vector<float> query =
      matcha_attention_channels_to_heads(q, info.n_heads, "text MultiHeadAttention query");
  std::vector<float> key =
      matcha_attention_channels_to_heads(k, info.n_heads, "text MultiHeadAttention key");
  const std::vector<float> value =
      matcha_attention_channels_to_heads(v, info.n_heads, "text MultiHeadAttention value");

  if (info.query_rotary_dim > 0) {
    query = rotary_positional_embedding(query, batch, info.n_heads, query_time,
                                        info.k_channels, info.query_rotary_dim);
  }
  if (info.key_rotary_dim > 0) {
    key = rotary_positional_embedding(key, batch, info.n_heads, key_time,
                                      info.k_channels, info.key_rotary_dim);
  }

  if (info.proximal_bias && query_time != key_time) {
    throw Error("text MultiHeadAttention proximal bias requires self-attention");
  }
  const FloatMatrix proximal =
      info.proximal_bias ? attention_bias_proximal(query_time) : FloatMatrix{};

  MatchaTextMultiHeadAttentionForwardResult result;
  result.attention.shape = {batch, info.n_heads, query_time, key_time};
  result.attention.values.assign(
      static_cast<size_t>(batch * info.n_heads * query_time * key_time), 0.0f);
  std::vector<float> head_output(
      static_cast<size_t>(batch * info.n_heads * query_time * info.k_channels), 0.0f);

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < info.n_heads; ++h) {
      for (int64_t tq = 0; tq < query_time; ++tq) {
        std::vector<double> scores(static_cast<size_t>(key_time), 0.0);
        double max_score = -std::numeric_limits<double>::infinity();
        for (int64_t tk = 0; tk < key_time; ++tk) {
          double score = 0.0;
          for (int64_t ch = 0; ch < info.k_channels; ++ch) {
            const size_t q_offset =
                static_cast<size_t>(((b * info.n_heads + h) * query_time + tq) *
                                        info.k_channels +
                                    ch);
            const size_t k_offset =
                static_cast<size_t>(((b * info.n_heads + h) * key_time + tk) *
                                        info.k_channels +
                                    ch);
            score += static_cast<double>(query.at(q_offset)) *
                     static_cast<double>(key.at(k_offset));
          }
          score *= info.attention_scale;
          if (info.proximal_bias) {
            score += static_cast<double>(proximal.at(tq, tk));
          }
          if (attn_mask != nullptr &&
              matcha_attention_mask_value(*attn_mask, batch, info.n_heads,
                                          query_time, key_time, b, h, tq, tk) == 0.0f) {
            score = info.mask_fill_value;
          }
          scores.at(static_cast<size_t>(tk)) = score;
          max_score = std::max(max_score, score);
        }

        double denom = 0.0;
        for (double& score : scores) {
          score = std::exp(score - max_score);
          denom += score;
        }
        if (denom <= 0.0) {
          throw Error("text MultiHeadAttention softmax denominator must be positive");
        }

        for (int64_t tk = 0; tk < key_time; ++tk) {
          const float prob =
              static_cast<float>(scores.at(static_cast<size_t>(tk)) / denom);
          const size_t attn_offset =
              static_cast<size_t>(((b * info.n_heads + h) * query_time + tq) *
                                      key_time +
                                  tk);
          result.attention.values.at(attn_offset) = prob;
          for (int64_t ch = 0; ch < info.k_channels; ++ch) {
            const size_t v_offset =
                static_cast<size_t>(((b * info.n_heads + h) * key_time + tk) *
                                        info.k_channels +
                                    ch);
            const size_t out_offset =
                static_cast<size_t>(((b * info.n_heads + h) * query_time + tq) *
                                        info.k_channels +
                                    ch);
            head_output.at(out_offset) += prob * value.at(v_offset);
          }
        }
      }
    }
  }

  const FloatTensorData channels =
      matcha_attention_heads_to_channels(head_output, batch, info.n_heads,
                                         query_time, info.k_channels);
  result.output = matcha_text_conv1d_forward(
      info.conv_o, channels, weights.conv_o_weight, weights.conv_o_bias);
  return result;
}

MatchaRotaryPositionalEmbeddingInfo matcha_rotary_positional_embedding_info(
    int64_t dim,
    int64_t cached_seq_len,
    int64_t input_channels,
    int64_t base) {
  if (dim <= 0) {
    throw Error("RotaryPositionalEmbeddings dim must be positive");
  }
  if (cached_seq_len < 0) {
    throw Error("RotaryPositionalEmbeddings cached_seq_len must be non-negative");
  }
  if (input_channels < 0) {
    throw Error("RotaryPositionalEmbeddings input_channels must be non-negative");
  }
  if (input_channels != 0 && input_channels < dim) {
    throw Error("RotaryPositionalEmbeddings input_channels must cover dim");
  }
  if (base <= 0) {
    throw Error("RotaryPositionalEmbeddings base must be positive");
  }

  MatchaRotaryPositionalEmbeddingInfo info;
  info.dim = dim;
  info.base = base;
  info.cached_seq_len = cached_seq_len;
  info.theta_count = (dim + 1) / 2;
  info.cache_shape = {cached_seq_len, 1, 1, 2 * info.theta_count};
  info.input_channels = input_channels == 0 ? dim : input_channels;
  info.pass_through_channels = info.input_channels - dim;
  return info;
}

MatchaTextMultiHeadAttentionInfo matcha_text_multi_head_attention_info(
    int64_t channels,
    int64_t out_channels,
    int64_t n_heads,
    bool heads_share,
    double p_dropout,
    bool proximal_bias,
    bool proximal_init) {
  if (channels <= 0) {
    throw Error("text MultiHeadAttention channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("text MultiHeadAttention out_channels must be positive");
  }
  if (n_heads <= 0) {
    throw Error("text MultiHeadAttention n_heads must be positive");
  }
  if (channels % n_heads != 0) {
    throw Error("text MultiHeadAttention channels must be divisible by n_heads");
  }
  if (p_dropout < 0.0) {
    throw Error("text MultiHeadAttention dropout must be non-negative");
  }

  MatchaTextMultiHeadAttentionInfo info;
  info.channels = channels;
  info.out_channels = out_channels;
  info.n_heads = n_heads;
  info.heads_share = heads_share;
  info.p_dropout = p_dropout;
  info.proximal_bias = proximal_bias;
  info.proximal_init = proximal_init;
  info.k_channels = channels / n_heads;
  info.query_rotary_dim = info.k_channels / 2;
  info.key_rotary_dim = info.k_channels / 2;
  info.query_rotary =
      matcha_rotary_positional_embedding_info(info.query_rotary_dim, 0, info.k_channels);
  info.key_rotary =
      matcha_rotary_positional_embedding_info(info.key_rotary_dim, 0, info.k_channels);
  info.attention_scale = 1.0 / std::sqrt(static_cast<double>(info.k_channels));
  info.mask_fill_value = -1.0e4;
  info.conv_q = matcha_text_conv1d_info(channels, channels, 1);
  info.conv_k = matcha_text_conv1d_info(channels, channels, 1);
  info.conv_v = matcha_text_conv1d_info(channels, channels, 1);
  info.conv_o = matcha_text_conv1d_info(channels, out_channels, 1);
  info.conv_q_xavier_uniform = true;
  info.conv_k_xavier_uniform = true;
  info.conv_v_xavier_uniform = true;
  info.conv_k_copied_from_q = proximal_init;
  return info;
}

MatchaTextEncoderStackInfo matcha_text_encoder_stack_info(int64_t hidden_channels,
                                                          int64_t filter_channels,
                                                          int64_t n_heads,
                                                          int64_t n_layers,
                                                          int64_t kernel_size,
                                                          double p_dropout) {
  if (hidden_channels <= 0) {
    throw Error("text Encoder hidden_channels must be positive");
  }
  if (filter_channels <= 0) {
    throw Error("text Encoder filter_channels must be positive");
  }
  if (n_layers < 0) {
    throw Error("text Encoder n_layers must be non-negative");
  }
  if (p_dropout < 0.0) {
    throw Error("text Encoder dropout must be non-negative");
  }

  MatchaTextEncoderStackInfo info;
  info.hidden_channels = hidden_channels;
  info.filter_channels = filter_channels;
  info.n_heads = n_heads;
  info.n_layers = n_layers;
  info.kernel_size = kernel_size;
  info.p_dropout = p_dropout;
  info.attn_layers.reserve(static_cast<size_t>(n_layers));
  info.norm_layers_1.reserve(static_cast<size_t>(n_layers));
  info.ffn_layers.reserve(static_cast<size_t>(n_layers));
  info.norm_layers_2.reserve(static_cast<size_t>(n_layers));
  for (int64_t i = 0; i < n_layers; ++i) {
    info.attn_layers.push_back(
        matcha_text_multi_head_attention_info(hidden_channels,
                                              hidden_channels,
                                              n_heads,
                                              true,
                                              p_dropout));
    info.norm_layers_1.push_back(matcha_text_layer_norm_info(hidden_channels));
    info.ffn_layers.push_back(matcha_text_ffn_info(hidden_channels,
                                                   hidden_channels,
                                                   filter_channels,
                                                   kernel_size,
                                                   p_dropout));
    info.norm_layers_2.push_back(matcha_text_layer_norm_info(hidden_channels));
  }
  return info;
}

MatchaTextEncoderStackForwardResult matcha_text_encoder_stack_forward(
    const MatchaTextEncoderStackInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const MatchaTextEncoderStackWeights& weights) {
  if (info.hidden_channels <= 0) {
    throw Error("text Encoder hidden_channels must be positive");
  }
  if (info.n_layers < 0) {
    throw Error("text Encoder n_layers must be non-negative");
  }
  if (x.shape.size() != 3) {
    throw Error("text Encoder input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "text Encoder input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("text Encoder input shape does not match values");
  }
  if (x.shape.at(1) != info.hidden_channels) {
    throw Error("text Encoder input channel count does not match layer");
  }

  const size_t layer_count = static_cast<size_t>(info.n_layers);
  if (info.attn_layers.size() != layer_count ||
      info.norm_layers_1.size() != layer_count ||
      info.ffn_layers.size() != layer_count ||
      info.norm_layers_2.size() != layer_count) {
    throw Error("text Encoder layer count does not match n_layers");
  }
  if (weights.attn_weights.size() != layer_count ||
      weights.norm_1_gamma.size() != layer_count ||
      weights.norm_1_beta.size() != layer_count ||
      weights.ffn_weights.size() != layer_count ||
      weights.norm_2_gamma.size() != layer_count ||
      weights.norm_2_beta.size() != layer_count) {
    throw Error("text Encoder weight layer count does not match n_layers");
  }

  FloatTensorData hidden = x;
  const int64_t batch = x.shape.at(0);
  const int64_t time = x.shape.at(2);
  const FloatTensorData attn_mask =
      matcha_text_encoder_attention_mask(x_mask, batch, time);

  MatchaTextEncoderStackForwardResult result;
  result.attentions.reserve(layer_count);
  for (size_t layer = 0; layer < layer_count; ++layer) {
    hidden = multiply_rank3_by_mask(hidden, x_mask, "text Encoder");
    const MatchaTextMultiHeadAttentionForwardResult attention =
        matcha_text_multi_head_attention_forward(
            info.attn_layers.at(layer),
            hidden,
            hidden,
            weights.attn_weights.at(layer),
            &attn_mask);
    result.attentions.push_back(attention.attention);
    hidden = matcha_text_layer_norm_forward(
        matcha_add_rank3_tensors(hidden, attention.output, "text Encoder"),
        weights.norm_1_gamma.at(layer),
        weights.norm_1_beta.at(layer));
    const FloatTensorData ffn = matcha_text_ffn_forward(
        info.ffn_layers.at(layer), hidden, x_mask, weights.ffn_weights.at(layer));
    hidden = matcha_text_layer_norm_forward(
        matcha_add_rank3_tensors(hidden, ffn, "text Encoder"),
        weights.norm_2_gamma.at(layer),
        weights.norm_2_beta.at(layer));
  }

  result.output = multiply_rank3_by_mask(hidden, x_mask, "text Encoder");
  return result;
}

MatchaTextEncoderInfo matcha_text_encoder_info(
    const std::string& encoder_type,
    int64_t n_vocab,
    int64_t n_feats,
    int64_t n_channels,
    int64_t filter_channels,
    int64_t n_heads,
    int64_t n_layers,
    int64_t kernel_size,
    double p_dropout,
    bool prenet,
    int64_t duration_filter_channels,
    int64_t duration_kernel_size,
    double duration_dropout,
    int64_t n_spks,
    int64_t spk_emb_dim) {
  if (n_vocab <= 0) {
    throw Error("TextEncoder n_vocab must be positive");
  }
  if (n_feats <= 0) {
    throw Error("TextEncoder n_feats must be positive");
  }
  if (n_channels <= 0) {
    throw Error("TextEncoder n_channels must be positive");
  }
  if (n_spks <= 0) {
    throw Error("TextEncoder n_spks must be positive");
  }
  if (spk_emb_dim <= 0) {
    throw Error("TextEncoder spk_emb_dim must be positive");
  }

  MatchaTextEncoderInfo info;
  info.encoder_type = encoder_type;
  info.n_vocab = n_vocab;
  info.n_feats = n_feats;
  info.n_channels = n_channels;
  info.spk_emb_dim = spk_emb_dim;
  info.n_spks = n_spks;
  info.uses_speaker_conditioning = n_spks > 1;
  info.uses_prenet = prenet;
  info.embedding_init_mean = 0.0;
  info.embedding_init_std = std::pow(static_cast<double>(n_channels), -0.5);
  info.embedding_scale = std::sqrt(static_cast<double>(n_channels));
  if (prenet) {
    info.prenet = matcha_conv_relu_norm_info(n_channels, n_channels, n_channels, 5, 3, 0.5);
  }
  info.encoder_input_channels =
      n_channels + (info.uses_speaker_conditioning ? spk_emb_dim : 0);
  info.encoder = matcha_text_encoder_stack_info(info.encoder_input_channels,
                                                filter_channels,
                                                n_heads,
                                                n_layers,
                                                kernel_size,
                                                p_dropout);
  info.proj_m = matcha_text_conv1d_info(info.encoder_input_channels, n_feats, 1);
  info.proj_w = matcha_duration_predictor_info(info.encoder_input_channels,
                                               duration_filter_channels,
                                               duration_kernel_size,
                                               duration_dropout);
  return info;
}

MatchaTextEncoderForwardResult matcha_text_encoder_forward(
    const MatchaTextEncoderInfo& info,
    const std::vector<int64_t>& token_ids,
    int64_t batch,
    const std::vector<int64_t>& x_lengths,
    const MatchaTextEncoderWeights& weights,
    const FloatTensorData* speaker_embeddings) {
  if (info.n_vocab <= 0) {
    throw Error("TextEncoder n_vocab must be positive");
  }
  if (info.n_feats <= 0) {
    throw Error("TextEncoder n_feats must be positive");
  }
  if (info.n_channels <= 0) {
    throw Error("TextEncoder n_channels must be positive");
  }
  if (info.encoder_input_channels <= 0) {
    throw Error("TextEncoder encoder input channels must be positive");
  }
  if (info.uses_speaker_conditioning && speaker_embeddings == nullptr) {
    throw Error("TextEncoder speaker embeddings are required");
  }

  FloatTensorData hidden =
      matcha_text_embedding_forward(info, token_ids, batch, weights.embedding_weight);
  const int64_t time = hidden.shape.at(2);
  MatchaTextEncoderForwardResult result;
  result.x_mask = matcha_text_lengths_mask(x_lengths, batch, time);

  if (info.uses_prenet) {
    hidden = matcha_conv_relu_norm_forward(
        info.prenet, hidden, result.x_mask, weights.prenet_weights);
  }
  if (info.uses_speaker_conditioning) {
    hidden = matcha_text_concat_speaker(
        hidden, *speaker_embeddings, info.spk_emb_dim);
  }
  if (hidden.shape.at(1) != info.encoder_input_channels) {
    throw Error("TextEncoder encoder input channel count does not match layer");
  }

  const MatchaTextEncoderStackForwardResult encoder = matcha_text_encoder_stack_forward(
      info.encoder, hidden, result.x_mask, weights.encoder_weights);
  result.encoder_attentions = encoder.attentions;
  result.mu = matcha_text_conv1d_forward(
      info.proj_m, encoder.output, weights.proj_m_weight, weights.proj_m_bias);
  result.mu = multiply_rank3_by_mask(result.mu, result.x_mask, "TextEncoder");
  result.logw = matcha_duration_predictor_forward(
      info.proj_w, encoder.output, result.x_mask, weights.proj_w_weights);
  return result;
}

MatchaDecoderBlockInfo matcha_decoder_block_info(const std::string& block_type,
                                                 int64_t dim,
                                                 int64_t attention_head_dim,
                                                 int64_t num_heads,
                                                 double dropout,
                                                 const std::string& act_fn) {
  const MatchaDecoderBlockKind kind = matcha_decoder_block_kind(block_type);
  if (dim <= 0) {
    throw Error("decoder block dim must be positive");
  }
  if (attention_head_dim <= 0) {
    throw Error("decoder block attention_head_dim must be positive");
  }
  if (num_heads <= 0) {
    throw Error("decoder block num_heads must be positive");
  }
  if (dropout < 0.0) {
    throw Error("decoder block dropout must be non-negative");
  }

  MatchaDecoderBlockInfo info;
  info.kind = kind;
  info.dim = dim;
  info.attention_head_dim = attention_head_dim;
  info.num_heads = num_heads;
  info.dropout = dropout;
  if (kind == MatchaDecoderBlockKind::Transformer) {
    info.activation_fn = act_fn;
  } else {
    info.conformer_ff_mult = 1;
    info.conformer_conv_expansion_factor = 2;
    info.conformer_conv_kernel_size = 31;
  }
  return info;
}

MatchaDecoderBlockForwardResult matcha_decoder_block_forward(
    const MatchaDecoderBlockInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const MatchaDecoderBlockWeights& weights) {
  if (info.kind != MatchaDecoderBlockKind::Transformer) {
    throw Error("decoder block forward currently supports transformer blocks only");
  }
  if (info.dim <= 0 || info.attention_head_dim <= 0 || info.num_heads <= 0) {
    throw Error("decoder block dimensions must be positive");
  }
  if (x.shape.size() != 3) {
    throw Error("decoder block input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "decoder block input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("decoder block input shape does not match values");
  }
  if (x.shape.at(1) != info.dim) {
    throw Error("decoder block input channel count does not match layer");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t time = x.shape.at(2);
  const FloatTensorData hidden =
      matcha_channels_time_to_time_channels(x, info.dim, "decoder block");
  const FloatTensorData attention_mask =
      matcha_decoder_block_attention_mask(mask, batch, time);
  const MatchaTransformerBlockInfo transformer = matcha_transformer_block_info(
      info.dim,
      info.num_heads,
      info.attention_head_dim,
      info.dropout,
      0,
      info.activation_fn);

  MatchaDecoderBlockForwardResult result;
  result.transformer_block =
      matcha_transformer_block_forward(transformer,
                                       hidden,
                                       weights.transformer_block,
                                       &attention_mask);
  result.output = matcha_time_channels_to_channels_time(
      result.transformer_block.output, info.dim, "decoder block");
  return result;
}

MatchaDecoderStageForwardResult matcha_decoder_stage_forward(
    const MatchaDecoderStageInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const MatchaDecoderStageWeights& weights) {
  if (info.resnet_input_channels <= 0 || info.resnet_output_channels <= 0 ||
      info.time_embedding_dim <= 0) {
    throw Error("decoder stage dimensions must be positive");
  }
  if (info.block_count < 0) {
    throw Error("decoder stage block_count must be non-negative");
  }
  if (weights.blocks.size() != static_cast<size_t>(info.block_count)) {
    throw Error("decoder stage block weight count must match block_count");
  }

  MatchaDecoderStageForwardResult result;
  FloatTensorData hidden =
      matcha_resnet_block1d_forward(info.resnet, x, mask, time_emb, weights.resnet);
  result.blocks.reserve(weights.blocks.size());
  for (const MatchaDecoderBlockWeights& block_weights : weights.blocks) {
    MatchaDecoderBlockForwardResult block =
        matcha_decoder_block_forward(info.block, hidden, mask, block_weights);
    hidden = block.output;
    result.blocks.push_back(std::move(block));
  }
  result.residual = hidden;

  switch (info.sampling) {
    case MatchaDecoderSamplingKind::None:
      result.output = hidden;
      result.next_mask = mask;
      break;
    case MatchaDecoderSamplingKind::Downsample: {
      const FloatTensorData masked =
          multiply_rank3_by_mask(hidden, mask, "decoder stage sampling");
      result.output =
          downsample1d_forward(masked, weights.sampling_weight, weights.sampling_bias);
      result.next_mask = matcha_decoder_stage_stride2_mask(mask);
      break;
    }
    case MatchaDecoderSamplingKind::Upsample: {
      const FloatTensorData masked =
          multiply_rank3_by_mask(hidden, mask, "decoder stage sampling");
      result.output = upsample1d_forward(
          masked, weights.sampling_weight, weights.sampling_bias, false, true);
      result.next_mask = {};
      break;
    }
    case MatchaDecoderSamplingKind::Conv1d: {
      const FloatTensorData masked =
          multiply_rank3_by_mask(hidden, mask, "decoder stage sampling");
      const MatchaConv1dLayerInfo conv = matcha_conv1d_layer_info(
          info.resnet_output_channels,
          info.resnet_output_channels,
          info.sampling_conv.kernel_size,
          info.sampling_conv.stride,
          info.sampling_conv.padding,
          info.sampling_conv.transposed,
          false,
          true);
      result.output = matcha_conv1d_layer_forward(
          conv, masked, weights.sampling_weight, weights.sampling_bias, "decoder stage Conv1d");
      result.next_mask = info.stage == MatchaDecoderStageKind::Down
                             ? matcha_decoder_stage_stride2_mask(mask)
                             : mask;
      break;
    }
  }

  return result;
}

static S3ConditionalDecoderStageForwardResult s3_conditional_decoder_stage_forward_impl(
    const S3ConditionalDecoderStageInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const S3ConditionalDecoderStageWeights& weights,
    bool capture_traces) {
  if (info.resnet_input_channels <= 0 || info.resnet_output_channels <= 0 ||
      info.time_embedding_dim <= 0) {
    throw Error("conditional decoder stage dimensions must be positive");
  }
  if (info.block_count < 0) {
    throw Error("conditional decoder stage block_count must be non-negative");
  }
  if (weights.blocks.size() != static_cast<size_t>(info.block_count)) {
    throw Error("conditional decoder stage block weight count must match block_count");
  }

  S3ConditionalDecoderStageForwardResult result;
  FloatTensorData hidden =
      info.uses_causal_resnet
          ? s3_causal_resnet_block1d_forward(
                info.causal_resnet, x, mask, time_emb, weights.causal_resnet)
          : matcha_resnet_block1d_forward(
                info.resnet, x, mask, time_emb, weights.resnet);

  if (capture_traces) {
    result.blocks.reserve(weights.blocks.size());
  }
  if (!weights.blocks.empty()) {
    const int64_t batch = hidden.shape.at(0);
    const int64_t time = hidden.shape.at(2);
    FloatTensorData hidden_time_channels =
        matcha_channels_time_to_time_channels(
            hidden, info.resnet_output_channels, "conditional decoder stage");
    FloatTensorData attention_mask;
    const FloatTensorData* attention_mask_ptr = nullptr;
    if (info.static_chunk_size > 0 ||
        !rank3_time_mask_all_active(mask,
                                    batch,
                                    time,
                                    "conditional decoder stage")) {
      attention_mask =
          s3_conditional_decoder_attention_mask(mask, batch, time, info.static_chunk_size);
      attention_mask_ptr = &attention_mask;
    }
    for (const MatchaTransformerBlockWeights& block_weights : weights.blocks) {
      MatchaTransformerBlockForwardResult block =
          matcha_transformer_block_forward_impl(info.transformer_block,
                                                hidden_time_channels,
                                                block_weights,
                                                attention_mask_ptr,
                                                nullptr,
                                                nullptr,
                                                capture_traces);
      hidden_time_channels = block.output;
      if (capture_traces) {
        result.blocks.push_back(std::move(block));
      }
    }
    hidden = matcha_time_channels_to_channels_time(
        hidden_time_channels, info.resnet_output_channels, "conditional decoder stage");
  }
  result.residual = hidden;

  switch (info.sampling) {
    case MatchaDecoderSamplingKind::None:
      result.output = hidden;
      result.next_mask = mask;
      break;
    case MatchaDecoderSamplingKind::Downsample: {
      const FloatTensorData masked =
          multiply_rank3_by_mask(hidden, mask, "conditional decoder stage sampling");
      result.output =
          downsample1d_forward(masked, weights.sampling_weight, weights.sampling_bias);
      result.next_mask = matcha_decoder_stage_stride2_mask(mask);
      break;
    }
    case MatchaDecoderSamplingKind::Upsample: {
      const FloatTensorData masked =
          multiply_rank3_by_mask(hidden, mask, "conditional decoder stage sampling");
      result.output = upsample1d_forward(
          masked, weights.sampling_weight, weights.sampling_bias, false, true);
      result.next_mask = {};
      break;
    }
    case MatchaDecoderSamplingKind::Conv1d: {
      const FloatTensorData masked =
          multiply_rank3_by_mask(hidden, mask, "conditional decoder stage sampling");
      if (info.uses_causal_sampling_conv) {
        result.output = s3_causal_conv1d_forward(info.causal_sampling_conv,
                                                 masked,
                                                 weights.sampling_weight,
                                                 weights.sampling_bias);
      } else {
        const MatchaConv1dLayerInfo conv = matcha_conv1d_layer_info(
            info.resnet_output_channels,
            info.resnet_output_channels,
            info.sampling_conv.kernel_size,
            info.sampling_conv.stride,
            info.sampling_conv.padding,
            info.sampling_conv.transposed,
            false,
            true);
        result.output = matcha_conv1d_layer_forward(
            conv,
            masked,
            weights.sampling_weight,
            weights.sampling_bias,
            "conditional decoder stage Conv1d");
      }
      result.next_mask = info.stage == MatchaDecoderStageKind::Down
                             ? matcha_decoder_stage_stride2_mask(mask)
                             : mask;
      break;
    }
  }

  return result;
}

S3ConditionalDecoderStageForwardResult s3_conditional_decoder_stage_forward(
    const S3ConditionalDecoderStageInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const S3ConditionalDecoderStageWeights& weights) {
  return s3_conditional_decoder_stage_forward_impl(info,
                                                   x,
                                                   mask,
                                                   time_emb,
                                                   weights,
                                                   true);
}

static S3ConditionalDecoderForwardResult s3_conditional_decoder_forward_impl(
    const S3ConditionalDecoderTopology& topology,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& mu,
    const std::vector<float>& timesteps,
    const S3ConditionalDecoderWeights& weights,
    const FloatTensorData* speaker_embeddings,
    const FloatTensorData* cond,
    const std::vector<float>* meanflow_end_timesteps,
    bool capture_traces) {
  if (topology.in_channels <= 0 || topology.out_channels <= 0 ||
      topology.sinusoidal_time_embedding_dim <= 0 || topology.time_embedding_dim <= 0) {
    throw Error("conditional decoder dimensions must be positive");
  }
  if (topology.down_blocks.empty()) {
    throw Error("conditional decoder topology must have at least one down block");
  }
  if (topology.up_blocks.empty()) {
    throw Error("conditional decoder topology must have at least one up block");
  }
  if (weights.down_blocks.size() != topology.down_blocks.size()) {
    throw Error("conditional decoder down block weight count must match topology");
  }
  if (weights.mid_blocks.size() != topology.mid_blocks.size()) {
    throw Error("conditional decoder mid block weight count must match topology");
  }
  if (weights.up_blocks.size() != topology.up_blocks.size()) {
    throw Error("conditional decoder up block weight count must match topology");
  }

  FloatTensorData hidden = concat_rank3_channels({&x, &mu}, "conditional decoder input");
  const int64_t batch = hidden.shape.at(0);
  const int64_t time = hidden.shape.at(2);
  if (speaker_embeddings != nullptr) {
    const FloatTensorData repeated_speaker =
        repeat_rank2_channels_to_time(*speaker_embeddings,
                                      time,
                                      "conditional decoder speaker");
    if (repeated_speaker.shape.at(0) != batch) {
      throw Error("conditional decoder speaker batch must match input");
    }
    hidden = concat_rank3_channels(
        {&hidden, &repeated_speaker}, "conditional decoder speaker input");
  }
  if (cond != nullptr) {
    if (cond->shape.size() != 3 || cond->shape.at(0) != batch ||
        cond->shape.at(2) != time) {
      throw Error("conditional decoder cond tensor must have matching batch/time");
    }
    hidden = concat_rank3_channels({&hidden, cond}, "conditional decoder cond input");
  }
  if (hidden.shape.at(1) != topology.in_channels) {
    throw Error("conditional decoder input channel count does not match topology");
  }
  if (timesteps.size() != static_cast<size_t>(batch)) {
    throw Error("conditional decoder timestep count must match batch");
  }
  (void)multiply_rank3_by_mask(hidden, mask, "conditional decoder input");

  const auto make_time_embedding = [&](const std::vector<float>& positions,
                                       const char* owner) {
    if (positions.size() != static_cast<size_t>(batch)) {
      throw Error(std::string(owner) + " timestep count must match batch");
    }
    const FloatMatrix sinusoidal = matcha_sinusoidal_pos_embedding(
        positions,
        topology.sinusoidal_time_embedding_dim,
        topology.sinusoidal_time_embedding_scale);
    FloatTensorData time_sample;
    time_sample.shape = {sinusoidal.rows, sinusoidal.cols};
    time_sample.values = sinusoidal.values;
    return matcha_timestep_embedding_forward(
        topology.time_mlp, time_sample, weights.time_mlp);
  };

  S3ConditionalDecoderForwardResult result;
  result.time_embedding = make_time_embedding(timesteps, "conditional decoder");
  if (topology.meanflow) {
    if (meanflow_end_timesteps == nullptr) {
      throw Error("conditional decoder meanflow requires end timesteps");
    }
    result.meanflow_end_time_embedding =
        make_time_embedding(*meanflow_end_timesteps, "conditional decoder meanflow");
    const FloatTensorData concat_embed =
        concat_rank2_features({&result.time_embedding,
                               &result.meanflow_end_time_embedding},
                              "conditional decoder meanflow");
    result.time_embedding = matcha_linear_rank2(concat_embed,
                                                topology.time_embed_mixer.in_features,
                                                topology.time_embed_mixer.out_features,
                                                weights.time_embed_mixer_weight,
                                                nullptr,
                                                "IntMeanFlow time mixer");
  }

  std::vector<FloatTensorData> hiddens;
  std::vector<FloatTensorData> masks;
  hiddens.reserve(topology.down_blocks.size());
  masks.reserve(topology.down_blocks.size() + 1);
  masks.push_back(mask);

  if (capture_traces) {
    result.down_blocks.reserve(topology.down_blocks.size());
  }
  for (size_t i = 0; i < topology.down_blocks.size(); ++i) {
    S3ConditionalDecoderStageForwardResult block =
        s3_conditional_decoder_stage_forward_impl(topology.down_blocks.at(i),
                                                  hidden,
                                                  masks.back(),
                                                  result.time_embedding,
                                                  weights.down_blocks.at(i),
                                                  capture_traces);
    hidden = block.output;
    hiddens.push_back(block.residual);
    masks.push_back(block.next_mask);
    if (capture_traces) {
      result.down_blocks.push_back(std::move(block));
    }
  }

  masks.pop_back();
  if (masks.empty()) {
    throw Error("conditional decoder mask stack underflow after down blocks");
  }
  FloatTensorData mid_mask = masks.back();

  if (capture_traces) {
    result.mid_blocks.reserve(topology.mid_blocks.size());
  }
  for (size_t i = 0; i < topology.mid_blocks.size(); ++i) {
    S3ConditionalDecoderStageForwardResult block =
        s3_conditional_decoder_stage_forward_impl(topology.mid_blocks.at(i),
                                                  hidden,
                                                  mid_mask,
                                                  result.time_embedding,
                                                  weights.mid_blocks.at(i),
                                                  capture_traces);
    hidden = block.output;
    mid_mask = block.next_mask;
    if (capture_traces) {
      result.mid_blocks.push_back(std::move(block));
    }
  }

  FloatTensorData last_up_mask;
  if (capture_traces) {
    result.up_blocks.reserve(topology.up_blocks.size());
  }
  for (size_t i = 0; i < topology.up_blocks.size(); ++i) {
    if (masks.empty() || hiddens.empty()) {
      throw Error("conditional decoder skip stack underflow during up blocks");
    }
    last_up_mask = masks.back();
    masks.pop_back();
    const FloatTensorData skip = hiddens.back();
    hiddens.pop_back();
    hidden = slice_rank3_time_prefix(
        hidden, skip.shape.at(2), "conditional decoder up skip");
    hidden = concat_rank3_channels({&hidden, &skip}, "conditional decoder up skip");
    S3ConditionalDecoderStageForwardResult block =
        s3_conditional_decoder_stage_forward_impl(topology.up_blocks.at(i),
                                                  hidden,
                                                  last_up_mask,
                                                  result.time_embedding,
                                                  weights.up_blocks.at(i),
                                                  capture_traces);
    hidden = block.output;
    if (capture_traces) {
      result.up_blocks.push_back(std::move(block));
    }
  }
  if (!hiddens.empty()) {
    throw Error("conditional decoder skip stack did not drain");
  }

  const FloatTensorData final_hidden =
      topology.uses_causal_final_block
          ? s3_causal_block1d_forward(topology.causal_final_block,
                                      hidden,
                                      last_up_mask,
                                      weights.causal_final_block)
          : matcha_block1d_forward(topology.final_block,
                                   hidden,
                                   last_up_mask,
                                   weights.final_block);
  const FloatTensorData final_masked =
      multiply_rank3_by_mask(final_hidden,
                             last_up_mask,
                             "conditional decoder final projection");
  const FloatTensorData projected = matcha_conv1d_layer_forward(
      topology.final_proj,
      final_masked,
      weights.final_proj_weight,
      weights.final_proj_bias,
      "conditional decoder final projection");
  result.output = multiply_rank3_by_mask(projected, mask, "conditional decoder output");
  return result;
}

S3ConditionalDecoderForwardResult s3_conditional_decoder_forward(
    const S3ConditionalDecoderTopology& topology,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& mu,
    const std::vector<float>& timesteps,
    const S3ConditionalDecoderWeights& weights,
    const FloatTensorData* speaker_embeddings,
    const FloatTensorData* cond,
    const std::vector<float>* meanflow_end_timesteps) {
  return s3_conditional_decoder_forward_impl(topology,
                                             x,
                                             mask,
                                             mu,
                                             timesteps,
                                             weights,
                                             speaker_embeddings,
                                             cond,
                                             meanflow_end_timesteps,
                                             true);
}

S3ConditionalDecoderWeights s3_conditional_decoder_weights_from_state_dict(
    const S3ConditionalDecoderTopology& topology,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (topology.time_embedding_dim <= 0) {
    throw Error("S3 ConditionalDecoder state_dict dimensions must be positive");
  }

  S3ConditionalDecoderWeights weights;
  weights.time_mlp =
      matcha_timestep_embedding_weights_from_state_dict(topology.time_mlp,
                                                       tensors,
                                                       prefix + "time_mlp.",
                                                       "S3 ConditionalDecoder time_mlp");
  if (topology.has_time_embed_mixer) {
    weights.time_embed_mixer_weight =
        require_named_tensor_values(tensors,
                                    prefix + "time_embed_mixer.weight",
                                    {topology.time_embed_mixer.out_features,
                                     topology.time_embed_mixer.in_features},
                                    "S3 ConditionalDecoder time_embed_mixer");
  } else if (find_named_tensor(tensors, prefix + "time_embed_mixer.weight") != nullptr) {
    throw Error("S3 ConditionalDecoder time_embed_mixer tensor present for non-meanflow topology: " +
                prefix + "time_embed_mixer.weight");
  }

  weights.down_blocks.reserve(topology.down_blocks.size());
  for (size_t i = 0; i < topology.down_blocks.size(); ++i) {
    weights.down_blocks.push_back(
        s3_conditional_decoder_stage_weights_from_state_dict(
            topology.down_blocks.at(i),
            tensors,
            prefix + "down_blocks." + std::to_string(i) + ".",
            "S3 ConditionalDecoder down block"));
  }
  weights.mid_blocks.reserve(topology.mid_blocks.size());
  for (size_t i = 0; i < topology.mid_blocks.size(); ++i) {
    weights.mid_blocks.push_back(
        s3_conditional_decoder_stage_weights_from_state_dict(
            topology.mid_blocks.at(i),
            tensors,
            prefix + "mid_blocks." + std::to_string(i) + ".",
            "S3 ConditionalDecoder mid block"));
  }
  weights.up_blocks.reserve(topology.up_blocks.size());
  for (size_t i = 0; i < topology.up_blocks.size(); ++i) {
    weights.up_blocks.push_back(
        s3_conditional_decoder_stage_weights_from_state_dict(
            topology.up_blocks.at(i),
            tensors,
            prefix + "up_blocks." + std::to_string(i) + ".",
            "S3 ConditionalDecoder up block"));
  }

  if (topology.uses_causal_final_block) {
    weights.causal_final_block =
        s3_causal_block1d_weights_from_state_dict(topology.causal_final_block,
                                                  tensors,
                                                  prefix + "final_block.",
                                                  "S3 ConditionalDecoder final_block");
  } else {
    weights.final_block =
        matcha_block1d_weights_from_state_dict(topology.final_block,
                                               tensors,
                                               prefix + "final_block.",
                                               "S3 ConditionalDecoder final_block");
  }

  const S3Conv1dStateDictWeights final_proj =
      matcha_conv1d_weights_from_state_dict(topology.final_proj,
                                            tensors,
                                            prefix + "final_proj.",
                                            "S3 ConditionalDecoder final_proj");
  weights.final_proj_weight = final_proj.weight;
  weights.final_proj_bias = final_proj.bias;
  return weights;
}

S3ConditionalDecoderWeights s3_conditional_decoder_weights_from_checkpoint(
    const S3ConditionalDecoderTopology& topology,
    const std::string& path,
    const std::string& prefix) {
  return s3_conditional_decoder_weights_from_state_dict(
      topology, load_checkpoint_as_named_float_tensors(path), prefix);
}

MatchaDecoderForwardResult matcha_decoder_forward(
    const MatchaDecoderTopology& topology,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& mu,
    const std::vector<float>& timesteps,
    const MatchaDecoderWeights& weights,
    const FloatTensorData* speaker_embeddings) {
  if (topology.in_channels <= 0 || topology.out_channels <= 0 ||
      topology.time_embedding_dim <= 0) {
    throw Error("decoder dimensions must be positive");
  }
  if (topology.down_blocks.empty()) {
    throw Error("decoder topology must have at least one down block");
  }
  if (topology.up_blocks.empty()) {
    throw Error("decoder topology must have at least one up block");
  }
  if (weights.down_blocks.size() != topology.down_blocks.size()) {
    throw Error("decoder down block weight count must match topology");
  }
  if (weights.mid_blocks.size() != topology.mid_blocks.size()) {
    throw Error("decoder mid block weight count must match topology");
  }
  if (weights.up_blocks.size() != topology.up_blocks.size()) {
    throw Error("decoder up block weight count must match topology");
  }

  FloatTensorData hidden = concat_rank3_channels({&x, &mu}, "decoder input");
  const int64_t batch = hidden.shape.at(0);
  const int64_t time = hidden.shape.at(2);
  if (speaker_embeddings != nullptr) {
    const FloatTensorData repeated_speaker =
        repeat_rank2_channels_to_time(*speaker_embeddings, time, "decoder speaker");
    if (repeated_speaker.shape.at(0) != batch) {
      throw Error("decoder speaker batch must match input");
    }
    hidden = concat_rank3_channels({&hidden, &repeated_speaker}, "decoder speaker input");
  }
  if (hidden.shape.at(1) != topology.in_channels) {
    throw Error("decoder input channel count does not match topology");
  }
  if (timesteps.size() != static_cast<size_t>(batch)) {
    throw Error("decoder timestep count must match batch");
  }
  (void)multiply_rank3_by_mask(hidden, mask, "decoder input");

  const FloatMatrix sinusoidal =
      matcha_sinusoidal_pos_embedding(timesteps, topology.in_channels);
  FloatTensorData time_sample;
  time_sample.shape = {sinusoidal.rows, sinusoidal.cols};
  time_sample.values = sinusoidal.values;

  MatchaDecoderForwardResult result;
  result.time_embedding =
      matcha_timestep_embedding_forward(topology.time_mlp, time_sample, weights.time_mlp);

  std::vector<FloatTensorData> hiddens;
  std::vector<FloatTensorData> masks;
  hiddens.reserve(topology.down_blocks.size());
  masks.reserve(topology.down_blocks.size() + 1);
  masks.push_back(mask);

  result.down_blocks.reserve(topology.down_blocks.size());
  for (size_t i = 0; i < topology.down_blocks.size(); ++i) {
    MatchaDecoderStageForwardResult block =
        matcha_decoder_stage_forward(topology.down_blocks.at(i),
                                     hidden,
                                     masks.back(),
                                     result.time_embedding,
                                     weights.down_blocks.at(i));
    hidden = block.output;
    hiddens.push_back(block.residual);
    masks.push_back(block.next_mask);
    result.down_blocks.push_back(std::move(block));
  }

  masks.pop_back();
  if (masks.empty()) {
    throw Error("decoder mask stack underflow after down blocks");
  }
  FloatTensorData mid_mask = masks.back();

  result.mid_blocks.reserve(topology.mid_blocks.size());
  for (size_t i = 0; i < topology.mid_blocks.size(); ++i) {
    MatchaDecoderStageForwardResult block =
        matcha_decoder_stage_forward(topology.mid_blocks.at(i),
                                     hidden,
                                     mid_mask,
                                     result.time_embedding,
                                     weights.mid_blocks.at(i));
    hidden = block.output;
    mid_mask = block.next_mask;
    result.mid_blocks.push_back(std::move(block));
  }

  FloatTensorData last_up_mask;
  result.up_blocks.reserve(topology.up_blocks.size());
  for (size_t i = 0; i < topology.up_blocks.size(); ++i) {
    if (masks.empty() || hiddens.empty()) {
      throw Error("decoder skip stack underflow during up blocks");
    }
    last_up_mask = masks.back();
    masks.pop_back();
    const FloatTensorData skip = hiddens.back();
    hiddens.pop_back();
    hidden = concat_rank3_channels({&hidden, &skip}, "decoder up skip");
    MatchaDecoderStageForwardResult block =
        matcha_decoder_stage_forward(topology.up_blocks.at(i),
                                     hidden,
                                     last_up_mask,
                                     result.time_embedding,
                                     weights.up_blocks.at(i));
    hidden = block.output;
    result.up_blocks.push_back(std::move(block));
  }
  if (!hiddens.empty()) {
    throw Error("decoder skip stack did not drain");
  }

  const FloatTensorData final_hidden =
      matcha_block1d_forward(topology.final_block, hidden, last_up_mask, weights.final_block);
  const FloatTensorData final_masked =
      multiply_rank3_by_mask(final_hidden, last_up_mask, "decoder final projection");
  const FloatTensorData projected = matcha_conv1d_layer_forward(
      topology.final_proj,
      final_masked,
      weights.final_proj_weight,
      weights.final_proj_bias,
      "decoder final projection");
  result.output = multiply_rank3_by_mask(projected, mask, "decoder output");
  return result;
}

MatchaDecoderTopology matcha_decoder_topology(int64_t in_channels,
                                              int64_t out_channels,
                                              const std::vector<int64_t>& channels,
                                              double dropout,
                                              int64_t attention_head_dim,
                                              int64_t n_blocks,
                                              int64_t num_mid_blocks,
                                              int64_t num_heads,
                                              const std::string& act_fn,
                                              const std::string& down_block_type,
                                              const std::string& mid_block_type,
                                              const std::string& up_block_type) {
  if (in_channels <= 0) {
    throw Error("decoder in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("decoder out_channels must be positive");
  }
  if (channels.empty()) {
    throw Error("decoder channels must not be empty");
  }
  if (n_blocks < 0) {
    throw Error("decoder n_blocks must be non-negative");
  }
  if (num_mid_blocks < 0) {
    throw Error("decoder num_mid_blocks must be non-negative");
  }
  for (const int64_t channel : channels) {
    if (channel <= 0) {
      throw Error("decoder channels must be positive");
    }
  }

  MatchaDecoderTopology topology;
  topology.in_channels = in_channels;
  topology.out_channels = out_channels;
  topology.channels = channels;
  topology.time_embedding_dim =
      checked_mul_positive(channels.front(), 4, "decoder time embedding dim is too large");
  topology.time_activation_fn = "silu";
  topology.time_mlp = matcha_timestep_embedding_info(in_channels,
                                                     topology.time_embedding_dim,
                                                     topology.time_activation_fn);
  topology.final_block_channels = channels.front();
  topology.final_block = matcha_block1d_info(channels.front(), channels.front());
  topology.final_proj_in_channels = channels.front();
  topology.final_proj_out_channels = out_channels;
  topology.final_proj = matcha_conv1d_layer_info(channels.front(), out_channels, 1, 1, 0,
                                                 false, false, true);

  const auto make_stage = [&](MatchaDecoderStageKind stage,
                              int64_t index,
                              int64_t resnet_input_channels,
                              int64_t resnet_output_channels,
                              const std::string& block_type,
                              MatchaDecoderSamplingKind sampling,
                              Conv1dSpec sampling_conv) {
    MatchaDecoderStageInfo info;
    info.stage = stage;
    info.index = index;
    info.resnet_input_channels = resnet_input_channels;
    info.resnet_output_channels = resnet_output_channels;
    info.time_embedding_dim = topology.time_embedding_dim;
    info.resnet = matcha_resnet_block1d_info(resnet_input_channels,
                                             resnet_output_channels,
                                             topology.time_embedding_dim);
    info.block_count = n_blocks;
    if (n_blocks > 0) {
      info.block = matcha_decoder_block_info(block_type,
                                             resnet_output_channels,
                                             attention_head_dim,
                                             num_heads,
                                             dropout,
                                             act_fn);
    }
    info.sampling = sampling;
    info.sampling_conv = sampling_conv;
    return info;
  };

  int64_t output_channel = in_channels;
  for (size_t i = 0; i < channels.size(); ++i) {
    const int64_t input_channel = output_channel;
    output_channel = channels[i];
    const bool is_last = i == channels.size() - 1;
    topology.down_blocks.push_back(make_stage(
        MatchaDecoderStageKind::Down,
        static_cast<int64_t>(i),
        input_channel,
        output_channel,
        down_block_type,
        is_last ? MatchaDecoderSamplingKind::Conv1d : MatchaDecoderSamplingKind::Downsample,
        is_last ? Conv1dSpec{3, 1, 1, false, true} : downsample1d_conv_spec()));
  }

  for (int64_t i = 0; i < num_mid_blocks; ++i) {
    topology.mid_blocks.push_back(make_stage(MatchaDecoderStageKind::Mid,
                                             i,
                                             channels.back(),
                                             output_channel,
                                             mid_block_type,
                                             MatchaDecoderSamplingKind::None,
                                             {}));
  }

  std::vector<int64_t> up_channels(channels.rbegin(), channels.rend());
  up_channels.push_back(channels.front());
  for (size_t i = 0; i + 1 < up_channels.size(); ++i) {
    const int64_t input_channel = up_channels[i];
    output_channel = up_channels[i + 1];
    const bool is_last = i == up_channels.size() - 2;
    topology.up_blocks.push_back(make_stage(
        MatchaDecoderStageKind::Up,
        static_cast<int64_t>(i),
        checked_mul_positive(2, input_channel, "decoder up-block channels are too large"),
        output_channel,
        up_block_type,
        is_last ? MatchaDecoderSamplingKind::Conv1d : MatchaDecoderSamplingKind::Upsample,
        is_last ? Conv1dSpec{3, 1, 1, false, true} : upsample1d_conv_spec()));
  }

  return topology;
}

S3ConditionalDecoderTopology s3_conditional_decoder_topology(
    int64_t in_channels,
    int64_t out_channels,
    bool causal,
    const std::vector<int64_t>& channels,
    double dropout,
    int64_t attention_head_dim,
    int64_t n_blocks,
    int64_t num_mid_blocks,
    int64_t num_heads,
    const std::string& act_fn,
    bool meanflow) {
  if (in_channels <= 0) {
    throw Error("conditional decoder in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("conditional decoder out_channels must be positive");
  }
  if (channels.empty()) {
    throw Error("conditional decoder channels must not be empty");
  }
  if (dropout < 0.0 || dropout >= 1.0) {
    throw Error("conditional decoder dropout must be in [0, 1)");
  }
  if (attention_head_dim <= 0) {
    throw Error("conditional decoder attention_head_dim must be positive");
  }
  if (n_blocks < 0) {
    throw Error("conditional decoder n_blocks must be non-negative");
  }
  if (num_mid_blocks < 0) {
    throw Error("conditional decoder num_mid_blocks must be non-negative");
  }
  if (num_heads <= 0) {
    throw Error("conditional decoder num_heads must be positive");
  }
  for (const int64_t channel : channels) {
    if (channel <= 0) {
      throw Error("conditional decoder channels must be positive");
    }
  }

  S3ConditionalDecoderTopology topology;
  topology.in_channels = in_channels;
  topology.out_channels = out_channels;
  topology.causal = causal;
  topology.meanflow = meanflow;
  topology.channels = channels;
  topology.dropout = dropout;
  topology.attention_head_dim = attention_head_dim;
  topology.n_blocks = n_blocks;
  topology.num_mid_blocks = num_mid_blocks;
  topology.num_heads = num_heads;
  topology.activation_fn = act_fn;
  topology.static_chunk_size = 0;
  topology.sinusoidal_time_embedding_dim = in_channels;
  topology.sinusoidal_time_embedding_scale = 1000.0;
  topology.time_embedding_dim =
      checked_mul_positive(channels.front(), 4, "conditional decoder time embedding dim is too large");
  topology.time_activation_fn = "silu";
  topology.time_mlp = matcha_timestep_embedding_info(in_channels,
                                                     topology.time_embedding_dim,
                                                     topology.time_activation_fn);
  topology.has_time_embed_mixer = meanflow;
  if (meanflow) {
    topology.time_embed_mixer = intmeanflow_time_mixer_info(topology.time_embedding_dim);
  }
  topology.final_block_channels = channels.front();
  topology.uses_causal_final_block = causal;
  if (causal) {
    topology.causal_final_block = s3_causal_block1d_info(channels.front(), channels.front());
  } else {
    topology.final_block = matcha_block1d_info(channels.front(), channels.front());
  }
  topology.final_proj_in_channels = channels.front();
  topology.final_proj_out_channels = out_channels;
  topology.final_proj = matcha_conv1d_layer_info(channels.front(), out_channels, 1, 1, 0,
                                                 false, false, true);

  const auto make_stage = [&](MatchaDecoderStageKind stage,
                              int64_t index,
                              int64_t resnet_input_channels,
                              int64_t resnet_output_channels,
                              MatchaDecoderSamplingKind sampling,
                              Conv1dSpec sampling_conv,
                              bool uses_causal_sampling_conv) {
    S3ConditionalDecoderStageInfo info;
    info.stage = stage;
    info.index = index;
    info.resnet_input_channels = resnet_input_channels;
    info.resnet_output_channels = resnet_output_channels;
    info.time_embedding_dim = topology.time_embedding_dim;
    info.causal = causal;
    info.uses_causal_resnet = causal;
    if (causal) {
      info.causal_resnet = s3_causal_resnet_block1d_info(resnet_input_channels,
                                                         resnet_output_channels,
                                                         topology.time_embedding_dim);
    } else {
      info.resnet = matcha_resnet_block1d_info(resnet_input_channels,
                                               resnet_output_channels,
                                               topology.time_embedding_dim);
    }
    info.block_count = n_blocks;
    if (n_blocks > 0) {
      info.transformer_block = matcha_transformer_block_info(resnet_output_channels,
                                                             num_heads,
                                                             attention_head_dim,
                                                             dropout,
                                                             0,
                                                             act_fn);
    }
    info.static_chunk_size = topology.static_chunk_size;
    info.sampling = sampling;
    info.sampling_conv = sampling_conv;
    info.uses_causal_sampling_conv = uses_causal_sampling_conv;
    if (uses_causal_sampling_conv) {
      info.causal_sampling_conv = s3_causal_conv1d_info(resnet_output_channels,
                                                        resnet_output_channels,
                                                        3);
    }
    return info;
  };

  int64_t output_channel = in_channels;
  for (size_t i = 0; i < channels.size(); ++i) {
    const int64_t input_channel = output_channel;
    output_channel = channels[i];
    const bool is_last = i == channels.size() - 1;
    topology.down_blocks.push_back(make_stage(
        MatchaDecoderStageKind::Down,
        static_cast<int64_t>(i),
        input_channel,
        output_channel,
        is_last ? MatchaDecoderSamplingKind::Conv1d : MatchaDecoderSamplingKind::Downsample,
        is_last && causal ? Conv1dSpec{3, 1, 0, false, true}
                          : is_last ? Conv1dSpec{3, 1, 1, false, true}
                                    : downsample1d_conv_spec(),
        is_last && causal));
  }

  for (int64_t i = 0; i < num_mid_blocks; ++i) {
    topology.mid_blocks.push_back(make_stage(MatchaDecoderStageKind::Mid,
                                             i,
                                             channels.back(),
                                             output_channel,
                                             MatchaDecoderSamplingKind::None,
                                             {},
                                             false));
  }

  std::vector<int64_t> up_channels(channels.rbegin(), channels.rend());
  up_channels.push_back(channels.front());
  for (size_t i = 0; i + 1 < up_channels.size(); ++i) {
    const int64_t input_channel = up_channels[i];
    output_channel = up_channels[i + 1];
    const bool is_last = i == up_channels.size() - 2;
    topology.up_blocks.push_back(make_stage(
        MatchaDecoderStageKind::Up,
        static_cast<int64_t>(i),
        checked_mul_positive(2, input_channel, "conditional decoder up-block channels are too large"),
        output_channel,
        is_last ? MatchaDecoderSamplingKind::Conv1d : MatchaDecoderSamplingKind::Upsample,
        is_last && causal ? Conv1dSpec{3, 1, 0, false, true}
                          : is_last ? Conv1dSpec{3, 1, 1, false, true}
                                    : upsample1d_conv_spec(),
        is_last && causal));
  }

  return topology;
}

MatchaBaseCFMInfo matcha_base_cfm_info(int64_t n_feats,
                                       int64_t n_spks,
                                       int64_t spk_emb_dim) {
  if (n_feats <= 0) {
    throw Error("Matcha BASECFM n_feats must be positive");
  }
  if (n_spks < 0) {
    throw Error("Matcha BASECFM n_spks must be non-negative");
  }
  if (spk_emb_dim <= 0) {
    throw Error("Matcha BASECFM spk_emb_dim must be positive");
  }

  MatchaBaseCFMInfo info;
  info.n_feats = n_feats;
  info.n_spks = n_spks;
  info.spk_emb_dim = spk_emb_dim;
  info.cfm_params = CFM_PARAMS();
  info.solver = info.cfm_params.solver;
  info.sigma_min = info.cfm_params.sigma_min;
  info.sigma_min_fallback = 1e-4;
  info.estimator_initialized = false;
  info.forward_samples_noise_by_temperature = true;
  info.forward_uses_linear_t_span = true;
  info.solve_euler_tracks_intermediate_solution = true;
  info.solve_euler_updates_dt_from_t_span = true;
  info.compute_loss_samples_random_timestep = true;
  info.compute_loss_samples_noise = true;
  info.compute_loss_uses_conditional_flow = true;
  info.compute_loss_uses_vector_field_target = true;
  info.compute_loss_passes_cond_to_estimator = false;
  info.compute_loss_uses_unmasked_mse = true;
  info.compute_loss_normalizes_by_mask_sum_and_channels = true;
  return info;
}

MatchaCFMInfo matcha_cfm_info(int64_t in_channels,
                              int64_t out_channels,
                              int64_t n_spks,
                              int64_t spk_emb_dim,
                              const std::vector<int64_t>& decoder_channels,
                              double dropout,
                              int64_t attention_head_dim,
                              int64_t n_blocks,
                              int64_t num_mid_blocks,
                              int64_t num_heads,
                              const std::string& act_fn,
                              const std::string& down_block_type,
                              const std::string& mid_block_type,
                              const std::string& up_block_type) {
  if (in_channels <= 0) {
    throw Error("Matcha CFM in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("Matcha CFM out_channels must be positive");
  }
  if (n_spks < 0) {
    throw Error("Matcha CFM n_spks must be non-negative");
  }
  if (spk_emb_dim <= 0) {
    throw Error("Matcha CFM spk_emb_dim must be positive");
  }

  MatchaCFMInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.n_spks = n_spks;
  info.spk_emb_dim = spk_emb_dim;
  info.effective_estimator_in_channels =
      n_spks > 1 ? checked_add_positive(in_channels, spk_emb_dim,
                                        "Matcha CFM estimator input is too large")
                 : in_channels;
  info.speaker_channels_added_when_n_spks_gt_one = true;
  info.base = matcha_base_cfm_info(in_channels, n_spks, spk_emb_dim);
  info.base.estimator_initialized = true;
  info.estimator_type = "Decoder";
  info.estimator = matcha_decoder_topology(info.effective_estimator_in_channels,
                                           out_channels,
                                           decoder_channels,
                                           dropout,
                                           attention_head_dim,
                                           n_blocks,
                                           num_mid_blocks,
                                           num_heads,
                                           act_fn,
                                           down_block_type,
                                           mid_block_type,
                                           up_block_type);
  return info;
}

BoolMatrix subsequent_mask(int64_t size) {
  if (size < 0) {
    throw Error("mask size must be non-negative");
  }

  BoolMatrix mask;
  mask.rows = size;
  mask.cols = size;
  mask.values.assign(static_cast<size_t>(size * size), 0);
  for (int64_t row = 0; row < size; ++row) {
    for (int64_t col = 0; col <= row; ++col) {
      mask.values[matrix_offset(size, size, row, col)] = 1;
    }
  }
  return mask;
}

BoolMatrix subsequent_chunk_mask(int64_t size,
                                 int64_t chunk_size,
                                 int64_t num_left_chunks) {
  (void)num_left_chunks;
  if (size < 0) {
    throw Error("mask size must be non-negative");
  }
  if (chunk_size <= 0) {
    throw Error("chunk_size must be positive");
  }

  BoolMatrix mask;
  mask.rows = size;
  mask.cols = size;
  mask.values.assign(static_cast<size_t>(size * size), 0);
  for (int64_t row = 0; row < size; ++row) {
    const int64_t block_value = ((row / chunk_size) + 1) * chunk_size;
    for (int64_t col = 0; col < size; ++col) {
      mask.values[matrix_offset(size, size, row, col)] = col < block_value ? 1 : 0;
    }
  }
  return mask;
}

BoolMatrix add_optional_chunk_mask(const BoolMatrix& masks,
                                   bool use_dynamic_chunk,
                                   bool use_dynamic_left_chunk,
                                   int64_t decoding_chunk_size,
                                   int64_t static_chunk_size,
                                   int64_t num_decoding_left_chunks,
                                   bool enable_full_context) {
  (void)use_dynamic_left_chunk;
  (void)enable_full_context;
  if (masks.rows <= 0 || masks.cols <= 0) {
    throw Error("masks must not be empty");
  }
  if (masks.values.size() != static_cast<size_t>(masks.rows * masks.cols)) {
    throw Error("masks shape does not match values");
  }
  if (masks.rows != 1 && masks.rows != masks.cols) {
    throw Error("masks must be 1 x length or length x length");
  }

  const int64_t max_len = masks.cols;
  BoolMatrix chunk_masks;
  if (use_dynamic_chunk) {
    if (decoding_chunk_size < 0) {
      chunk_masks = subsequent_chunk_mask(max_len, max_len, -1);
    } else if (decoding_chunk_size > 0) {
      chunk_masks =
          subsequent_chunk_mask(max_len, decoding_chunk_size, num_decoding_left_chunks);
    } else {
      throw Error("random dynamic chunk masking is not deterministic");
    }
  } else if (static_chunk_size > 0) {
    chunk_masks = subsequent_chunk_mask(max_len, static_chunk_size, num_decoding_left_chunks);
  } else {
    return masks;
  }

  BoolMatrix out;
  out.rows = max_len;
  out.cols = max_len;
  out.values.assign(static_cast<size_t>(max_len * max_len), 0);
  for (int64_t row = 0; row < max_len; ++row) {
    int64_t row_true_count = 0;
    for (int64_t col = 0; col < max_len; ++col) {
      const uint8_t base =
          masks.rows == 1 ? masks.values[static_cast<size_t>(col)]
                          : masks.values[matrix_offset(masks.rows, masks.cols, row, col)];
      const uint8_t value =
          (base != 0 && chunk_masks.at(row, col)) ? static_cast<uint8_t>(1)
                                                  : static_cast<uint8_t>(0);
      out.values[matrix_offset(out.rows, out.cols, row, col)] = value;
      row_true_count += value != 0 ? 1 : 0;
    }
    if (row_true_count == 0) {
      for (int64_t col = 0; col < max_len; ++col) {
        out.values[matrix_offset(out.rows, out.cols, row, col)] = 1;
      }
    }
  }
  return out;
}

BoolMatrix make_pad_mask(const std::vector<int64_t>& lengths, int64_t max_len) {
  if (lengths.empty()) {
    throw Error("lengths must not be empty");
  }
  if (max_len < 0) {
    throw Error("max_len must be non-negative");
  }

  int64_t inferred_max_len = 0;
  for (const int64_t length : lengths) {
    if (length < 0) {
      throw Error("lengths must be non-negative");
    }
    inferred_max_len = std::max(inferred_max_len, length);
  }
  if (max_len == 0) {
    max_len = inferred_max_len;
  }

  BoolMatrix mask;
  mask.rows = static_cast<int64_t>(lengths.size());
  mask.cols = max_len;
  mask.values.assign(static_cast<size_t>(mask.rows * mask.cols), 0);
  for (int64_t row = 0; row < mask.rows; ++row) {
    for (int64_t col = 0; col < mask.cols; ++col) {
      mask.values[matrix_offset(mask.rows, mask.cols, row, col)] =
          col >= lengths[static_cast<size_t>(row)] ? 1 : 0;
    }
  }
  return mask;
}

BoolMatrix sequence_mask(const std::vector<int64_t>& lengths, int64_t max_length) {
  if (lengths.empty()) {
    throw Error("lengths must not be empty");
  }
  if (max_length < 0) {
    throw Error("max_length must be non-negative");
  }

  int64_t inferred_max_length = 0;
  for (const int64_t length : lengths) {
    if (length < 0) {
      throw Error("lengths must be non-negative");
    }
    inferred_max_length = std::max(inferred_max_length, length);
  }
  if (max_length == 0) {
    max_length = inferred_max_length;
  }

  BoolMatrix mask;
  mask.rows = static_cast<int64_t>(lengths.size());
  mask.cols = max_length;
  mask.values.assign(static_cast<size_t>(mask.rows * mask.cols), 0);
  for (int64_t row = 0; row < mask.rows; ++row) {
    for (int64_t col = 0; col < mask.cols; ++col) {
      mask.values[matrix_offset(mask.rows, mask.cols, row, col)] =
          col < lengths[static_cast<size_t>(row)] ? 1 : 0;
    }
  }
  return mask;
}

FloatMatrix mask_to_bias(const BoolMatrix& mask) {
  if (mask.rows < 0 || mask.cols < 0 ||
      mask.values.size() != static_cast<size_t>(mask.rows * mask.cols)) {
    throw Error("mask_to_bias mask shape does not match values");
  }

  FloatMatrix bias;
  bias.rows = mask.rows;
  bias.cols = mask.cols;
  bias.values.reserve(mask.values.size());
  for (const uint8_t value : mask.values) {
    bias.values.push_back(value ? 0.0f : -1.0e10f);
  }
  return bias;
}

FloatMatrix attention_bias_proximal(int64_t length) {
  if (length < 0) {
    throw Error("attention bias length must be non-negative");
  }

  FloatMatrix bias;
  bias.rows = length;
  bias.cols = length;
  bias.values.assign(static_cast<size_t>(length * length), 0.0f);
  for (int64_t row = 0; row < length; ++row) {
    for (int64_t col = 0; col < length; ++col) {
      const double distance =
          std::abs(static_cast<double>(col) - static_cast<double>(row));
      bias.values[matrix_offset(length, length, row, col)] =
          static_cast<float>(-std::log1p(distance));
    }
  }
  return bias;
}

int64_t hifigan_get_padding(int64_t kernel_size, int64_t dilation) {
  if (kernel_size <= 0) {
    throw Error("kernel_size must be positive");
  }
  if (dilation <= 0) {
    throw Error("dilation must be positive");
  }
  return ((kernel_size * dilation) - dilation) / 2;
}

int64_t hifigan_upsample_padding(int64_t kernel_size, int64_t upsample_rate) {
  if (kernel_size <= 0) {
    throw Error("kernel_size must be positive");
  }
  if (upsample_rate <= 0) {
    throw Error("upsample_rate must be positive");
  }
  if (kernel_size < upsample_rate) {
    throw Error("kernel_size must be greater than or equal to upsample_rate");
  }
  return (kernel_size - upsample_rate) / 2;
}

int64_t hifigan_upsample_scale(const std::vector<int64_t>& upsample_rates,
                               int64_t hop_len) {
  if (upsample_rates.empty()) {
    throw Error("upsample_rates must not be empty");
  }
  if (hop_len <= 0) {
    throw Error("hop_len must be positive");
  }

  int64_t scale = hop_len;
  for (const int64_t rate : upsample_rates) {
    if (rate <= 0) {
      throw Error("upsample_rates must be positive");
    }
    scale = checked_mul_positive(scale, rate, "HiFi-GAN upsample scale is too large");
  }
  return scale;
}

std::vector<int64_t> hifigan_source_downsample_rates(
    const std::vector<int64_t>& upsample_rates) {
  if (upsample_rates.empty()) {
    throw Error("upsample_rates must not be empty");
  }

  std::vector<int64_t> downsample_rates;
  downsample_rates.reserve(upsample_rates.size());
  downsample_rates.push_back(1);
  for (size_t i = upsample_rates.size(); i > 1; --i) {
    const int64_t rate = upsample_rates[i - 1];
    if (rate <= 0) {
      throw Error("upsample_rates must be positive");
    }
    downsample_rates.push_back(rate);
  }
  if (upsample_rates.front() <= 0) {
    throw Error("upsample_rates must be positive");
  }

  std::vector<int64_t> cumulative;
  cumulative.reserve(downsample_rates.size());
  int64_t value = 1;
  for (const int64_t rate : downsample_rates) {
    value = checked_mul_positive(value, rate, "HiFi-GAN source downsample rates are too large");
    cumulative.push_back(value);
  }
  std::reverse(cumulative.begin(), cumulative.end());
  return cumulative;
}

HifiganSourceDownsampleConv hifigan_source_downsample_conv(int64_t rate) {
  if (rate <= 0) {
    throw Error("rate must be positive");
  }
  if (rate == 1) {
    return {};
  }
  return {checked_mul_positive(rate, 2, "HiFi-GAN source downsample kernel is too large"),
          rate,
      rate / 2};
}

HifiganConv1dInfo hifigan_conv1d_info(int64_t in_channels,
                                      int64_t out_channels,
                                      int64_t kernel_size,
                                      int64_t stride,
                                      int64_t padding,
                                      int64_t dilation,
                                      bool transposed,
                                      bool weight_norm,
                                      bool bias) {
  if (in_channels <= 0) {
    throw Error("HiFi-GAN Conv1d in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("HiFi-GAN Conv1d out_channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("HiFi-GAN Conv1d kernel_size must be positive");
  }
  if (stride <= 0) {
    throw Error("HiFi-GAN Conv1d stride must be positive");
  }
  if (padding < 0) {
    throw Error("HiFi-GAN Conv1d padding must be non-negative");
  }
  if (dilation <= 0) {
    throw Error("HiFi-GAN Conv1d dilation must be positive");
  }

  HifiganConv1dInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.stride = stride;
  info.padding = padding;
  info.dilation = dilation;
  info.transposed = transposed;
  info.bias = bias;
  info.weight_norm = weight_norm;
  info.weight_init_mean = 0.0;
  info.weight_init_std = 0.01;
  return info;
}

HifiganSnakeInfo hifigan_snake_info(int64_t in_features,
                                    double alpha,
                                    bool alpha_trainable,
                                    bool alpha_logscale) {
  if (in_features <= 0) {
    throw Error("HiFi-GAN Snake in_features must be positive");
  }
  if (alpha <= 0.0) {
    throw Error("HiFi-GAN Snake alpha must be positive");
  }

  HifiganSnakeInfo info;
  info.in_features = in_features;
  info.alpha = alpha;
  info.alpha_trainable = alpha_trainable;
  info.alpha_logscale = alpha_logscale;
  info.no_div_by_zero = 1e-9;
  info.parameter_shape = {in_features};
  info.stored_alpha_initial_value = alpha_logscale ? 0.0 : alpha;
  info.runtime_alpha_initial_value = alpha;
  return info;
}

HifiganResBlockInfo hifigan_resblock_info(int64_t channels,
                                          int64_t kernel_size,
                                          const std::vector<int64_t>& dilations) {
  if (channels <= 0) {
    throw Error("HiFi-GAN ResBlock channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("HiFi-GAN ResBlock kernel_size must be positive");
  }
  if (dilations.empty()) {
    throw Error("HiFi-GAN ResBlock dilations must not be empty");
  }

  HifiganResBlockInfo info;
  info.channels = channels;
  info.kernel_size = kernel_size;
  info.dilations = dilations;
  for (const int64_t dilation : dilations) {
    if (dilation <= 0) {
      throw Error("HiFi-GAN ResBlock dilations must be positive");
    }
    info.convs1.push_back(hifigan_conv1d_info(channels,
                                              channels,
                                              kernel_size,
                                              1,
                                              hifigan_get_padding(kernel_size, dilation),
                                              dilation,
                                              false,
                                              true));
    info.convs2.push_back(hifigan_conv1d_info(channels,
                                              channels,
                                              kernel_size,
                                              1,
                                              hifigan_get_padding(kernel_size, 1),
                                              1,
                                              false,
                                              true));
    info.activations1.push_back(hifigan_snake_info(channels, 1.0, true, false));
    info.activations2.push_back(hifigan_snake_info(channels, 1.0, true, false));
  }
  return info;
}

FloatTensorData hifigan_snake_forward(const HifiganSnakeInfo& info,
                                      const FloatTensorData& input,
                                      const HifiganSnakeWeights& weights) {
  if (info.in_features <= 0) {
    throw Error("HiFi-GAN Snake in_features must be positive");
  }
  if (input.shape.size() != 3) {
    throw Error("HiFi-GAN Snake input rank must be 3");
  }
  const int64_t total =
      checked_shape_count(input.shape, "HiFi-GAN Snake input shape is too large");
  if (input.values.size() != static_cast<size_t>(total)) {
    throw Error("HiFi-GAN Snake input shape does not match values");
  }
  if (input.shape.at(1) != info.in_features) {
    throw Error("HiFi-GAN Snake input channel count does not match layer");
  }
  if (weights.alpha.size() != static_cast<size_t>(info.in_features)) {
    throw Error("HiFi-GAN Snake alpha size does not match layer");
  }

  const int64_t batch = input.shape.at(0);
  const int64_t channels = input.shape.at(1);
  const int64_t time = input.shape.at(2);
  FloatTensorData output;
  output.shape = input.shape;
  output.values.resize(input.values.size());
  const float* input_values = input.values.data();
  const float* alpha_values = weights.alpha.data();
  float* output_values = output.values.data();
  const size_t planes = static_cast<size_t>(batch * channels);
  parallel_for_chunks(planes, 4, [&](size_t begin, size_t end) {
    for (size_t plane = begin; plane < end; ++plane) {
      const int64_t b =
          static_cast<int64_t>(plane / static_cast<size_t>(channels));
      const int64_t c =
          static_cast<int64_t>(plane % static_cast<size_t>(channels));
      double alpha = static_cast<double>(alpha_values[static_cast<size_t>(c)]);
      if (info.alpha_logscale) {
        alpha = std::exp(alpha);
      }
      for (int64_t t = 0; t < time; ++t) {
        const size_t offset =
            static_cast<size_t>((b * channels + c) * time + t);
        output_values[offset] =
            static_cast<float>(snake(input_values[offset], alpha, info.no_div_by_zero));
      }
    }
  });
  return output;
}

FloatTensorData hifigan_resblock_forward(const HifiganResBlockInfo& info,
                                         const FloatTensorData& input,
                                         const HifiganResBlockWeights& weights) {
  if (info.channels <= 0 || info.kernel_size <= 0) {
    throw Error("HiFi-GAN ResBlock dimensions must be positive");
  }
  const size_t layer_count = info.dilations.size();
  if (layer_count == 0) {
    throw Error("HiFi-GAN ResBlock dilations must not be empty");
  }
  if (info.convs1.size() != layer_count ||
      info.convs2.size() != layer_count ||
      info.activations1.size() != layer_count ||
      info.activations2.size() != layer_count) {
    throw Error("HiFi-GAN ResBlock metadata layer counts must match");
  }
  if (weights.convs1.size() != layer_count ||
      weights.convs2.size() != layer_count ||
      weights.activations1.size() != layer_count ||
      weights.activations2.size() != layer_count) {
    throw Error("HiFi-GAN ResBlock weight layer counts must match metadata");
  }

  FloatTensorData hidden = input;
  for (size_t layer = 0; layer < layer_count; ++layer) {
    FloatTensorData branch =
        hifigan_snake_forward(info.activations1.at(layer),
                              hidden,
                              weights.activations1.at(layer));
    branch = hifigan_conv1d_forward_internal(info.convs1.at(layer),
                                             branch,
                                             weights.convs1.at(layer),
                                             "HiFi-GAN ResBlock convs1");
    branch = hifigan_snake_forward(info.activations2.at(layer),
                                   branch,
                                   weights.activations2.at(layer));
    branch = hifigan_conv1d_forward_internal(info.convs2.at(layer),
                                             branch,
                                             weights.convs2.at(layer),
                                             "HiFi-GAN ResBlock convs2");
    hidden = hifigan_add_rank3_tensors(hidden, branch, "HiFi-GAN ResBlock");
  }
  return hidden;
}

HifiganConv1dWeights hifigan_conv1d_weights_from_state_dict(
    const HifiganConv1dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0) {
    throw Error("HiFi-GAN Conv1d state_dict dimensions must be positive");
  }
  const std::vector<int64_t> weight_shape =
      info.transposed
          ? std::vector<int64_t>{info.in_channels, info.out_channels, info.kernel_size}
          : std::vector<int64_t>{info.out_channels, info.in_channels, info.kernel_size};
  HifiganConv1dWeights weights;
  const std::string weight_name = prefix + "weight";
  if (const FloatTensorData* weight = find_named_tensor(tensors, weight_name)) {
    if (weight->shape != weight_shape) {
      throw Error("HiFi-GAN Conv1d state_dict tensor shape mismatch: " + weight_name);
    }
    const int64_t count =
        checked_shape_count(weight_shape, "HiFi-GAN Conv1d state_dict weight is too large");
    if (weight->values.size() != static_cast<size_t>(count)) {
      throw Error("HiFi-GAN Conv1d state_dict tensor shape does not match values: " +
                  weight_name);
    }
    weights.weight = weight->values;
  } else if (info.weight_norm) {
    const int64_t leading = weight_shape.at(0);
    const int64_t block = checked_mul_positive(weight_shape.at(1),
                                               weight_shape.at(2),
                                               "HiFi-GAN Conv1d state_dict weight is too large");
    const std::string g_name = prefix + "parametrizations.weight.original0";
    const std::string v_name = prefix + "parametrizations.weight.original1";
    const std::vector<float> g =
        require_named_tensor_values(tensors,
                                    g_name,
                                    {leading, 1, 1},
                                    "HiFi-GAN Conv1d");
    const std::vector<float> v =
        require_named_tensor_values(tensors,
                                    v_name,
                                    weight_shape,
                                    "HiFi-GAN Conv1d");
    weights.weight.assign(v.size(), 0.0f);
    for (int64_t i = 0; i < leading; ++i) {
      double norm = 0.0;
      for (int64_t j = 0; j < block; ++j) {
        const double value = static_cast<double>(
            v.at(static_cast<size_t>(i * block + j)));
        norm += value * value;
      }
      norm = std::sqrt(norm);
      if (norm <= 0.0) {
        throw Error("HiFi-GAN Conv1d weight_norm vector norm must be positive: " +
                    v_name);
      }
      const double scale = static_cast<double>(g.at(static_cast<size_t>(i))) / norm;
      for (int64_t j = 0; j < block; ++j) {
        const size_t offset = static_cast<size_t>(i * block + j);
        weights.weight.at(offset) =
            static_cast<float>(static_cast<double>(v.at(offset)) * scale);
      }
    }
  } else {
    throw Error("state_dict missing tensor: " + weight_name);
  }

  if (info.bias) {
    weights.bias = require_named_tensor_values(tensors,
                                               prefix + "bias",
                                               {info.out_channels},
                                               "HiFi-GAN Conv1d");
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error("HiFi-GAN Conv1d bias tensor present for bias-free layer: " + prefix + "bias");
  }
  return weights;
}

HifiganSnakeWeights hifigan_snake_weights_from_state_dict(
    const HifiganSnakeInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  HifiganSnakeWeights weights;
  weights.alpha = require_named_tensor_values(tensors,
                                              prefix + "alpha",
                                              {info.in_features},
                                              "HiFi-GAN Snake");
  return weights;
}

HifiganResBlockWeights hifigan_resblock_weights_from_state_dict(
    const HifiganResBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  const size_t layer_count = info.dilations.size();
  if (info.convs1.size() != layer_count ||
      info.convs2.size() != layer_count ||
      info.activations1.size() != layer_count ||
      info.activations2.size() != layer_count) {
    throw Error("HiFi-GAN ResBlock state_dict metadata layer counts must match");
  }
  HifiganResBlockWeights weights;
  weights.convs1.reserve(layer_count);
  weights.convs2.reserve(layer_count);
  weights.activations1.reserve(layer_count);
  weights.activations2.reserve(layer_count);
  for (size_t i = 0; i < layer_count; ++i) {
    const std::string index = std::to_string(i);
    weights.convs1.push_back(hifigan_conv1d_weights_from_state_dict(
        info.convs1.at(i), tensors, prefix + "convs1." + index + "."));
    weights.convs2.push_back(hifigan_conv1d_weights_from_state_dict(
        info.convs2.at(i), tensors, prefix + "convs2." + index + "."));
    weights.activations1.push_back(hifigan_snake_weights_from_state_dict(
        info.activations1.at(i), tensors, prefix + "activations1." + index + "."));
    weights.activations2.push_back(hifigan_snake_weights_from_state_dict(
        info.activations2.at(i), tensors, prefix + "activations2." + index + "."));
  }
  return weights;
}

HifiganSineGenInfo hifigan_sinegen_info(int64_t sampling_rate,
                                        int64_t harmonic_num,
                                        double sine_amp,
                                        double noise_std,
                                        double voiced_threshold) {
  if (sampling_rate <= 0) {
    throw Error("HiFi-GAN SineGen sampling_rate must be positive");
  }
  if (harmonic_num < 0) {
    throw Error("HiFi-GAN SineGen harmonic_num must be non-negative");
  }
  if (sine_amp <= 0.0) {
    throw Error("HiFi-GAN SineGen sine_amp must be positive");
  }
  if (noise_std < 0.0) {
    throw Error("HiFi-GAN SineGen noise_std must be non-negative");
  }

  HifiganSineGenInfo info;
  info.sampling_rate = sampling_rate;
  info.harmonic_num = harmonic_num;
  info.sine_amp = sine_amp;
  info.noise_std = noise_std;
  info.voiced_threshold = voiced_threshold;
  return info;
}

HifiganSineGenForwardResult hifigan_sinegen_forward(
    const HifiganSineGenInfo& info,
    const FloatTensorData& f0,
    const FloatTensorData& standard_noise,
    const std::vector<float>& phases) {
  if (info.sampling_rate <= 0) {
    throw Error("HiFi-GAN SineGen sampling_rate must be positive");
  }
  if (info.harmonic_num < 0) {
    throw Error("HiFi-GAN SineGen harmonic_num must be non-negative");
  }
  if (info.sine_amp < 0.0) {
    throw Error("HiFi-GAN SineGen sine_amp must be non-negative");
  }
  if (info.noise_std < 0.0) {
    throw Error("HiFi-GAN SineGen noise_std must be non-negative");
  }
  if (f0.shape.size() != 3) {
    throw Error("HiFi-GAN SineGen f0 rank must be 3");
  }
  const int64_t f0_count =
      checked_shape_count(f0.shape, "HiFi-GAN SineGen f0 shape is too large");
  if (f0.values.size() != static_cast<size_t>(f0_count)) {
    throw Error("HiFi-GAN SineGen f0 shape does not match values");
  }
  if (f0.shape.at(1) != 1) {
    throw Error("HiFi-GAN SineGen f0 channel count must be 1");
  }

  const int64_t batch = f0.shape.at(0);
  const int64_t time = f0.shape.at(2);
  const int64_t harmonics = info.harmonic_num + 1;
  const std::vector<int64_t> sine_shape = {batch, harmonics, time};
  const int64_t sine_count =
      checked_shape_count(sine_shape, "HiFi-GAN SineGen output shape is too large");
  const bool has_noise =
      !standard_noise.shape.empty() || !standard_noise.values.empty();
  if (has_noise) {
    if (standard_noise.shape != sine_shape) {
      throw Error("HiFi-GAN SineGen standard noise shape must be [B, H, T]");
    }
    if (standard_noise.values.size() != static_cast<size_t>(sine_count)) {
      throw Error("HiFi-GAN SineGen standard noise shape does not match values");
    }
  }
  if (!phases.empty() &&
      phases.size() != static_cast<size_t>(batch * harmonics)) {
    throw Error("HiFi-GAN SineGen phases size must be empty or [B, H]");
  }

  HifiganSineGenForwardResult result;
  result.sine_waves.shape = sine_shape;
  result.sine_waves.values.assign(static_cast<size_t>(sine_count), 0.0f);
  result.noise.shape = sine_shape;
  result.noise.values.assign(static_cast<size_t>(sine_count), 0.0f);
  result.uv.shape = {batch, 1, time};
  result.uv.values.assign(static_cast<size_t>(batch * time), 0.0f);

  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      const float value = f0.values.at(static_cast<size_t>(b * time + t));
      result.uv.values.at(static_cast<size_t>(b * time + t)) =
          static_cast<double>(value) > info.voiced_threshold ? 1.0f : 0.0f;
    }
  }

  constexpr double pi = 3.14159265358979323846264338327950288;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < harmonics; ++h) {
      const double phase =
          h == 0 || phases.empty()
              ? 0.0
              : static_cast<double>(
                    phases.at(static_cast<size_t>(b * harmonics + h)));
      double cumulative = 0.0;
      for (int64_t t = 0; t < time; ++t) {
        const size_t f0_offset = static_cast<size_t>(b * time + t);
        const double f0_value =
            static_cast<double>(f0.values.at(f0_offset));
        cumulative += f0_value * static_cast<double>(h + 1) /
                      static_cast<double>(info.sampling_rate);
        const double theta = 2.0 * pi * std::fmod(cumulative, 1.0);
        const double uv =
            static_cast<double>(result.uv.values.at(f0_offset));
        const double noise_amp =
            uv * info.noise_std + (1.0 - uv) * info.sine_amp / 3.0;
        const size_t sine_offset =
            static_cast<size_t>((b * harmonics + h) * time + t);
        const double standard =
            has_noise ? static_cast<double>(standard_noise.values.at(sine_offset)) : 0.0;
        const double noise = noise_amp * standard;
        result.noise.values.at(sine_offset) = static_cast<float>(noise);
        const double pure =
            info.sine_amp * std::sin(theta + phase);
        result.sine_waves.values.at(sine_offset) =
            static_cast<float>(pure * uv + noise);
      }
    }
  }

  return result;
}

HifiganSourceModuleInfo hifigan_source_module_info(int64_t sampling_rate,
                                                  int64_t upsample_scale,
                                                  int64_t harmonic_num,
                                                  double sine_amp,
                                                  double add_noise_std,
                                                  double voiced_threshold) {
  if (upsample_scale <= 0) {
    throw Error("HiFi-GAN SourceModule upsample_scale must be positive");
  }

  HifiganSourceModuleInfo info;
  info.sampling_rate = sampling_rate;
  info.upsample_scale = upsample_scale;
  info.harmonic_num = harmonic_num;
  info.sine_amp = sine_amp;
  info.noise_std = add_noise_std;
  info.voiced_threshold = voiced_threshold;
  info.sine_gen = hifigan_sinegen_info(sampling_rate,
                                       harmonic_num,
                                       sine_amp,
                                       add_noise_std,
                                       voiced_threshold);
  info.linear_in_features = harmonic_num + 1;
  info.linear_out_features = 1;
  info.uses_tanh = true;
  return info;
}

HifiganSourceModuleForwardResult hifigan_source_module_forward(
    const HifiganSourceModuleInfo& info,
    const FloatTensorData& f0,
    const HifiganSourceModuleWeights& weights,
    const FloatTensorData& sine_standard_noise,
    const FloatTensorData& source_standard_noise,
    const std::vector<float>& phases) {
  if (info.sampling_rate <= 0) {
    throw Error("HiFi-GAN SourceModule sampling_rate must be positive");
  }
  if (info.upsample_scale <= 0) {
    throw Error("HiFi-GAN SourceModule upsample_scale must be positive");
  }
  if (info.linear_in_features <= 0 || info.linear_out_features <= 0) {
    throw Error("HiFi-GAN SourceModule linear dimensions must be positive");
  }
  if (info.sine_amp < 0.0) {
    throw Error("HiFi-GAN SourceModule sine_amp must be non-negative");
  }
  if (f0.shape.size() != 3) {
    throw Error("HiFi-GAN SourceModule f0 rank must be 3");
  }
  const int64_t f0_count =
      checked_shape_count(f0.shape, "HiFi-GAN SourceModule f0 shape is too large");
  if (f0.values.size() != static_cast<size_t>(f0_count)) {
    throw Error("HiFi-GAN SourceModule f0 shape does not match values");
  }
  if (f0.shape.at(2) != 1) {
    throw Error("HiFi-GAN SourceModule f0 feature count must be 1");
  }

  const int64_t batch = f0.shape.at(0);
  const int64_t time = f0.shape.at(1);
  const std::vector<int64_t> source_noise_shape = {batch, time, 1};
  const bool has_source_noise =
      !source_standard_noise.shape.empty() || !source_standard_noise.values.empty();
  if (has_source_noise) {
    if (source_standard_noise.shape != source_noise_shape) {
      throw Error("HiFi-GAN SourceModule standard noise shape must be [B, T, 1]");
    }
    const int64_t source_noise_count =
        checked_shape_count(source_noise_shape,
                            "HiFi-GAN SourceModule standard noise shape is too large");
    if (source_standard_noise.values.size() != static_cast<size_t>(source_noise_count)) {
      throw Error("HiFi-GAN SourceModule standard noise shape does not match values");
    }
  }

  const FloatTensorData f0_channels_time =
      matcha_time_channels_to_channels_time(f0, 1, "HiFi-GAN SourceModule");
  HifiganSineGenForwardResult sine_gen =
      hifigan_sinegen_forward(info.sine_gen,
                              f0_channels_time,
                              sine_standard_noise,
                              phases);
  FloatTensorData sine_time_channels =
      matcha_channels_time_to_time_channels(sine_gen.sine_waves,
                                            info.linear_in_features,
                                            "HiFi-GAN SourceModule");
  FloatTensorData sine_source =
      matcha_linear_last_dim(sine_time_channels,
                             info.linear_in_features,
                             info.linear_out_features,
                             weights.linear_weight,
                             weights.linear_bias,
                             "HiFi-GAN SourceModule");
  if (info.uses_tanh) {
    for (float& value : sine_source.values) {
      value = static_cast<float>(std::tanh(static_cast<double>(value)));
    }
  }

  FloatTensorData uv =
      matcha_channels_time_to_time_channels(sine_gen.uv, 1, "HiFi-GAN SourceModule");
  FloatTensorData noise_source;
  noise_source.shape = source_noise_shape;
  noise_source.values.assign(static_cast<size_t>(batch * time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      const size_t offset = static_cast<size_t>((b * time + t));
      const double standard =
          has_source_noise
              ? static_cast<double>(source_standard_noise.values.at(offset))
              : 0.0;
      noise_source.values.at(offset) =
          static_cast<float>(standard * info.sine_amp / 3.0);
    }
  }

  HifiganSourceModuleForwardResult result;
  result.sine_source = std::move(sine_source);
  result.noise_source = std::move(noise_source);
  result.uv = std::move(uv);
  result.sine_gen = std::move(sine_gen);
  return result;
}

HifiganSourceModuleWeights hifigan_source_module_weights_from_state_dict(
    const HifiganSourceModuleInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  HifiganSourceModuleWeights weights;
  weights.linear_weight =
      require_named_tensor_values(tensors,
                                  prefix + "l_linear.weight",
                                  {info.linear_out_features, info.linear_in_features},
                                  "HiFi-GAN SourceModule");
  weights.linear_bias =
      require_named_tensor_values(tensors,
                                  prefix + "l_linear.bias",
                                  {info.linear_out_features},
                                  "HiFi-GAN SourceModule");
  return weights;
}

HifiganGeneratorInfo hifigan_generator_info(
    int64_t in_channels,
    int64_t base_channels,
    int64_t nb_harmonics,
    int64_t sampling_rate,
    double nsf_alpha,
    double nsf_sigma,
    double nsf_voiced_threshold,
    const std::vector<int64_t>& upsample_rates,
    const std::vector<int64_t>& upsample_kernel_sizes,
    int64_t istft_n_fft,
    int64_t istft_hop_len,
    const std::vector<int64_t>& resblock_kernel_sizes,
    const std::vector<std::vector<int64_t>>& resblock_dilation_sizes,
    const std::vector<int64_t>& source_resblock_kernel_sizes,
    const std::vector<std::vector<int64_t>>& source_resblock_dilation_sizes,
    double lrelu_slope,
    double audio_limit,
    bool has_f0_predictor) {
  if (in_channels <= 0) {
    throw Error("HiFTGenerator in_channels must be positive");
  }
  if (base_channels <= 0) {
    throw Error("HiFTGenerator base_channels must be positive");
  }
  if (nb_harmonics < 0) {
    throw Error("HiFTGenerator nb_harmonics must be non-negative");
  }
  if (sampling_rate <= 0) {
    throw Error("HiFTGenerator sampling_rate must be positive");
  }
  if (upsample_rates.empty()) {
    throw Error("HiFTGenerator upsample_rates must not be empty");
  }
  if (upsample_rates.size() != upsample_kernel_sizes.size()) {
    throw Error("HiFTGenerator upsample rates and kernels must have the same size");
  }
  if (resblock_kernel_sizes.empty()) {
    throw Error("HiFTGenerator resblock kernels must not be empty");
  }
  if (resblock_kernel_sizes.size() != resblock_dilation_sizes.size()) {
    throw Error("HiFTGenerator resblock kernels and dilations must have the same size");
  }
  if (source_resblock_kernel_sizes.size() != source_resblock_dilation_sizes.size()) {
    throw Error("HiFTGenerator source resblock kernels and dilations must have the same size");
  }
  if (source_resblock_kernel_sizes.size() != upsample_rates.size()) {
    throw Error("HiFTGenerator source resblock count must match upsample count");
  }
  if (istft_n_fft <= 0 || istft_n_fft % 2 != 0) {
    throw Error("HiFTGenerator istft_n_fft must be positive and even");
  }
  if (istft_hop_len <= 0) {
    throw Error("HiFTGenerator istft_hop_len must be positive");
  }
  if (nsf_alpha <= 0.0) {
    throw Error("HiFTGenerator nsf_alpha must be positive");
  }
  if (nsf_sigma < 0.0) {
    throw Error("HiFTGenerator nsf_sigma must be non-negative");
  }
  if (lrelu_slope < 0.0) {
    throw Error("HiFTGenerator lrelu_slope must be non-negative");
  }
  if (audio_limit <= 0.0) {
    throw Error("HiFTGenerator audio_limit must be positive");
  }

  HifiganGeneratorInfo info;
  info.in_channels = in_channels;
  info.base_channels = base_channels;
  info.out_channels = 1;
  info.nb_harmonics = nb_harmonics;
  info.sampling_rate = sampling_rate;
  info.nsf_alpha = nsf_alpha;
  info.nsf_sigma = nsf_sigma;
  info.nsf_voiced_threshold = nsf_voiced_threshold;
  info.upsample_rates = upsample_rates;
  info.upsample_kernel_sizes = upsample_kernel_sizes;
  info.istft_n_fft = istft_n_fft;
  info.istft_hop_len = istft_hop_len;
  info.resblock_kernel_sizes = resblock_kernel_sizes;
  info.resblock_dilation_sizes = resblock_dilation_sizes;
  info.source_resblock_kernel_sizes = source_resblock_kernel_sizes;
  info.source_resblock_dilation_sizes = source_resblock_dilation_sizes;
  info.lrelu_slope = lrelu_slope;
  info.audio_limit = audio_limit;
  info.num_kernels = static_cast<int64_t>(resblock_kernel_sizes.size());
  info.num_upsamples = static_cast<int64_t>(upsample_rates.size());
  info.f0_upsample_scale = hifigan_upsample_scale(upsample_rates, istft_hop_len);
  info.source_module = hifigan_source_module_info(sampling_rate,
                                                  info.f0_upsample_scale,
                                                  nb_harmonics,
                                                  nsf_alpha,
                                                  nsf_sigma,
                                                  nsf_voiced_threshold);
  info.conv_pre = hifigan_conv1d_info(in_channels, base_channels, 7, 1, 3, 1, false, true);

  int64_t divisor = 1;
  for (size_t i = 0; i < upsample_rates.size(); ++i) {
    const int64_t rate = upsample_rates[i];
    const int64_t kernel = upsample_kernel_sizes[i];
    if (rate <= 0 || kernel <= 0) {
      throw Error("HiFTGenerator upsample rates and kernels must be positive");
    }
    if (kernel < rate) {
      throw Error("HiFTGenerator upsample kernel must be at least the rate");
    }
    const int64_t in_ch = base_channels / divisor;
    divisor = checked_mul_positive(divisor, 2, "HiFTGenerator channel divisor is too large");
    if (base_channels % divisor != 0) {
      throw Error("HiFTGenerator base_channels must be divisible by each upsample stage");
    }
    const int64_t out_ch = base_channels / divisor;
    info.ups.push_back(hifigan_conv1d_info(in_ch,
                                           out_ch,
                                           kernel,
                                           rate,
                                           (kernel - rate) / 2,
                                           1,
                                           true,
                                           true));
  }

  std::vector<int64_t> downsample_rates;
  downsample_rates.push_back(1);
  for (size_t i = upsample_rates.size(); i > 1; --i) {
    downsample_rates.push_back(upsample_rates[i - 1]);
  }
  std::vector<int64_t> downsample_cum_rates;
  downsample_cum_rates.reserve(downsample_rates.size());
  int64_t cumulative = 1;
  for (const int64_t rate : downsample_rates) {
    if (rate <= 0) {
      throw Error("HiFTGenerator upsample rates must be positive");
    }
    cumulative = checked_mul_positive(cumulative, rate,
                                      "HiFTGenerator source downsample rate is too large");
    downsample_cum_rates.push_back(cumulative);
  }

  for (size_t i = 0; i < upsample_rates.size(); ++i) {
    const int64_t u = downsample_cum_rates[downsample_cum_rates.size() - 1 - i];
    const int64_t source_channels = base_channels / (int64_t{1} << (i + 1));
    if (u == 1) {
      info.source_downs.push_back(hifigan_conv1d_info(istft_n_fft + 2,
                                                      source_channels,
                                                      1,
                                                      1,
                                                      0));
    } else {
      info.source_downs.push_back(hifigan_conv1d_info(istft_n_fft + 2,
                                                      source_channels,
                                                      checked_mul_positive(u, 2,
                                                                          "HiFTGenerator source downsample kernel is too large"),
                                                      u,
                                                      u / 2));
    }
    info.source_resblocks.push_back(hifigan_resblock_info(
        source_channels,
        source_resblock_kernel_sizes[i],
        source_resblock_dilation_sizes[i]));
  }

  for (size_t i = 0; i < upsample_rates.size(); ++i) {
    const int64_t ch = base_channels / (int64_t{1} << (i + 1));
    for (size_t j = 0; j < resblock_kernel_sizes.size(); ++j) {
      info.resblocks.push_back(hifigan_resblock_info(ch,
                                                     resblock_kernel_sizes[j],
                                                     resblock_dilation_sizes[j]));
    }
  }

  const int64_t post_channels = base_channels / (int64_t{1} << upsample_rates.size());
  info.conv_post = hifigan_conv1d_info(post_channels,
                                       istft_n_fft + 2,
                                       7,
                                       1,
                                       3,
                                       1,
                                       false,
                                       true);
  info.reflection_pad_left = 1;
  info.reflection_pad_right = 0;
  info.stft_window_size = istft_n_fft;
  info.has_f0_predictor = has_f0_predictor;
  return info;
}

HifiganGeneratorDecodeResult hifigan_generator_decode_forward(
    const HifiganGeneratorInfo& info,
    const FloatTensorData& mel,
    const FloatTensorData& source,
    const HifiganGeneratorWeights& weights,
    int64_t output_length) {
  if (info.in_channels <= 0 || info.base_channels <= 0 ||
      info.num_upsamples <= 0 || info.num_kernels <= 0) {
    throw Error("HiFTGenerator decode dimensions must be positive");
  }
  if (output_length < 0) {
    throw Error("HiFTGenerator decode output_length must be non-negative");
  }
  if (mel.shape.size() != 3) {
    throw Error("HiFTGenerator decode mel rank must be 3");
  }
  const int64_t mel_count =
      checked_shape_count(mel.shape, "HiFTGenerator decode mel shape is too large");
  if (mel.values.size() != static_cast<size_t>(mel_count)) {
    throw Error("HiFTGenerator decode mel shape does not match values");
  }
  if (mel.shape.at(1) != info.in_channels) {
    throw Error("HiFTGenerator decode mel channel count does not match layer");
  }
  if (source.shape.size() != 3 || source.shape.at(1) != 1) {
    throw Error("HiFTGenerator decode source rank must be [B, 1, T]");
  }
  const int64_t source_count =
      checked_shape_count(source.shape, "HiFTGenerator decode source shape is too large");
  if (source.values.size() != static_cast<size_t>(source_count)) {
    throw Error("HiFTGenerator decode source shape does not match values");
  }
  if (source.shape.at(0) != mel.shape.at(0)) {
    throw Error("HiFTGenerator decode source batch must match mel batch");
  }
  if (info.ups.size() != static_cast<size_t>(info.num_upsamples) ||
      info.source_downs.size() != static_cast<size_t>(info.num_upsamples) ||
      info.source_resblocks.size() != static_cast<size_t>(info.num_upsamples)) {
    throw Error("HiFTGenerator decode topology upsample/source counts must match");
  }
  const size_t expected_resblocks =
      static_cast<size_t>(info.num_upsamples * info.num_kernels);
  if (info.resblocks.size() != expected_resblocks) {
    throw Error("HiFTGenerator decode resblock count must match topology");
  }
  if (weights.ups.size() != info.ups.size() ||
      weights.source_downs.size() != info.source_downs.size() ||
      weights.source_resblocks.size() != info.source_resblocks.size() ||
      weights.resblocks.size() != info.resblocks.size()) {
    throw Error("HiFTGenerator decode weight counts must match topology");
  }

  HifiganStftForwardResult source_stft =
      hifigan_stft_forward(source, info.istft_n_fft, info.istft_hop_len);
  FloatTensorData hidden =
      hifigan_conv1d_forward_internal(info.conv_pre,
                                      mel,
                                      weights.conv_pre,
                                      "HiFTGenerator conv_pre");
  for (size_t i = 0; i < info.ups.size(); ++i) {
    for (float& value : hidden.values) {
      if (value < 0.0f) {
        value = static_cast<float>(static_cast<double>(value) * info.lrelu_slope);
      }
    }
    hidden = hifigan_conv1d_forward_internal(info.ups.at(i),
                                             hidden,
                                             weights.ups.at(i),
                                             "HiFTGenerator upsample");
    if (i == info.ups.size() - 1 &&
        (info.reflection_pad_left > 0 || info.reflection_pad_right > 0)) {
      hidden = hifigan_reflection_pad1d(hidden,
                                        info.reflection_pad_left,
                                        info.reflection_pad_right,
                                        "HiFTGenerator");
    }

    FloatTensorData source_branch =
        hifigan_conv1d_forward_internal(info.source_downs.at(i),
                                        source_stft.features,
                                        weights.source_downs.at(i),
                                        "HiFTGenerator source_down");
    source_branch = hifigan_resblock_forward(info.source_resblocks.at(i),
                                             source_branch,
                                             weights.source_resblocks.at(i));
    hidden = hifigan_add_rank3_tensors(hidden, source_branch, "HiFTGenerator source fusion");

    FloatTensorData sum;
    for (int64_t kernel = 0; kernel < info.num_kernels; ++kernel) {
      const size_t resblock_index =
          i * static_cast<size_t>(info.num_kernels) + static_cast<size_t>(kernel);
      FloatTensorData branch =
          hifigan_resblock_forward(info.resblocks.at(resblock_index),
                                   hidden,
                                   weights.resblocks.at(resblock_index));
      if (kernel == 0) {
        sum = std::move(branch);
      } else {
        sum = hifigan_add_rank3_tensors(sum, branch, "HiFTGenerator resblock sum");
      }
    }
    for (float& value : sum.values) {
      value = static_cast<float>(static_cast<double>(value) /
                                 static_cast<double>(info.num_kernels));
    }
    hidden = std::move(sum);
  }

  for (float& value : hidden.values) {
    if (value < 0.0f) {
      value = static_cast<float>(static_cast<double>(value) * info.lrelu_slope);
    }
  }
  FloatTensorData features =
      hifigan_conv1d_forward_internal(info.conv_post,
                                      hidden,
                                      weights.conv_post,
                                      "HiFTGenerator conv_post");
  FloatTensorData audio =
      hifigan_istft_features_forward(features,
                                     info.istft_n_fft,
                                     info.istft_hop_len,
                                     info.audio_limit,
                                     output_length);

  HifiganGeneratorDecodeResult result;
  result.audio = std::move(audio);
  result.source_stft = std::move(source_stft);
  result.features = std::move(features);
  return result;
}

HifiganGeneratorWeights hifigan_generator_decode_weights_from_state_dict(
    const HifiganGeneratorInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  HifiganGeneratorWeights weights;
  weights.conv_pre =
      hifigan_conv1d_weights_from_state_dict(info.conv_pre,
                                             tensors,
                                             prefix + "conv_pre.");
  weights.ups.reserve(info.ups.size());
  for (size_t i = 0; i < info.ups.size(); ++i) {
    weights.ups.push_back(hifigan_conv1d_weights_from_state_dict(
        info.ups.at(i), tensors, prefix + "ups." + std::to_string(i) + "."));
  }
  weights.source_downs.reserve(info.source_downs.size());
  for (size_t i = 0; i < info.source_downs.size(); ++i) {
    weights.source_downs.push_back(hifigan_conv1d_weights_from_state_dict(
        info.source_downs.at(i),
        tensors,
        prefix + "source_downs." + std::to_string(i) + "."));
  }
  weights.source_resblocks.reserve(info.source_resblocks.size());
  for (size_t i = 0; i < info.source_resblocks.size(); ++i) {
    weights.source_resblocks.push_back(hifigan_resblock_weights_from_state_dict(
        info.source_resblocks.at(i),
        tensors,
        prefix + "source_resblocks." + std::to_string(i) + "."));
  }
  weights.resblocks.reserve(info.resblocks.size());
  for (size_t i = 0; i < info.resblocks.size(); ++i) {
    weights.resblocks.push_back(hifigan_resblock_weights_from_state_dict(
        info.resblocks.at(i),
        tensors,
        prefix + "resblocks." + std::to_string(i) + "."));
  }
  weights.conv_post =
      hifigan_conv1d_weights_from_state_dict(info.conv_post,
                                             tensors,
                                             prefix + "conv_post.");
  return weights;
}

HifiganGeneratorWeights hifigan_generator_decode_weights_from_checkpoint(
    const HifiganGeneratorInfo& info,
    const std::string& path,
    const std::string& prefix) {
  return hifigan_generator_decode_weights_from_state_dict(
      info, load_checkpoint_as_named_float_tensors(path), prefix);
}

namespace {

// Upstream SineGen/SourceModuleHnNSF draw stochastic excitation from the global
// RNG on every forward (hifigan.py:212-231). The C++ port keeps that generation
// optional so callers can inject explicit values; when none are supplied we draw
// them here to match the upstream distribution rather than leaving them at zero.
std::mt19937& hifigan_noise_rng() {
  static thread_local std::mt19937 rng{std::random_device{}()};
  return rng;
}

FloatTensorData ensure_hifigan_sine_noise(const FloatTensorData& provided,
                                          int64_t batch,
                                          int64_t harmonics,
                                          int64_t time) {
  if (!provided.shape.empty() || !provided.values.empty()) {
    return provided;
  }
  FloatTensorData out;
  out.shape = {batch, harmonics, time};
  out.values.resize(static_cast<size_t>(batch * harmonics * time));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (float& value : out.values) {
    value = dist(hifigan_noise_rng());
  }
  return out;
}

FloatTensorData ensure_hifigan_source_noise(const FloatTensorData& provided,
                                            int64_t batch,
                                            int64_t time) {
  if (!provided.shape.empty() || !provided.values.empty()) {
    return provided;
  }
  FloatTensorData out;
  out.shape = {batch, time, 1};
  out.values.resize(static_cast<size_t>(batch * time));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (float& value : out.values) {
    value = dist(hifigan_noise_rng());
  }
  return out;
}

std::vector<float> ensure_hifigan_phases(const std::vector<float>& provided,
                                         int64_t batch,
                                         int64_t harmonics) {
  if (!provided.empty()) {
    return provided;
  }
  std::vector<float> out(static_cast<size_t>(batch * harmonics), 0.0f);
  std::uniform_real_distribution<float> dist(
      -3.14159265358979323846264338327950288,
      3.14159265358979323846264338327950288);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 1; h < harmonics; ++h) {
      out[static_cast<size_t>(b * harmonics + h)] = dist(hifigan_noise_rng());
    }
  }
  return out;
}

}  // namespace

HifiganGeneratorForwardResult hifigan_generator_forward(
    const HifiganGeneratorInfo& info,
    const S3F0PredictorInfo& f0_info,
    const FloatTensorData& speech_feat,
    const HifiganGeneratorForwardWeights& weights,
    const FloatTensorData& cache_source,
    const FloatTensorData& sine_standard_noise,
    const FloatTensorData& source_standard_noise,
    const std::vector<float>& phases,
    int64_t output_length) {
  if (!info.has_f0_predictor) {
    throw Error("HiFTGenerator forward requires f0 predictor metadata");
  }
  if (info.f0_upsample_scale <= 0) {
    throw Error("HiFTGenerator f0 upsample scale must be positive");
  }
  if (speech_feat.shape.size() != 3) {
    throw Error("HiFTGenerator speech_feat rank must be 3");
  }
  const int64_t speech_feat_count =
      checked_shape_count(speech_feat.shape,
                          "HiFTGenerator speech_feat shape is too large");
  if (speech_feat.values.size() != static_cast<size_t>(speech_feat_count)) {
    throw Error("HiFTGenerator speech_feat shape does not match values");
  }
  if (speech_feat.shape.at(1) != info.in_channels) {
    throw Error("HiFTGenerator speech_feat channel count does not match layer");
  }

  HifiganGeneratorForwardResult result;
  result.f0_prediction =
      s3_f0_predictor_forward(f0_info, speech_feat, weights.f0_predictor);
  if (result.f0_prediction.output.shape.size() != 2) {
    throw Error("HiFTGenerator f0 predictor must produce [B, T]");
  }
  if (result.f0_prediction.output.shape.at(0) != speech_feat.shape.at(0) ||
      result.f0_prediction.output.shape.at(1) != speech_feat.shape.at(2)) {
    throw Error("HiFTGenerator f0 predictor output must match speech_feat time");
  }
  result.f0 = result.f0_prediction.output;
  result.upsampled_f0 =
      hifigan_upsample_f0_to_time_channels(result.f0,
                                           info.f0_upsample_scale);
  if (result.upsampled_f0.shape.size() != 3) {
    throw Error("HiFTGenerator upsampled f0 rank must be 3");
  }
  const int64_t f0_batch = result.upsampled_f0.shape.at(0);
  const int64_t f0_time = result.upsampled_f0.shape.at(1);
  const int64_t harmonics = info.source_module.harmonic_num + 1;
  const FloatTensorData sine_noise = ensure_hifigan_sine_noise(
      sine_standard_noise, f0_batch, harmonics, f0_time);
  const FloatTensorData source_noise = ensure_hifigan_source_noise(
      source_standard_noise, f0_batch, f0_time);
  const std::vector<float> generated_phases =
      ensure_hifigan_phases(phases, f0_batch, harmonics);
  result.source_module =
      hifigan_source_module_forward(info.source_module,
                                    result.upsampled_f0,
                                    weights.source_module,
                                    sine_noise,
                                    source_noise,
                                    generated_phases);
  result.source =
      matcha_time_channels_to_channels_time(result.source_module.sine_source,
                                            1,
                                            "HiFTGenerator source");
  hifigan_apply_cache_source(result.source, cache_source);
  result.decode =
      hifigan_generator_decode_forward(info,
                                       speech_feat,
                                       result.source,
                                       weights.decoder,
                                       output_length);
  result.audio = result.decode.audio;
  return result;
}

S3LinearLayerInfo s3_linear_layer_info(int64_t in_features,
                                       int64_t out_features,
                                       bool bias) {
  if (in_features <= 0) {
    throw Error("S3 Linear in_features must be positive");
  }
  if (out_features <= 0) {
    throw Error("S3 Linear out_features must be positive");
  }

  S3LinearLayerInfo info;
  info.in_features = in_features;
  info.out_features = out_features;
  info.bias = bias;
  return info;
}

S3PositionwiseFeedForwardInfo s3_positionwise_feed_forward_info(
    int64_t idim,
    int64_t hidden_units,
    double dropout_rate,
    const std::string& activation_fn) {
  if (idim <= 0) {
    throw Error("S3 PositionwiseFeedForward idim must be positive");
  }
  if (hidden_units <= 0) {
    throw Error("S3 PositionwiseFeedForward hidden_units must be positive");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error("S3 PositionwiseFeedForward dropout_rate must be in [0, 1)");
  }
  validate_cosyvoice_activation(activation_fn, "S3 PositionwiseFeedForward");

  S3PositionwiseFeedForwardInfo info;
  info.idim = idim;
  info.hidden_units = hidden_units;
  info.dropout_rate = dropout_rate;
  info.activation_fn = activation_fn;
  info.w_1 = s3_linear_layer_info(idim, hidden_units);
  info.w_2 = s3_linear_layer_info(hidden_units, idim);
  info.output_dim_matches_input = true;
  return info;
}

S3MoEFFNLayerInfo s3_moe_ffn_layer_info(int64_t n_expert,
                                        int64_t n_expert_per_token,
                                        int64_t idim,
                                        int64_t hidden_units,
                                        double dropout_rate,
                                        const std::string& activation_fn) {
  if (n_expert <= 0) {
    throw Error("S3 MoEFFNLayer n_expert must be positive");
  }
  if (n_expert_per_token <= 0) {
    throw Error("S3 MoEFFNLayer n_expert_per_token must be positive");
  }
  if (n_expert_per_token > n_expert) {
    throw Error("S3 MoEFFNLayer n_expert_per_token must not exceed n_expert");
  }

  S3MoEFFNLayerInfo info;
  info.n_expert = n_expert;
  info.n_expert_per_token = n_expert_per_token;
  info.idim = idim;
  info.hidden_units = hidden_units;
  info.dropout_rate = dropout_rate;
  info.activation_fn = activation_fn;
  info.gate = s3_linear_layer_info(idim, n_expert, false);
  info.experts.reserve(static_cast<size_t>(n_expert));
  for (int64_t i = 0; i < n_expert; ++i) {
    info.experts.push_back(
        s3_positionwise_feed_forward_info(idim, hidden_units, dropout_rate, activation_fn));
  }
  info.flattens_batch_time = true;
  info.uses_topk_router = true;
  info.uses_softmax_weights = true;
  info.output_dim_matches_input = true;
  return info;
}

S3F0PredictorInfo s3_f0_predictor_info(int64_t num_class,
                                       int64_t in_channels,
                                       int64_t cond_channels) {
  if (num_class <= 0) {
    throw Error("S3 F0 predictor num_class must be positive");
  }
  if (in_channels <= 0) {
    throw Error("S3 F0 predictor in_channels must be positive");
  }
  if (cond_channels <= 0) {
    throw Error("S3 F0 predictor cond_channels must be positive");
  }

  S3F0PredictorInfo info;
  info.num_class = num_class;
  info.in_channels = in_channels;
  info.cond_channels = cond_channels;
  info.condnet_convs.push_back(hifigan_conv1d_info(in_channels,
                                                   cond_channels,
                                                   3,
                                                   1,
                                                   1,
                                                   1,
                                                   false,
                                                   true));
  for (int i = 0; i < 4; ++i) {
    info.condnet_convs.push_back(hifigan_conv1d_info(cond_channels,
                                                     cond_channels,
                                                     3,
                                                     1,
                                                     1,
                                                     1,
                                                     false,
                                                     true));
  }
  info.activation_fn = "elu";
  info.activation_count = static_cast<int64_t>(info.condnet_convs.size());
  info.classifier = s3_linear_layer_info(cond_channels, num_class);
  info.transposes_before_classifier = true;
  info.applies_abs_output = true;
  return info;
}

S3F0PredictorForwardResult s3_f0_predictor_forward(
    const S3F0PredictorInfo& info,
    const FloatTensorData& input,
    const S3F0PredictorWeights& weights) {
  if (info.num_class <= 0 || info.in_channels <= 0 || info.cond_channels <= 0) {
    throw Error("S3 F0 predictor dimensions must be positive");
  }
  if (info.condnet_convs.empty()) {
    throw Error("S3 F0 predictor condnet must not be empty");
  }
  if (weights.condnet_convs.size() != info.condnet_convs.size()) {
    throw Error("S3 F0 predictor condnet weight count must match metadata");
  }
  if (input.shape.size() != 3) {
    throw Error("S3 F0 predictor input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "S3 F0 predictor input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error("S3 F0 predictor input shape does not match values");
  }
  if (input.shape.at(1) != info.in_channels) {
    throw Error("S3 F0 predictor input channel count does not match layer");
  }

  FloatTensorData hidden = input;
  for (size_t layer = 0; layer < info.condnet_convs.size(); ++layer) {
    hidden = hifigan_conv1d_forward_internal(info.condnet_convs.at(layer),
                                             hidden,
                                             weights.condnet_convs.at(layer),
                                             "S3 F0 predictor condnet");
    for (float& value : hidden.values) {
      if (value < 0.0f) {
        value = static_cast<float>(std::exp(static_cast<double>(value)) - 1.0);
      }
    }
  }

  FloatTensorData time_channels =
      matcha_channels_time_to_time_channels(hidden,
                                            info.cond_channels,
                                            "S3 F0 predictor");
  FloatTensorData projected =
      matcha_linear_last_dim(time_channels,
                             info.classifier.in_features,
                             info.classifier.out_features,
                             weights.classifier_weight,
                             weights.classifier_bias,
                             "S3 F0 predictor classifier");
  for (float& value : projected.values) {
    value = std::abs(value);
  }

  S3F0PredictorForwardResult result;
  result.condnet = std::move(hidden);
  if (info.num_class == 1) {
    const int64_t batch = projected.shape.at(0);
    const int64_t time = projected.shape.at(1);
    result.output.shape = {batch, time};
    result.output.values = std::move(projected.values);
  } else {
    result.output = std::move(projected);
  }
  return result;
}

S3F0PredictorWeights s3_f0_predictor_weights_from_state_dict(
    const S3F0PredictorInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.condnet_convs.empty()) {
    throw Error("S3 F0 predictor state_dict condnet must not be empty");
  }
  S3F0PredictorWeights weights;
  weights.condnet_convs.reserve(info.condnet_convs.size());
  for (size_t i = 0; i < info.condnet_convs.size(); ++i) {
    const size_t module_index = i * 2;
    weights.condnet_convs.push_back(hifigan_conv1d_weights_from_state_dict(
        info.condnet_convs.at(i),
        tensors,
        prefix + "condnet." + std::to_string(module_index) + "."));
  }
  weights.classifier_weight =
      require_named_tensor_values(tensors,
                                  prefix + "classifier.weight",
                                  {info.classifier.out_features,
                                   info.classifier.in_features},
                                  "S3 F0 predictor");
  weights.classifier_bias =
      require_named_tensor_values(tensors,
                                  prefix + "classifier.bias",
                                  {info.classifier.out_features},
                                  "S3 F0 predictor");
  return weights;
}

S3F0PredictorWeights s3_f0_predictor_weights_from_checkpoint(
    const S3F0PredictorInfo& info,
    const std::string& path,
    const std::string& prefix) {
  return s3_f0_predictor_weights_from_state_dict(
      info, load_checkpoint_as_named_float_tensors(path), prefix);
}

HifiganGeneratorForwardWeights hifigan_generator_forward_weights_from_state_dict(
    const HifiganGeneratorInfo& info,
    const S3F0PredictorInfo& f0_info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  HifiganGeneratorForwardWeights weights;
  weights.f0_predictor =
      s3_f0_predictor_weights_from_state_dict(f0_info,
                                              tensors,
                                              prefix + "f0_predictor.");
  weights.source_module =
      hifigan_source_module_weights_from_state_dict(info.source_module,
                                                    tensors,
                                                    prefix + "m_source.");
  weights.decoder =
      hifigan_generator_decode_weights_from_state_dict(info, tensors, prefix);
  return weights;
}

HifiganGeneratorForwardWeights hifigan_generator_forward_weights_from_checkpoint(
    const HifiganGeneratorInfo& info,
    const S3F0PredictorInfo& f0_info,
    const std::string& path,
    const std::string& prefix) {
  return hifigan_generator_forward_weights_from_state_dict(
      info, f0_info, load_checkpoint_as_named_float_tensors(path), prefix);
}

S3PositionwiseFeedForwardWeights s3_positionwise_feed_forward_weights_from_state_dict(
    const S3PositionwiseFeedForwardInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.idim <= 0 || info.hidden_units <= 0) {
    throw Error("S3 PositionwiseFeedForward state_dict dimensions must be positive");
  }
  S3PositionwiseFeedForwardWeights weights;
  const S3LinearStateDictWeights w_1 =
      s3_linear_weights_from_state_dict(info.w_1,
                                        tensors,
                                        prefix + "w_1.",
                                        "S3 PositionwiseFeedForward w_1");
  const S3LinearStateDictWeights w_2 =
      s3_linear_weights_from_state_dict(info.w_2,
                                        tensors,
                                        prefix + "w_2.",
                                        "S3 PositionwiseFeedForward w_2");
  weights.w_1_weight = w_1.weight;
  weights.w_1_bias = w_1.bias;
  weights.w_2_weight = w_2.weight;
  weights.w_2_bias = w_2.bias;
  return weights;
}

S3MultiHeadedAttentionWeights s3_multi_headed_attention_weights_from_state_dict(
    const S3MultiHeadedAttentionInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.n_head <= 0 || info.n_feat <= 0 || info.d_k <= 0) {
    throw Error("S3 MultiHeadedAttention state_dict dimensions must be positive");
  }
  S3MultiHeadedAttentionWeights weights;
  const S3LinearStateDictWeights linear_q =
      s3_linear_weights_from_state_dict(info.linear_q,
                                        tensors,
                                        prefix + "linear_q.",
                                        "S3 MultiHeadedAttention linear_q");
  const S3LinearStateDictWeights linear_k =
      s3_linear_weights_from_state_dict(info.linear_k,
                                        tensors,
                                        prefix + "linear_k.",
                                        "S3 MultiHeadedAttention linear_k");
  const S3LinearStateDictWeights linear_v =
      s3_linear_weights_from_state_dict(info.linear_v,
                                        tensors,
                                        prefix + "linear_v.",
                                        "S3 MultiHeadedAttention linear_v");
  const S3LinearStateDictWeights linear_out =
      s3_linear_weights_from_state_dict(info.linear_out,
                                        tensors,
                                        prefix + "linear_out.",
                                        "S3 MultiHeadedAttention linear_out");
  weights.linear_q_weight = linear_q.weight;
  weights.linear_q_bias = linear_q.bias;
  weights.linear_k_weight = linear_k.weight;
  weights.linear_k_bias = linear_k.bias;
  weights.linear_v_weight = linear_v.weight;
  weights.linear_v_bias = linear_v.bias;
  weights.linear_out_weight = linear_out.weight;
  weights.linear_out_bias = linear_out.bias;
  return weights;
}

S3RelPositionMultiHeadedAttentionWeights
s3_rel_position_multi_headed_attention_weights_from_state_dict(
    const S3RelPositionMultiHeadedAttentionInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  S3RelPositionMultiHeadedAttentionWeights weights;
  weights.base =
      s3_multi_headed_attention_weights_from_state_dict(info.base, tensors, prefix);
  const S3LinearStateDictWeights linear_pos =
      s3_linear_weights_from_state_dict(info.linear_pos,
                                        tensors,
                                        prefix + "linear_pos.",
                                        "S3 RelPositionMultiHeadedAttention linear_pos");
  weights.linear_pos_weight = linear_pos.weight;
  weights.pos_bias_u = require_named_tensor_values(
      tensors,
      prefix + "pos_bias_u",
      info.pos_bias_shape,
      "S3 RelPositionMultiHeadedAttention");
  weights.pos_bias_v = require_named_tensor_values(
      tensors,
      prefix + "pos_bias_v",
      info.pos_bias_shape,
      "S3 RelPositionMultiHeadedAttention");
  return weights;
}

S3ConvolutionModuleWeights s3_convolution_module_weights_from_state_dict(
    const S3ConvolutionModuleInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.channels <= 0 || info.kernel_size <= 0) {
    throw Error("S3 ConvolutionModule state_dict dimensions must be positive");
  }
  S3ConvolutionModuleWeights weights;
  const S3Conv1dStateDictWeights pointwise_conv1 =
      s3_conv1d_weights_from_state_dict(info.pointwise_conv1,
                                        tensors,
                                        prefix + "pointwise_conv1.",
                                        "S3 ConvolutionModule pointwise_conv1");
  const S3Conv1dStateDictWeights depthwise_conv =
      s3_conv1d_weights_from_state_dict(info.depthwise_conv,
                                        tensors,
                                        prefix + "depthwise_conv.",
                                        "S3 ConvolutionModule depthwise_conv");
  const S3Conv1dStateDictWeights pointwise_conv2 =
      s3_conv1d_weights_from_state_dict(info.pointwise_conv2,
                                        tensors,
                                        prefix + "pointwise_conv2.",
                                        "S3 ConvolutionModule pointwise_conv2");
  weights.pointwise_conv1_weight = pointwise_conv1.weight;
  weights.pointwise_conv1_bias = pointwise_conv1.bias;
  weights.depthwise_conv_weight = depthwise_conv.weight;
  weights.depthwise_conv_bias = depthwise_conv.bias;
  weights.norm_weight = require_named_tensor_values(tensors,
                                                    prefix + "norm.weight",
                                                    {info.channels},
                                                    "S3 ConvolutionModule norm");
  weights.norm_bias = require_named_tensor_values(tensors,
                                                  prefix + "norm.bias",
                                                  {info.channels},
                                                  "S3 ConvolutionModule norm");
  if (info.use_layer_norm) {
    if (find_named_tensor(tensors, prefix + "norm.running_mean") != nullptr ||
        find_named_tensor(tensors, prefix + "norm.running_var") != nullptr) {
      throw Error("S3 ConvolutionModule norm running stats present for layer norm: " +
                  prefix + "norm.running_mean");
    }
  } else {
    weights.norm_running_mean =
        require_named_tensor_values(tensors,
                                    prefix + "norm.running_mean",
                                    {info.channels},
                                    "S3 ConvolutionModule norm");
    weights.norm_running_var =
        require_named_tensor_values(tensors,
                                    prefix + "norm.running_var",
                                    {info.channels},
                                    "S3 ConvolutionModule norm");
  }
  weights.pointwise_conv2_weight = pointwise_conv2.weight;
  weights.pointwise_conv2_bias = pointwise_conv2.bias;
  return weights;
}

S3ConformerEncoderLayerWeights s3_conformer_encoder_layer_weights_from_state_dict(
    const S3ConformerEncoderLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.size <= 0) {
    throw Error("S3 ConformerEncoderLayer state_dict size must be positive");
  }
  S3ConformerEncoderLayerWeights weights;
  if (info.uses_relative_position_self_attention) {
    weights.rel_self_attention =
        s3_rel_position_multi_headed_attention_weights_from_state_dict(
            info.rel_self_attention,
            tensors,
            prefix + "self_attn.");
  } else {
    weights.self_attention =
        s3_multi_headed_attention_weights_from_state_dict(info.self_attention,
                                                          tensors,
                                                          prefix + "self_attn.");
  }
  weights.feed_forward =
      s3_positionwise_feed_forward_weights_from_state_dict(info.feed_forward,
                                                           tensors,
                                                           prefix + "feed_forward.");
  if (info.has_macaron_feed_forward) {
    weights.macaron_feed_forward =
        s3_positionwise_feed_forward_weights_from_state_dict(
            info.macaron_feed_forward,
            tensors,
            prefix + "feed_forward_macaron.");
  }
  if (info.has_conv_module) {
    weights.convolution_module =
        s3_convolution_module_weights_from_state_dict(info.convolution_module,
                                                      tensors,
                                                      prefix + "conv_module.");
  }
  weights.norm_ff_weight = require_named_tensor_values(tensors,
                                                       prefix + "norm_ff.weight",
                                                       {info.norm_ff_shape},
                                                       "S3 ConformerEncoderLayer norm_ff");
  weights.norm_ff_bias = require_named_tensor_values(tensors,
                                                     prefix + "norm_ff.bias",
                                                     {info.norm_ff_shape},
                                                     "S3 ConformerEncoderLayer norm_ff");
  weights.norm_mha_weight = require_named_tensor_values(tensors,
                                                        prefix + "norm_mha.weight",
                                                        {info.norm_mha_shape},
                                                        "S3 ConformerEncoderLayer norm_mha");
  weights.norm_mha_bias = require_named_tensor_values(tensors,
                                                      prefix + "norm_mha.bias",
                                                      {info.norm_mha_shape},
                                                      "S3 ConformerEncoderLayer norm_mha");
  if (info.has_macaron_feed_forward) {
    weights.norm_ff_macaron_weight =
        require_named_tensor_values(tensors,
                                    prefix + "norm_ff_macaron.weight",
                                    {info.norm_ff_macaron_shape},
                                    "S3 ConformerEncoderLayer norm_ff_macaron");
    weights.norm_ff_macaron_bias =
        require_named_tensor_values(tensors,
                                    prefix + "norm_ff_macaron.bias",
                                    {info.norm_ff_macaron_shape},
                                    "S3 ConformerEncoderLayer norm_ff_macaron");
  }
  if (info.has_conv_module) {
    weights.norm_conv_weight =
        require_named_tensor_values(tensors,
                                    prefix + "norm_conv.weight",
                                    {info.norm_conv_shape},
                                    "S3 ConformerEncoderLayer norm_conv");
    weights.norm_conv_bias =
        require_named_tensor_values(tensors,
                                    prefix + "norm_conv.bias",
                                    {info.norm_conv_shape},
                                    "S3 ConformerEncoderLayer norm_conv");
    weights.norm_final_weight =
        require_named_tensor_values(tensors,
                                    prefix + "norm_final.weight",
                                    {info.norm_final_shape},
                                    "S3 ConformerEncoderLayer norm_final");
    weights.norm_final_bias =
        require_named_tensor_values(tensors,
                                    prefix + "norm_final.bias",
                                    {info.norm_final_shape},
                                    "S3 ConformerEncoderLayer norm_final");
  }
  return weights;
}

S3MultiHeadedAttentionInfo s3_multi_headed_attention_info(int64_t n_head,
                                                          int64_t n_feat,
                                                          double dropout_rate,
                                                          bool key_bias) {
  if (n_head <= 0) {
    throw Error("S3 MultiHeadedAttention n_head must be positive");
  }
  if (n_feat <= 0) {
    throw Error("S3 MultiHeadedAttention n_feat must be positive");
  }
  if ((n_feat % n_head) != 0) {
    throw Error("S3 MultiHeadedAttention n_feat must be divisible by n_head");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error("S3 MultiHeadedAttention dropout_rate must be in [0, 1)");
  }

  S3MultiHeadedAttentionInfo info;
  info.n_head = n_head;
  info.n_feat = n_feat;
  info.d_k = n_feat / n_head;
  info.dropout_rate = dropout_rate;
  info.key_bias = key_bias;
  info.linear_q = s3_linear_layer_info(n_feat, n_feat);
  info.linear_k = s3_linear_layer_info(n_feat, n_feat, key_bias);
  info.linear_v = s3_linear_layer_info(n_feat, n_feat);
  info.linear_out = s3_linear_layer_info(n_feat, n_feat);
  info.qkv_transpose_batch_head_time_dim = true;
  info.supports_empty_mask = true;
  info.masks_zero_entries = true;
  info.supports_kv_cache = true;
  info.cache_last_dim =
      checked_mul_positive(info.d_k, 2, "S3 MultiHeadedAttention cache dim is too large");
  info.scales_scores_by_sqrt_dk = true;
  return info;
}

S3RelPositionMultiHeadedAttentionInfo s3_rel_position_multi_headed_attention_info(
    int64_t n_head,
    int64_t n_feat,
    double dropout_rate,
    bool key_bias) {
  S3RelPositionMultiHeadedAttentionInfo info;
  info.base = s3_multi_headed_attention_info(n_head, n_feat, dropout_rate, key_bias);
  info.linear_pos = s3_linear_layer_info(n_feat, n_feat, false);
  info.pos_bias_shape = {info.base.n_head, info.base.d_k};
  info.pos_bias_xavier_uniform_initialized = true;
  info.uses_matrix_ac_bd = true;
  info.applies_rel_shift_when_shapes_differ = true;
  return info;
}

S3EmbeddingInfo s3_embedding_info(int64_t num_embeddings,
                                  int64_t embedding_dim) {
  if (num_embeddings <= 0) {
    throw Error("S3 Embedding num_embeddings must be positive");
  }
  if (embedding_dim <= 0) {
    throw Error("S3 Embedding embedding_dim must be positive");
  }

  S3EmbeddingInfo info;
  info.num_embeddings = num_embeddings;
  info.embedding_dim = embedding_dim;
  return info;
}

S3PositionalEncodingInfo s3_positional_encoding_module_info(int64_t d_model,
                                                            double dropout_rate,
                                                            int64_t max_len,
                                                            bool reverse) {
  validate_s3_positional_encoding_args(d_model, dropout_rate, max_len,
                                       "S3 PositionalEncoding");

  S3PositionalEncodingInfo info;
  info.kind = S3PositionalEncodingKind::Absolute;
  info.registry_key = "abs_pos";
  info.class_name = "PositionalEncoding";
  info.d_model = d_model;
  info.dropout_rate = dropout_rate;
  info.max_len = max_len;
  info.xscale = std::sqrt(static_cast<double>(d_model));
  info.reverse = reverse;
  info.adds_to_input = true;
  info.scales_input_by_xscale = true;
  info.uses_standard_sinusoidal_table = true;
  info.uses_whisper_sinusoidal_table = false;
  info.uses_learnable_parameter = false;
  info.returns_zero_embedding = false;
  info.uses_espnet_relative_window = false;
  info.extends_pe_on_forward = false;
  info.supports_batched_offsets = true;
  info.clamps_negative_batched_offsets = true;
  info.ignores_offset = false;
  info.dropout_applied_to_input = true;
  info.dropout_applied_to_positional_embedding = true;
  info.pe_shape = {1, max_len, d_model};
  return info;
}

S3PositionalEncodingInfo s3_rel_positional_encoding_module_info(int64_t d_model,
                                                                double dropout_rate,
                                                                int64_t max_len) {
  S3PositionalEncodingInfo info =
      s3_positional_encoding_module_info(d_model, dropout_rate, max_len, true);
  info.kind = S3PositionalEncodingKind::Relative;
  info.registry_key = "rel_pos";
  info.class_name = "RelPositionalEncoding";
  info.adds_to_input = false;
  return info;
}

S3PositionalEncodingInfo s3_whisper_positional_encoding_module_info(int64_t d_model,
                                                                    double dropout_rate,
                                                                    int64_t max_len) {
  validate_s3_positional_encoding_args(d_model, dropout_rate, max_len,
                                       "S3 WhisperPositionalEncoding");
  if ((d_model / 2) <= 1) {
    throw Error("S3 WhisperPositionalEncoding d_model must be at least 4");
  }

  S3PositionalEncodingInfo info =
      s3_positional_encoding_module_info(d_model, dropout_rate, max_len, false);
  info.kind = S3PositionalEncodingKind::Whisper;
  info.registry_key = "abs_pos_whisper";
  info.class_name = "WhisperPositionalEncoding";
  info.xscale = 1.0;
  info.uses_standard_sinusoidal_table = false;
  info.uses_whisper_sinusoidal_table = true;
  return info;
}

S3PositionalEncodingInfo s3_learnable_positional_encoding_module_info(int64_t d_model,
                                                                      double dropout_rate,
                                                                      int64_t max_len) {
  S3PositionalEncodingInfo info =
      s3_positional_encoding_module_info(d_model, dropout_rate, max_len, false);
  info.kind = S3PositionalEncodingKind::Learnable;
  info.registry_key = "embed_learnable_pe";
  info.class_name = "LearnablePositionalEncoding";
  info.xscale = 1.0;
  info.uses_standard_sinusoidal_table = false;
  info.uses_learnable_parameter = true;
  return info;
}

S3PositionalEncodingInfo s3_no_positional_encoding_module_info(int64_t d_model,
                                                               double dropout_rate) {
  validate_s3_positional_encoding_args(d_model, dropout_rate, 0,
                                       "S3 NoPositionalEncoding", false, false);

  S3PositionalEncodingInfo info;
  info.kind = S3PositionalEncodingKind::None;
  info.registry_key = "no_pos";
  info.class_name = "NoPositionalEncoding";
  info.d_model = d_model;
  info.dropout_rate = dropout_rate;
  info.max_len = 0;
  info.xscale = 1.0;
  info.reverse = false;
  info.adds_to_input = false;
  info.scales_input_by_xscale = false;
  info.uses_standard_sinusoidal_table = false;
  info.uses_whisper_sinusoidal_table = false;
  info.uses_learnable_parameter = false;
  info.returns_zero_embedding = true;
  info.uses_espnet_relative_window = false;
  info.extends_pe_on_forward = false;
  info.supports_batched_offsets = false;
  info.clamps_negative_batched_offsets = false;
  info.ignores_offset = true;
  info.dropout_applied_to_input = true;
  info.dropout_applied_to_positional_embedding = false;
  info.pe_shape = {1, 0, d_model};
  return info;
}

S3PositionalEncodingInfo s3_espnet_rel_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate,
    int64_t max_len) {
  validate_s3_positional_encoding_args(d_model, dropout_rate, max_len,
                                       "S3 EspnetRelPositionalEncoding");
  const int64_t doubled_max_len =
      checked_mul_positive(max_len, 2, "S3 EspnetRelPositionalEncoding pe shape is too large");

  S3PositionalEncodingInfo info;
  info.kind = S3PositionalEncodingKind::EspnetRelative;
  info.registry_key = "rel_pos_espnet";
  info.class_name = "EspnetRelPositionalEncoding";
  info.d_model = d_model;
  info.dropout_rate = dropout_rate;
  info.max_len = max_len;
  info.xscale = std::sqrt(static_cast<double>(d_model));
  info.reverse = false;
  info.adds_to_input = false;
  info.scales_input_by_xscale = true;
  info.uses_standard_sinusoidal_table = true;
  info.uses_whisper_sinusoidal_table = false;
  info.uses_learnable_parameter = false;
  info.returns_zero_embedding = false;
  info.uses_espnet_relative_window = true;
  info.extends_pe_on_forward = true;
  info.supports_batched_offsets = false;
  info.clamps_negative_batched_offsets = false;
  info.ignores_offset = true;
  info.dropout_applied_to_input = true;
  info.dropout_applied_to_positional_embedding = true;
  info.pe_shape = {1, doubled_max_len - 1, d_model};
  return info;
}

S3PositionalEncodingInfo s3_positional_encoding_module_info(
    const std::string& registry_key,
    int64_t d_model,
    double dropout_rate,
    int64_t max_len) {
  validate_cosyvoice_embedding(registry_key, "S3 PositionalEncoding");
  if (max_len < 0) {
    throw Error("S3 PositionalEncoding max_len must be non-negative");
  }

  if (registry_key == "embed" || registry_key == "abs_pos") {
    S3PositionalEncodingInfo info =
        s3_positional_encoding_module_info(d_model, dropout_rate,
                                           max_len == 0 ? 5000 : max_len, false);
    info.registry_key = registry_key;
    return info;
  }
  if (registry_key == "rel_pos") {
    return s3_rel_positional_encoding_module_info(d_model, dropout_rate,
                                                  max_len == 0 ? 5000 : max_len);
  }
  if (registry_key == "rel_pos_espnet") {
    return s3_espnet_rel_positional_encoding_module_info(d_model, dropout_rate,
                                                         max_len == 0 ? 5000 : max_len);
  }
  if (registry_key == "no_pos") {
    return s3_no_positional_encoding_module_info(d_model, dropout_rate);
  }
  if (registry_key == "abs_pos_whisper") {
    return s3_whisper_positional_encoding_module_info(d_model, dropout_rate,
                                                      max_len == 0 ? 1500 : max_len);
  }
  if (registry_key == "embed_learnable_pe") {
    return s3_learnable_positional_encoding_module_info(d_model, dropout_rate,
                                                        max_len == 0 ? 448 : max_len);
  }

  throw Error("S3 PositionalEncoding registry_key is not mapped");
}

S3SubsamplingModuleInfo s3_subsampling_module_info(
    const std::string& registry_key,
    int64_t idim,
    int64_t odim,
    double dropout_rate,
    const std::string& pos_enc_layer_type,
    double positional_dropout_rate,
    int64_t pos_enc_max_len) {
  if (idim <= 0) {
    throw Error("S3 subsampling idim must be positive");
  }
  if (odim <= 0) {
    throw Error("S3 subsampling odim must be positive");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error("S3 subsampling dropout_rate must be in [0, 1)");
  }
  validate_cosyvoice_subsample(registry_key, "S3 subsampling");

  S3SubsamplingModuleInfo info;
  info.registry_key = registry_key;
  info.idim = idim;
  info.odim = odim;
  info.dropout_rate = dropout_rate;
  const SubsamplingInfo base = subsampling_info(registry_key);
  info.subsampling_rate = base.subsampling_rate;
  info.right_context = base.right_context;
  info.pos_enc = s3_positional_encoding_module_info(pos_enc_layer_type, odim,
                                                    positional_dropout_rate,
                                                    pos_enc_max_len);
  info.returns_positional_embedding = true;

  const auto set_no_subsampling_mask = [&]() {
    info.mask_slice_starts = {0};
    info.mask_slice_steps = {1};
  };
  const auto make_conv2d_output_linear = [&](int64_t feature_bins) {
    if (feature_bins <= 0) {
      throw Error("S3 Conv2d subsampling output feature bins must be positive");
    }
    info.has_output_linear = true;
    info.output_linear = s3_linear_layer_info(
        checked_mul_positive(odim, feature_bins,
                             "S3 Conv2d subsampling linear input is too large"),
        odim);
  };

  if (registry_key == "embed") {
    info.kind = S3SubsamplingKind::EmbeddingNoSubsampling;
    info.class_name = "EmbedinigNoSubsampling";
    info.has_embedding = true;
    info.embedding = s3_embedding_info(idim, odim);
    set_no_subsampling_mask();
    return info;
  }

  if (registry_key == "linear" || registry_key == "linear_legacy") {
    info.kind = registry_key == "linear"
                    ? S3SubsamplingKind::LinearNoSubsampling
                    : S3SubsamplingKind::LegacyLinearNoSubsampling;
    info.class_name = registry_key == "linear"
                          ? "LinearNoSubsampling"
                          : "LegacyLinearNoSubsampling";
    info.has_linear = true;
    info.linear = s3_linear_layer_info(idim, odim);
    info.has_layer_norm = true;
    info.layer_norm_shape = odim;
    info.layer_norm_eps = 1e-5;
    info.has_dropout = true;
    if (registry_key == "linear_legacy") {
      info.has_relu = true;
      info.activation_count = 1;
    }
    set_no_subsampling_mask();
    return info;
  }

  if (registry_key == "conv1d2") {
    info.kind = S3SubsamplingKind::Conv1dSubsampling2;
    info.class_name = "Conv1dSubsampling2";
    info.conv1d_layers = {
        s3_conv1d_layer_info(idim, odim, 3, 1, 1),
        s3_conv1d_layer_info(odim, odim, 3, 2, 1),
    };
    info.has_gelu = true;
    info.activation_count = 2;
    info.transposes_time_channel_for_conv1d = true;
    info.mask_start_depends_on_input_length = true;
    info.mask_even_input_start = 1;
    info.mask_odd_input_start = 0;
    info.mask_slice_steps = {2};
    return info;
  }

  if (registry_key == "conv2d") {
    info.kind = S3SubsamplingKind::Conv2dSubsampling4;
    info.class_name = "Conv2dSubsampling4";
    info.conv2d_layers = {
        s3_conv2d_layer_info(1, odim, 3, 2),
        s3_conv2d_layer_info(odim, odim, 3, 2),
    };
    info.has_relu = true;
    info.activation_count = 2;
    info.unsqueezes_channel_for_conv2d = true;
    info.flattens_conv2d_feature_axis = true;
    info.mask_slice_starts = {2, 2};
    info.mask_slice_steps = {2, 2};
    make_conv2d_output_linear(python_floor_div(python_floor_div(idim - 1, 2) - 1, 2));
    return info;
  }

  if (registry_key == "conv2d6") {
    info.kind = S3SubsamplingKind::Conv2dSubsampling6;
    info.class_name = "Conv2dSubsampling6";
    info.conv2d_layers = {
        s3_conv2d_layer_info(1, odim, 3, 2),
        s3_conv2d_layer_info(odim, odim, 5, 3),
    };
    info.has_relu = true;
    info.activation_count = 2;
    info.unsqueezes_channel_for_conv2d = true;
    info.flattens_conv2d_feature_axis = true;
    info.mask_slice_starts = {2, 4};
    info.mask_slice_steps = {2, 3};
    make_conv2d_output_linear(python_floor_div(python_floor_div(idim - 1, 2) - 2, 3));
    return info;
  }

  if (registry_key == "conv2d8") {
    info.kind = S3SubsamplingKind::Conv2dSubsampling8;
    info.class_name = "Conv2dSubsampling8";
    info.conv2d_layers = {
        s3_conv2d_layer_info(1, odim, 3, 2),
        s3_conv2d_layer_info(odim, odim, 3, 2),
        s3_conv2d_layer_info(odim, odim, 3, 2),
    };
    info.has_relu = true;
    info.activation_count = 3;
    info.unsqueezes_channel_for_conv2d = true;
    info.flattens_conv2d_feature_axis = true;
    info.mask_slice_starts = {2, 2, 2};
    info.mask_slice_steps = {2, 2, 2};
    make_conv2d_output_linear(
        python_floor_div(python_floor_div(python_floor_div(idim - 1, 2) - 1, 2) - 1, 2));
    return info;
  }

  if (registry_key == "paraformer_dummy") {
    info.kind = S3SubsamplingKind::Identity;
    info.class_name = "Identity";
    info.returns_positional_embedding = false;
    set_no_subsampling_mask();
    return info;
  }

  throw Error("S3 subsampling registry_key is not mapped");
}

S3SubsamplingModuleForwardResult s3_subsampling_module_forward(
    const S3SubsamplingModuleInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const S3SubsamplingModuleWeights& weights,
    int64_t offset) {
  if (info.kind != S3SubsamplingKind::LinearNoSubsampling &&
      info.kind != S3SubsamplingKind::LegacyLinearNoSubsampling) {
    throw Error("S3 subsampling forward currently supports only linear no-subsampling modules");
  }
  if (x.shape.size() != 3) {
    throw Error("S3 subsampling input rank must be 3");
  }
  if (x_mask.shape.size() != 3) {
    throw Error("S3 subsampling mask rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "S3 subsampling input shape is too large");
  const int64_t mask_count =
      checked_shape_count(x_mask.shape, "S3 subsampling mask shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("S3 subsampling input shape does not match values");
  }
  if (x_mask.values.size() != static_cast<size_t>(mask_count)) {
    throw Error("S3 subsampling mask shape does not match values");
  }
  if (x.shape.at(0) != x_mask.shape.at(0) || x.shape.at(1) != x_mask.shape.at(2)) {
    throw Error("S3 subsampling mask batch/time dimensions must match input");
  }
  if (x_mask.shape.at(1) != 1) {
    throw Error("S3 subsampling mask channels must be 1");
  }
  if (!info.has_linear || !info.has_layer_norm) {
    throw Error("S3 linear subsampling metadata is missing linear or LayerNorm");
  }
  if (info.linear.in_features != info.idim || info.linear.out_features != info.odim ||
      info.layer_norm_shape != info.odim) {
    throw Error("S3 linear subsampling metadata dimensions are inconsistent");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t time = x.shape.at(1);
  FloatTensorData hidden = matcha_linear_last_dim(x,
                                                  info.idim,
                                                  info.odim,
                                                  weights.linear_weight,
                                                  weights.linear_bias,
                                                  "S3 subsampling linear");
  hidden = matcha_layer_norm_last_dim(hidden,
                                      info.odim,
                                      weights.layer_norm_weight,
                                      weights.layer_norm_bias,
                                      true,
                                      info.layer_norm_eps,
                                      "S3 subsampling layer_norm");
  if (info.kind == S3SubsamplingKind::LegacyLinearNoSubsampling) {
    for (float& value : hidden.values) {
      value = std::max(value, 0.0f);
    }
  }

  FloatMatrix pos_matrix;
  FloatTensorData pos_emb;
  switch (info.pos_enc.kind) {
    case S3PositionalEncodingKind::Absolute:
    case S3PositionalEncodingKind::Relative:
      pos_matrix = transformer_positional_encoding(time, info.odim, offset);
      pos_emb.shape = {1, time, info.odim};
      break;
    case S3PositionalEncodingKind::Whisper:
      pos_matrix = whisper_positional_encoding(time, info.odim, offset);
      pos_emb.shape = {1, time, info.odim};
      break;
    case S3PositionalEncodingKind::None:
      pos_matrix = no_positional_encoding(time, info.odim);
      pos_emb.shape = {1, time, info.odim};
      break;
    case S3PositionalEncodingKind::EspnetRelative:
      pos_matrix = espnet_relative_positional_encoding(time, info.odim);
      pos_emb.shape = {1, pos_matrix.rows, info.odim};
      break;
    case S3PositionalEncodingKind::Learnable:
      throw Error("S3 subsampling forward does not support learnable positional encoding weights");
  }
  pos_emb.values = pos_matrix.values;

  if (info.pos_enc.scales_input_by_xscale) {
    for (float& value : hidden.values) {
      value = static_cast<float>(static_cast<double>(value) * info.pos_enc.xscale);
    }
  }
  if (info.pos_enc.adds_to_input) {
    if (pos_matrix.rows != time || pos_matrix.cols != info.odim) {
      throw Error("S3 subsampling positional encoding shape cannot be added to input");
    }
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t t = 0; t < time; ++t) {
        for (int64_t c = 0; c < info.odim; ++c) {
          const size_t hidden_offset =
              static_cast<size_t>((b * time + t) * info.odim + c);
          hidden.values.at(hidden_offset) += pos_matrix.at(t, c);
        }
      }
    }
  }

  S3SubsamplingModuleForwardResult result;
  result.output = std::move(hidden);
  result.pos_emb = std::move(pos_emb);
  result.mask = x_mask;
  return result;
}

S3SubsamplingModuleWeights s3_subsampling_module_weights_from_state_dict(
    const S3SubsamplingModuleInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.kind != S3SubsamplingKind::LinearNoSubsampling &&
      info.kind != S3SubsamplingKind::LegacyLinearNoSubsampling) {
    throw Error("S3 subsampling state_dict loader currently supports only linear no-subsampling modules");
  }
  if (!info.has_linear || !info.has_layer_norm) {
    throw Error("S3 subsampling state_dict metadata is missing linear or LayerNorm");
  }
  S3SubsamplingModuleWeights weights;
  const S3LinearStateDictWeights linear =
      s3_linear_weights_from_state_dict(info.linear,
                                        tensors,
                                        prefix + "out.0.",
                                        "S3 subsampling linear");
  weights.linear_weight = linear.weight;
  weights.linear_bias = linear.bias;
  weights.layer_norm_weight =
      require_named_tensor_values(tensors,
                                  prefix + "out.1.weight",
                                  {info.layer_norm_shape},
                                  "S3 subsampling layer_norm");
  weights.layer_norm_bias =
      require_named_tensor_values(tensors,
                                  prefix + "out.1.bias",
                                  {info.layer_norm_shape},
                                  "S3 subsampling layer_norm");
  return weights;
}

S3PreLookaheadLayerInfo s3_pre_lookahead_layer_info(int64_t channels,
                                                    int64_t pre_lookahead_len) {
  if (channels <= 0) {
    throw Error("S3 PreLookahead channels must be positive");
  }
  if (pre_lookahead_len < 0) {
    throw Error("S3 PreLookahead pre_lookahead_len must be non-negative");
  }

  S3PreLookaheadLayerInfo info;
  info.channels = channels;
  info.pre_lookahead_len = pre_lookahead_len;
  info.conv1_kernel_size =
      checked_add_positive(pre_lookahead_len, 1, "S3 PreLookahead kernel size is too large");
  info.conv1_pad_right = pre_lookahead_len;
  info.conv2_kernel_size = 3;
  info.conv2_pad_left = 2;
  info.residual = true;
  return info;
}

S3Upsample1DInfo s3_upsample1d_info(int64_t channels,
                                    int64_t out_channels,
                                    int64_t stride) {
  if (channels <= 0) {
    throw Error("S3 Upsample1D channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("S3 Upsample1D out_channels must be positive");
  }
  if (stride <= 0) {
    throw Error("S3 Upsample1D stride must be positive");
  }

  const int64_t doubled_stride =
      checked_mul_positive(stride, 2, "S3 Upsample1D kernel size is too large");

  S3Upsample1DInfo info;
  info.channels = channels;
  info.out_channels = out_channels;
  info.stride = stride;
  info.interpolate_scale = stride;
  info.interpolate_mode = "nearest";
  info.conv_kernel_size =
      checked_add_positive(doubled_stride, 1, "S3 Upsample1D kernel size is too large");
  info.conv_stride = 1;
  info.pad_left = doubled_stride;
  info.pad_right = 0;
  return info;
}

S3PreLookaheadLayerWeights s3_pre_lookahead_layer_weights_from_state_dict(
    const S3PreLookaheadLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.channels <= 0 || info.conv1_kernel_size <= 0 ||
      info.conv2_kernel_size <= 0) {
    throw Error("S3 PreLookahead state_dict dimensions must be positive");
  }
  S3PreLookaheadLayerWeights weights;
  weights.conv1_weight =
      require_named_tensor_values(tensors,
                                  prefix + "conv1.weight",
                                  {info.channels, info.channels,
                                   info.conv1_kernel_size},
                                  "S3 PreLookahead conv1");
  weights.conv1_bias =
      require_named_tensor_values(tensors,
                                  prefix + "conv1.bias",
                                  {info.channels},
                                  "S3 PreLookahead conv1");
  weights.conv2_weight =
      require_named_tensor_values(tensors,
                                  prefix + "conv2.weight",
                                  {info.channels, info.channels,
                                   info.conv2_kernel_size},
                                  "S3 PreLookahead conv2");
  weights.conv2_bias =
      require_named_tensor_values(tensors,
                                  prefix + "conv2.bias",
                                  {info.channels},
                                  "S3 PreLookahead conv2");
  return weights;
}

S3Upsample1DWeights s3_upsample1d_weights_from_state_dict(
    const S3Upsample1DInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.channels <= 0 || info.out_channels <= 0 || info.conv_kernel_size <= 0) {
    throw Error("S3 Upsample1D state_dict dimensions must be positive");
  }
  S3Upsample1DWeights weights;
  weights.conv_weight =
      require_named_tensor_values(tensors,
                                  prefix + "conv.weight",
                                  {info.out_channels, info.channels,
                                   info.conv_kernel_size},
                                  "S3 Upsample1D conv");
  weights.conv_bias =
      require_named_tensor_values(tensors,
                                  prefix + "conv.bias",
                                  {info.out_channels},
                                  "S3 Upsample1D conv");
  return weights;
}

FloatTensorData s3_pre_lookahead_layer_forward(
    const S3PreLookaheadLayerInfo& info,
    const FloatTensorData& inputs,
    const S3PreLookaheadLayerWeights& weights) {
  if (info.channels <= 0 || info.conv1_kernel_size <= 0 ||
      info.conv2_kernel_size <= 0) {
    throw Error("S3 PreLookahead dimensions must be positive");
  }
  if (info.conv1_pad_right < 0 || info.conv2_pad_left < 0) {
    throw Error("S3 PreLookahead padding must be non-negative");
  }
  if (inputs.shape.size() != 3) {
    throw Error("S3 PreLookahead input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(inputs.shape, "S3 PreLookahead input shape is too large");
  if (inputs.values.size() != static_cast<size_t>(input_count)) {
    throw Error("S3 PreLookahead input shape does not match values");
  }
  if (inputs.shape.at(2) != info.channels) {
    throw Error("S3 PreLookahead input channel count does not match layer");
  }

  FloatTensorData hidden =
      matcha_time_channels_to_channels_time(inputs, info.channels, "S3 PreLookahead");
  hidden = pad_rank3_time_right(hidden, info.conv1_pad_right, "S3 PreLookahead conv1");
  const MatchaConv1dLayerInfo conv1 =
      matcha_conv1d_layer_info(info.channels,
                               info.channels,
                               info.conv1_kernel_size,
                               1,
                               0,
                               false,
                               false,
                               true);
  hidden = matcha_conv1d_layer_forward(conv1,
                                       hidden,
                                       weights.conv1_weight,
                                       weights.conv1_bias,
                                       "S3 PreLookahead conv1");
  for (float& value : hidden.values) {
    if (value < 0.0f) {
      value *= 0.01f;
    }
  }

  hidden = pad_rank3_time_left(hidden, info.conv2_pad_left, "S3 PreLookahead conv2");
  const MatchaConv1dLayerInfo conv2 =
      matcha_conv1d_layer_info(info.channels,
                               info.channels,
                               info.conv2_kernel_size,
                               1,
                               0,
                               false,
                               false,
                               true);
  hidden = matcha_conv1d_layer_forward(conv2,
                                       hidden,
                                       weights.conv2_weight,
                                       weights.conv2_bias,
                                       "S3 PreLookahead conv2");
  FloatTensorData output =
      matcha_channels_time_to_time_channels(hidden, info.channels, "S3 PreLookahead");
  if (info.residual) {
    output = matcha_add_rank3_last_dim(output, inputs, "S3 PreLookahead residual");
  }
  return output;
}

S3Upsample1DForwardResult s3_upsample1d_forward(
    const S3Upsample1DInfo& info,
    const FloatTensorData& inputs,
    const std::vector<int64_t>& input_lengths,
    const S3Upsample1DWeights& weights) {
  if (info.channels <= 0 || info.out_channels <= 0 || info.stride <= 0 ||
      info.interpolate_scale <= 0 || info.conv_kernel_size <= 0 ||
      info.conv_stride <= 0) {
    throw Error("S3 Upsample1D dimensions must be positive");
  }
  if (info.interpolate_mode != "nearest") {
    throw Error("S3 Upsample1D forward currently supports nearest interpolation only");
  }
  if (info.pad_left < 0 || info.pad_right < 0) {
    throw Error("S3 Upsample1D padding must be non-negative");
  }
  if (inputs.shape.size() != 3) {
    throw Error("S3 Upsample1D input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(inputs.shape, "S3 Upsample1D input shape is too large");
  if (inputs.values.size() != static_cast<size_t>(input_count)) {
    throw Error("S3 Upsample1D input shape does not match values");
  }
  if (inputs.shape.at(1) != info.channels) {
    throw Error("S3 Upsample1D input channel count does not match layer");
  }
  if (!input_lengths.empty() &&
      input_lengths.size() != static_cast<size_t>(inputs.shape.at(0))) {
    throw Error("S3 Upsample1D input_lengths size must match batch");
  }

  FloatTensorData hidden =
      nearest_upsample1d_forward_scale(inputs, info.interpolate_scale, "S3 Upsample1D");
  hidden = pad_rank3_time_left(hidden, info.pad_left, "S3 Upsample1D");
  hidden = pad_rank3_time_right(hidden, info.pad_right, "S3 Upsample1D");
  const MatchaConv1dLayerInfo conv =
      matcha_conv1d_layer_info(info.channels,
                               info.out_channels,
                               info.conv_kernel_size,
                               info.conv_stride,
                               0,
                               false,
                               false,
                               true);
  S3Upsample1DForwardResult result;
  result.output = matcha_conv1d_layer_forward(conv,
                                              hidden,
                                              weights.conv_weight,
                                              weights.conv_bias,
                                              "S3 Upsample1D conv");
  result.output_lengths.reserve(input_lengths.size());
  for (const int64_t input_length : input_lengths) {
    if (input_length < 0) {
      throw Error("S3 Upsample1D input_lengths must be non-negative");
    }
    result.output_lengths.push_back(
        checked_mul_positive(input_length,
                             info.stride,
                             "S3 Upsample1D output length is too large"));
  }
  return result;
}

S3UpsampleConformerEncoderInfo s3_upsample_conformer_encoder_info(
    int64_t input_size,
    int64_t output_size,
    int64_t attention_heads,
    int64_t linear_units,
    int64_t num_blocks,
    int64_t up_num_blocks,
    double dropout_rate,
    double positional_dropout_rate,
    double attention_dropout_rate,
    bool normalize_before,
    const std::string& input_layer,
    const std::string& pos_enc_layer_type,
    const std::string& selfattention_layer_type,
    const std::string& activation_type,
    bool macaron_style,
    bool use_cnn_module) {
  if (input_size <= 0) {
    throw Error("S3 UpsampleConformerEncoder input_size must be positive");
  }
  if (output_size <= 0) {
    throw Error("S3 UpsampleConformerEncoder output_size must be positive");
  }
  if (attention_heads <= 0) {
    throw Error("S3 UpsampleConformerEncoder attention_heads must be positive");
  }
  if (linear_units <= 0) {
    throw Error("S3 UpsampleConformerEncoder linear_units must be positive");
  }
  if (num_blocks < 0) {
    throw Error("S3 UpsampleConformerEncoder num_blocks must be non-negative");
  }
  if (up_num_blocks < 0) {
    throw Error("S3 UpsampleConformerEncoder up_num_blocks must be non-negative");
  }
  if (dropout_rate < 0.0 || dropout_rate >= 1.0) {
    throw Error("S3 UpsampleConformerEncoder dropout_rate must be in [0, 1)");
  }
  if (positional_dropout_rate < 0.0 || positional_dropout_rate >= 1.0) {
    throw Error("S3 UpsampleConformerEncoder positional_dropout_rate must be in [0, 1)");
  }
  if (attention_dropout_rate < 0.0 || attention_dropout_rate >= 1.0) {
    throw Error("S3 UpsampleConformerEncoder attention_dropout_rate must be in [0, 1)");
  }
  if (input_layer.empty()) {
    throw Error("S3 UpsampleConformerEncoder input_layer must not be empty");
  }
  if (pos_enc_layer_type.empty()) {
    throw Error("S3 UpsampleConformerEncoder pos_enc_layer_type must not be empty");
  }
  if (selfattention_layer_type.empty()) {
    throw Error("S3 UpsampleConformerEncoder selfattention_layer_type must not be empty");
  }
  if (activation_type.empty()) {
    throw Error("S3 UpsampleConformerEncoder activation_type must not be empty");
  }

  S3UpsampleConformerEncoderInfo info;
  info.input_size = input_size;
  info.output_size = output_size;
  info.attention_heads = attention_heads;
  info.linear_units = linear_units;
  info.num_blocks = num_blocks;
  info.up_num_blocks = up_num_blocks;
  info.dropout_rate = dropout_rate;
  info.positional_dropout_rate = positional_dropout_rate;
  info.attention_dropout_rate = attention_dropout_rate;
  info.normalize_before = normalize_before;
  info.input_layer = input_layer;
  info.pos_enc_layer_type = pos_enc_layer_type;
  info.selfattention_layer_type = selfattention_layer_type;
  info.activation_type = activation_type;
  info.static_chunk_size = 0;
  info.use_dynamic_chunk = false;
  info.use_dynamic_left_chunk = false;
  info.positionwise_conv_kernel_size = 1;
  info.macaron_style = macaron_style;
  info.use_cnn_module = use_cnn_module;
  info.cnn_module_kernel = 15;
  info.causal = false;
  info.cnn_module_norm = "batch_norm";
  info.key_bias = true;
  info.gradient_checkpointing = false;
  info.after_norm_eps = 1e-5;
  info.embed = s3_subsampling_module_info(input_layer, input_size, output_size,
                                          dropout_rate, pos_enc_layer_type,
                                          positional_dropout_rate);
  info.positional_encoding = info.embed.pos_enc;
  info.pre_lookahead = s3_pre_lookahead_layer_info(output_size, 3);
  const S3ConformerEncoderLayerInfo encoder_layer =
      s3_conformer_encoder_layer_info(output_size, selfattention_layer_type,
                                      linear_units, dropout_rate, activation_type,
                                      normalize_before, macaron_style, use_cnn_module,
                                      info.cnn_module_kernel, info.causal,
                                      info.cnn_module_norm, attention_heads,
                                      attention_dropout_rate, info.key_bias);
  info.encoders.assign(static_cast<size_t>(num_blocks), encoder_layer);
  info.upsample = s3_upsample1d_info(output_size, output_size, 2);
  info.up_embed = s3_subsampling_module_info(input_layer, input_size, output_size,
                                             dropout_rate, pos_enc_layer_type,
                                             positional_dropout_rate);
  info.up_positional_encoding = info.up_embed.pos_enc;
  info.up_encoders.assign(static_cast<size_t>(up_num_blocks), encoder_layer);
  return info;
}

S3UpsampleConformerEncoderForwardResult s3_upsample_conformer_encoder_forward(
    const S3UpsampleConformerEncoderInfo& info,
    const FloatTensorData& xs,
    const std::vector<int64_t>& xs_lens,
    const S3UpsampleConformerEncoderWeights& weights,
    int64_t decoding_chunk_size,
    int64_t num_decoding_left_chunks) {
  if (info.input_size <= 0 || info.output_size <= 0) {
    throw Error("S3 UpsampleConformerEncoder dimensions must be positive");
  }
  if (info.use_dynamic_chunk || info.use_dynamic_left_chunk || info.static_chunk_size != 0 ||
      decoding_chunk_size != 0 || num_decoding_left_chunks != -1) {
    throw Error("S3 UpsampleConformerEncoder forward currently supports full-context masks only");
  }
  if (xs.shape.size() != 3) {
    throw Error("S3 UpsampleConformerEncoder input rank must be 3");
  }
  const int64_t xs_count =
      checked_shape_count(xs.shape, "S3 UpsampleConformerEncoder input shape is too large");
  if (xs.values.size() != static_cast<size_t>(xs_count)) {
    throw Error("S3 UpsampleConformerEncoder input shape does not match values");
  }
  if (xs.shape.at(2) != info.input_size) {
    throw Error("S3 UpsampleConformerEncoder input feature count does not match layer");
  }
  const int64_t batch = xs.shape.at(0);
  const int64_t time = xs.shape.at(1);
  if (xs_lens.size() != static_cast<size_t>(batch)) {
    throw Error("S3 UpsampleConformerEncoder lengths size must match batch");
  }
  if (weights.encoders.size() != info.encoders.size() ||
      weights.up_encoders.size() != info.up_encoders.size()) {
    throw Error("S3 UpsampleConformerEncoder layer weight count must match topology");
  }

  const auto make_valid_mask =
      [](const std::vector<int64_t>& lengths, int64_t max_time, const char* owner) {
        if (max_time <= 0) {
          throw Error(std::string(owner) + " max_time must be positive");
        }
        FloatTensorData mask;
        mask.shape = {static_cast<int64_t>(lengths.size()), 1, max_time};
        mask.values.assign(static_cast<size_t>(mask.shape.at(0) * max_time), 0.0f);
        for (int64_t b = 0; b < mask.shape.at(0); ++b) {
          const int64_t length = lengths.at(static_cast<size_t>(b));
          if (length < 0 || length > max_time) {
            throw Error(std::string(owner) + " lengths must be in [0, max_time]");
          }
          for (int64_t t = 0; t < length; ++t) {
            mask.values.at(static_cast<size_t>(b * max_time + t)) = 1.0f;
          }
        }
        return mask;
      };

  FloatTensorData masks =
      make_valid_mask(xs_lens, time, "S3 UpsampleConformerEncoder input");
  S3SubsamplingModuleForwardResult embed =
      s3_subsampling_module_forward(info.embed, xs, masks, weights.embed);
  FloatTensorData hidden =
      s3_pre_lookahead_layer_forward(info.pre_lookahead, embed.output, weights.pre_lookahead);
  FloatTensorData chunk_masks = embed.mask;
  for (size_t i = 0; i < info.encoders.size(); ++i) {
    const S3ConformerEncoderLayerForwardResult layer =
        s3_conformer_encoder_layer_forward(info.encoders.at(i),
                                           hidden,
                                           chunk_masks,
                                           embed.pos_emb,
                                           weights.encoders.at(i));
    hidden = layer.output;
    chunk_masks = layer.mask;
  }

  FloatTensorData channels_first =
      matcha_time_channels_to_channels_time(hidden,
                                            info.output_size,
                                            "S3 UpsampleConformerEncoder upsample");
  const S3Upsample1DForwardResult upsample =
      s3_upsample1d_forward(info.upsample, channels_first, xs_lens, weights.upsample);
  hidden = matcha_channels_time_to_time_channels(upsample.output,
                                                 info.output_size,
                                                 "S3 UpsampleConformerEncoder upsample");

  masks = make_valid_mask(upsample.output_lengths,
                          hidden.shape.at(1),
                          "S3 UpsampleConformerEncoder upsample");
  S3SubsamplingModuleForwardResult up_embed =
      s3_subsampling_module_forward(info.up_embed, hidden, masks, weights.up_embed);
  hidden = up_embed.output;
  chunk_masks = up_embed.mask;
  for (size_t i = 0; i < info.up_encoders.size(); ++i) {
    const S3ConformerEncoderLayerForwardResult layer =
        s3_conformer_encoder_layer_forward(info.up_encoders.at(i),
                                           hidden,
                                           chunk_masks,
                                           up_embed.pos_emb,
                                           weights.up_encoders.at(i));
    hidden = layer.output;
    chunk_masks = layer.mask;
  }

  if (info.normalize_before) {
    hidden = matcha_layer_norm_last_dim(hidden,
                                        info.output_size,
                                        weights.after_norm_weight,
                                        weights.after_norm_bias,
                                        true,
                                        info.after_norm_eps,
                                        "S3 UpsampleConformerEncoder after_norm");
  } else if (!weights.after_norm_weight.empty() || !weights.after_norm_bias.empty()) {
    throw Error("S3 UpsampleConformerEncoder after_norm weights require normalize_before");
  }

  S3UpsampleConformerEncoderForwardResult result;
  result.output = std::move(hidden);
  result.mask = std::move(chunk_masks);
  result.output_lengths = upsample.output_lengths;
  return result;
}

S3UpsampleConformerEncoderWeights
s3_upsample_conformer_encoder_weights_from_state_dict(
    const S3UpsampleConformerEncoderInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.input_size <= 0 || info.output_size <= 0) {
    throw Error("S3 UpsampleConformerEncoder state_dict dimensions must be positive");
  }
  S3UpsampleConformerEncoderWeights weights;
  weights.embed =
      s3_subsampling_module_weights_from_state_dict(info.embed,
                                                    tensors,
                                                    prefix + "embed.");
  weights.pre_lookahead =
      s3_pre_lookahead_layer_weights_from_state_dict(
          info.pre_lookahead,
          tensors,
          prefix + "pre_lookahead_layer.");
  weights.encoders.reserve(info.encoders.size());
  for (size_t i = 0; i < info.encoders.size(); ++i) {
    weights.encoders.push_back(
        s3_conformer_encoder_layer_weights_from_state_dict(
            info.encoders.at(i),
            tensors,
            prefix + "encoders." + std::to_string(i) + "."));
  }
  weights.upsample =
      s3_upsample1d_weights_from_state_dict(info.upsample,
                                            tensors,
                                            prefix + "up_layer.");
  weights.up_embed =
      s3_subsampling_module_weights_from_state_dict(info.up_embed,
                                                    tensors,
                                                    prefix + "up_embed.");
  weights.up_encoders.reserve(info.up_encoders.size());
  for (size_t i = 0; i < info.up_encoders.size(); ++i) {
    weights.up_encoders.push_back(
        s3_conformer_encoder_layer_weights_from_state_dict(
            info.up_encoders.at(i),
            tensors,
            prefix + "up_encoders." + std::to_string(i) + "."));
  }
  if (info.normalize_before) {
    weights.after_norm_weight =
        require_named_tensor_values(tensors,
                                    prefix + "after_norm.weight",
                                    {info.output_size},
                                    "S3 UpsampleConformerEncoder after_norm");
    weights.after_norm_bias =
        require_named_tensor_values(tensors,
                                    prefix + "after_norm.bias",
                                    {info.output_size},
                                    "S3 UpsampleConformerEncoder after_norm");
  } else if (find_named_tensor(tensors, prefix + "after_norm.weight") != nullptr ||
             find_named_tensor(tensors, prefix + "after_norm.bias") != nullptr) {
    throw Error("S3 UpsampleConformerEncoder after_norm tensor present when normalize_before is disabled: " +
                prefix + "after_norm.weight");
  }
  return weights;
}

S3UpsampleConformerEncoderWeights
s3_upsample_conformer_encoder_weights_from_checkpoint(
    const S3UpsampleConformerEncoderInfo& info,
    const std::string& path,
    const std::string& prefix) {
  return s3_upsample_conformer_encoder_weights_from_state_dict(
      info, load_checkpoint_as_named_float_tensors(path), prefix);
}

S3ConditionalCFMInfo s3_conditional_cfm_info(bool meanflow,
                                             int64_t in_channels,
                                             int64_t n_spks,
                                             int64_t spk_emb_dim,
                                             int64_t estimator_out_channels) {
  if (in_channels <= 0) {
    throw Error("S3 ConditionalCFM in_channels must be positive");
  }
  if (n_spks < 0) {
    throw Error("S3 ConditionalCFM n_spks must be non-negative");
  }
  if (spk_emb_dim <= 0) {
    throw Error("S3 ConditionalCFM spk_emb_dim must be positive");
  }
  if (estimator_out_channels <= 0) {
    throw Error("S3 ConditionalCFM estimator_out_channels must be positive");
  }

  S3ConditionalCFMInfo info;
  info.meanflow = meanflow;
  info.in_channels = in_channels;
  info.n_feats = in_channels;
  info.n_spks = n_spks;
  info.spk_emb_dim = spk_emb_dim;
  info.effective_estimator_in_channels =
      n_spks > 0 ? checked_add_positive(in_channels, spk_emb_dim,
                                        "S3 ConditionalCFM estimator input is too large")
                 : in_channels;
  info.estimator_out_channels = estimator_out_channels;
  info.cfm_params = CFM_PARAMS();
  info.solver = info.cfm_params.solver;
  info.t_scheduler = info.cfm_params.t_scheduler;
  info.sigma_min = info.cfm_params.sigma_min;
  info.training_cfg_rate = info.cfm_params.training_cfg_rate;
  info.inference_cfg_rate = info.cfm_params.inference_cfg_rate;
  info.estimator_type = "ConditionalDecoder";
  info.estimator = s3_conditional_decoder_topology(info.effective_estimator_in_channels,
                                                   estimator_out_channels,
                                                   true,
                                                   {256},
                                                   0.0,
                                                   64,
                                                   4,
                                                   12,
                                                   8,
                                                   "gelu",
                                                   meanflow);
  info.forward_not_implemented_on_base_conditional = true;
  info.casts_inputs_to_estimator_dtype = true;
  info.duplicates_batch_for_cfg = true;
  info.cfg_batch_multiplier = 2;
  info.zero_initializes_cfg_buffers = true;
  info.unconditional_branch_zeros_mu_spks_cond = true;
  info.applies_classifier_free_guidance = true;
  info.cast_all_argument_names = {"x", "t_span", "mu", "mask", "spks", "cond"};
  info.cast_all_preserves_non_floating = true;
  info.cast_all_preserves_target_dtype = true;
  info.cast_all_casts_other_floating_to_estimator_dtype = true;
  info.solve_euler_cfg_buffer_names = {"x_in", "mask_in", "mu_in", "t_in",
                                       "spks_in", "cond_in", "r_in"};
  info.solve_euler_cfg_buffer_shapes = {"[2B, 80, T]", "[2B, 1, T]", "[2B, 80, T]",
                                        "[2B]", "[2B, 80]", "[2B, 80, T]", "[2B]"};
  info.solve_euler_both_half_inputs = {"x", "mask", "t", "r"};
  info.solve_euler_conditional_half_inputs = {"mu", "spks", "cond"};
  info.solve_euler_estimator_input_names = {"x", "mask", "mu", "t", "spks", "cond", "r"};
  info.solve_euler_avoids_concat_for_trt_memory_format = true;
  info.solve_euler_passes_r_only_for_meanflow = true;
  info.solve_euler_splits_estimator_output_by_batch = true;
  info.solve_euler_uses_cfg_formula = true;
  info.solve_euler_updates_sample_by_dt_dxdt = true;
  info.solve_euler_returns_original_input_dtype = true;
  info.compute_loss_samples_random_timestep = true;
  info.compute_loss_applies_cosine_scheduler = info.t_scheduler == "cosine";
  info.compute_loss_drops_conditions_by_training_cfg = info.training_cfg_rate > 0.0;
  info.compute_loss_uses_masked_mse = true;
  return info;
}

S3CausalConditionalCFMInfo s3_causal_conditional_cfm_info(bool meanflow,
                                                          int64_t in_channels,
                                                          int64_t n_spks,
                                                          int64_t spk_emb_dim) {
  if (in_channels <= 0) {
    throw Error("S3 CausalConditionalCFM in_channels must be positive");
  }
  if (n_spks < 0) {
    throw Error("S3 CausalConditionalCFM n_spks must be non-negative");
  }
  if (spk_emb_dim <= 0) {
    throw Error("S3 CausalConditionalCFM spk_emb_dim must be positive");
  }

  S3CausalConditionalCFMInfo info;
  info.in_channels = in_channels;
  info.n_spks = n_spks;
  info.spk_emb_dim = spk_emb_dim;
  info.conditional = s3_conditional_cfm_info(meanflow, in_channels, n_spks, spk_emb_dim, 80);
  info.effective_estimator_in_channels = info.conditional.effective_estimator_in_channels;
  info.cfm_params = info.conditional.cfm_params;
  info.estimator_type = info.conditional.estimator_type;
  info.estimator = info.conditional.estimator;
  info.rand_noise_cache_disabled = true;
  info.cosine_scheduler_disabled_for_meanflow = true;
  info.cfg_used_when_not_meanflow = true;
  info.basic_euler_used_for_meanflow = true;
  info.supports_noised_mels = true;
  info.noised_mels_overwrite_tail_noise = true;
  info.returns_sample_and_empty_cache = true;
  info.basic_euler_estimator_input_names = {"x", "mask", "mu", "t", "spks", "cond", "r"};
  info.basic_euler_uses_single_batch_without_cfg = true;
  info.basic_euler_passes_r_to_estimator = true;
  info.basic_euler_updates_sample_by_dt_dxdt = true;
  info.basic_euler_returns_original_input_dtype = true;
  return info;
}

namespace {

void validate_cfm_rank3_tensor(const FloatTensorData& tensor, const char* owner) {
  if (tensor.shape.size() != 3) {
    throw Error(std::string(owner) + " tensor must have rank 3");
  }
  const int64_t count =
      checked_shape_count(tensor.shape, "S3 CausalConditionalCFM tensor shape is too large");
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
}

void validate_cfm_rank2_tensor(const FloatTensorData& tensor, const char* owner) {
  if (tensor.shape.size() != 2) {
    throw Error(std::string(owner) + " tensor must have rank 2");
  }
  const int64_t count =
      checked_shape_count(tensor.shape, "S3 CausalConditionalCFM tensor shape is too large");
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
}

void require_cfm_rank3_shape(const FloatTensorData& tensor,
                             int64_t batch,
                             int64_t channels,
                             int64_t frames,
                             const char* owner) {
  validate_cfm_rank3_tensor(tensor, owner);
  if (tensor.shape.at(0) != batch || tensor.shape.at(1) != channels ||
      tensor.shape.at(2) != frames) {
    throw Error(std::string(owner) + " tensor shape must match CFM sample shape");
  }
}

FloatTensorData make_cfm_rank3_zeros(int64_t batch,
                                     int64_t channels,
                                     int64_t frames,
                                     const char* owner) {
  if (batch <= 0 || channels <= 0 || frames <= 0) {
    throw Error(std::string(owner) + " dimensions must be positive");
  }
  const int64_t count = checked_mul_positive(
      checked_mul_positive(batch, channels, "S3 CausalConditionalCFM shape is too large"),
      frames,
      "S3 CausalConditionalCFM shape is too large");
  FloatTensorData output;
  output.shape = {batch, channels, frames};
  output.values.assign(static_cast<size_t>(count), 0.0f);
  return output;
}

FloatTensorData make_cfm_rank2_zeros(int64_t batch,
                                     int64_t channels,
                                     const char* owner) {
  if (batch <= 0 || channels <= 0) {
    throw Error(std::string(owner) + " dimensions must be positive");
  }
  const int64_t count =
      checked_mul_positive(batch, channels, "S3 CausalConditionalCFM shape is too large");
  FloatTensorData output;
  output.shape = {batch, channels};
  output.values.assign(static_cast<size_t>(count), 0.0f);
  return output;
}

void copy_cfm_rank3_batch(const FloatTensorData& src,
                          FloatTensorData& dst,
                          int64_t dst_batch_offset) {
  const int64_t batch = src.shape.at(0);
  const int64_t channels = src.shape.at(1);
  const int64_t frames = src.shape.at(2);
  if (dst.shape.size() != 3 || dst.shape.at(1) != channels ||
      dst.shape.at(2) != frames || dst.shape.at(0) < dst_batch_offset + batch) {
    throw Error("S3 CausalConditionalCFM rank-3 copy shape mismatch");
  }
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < frames; ++t) {
        const size_t src_index =
            static_cast<size_t>((b * channels + c) * frames + t);
        const size_t dst_index =
            static_cast<size_t>(((dst_batch_offset + b) * channels + c) * frames + t);
        dst.values.at(dst_index) = src.values.at(src_index);
      }
    }
  }
}

void copy_cfm_rank2_batch(const FloatTensorData& src,
                          FloatTensorData& dst,
                          int64_t dst_batch_offset) {
  const int64_t batch = src.shape.at(0);
  const int64_t channels = src.shape.at(1);
  if (dst.shape.size() != 2 || dst.shape.at(1) != channels ||
      dst.shape.at(0) < dst_batch_offset + batch) {
    throw Error("S3 CausalConditionalCFM rank-2 copy shape mismatch");
  }
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      dst.values.at(static_cast<size_t>((dst_batch_offset + b) * channels + c)) =
          src.values.at(static_cast<size_t>(b * channels + c));
    }
  }
}

FloatTensorData make_cfm_cfg_rank3_input(const FloatTensorData& input,
                                         bool copy_unconditional_half,
                                         const char* owner) {
  const int64_t batch = input.shape.at(0);
  FloatTensorData output =
      make_cfm_rank3_zeros(checked_mul_positive(2,
                                                batch,
                                                "S3 CausalConditionalCFM batch is too large"),
                           input.shape.at(1),
                           input.shape.at(2),
                           owner);
  copy_cfm_rank3_batch(input, output, 0);
  if (copy_unconditional_half) {
    copy_cfm_rank3_batch(input, output, batch);
  }
  return output;
}

FloatTensorData make_cfm_cfg_rank2_input(const FloatTensorData& input,
                                         const char* owner) {
  const int64_t batch = input.shape.at(0);
  FloatTensorData output =
      make_cfm_rank2_zeros(checked_mul_positive(2,
                                                batch,
                                                "S3 CausalConditionalCFM batch is too large"),
                           input.shape.at(1),
                           owner);
  copy_cfm_rank2_batch(input, output, 0);
  return output;
}

std::vector<float> make_cfm_repeated_time(int64_t batch, float value) {
  if (batch <= 0) {
    throw Error("S3 CausalConditionalCFM timestep batch must be positive");
  }
  return std::vector<float>(static_cast<size_t>(batch), value);
}

void overwrite_cfm_noise_tail(FloatTensorData& sample,
                              const FloatTensorData& noised_mels) {
  validate_cfm_rank3_tensor(noised_mels, "S3 CausalConditionalCFM noised_mels");
  const int64_t batch = sample.shape.at(0);
  const int64_t channels = sample.shape.at(1);
  const int64_t frames = sample.shape.at(2);
  if (noised_mels.shape.at(0) != batch || noised_mels.shape.at(1) != channels) {
    throw Error("S3 CausalConditionalCFM noised_mels batch/channel must match mu");
  }
  const int64_t noised_frames = noised_mels.shape.at(2);
  if (noised_frames > frames) {
    throw Error("S3 CausalConditionalCFM noised_mels time must not exceed mu time");
  }
  const int64_t prompt_len = frames - noised_frames;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < noised_frames; ++t) {
        const size_t src_index =
            static_cast<size_t>((b * channels + c) * noised_frames + t);
        const size_t dst_index =
            static_cast<size_t>((b * channels + c) * frames + prompt_len + t);
        sample.values.at(dst_index) = noised_mels.values.at(src_index);
      }
    }
  }
}

void validate_cfm_decoder_output_shape(const FloatTensorData& output,
                                       int64_t batch,
                                       int64_t channels,
                                       int64_t frames,
                                       const char* owner) {
  require_cfm_rank3_shape(output, batch, channels, frames, owner);
}

}  // namespace

S3CausalConditionalCFMForwardResult s3_causal_conditional_cfm_forward(
    const S3CausalConditionalCFMInfo& info,
    const FloatTensorData& mu,
    const FloatTensorData& mask,
    int64_t n_timesteps,
    const S3ConditionalDecoderWeights& weights,
    const FloatTensorData& initial_noise,
    const FloatTensorData* speaker_embeddings,
    const FloatTensorData* cond,
    const FloatTensorData* noised_mels,
    bool meanflow) {
  if (n_timesteps <= 0) {
    throw Error("S3 CausalConditionalCFM n_timesteps must be positive");
  }
  if (info.cfm_params.solver != "euler" || info.conditional.solver != "euler") {
    throw Error("S3 CausalConditionalCFM only supports Euler solver");
  }
  validate_cfm_rank3_tensor(mu, "S3 CausalConditionalCFM mu");
  const int64_t batch = mu.shape.at(0);
  const int64_t channels = mu.shape.at(1);
  const int64_t frames = mu.shape.at(2);
  if (info.estimator.out_channels != channels ||
      info.conditional.estimator_out_channels != channels) {
    throw Error("S3 CausalConditionalCFM estimator output channels must match mu");
  }
  if (info.estimator.meanflow != meanflow) {
    throw Error("S3 CausalConditionalCFM meanflow flag must match estimator topology");
  }

  require_cfm_rank3_shape(initial_noise,
                          batch,
                          channels,
                          frames,
                          "S3 CausalConditionalCFM initial_noise");
  validate_cfm_rank3_tensor(mask, "S3 CausalConditionalCFM mask");
  if (mask.shape.at(0) != batch || mask.shape.at(1) != 1 ||
      mask.shape.at(2) != frames) {
    throw Error("S3 CausalConditionalCFM mask shape must be [B, 1, T]");
  }

  const bool uses_speaker = info.n_spks > 0;
  if (uses_speaker) {
    if (speaker_embeddings == nullptr) {
      throw Error("S3 CausalConditionalCFM speaker embeddings are required");
    }
    validate_cfm_rank2_tensor(*speaker_embeddings,
                              "S3 CausalConditionalCFM speaker embeddings");
    if (speaker_embeddings->shape.at(0) != batch ||
        speaker_embeddings->shape.at(1) != info.spk_emb_dim) {
      throw Error("S3 CausalConditionalCFM speaker embedding shape must be [B, spk_emb_dim]");
    }
  } else if (speaker_embeddings != nullptr) {
    throw Error("S3 CausalConditionalCFM speaker embeddings require n_spks > 0");
  }

  const int64_t speaker_channels = uses_speaker ? info.spk_emb_dim : 0;
  const int64_t base_input_channels =
      checked_add_positive(checked_mul_positive(2,
                                                channels,
                                                "S3 CausalConditionalCFM channel count is too large"),
                           speaker_channels,
                           "S3 CausalConditionalCFM channel count is too large");
  if (info.estimator.in_channels < base_input_channels) {
    throw Error("S3 CausalConditionalCFM estimator input channels are too small");
  }
  const int64_t cond_channels = info.estimator.in_channels - base_input_channels;
  if (cond_channels > 0) {
    if (cond == nullptr) {
      throw Error("S3 CausalConditionalCFM cond tensor is required by estimator topology");
    }
    require_cfm_rank3_shape(*cond,
                            batch,
                            cond_channels,
                            frames,
                            "S3 CausalConditionalCFM cond");
  } else if (cond != nullptr) {
    throw Error("S3 CausalConditionalCFM cond tensor is not accepted by estimator topology");
  }

  FloatTensorData sample = initial_noise;
  if (noised_mels != nullptr) {
    overwrite_cfm_noise_tail(sample, *noised_mels);
  }

  const std::string scheduler = meanflow ? "linear" : info.conditional.t_scheduler;
  const std::vector<float> t_span = cfm_t_span(n_timesteps, scheduler);

  if (meanflow) {
    for (int64_t step = 0; step < n_timesteps; ++step) {
      const float t = t_span.at(static_cast<size_t>(step));
      const float r = t_span.at(static_cast<size_t>(step + 1));
      const std::vector<float> timesteps = make_cfm_repeated_time(batch, t);
      const std::vector<float> end_timesteps = make_cfm_repeated_time(batch, r);
      const S3ConditionalDecoderForwardResult decoder =
          s3_conditional_decoder_forward_impl(info.estimator,
                                              sample,
                                              mask,
                                              mu,
                                              timesteps,
                                              weights,
                                              speaker_embeddings,
                                              cond,
                                              &end_timesteps,
                                              false);
      validate_cfm_decoder_output_shape(decoder.output,
                                        batch,
                                        channels,
                                        frames,
                                        "S3 CausalConditionalCFM decoder output");
      sample.values = cfm_euler_step(sample.values,
                                     decoder.output.values,
                                     static_cast<double>(r) - static_cast<double>(t));
    }
  } else {
    const double cfg_rate = info.conditional.inference_cfg_rate;
    for (int64_t step = 0; step < n_timesteps; ++step) {
      const float t = t_span.at(static_cast<size_t>(step));
      const float r = t_span.at(static_cast<size_t>(step + 1));
      const int64_t cfg_batch =
          checked_mul_positive(2, batch, "S3 CausalConditionalCFM batch is too large");
      const FloatTensorData x_in =
          make_cfm_cfg_rank3_input(sample, true, "S3 CausalConditionalCFM x_in");
      const FloatTensorData mask_in =
          make_cfm_cfg_rank3_input(mask, true, "S3 CausalConditionalCFM mask_in");
      const FloatTensorData mu_in =
          make_cfm_cfg_rank3_input(mu, false, "S3 CausalConditionalCFM mu_in");
      FloatTensorData speaker_in;
      const FloatTensorData* speaker_ptr = nullptr;
      if (speaker_embeddings != nullptr) {
        speaker_in =
            make_cfm_cfg_rank2_input(*speaker_embeddings,
                                     "S3 CausalConditionalCFM spks_in");
        speaker_ptr = &speaker_in;
      }
      FloatTensorData cond_in;
      const FloatTensorData* cond_ptr = nullptr;
      if (cond != nullptr) {
        cond_in = make_cfm_cfg_rank3_input(*cond,
                                           false,
                                           "S3 CausalConditionalCFM cond_in");
        cond_ptr = &cond_in;
      }
      const std::vector<float> timesteps = make_cfm_repeated_time(cfg_batch, t);
      const S3ConditionalDecoderForwardResult decoder =
          s3_conditional_decoder_forward_impl(info.estimator,
                                              x_in,
                                              mask_in,
                                              mu_in,
                                              timesteps,
                                              weights,
                                              speaker_ptr,
                                              cond_ptr,
                                              nullptr,
                                              false);
      validate_cfm_decoder_output_shape(decoder.output,
                                        cfg_batch,
                                        channels,
                                        frames,
                                        "S3 CausalConditionalCFM CFG decoder output");

      std::vector<float> guided(sample.values.size(), 0.0f);
      const int64_t per_batch =
          checked_mul_positive(channels,
                               frames,
                               "S3 CausalConditionalCFM sample shape is too large");
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t i = 0; i < per_batch; ++i) {
          const size_t sample_index = static_cast<size_t>(b * per_batch + i);
          const float dxdt = decoder.output.values.at(sample_index);
          const float cfg_dxdt =
              decoder.output.values.at(static_cast<size_t>((batch + b) * per_batch + i));
          guided.at(sample_index) =
              static_cast<float>(((1.0 + cfg_rate) * static_cast<double>(dxdt)) -
                                 (cfg_rate * static_cast<double>(cfg_dxdt)));
        }
      }
      sample.values = cfm_euler_step(sample.values,
                                     guided,
                                     static_cast<double>(r) - static_cast<double>(t));
    }
  }

  S3CausalConditionalCFMForwardResult result;
  result.sample = std::move(sample);
  result.flow_cache.shape = {batch, channels, 0, 2};
  result.flow_cache.values.clear();
  return result;
}

S3CausalMaskedDiffWithXvecInfo s3_causal_masked_diff_with_xvec_info(
    bool meanflow,
    int64_t input_size,
    int64_t output_size,
    int64_t spk_embed_dim,
    int64_t vocab_size,
    const std::string& output_type,
    int64_t input_frame_rate,
    bool only_mask_loss,
    int64_t token_mel_ratio,
    int64_t pre_lookahead_len) {
  if (input_size <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec input_size must be positive");
  }
  if (output_size <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec output_size must be positive");
  }
  if (spk_embed_dim <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec spk_embed_dim must be positive");
  }
  if (vocab_size <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec vocab_size must be positive");
  }
  if (output_type.empty()) {
    throw Error("S3 CausalMaskedDiffWithXvec output_type must not be empty");
  }
  if (input_frame_rate <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec input_frame_rate must be positive");
  }
  if (token_mel_ratio <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec token_mel_ratio must be positive");
  }
  if (pre_lookahead_len < 0) {
    throw Error("S3 CausalMaskedDiffWithXvec pre_lookahead_len must be non-negative");
  }

  S3CausalMaskedDiffWithXvecInfo info;
  info.input_size = input_size;
  info.output_size = output_size;
  info.spk_embed_dim = spk_embed_dim;
  info.output_type = output_type;
  info.vocab_size = vocab_size;
  info.input_frame_rate = input_frame_rate;
  info.only_mask_loss = only_mask_loss;
  info.token_mel_ratio = token_mel_ratio;
  info.pre_lookahead_len = pre_lookahead_len;
  info.input_embedding = s3_embedding_info(vocab_size, input_size);
  info.spk_embed_affine_layer = s3_linear_layer_info(spk_embed_dim, output_size);
  info.encoder = s3_upsample_conformer_encoder_info(input_size, input_size);
  info.encoder_proj = s3_linear_layer_info(info.encoder.output_size, output_size);
  info.decoder = s3_causal_conditional_cfm_info(meanflow, 240, 1, output_size);
  info.compute_loss_normalizes_embedding = true;
  info.compute_loss_masks_token_embedding = true;
  info.compute_loss_randomly_conditions_prefix = true;
  info.compute_loss_condition_probability = 0.5;
  info.compute_loss_max_condition_fraction = 0.3;
  info.compute_loss_uses_encoder_lengths_sum_for_mask = true;
  info.compute_loss_transposes_encoder_output_to_decoder_mu = true;
  info.compute_loss_passes_conditions_to_decoder = true;
  info.inference_normalizes_embedding = true;
  info.inference_repeats_prompt_inputs_to_batch = true;
  info.inference_repeats_embedding_to_batch = true;
  info.inference_concatenates_prompt_tokens_before_tokens = true;
  info.inference_masks_input_embedding_by_token_lengths = true;
  info.inference_logs_out_of_range_tokens = true;
  info.inference_trims_pre_lookahead_when_not_finalized = true;
  info.finalize_false_trim_frames =
      pre_lookahead_len == 0
          ? 0
          : checked_mul_positive(pre_lookahead_len, token_mel_ratio,
                                 "S3 CausalMaskedDiffWithXvec trim length is too large");
  info.inference_splits_prompt_and_generated_mel_lengths = true;
  info.inference_builds_prompt_condition_prefix = true;
  info.inference_transposes_conditions_to_channels_first = true;
  info.inference_repeats_mask_to_batch_when_needed = true;
  info.inference_passes_noised_mels_to_decoder = true;
  info.inference_passes_meanflow_to_decoder = true;
  info.inference_slices_prompt_frames_from_output = true;
  info.inference_returns_feature_and_empty_cache = true;
  return info;
}

S3CausalMaskedDiffWithXvecWeights
s3_causal_masked_diff_with_xvec_weights_from_state_dict(
    const S3CausalMaskedDiffWithXvecInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  if (info.input_size <= 0 || info.output_size <= 0 ||
      info.spk_embed_dim <= 0 || info.vocab_size <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec state_dict dimensions must be positive");
  }
  if (info.decoder.estimator_type != "ConditionalDecoder") {
    throw Error("S3 CausalMaskedDiffWithXvec state_dict loader currently supports ConditionalDecoder estimators only");
  }

  S3CausalMaskedDiffWithXvecWeights weights;
  weights.input_embedding_weight =
      require_named_tensor_values(tensors,
                                  prefix + "input_embedding.weight",
                                  {info.vocab_size, info.input_size},
                                  "S3 CausalMaskedDiffWithXvec input_embedding");
  const S3LinearStateDictWeights speaker =
      s3_linear_weights_from_state_dict(info.spk_embed_affine_layer,
                                        tensors,
                                        prefix + "spk_embed_affine_layer.",
                                        "S3 CausalMaskedDiffWithXvec speaker affine");
  weights.spk_embed_affine_weight = speaker.weight;
  weights.spk_embed_affine_bias = speaker.bias;
  weights.encoder =
      s3_upsample_conformer_encoder_weights_from_state_dict(info.encoder,
                                                            tensors,
                                                            prefix + "encoder.");
  const S3LinearStateDictWeights encoder_proj =
      s3_linear_weights_from_state_dict(info.encoder_proj,
                                        tensors,
                                        prefix + "encoder_proj.",
                                        "S3 CausalMaskedDiffWithXvec encoder_proj");
  weights.encoder_proj_weight = encoder_proj.weight;
  weights.encoder_proj_bias = encoder_proj.bias;
  weights.decoder =
      s3_conditional_decoder_weights_from_state_dict(info.decoder.estimator,
                                                     tensors,
                                                     prefix + "decoder.estimator.");
  return weights;
}

S3CausalMaskedDiffWithXvecWeights
s3_causal_masked_diff_with_xvec_weights_from_checkpoint(
    const S3CausalMaskedDiffWithXvecInfo& info,
    const std::string& path,
    const std::string& prefix) {
  return s3_causal_masked_diff_with_xvec_weights_from_state_dict(
      info, load_checkpoint_as_named_float_tensors(path), prefix);
}

S3CausalMaskedDiffWithXvecPreparedInference
s3_causal_masked_diff_with_xvec_prepare_inference(
    const S3CausalMaskedDiffWithXvecInfo& info,
    const std::vector<int64_t>& token,
    int64_t token_time,
    const std::vector<int64_t>& token_lengths,
    const std::vector<int64_t>& prompt_token,
    int64_t prompt_token_time,
    const std::vector<int64_t>& prompt_token_lengths,
    const FloatTensorData& prompt_feat,
    const FloatTensorData& speaker_embedding,
    const S3CausalMaskedDiffWithXvecWeights& weights,
    bool finalize) {
  if (info.input_size <= 0 || info.output_size <= 0 || info.spk_embed_dim <= 0 ||
      info.vocab_size <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec dimensions must be positive");
  }
  if (token_time <= 0 || prompt_token_time <= 0) {
    throw Error("S3 CausalMaskedDiffWithXvec token times must be positive");
  }
  if (token_lengths.empty()) {
    throw Error("S3 CausalMaskedDiffWithXvec token lengths must not be empty");
  }
  const int64_t batch = static_cast<int64_t>(token_lengths.size());
  if (token.size() != static_cast<size_t>(batch * token_time)) {
    throw Error("S3 CausalMaskedDiffWithXvec token size must match batch/time");
  }
  if (prompt_token.size() % static_cast<size_t>(prompt_token_time) != 0) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt token size must match time");
  }
  const int64_t prompt_batch =
      static_cast<int64_t>(prompt_token.size() / static_cast<size_t>(prompt_token_time));
  if (prompt_batch != 1 && prompt_batch != batch) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt token batch must be 1 or match token batch");
  }
  if (prompt_token_lengths.size() != 1 &&
      prompt_token_lengths.size() != static_cast<size_t>(batch)) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt lengths batch must be 1 or match token batch");
  }
  if (prompt_feat.shape.size() != 3) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt_feat rank must be 3");
  }
  const int64_t prompt_feat_count =
      checked_shape_count(prompt_feat.shape,
                          "S3 CausalMaskedDiffWithXvec prompt_feat shape is too large");
  if (prompt_feat.values.size() != static_cast<size_t>(prompt_feat_count)) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt_feat shape does not match values");
  }
  if (prompt_feat.shape.at(0) != 1 && prompt_feat.shape.at(0) != batch) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt_feat batch must be 1 or match token batch");
  }
  if (prompt_feat.shape.at(2) != info.output_size) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt_feat feature count must match output size");
  }
  if (speaker_embedding.shape.size() != 2) {
    throw Error("S3 CausalMaskedDiffWithXvec speaker embedding rank must be 2");
  }
  const int64_t speaker_count =
      checked_shape_count(speaker_embedding.shape,
                          "S3 CausalMaskedDiffWithXvec speaker shape is too large");
  if (speaker_embedding.values.size() != static_cast<size_t>(speaker_count)) {
    throw Error("S3 CausalMaskedDiffWithXvec speaker embedding shape does not match values");
  }
  if (speaker_embedding.shape.at(0) != 1 && speaker_embedding.shape.at(0) != batch) {
    throw Error("S3 CausalMaskedDiffWithXvec speaker batch must be 1 or match token batch");
  }
  if (speaker_embedding.shape.at(1) != info.spk_embed_dim) {
    throw Error("S3 CausalMaskedDiffWithXvec speaker feature count must match layer");
  }
  if (weights.input_embedding_weight.size() !=
      static_cast<size_t>(info.vocab_size * info.input_size)) {
    throw Error("S3 CausalMaskedDiffWithXvec input embedding weight size does not match layer");
  }

  FloatTensorData normalized_speaker;
  normalized_speaker.shape = {batch, info.spk_embed_dim};
  normalized_speaker.values.assign(static_cast<size_t>(batch * info.spk_embed_dim), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t src_b = speaker_embedding.shape.at(0) == 1 ? 0 : b;
    double norm = 0.0;
    for (int64_t c = 0; c < info.spk_embed_dim; ++c) {
      const float value =
          speaker_embedding.values.at(static_cast<size_t>(src_b * info.spk_embed_dim + c));
      norm += static_cast<double>(value) * static_cast<double>(value);
    }
    if (norm <= 0.0) {
      throw Error("S3 CausalMaskedDiffWithXvec speaker embedding norm is zero");
    }
    const double inv_norm = 1.0 / std::sqrt(norm);
    for (int64_t c = 0; c < info.spk_embed_dim; ++c) {
      normalized_speaker.values.at(static_cast<size_t>(b * info.spk_embed_dim + c)) =
          static_cast<float>(
              static_cast<double>(speaker_embedding.values.at(
                  static_cast<size_t>(src_b * info.spk_embed_dim + c))) *
              inv_norm);
    }
  }
  FloatTensorData projected_speaker =
      matcha_linear_rank2(normalized_speaker,
                          info.spk_embed_dim,
                          info.output_size,
                          weights.spk_embed_affine_weight,
                          &weights.spk_embed_affine_bias,
                          "S3 CausalMaskedDiffWithXvec speaker affine");

  const int64_t combined_time =
      checked_add_positive(prompt_token_time,
                           token_time,
                           "S3 CausalMaskedDiffWithXvec combined token time is too large");
  std::vector<int64_t> combined_lengths(static_cast<size_t>(batch), 0);
  FloatTensorData embedded_tokens;
  embedded_tokens.shape = {batch, combined_time, info.input_size};
  embedded_tokens.values.assign(static_cast<size_t>(batch * combined_time * info.input_size),
                                0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t prompt_b = prompt_batch == 1 ? 0 : b;
    const int64_t prompt_length =
        prompt_token_lengths.at(prompt_token_lengths.size() == 1 ? 0 : static_cast<size_t>(b));
    const int64_t token_length = token_lengths.at(static_cast<size_t>(b));
    if (prompt_length < 0 || prompt_length > prompt_token_time ||
        token_length < 0 || token_length > token_time) {
      throw Error("S3 CausalMaskedDiffWithXvec token lengths must be within time bounds");
    }
    combined_lengths.at(static_cast<size_t>(b)) =
        checked_add_positive(prompt_length,
                             token_length,
                             "S3 CausalMaskedDiffWithXvec combined token length is too large");
    for (int64_t t = 0; t < combined_time; ++t) {
      int64_t token_id = 0;
      if (t < prompt_token_time) {
        token_id =
            prompt_token.at(static_cast<size_t>(prompt_b * prompt_token_time + t));
      } else {
        token_id = token.at(static_cast<size_t>(b * token_time +
                                                (t - prompt_token_time)));
      }
      if (token_id < 0 || token_id >= info.vocab_size) {
        throw Error("S3 CausalMaskedDiffWithXvec token id out of range");
      }
      if (t >= combined_lengths.at(static_cast<size_t>(b))) {
        continue;
      }
      for (int64_t c = 0; c < info.input_size; ++c) {
        embedded_tokens.values.at(static_cast<size_t>((b * combined_time + t) *
                                                         info.input_size +
                                                     c)) =
            weights.input_embedding_weight.at(static_cast<size_t>(token_id *
                                                                      info.input_size +
                                                                  c));
      }
    }
  }

  S3UpsampleConformerEncoderForwardResult encoder =
      s3_upsample_conformer_encoder_forward(info.encoder,
                                            embedded_tokens,
                                            combined_lengths,
                                            weights.encoder);
  FloatTensorData encoded = encoder.output;
  std::vector<int64_t> encoded_lengths = encoder.output_lengths;
  if (!finalize && info.finalize_false_trim_frames > 0) {
    if (info.finalize_false_trim_frames >= encoded.shape.at(1)) {
      throw Error("S3 CausalMaskedDiffWithXvec finalize trim exceeds encoded time");
    }
    const int64_t trimmed_time = encoded.shape.at(1) - info.finalize_false_trim_frames;
    FloatTensorData trimmed;
    trimmed.shape = {encoded.shape.at(0), trimmed_time, encoded.shape.at(2)};
    trimmed.values.assign(static_cast<size_t>(trimmed.shape.at(0) *
                                              trimmed.shape.at(1) *
                                              trimmed.shape.at(2)),
                          0.0f);
    for (int64_t b = 0; b < trimmed.shape.at(0); ++b) {
      for (int64_t t = 0; t < trimmed_time; ++t) {
        for (int64_t c = 0; c < trimmed.shape.at(2); ++c) {
          trimmed.values.at(static_cast<size_t>((b * trimmed_time + t) *
                                                   trimmed.shape.at(2) +
                                               c)) =
              encoded.values.at(static_cast<size_t>((b * encoded.shape.at(1) + t) *
                                                       encoded.shape.at(2) +
                                                   c));
        }
      }
    }
    encoded = std::move(trimmed);
    for (int64_t& length : encoded_lengths) {
      length = std::max<int64_t>(0, length - info.finalize_false_trim_frames);
    }
  }

  FloatTensorData projected_encoder =
      matcha_linear_last_dim(encoded,
                             info.encoder.output_size,
                             info.output_size,
                             weights.encoder_proj_weight,
                             weights.encoder_proj_bias,
                             "S3 CausalMaskedDiffWithXvec encoder_proj");
  const int64_t encoded_time = projected_encoder.shape.at(1);
  const int64_t prompt_frames = prompt_feat.shape.at(1);
  if (prompt_frames > encoded_time) {
    throw Error("S3 CausalMaskedDiffWithXvec prompt frames exceed encoded time");
  }
  const int64_t generated_frames = encoded_time - prompt_frames;

  FloatTensorData cond;
  cond.shape = {batch, info.output_size, encoded_time};
  cond.values.assign(static_cast<size_t>(batch * info.output_size * encoded_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t prompt_b = prompt_feat.shape.at(0) == 1 ? 0 : b;
    for (int64_t t = 0; t < prompt_frames; ++t) {
      for (int64_t c = 0; c < info.output_size; ++c) {
        cond.values.at(static_cast<size_t>((b * info.output_size + c) *
                                               encoded_time +
                                           t)) =
            prompt_feat.values.at(static_cast<size_t>((prompt_b * prompt_frames + t) *
                                                         info.output_size +
                                                     c));
      }
    }
  }

  FloatTensorData mask;
  mask.shape = {batch, 1, encoded_time};
  mask.values.assign(static_cast<size_t>(batch * encoded_time), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    if (encoded_lengths.at(static_cast<size_t>(b)) > encoded_time) {
      throw Error("S3 CausalMaskedDiffWithXvec encoded length exceeds encoded time");
    }
    for (int64_t t = 0; t < encoded_lengths.at(static_cast<size_t>(b)); ++t) {
      mask.values.at(static_cast<size_t>(b * encoded_time + t)) = 1.0f;
    }
  }

  S3CausalMaskedDiffWithXvecPreparedInference result;
  result.mu = matcha_time_channels_to_channels_time(projected_encoder,
                                                    info.output_size,
                                                    "S3 CausalMaskedDiffWithXvec mu");
  result.mask = std::move(mask);
  result.speaker_embedding = std::move(projected_speaker);
  result.cond = std::move(cond);
  result.encoded_lengths = std::move(encoded_lengths);
  result.prompt_frames = prompt_frames;
  result.generated_frames = generated_frames;
  return result;
}

S3CausalMaskedDiffWithXvecInferenceResult
s3_causal_masked_diff_with_xvec_inference(
    const S3CausalMaskedDiffWithXvecInfo& info,
    const std::vector<int64_t>& token,
    int64_t token_time,
    const std::vector<int64_t>& token_lengths,
    const std::vector<int64_t>& prompt_token,
    int64_t prompt_token_time,
    const std::vector<int64_t>& prompt_token_lengths,
    const FloatTensorData& prompt_feat,
    const FloatTensorData& speaker_embedding,
    const S3CausalMaskedDiffWithXvecWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize,
    int64_t n_timesteps,
    const FloatTensorData* noised_mels,
    bool meanflow) {
  S3CausalMaskedDiffWithXvecPreparedInference prepared =
      s3_causal_masked_diff_with_xvec_prepare_inference(info,
                                                        token,
                                                        token_time,
                                                        token_lengths,
                                                        prompt_token,
                                                        prompt_token_time,
                                                        prompt_token_lengths,
                                                        prompt_feat,
                                                        speaker_embedding,
                                                        weights,
                                                        finalize);
  S3CausalConditionalCFMForwardResult decoded =
      s3_causal_conditional_cfm_forward(info.decoder,
                                        prepared.mu,
                                        prepared.mask,
                                        n_timesteps,
                                        weights.decoder,
                                        initial_noise,
                                        &prepared.speaker_embedding,
                                        &prepared.cond,
                                        noised_mels,
                                        meanflow);
  if (decoded.sample.shape.size() != 3) {
    throw Error("S3 CausalMaskedDiffWithXvec decoder sample rank must be 3");
  }
  if (decoded.sample.shape.at(0) != prepared.mu.shape.at(0) ||
      decoded.sample.shape.at(1) != info.output_size ||
      decoded.sample.shape.at(2) != prepared.mu.shape.at(2)) {
    throw Error("S3 CausalMaskedDiffWithXvec decoder sample shape must match mu");
  }
  if (prepared.prompt_frames + prepared.generated_frames != decoded.sample.shape.at(2)) {
    throw Error("S3 CausalMaskedDiffWithXvec generated frame accounting mismatch");
  }

  const int64_t batch = decoded.sample.shape.at(0);
  const int64_t channels = decoded.sample.shape.at(1);
  const int64_t total_time = decoded.sample.shape.at(2);
  FloatTensorData feature;
  feature.shape = {batch, channels, prepared.generated_frames};
  feature.values.assign(static_cast<size_t>(batch * channels *
                                            prepared.generated_frames),
                        0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      for (int64_t t = 0; t < prepared.generated_frames; ++t) {
        feature.values.at(static_cast<size_t>((b * channels + c) *
                                              prepared.generated_frames +
                                              t)) =
            decoded.sample.values.at(static_cast<size_t>((b * channels + c) *
                                                         total_time +
                                                         prepared.prompt_frames +
                                                         t));
      }
    }
  }

  S3CausalMaskedDiffWithXvecInferenceResult result;
  result.feature = std::move(feature);
  result.prepared = std::move(prepared);
  result.decoder = std::move(decoded);
  return result;
}

S3Token2MelTopology s3_token2mel_topology(bool meanflow) {
  S3Token2MelTopology topology;
  topology.meanflow = meanflow;
  topology.tokenizer_name = "speech_tokenizer_v2_25hz";
  topology.tokenizer_sample_rate = S3_SR;
  topology.mel_sample_rate = S3GEN_SR;
  topology.mel_extractor = "mel_spectrogram";
  topology.speaker_encoder_type = "CAMPPlus";
  topology.speaker_encoder_memory_efficient = false;
  topology.speaker_encoder_embedding_size = 192;
  topology.flow = s3_causal_masked_diff_with_xvec_info(meanflow,
                                                       512,
                                                       80,
                                                       topology.speaker_encoder_embedding_size,
                                                       SPEECH_VOCAB_SIZE);
  topology.accepts_ref_wav_or_ref_dict = true;
  topology.batch_size_one_documented = true;
  topology.max_reference_seconds_warning = 10;
  topology.reference_token_to_mel_ratio = 2;
  return topology;
}

S3Token2MelWeights s3_token2mel_weights_from_state_dict(
    const S3Token2MelTopology& topology,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  S3Token2MelWeights weights;
  weights.flow =
      s3_causal_masked_diff_with_xvec_weights_from_state_dict(topology.flow,
                                                              tensors,
                                                              prefix + "flow.");
  return weights;
}

S3Token2MelWeights s3_token2mel_weights_from_checkpoint(
    const S3Token2MelTopology& topology,
    const std::string& path,
    const std::string& prefix) {
  return s3_token2mel_weights_from_state_dict(
      topology, load_checkpoint_as_named_float_tensors(path), prefix);
}

S3Token2MelReference s3_token2mel_embed_ref(
    const S3Token2MelTopology& topology,
    const Audio& ref_audio,
    const std::vector<int64_t>& prompt_tokens,
    int64_t prompt_token_time,
    const XVectorCampPlusInfo& speaker_info,
    const XVectorCampPlusWeights& speaker_weights,
    int64_t speaker_num_mel_bins) {
  if (ref_audio.samples.empty()) {
    throw Error("S3Token2Mel embed_ref audio must not be empty");
  }
  if (ref_audio.sample_rate <= 0) {
    throw Error("S3Token2Mel embed_ref sample_rate must be positive");
  }
  if (topology.mel_sample_rate <= 0 || topology.tokenizer_sample_rate <= 0) {
    throw Error("S3Token2Mel embed_ref topology sample rates must be positive");
  }
  if (prompt_token_time <= 0) {
    throw Error("S3Token2Mel embed_ref prompt_token_time must be positive");
  }
  if (prompt_tokens.size() != static_cast<size_t>(prompt_token_time)) {
    throw Error("S3Token2Mel embed_ref currently supports batch-size-one prompt tokens");
  }
  if (topology.reference_token_to_mel_ratio <= 0) {
    throw Error("S3Token2Mel embed_ref token-to-mel ratio must be positive");
  }

  const auto resample_to = [&ref_audio](int target_sample_rate) {
    if (ref_audio.sample_rate == target_sample_rate) {
      return ref_audio;
    }
    return resample_linear(ref_audio, target_sample_rate);
  };

  const Audio mel_audio = resample_to(static_cast<int>(topology.mel_sample_rate));
  FloatTensorData prompt_mel = s3gen_mel_spectrogram(mel_audio.samples,
                                                     1920,
                                                     80,
                                                     mel_audio.sample_rate,
                                                     480,
                                                     1920,
                                                     0,
                                                     8000);
  FloatTensorData prompt_feat =
      matcha_channels_time_to_time_channels(prompt_mel, 80, "S3Token2Mel embed_ref");
  if (prompt_feat.shape.size() != 3 || prompt_feat.shape.at(0) != 1 ||
      prompt_feat.shape.at(2) != 80) {
    throw Error("S3Token2Mel embed_ref prompt feature shape drifted");
  }
  const int64_t prompt_feat_time = prompt_feat.shape.at(1);

  Audio speaker_audio = resample_to(static_cast<int>(topology.tokenizer_sample_rate));
  XVectorExtractFeatureResult speaker_features =
      xvector_extract_feature({speaker_audio}, speaker_num_mel_bins);
  FloatTensorData embedding =
      xvector_campplus_forward(speaker_info, speaker_features.features, speaker_weights);
  if (embedding.shape.size() != 2 || embedding.shape.at(0) != 1) {
    throw Error("S3Token2Mel embed_ref speaker embedding shape drifted");
  }

  const bool mismatch =
      prompt_feat_time != prompt_token_time * topology.reference_token_to_mel_ratio;
  int64_t output_prompt_time = prompt_token_time;
  if (mismatch) {
    output_prompt_time =
        std::min(prompt_token_time, prompt_feat_time / topology.reference_token_to_mel_ratio);
  }
  if (output_prompt_time <= 0) {
    throw Error("S3Token2Mel embed_ref prompt token time became empty after trim");
  }

  S3Token2MelReference result;
  result.prompt_token.assign(prompt_tokens.begin(),
                             prompt_tokens.begin() +
                                 static_cast<std::ptrdiff_t>(output_prompt_time));
  result.prompt_token_time = output_prompt_time;
  result.prompt_token_lengths = {output_prompt_time};
  result.prompt_feat = std::move(prompt_feat);
  result.embedding = std::move(embedding);
  result.prompt_feat_time = prompt_feat_time;
  result.original_prompt_token_time = prompt_token_time;
  result.trimmed_prompt_tokens = mismatch;
  return result;
}

static std::vector<int64_t> s3_prepare_generated_speech_tokens(
    const std::vector<int64_t>& generated_speech_tokens,
    bool drop_invalid_tokens) {
  std::vector<int64_t> speech_tokens =
      drop_invalid_tokens ? drop_invalid_speech_tokens(generated_speech_tokens)
                          : generated_speech_tokens;
  if (speech_tokens.empty()) {
    throw Error("S3 generated speech tokens are empty after filtering");
  }
  return speech_tokens;
}

S3Token2MelForwardResult s3_token2mel_forward(
    const S3Token2MelTopology& topology,
    const std::vector<int64_t>& speech_tokens,
    int64_t speech_token_time,
    const std::vector<int64_t>& speech_token_lengths,
    const std::vector<int64_t>& prompt_token,
    int64_t prompt_token_time,
    const std::vector<int64_t>& prompt_token_lengths,
    const FloatTensorData& prompt_feat,
    const FloatTensorData& embedding,
    const S3Token2MelWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize,
    int64_t n_cfm_timesteps,
    const FloatTensorData* noised_mels) {
  if (speech_token_time <= 0) {
    throw Error("S3Token2Mel speech_token_time must be positive");
  }
  if (speech_tokens.empty() ||
      speech_tokens.size() % static_cast<size_t>(speech_token_time) != 0) {
    throw Error("S3Token2Mel speech token size must be a multiple of time");
  }
  const int64_t batch =
      static_cast<int64_t>(speech_tokens.size() / static_cast<size_t>(speech_token_time));
  if (batch != 1 && topology.batch_size_one_documented) {
    throw Error("S3Token2Mel native forward currently supports batch size 1");
  }
  const int64_t steps =
      n_cfm_timesteps > 0 ? n_cfm_timesteps : (topology.meanflow ? 2 : 10);
  S3CausalMaskedDiffWithXvecInferenceResult flow =
      s3_causal_masked_diff_with_xvec_inference(topology.flow,
                                                speech_tokens,
                                                speech_token_time,
                                                speech_token_lengths,
                                                prompt_token,
                                                prompt_token_time,
                                                prompt_token_lengths,
                                                prompt_feat,
                                                embedding,
                                                weights.flow,
                                                initial_noise,
                                                finalize,
                                                steps,
                                                noised_mels,
                                                topology.meanflow);
  S3Token2MelForwardResult result;
  result.mel = flow.feature;
  result.flow = std::move(flow);
  return result;
}

S3Token2MelForwardResult s3_token2mel_forward_generated(
    const S3Token2MelTopology& topology,
    const std::vector<int64_t>& generated_speech_tokens,
    const S3Token2MelReference& reference,
    const S3Token2MelWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize,
    int64_t n_cfm_timesteps,
    const FloatTensorData* noised_mels,
    bool drop_invalid_tokens) {
  const std::vector<int64_t> speech_tokens =
      s3_prepare_generated_speech_tokens(generated_speech_tokens, drop_invalid_tokens);
  const int64_t speech_token_time = static_cast<int64_t>(speech_tokens.size());
  return s3_token2mel_forward(topology,
                              speech_tokens,
                              speech_token_time,
                              {speech_token_time},
                              reference.prompt_token,
                              reference.prompt_token_time,
                              reference.prompt_token_lengths,
                              reference.prompt_feat,
                              reference.embedding,
                              weights,
                              initial_noise,
                              finalize,
                              n_cfm_timesteps,
                              noised_mels);
}

S3Token2WavTopology s3_token2wav_topology(bool meanflow) {
  S3Token2WavTopology topology;
  topology.token2mel = s3_token2mel_topology(meanflow);
  topology.f0_predictor = s3_f0_predictor_info();
  topology.mel2wav = hifigan_generator_info(80,
                                            512,
                                            8,
                                            S3GEN_SR,
                                            0.1,
                                            0.003,
                                            10.0,
                                            {8, 5, 3},
                                            {16, 11, 7},
                                            16,
                                            4,
                                            {3, 7, 11},
                                            {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}},
                                            {7, 7, 11},
                                            {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}},
                                            0.1,
                                            0.99,
                                            true);
  topology.ignore_state_dict_missing = {"tokenizer._mel_filters", "tokenizer.window"};
  topology.trim_fade_half_samples = S3GEN_SR / 50;
  topology.trim_fade_total_samples =
      checked_mul_positive(2, topology.trim_fade_half_samples,
                           "S3Token2Wav trim fade length is too large");
  topology.estimator_dtype = "fp32";
  topology.skip_vocoder_supported = true;
  topology.hift_cache_source_initialized_empty = true;
  topology.flow_default_timesteps = 10;
  topology.meanflow_default_timesteps = 2;
  return topology;
}

S3Token2WavWeights s3_token2wav_weights_from_state_dict(
    const S3Token2WavTopology& topology,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  S3Token2WavWeights weights;
  weights.token2mel =
      s3_token2mel_weights_from_state_dict(topology.token2mel, tensors, prefix);
  weights.mel2wav =
      hifigan_generator_forward_weights_from_state_dict(topology.mel2wav,
                                                        topology.f0_predictor,
                                                        tensors,
                                                        prefix + "mel2wav.");
  return weights;
}

S3Token2WavWeights s3_token2wav_weights_from_checkpoint(
    const S3Token2WavTopology& topology,
    const std::string& path,
    const std::string& prefix) {
  return s3_token2wav_weights_from_state_dict(
      topology, load_checkpoint_as_named_float_tensors(path), prefix);
}

S3Token2WavForwardResult s3_token2wav_forward(
    const S3Token2WavTopology& topology,
    const std::vector<int64_t>& speech_tokens,
    int64_t speech_token_time,
    const std::vector<int64_t>& speech_token_lengths,
    const std::vector<int64_t>& prompt_token,
    int64_t prompt_token_time,
    const std::vector<int64_t>& prompt_token_lengths,
    const FloatTensorData& prompt_feat,
    const FloatTensorData& embedding,
    const S3Token2WavWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize,
    bool skip_vocoder,
    int64_t n_cfm_timesteps,
    const FloatTensorData* noised_mels) {
  const int64_t steps =
      n_cfm_timesteps > 0 ? n_cfm_timesteps
                          : (topology.token2mel.meanflow
                                 ? topology.meanflow_default_timesteps
                                 : topology.flow_default_timesteps);
  S3Token2MelForwardResult token2mel =
      s3_token2mel_forward(topology.token2mel,
                           speech_tokens,
                           speech_token_time,
                           speech_token_lengths,
                           prompt_token,
                           prompt_token_time,
                           prompt_token_lengths,
                           prompt_feat,
                           embedding,
                           weights.token2mel,
                           initial_noise,
                           finalize,
                           steps,
                           noised_mels);
  S3Token2WavForwardResult result;
  result.token2mel = std::move(token2mel);
  if (skip_vocoder) {
    result.output = result.token2mel.mel;
    result.returned_mel = true;
    return result;
  }

  result.vocoder =
      hifigan_generator_forward(topology.mel2wav,
                                topology.f0_predictor,
                                result.token2mel.mel,
                                weights.mel2wav);
  result.output =
      s3_token2wav_apply_trim_fade(result.vocoder.audio,
                                   topology.trim_fade_half_samples);
  result.returned_mel = false;
  return result;
}

S3Token2WavForwardResult s3_token2wav_forward_generated(
    const S3Token2WavTopology& topology,
    const std::vector<int64_t>& generated_speech_tokens,
    const S3Token2MelReference& reference,
    const S3Token2WavWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize,
    bool skip_vocoder,
    int64_t n_cfm_timesteps,
    const FloatTensorData* noised_mels,
    bool drop_invalid_tokens) {
  const std::vector<int64_t> speech_tokens =
      s3_prepare_generated_speech_tokens(generated_speech_tokens, drop_invalid_tokens);
  const int64_t speech_token_time = static_cast<int64_t>(speech_tokens.size());
  return s3_token2wav_forward(topology,
                              speech_tokens,
                              speech_token_time,
                              {speech_token_time},
                              reference.prompt_token,
                              reference.prompt_token_time,
                              reference.prompt_token_lengths,
                              reference.prompt_feat,
                              reference.embedding,
                              weights,
                              initial_noise,
                              finalize,
                              skip_vocoder,
                              n_cfm_timesteps,
                              noised_mels);
}

int64_t hifigan_istft_feature_channels(int64_t n_fft) {
  if (n_fft <= 0) {
    throw Error("n_fft must be positive");
  }
  if ((n_fft % 2) != 0) {
    throw Error("n_fft must be even");
  }
  if (n_fft > std::numeric_limits<int64_t>::max() - 2) {
    throw Error("HiFi-GAN ISTFT feature channels are too large");
  }
  return n_fft + 2;
}

int64_t hifigan_istft_magnitude_channels(int64_t n_fft) {
  (void)hifigan_istft_feature_channels(n_fft);
  return (n_fft / 2) + 1;
}

int64_t hifigan_istft_phase_channels(int64_t n_fft) {
  return hifigan_istft_feature_channels(n_fft) -
         hifigan_istft_magnitude_channels(n_fft);
}

std::vector<float> hifigan_periodic_hann_window(int64_t n_fft) {
  if (n_fft <= 0) {
    throw Error("n_fft must be positive");
  }
  if (n_fft == 1) {
    return {1.0f};
  }

  constexpr double pi = 3.14159265358979323846264338327950288;
  std::vector<float> window(static_cast<size_t>(n_fft), 0.0f);
  for (int64_t i = 0; i < n_fft; ++i) {
    const double phase = (2.0 * pi * static_cast<double>(i)) /
                         static_cast<double>(n_fft);
    window[static_cast<size_t>(i)] =
        static_cast<float>(0.5 - (0.5 * std::cos(phase)));
  }
  return window;
}

HifiganStftForwardResult hifigan_stft_forward(const FloatTensorData& audio,
                                              int64_t n_fft,
                                              int64_t hop_len,
                                              bool center) {
  const int64_t feature_channels = hifigan_istft_feature_channels(n_fft);
  const int64_t freq_count = hifigan_istft_magnitude_channels(n_fft);
  if (hop_len <= 0) {
    throw Error("HiFi-GAN STFT hop_len must be positive");
  }
  if (audio.shape.size() != 2 && audio.shape.size() != 3) {
    throw Error("HiFi-GAN STFT audio rank must be 2 or 3");
  }
  const int64_t audio_count =
      checked_shape_count(audio.shape, "HiFi-GAN STFT audio shape is too large");
  if (audio.values.size() != static_cast<size_t>(audio_count)) {
    throw Error("HiFi-GAN STFT audio shape does not match values");
  }

  const int64_t batch = audio.shape.at(0);
  const int64_t time =
      audio.shape.size() == 2 ? audio.shape.at(1) : audio.shape.at(2);
  if (audio.shape.size() == 3 && audio.shape.at(1) != 1) {
    throw Error("HiFi-GAN STFT rank-3 audio channel count must be 1");
  }
  if (!center && time < n_fft) {
    throw Error("HiFi-GAN STFT audio is shorter than n_fft with center disabled");
  }

  const int64_t pad_width = center ? n_fft / 2 : 0;
  const int64_t padded_len =
      checked_add_positive(time,
                           checked_mul_positive(2,
                                                pad_width,
                                                "HiFi-GAN STFT padded length is too large"),
                           "HiFi-GAN STFT padded length is too large");
  const int64_t frame_count = 1 + (padded_len - n_fft) / hop_len;
  if (frame_count <= 0) {
    throw Error("HiFi-GAN STFT frame count must be positive");
  }

  const std::vector<float> window = hifigan_periodic_hann_window(n_fft);
  HifiganStftForwardResult result;
  result.real.shape = {batch, freq_count, frame_count};
  result.imag.shape = result.real.shape;
  result.features.shape = {batch, feature_channels, frame_count};
  const int64_t spectrum_count =
      checked_shape_count(result.real.shape, "HiFi-GAN STFT output shape is too large");
  result.real.values.assign(static_cast<size_t>(spectrum_count), 0.0f);
  result.imag.values.assign(static_cast<size_t>(spectrum_count), 0.0f);
  result.features.values.assign(
      static_cast<size_t>(batch * feature_channels * frame_count), 0.0f);

  constexpr double pi = 3.14159265358979323846264338327950288;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t frame = 0; frame < frame_count; ++frame) {
      const int64_t frame_start = frame * hop_len - pad_width;
      for (int64_t freq = 0; freq < freq_count; ++freq) {
        double real = 0.0;
        double imag = 0.0;
        for (int64_t sample = 0; sample < n_fft; ++sample) {
          const int64_t source_index = frame_start + sample;
          int64_t input_index = source_index;
          if (center) {
            input_index = reflect_index(source_index, time);
          }
          if (input_index < 0 || input_index >= time) {
            continue;
          }
          const size_t audio_offset =
              audio.shape.size() == 2
                  ? static_cast<size_t>(b * time + input_index)
                  : static_cast<size_t>((b * time) + input_index);
          const double value =
              static_cast<double>(audio.values.at(audio_offset)) *
              static_cast<double>(window.at(static_cast<size_t>(sample)));
          const double angle = -2.0 * pi * static_cast<double>(freq * sample) /
                               static_cast<double>(n_fft);
          real += value * std::cos(angle);
          imag += value * std::sin(angle);
        }
        const size_t spectrum_offset =
            static_cast<size_t>((b * freq_count + freq) * frame_count + frame);
        result.real.values.at(spectrum_offset) = static_cast<float>(real);
        result.imag.values.at(spectrum_offset) = static_cast<float>(imag);
        result.features.values.at(
            static_cast<size_t>((b * feature_channels + freq) * frame_count + frame)) =
            static_cast<float>(real);
        result.features.values.at(static_cast<size_t>(
            (b * feature_channels + freq_count + freq) * frame_count + frame)) =
            static_cast<float>(imag);
      }
    }
  }
  return result;
}

FloatTensorData hifigan_istft_forward(const FloatTensorData& magnitude,
                                      const FloatTensorData& phase,
                                      int64_t n_fft,
                                      int64_t hop_len,
                                      int64_t length,
                                      bool center) {
  const int64_t freq_count = hifigan_istft_magnitude_channels(n_fft);
  if (hop_len <= 0) {
    throw Error("HiFi-GAN ISTFT hop_len must be positive");
  }
  if (length < 0) {
    throw Error("HiFi-GAN ISTFT length must be non-negative");
  }
  if (magnitude.shape.size() != 3 || phase.shape.size() != 3) {
    throw Error("HiFi-GAN ISTFT tensors must have rank 3");
  }
  if (magnitude.shape != phase.shape) {
    throw Error("HiFi-GAN ISTFT magnitude and phase shapes must match");
  }
  if (magnitude.shape.at(1) != freq_count) {
    throw Error("HiFi-GAN ISTFT frequency count does not match n_fft");
  }
  const int64_t spectrum_count =
      checked_shape_count(magnitude.shape,
                          "HiFi-GAN ISTFT spectrum shape is too large");
  if (magnitude.values.size() != static_cast<size_t>(spectrum_count) ||
      phase.values.size() != static_cast<size_t>(spectrum_count)) {
    throw Error("HiFi-GAN ISTFT tensor shape does not match values");
  }

  const int64_t batch = magnitude.shape.at(0);
  const int64_t frames = magnitude.shape.at(2);
  const int64_t total_len = checked_add_positive(
      n_fft,
      checked_mul_positive(frames - 1,
                           hop_len,
                           "HiFi-GAN ISTFT output length is too large"),
      "HiFi-GAN ISTFT output length is too large");
  const int64_t crop_start = center ? n_fft / 2 : 0;
  const int64_t available_length = total_len - (center ? n_fft : 0);
  const int64_t output_length = length > 0 ? length : available_length;
  if (output_length <= 0) {
    throw Error("HiFi-GAN ISTFT output length must be positive");
  }
  if (crop_start > total_len ||
      output_length > total_len - crop_start) {
    throw Error("HiFi-GAN ISTFT length exceeds overlap-add output");
  }

  const std::vector<float> window = hifigan_periodic_hann_window(n_fft);
  FloatTensorData output;
  output.shape = {batch, output_length};
  output.values.assign(static_cast<size_t>(batch * output_length), 0.0f);

  constexpr double pi = 3.14159265358979323846264338327950288;
  for (int64_t b = 0; b < batch; ++b) {
    std::vector<double> overlap(static_cast<size_t>(total_len), 0.0);
    std::vector<double> envelope(static_cast<size_t>(total_len), 0.0);
    for (int64_t frame = 0; frame < frames; ++frame) {
      const int64_t frame_start = frame * hop_len;
      for (int64_t sample = 0; sample < n_fft; ++sample) {
        double value = 0.0;
        for (int64_t freq = 0; freq < freq_count; ++freq) {
          const size_t spectrum_offset =
              static_cast<size_t>((b * freq_count + freq) * frames + frame);
          const double mag = std::min(
              std::max(0.0,
                       static_cast<double>(magnitude.values.at(spectrum_offset))),
              100.0);
          const double ph =
              static_cast<double>(phase.values.at(spectrum_offset));
          const double real = mag * std::cos(ph);
          const double imag = mag * std::sin(ph);
          const double angle = 2.0 * pi * static_cast<double>(freq * sample) /
                               static_cast<double>(n_fft);
          const double bin = real * std::cos(angle) - imag * std::sin(angle);
          if (freq == 0 || freq == freq_count - 1) {
            value += bin;
          } else {
            value += 2.0 * bin;
          }
        }
        value /= static_cast<double>(n_fft);
        const double win = static_cast<double>(window.at(static_cast<size_t>(sample)));
        const size_t output_index = static_cast<size_t>(frame_start + sample);
        overlap.at(output_index) += value * win;
        envelope.at(output_index) += win * win;
      }
    }

    for (int64_t t = 0; t < output_length; ++t) {
      const size_t src = static_cast<size_t>(crop_start + t);
      const double denom = envelope.at(src);
      const double value = denom > 1.0e-12 ? overlap.at(src) / denom : 0.0;
      output.values.at(static_cast<size_t>(b * output_length + t)) =
          static_cast<float>(value);
    }
  }
  return output;
}

FloatTensorData hifigan_istft_features_forward(const FloatTensorData& features,
                                               int64_t n_fft,
                                               int64_t hop_len,
                                               double audio_limit,
                                               int64_t length,
                                               bool center) {
  const int64_t feature_channels = hifigan_istft_feature_channels(n_fft);
  const int64_t freq_count = hifigan_istft_magnitude_channels(n_fft);
  if (audio_limit <= 0.0) {
    throw Error("HiFi-GAN ISTFT audio_limit must be positive");
  }
  if (features.shape.size() != 3) {
    throw Error("HiFi-GAN ISTFT features rank must be 3");
  }
  const int64_t feature_count =
      checked_shape_count(features.shape,
                          "HiFi-GAN ISTFT feature shape is too large");
  if (features.values.size() != static_cast<size_t>(feature_count)) {
    throw Error("HiFi-GAN ISTFT feature shape does not match values");
  }
  if (features.shape.at(1) != feature_channels) {
    throw Error("HiFi-GAN ISTFT feature channel count does not match n_fft");
  }

  const int64_t batch = features.shape.at(0);
  const int64_t frames = features.shape.at(2);
  FloatTensorData magnitude;
  FloatTensorData phase;
  magnitude.shape = {batch, freq_count, frames};
  phase.shape = magnitude.shape;
  magnitude.values.assign(static_cast<size_t>(batch * freq_count * frames), 0.0f);
  phase.values.assign(magnitude.values.size(), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t freq = 0; freq < freq_count; ++freq) {
      for (int64_t frame = 0; frame < frames; ++frame) {
        const size_t src_mag =
            static_cast<size_t>((b * feature_channels + freq) * frames + frame);
        const size_t src_phase = static_cast<size_t>(
            (b * feature_channels + freq_count + freq) * frames + frame);
        const size_t dst =
            static_cast<size_t>((b * freq_count + freq) * frames + frame);
        magnitude.values.at(dst) =
            static_cast<float>(std::exp(static_cast<double>(features.values.at(src_mag))));
        phase.values.at(dst) =
            static_cast<float>(std::sin(static_cast<double>(features.values.at(src_phase))));
      }
    }
  }

  FloatTensorData audio =
      hifigan_istft_forward(magnitude, phase, n_fft, hop_len, length, center);
  for (float& value : audio.values) {
    value = std::max(static_cast<float>(-audio_limit),
                     std::min(static_cast<float>(audio_limit), value));
  }
  return audio;
}

FloatTensorData s3gen_mel_spectrogram(const std::vector<float>& audio,
                                      int64_t n_fft,
                                      int64_t num_mels,
                                      int sample_rate,
                                      int64_t hop_size,
                                      int64_t win_size,
                                      int64_t fmin,
                                      int64_t fmax) {
  if (audio.empty()) {
    throw Error("S3Gen mel_spectrogram audio must not be empty");
  }
  if (n_fft <= 0 || hop_size <= 0 || win_size <= 0) {
    throw Error("S3Gen mel_spectrogram sizes must be positive");
  }
  if (win_size != n_fft) {
    throw Error("S3Gen mel_spectrogram currently requires win_size == n_fft");
  }
  if (num_mels <= 0) {
    throw Error("S3Gen mel_spectrogram num_mels must be positive");
  }
  if (sample_rate <= 0) {
    throw Error("S3Gen mel_spectrogram sample_rate must be positive");
  }
  if (n_fft < hop_size) {
    throw Error("S3Gen mel_spectrogram n_fft must be at least hop_size");
  }

  const int64_t pad_width = (n_fft - hop_size) / 2;
  if (static_cast<int64_t>(audio.size()) <= pad_width) {
    throw Error("S3Gen mel_spectrogram audio length must exceed reflect pad width");
  }
  const int64_t padded_len =
      checked_add_positive(static_cast<int64_t>(audio.size()),
                           checked_mul_positive(2,
                                                pad_width,
                                                "S3Gen mel_spectrogram padded length is too large"),
                           "S3Gen mel_spectrogram padded length is too large");

  FloatTensorData padded_audio;
  padded_audio.shape = {1, padded_len};
  padded_audio.values.assign(static_cast<size_t>(padded_len), 0.0f);
  for (int64_t i = 0; i < padded_len; ++i) {
    const int64_t source_index =
        reflect_index(i - pad_width, static_cast<int64_t>(audio.size()));
    padded_audio.values.at(static_cast<size_t>(i)) =
        audio.at(static_cast<size_t>(source_index));
  }

  const HifiganStftForwardResult stft =
      hifigan_stft_forward(padded_audio, n_fft, hop_size, false);
  if (stft.real.shape.size() != 3 || stft.real.shape.at(0) != 1 ||
      stft.real.shape != stft.imag.shape) {
    throw Error("S3Gen mel_spectrogram STFT shape drifted");
  }
  const int64_t freq_count = stft.real.shape.at(1);
  const int64_t frame_count = stft.real.shape.at(2);

  VoiceEncConfig mel_config;
  mel_config.num_mels = num_mels;
  mel_config.sample_rate = sample_rate;
  mel_config.n_fft = n_fft;
  mel_config.hop_size = hop_size;
  mel_config.win_size = win_size;
  mel_config.fmin = fmin;
  mel_config.fmax = fmax;
  const VoiceEncoderMatrix basis = mel_basis(mel_config);
  if (basis.rows != num_mels || basis.cols != freq_count) {
    throw Error("S3Gen mel_spectrogram mel basis shape drifted");
  }

  FloatTensorData output;
  output.shape = {1, num_mels, frame_count};
  const int64_t output_count =
      checked_shape_count(output.shape, "S3Gen mel_spectrogram output shape is too large");
  output.values.assign(static_cast<size_t>(output_count), 0.0f);

  for (int64_t frame = 0; frame < frame_count; ++frame) {
    for (int64_t mel = 0; mel < num_mels; ++mel) {
      double mel_energy = 0.0;
      for (int64_t freq = 0; freq < freq_count; ++freq) {
        const size_t spectrum_offset =
            static_cast<size_t>(freq * frame_count + frame);
        const double real =
            static_cast<double>(stft.real.values.at(spectrum_offset));
        const double imag =
            static_cast<double>(stft.imag.values.at(spectrum_offset));
        const double magnitude = std::sqrt(real * real + imag * imag + 1.0e-9);
        mel_energy += static_cast<double>(basis.at(mel, freq)) * magnitude;
      }
      mel_energy = std::max(mel_energy, 1.0e-5);
      output.values.at(static_cast<size_t>(mel * frame_count + frame)) =
          static_cast<float>(std::log(mel_energy));
    }
  }
  return output;
}

std::vector<float> s3_token2wav_trim_fade_window(int64_t half_samples) {
  if (half_samples <= 0) {
    throw Error("S3Token2Wav trim fade half_samples must be positive");
  }
  const int64_t total =
      checked_mul_positive(2, half_samples, "S3Token2Wav trim fade length is too large");
  constexpr double pi = 3.14159265358979323846264338327950288;
  std::vector<float> fade(static_cast<size_t>(total), 0.0f);
  for (int64_t i = 0; i < half_samples; ++i) {
    const double alpha =
        half_samples == 1
            ? pi
            : pi - (pi * static_cast<double>(i) /
                    static_cast<double>(half_samples - 1));
    fade.at(static_cast<size_t>(half_samples + i)) =
        static_cast<float>((std::cos(alpha) + 1.0) * 0.5);
  }
  return fade;
}

FloatTensorData s3_token2wav_apply_trim_fade(const FloatTensorData& audio,
                                             int64_t half_samples) {
  if (audio.shape.size() != 2) {
    throw Error("S3Token2Wav audio tensor must have rank 2");
  }
  const int64_t count =
      checked_shape_count(audio.shape, "S3Token2Wav audio shape is too large");
  if (audio.values.size() != static_cast<size_t>(count)) {
    throw Error("S3Token2Wav audio shape does not match values");
  }
  const std::vector<float> fade = s3_token2wav_trim_fade_window(half_samples);
  const int64_t batch = audio.shape.at(0);
  const int64_t time = audio.shape.at(1);
  if (time < static_cast<int64_t>(fade.size())) {
    throw Error("S3Token2Wav audio time must cover trim fade length");
  }
  FloatTensorData output = audio;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < static_cast<int64_t>(fade.size()); ++t) {
      output.values.at(static_cast<size_t>(b * time + t)) *=
          fade.at(static_cast<size_t>(t));
    }
  }
  return output;
}

ConformerConvolutionInfo conformer_convolution_info(int64_t kernel_size,
                                                    bool causal,
                                                    const std::string& norm) {
  if (kernel_size <= 0) {
    throw Error("kernel_size must be positive");
  }
  if (norm != "batch_norm" && norm != "layer_norm") {
    throw Error("norm must be batch_norm or layer_norm");
  }

  ConformerConvolutionInfo info;
  info.uses_layer_norm = norm == "layer_norm";
  if (causal) {
    info.depthwise_padding = 0;
    info.left_context = kernel_size - 1;
    return info;
  }

  if (((kernel_size - 1) % 2) != 0) {
    throw Error("non-causal convolution kernel_size must be odd");
  }
  info.depthwise_padding = (kernel_size - 1) / 2;
  info.left_context = 0;
  return info;
}

S3Conv1dLayerInfo s3_conv1d_layer_info(int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t kernel_size,
                                       int64_t stride,
                                       int64_t padding,
                                       int64_t groups,
                                       bool bias) {
  if (in_channels <= 0) {
    throw Error("S3 Conv1d in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("S3 Conv1d out_channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("S3 Conv1d kernel_size must be positive");
  }
  if (stride <= 0) {
    throw Error("S3 Conv1d stride must be positive");
  }
  if (padding < 0) {
    throw Error("S3 Conv1d padding must be non-negative");
  }
  if (groups <= 0) {
    throw Error("S3 Conv1d groups must be positive");
  }
  if ((in_channels % groups) != 0 || (out_channels % groups) != 0) {
    throw Error("S3 Conv1d channels must be divisible by groups");
  }

  S3Conv1dLayerInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.stride = stride;
  info.padding = padding;
  info.groups = groups;
  info.bias = bias;
  return info;
}

S3Conv2dLayerInfo s3_conv2d_layer_info(int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t kernel_size,
                                       int64_t stride,
                                       int64_t padding,
                                       bool bias) {
  if (in_channels <= 0) {
    throw Error("S3 Conv2d in_channels must be positive");
  }
  if (out_channels <= 0) {
    throw Error("S3 Conv2d out_channels must be positive");
  }
  if (kernel_size <= 0) {
    throw Error("S3 Conv2d kernel_size must be positive");
  }
  if (stride <= 0) {
    throw Error("S3 Conv2d stride must be positive");
  }
  if (padding < 0) {
    throw Error("S3 Conv2d padding must be non-negative");
  }

  S3Conv2dLayerInfo info;
  info.in_channels = in_channels;
  info.out_channels = out_channels;
  info.kernel_size = kernel_size;
  info.stride = stride;
  info.padding = padding;
  info.bias = bias;
  return info;
}

S3ConvolutionModuleInfo s3_convolution_module_info(
    int64_t channels,
    int64_t kernel_size,
    const std::string& activation_fn,
    const std::string& norm,
    bool causal,
    bool bias) {
  if (channels <= 0) {
    throw Error("S3 ConvolutionModule channels must be positive");
  }
  validate_cosyvoice_activation(activation_fn, "S3 ConvolutionModule");
  const ConformerConvolutionInfo conv_shape =
      conformer_convolution_info(kernel_size, causal, norm);

  S3ConvolutionModuleInfo info;
  info.channels = channels;
  info.kernel_size = kernel_size;
  info.activation_fn = activation_fn;
  info.norm = norm;
  info.causal = causal;
  info.bias = bias;
  info.lorder = conv_shape.left_context;
  info.use_layer_norm = conv_shape.uses_layer_norm;
  info.pointwise_conv1 =
      s3_conv1d_layer_info(channels,
                           checked_mul_positive(2, channels,
                                                "S3 ConvolutionModule pointwise conv channels are too large"),
                           1,
                           1,
                           0,
                           1,
                           bias);
  info.depthwise_conv = s3_conv1d_layer_info(channels,
                                             channels,
                                             kernel_size,
                                             1,
                                             conv_shape.depthwise_padding,
                                             channels,
                                             bias);
  info.pointwise_conv2 = s3_conv1d_layer_info(channels, channels, 1, 1, 0, 1, bias);
  info.transposes_time_channel_before_conv = true;
  info.masks_padding_before_and_after = true;
  info.uses_glu = true;
  info.returns_fake_cache_when_noncausal = true;
  info.uses_left_context_cache_when_causal = true;
  info.cache_channels = causal ? channels : 0;
  info.cache_length = conv_shape.left_context;
  return info;
}

S3ConvolutionModuleForwardResult s3_convolution_module_forward(
    const S3ConvolutionModuleInfo& info,
    const FloatTensorData& x,
    const S3ConvolutionModuleWeights& weights,
    const FloatTensorData* mask_pad,
    const FloatTensorData* cache) {
  if (info.channels <= 0 || info.kernel_size <= 0) {
    throw Error("S3 ConvolutionModule dimensions must be positive");
  }
  if (x.shape.size() != 3) {
    throw Error("S3 ConvolutionModule input rank must be 3");
  }
  const int64_t x_count =
      checked_shape_count(x.shape, "S3 ConvolutionModule input shape is too large");
  if (x.values.size() != static_cast<size_t>(x_count)) {
    throw Error("S3 ConvolutionModule input shape does not match values");
  }
  if (x.shape.at(2) != info.channels) {
    throw Error("S3 ConvolutionModule input channel count does not match layer");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t input_time = x.shape.at(1);
  FloatTensorData hidden =
      matcha_time_channels_to_channels_time(x, info.channels, "S3 ConvolutionModule");
  s3_convolution_apply_mask(hidden, mask_pad, "S3 ConvolutionModule input");

  FloatTensorData hidden_with_context;
  S3ConvolutionModuleForwardResult result;
  if (info.lorder > 0) {
    bool has_cache = cache != nullptr && !cache->shape.empty();
    if (has_cache && cache->shape.size() == 3 && cache->shape.at(2) == 0) {
      has_cache = false;
    }
    if (has_cache) {
      if (cache->shape.size() != 3) {
        throw Error("S3 ConvolutionModule cache rank must be 3");
      }
      const int64_t cache_count =
          checked_shape_count(cache->shape, "S3 ConvolutionModule cache shape is too large");
      if (cache->values.size() != static_cast<size_t>(cache_count)) {
        throw Error("S3 ConvolutionModule cache shape does not match values");
      }
      if (cache->shape.at(0) != batch || cache->shape.at(1) != info.channels) {
        throw Error("S3 ConvolutionModule cache batch/channel shape must match input");
      }
      hidden_with_context =
          s3_concat_rank3_time(*cache, hidden, "S3 ConvolutionModule cache");
    } else {
      hidden_with_context =
          pad_rank3_time_left(hidden, info.lorder, "S3 ConvolutionModule");
    }
    if (hidden_with_context.shape.at(2) <= info.lorder) {
      throw Error("S3 ConvolutionModule contextual input must exceed left context");
    }
    result.cache =
        s3_slice_rank3_time_suffix(hidden_with_context,
                                   info.lorder,
                                   "S3 ConvolutionModule cache");
  } else {
    hidden_with_context = hidden;
    result.cache.shape = {0, 0, 0};
    result.cache.values.clear();
  }

  hidden = s3_conv1d_layer_forward_internal(info.pointwise_conv1,
                                            hidden_with_context,
                                            weights.pointwise_conv1_weight,
                                            weights.pointwise_conv1_bias,
                                            "S3 ConvolutionModule pointwise_conv1");
  hidden = s3_glu_channels(hidden, info.channels, "S3 ConvolutionModule");
  hidden = s3_conv1d_layer_forward_internal(info.depthwise_conv,
                                            hidden,
                                            weights.depthwise_conv_weight,
                                            weights.depthwise_conv_bias,
                                            "S3 ConvolutionModule depthwise_conv");
  if (hidden.shape.at(2) != input_time) {
    throw Error("S3 ConvolutionModule depthwise output time does not match input");
  }

  if (info.use_layer_norm) {
    FloatTensorData time_channels =
        matcha_channels_time_to_time_channels(hidden,
                                              info.channels,
                                              "S3 ConvolutionModule norm");
    time_channels = matcha_layer_norm_last_dim(time_channels,
                                               info.channels,
                                               weights.norm_weight,
                                               weights.norm_bias,
                                               true,
                                               info.norm_eps,
                                               "S3 ConvolutionModule norm");
    apply_s3_activation(time_channels,
                        info.activation_fn,
                        "S3 ConvolutionModule activation");
    hidden = matcha_time_channels_to_channels_time(time_channels,
                                                   info.channels,
                                                   "S3 ConvolutionModule norm");
  } else {
    hidden = s3_batch_norm1d_eval(hidden,
                                  weights.norm_weight,
                                  weights.norm_bias,
                                  weights.norm_running_mean,
                                  weights.norm_running_var,
                                  info.norm_eps,
                                  "S3 ConvolutionModule norm");
    apply_s3_activation(hidden,
                        info.activation_fn,
                        "S3 ConvolutionModule activation");
  }

  hidden = s3_conv1d_layer_forward_internal(info.pointwise_conv2,
                                            hidden,
                                            weights.pointwise_conv2_weight,
                                            weights.pointwise_conv2_bias,
                                            "S3 ConvolutionModule pointwise_conv2");
  s3_convolution_apply_mask(hidden, mask_pad, "S3 ConvolutionModule output");
  result.output =
      matcha_channels_time_to_time_channels(hidden,
                                            info.channels,
                                            "S3 ConvolutionModule output");
  return result;
}

S3TransformerEncoderLayerInfo s3_transformer_encoder_layer_info(
    int64_t size,
    const std::string& self_attention_type,
    int64_t hidden_units,
    double dropout_rate,
    const std::string& activation_fn,
    bool normalize_before,
    int64_t attention_heads,
    double attention_dropout_rate,
    bool key_bias) {
  if (size <= 0) {
    throw Error("S3 TransformerEncoderLayer size must be positive");
  }
  validate_cosyvoice_attention(self_attention_type, "S3 TransformerEncoderLayer");

  S3TransformerEncoderLayerInfo info;
  info.size = size;
  info.self_attention_type = self_attention_type;
  info.attention_heads = attention_heads;
  info.attention_dropout_rate = attention_dropout_rate;
  info.key_bias = key_bias;
  info.uses_relative_position_self_attention = self_attention_type == "rel_selfattn";
  if (info.uses_relative_position_self_attention) {
    info.rel_self_attention =
        s3_rel_position_multi_headed_attention_info(attention_heads, size,
                                                    attention_dropout_rate, key_bias);
    info.self_attention = info.rel_self_attention.base;
  } else {
    info.self_attention =
        s3_multi_headed_attention_info(attention_heads, size, attention_dropout_rate, key_bias);
  }
  info.feed_forward =
      s3_positionwise_feed_forward_info(size, hidden_units, dropout_rate, activation_fn);
  info.dropout_rate = dropout_rate;
  info.normalize_before = normalize_before;
  info.layer_norm_eps = 1e-12;
  info.norm1_shape = size;
  info.norm2_shape = size;
  info.uses_pos_emb_interface = true;
  info.ignores_mask_pad = true;
  info.returns_fake_cnn_cache = true;
  return info;
}

S3ConformerEncoderLayerInfo s3_conformer_encoder_layer_info(
    int64_t size,
    const std::string& self_attention_type,
    int64_t hidden_units,
    double dropout_rate,
    const std::string& activation_fn,
    bool normalize_before,
    bool macaron_style,
    bool use_cnn_module,
    int64_t cnn_module_kernel,
    bool causal,
    const std::string& cnn_module_norm,
    int64_t attention_heads,
    double attention_dropout_rate,
    bool key_bias) {
  if (size <= 0) {
    throw Error("S3 ConformerEncoderLayer size must be positive");
  }
  validate_cosyvoice_attention(self_attention_type, "S3 ConformerEncoderLayer");

  S3ConformerEncoderLayerInfo info;
  info.size = size;
  info.self_attention_type = self_attention_type;
  info.attention_heads = attention_heads;
  info.attention_dropout_rate = attention_dropout_rate;
  info.key_bias = key_bias;
  info.uses_relative_position_self_attention = self_attention_type == "rel_selfattn";
  if (info.uses_relative_position_self_attention) {
    info.rel_self_attention =
        s3_rel_position_multi_headed_attention_info(attention_heads, size,
                                                    attention_dropout_rate, key_bias);
    info.self_attention = info.rel_self_attention.base;
  } else {
    info.self_attention =
        s3_multi_headed_attention_info(attention_heads, size, attention_dropout_rate, key_bias);
  }
  info.feed_forward =
      s3_positionwise_feed_forward_info(size, hidden_units, dropout_rate, activation_fn);
  info.has_macaron_feed_forward = macaron_style;
  if (macaron_style) {
    info.macaron_feed_forward =
        s3_positionwise_feed_forward_info(size, hidden_units, dropout_rate, activation_fn);
  }
  info.has_conv_module = use_cnn_module;
  info.cnn_module_kernel = cnn_module_kernel;
  info.causal = causal;
  info.cnn_module_norm = cnn_module_norm;
  if (use_cnn_module) {
    info.conv_module = conformer_convolution_info(cnn_module_kernel, causal, cnn_module_norm);
    info.convolution_module =
        s3_convolution_module_info(size, cnn_module_kernel, activation_fn,
                                   cnn_module_norm, causal, true);
  } else if (cnn_module_kernel <= 0) {
    throw Error("S3 ConformerEncoderLayer cnn_module_kernel must be positive");
  } else if (cnn_module_norm != "batch_norm" && cnn_module_norm != "layer_norm") {
    throw Error("norm must be batch_norm or layer_norm");
  }
  info.dropout_rate = dropout_rate;
  info.normalize_before = normalize_before;
  info.layer_norm_eps = 1e-12;
  info.norm_ff_shape = size;
  info.norm_mha_shape = size;
  info.norm_ff_macaron_shape = macaron_style ? size : 0;
  info.norm_conv_shape = use_cnn_module ? size : 0;
  info.norm_final_shape = use_cnn_module ? size : 0;
  info.ff_scale = macaron_style ? 0.5 : 1.0;
  info.returns_cnn_cache = true;
  return info;
}

S3ConformerEncoderLayerForwardResult s3_conformer_encoder_layer_forward(
    const S3ConformerEncoderLayerInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& pos_emb,
    const S3ConformerEncoderLayerWeights& weights,
    const FloatTensorData* mask_pad,
    const FloatTensorData* att_cache,
    const FloatTensorData* cnn_cache) {
  if (info.size <= 0) {
    throw Error("S3 ConformerEncoderLayer size must be positive");
  }
  if (x.shape.size() != 3) {
    throw Error("S3 ConformerEncoderLayer input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(x.shape, "S3 ConformerEncoderLayer input shape is too large");
  if (x.values.size() != static_cast<size_t>(input_count)) {
    throw Error("S3 ConformerEncoderLayer input shape does not match values");
  }
  if (x.shape.at(2) != info.size) {
    throw Error("S3 ConformerEncoderLayer input feature count does not match layer");
  }

  S3ConformerEncoderLayerForwardResult result;
  FloatTensorData hidden = x;
  FloatTensorData residual = hidden;

  if (info.has_macaron_feed_forward) {
    if (info.normalize_before) {
      hidden = matcha_layer_norm_last_dim(hidden,
                                          info.size,
                                          weights.norm_ff_macaron_weight,
                                          weights.norm_ff_macaron_bias,
                                          true,
                                          info.layer_norm_eps,
                                          "S3 ConformerEncoderLayer norm_ff_macaron");
    }
    FloatTensorData macaron_output =
        s3_positionwise_feed_forward_forward(info.macaron_feed_forward,
                                             hidden,
                                             weights.macaron_feed_forward);
    for (float& value : macaron_output.values) {
      value = static_cast<float>(static_cast<double>(value) * info.ff_scale);
    }
    hidden = matcha_add_rank3_last_dim(macaron_output,
                                       residual,
                                       "S3 ConformerEncoderLayer macaron feed-forward");
    if (!info.normalize_before) {
      hidden = matcha_layer_norm_last_dim(hidden,
                                          info.size,
                                          weights.norm_ff_macaron_weight,
                                          weights.norm_ff_macaron_bias,
                                          true,
                                          info.layer_norm_eps,
                                          "S3 ConformerEncoderLayer norm_ff_macaron");
    }
  }

  residual = hidden;
  if (info.normalize_before) {
    hidden = matcha_layer_norm_last_dim(hidden,
                                        info.size,
                                        weights.norm_mha_weight,
                                        weights.norm_mha_bias,
                                        true,
                                        info.layer_norm_eps,
                                        "S3 ConformerEncoderLayer norm_mha");
  }

  S3MultiHeadedAttentionForwardResult attention;
  if (info.uses_relative_position_self_attention) {
    attention = s3_rel_position_multi_headed_attention_forward(info.rel_self_attention,
                                                              hidden,
                                                              hidden,
                                                              hidden,
                                                              pos_emb,
                                                              weights.rel_self_attention,
                                                              &mask,
                                                              att_cache);
  } else {
    attention = s3_multi_headed_attention_forward(info.self_attention,
                                                  hidden,
                                                  hidden,
                                                  hidden,
                                                  weights.self_attention,
                                                  &mask,
                                                  att_cache);
  }
  result.attention = attention.attention;
  result.att_cache = attention.cache;
  hidden = matcha_add_rank3_last_dim(attention.output,
                                     residual,
                                     "S3 ConformerEncoderLayer self-attention");
  if (!info.normalize_before) {
    hidden = matcha_layer_norm_last_dim(hidden,
                                        info.size,
                                        weights.norm_mha_weight,
                                        weights.norm_mha_bias,
                                        true,
                                        info.layer_norm_eps,
                                        "S3 ConformerEncoderLayer norm_mha");
  }

  result.cnn_cache.shape = {0, 0, 0};
  result.cnn_cache.values.clear();
  if (info.has_conv_module) {
    residual = hidden;
    if (info.normalize_before) {
      hidden = matcha_layer_norm_last_dim(hidden,
                                          info.size,
                                          weights.norm_conv_weight,
                                          weights.norm_conv_bias,
                                          true,
                                          info.layer_norm_eps,
                                          "S3 ConformerEncoderLayer norm_conv");
    }
    const S3ConvolutionModuleForwardResult conv =
        s3_convolution_module_forward(info.convolution_module,
                                      hidden,
                                      weights.convolution_module,
                                      mask_pad,
                                      cnn_cache);
    result.cnn_cache = conv.cache;
    hidden = matcha_add_rank3_last_dim(conv.output,
                                       residual,
                                       "S3 ConformerEncoderLayer convolution");
    if (!info.normalize_before) {
      hidden = matcha_layer_norm_last_dim(hidden,
                                          info.size,
                                          weights.norm_conv_weight,
                                          weights.norm_conv_bias,
                                          true,
                                          info.layer_norm_eps,
                                          "S3 ConformerEncoderLayer norm_conv");
    }
  }

  residual = hidden;
  if (info.normalize_before) {
    hidden = matcha_layer_norm_last_dim(hidden,
                                        info.size,
                                        weights.norm_ff_weight,
                                        weights.norm_ff_bias,
                                        true,
                                        info.layer_norm_eps,
                                        "S3 ConformerEncoderLayer norm_ff");
  }
  FloatTensorData ff_output =
      s3_positionwise_feed_forward_forward(info.feed_forward, hidden, weights.feed_forward);
  if (std::abs(info.ff_scale - 1.0) > 1e-12) {
    for (float& value : ff_output.values) {
      value = static_cast<float>(static_cast<double>(value) * info.ff_scale);
    }
  }
  hidden = matcha_add_rank3_last_dim(ff_output,
                                     residual,
                                     "S3 ConformerEncoderLayer feed-forward");
  if (!info.normalize_before) {
    hidden = matcha_layer_norm_last_dim(hidden,
                                        info.size,
                                        weights.norm_ff_weight,
                                        weights.norm_ff_bias,
                                        true,
                                        info.layer_norm_eps,
                                        "S3 ConformerEncoderLayer norm_ff");
  }

  if (info.has_conv_module) {
    hidden = matcha_layer_norm_last_dim(hidden,
                                        info.size,
                                        weights.norm_final_weight,
                                        weights.norm_final_bias,
                                        true,
                                        info.layer_norm_eps,
                                        "S3 ConformerEncoderLayer norm_final");
  }

  result.output = hidden;
  result.mask = mask;
  return result;
}

S3ConformerEncoderLayerForwardResult s3_conformer_encoder_layer_forward(
    const S3ConformerEncoderLayerInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& pos_emb,
    const S3ConformerEncoderLayerWeights& weights) {
  return s3_conformer_encoder_layer_forward(info,
                                            x,
                                            mask,
                                            pos_emb,
                                            weights,
                                            nullptr,
                                            nullptr,
                                            nullptr);
}

S3ConformerEncoderLayerForwardResult s3_conformer_encoder_layer_forward(
    const S3ConformerEncoderLayerInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& pos_emb,
    const S3ConformerEncoderLayerWeights& weights,
    const FloatTensorData* mask_pad,
    const FloatTensorData* cnn_cache) {
  return s3_conformer_encoder_layer_forward(info,
                                            x,
                                            mask,
                                            pos_emb,
                                            weights,
                                            mask_pad,
                                            nullptr,
                                            cnn_cache);
}

Conv1dSpec downsample1d_conv_spec() {
  return {3, 2, 1, false, true};
}

Conv1dSpec upsample1d_conv_spec(bool use_conv, bool use_conv_transpose) {
  if (use_conv_transpose) {
    return {4, 2, 1, true, true};
  }
  if (use_conv) {
    return {3, 1, 1, false, true};
  }
  return {};
}

int64_t downsample1d_output_length(int64_t input_length) {
  if (input_length < 0) {
    throw Error("input_length must be non-negative");
  }
  return (input_length + 1) / 2;
}

int64_t upsample1d_output_length(int64_t input_length) {
  if (input_length < 0) {
    throw Error("input_length must be non-negative");
  }
  if (input_length > std::numeric_limits<int64_t>::max() / 2) {
    throw Error("upsample output length is too large");
  }
  return input_length * 2;
}

FloatTensorData downsample1d_forward(const FloatTensorData& input,
                                     const std::vector<float>& weight,
                                     const std::vector<float>& bias) {
  if (input.shape.size() != 3) {
    throw Error("Downsample1D input rank must be 3");
  }
  if (bias.empty()) {
    throw Error("Downsample1D bias must not be empty");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "Downsample1D input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error("Downsample1D input shape does not match values");
  }
  const int64_t channels = input.shape.at(1);
  const int64_t out_channels = static_cast<int64_t>(bias.size());
  const MatchaConv1dLayerInfo conv =
      matcha_conv1d_layer_info(channels, out_channels, 3, 2, 1, false, false, true);
  return matcha_conv1d_layer_forward(conv, input, weight, bias, "Downsample1D");
}

FloatTensorData upsample1d_forward(const FloatTensorData& input,
                                   const std::vector<float>& weight,
                                   const std::vector<float>& bias,
                                   bool use_conv,
                                   bool use_conv_transpose) {
  if (input.shape.size() != 3) {
    throw Error("Upsample1D input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(input.shape, "Upsample1D input shape is too large");
  if (input.values.size() != static_cast<size_t>(input_count)) {
    throw Error("Upsample1D input shape does not match values");
  }
  if (use_conv_transpose) {
    if (bias.empty()) {
      throw Error("Upsample1D bias must not be empty");
    }
    const int64_t channels = input.shape.at(1);
    const int64_t out_channels = static_cast<int64_t>(bias.size());
    const MatchaConv1dLayerInfo conv =
        matcha_conv1d_layer_info(channels, out_channels, 4, 2, 1, true, false, true);
    return matcha_conv1d_layer_forward(conv, input, weight, bias, "Upsample1D");
  }

  FloatTensorData output = nearest_upsample1d_forward(input, "Upsample1D");
  if (use_conv) {
    if (bias.empty()) {
      throw Error("Upsample1D bias must not be empty");
    }
    const int64_t channels = output.shape.at(1);
    const int64_t out_channels = static_cast<int64_t>(bias.size());
    const MatchaConv1dLayerInfo conv =
        matcha_conv1d_layer_info(channels, out_channels, 3, 1, 1, false, false, true);
    output = matcha_conv1d_layer_forward(conv, output, weight, bias, "Upsample1D");
  }
  return output;
}

std::vector<int64_t> drop_invalid_s3gen_tokens(const std::vector<int64_t>& tokens) {
  std::vector<int64_t> filtered;
  filtered.reserve(tokens.size());
  for (const int64_t token : tokens) {
    if (token >= 0 && token < kSpeechVocabSize) {
      filtered.push_back(token);
    }
  }
  return filtered;
}

std::vector<float> cfm_t_span(int64_t n_timesteps, const std::string& scheduler) {
  if (n_timesteps <= 0) {
    throw Error("n_timesteps must be positive");
  }

  constexpr double pi = 3.14159265358979323846264338327950288;
  std::vector<float> values(static_cast<size_t>(n_timesteps + 1), 0.0f);
  for (int64_t i = 0; i <= n_timesteps; ++i) {
    const double t = static_cast<double>(i) / static_cast<double>(n_timesteps);
    if (scheduler.empty() || scheduler == "linear") {
      values[static_cast<size_t>(i)] = static_cast<float>(t);
    } else if (scheduler == "cosine") {
      values[static_cast<size_t>(i)] = static_cast<float>(1.0 - std::cos(t * 0.5 * pi));
    } else {
      throw Error("unsupported CFM t_scheduler: " + scheduler);
    }
  }
  return values;
}

std::vector<float> cfm_conditional_flow(const std::vector<float>& x1,
                                        const std::vector<float>& z,
                                        const std::vector<float>& t,
                                        int64_t batch,
                                        int64_t channels,
                                        int64_t frames,
                                        double sigma_min) {
  if (batch <= 0 || channels <= 0 || frames <= 0) {
    throw Error("CFM conditional flow shape dimensions must be positive");
  }
  if (sigma_min < 0.0) {
    throw Error("CFM sigma_min must be non-negative");
  }
  const int64_t per_batch =
      checked_mul_positive(channels, frames, "CFM conditional flow shape is too large");
  const int64_t total =
      checked_mul_positive(batch, per_batch, "CFM conditional flow shape is too large");
  if (x1.size() != static_cast<size_t>(total) || z.size() != static_cast<size_t>(total)) {
    throw Error("CFM conditional flow tensor size does not match shape");
  }
  if (t.size() != 1 && t.size() != static_cast<size_t>(batch)) {
    throw Error("CFM timestep size must be scalar or batch-sized");
  }

  const double noise_scale = 1.0 - sigma_min;
  std::vector<float> y(static_cast<size_t>(total), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const double tb = static_cast<double>(t.size() == 1 ? t.front() : t[static_cast<size_t>(b)]);
    const double z_weight = 1.0 - (noise_scale * tb);
    for (int64_t i = 0; i < per_batch; ++i) {
      const size_t offset = static_cast<size_t>((b * per_batch) + i);
      y[offset] = static_cast<float>((z_weight * static_cast<double>(z[offset])) +
                                     (tb * static_cast<double>(x1[offset])));
    }
  }
  return y;
}

std::vector<float> cfm_vector_field_target(const std::vector<float>& x1,
                                           const std::vector<float>& z,
                                           double sigma_min) {
  if (x1.size() != z.size()) {
    throw Error("CFM vector field tensor sizes must match");
  }
  if (sigma_min < 0.0) {
    throw Error("CFM sigma_min must be non-negative");
  }

  const double noise_scale = 1.0 - sigma_min;
  std::vector<float> u(x1.size(), 0.0f);
  for (size_t i = 0; i < x1.size(); ++i) {
    u[i] = static_cast<float>(static_cast<double>(x1[i]) -
                              (noise_scale * static_cast<double>(z[i])));
  }
  return u;
}

std::vector<float> cfm_euler_step(const std::vector<float>& x,
                                  const std::vector<float>& dphi_dt,
                                  double dt) {
  if (x.size() != dphi_dt.size()) {
    throw Error("CFM Euler step tensor sizes must match");
  }

  std::vector<float> out(x.size(), 0.0f);
  for (size_t i = 0; i < x.size(); ++i) {
    out[i] = static_cast<float>(static_cast<double>(x[i]) +
                                (dt * static_cast<double>(dphi_dt[i])));
  }
  return out;
}

double cfm_estimator_mse_loss(const std::vector<float>& estimated,
                              const std::vector<float>& target,
                              const std::vector<float>& mask,
                              int64_t batch,
                              int64_t channels,
                              int64_t frames) {
  if (batch <= 0 || channels <= 0 || frames <= 0) {
    throw Error("CFM loss shape dimensions must be positive");
  }
  const int64_t per_batch =
      checked_mul_positive(channels, frames, "CFM loss shape is too large");
  const int64_t total = checked_mul_positive(batch, per_batch, "CFM loss shape is too large");
  const int64_t mask_total = checked_mul_positive(batch, frames, "CFM mask shape is too large");
  if (estimated.size() != static_cast<size_t>(total) ||
      target.size() != static_cast<size_t>(total)) {
    throw Error("CFM loss tensor size does not match shape");
  }
  if (mask.size() != static_cast<size_t>(mask_total)) {
    throw Error("CFM loss mask size does not match shape");
  }

  double squared_error_sum = 0.0;
  for (size_t i = 0; i < estimated.size(); ++i) {
    const double diff = static_cast<double>(estimated[i]) - static_cast<double>(target[i]);
    squared_error_sum += diff * diff;
  }

  double mask_sum = 0.0;
  for (const float value : mask) {
    mask_sum += static_cast<double>(value);
  }
  if (mask_sum <= 0.0) {
    throw Error("CFM loss mask sum must be positive");
  }
  return squared_error_sum / (mask_sum * static_cast<double>(channels));
}

std::vector<float> sinegen_voiced_mask(const std::vector<float>& f0,
                                       double voiced_threshold) {
  std::vector<float> uv;
  uv.reserve(f0.size());
  for (const float value : f0) {
    uv.push_back(static_cast<double>(value) > voiced_threshold ? 1.0f : 0.0f);
  }
  return uv;
}

std::vector<float> sinegen_noise_amplitudes(const std::vector<float>& f0,
                                            double sine_amp,
                                            double noise_std,
                                            double voiced_threshold) {
  if (sine_amp < 0.0) {
    throw Error("sine_amp must be non-negative");
  }
  if (noise_std < 0.0) {
    throw Error("noise_std must be non-negative");
  }

  const std::vector<float> uv = sinegen_voiced_mask(f0, voiced_threshold);
  std::vector<float> amplitudes;
  amplitudes.reserve(f0.size());
  for (const float voiced : uv) {
    amplitudes.push_back(static_cast<float>(
        static_cast<double>(voiced) * noise_std +
        (1.0 - static_cast<double>(voiced)) * sine_amp / 3.0));
  }
  return amplitudes;
}

std::vector<float> sinegen_sine_waves(const std::vector<float>& f0,
                                      int64_t batch,
                                      int64_t sample_len,
                                      int64_t harmonic_num,
                                      int sample_rate,
                                      double sine_amp,
                                      const std::vector<float>& phases) {
  if (batch <= 0 || sample_len <= 0) {
    throw Error("sinegen shape dimensions must be positive");
  }
  if (harmonic_num < 0) {
    throw Error("harmonic_num must be non-negative");
  }
  if (sample_rate <= 0) {
    throw Error("sample_rate must be positive");
  }
  if (sine_amp < 0.0) {
    throw Error("sine_amp must be non-negative");
  }
  if (f0.size() != static_cast<size_t>(batch * sample_len)) {
    throw Error("sinegen f0 size does not match shape");
  }

  const int64_t harmonics = harmonic_num + 1;
  if (!phases.empty() &&
      phases.size() != static_cast<size_t>(batch * harmonics)) {
    throw Error("sinegen phases size must be empty or [batch, harmonic_num + 1]");
  }

  constexpr double pi = 3.14159265358979323846264338327950288;
  std::vector<float> out(static_cast<size_t>(batch * harmonics * sample_len), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < harmonics; ++h) {
      double phase = phases.empty()
                         ? 0.0
                         : static_cast<double>(
                               phases[static_cast<size_t>(b * harmonics + h)]);
      double cumulative = 0.0;
      for (int64_t t = 0; t < sample_len; ++t) {
        const double value =
            static_cast<double>(f0[static_cast<size_t>(b * sample_len + t)]);
        cumulative += value * static_cast<double>(h + 1) /
                      static_cast<double>(sample_rate);
        const double theta = 2.0 * pi * std::fmod(cumulative, 1.0);
        const size_t offset =
            static_cast<size_t>((b * harmonics + h) * sample_len + t);
        out[offset] = static_cast<float>(sine_amp * std::sin(theta + phase));
      }
    }
  }
  return out;
}

std::vector<float> dynamic_range_compression(const std::vector<float>& values,
                                             double C,
                                             double clip_val) {
  if (!(C > 0.0)) {
    throw Error("compression scale C must be positive");
  }
  if (!(clip_val > 0.0)) {
    throw Error("compression clip_val must be positive");
  }

  std::vector<float> compressed;
  compressed.reserve(values.size());
  for (const float value : values) {
    const double clipped = std::max(static_cast<double>(value), clip_val);
    compressed.push_back(static_cast<float>(std::log(clipped * C)));
  }
  return compressed;
}

std::vector<float> spectral_normalize(const std::vector<float>& magnitudes) {
  return dynamic_range_compression(magnitudes);
}

std::vector<float> intmeanflow_time_mixer_weight(int64_t dims) {
  if (dims <= 0) {
    throw Error("dims must be positive");
  }

  std::vector<float> weight(static_cast<size_t>(dims * dims * 2), 0.0f);
  for (int64_t row = 0; row < dims; ++row) {
    weight[static_cast<size_t>(row * (dims * 2) + row)] = 1.0f;
  }
  return weight;
}

double swish(double x) {
  return x / (1.0 + std::exp(-x));
}

double silu(double x) {
  return swish(x);
}

double mish(double x) {
  double softplus = 0.0;
  if (x > 20.0) {
    softplus = x;
  } else if (x < -20.0) {
    softplus = std::exp(x);
  } else {
    softplus = std::log1p(std::exp(x));
  }
  return x * std::tanh(softplus);
}

double snake(double x, double alpha, double no_div_by_zero) {
  if (no_div_by_zero <= 0.0) {
    throw Error("snake no_div_by_zero must be positive");
  }
  const double wave = std::sin(x * alpha);
  return x + (1.0 / (alpha + no_div_by_zero)) * wave * wave;
}

double snake_beta(double x, double alpha, double beta, double no_div_by_zero) {
  if (no_div_by_zero <= 0.0) {
    throw Error("snake_beta no_div_by_zero must be positive");
  }
  const double wave = std::sin(x * alpha);
  return x + (1.0 / (beta + no_div_by_zero)) * wave * wave;
}

std::vector<float> sinusoidal_positional_embedding(const std::vector<float>& positions,
                                                   int64_t dim,
                                                   double scale) {
  if (positions.empty()) {
    throw Error("positions must not be empty");
  }
  if (dim <= 0 || dim % 2 != 0) {
    throw Error("sinusoidal positional embedding dim must be positive and even");
  }
  const int64_t half_dim = dim / 2;
  if (half_dim <= 1) {
    throw Error("sinusoidal positional embedding dim must be at least 4");
  }

  const double log_timescale = std::log(10000.0) / static_cast<double>(half_dim - 1);
  std::vector<double> frequencies(static_cast<size_t>(half_dim));
  for (int64_t i = 0; i < half_dim; ++i) {
    frequencies[static_cast<size_t>(i)] = std::exp(static_cast<double>(i) * -log_timescale);
  }

  std::vector<float> embedding(static_cast<size_t>(positions.size() * dim), 0.0f);
  for (size_t row = 0; row < positions.size(); ++row) {
    for (int64_t col = 0; col < half_dim; ++col) {
      const double value =
          scale * static_cast<double>(positions[row]) * frequencies[static_cast<size_t>(col)];
      embedding[row * static_cast<size_t>(dim) + static_cast<size_t>(col)] =
          static_cast<float>(std::sin(value));
      embedding[row * static_cast<size_t>(dim) + static_cast<size_t>(half_dim + col)] =
          static_cast<float>(std::cos(value));
    }
  }
  return embedding;
}

FloatMatrix matcha_sinusoidal_pos_embedding(const std::vector<float>& positions,
                                            int64_t dim,
                                            double scale) {
  FloatMatrix embedding;
  embedding.rows = static_cast<int64_t>(positions.size());
  embedding.cols = dim;
  embedding.values = sinusoidal_positional_embedding(positions, dim, scale);
  return embedding;
}

FloatMatrix transformer_positional_encoding(int64_t size, int64_t d_model, int64_t offset) {
  if (size < 0) {
    throw Error("positional encoding size must be non-negative");
  }
  if (offset < 0) {
    throw Error("positional encoding offset must be non-negative");
  }
  if (d_model <= 0 || d_model % 2 != 0) {
    throw Error("positional encoding d_model must be positive and even");
  }

  FloatMatrix encoding;
  encoding.rows = size;
  encoding.cols = d_model;
  encoding.values.assign(static_cast<size_t>(size * d_model), 0.0f);
  for (int64_t row = 0; row < size; ++row) {
    const double position = static_cast<double>(offset + row);
    for (int64_t col = 0; col < d_model; col += 2) {
      const double div =
          std::exp(static_cast<double>(col) * -(std::log(10000.0) /
                                                static_cast<double>(d_model)));
      encoding.values[matrix_offset(size, d_model, row, col)] =
          static_cast<float>(std::sin(position * div));
      encoding.values[matrix_offset(size, d_model, row, col + 1)] =
          static_cast<float>(std::cos(position * div));
    }
  }
  return encoding;
}

FloatMatrix whisper_positional_encoding(int64_t size, int64_t d_model, int64_t offset) {
  if (size < 0) {
    throw Error("Whisper positional encoding size must be non-negative");
  }
  if (offset < 0) {
    throw Error("Whisper positional encoding offset must be non-negative");
  }
  if (d_model <= 0 || d_model % 2 != 0) {
    throw Error("Whisper positional encoding d_model must be positive and even");
  }
  const int64_t half_dim = d_model / 2;
  if (half_dim <= 1) {
    throw Error("Whisper positional encoding d_model must be at least 4");
  }
  if (size > std::numeric_limits<int64_t>::max() - offset) {
    throw Error("Whisper positional encoding range is too large");
  }

  const double log_timescale = std::log(10000.0) / static_cast<double>(half_dim - 1);
  std::vector<double> inv_timescales(static_cast<size_t>(half_dim), 0.0);
  for (int64_t col = 0; col < half_dim; ++col) {
    inv_timescales[static_cast<size_t>(col)] =
        std::exp(-log_timescale * static_cast<double>(col));
  }

  FloatMatrix encoding;
  encoding.rows = size;
  encoding.cols = d_model;
  encoding.values.assign(static_cast<size_t>(size * d_model), 0.0f);
  for (int64_t row = 0; row < size; ++row) {
    const double position = static_cast<double>(offset + row);
    for (int64_t col = 0; col < half_dim; ++col) {
      const double value = position * inv_timescales[static_cast<size_t>(col)];
      encoding.values[matrix_offset(size, d_model, row, col)] =
          static_cast<float>(std::sin(value));
      encoding.values[matrix_offset(size, d_model, row, half_dim + col)] =
          static_cast<float>(std::cos(value));
    }
  }
  return encoding;
}

FloatMatrix no_positional_encoding(int64_t size, int64_t d_model) {
  if (size < 0) {
    throw Error("no positional encoding size must be non-negative");
  }
  if (d_model <= 0) {
    throw Error("no positional encoding d_model must be positive");
  }

  FloatMatrix encoding;
  encoding.rows = size;
  encoding.cols = d_model;
  encoding.values.assign(static_cast<size_t>(size * d_model), 0.0f);
  return encoding;
}

FloatMatrix espnet_relative_positional_encoding(int64_t size, int64_t d_model) {
  if (size <= 0) {
    throw Error("ESPnet relative positional encoding size must be positive");
  }
  if (d_model <= 0 || d_model % 2 != 0) {
    throw Error("ESPnet relative positional encoding d_model must be positive and even");
  }

  const FloatMatrix positive = transformer_positional_encoding(size, d_model);
  FloatMatrix relative;
  relative.rows = 2 * size - 1;
  relative.cols = d_model;
  relative.values.assign(static_cast<size_t>(relative.rows * relative.cols), 0.0f);

  int64_t out_row = 0;
  for (int64_t row = size - 1; row >= 0; --row) {
    for (int64_t col = 0; col < d_model; ++col) {
      relative.values[matrix_offset(relative.rows, relative.cols, out_row, col)] =
          positive.at(row, col);
    }
    ++out_row;
  }

  for (int64_t row = 1; row < size; ++row) {
    const double position = -static_cast<double>(row);
    for (int64_t col = 0; col < d_model; col += 2) {
      const double div =
          std::exp(static_cast<double>(col) * -(std::log(10000.0) /
                                                static_cast<double>(d_model)));
      relative.values[matrix_offset(relative.rows, relative.cols, out_row, col)] =
          static_cast<float>(std::sin(position * div));
      relative.values[matrix_offset(relative.rows, relative.cols, out_row, col + 1)] =
          static_cast<float>(std::cos(position * div));
    }
    ++out_row;
  }
  return relative;
}

std::vector<float> espnet_rel_shift(const std::vector<float>& values,
                                    int64_t batch,
                                    int64_t heads,
                                    int64_t time1,
                                    int64_t width) {
  if (batch <= 0 || heads <= 0 || time1 <= 0 || width <= 0) {
    throw Error("ESPnet rel_shift shape dimensions must be positive");
  }
  if (values.size() != static_cast<size_t>(batch * heads * time1 * width)) {
    throw Error("ESPnet rel_shift size does not match shape");
  }

  const int64_t padded_width = width + 1;
  std::vector<float> padded(
      static_cast<size_t>(batch * heads * time1 * padded_width), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t t = 0; t < time1; ++t) {
        for (int64_t w = 0; w < width; ++w) {
          const size_t src =
              static_cast<size_t>(((b * heads + h) * time1 + t) * width + w);
          const size_t dst =
              static_cast<size_t>(((b * heads + h) * time1 + t) * padded_width + w + 1);
          padded[dst] = values[src];
        }
      }
    }
  }

  const int64_t out_width = width / 2 + 1;
  std::vector<float> output(static_cast<size_t>(batch * heads * time1 * out_width), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t t = 0; t < time1; ++t) {
        for (int64_t w = 0; w < out_width; ++w) {
          const int64_t flat_after_slice = t * width + w;
          const int64_t viewed_row = flat_after_slice / time1 + 1;
          const int64_t viewed_col = flat_after_slice % time1;
          const size_t src =
              static_cast<size_t>(((b * heads + h) * padded_width + viewed_row) *
                                      time1 +
                                  viewed_col);
          const size_t dst =
              static_cast<size_t>(((b * heads + h) * time1 + t) * out_width + w);
          output[dst] = padded[src];
        }
      }
    }
  }
  return output;
}

std::vector<float> rotary_positional_embedding(const std::vector<float>& values,
                                               int64_t batch,
                                               int64_t heads,
                                               int64_t time,
                                               int64_t channels,
                                               int64_t rotary_dim,
                                               double base) {
  if (batch <= 0 || heads <= 0 || time <= 0 || channels <= 0) {
    throw Error("rotary positional embedding shape dimensions must be positive");
  }
  if (rotary_dim <= 0 || rotary_dim % 2 != 0) {
    throw Error("rotary positional embedding rotary_dim must be positive and even");
  }
  if (rotary_dim > channels) {
    throw Error("rotary positional embedding rotary_dim exceeds channels");
  }
  if (!(base > 0.0)) {
    throw Error("rotary positional embedding base must be positive");
  }
  if (values.size() != static_cast<size_t>(batch * heads * time * channels)) {
    throw Error("rotary positional embedding size does not match shape");
  }

  const int64_t half = rotary_dim / 2;
  std::vector<double> theta(static_cast<size_t>(half), 0.0);
  for (int64_t i = 0; i < half; ++i) {
    theta[static_cast<size_t>(i)] =
        1.0 / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(rotary_dim));
  }

  std::vector<float> output = values;
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < heads; ++h) {
      for (int64_t t = 0; t < time; ++t) {
        const size_t frame_offset =
            static_cast<size_t>(((b * heads + h) * time + t) * channels);
        for (int64_t c = 0; c < rotary_dim; ++c) {
          const int64_t theta_index = c % half;
          const double angle = static_cast<double>(t) * theta[static_cast<size_t>(theta_index)];
          const double cos_value = std::cos(angle);
          const double sin_value = std::sin(angle);
          const float x = values[frame_offset + static_cast<size_t>(c)];
          const float neg_half =
              c < half
                  ? -values[frame_offset + static_cast<size_t>(c + half)]
                  : values[frame_offset + static_cast<size_t>(c - half)];
          output[frame_offset + static_cast<size_t>(c)] =
              static_cast<float>(static_cast<double>(x) * cos_value +
                                 static_cast<double>(neg_half) * sin_value);
        }
      }
    }
  }
  return output;
}

FloatMatrix pad_list(const std::vector<std::vector<float>>& sequences, float pad_value) {
  if (sequences.empty()) {
    throw Error("sequences must not be empty");
  }

  int64_t max_len = 0;
  for (const auto& sequence : sequences) {
    max_len = std::max(max_len, static_cast<int64_t>(sequence.size()));
  }

  FloatMatrix padded;
  padded.rows = static_cast<int64_t>(sequences.size());
  padded.cols = max_len;
  padded.values.assign(static_cast<size_t>(padded.rows * padded.cols), pad_value);
  for (int64_t row = 0; row < padded.rows; ++row) {
    const auto& sequence = sequences[static_cast<size_t>(row)];
    std::copy(sequence.begin(), sequence.end(),
              padded.values.begin() + static_cast<ptrdiff_t>(row * padded.cols));
  }
  return padded;
}

FloatTensorData repeat_batch_dim(const std::vector<float>& values,
                                 const std::vector<int64_t>& shape,
                                 int64_t batch,
                                 int64_t ndim) {
  if (batch <= 0) {
    throw Error("batch must be positive");
  }
  if (ndim < 0) {
    throw Error("ndim must be non-negative");
  }
  if (static_cast<int64_t>(shape.size()) > ndim) {
    throw Error("tensor rank exceeds ndim");
  }

  int64_t element_count = 1;
  for (const int64_t dim : shape) {
    if (dim < 0) {
      throw Error("tensor shape dimensions must be non-negative");
    }
    if (dim == 0) {
      element_count = 0;
    } else if (element_count != 0) {
      element_count = checked_mul_positive(element_count, dim, "tensor shape is too large");
    }
  }
  if (values.size() != static_cast<size_t>(element_count)) {
    throw Error("tensor shape does not match values");
  }

  FloatTensorData output;
  output.shape = shape;
  while (static_cast<int64_t>(output.shape.size()) < ndim) {
    output.shape.insert(output.shape.begin(), 1);
  }
  output.values = values;
  if (batch > 1 && ndim > 0 && !output.shape.empty() && output.shape.front() == 1) {
    std::vector<float> repeated;
    repeated.reserve(output.values.size() * static_cast<size_t>(batch));
    for (int64_t i = 0; i < batch; ++i) {
      repeated.insert(repeated.end(), output.values.begin(), output.values.end());
    }
    output.values = std::move(repeated);
    output.shape.front() = batch;
  }
  return output;
}

std::vector<float> statistics_pooling(const std::vector<float>& values,
                                      int64_t channels,
                                      int64_t frames,
                                      bool unbiased) {
  if (channels <= 0 || frames <= 0) {
    throw Error("statistics_pooling dimensions must be positive");
  }
  if (values.size() != static_cast<size_t>(channels * frames)) {
    throw Error("statistics_pooling size does not match shape");
  }
  if (unbiased && frames < 2) {
    throw Error("statistics_pooling unbiased std requires at least two frames");
  }

  std::vector<float> stats(static_cast<size_t>(channels * 2), 0.0f);
  for (int64_t channel = 0; channel < channels; ++channel) {
    double mean = 0.0;
    for (int64_t frame = 0; frame < frames; ++frame) {
      mean += values[static_cast<size_t>(channel * frames + frame)];
    }
    mean /= static_cast<double>(frames);
    stats[static_cast<size_t>(channel)] = static_cast<float>(mean);

    double variance = 0.0;
    for (int64_t frame = 0; frame < frames; ++frame) {
      const double delta =
          static_cast<double>(values[static_cast<size_t>(channel * frames + frame)]) - mean;
      variance += delta * delta;
    }
    variance /= static_cast<double>(unbiased ? frames - 1 : frames);
    stats[static_cast<size_t>(channels + channel)] = static_cast<float>(std::sqrt(variance));
  }
  return stats;
}

std::vector<float> segment_pooling(const std::vector<float>& values,
                                   int64_t channels,
                                   int64_t frames,
                                   int64_t segment_length,
                                   const std::string& mode) {
  if (channels <= 0 || frames <= 0 || segment_length <= 0) {
    throw Error("segment_pooling dimensions must be positive");
  }
  if (values.size() != static_cast<size_t>(channels * frames)) {
    throw Error("segment_pooling size does not match shape");
  }
  if (mode != "avg" && mode != "max") {
    throw Error("segment_pooling mode must be avg or max");
  }

  std::vector<float> output(static_cast<size_t>(channels * frames), 0.0f);
  for (int64_t channel = 0; channel < channels; ++channel) {
    for (int64_t start = 0; start < frames; start += segment_length) {
      const int64_t end = std::min(frames, start + segment_length);
      float pooled = values[static_cast<size_t>(channel * frames + start)];
      if (mode == "avg") {
        double sum = 0.0;
        for (int64_t frame = start; frame < end; ++frame) {
          sum += values[static_cast<size_t>(channel * frames + frame)];
        }
        pooled = static_cast<float>(sum / static_cast<double>(end - start));
      } else {
        for (int64_t frame = start + 1; frame < end; ++frame) {
          pooled = std::max(pooled, values[static_cast<size_t>(channel * frames + frame)]);
        }
      }

      for (int64_t frame = start; frame < end; ++frame) {
        output[static_cast<size_t>(channel * frames + frame)] = pooled;
      }
    }
  }
  return output;
}

std::vector<NonlinearLayerKind> parse_nonlinear_config(const std::string& config_str) {
  if (config_str.empty()) {
    throw Error("nonlinear config must not be empty");
  }

  std::vector<NonlinearLayerKind> layers;
  size_t start = 0;
  while (start <= config_str.size()) {
    const size_t end = config_str.find('-', start);
    const std::string name =
        config_str.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (name.empty()) {
      throw Error("nonlinear config contains an empty module name");
    }
    if (name == "relu") {
      layers.push_back(NonlinearLayerKind::Relu);
    } else if (name == "prelu") {
      layers.push_back(NonlinearLayerKind::PRelu);
    } else if (name == "batchnorm") {
      layers.push_back(NonlinearLayerKind::BatchNorm);
    } else if (name == "batchnorm_") {
      layers.push_back(NonlinearLayerKind::BatchNormNoAffine);
    } else {
      throw Error("unexpected nonlinear module: " + name);
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return layers;
}

static int64_t xvector_next_power_of_two(int64_t value) {
  if (value < 0) {
    throw Error("xvector fbank window size must be non-negative");
  }
  int64_t result = 1;
  while (result < value) {
    if (result > std::numeric_limits<int64_t>::max() / 2) {
      throw Error("xvector fbank padded window size is too large");
    }
    result *= 2;
  }
  return result;
}

static double xvector_mel_scale(double freq) {
  return 1127.0 * std::log(1.0 + freq / 700.0);
}

static std::vector<float> xvector_kaldi_mel_banks(int64_t num_bins,
                                                  int64_t padded_window_size,
                                                  int sample_rate) {
  if (num_bins <= 3 || padded_window_size <= 0 || sample_rate <= 0) {
    throw Error("xvector fbank mel-bank dimensions must be positive");
  }
  if ((padded_window_size % 2) != 0) {
    throw Error("xvector fbank padded window size must be even");
  }
  const int64_t num_fft_bins = padded_window_size / 2;
  const double nyquist = 0.5 * static_cast<double>(sample_rate);
  const double low_freq = 20.0;
  const double high_freq = nyquist;
  if (!(0.0 <= low_freq && low_freq < nyquist && high_freq <= nyquist &&
        low_freq < high_freq)) {
    throw Error("xvector fbank bad mel frequency bounds");
  }

  const double fft_bin_width =
      static_cast<double>(sample_rate) / static_cast<double>(padded_window_size);
  const double mel_low_freq = xvector_mel_scale(low_freq);
  const double mel_high_freq = xvector_mel_scale(high_freq);
  const double mel_freq_delta =
      (mel_high_freq - mel_low_freq) / static_cast<double>(num_bins + 1);

  std::vector<float> banks(static_cast<size_t>(num_bins * num_fft_bins), 0.0f);
  for (int64_t bin = 0; bin < num_bins; ++bin) {
    const double left_mel = mel_low_freq + static_cast<double>(bin) * mel_freq_delta;
    const double center_mel = mel_low_freq + static_cast<double>(bin + 1) * mel_freq_delta;
    const double right_mel = mel_low_freq + static_cast<double>(bin + 2) * mel_freq_delta;
    for (int64_t fft_bin = 0; fft_bin < num_fft_bins; ++fft_bin) {
      const double mel = xvector_mel_scale(fft_bin_width * static_cast<double>(fft_bin));
      const double up_slope = (mel - left_mel) / (center_mel - left_mel);
      const double down_slope = (right_mel - mel) / (right_mel - center_mel);
      banks.at(static_cast<size_t>(bin * num_fft_bins + fft_bin)) =
          static_cast<float>(std::max(0.0, std::min(up_slope, down_slope)));
    }
  }
  return banks;
}

FloatTensorData xvector_kaldi_fbank(const std::vector<float>& audio,
                                    int64_t num_mel_bins,
                                    int sample_rate) {
  if (audio.empty()) {
    throw Error("xvector fbank audio must not be empty");
  }
  if (num_mel_bins <= 0) {
    throw Error("xvector fbank num_mel_bins must be positive");
  }
  if (sample_rate <= 0) {
    throw Error("xvector fbank sample_rate must be positive");
  }

  constexpr double kKaldiPi = 3.141592653589793238462643383279502884;
  constexpr double kFrameLengthMs = 25.0;
  constexpr double kFrameShiftMs = 10.0;
  constexpr double kPreemphasis = 0.97;
  constexpr double kBlackmanCoeff = 0.42;
  constexpr bool kRoundToPowerOfTwo = true;
  const int64_t window_shift =
      static_cast<int64_t>(static_cast<double>(sample_rate) * kFrameShiftMs * 0.001);
  const int64_t window_size =
      static_cast<int64_t>(static_cast<double>(sample_rate) * kFrameLengthMs * 0.001);
  if (window_size < 2 || static_cast<int64_t>(audio.size()) < window_size) {
    throw Error("xvector fbank window size must be in [2, audio length]");
  }
  if (window_shift <= 0) {
    throw Error("xvector fbank window shift must be positive");
  }
  const int64_t padded_window_size =
      kRoundToPowerOfTwo ? xvector_next_power_of_two(window_size) : window_size;
  if ((padded_window_size % 2) != 0) {
    throw Error("xvector fbank padded window size must be even");
  }
  const int64_t frame_count =
      1 + (static_cast<int64_t>(audio.size()) - window_size) / window_shift;
  if (frame_count <= 0) {
    throw Error("xvector fbank frame count must be positive");
  }
  const int64_t spectrum_bins = padded_window_size / 2 + 1;
  const int64_t mel_fft_bins = padded_window_size / 2;
  const std::vector<float> mel_banks =
      xvector_kaldi_mel_banks(num_mel_bins, padded_window_size, sample_rate);

  std::vector<double> window(static_cast<size_t>(window_size), 0.0);
  for (int64_t i = 0; i < window_size; ++i) {
    const double hann =
        0.5 - 0.5 * std::cos((2.0 * kKaldiPi * static_cast<double>(i)) /
                             static_cast<double>(window_size - 1));
    (void)kBlackmanCoeff;
    window.at(static_cast<size_t>(i)) = std::pow(hann, 0.85);
  }

  std::vector<double> cos_table(static_cast<size_t>(spectrum_bins * padded_window_size));
  std::vector<double> sin_table(static_cast<size_t>(spectrum_bins * padded_window_size));
  for (int64_t freq = 0; freq < spectrum_bins; ++freq) {
    for (int64_t sample = 0; sample < padded_window_size; ++sample) {
      const double angle = -2.0 * kKaldiPi *
                           static_cast<double>(freq * sample) /
                           static_cast<double>(padded_window_size);
      const size_t offset = static_cast<size_t>(freq * padded_window_size + sample);
      cos_table.at(offset) = std::cos(angle);
      sin_table.at(offset) = std::sin(angle);
    }
  }

  FloatTensorData output;
  output.shape = {frame_count, num_mel_bins};
  output.values.assign(static_cast<size_t>(frame_count * num_mel_bins), 0.0f);
  std::vector<double> frame(static_cast<size_t>(padded_window_size), 0.0);
  std::vector<double> power(static_cast<size_t>(spectrum_bins), 0.0);
  for (int64_t frame_index = 0; frame_index < frame_count; ++frame_index) {
    std::fill(frame.begin(), frame.end(), 0.0);
    const int64_t frame_start = frame_index * window_shift;
    double mean = 0.0;
    for (int64_t sample = 0; sample < window_size; ++sample) {
      mean += static_cast<double>(audio.at(static_cast<size_t>(frame_start + sample)));
    }
    mean /= static_cast<double>(window_size);
    for (int64_t sample = 0; sample < window_size; ++sample) {
      frame.at(static_cast<size_t>(sample)) =
          static_cast<double>(audio.at(static_cast<size_t>(frame_start + sample))) - mean;
    }
    for (int64_t sample = window_size - 1; sample >= 1; --sample) {
      frame.at(static_cast<size_t>(sample)) -=
          kPreemphasis * frame.at(static_cast<size_t>(sample - 1));
    }
    frame.at(0) *= 1.0 - kPreemphasis;
    for (int64_t sample = 0; sample < window_size; ++sample) {
      frame.at(static_cast<size_t>(sample)) *= window.at(static_cast<size_t>(sample));
    }

    for (int64_t freq = 0; freq < spectrum_bins; ++freq) {
      double real = 0.0;
      double imag = 0.0;
      for (int64_t sample = 0; sample < padded_window_size; ++sample) {
        const size_t table_offset = static_cast<size_t>(freq * padded_window_size + sample);
        const double value = frame.at(static_cast<size_t>(sample));
        real += value * cos_table.at(table_offset);
        imag += value * sin_table.at(table_offset);
      }
      power.at(static_cast<size_t>(freq)) = real * real + imag * imag;
    }

    for (int64_t mel = 0; mel < num_mel_bins; ++mel) {
      double energy = 0.0;
      for (int64_t freq = 0; freq < mel_fft_bins; ++freq) {
        energy += static_cast<double>(
                      mel_banks.at(static_cast<size_t>(mel * mel_fft_bins + freq))) *
                  power.at(static_cast<size_t>(freq));
      }
      energy = std::max(energy, static_cast<double>(std::numeric_limits<float>::epsilon()));
      output.values.at(static_cast<size_t>(frame_index * num_mel_bins + mel)) =
          static_cast<float>(std::log(energy));
    }
  }
  return output;
}

XVectorExtractFeatureResult xvector_extract_feature(const std::vector<Audio>& audio,
                                                    int64_t num_mel_bins) {
  if (audio.empty()) {
    throw Error("xvector extract_feature audio list must not be empty");
  }
  if (num_mel_bins <= 0) {
    throw Error("xvector extract_feature num_mel_bins must be positive");
  }

  std::vector<FloatTensorData> features;
  features.reserve(audio.size());
  XVectorExtractFeatureResult result;
  result.feature_lengths.reserve(audio.size());
  result.feature_times.reserve(audio.size());
  int64_t max_frames = 0;
  for (const Audio& item : audio) {
    if (item.sample_rate != kS3SampleRate) {
      throw Error("xvector extract_feature audio sample_rate must be kS3SampleRate");
    }
    FloatTensorData feature = xvector_kaldi_fbank(item.samples, num_mel_bins, item.sample_rate);
    if (feature.shape.size() != 2 || feature.shape.at(1) != num_mel_bins) {
      throw Error("xvector extract_feature fbank shape drifted");
    }
    const int64_t frames = feature.shape.at(0);
    const int64_t count =
        checked_shape_count(feature.shape, "xvector extract_feature shape is too large");
    if (feature.values.size() != static_cast<size_t>(count)) {
      throw Error("xvector extract_feature fbank shape does not match values");
    }
    for (int64_t mel = 0; mel < num_mel_bins; ++mel) {
      double mean = 0.0;
      for (int64_t frame = 0; frame < frames; ++frame) {
        mean += static_cast<double>(
            feature.values.at(static_cast<size_t>(frame * num_mel_bins + mel)));
      }
      mean /= static_cast<double>(frames);
      for (int64_t frame = 0; frame < frames; ++frame) {
        float& value =
            feature.values.at(static_cast<size_t>(frame * num_mel_bins + mel));
        value = static_cast<float>(static_cast<double>(value) - mean);
      }
    }
    max_frames = std::max(max_frames, frames);
    result.feature_lengths.push_back(frames);
    result.feature_times.push_back(static_cast<int64_t>(item.samples.size()));
    features.push_back(std::move(feature));
  }

  const int64_t batch = static_cast<int64_t>(audio.size());
  result.features.shape = {batch, max_frames, num_mel_bins};
  const int64_t output_count = checked_shape_count(result.features.shape,
                                                  "xvector extract_feature output is too large");
  result.features.values.assign(static_cast<size_t>(output_count), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    const FloatTensorData& feature = features.at(static_cast<size_t>(b));
    const int64_t frames = feature.shape.at(0);
    for (int64_t frame = 0; frame < frames; ++frame) {
      for (int64_t mel = 0; mel < num_mel_bins; ++mel) {
        result.features.values.at(static_cast<size_t>((b * max_frames + frame) *
                                                          num_mel_bins +
                                                      mel)) =
            feature.values.at(static_cast<size_t>(frame * num_mel_bins + mel));
      }
    }
  }
  return result;
}

static HifiganConv1dWeights xvector_conv1d_weights_from_state_dict_internal(
    const HifiganConv1dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 || info.kernel_size <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  const std::vector<int64_t> weight_shape =
      info.transposed
          ? std::vector<int64_t>{info.in_channels, info.out_channels, info.kernel_size}
          : std::vector<int64_t>{info.out_channels, info.in_channels, info.kernel_size};
  HifiganConv1dWeights weights;
  weights.weight =
      require_named_tensor_values(tensors, prefix + "weight", weight_shape, owner);
  if (info.bias) {
    weights.bias =
        require_named_tensor_values(tensors, prefix + "bias", {info.out_channels}, owner);
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error(std::string(owner) + " bias tensor present for bias-free layer: " +
                prefix + "bias");
  }
  return weights;
}

static XVectorConv2dWeights xvector_conv2d_weights_from_state_dict_internal(
    const XVectorConv2dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 ||
      info.kernel_height <= 0 || info.kernel_width <= 0) {
    throw Error(std::string(owner) + " state_dict dimensions must be positive");
  }
  XVectorConv2dWeights weights;
  weights.weight = require_named_tensor_values(
      tensors,
      prefix + "weight",
      {info.out_channels, info.in_channels, info.kernel_height, info.kernel_width},
      owner);
  if (info.bias) {
    weights.bias =
        require_named_tensor_values(tensors, prefix + "bias", {info.out_channels}, owner);
  } else if (find_named_tensor(tensors, prefix + "bias") != nullptr) {
    throw Error(std::string(owner) + " bias tensor present for bias-free layer: " +
                prefix + "bias");
  }
  return weights;
}

struct XVectorBatchNormStateDictWeights {
  std::vector<float> weight;
  std::vector<float> bias;
  std::vector<float> running_mean;
  std::vector<float> running_var;
};

static XVectorBatchNormStateDictWeights xvector_batch_norm_weights_from_state_dict(
    int64_t channels,
    bool affine,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner) {
  if (channels <= 0) {
    throw Error(std::string(owner) + " state_dict channels must be positive");
  }
  XVectorBatchNormStateDictWeights weights;
  if (affine) {
    weights.weight =
        require_named_tensor_values(tensors, prefix + "weight", {channels}, owner);
    weights.bias =
        require_named_tensor_values(tensors, prefix + "bias", {channels}, owner);
  } else {
    if (find_named_tensor(tensors, prefix + "weight") != nullptr ||
        find_named_tensor(tensors, prefix + "bias") != nullptr) {
      throw Error(std::string(owner) +
                  " affine tensor present for affine-free BatchNorm: " + prefix);
    }
  }
  weights.running_mean =
      require_named_tensor_values(tensors, prefix + "running_mean", {channels}, owner);
  weights.running_var =
      require_named_tensor_values(tensors, prefix + "running_var", {channels}, owner);
  return weights;
}

static void xvector_load_nonlinear_weights_from_state_dict(
    const std::vector<NonlinearLayerKind>& nonlinear,
    int64_t channels,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix,
    const char* owner,
    std::vector<float>& batch_norm_weight,
    std::vector<float>& batch_norm_bias,
    std::vector<float>& batch_norm_running_mean,
    std::vector<float>& batch_norm_running_var,
    std::vector<float>& prelu_weight) {
  bool has_batch_norm = false;
  bool batch_norm_affine = false;
  bool has_prelu = false;
  for (const NonlinearLayerKind layer : nonlinear) {
    if (layer == NonlinearLayerKind::BatchNorm ||
        layer == NonlinearLayerKind::BatchNormNoAffine) {
      has_batch_norm = true;
      if (layer == NonlinearLayerKind::BatchNorm) {
        batch_norm_affine = true;
      }
    } else if (layer == NonlinearLayerKind::PRelu) {
      has_prelu = true;
    }
  }

  if (has_batch_norm) {
    const XVectorBatchNormStateDictWeights batch_norm =
        xvector_batch_norm_weights_from_state_dict(channels,
                                                   batch_norm_affine,
                                                   tensors,
                                                   prefix + "batchnorm.",
                                                   owner);
    batch_norm_weight = batch_norm.weight;
    batch_norm_bias = batch_norm.bias;
    batch_norm_running_mean = batch_norm.running_mean;
    batch_norm_running_var = batch_norm.running_var;
  }
  if (has_prelu) {
    prelu_weight =
        require_named_tensor_values(tensors, prefix + "prelu.weight", {channels}, owner);
  }
}

XVectorConv2dWeights xvector_conv2d_weights_from_state_dict(
    const XVectorConv2dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  return xvector_conv2d_weights_from_state_dict_internal(
      info, tensors, prefix, "xvector Conv2d");
}

XVectorTdnnLayerWeights xvector_tdnn_layer_weights_from_state_dict(
    const XVectorTdnnLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorTdnnLayerWeights weights;
  weights.linear = xvector_conv1d_weights_from_state_dict_internal(
      info.linear, tensors, prefix + "linear.", "xvector TDNNLayer linear");
  xvector_load_nonlinear_weights_from_state_dict(info.nonlinear,
                                                 info.linear.out_channels,
                                                 tensors,
                                                 prefix + "nonlinear.",
                                                 "xvector TDNNLayer nonlinear",
                                                 weights.batch_norm_weight,
                                                 weights.batch_norm_bias,
                                                 weights.batch_norm_running_mean,
                                                 weights.batch_norm_running_var,
                                                 weights.prelu_weight);
  return weights;
}

XVectorTransitLayerWeights xvector_transit_layer_weights_from_state_dict(
    const XVectorTransitLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorTransitLayerWeights weights;
  xvector_load_nonlinear_weights_from_state_dict(info.nonlinear,
                                                 info.linear.in_channels,
                                                 tensors,
                                                 prefix + "nonlinear.",
                                                 "xvector TransitLayer nonlinear",
                                                 weights.batch_norm_weight,
                                                 weights.batch_norm_bias,
                                                 weights.batch_norm_running_mean,
                                                 weights.batch_norm_running_var,
                                                 weights.prelu_weight);
  weights.linear = xvector_conv1d_weights_from_state_dict_internal(
      info.linear, tensors, prefix + "linear.", "xvector TransitLayer linear");
  return weights;
}

XVectorDenseLayerWeights xvector_dense_layer_weights_from_state_dict(
    const XVectorDenseLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorDenseLayerWeights weights;
  weights.linear = xvector_conv1d_weights_from_state_dict_internal(
      info.linear, tensors, prefix + "linear.", "xvector DenseLayer linear");
  xvector_load_nonlinear_weights_from_state_dict(info.nonlinear,
                                                 info.linear.out_channels,
                                                 tensors,
                                                 prefix + "nonlinear.",
                                                 "xvector DenseLayer nonlinear",
                                                 weights.batch_norm_weight,
                                                 weights.batch_norm_bias,
                                                 weights.batch_norm_running_mean,
                                                 weights.batch_norm_running_var,
                                                 weights.prelu_weight);
  return weights;
}

XVectorCamLayerWeights xvector_cam_layer_weights_from_state_dict(
    const XVectorCamLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorCamLayerWeights weights;
  weights.linear_local = xvector_conv1d_weights_from_state_dict_internal(
      info.linear_local, tensors, prefix + "linear_local.", "xvector CAMLayer linear_local");
  weights.linear1 = xvector_conv1d_weights_from_state_dict_internal(
      info.linear1, tensors, prefix + "linear1.", "xvector CAMLayer linear1");
  weights.linear2 = xvector_conv1d_weights_from_state_dict_internal(
      info.linear2, tensors, prefix + "linear2.", "xvector CAMLayer linear2");
  return weights;
}

XVectorCamDenseTdnnLayerWeights xvector_cam_dense_tdnn_layer_weights_from_state_dict(
    const XVectorCamDenseTdnnLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorCamDenseTdnnLayerWeights weights;
  xvector_load_nonlinear_weights_from_state_dict(
      info.nonlinear1,
      info.linear1.in_channels,
      tensors,
      prefix + "nonlinear1.",
      "xvector CAMDenseTDNNLayer nonlinear1",
      weights.nonlinear1_batch_norm_weight,
      weights.nonlinear1_batch_norm_bias,
      weights.nonlinear1_batch_norm_running_mean,
      weights.nonlinear1_batch_norm_running_var,
      weights.nonlinear1_prelu_weight);
  weights.linear1 = xvector_conv1d_weights_from_state_dict_internal(
      info.linear1, tensors, prefix + "linear1.", "xvector CAMDenseTDNNLayer linear1");
  xvector_load_nonlinear_weights_from_state_dict(
      info.nonlinear2,
      info.linear1.out_channels,
      tensors,
      prefix + "nonlinear2.",
      "xvector CAMDenseTDNNLayer nonlinear2",
      weights.nonlinear2_batch_norm_weight,
      weights.nonlinear2_batch_norm_bias,
      weights.nonlinear2_batch_norm_running_mean,
      weights.nonlinear2_batch_norm_running_var,
      weights.nonlinear2_prelu_weight);
  weights.cam_layer =
      xvector_cam_layer_weights_from_state_dict(info.cam_layer, tensors, prefix + "cam_layer.");
  return weights;
}

XVectorCamDenseTdnnBlockWeights xvector_cam_dense_tdnn_block_weights_from_state_dict(
    const XVectorCamDenseTdnnBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorCamDenseTdnnBlockWeights weights;
  weights.layers.reserve(info.layers.size());
  for (size_t i = 0; i < info.layers.size(); ++i) {
    weights.layers.push_back(xvector_cam_dense_tdnn_layer_weights_from_state_dict(
        info.layers.at(i), tensors, prefix + "tdnnd" + std::to_string(i + 1) + "."));
  }
  return weights;
}

XVectorBasicResBlockWeights xvector_basic_res_block_weights_from_state_dict(
    const XVectorBasicResBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorBasicResBlockWeights weights;
  weights.conv1 = xvector_conv2d_weights_from_state_dict_internal(
      info.conv1, tensors, prefix + "conv1.", "xvector BasicResBlock conv1");
  XVectorBatchNormStateDictWeights bn =
      xvector_batch_norm_weights_from_state_dict(info.conv1.out_channels,
                                                 true,
                                                 tensors,
                                                 prefix + "bn1.",
                                                 "xvector BasicResBlock bn1");
  weights.bn1_weight = bn.weight;
  weights.bn1_bias = bn.bias;
  weights.bn1_running_mean = bn.running_mean;
  weights.bn1_running_var = bn.running_var;

  weights.conv2 = xvector_conv2d_weights_from_state_dict_internal(
      info.conv2, tensors, prefix + "conv2.", "xvector BasicResBlock conv2");
  bn = xvector_batch_norm_weights_from_state_dict(info.conv2.out_channels,
                                                  true,
                                                  tensors,
                                                  prefix + "bn2.",
                                                  "xvector BasicResBlock bn2");
  weights.bn2_weight = bn.weight;
  weights.bn2_bias = bn.bias;
  weights.bn2_running_mean = bn.running_mean;
  weights.bn2_running_var = bn.running_var;

  if (info.has_shortcut) {
    weights.shortcut = xvector_conv2d_weights_from_state_dict_internal(
        info.shortcut, tensors, prefix + "shortcut.0.", "xvector BasicResBlock shortcut");
    bn = xvector_batch_norm_weights_from_state_dict(info.shortcut.out_channels,
                                                    true,
                                                    tensors,
                                                    prefix + "shortcut.1.",
                                                    "xvector BasicResBlock shortcut_bn");
    weights.shortcut_bn_weight = bn.weight;
    weights.shortcut_bn_bias = bn.bias;
    weights.shortcut_bn_running_mean = bn.running_mean;
    weights.shortcut_bn_running_var = bn.running_var;
  } else if (find_named_tensor(tensors, prefix + "shortcut.0.weight") != nullptr) {
    throw Error("xvector BasicResBlock shortcut tensor present for identity shortcut: " +
                prefix + "shortcut.0.weight");
  }
  return weights;
}

XVectorFcmWeights xvector_fcm_weights_from_state_dict(
    const XVectorFcmInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorFcmWeights weights;
  weights.conv1 = xvector_conv2d_weights_from_state_dict_internal(
      info.conv1, tensors, prefix + "conv1.", "xvector FCM conv1");
  XVectorBatchNormStateDictWeights bn =
      xvector_batch_norm_weights_from_state_dict(info.conv1.out_channels,
                                                 true,
                                                 tensors,
                                                 prefix + "bn1.",
                                                 "xvector FCM bn1");
  weights.bn1_weight = bn.weight;
  weights.bn1_bias = bn.bias;
  weights.bn1_running_mean = bn.running_mean;
  weights.bn1_running_var = bn.running_var;

  weights.layer1.reserve(info.layer1.size());
  for (size_t i = 0; i < info.layer1.size(); ++i) {
    weights.layer1.push_back(xvector_basic_res_block_weights_from_state_dict(
        info.layer1.at(i), tensors, prefix + "layer1." + std::to_string(i) + "."));
  }
  weights.layer2.reserve(info.layer2.size());
  for (size_t i = 0; i < info.layer2.size(); ++i) {
    weights.layer2.push_back(xvector_basic_res_block_weights_from_state_dict(
        info.layer2.at(i), tensors, prefix + "layer2." + std::to_string(i) + "."));
  }

  weights.conv2 = xvector_conv2d_weights_from_state_dict_internal(
      info.conv2, tensors, prefix + "conv2.", "xvector FCM conv2");
  bn = xvector_batch_norm_weights_from_state_dict(info.conv2.out_channels,
                                                  true,
                                                  tensors,
                                                  prefix + "bn2.",
                                                  "xvector FCM bn2");
  weights.bn2_weight = bn.weight;
  weights.bn2_bias = bn.bias;
  weights.bn2_running_mean = bn.running_mean;
  weights.bn2_running_var = bn.running_var;
  return weights;
}

static int64_t xvector_campplus_output_channels(const XVectorCampPlusInfo& info) {
  int64_t channels = info.tdnn.linear.out_channels;
  if (!info.transits.empty()) {
    channels = info.transits.back().linear.out_channels;
  }
  if (channels <= 0) {
    throw Error("xvector CAMPPlus output channel metadata must be positive");
  }
  if (info.output_level == "segment") {
    const int64_t expected_dense_channels =
        checked_mul_positive(channels, 2, "xvector CAMPPlus dense channel count is too large");
    if (info.dense.linear.in_channels > 0 &&
        info.dense.linear.in_channels != expected_dense_channels) {
      throw Error("xvector CAMPPlus dense input channels do not match output metadata");
    }
  }
  return channels;
}

XVectorCampPlusWeights xvector_campplus_weights_from_state_dict(
    const XVectorCampPlusInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix) {
  XVectorCampPlusWeights weights;
  weights.head = xvector_fcm_weights_from_state_dict(info.head, tensors, prefix + "head.");
  weights.tdnn = xvector_tdnn_layer_weights_from_state_dict(
      info.tdnn, tensors, prefix + "xvector.tdnn.");

  if (info.blocks.size() != info.transits.size()) {
    throw Error("xvector CAMPPlus state_dict block/transit metadata count mismatch");
  }
  weights.blocks.reserve(info.blocks.size());
  weights.transits.reserve(info.transits.size());
  for (size_t i = 0; i < info.blocks.size(); ++i) {
    const std::string index = std::to_string(i + 1);
    weights.blocks.push_back(xvector_cam_dense_tdnn_block_weights_from_state_dict(
        info.blocks.at(i), tensors, prefix + "xvector.block" + index + "."));
    weights.transits.push_back(xvector_transit_layer_weights_from_state_dict(
        info.transits.at(i), tensors, prefix + "xvector.transit" + index + "."));
  }

  xvector_load_nonlinear_weights_from_state_dict(info.out_nonlinear,
                                                 xvector_campplus_output_channels(info),
                                                 tensors,
                                                 prefix + "xvector.out_nonlinear.",
                                                 "xvector CAMPPlus out_nonlinear",
                                                 weights.out_batch_norm_weight,
                                                 weights.out_batch_norm_bias,
                                                 weights.out_batch_norm_running_mean,
                                                 weights.out_batch_norm_running_var,
                                                 weights.out_prelu_weight);
  if (info.output_level == "segment") {
    weights.dense = xvector_dense_layer_weights_from_state_dict(
        info.dense, tensors, prefix + "xvector.dense.");
  } else if (info.output_level != "frame") {
    throw Error("xvector CAMPPlus output_level must be segment or frame");
  }
  return weights;
}

XVectorCampPlusWeights xvector_campplus_weights_from_checkpoint(
    const XVectorCampPlusInfo& info,
    const std::string& path,
    const std::string& prefix) {
  return xvector_campplus_weights_from_state_dict(
      info, load_checkpoint_as_named_float_tensors(path), prefix);
}

XVectorTdnnLayerInfo xvector_tdnn_layer_info(int64_t in_channels,
                                             int64_t out_channels,
                                             int64_t kernel_size,
                                             int64_t stride,
                                             int64_t padding,
                                             int64_t dilation,
                                             bool bias,
                                             const std::string& config_str) {
  if (in_channels <= 0 || out_channels <= 0 || kernel_size <= 0 ||
      stride <= 0 || dilation <= 0) {
    throw Error("xvector TDNNLayer dimensions must be positive");
  }
  if (padding < 0) {
    if (kernel_size % 2 == 0) {
      throw Error("xvector TDNNLayer equal padding requires odd kernel size");
    }
    padding = ((kernel_size - 1) / 2) * dilation;
  }

  XVectorTdnnLayerInfo info;
  info.linear.in_channels = in_channels;
  info.linear.out_channels = out_channels;
  info.linear.kernel_size = kernel_size;
  info.linear.stride = stride;
  info.linear.padding = padding;
  info.linear.dilation = dilation;
  info.linear.bias = bias;
  info.linear.weight_norm = false;
  info.linear.weight_init_mean = 0.0;
  info.linear.weight_init_std = 0.0;
  info.nonlinear = parse_nonlinear_config(config_str);
  info.batch_norm_eps = 1e-5;
  return info;
}

void xvector_apply_nonlinear(FloatTensorData& hidden,
                             const std::vector<NonlinearLayerKind>& nonlinear,
                             const std::vector<float>& batch_norm_weight,
                             const std::vector<float>& batch_norm_bias,
                             const std::vector<float>& batch_norm_running_mean,
                             const std::vector<float>& batch_norm_running_var,
                             const std::vector<float>& prelu_weight,
                             double batch_norm_eps,
                             const char* owner) {
  if (hidden.shape.size() != 3) {
    throw Error(std::string(owner) + " hidden tensor rank must be 3");
  }
  const int64_t batch = hidden.shape.at(0);
  const int64_t channels = hidden.shape.at(1);
  const int64_t frames = hidden.shape.at(2);
  const std::string shape_message =
      std::string(owner) + " output shape is too large";
  const int64_t count =
      checked_shape_count(hidden.shape, shape_message.c_str());
  if (hidden.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }

  const auto require_batch_norm_stats = [&]() {
    if (batch_norm_running_mean.size() != static_cast<size_t>(channels) ||
        batch_norm_running_var.size() != static_cast<size_t>(channels)) {
      throw Error(std::string(owner) + " batchnorm running-stat size mismatch");
    }
  };
  const auto require_batch_norm_affine = [&]() {
    if (batch_norm_weight.size() != static_cast<size_t>(channels) ||
        batch_norm_bias.size() != static_cast<size_t>(channels)) {
      throw Error(std::string(owner) + " batchnorm affine size mismatch");
    }
  };

  for (const NonlinearLayerKind layer : nonlinear) {
    if (layer == NonlinearLayerKind::BatchNorm ||
        layer == NonlinearLayerKind::BatchNormNoAffine) {
      require_batch_norm_stats();
      const bool affine = layer == NonlinearLayerKind::BatchNorm;
      if (affine) {
        require_batch_norm_affine();
      }
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t c = 0; c < channels; ++c) {
          const double mean =
              static_cast<double>(batch_norm_running_mean.at(static_cast<size_t>(c)));
          const double var =
              static_cast<double>(batch_norm_running_var.at(static_cast<size_t>(c)));
          if (var < 0.0) {
            throw Error(std::string(owner) +
                        " batchnorm running variance must be non-negative");
          }
          const double scale =
              affine ? static_cast<double>(batch_norm_weight.at(static_cast<size_t>(c))) : 1.0;
          const double bias =
              affine ? static_cast<double>(batch_norm_bias.at(static_cast<size_t>(c))) : 0.0;
          const double denom = std::sqrt(var + batch_norm_eps);
          for (int64_t t = 0; t < frames; ++t) {
            const size_t offset =
                static_cast<size_t>((b * channels + c) * frames + t);
            hidden.values.at(offset) = static_cast<float>(
                ((static_cast<double>(hidden.values.at(offset)) - mean) / denom) *
                    scale +
                bias);
          }
        }
      }
    } else if (layer == NonlinearLayerKind::Relu) {
      for (float& value : hidden.values) {
        value = std::max(value, 0.0f);
      }
    } else if (layer == NonlinearLayerKind::PRelu) {
      if (prelu_weight.size() != static_cast<size_t>(channels)) {
        throw Error(std::string(owner) + " PReLU weight size mismatch");
      }
      for (int64_t b = 0; b < batch; ++b) {
        for (int64_t c = 0; c < channels; ++c) {
          const float slope = prelu_weight.at(static_cast<size_t>(c));
          for (int64_t t = 0; t < frames; ++t) {
            const size_t offset =
                static_cast<size_t>((b * channels + c) * frames + t);
            if (hidden.values.at(offset) < 0.0f) {
              hidden.values.at(offset) *= slope;
            }
          }
        }
      }
    }
  }
}

FloatTensorData xvector_tdnn_layer_forward(const XVectorTdnnLayerInfo& info,
                                           const FloatTensorData& x,
                                           const XVectorTdnnLayerWeights& weights) {
  FloatTensorData hidden =
      hifigan_conv1d_forward_internal(info.linear,
                                      x,
                                      weights.linear,
                                      "xvector TDNNLayer");
  xvector_apply_nonlinear(hidden,
                          info.nonlinear,
                          weights.batch_norm_weight,
                          weights.batch_norm_bias,
                          weights.batch_norm_running_mean,
                          weights.batch_norm_running_var,
                          weights.prelu_weight,
                          info.batch_norm_eps,
                          "xvector TDNNLayer");
  return hidden;
}

XVectorTransitLayerInfo xvector_transit_layer_info(int64_t in_channels,
                                                   int64_t out_channels,
                                                   bool bias,
                                                   const std::string& config_str) {
  if (in_channels <= 0 || out_channels <= 0) {
    throw Error("xvector TransitLayer dimensions must be positive");
  }
  XVectorTransitLayerInfo info;
  info.linear.in_channels = in_channels;
  info.linear.out_channels = out_channels;
  info.linear.kernel_size = 1;
  info.linear.stride = 1;
  info.linear.padding = 0;
  info.linear.dilation = 1;
  info.linear.bias = bias;
  info.linear.weight_norm = false;
  info.linear.weight_init_mean = 0.0;
  info.linear.weight_init_std = 0.0;
  info.nonlinear = parse_nonlinear_config(config_str);
  info.batch_norm_eps = 1e-5;
  return info;
}

FloatTensorData xvector_transit_layer_forward(
    const XVectorTransitLayerInfo& info,
    const FloatTensorData& x,
    const XVectorTransitLayerWeights& weights) {
  FloatTensorData hidden = x;
  xvector_apply_nonlinear(hidden,
                          info.nonlinear,
                          weights.batch_norm_weight,
                          weights.batch_norm_bias,
                          weights.batch_norm_running_mean,
                          weights.batch_norm_running_var,
                          weights.prelu_weight,
                          info.batch_norm_eps,
                          "xvector TransitLayer");
  return hifigan_conv1d_forward_internal(info.linear,
                                         hidden,
                                         weights.linear,
                                         "xvector TransitLayer");
}

XVectorDenseLayerInfo xvector_dense_layer_info(int64_t in_channels,
                                               int64_t out_channels,
                                               bool bias,
                                               const std::string& config_str) {
  if (in_channels <= 0 || out_channels <= 0) {
    throw Error("xvector DenseLayer dimensions must be positive");
  }
  XVectorDenseLayerInfo info;
  info.linear.in_channels = in_channels;
  info.linear.out_channels = out_channels;
  info.linear.kernel_size = 1;
  info.linear.stride = 1;
  info.linear.padding = 0;
  info.linear.dilation = 1;
  info.linear.bias = bias;
  info.linear.weight_norm = false;
  info.linear.weight_init_mean = 0.0;
  info.linear.weight_init_std = 0.0;
  info.nonlinear = parse_nonlinear_config(config_str);
  info.batch_norm_eps = 1e-5;
  return info;
}

FloatTensorData xvector_dense_layer_forward(const XVectorDenseLayerInfo& info,
                                            const FloatTensorData& x,
                                            const XVectorDenseLayerWeights& weights) {
  const bool squeeze = x.shape.size() == 2;
  if (!squeeze && x.shape.size() != 3) {
    throw Error("xvector DenseLayer input rank must be 2 or 3");
  }
  FloatTensorData input = x;
  if (squeeze) {
    const std::string shape_message = "xvector DenseLayer input shape is too large";
    const int64_t count =
        checked_shape_count(input.shape, shape_message.c_str());
    if (input.values.size() != static_cast<size_t>(count)) {
      throw Error("xvector DenseLayer tensor shape does not match values");
    }
    input.shape = {x.shape.at(0), x.shape.at(1), 1};
  }

  FloatTensorData hidden =
      hifigan_conv1d_forward_internal(info.linear,
                                      input,
                                      weights.linear,
                                      "xvector DenseLayer");
  xvector_apply_nonlinear(hidden,
                          info.nonlinear,
                          weights.batch_norm_weight,
                          weights.batch_norm_bias,
                          weights.batch_norm_running_mean,
                          weights.batch_norm_running_var,
                          weights.prelu_weight,
                          info.batch_norm_eps,
                          "xvector DenseLayer");
  if (squeeze) {
    if (hidden.shape.size() != 3 || hidden.shape.at(2) != 1) {
      throw Error("xvector DenseLayer squeezed output frame count drifted");
    }
    hidden.shape = {hidden.shape.at(0), hidden.shape.at(1)};
  }
  return hidden;
}

XVectorCamLayerInfo xvector_cam_layer_info(int64_t bn_channels,
                                           int64_t out_channels,
                                           int64_t kernel_size,
                                           int64_t stride,
                                           int64_t padding,
                                           int64_t dilation,
                                           bool bias,
                                           int64_t reduction,
                                           int64_t segment_length,
                                           const std::string& segment_pooling_mode) {
  if (bn_channels <= 0 || out_channels <= 0 || kernel_size <= 0 ||
      stride <= 0 || dilation <= 0 || reduction <= 0 || segment_length <= 0) {
    throw Error("xvector CAMLayer dimensions must be positive");
  }
  if (padding < 0) {
    throw Error("xvector CAMLayer padding must be non-negative");
  }
  if (segment_pooling_mode != "avg" && segment_pooling_mode != "max") {
    throw Error("xvector CAMLayer segment pooling mode must be avg or max");
  }
  const int64_t reduced_channels = bn_channels / reduction;
  if (reduced_channels <= 0) {
    throw Error("xvector CAMLayer reduction output channels must be positive");
  }

  const auto make_conv = [](int64_t in_channels,
                            int64_t out_channels,
                            int64_t kernel_size,
                            int64_t stride,
                            int64_t padding,
                            int64_t dilation,
                            bool bias) {
    HifiganConv1dInfo conv;
    conv.in_channels = in_channels;
    conv.out_channels = out_channels;
    conv.kernel_size = kernel_size;
    conv.stride = stride;
    conv.padding = padding;
    conv.dilation = dilation;
    conv.bias = bias;
    conv.weight_norm = false;
    conv.weight_init_mean = 0.0;
    conv.weight_init_std = 0.0;
    return conv;
  };

  XVectorCamLayerInfo info;
  info.linear_local =
      make_conv(bn_channels, out_channels, kernel_size, stride, padding, dilation, bias);
  info.linear1 = make_conv(bn_channels, reduced_channels, 1, 1, 0, 1, true);
  info.linear2 = make_conv(reduced_channels, out_channels, 1, 1, 0, 1, true);
  info.segment_length = segment_length;
  info.segment_pooling_mode = segment_pooling_mode;
  return info;
}

FloatTensorData xvector_cam_layer_forward(const XVectorCamLayerInfo& info,
                                          const FloatTensorData& x,
                                          const XVectorCamLayerWeights& weights) {
  FloatTensorData y =
      hifigan_conv1d_forward_internal(info.linear_local,
                                      x,
                                      weights.linear_local,
                                      "xvector CAMLayer linear_local");
  if (x.shape.size() != 3) {
    throw Error("xvector CAMLayer input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(x.shape, "xvector CAMLayer input shape is too large");
  if (x.values.size() != static_cast<size_t>(input_count)) {
    throw Error("xvector CAMLayer tensor shape does not match values");
  }
  if (info.segment_length <= 0) {
    throw Error("xvector CAMLayer segment length must be positive");
  }
  const int64_t batch = x.shape.at(0);
  const int64_t channels = x.shape.at(1);
  const int64_t frames = x.shape.at(2);
  if (batch <= 0 || channels <= 0 || frames <= 0) {
    throw Error("xvector CAMLayer input dimensions must be positive");
  }

  FloatTensorData context;
  context.shape = x.shape;
  context.values.assign(static_cast<size_t>(input_count), 0.0f);
  const int64_t batch_values_count =
      checked_mul_positive(channels, frames, "xvector CAMLayer batch slice is too large");
  for (int64_t b = 0; b < batch; ++b) {
    const size_t batch_offset = static_cast<size_t>(b * batch_values_count);
    std::vector<float> batch_values(x.values.begin() + static_cast<ptrdiff_t>(batch_offset),
                                    x.values.begin() +
                                        static_cast<ptrdiff_t>(batch_offset +
                                                               batch_values_count));
    const std::vector<float> pooled =
        segment_pooling(batch_values,
                        channels,
                        frames,
                        info.segment_length,
                        info.segment_pooling_mode);
    for (int64_t c = 0; c < channels; ++c) {
      double mean = 0.0;
      for (int64_t t = 0; t < frames; ++t) {
        mean += static_cast<double>(batch_values.at(static_cast<size_t>(c * frames + t)));
      }
      mean /= static_cast<double>(frames);
      for (int64_t t = 0; t < frames; ++t) {
        const size_t offset = static_cast<size_t>(batch_offset + c * frames + t);
        context.values.at(offset) =
            static_cast<float>(mean +
                               static_cast<double>(
                                   pooled.at(static_cast<size_t>(c * frames + t))));
      }
    }
  }

  FloatTensorData gate =
      hifigan_conv1d_forward_internal(info.linear1,
                                      context,
                                      weights.linear1,
                                      "xvector CAMLayer linear1");
  for (float& value : gate.values) {
    value = std::max(value, 0.0f);
  }
  gate = hifigan_conv1d_forward_internal(info.linear2,
                                         gate,
                                         weights.linear2,
                                         "xvector CAMLayer linear2");
  if (y.shape != gate.shape) {
    throw Error("xvector CAMLayer local and gate output shapes differ");
  }
  const int64_t output_count =
      checked_shape_count(y.shape, "xvector CAMLayer output shape is too large");
  if (y.values.size() != static_cast<size_t>(output_count) ||
      gate.values.size() != static_cast<size_t>(output_count)) {
    throw Error("xvector CAMLayer output tensor shape does not match values");
  }
  for (int64_t i = 0; i < output_count; ++i) {
    const double gate_value =
        1.0 / (1.0 + std::exp(-static_cast<double>(gate.values.at(static_cast<size_t>(i)))));
    y.values.at(static_cast<size_t>(i)) =
        static_cast<float>(static_cast<double>(y.values.at(static_cast<size_t>(i))) *
                           gate_value);
  }
  return y;
}

XVectorCamDenseTdnnLayerInfo xvector_cam_dense_tdnn_layer_info(
    int64_t in_channels,
    int64_t out_channels,
    int64_t bn_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t dilation,
    bool bias,
    const std::string& config_str,
    bool memory_efficient) {
  if (in_channels <= 0 || out_channels <= 0 || bn_channels <= 0 ||
      kernel_size <= 0 || stride <= 0 || dilation <= 0) {
    throw Error("xvector CAMDenseTDNNLayer dimensions must be positive");
  }
  if (kernel_size % 2 == 0) {
    throw Error("xvector CAMDenseTDNNLayer equal padding requires odd kernel size");
  }
  const int64_t padding = ((kernel_size - 1) / 2) * dilation;

  XVectorCamDenseTdnnLayerInfo info;
  info.nonlinear1 = parse_nonlinear_config(config_str);
  info.linear1.in_channels = in_channels;
  info.linear1.out_channels = bn_channels;
  info.linear1.kernel_size = 1;
  info.linear1.stride = 1;
  info.linear1.padding = 0;
  info.linear1.dilation = 1;
  info.linear1.bias = false;
  info.linear1.weight_norm = false;
  info.linear1.weight_init_mean = 0.0;
  info.linear1.weight_init_std = 0.0;
  info.nonlinear2 = parse_nonlinear_config(config_str);
  info.cam_layer = xvector_cam_layer_info(bn_channels,
                                          out_channels,
                                          kernel_size,
                                          stride,
                                          padding,
                                          dilation,
                                          bias);
  info.batch_norm_eps = 1e-5;
  info.memory_efficient = memory_efficient;
  return info;
}

FloatTensorData xvector_cam_dense_tdnn_layer_forward(
    const XVectorCamDenseTdnnLayerInfo& info,
    const FloatTensorData& x,
    const XVectorCamDenseTdnnLayerWeights& weights) {
  FloatTensorData hidden = x;
  xvector_apply_nonlinear(hidden,
                          info.nonlinear1,
                          weights.nonlinear1_batch_norm_weight,
                          weights.nonlinear1_batch_norm_bias,
                          weights.nonlinear1_batch_norm_running_mean,
                          weights.nonlinear1_batch_norm_running_var,
                          weights.nonlinear1_prelu_weight,
                          info.batch_norm_eps,
                          "xvector CAMDenseTDNNLayer nonlinear1");
  hidden = hifigan_conv1d_forward_internal(info.linear1,
                                           hidden,
                                           weights.linear1,
                                           "xvector CAMDenseTDNNLayer linear1");
  xvector_apply_nonlinear(hidden,
                          info.nonlinear2,
                          weights.nonlinear2_batch_norm_weight,
                          weights.nonlinear2_batch_norm_bias,
                          weights.nonlinear2_batch_norm_running_mean,
                          weights.nonlinear2_batch_norm_running_var,
                          weights.nonlinear2_prelu_weight,
                          info.batch_norm_eps,
                          "xvector CAMDenseTDNNLayer nonlinear2");
  return xvector_cam_layer_forward(info.cam_layer, hidden, weights.cam_layer);
}

XVectorCamDenseTdnnBlockInfo xvector_cam_dense_tdnn_block_info(
    int64_t num_layers,
    int64_t in_channels,
    int64_t out_channels,
    int64_t bn_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t dilation,
    bool bias,
    const std::string& config_str,
    bool memory_efficient) {
  if (num_layers <= 0 || in_channels <= 0 || out_channels <= 0 || bn_channels <= 0) {
    throw Error("xvector CAMDenseTDNNBlock dimensions must be positive");
  }

  XVectorCamDenseTdnnBlockInfo info;
  info.layers.reserve(static_cast<size_t>(num_layers));
  for (int64_t i = 0; i < num_layers; ++i) {
    const int64_t layer_in_channels = checked_add_positive(
        in_channels,
        checked_mul_positive(i,
                             out_channels,
                             "xvector CAMDenseTDNNBlock channel count is too large"),
        "xvector CAMDenseTDNNBlock channel count is too large");
    info.layers.push_back(xvector_cam_dense_tdnn_layer_info(layer_in_channels,
                                                            out_channels,
                                                            bn_channels,
                                                            kernel_size,
                                                            stride,
                                                            dilation,
                                                            bias,
                                                            config_str,
                                                            memory_efficient));
  }
  return info;
}

FloatTensorData xvector_cam_dense_tdnn_block_forward(
    const XVectorCamDenseTdnnBlockInfo& info,
    const FloatTensorData& x,
    const XVectorCamDenseTdnnBlockWeights& weights) {
  if (info.layers.empty()) {
    throw Error("xvector CAMDenseTDNNBlock layers must not be empty");
  }
  if (weights.layers.size() != info.layers.size()) {
    throw Error("xvector CAMDenseTDNNBlock weight layer count mismatch");
  }

  FloatTensorData hidden = x;
  for (size_t i = 0; i < info.layers.size(); ++i) {
    const FloatTensorData branch =
        xvector_cam_dense_tdnn_layer_forward(info.layers.at(i),
                                             hidden,
                                             weights.layers.at(i));
    hidden = concat_rank3_channels({&hidden, &branch}, "xvector CAMDenseTDNNBlock");
  }
  return hidden;
}

static FloatTensorData xvector_conv2d_forward_internal(const XVectorConv2dInfo& info,
                                                       const FloatTensorData& x,
                                                       const XVectorConv2dWeights& weights,
                                                       const char* owner) {
  if (info.in_channels <= 0 || info.out_channels <= 0 ||
      info.kernel_height <= 0 || info.kernel_width <= 0 ||
      info.stride_height <= 0 || info.stride_width <= 0) {
    throw Error(std::string(owner) + " Conv2d dimensions must be positive");
  }
  if (info.padding_height < 0 || info.padding_width < 0) {
    throw Error(std::string(owner) + " Conv2d padding must be non-negative");
  }
  if (x.shape.size() != 4) {
    throw Error(std::string(owner) + " input rank must be 4");
  }
  const int64_t input_count =
      checked_shape_count(x.shape, "xvector Conv2d input shape is too large");
  if (x.values.size() != static_cast<size_t>(input_count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  if (x.shape.at(1) != info.in_channels) {
    throw Error(std::string(owner) + " input channel count does not match layer");
  }

  const int64_t weight_count = checked_mul_positive(
      checked_mul_positive(
          checked_mul_positive(info.out_channels,
                               info.in_channels,
                               "xvector Conv2d weight shape is too large"),
          info.kernel_height,
          "xvector Conv2d weight shape is too large"),
      info.kernel_width,
      "xvector Conv2d weight shape is too large");
  if (weights.weight.size() != static_cast<size_t>(weight_count)) {
    throw Error(std::string(owner) + " Conv2d weight size does not match layer");
  }
  if (info.bias) {
    if (weights.bias.size() != static_cast<size_t>(info.out_channels)) {
      throw Error(std::string(owner) + " Conv2d bias size does not match layer");
    }
  } else if (!weights.bias.empty()) {
    throw Error(std::string(owner) + " Conv2d bias must be empty for bias-free layer");
  }

  const int64_t batch = x.shape.at(0);
  const int64_t input_height = x.shape.at(2);
  const int64_t input_width = x.shape.at(3);
  if (batch <= 0 || input_height <= 0 || input_width <= 0) {
    throw Error(std::string(owner) + " input dimensions must be positive");
  }
  if (info.padding_height > std::numeric_limits<int64_t>::max() / 2 ||
      info.padding_width > std::numeric_limits<int64_t>::max() / 2) {
    throw Error(std::string(owner) + " Conv2d padded shape is too large");
  }
  const int64_t padded_height =
      checked_add_positive(input_height,
                           info.padding_height * 2,
                           "xvector Conv2d padded height is too large");
  const int64_t padded_width =
      checked_add_positive(input_width,
                           info.padding_width * 2,
                           "xvector Conv2d padded width is too large");
  const int64_t height_numerator = padded_height - info.kernel_height;
  const int64_t width_numerator = padded_width - info.kernel_width;
  if (height_numerator < 0 || width_numerator < 0) {
    throw Error(std::string(owner) + " Conv2d output dimensions must be positive");
  }
  const int64_t output_height = height_numerator / info.stride_height + 1;
  const int64_t output_width = width_numerator / info.stride_width + 1;
  if (output_height <= 0 || output_width <= 0) {
    throw Error(std::string(owner) + " Conv2d output dimensions must be positive");
  }

  FloatTensorData output;
  output.shape = {batch, info.out_channels, output_height, output_width};
  const int64_t output_count =
      checked_shape_count(output.shape, "xvector Conv2d output shape is too large");
  output.values.assign(static_cast<size_t>(output_count), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t oc = 0; oc < info.out_channels; ++oc) {
      for (int64_t oh = 0; oh < output_height; ++oh) {
        for (int64_t ow = 0; ow < output_width; ++ow) {
          double sum =
              info.bias ? static_cast<double>(weights.bias.at(static_cast<size_t>(oc))) : 0.0;
          for (int64_t ic = 0; ic < info.in_channels; ++ic) {
            for (int64_t kh = 0; kh < info.kernel_height; ++kh) {
              const int64_t ih = oh * info.stride_height + kh - info.padding_height;
              if (ih < 0 || ih >= input_height) {
                continue;
              }
              for (int64_t kw = 0; kw < info.kernel_width; ++kw) {
                const int64_t iw = ow * info.stride_width + kw - info.padding_width;
                if (iw < 0 || iw >= input_width) {
                  continue;
                }
                const size_t input_offset =
                    static_cast<size_t>(((b * info.in_channels + ic) * input_height + ih) *
                                        input_width + iw);
                const size_t weight_offset =
                    static_cast<size_t>(((oc * info.in_channels + ic) *
                                             info.kernel_height +
                                         kh) *
                                            info.kernel_width +
                                        kw);
                sum += static_cast<double>(x.values.at(input_offset)) *
                       static_cast<double>(weights.weight.at(weight_offset));
              }
            }
          }
          output.values.at(static_cast<size_t>(((b * info.out_channels + oc) *
                                                   output_height +
                                               oh) *
                                                  output_width +
                                              ow)) = static_cast<float>(sum);
        }
      }
    }
  }
  return output;
}

static void xvector_batch_norm2d_eval(FloatTensorData& tensor,
                                      const std::vector<float>& weight,
                                      const std::vector<float>& bias,
                                      const std::vector<float>& running_mean,
                                      const std::vector<float>& running_var,
                                      double eps,
                                      const char* owner) {
  if (tensor.shape.size() != 4) {
    throw Error(std::string(owner) + " BatchNorm2d input rank must be 4");
  }
  const int64_t count =
      checked_shape_count(tensor.shape, "xvector BatchNorm2d tensor shape is too large");
  if (tensor.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  const int64_t batch = tensor.shape.at(0);
  const int64_t channels = tensor.shape.at(1);
  const int64_t height = tensor.shape.at(2);
  const int64_t width = tensor.shape.at(3);
  if (weight.size() != static_cast<size_t>(channels) ||
      bias.size() != static_cast<size_t>(channels) ||
      running_mean.size() != static_cast<size_t>(channels) ||
      running_var.size() != static_cast<size_t>(channels)) {
    throw Error(std::string(owner) + " BatchNorm2d parameter size mismatch");
  }
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t c = 0; c < channels; ++c) {
      const double var = static_cast<double>(running_var.at(static_cast<size_t>(c)));
      if (var < 0.0) {
        throw Error(std::string(owner) + " BatchNorm2d running variance must be non-negative");
      }
      const double mean = static_cast<double>(running_mean.at(static_cast<size_t>(c)));
      const double scale = static_cast<double>(weight.at(static_cast<size_t>(c)));
      const double offset = static_cast<double>(bias.at(static_cast<size_t>(c)));
      const double denom = std::sqrt(var + eps);
      for (int64_t h = 0; h < height; ++h) {
        for (int64_t w = 0; w < width; ++w) {
          const size_t value_offset =
              static_cast<size_t>(((b * channels + c) * height + h) * width + w);
          tensor.values.at(value_offset) =
              static_cast<float>(((static_cast<double>(tensor.values.at(value_offset)) - mean) /
                                  denom) *
                                     scale +
                                 offset);
        }
      }
    }
  }
}

static void xvector_relu_in_place(FloatTensorData& tensor) {
  for (float& value : tensor.values) {
    value = std::max(value, 0.0f);
  }
}

static FloatTensorData xvector_add_same_shape(const FloatTensorData& lhs,
                                              const FloatTensorData& rhs,
                                              const char* owner) {
  if (lhs.shape != rhs.shape) {
    throw Error(std::string(owner) + " tensor shapes must match");
  }
  const int64_t count =
      checked_shape_count(lhs.shape, "xvector residual tensor shape is too large");
  if (lhs.values.size() != static_cast<size_t>(count) ||
      rhs.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  FloatTensorData output;
  output.shape = lhs.shape;
  output.values.resize(static_cast<size_t>(count));
  for (int64_t i = 0; i < count; ++i) {
    output.values.at(static_cast<size_t>(i)) =
        lhs.values.at(static_cast<size_t>(i)) + rhs.values.at(static_cast<size_t>(i));
  }
  return output;
}

XVectorBasicResBlockInfo xvector_basic_res_block_info(int64_t in_planes,
                                                      int64_t planes,
                                                      int64_t stride) {
  if (in_planes <= 0 || planes <= 0 || stride <= 0) {
    throw Error("xvector BasicResBlock dimensions must be positive");
  }

  const auto make_conv2d = [](int64_t in_channels,
                              int64_t out_channels,
                              int64_t kernel_height,
                              int64_t kernel_width,
                              int64_t stride_height,
                              int64_t stride_width,
                              int64_t padding_height,
                              int64_t padding_width,
                              bool bias) {
    XVectorConv2dInfo conv;
    conv.in_channels = in_channels;
    conv.out_channels = out_channels;
    conv.kernel_height = kernel_height;
    conv.kernel_width = kernel_width;
    conv.stride_height = stride_height;
    conv.stride_width = stride_width;
    conv.padding_height = padding_height;
    conv.padding_width = padding_width;
    conv.bias = bias;
    return conv;
  };

  XVectorBasicResBlockInfo info;
  info.conv1 = make_conv2d(in_planes, planes, 3, 3, stride, 1, 1, 1, false);
  info.conv2 = make_conv2d(planes, planes, 3, 3, 1, 1, 1, 1, false);
  info.has_shortcut = stride != 1 || in_planes != planes;
  if (info.has_shortcut) {
    info.shortcut = make_conv2d(in_planes, planes, 1, 1, stride, 1, 0, 0, false);
  }
  info.batch_norm_eps = 1e-5;
  return info;
}

FloatTensorData xvector_basic_res_block_forward(
    const XVectorBasicResBlockInfo& info,
    const FloatTensorData& x,
    const XVectorBasicResBlockWeights& weights) {
  FloatTensorData hidden =
      xvector_conv2d_forward_internal(info.conv1, x, weights.conv1, "xvector BasicResBlock conv1");
  xvector_batch_norm2d_eval(hidden,
                            weights.bn1_weight,
                            weights.bn1_bias,
                            weights.bn1_running_mean,
                            weights.bn1_running_var,
                            info.batch_norm_eps,
                            "xvector BasicResBlock bn1");
  xvector_relu_in_place(hidden);
  hidden = xvector_conv2d_forward_internal(info.conv2,
                                           hidden,
                                           weights.conv2,
                                           "xvector BasicResBlock conv2");
  xvector_batch_norm2d_eval(hidden,
                            weights.bn2_weight,
                            weights.bn2_bias,
                            weights.bn2_running_mean,
                            weights.bn2_running_var,
                            info.batch_norm_eps,
                            "xvector BasicResBlock bn2");

  FloatTensorData shortcut = x;
  if (info.has_shortcut) {
    shortcut = xvector_conv2d_forward_internal(info.shortcut,
                                               x,
                                               weights.shortcut,
                                               "xvector BasicResBlock shortcut");
    xvector_batch_norm2d_eval(shortcut,
                              weights.shortcut_bn_weight,
                              weights.shortcut_bn_bias,
                              weights.shortcut_bn_running_mean,
                              weights.shortcut_bn_running_var,
                              info.batch_norm_eps,
                              "xvector BasicResBlock shortcut_bn");
  }
  FloatTensorData output = xvector_add_same_shape(hidden, shortcut, "xvector BasicResBlock");
  xvector_relu_in_place(output);
  return output;
}

XVectorFcmInfo xvector_fcm_info(int64_t feat_dim,
                                int64_t m_channels,
                                int64_t layer1_blocks,
                                int64_t layer2_blocks) {
  if (feat_dim <= 0 || m_channels <= 0 || layer1_blocks <= 0 || layer2_blocks <= 0) {
    throw Error("xvector FCM dimensions must be positive");
  }
  const int64_t feature_groups = feat_dim / 8;
  if (feature_groups <= 0) {
    throw Error("xvector FCM output channels must be positive");
  }

  const auto make_conv2d = [](int64_t in_channels,
                              int64_t out_channels,
                              int64_t kernel_height,
                              int64_t kernel_width,
                              int64_t stride_height,
                              int64_t stride_width,
                              int64_t padding_height,
                              int64_t padding_width,
                              bool bias) {
    XVectorConv2dInfo conv;
    conv.in_channels = in_channels;
    conv.out_channels = out_channels;
    conv.kernel_height = kernel_height;
    conv.kernel_width = kernel_width;
    conv.stride_height = stride_height;
    conv.stride_width = stride_width;
    conv.padding_height = padding_height;
    conv.padding_width = padding_width;
    conv.bias = bias;
    return conv;
  };

  XVectorFcmInfo info;
  info.conv1 = make_conv2d(1, m_channels, 3, 3, 1, 1, 1, 1, false);
  info.layer1.reserve(static_cast<size_t>(layer1_blocks));
  for (int64_t i = 0; i < layer1_blocks; ++i) {
    info.layer1.push_back(xvector_basic_res_block_info(m_channels,
                                                       m_channels,
                                                       i == 0 ? 2 : 1));
  }
  info.layer2.reserve(static_cast<size_t>(layer2_blocks));
  for (int64_t i = 0; i < layer2_blocks; ++i) {
    info.layer2.push_back(xvector_basic_res_block_info(m_channels,
                                                       m_channels,
                                                       i == 0 ? 2 : 1));
  }
  info.conv2 = make_conv2d(m_channels, m_channels, 3, 3, 2, 1, 1, 1, false);
  info.out_channels = checked_mul_positive(m_channels,
                                           feature_groups,
                                           "xvector FCM output channels are too large");
  info.batch_norm_eps = 1e-5;
  return info;
}

FloatTensorData xvector_fcm_forward(const XVectorFcmInfo& info,
                                    const FloatTensorData& x,
                                    const XVectorFcmWeights& weights) {
  if (x.shape.size() != 3) {
    throw Error("xvector FCM input rank must be 3");
  }
  const int64_t input_count =
      checked_shape_count(x.shape, "xvector FCM input shape is too large");
  if (x.values.size() != static_cast<size_t>(input_count)) {
    throw Error("xvector FCM tensor shape does not match values");
  }
  FloatTensorData hidden;
  hidden.shape = {x.shape.at(0), 1, x.shape.at(1), x.shape.at(2)};
  hidden.values = x.values;

  hidden = xvector_conv2d_forward_internal(info.conv1, hidden, weights.conv1, "xvector FCM conv1");
  xvector_batch_norm2d_eval(hidden,
                            weights.bn1_weight,
                            weights.bn1_bias,
                            weights.bn1_running_mean,
                            weights.bn1_running_var,
                            info.batch_norm_eps,
                            "xvector FCM bn1");
  xvector_relu_in_place(hidden);

  if (weights.layer1.size() != info.layer1.size() ||
      weights.layer2.size() != info.layer2.size()) {
    throw Error("xvector FCM residual-block weight count mismatch");
  }
  for (size_t i = 0; i < info.layer1.size(); ++i) {
    hidden = xvector_basic_res_block_forward(info.layer1.at(i),
                                             hidden,
                                             weights.layer1.at(i));
  }
  for (size_t i = 0; i < info.layer2.size(); ++i) {
    hidden = xvector_basic_res_block_forward(info.layer2.at(i),
                                             hidden,
                                             weights.layer2.at(i));
  }

  hidden = xvector_conv2d_forward_internal(info.conv2, hidden, weights.conv2, "xvector FCM conv2");
  xvector_batch_norm2d_eval(hidden,
                            weights.bn2_weight,
                            weights.bn2_bias,
                            weights.bn2_running_mean,
                            weights.bn2_running_var,
                            info.batch_norm_eps,
                            "xvector FCM bn2");
  xvector_relu_in_place(hidden);
  if (hidden.shape.size() != 4) {
    throw Error("xvector FCM hidden rank drifted");
  }
  const int64_t batch = hidden.shape.at(0);
  const int64_t channels = hidden.shape.at(1);
  const int64_t feature_bins = hidden.shape.at(2);
  const int64_t frames = hidden.shape.at(3);
  if (channels <= 0 || feature_bins <= 0 || frames <= 0) {
    throw Error("xvector FCM output dimensions must be positive");
  }
  const int64_t output_channels =
      checked_mul_positive(channels, feature_bins, "xvector FCM output channels are too large");
  if (info.out_channels > 0 && output_channels != info.out_channels) {
    throw Error("xvector FCM output channel count does not match metadata");
  }

  FloatTensorData output;
  output.shape = {batch, output_channels, frames};
  const int64_t output_count =
      checked_shape_count(output.shape, "xvector FCM output shape is too large");
  if (hidden.values.size() != static_cast<size_t>(output_count)) {
    throw Error("xvector FCM output tensor shape does not match values");
  }
  output.values = hidden.values;
  return output;
}

static FloatTensorData xvector_time_feature_to_feature_time(const FloatTensorData& x,
                                                            const char* owner) {
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t count =
      checked_shape_count(x.shape, "xvector time/feature tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  const int64_t batch = x.shape.at(0);
  const int64_t time = x.shape.at(1);
  const int64_t features = x.shape.at(2);
  FloatTensorData output;
  output.shape = {batch, features, time};
  output.values.assign(static_cast<size_t>(count), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t t = 0; t < time; ++t) {
      for (int64_t f = 0; f < features; ++f) {
        output.values.at(static_cast<size_t>((b * features + f) * time + t)) =
            x.values.at(static_cast<size_t>((b * time + t) * features + f));
      }
    }
  }
  return output;
}

static FloatTensorData xvector_feature_time_to_time_feature(const FloatTensorData& x,
                                                            const char* owner) {
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " input rank must be 3");
  }
  const int64_t count =
      checked_shape_count(x.shape, "xvector feature/time tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  const int64_t batch = x.shape.at(0);
  const int64_t features = x.shape.at(1);
  const int64_t time = x.shape.at(2);
  FloatTensorData output;
  output.shape = {batch, time, features};
  output.values.assign(static_cast<size_t>(count), 0.0f);
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t f = 0; f < features; ++f) {
      for (int64_t t = 0; t < time; ++t) {
        output.values.at(static_cast<size_t>((b * time + t) * features + f)) =
            x.values.at(static_cast<size_t>((b * features + f) * time + t));
      }
    }
  }
  return output;
}

static FloatTensorData xvector_statistics_pooling_batch(const FloatTensorData& x,
                                                        const char* owner) {
  if (x.shape.size() != 3) {
    throw Error(std::string(owner) + " StatsPool input rank must be 3");
  }
  const int64_t count =
      checked_shape_count(x.shape, "xvector StatsPool tensor shape is too large");
  if (x.values.size() != static_cast<size_t>(count)) {
    throw Error(std::string(owner) + " tensor shape does not match values");
  }
  const int64_t batch = x.shape.at(0);
  const int64_t channels = x.shape.at(1);
  const int64_t frames = x.shape.at(2);
  if (batch <= 0 || channels <= 0 || frames <= 0) {
    throw Error(std::string(owner) + " StatsPool dimensions must be positive");
  }

  FloatTensorData output;
  output.shape = {batch, channels * 2};
  const int64_t output_count =
      checked_shape_count(output.shape, "xvector StatsPool output shape is too large");
  output.values.assign(static_cast<size_t>(output_count), 0.0f);
  const int64_t batch_values_count =
      checked_mul_positive(channels, frames, "xvector StatsPool batch slice is too large");
  for (int64_t b = 0; b < batch; ++b) {
    const size_t batch_offset = static_cast<size_t>(b * batch_values_count);
    const std::vector<float> batch_values(
        x.values.begin() + static_cast<ptrdiff_t>(batch_offset),
        x.values.begin() + static_cast<ptrdiff_t>(batch_offset + batch_values_count));
    const std::vector<float> stats = statistics_pooling(batch_values, channels, frames);
    std::copy(stats.begin(),
              stats.end(),
              output.values.begin() + static_cast<ptrdiff_t>(b * channels * 2));
  }
  return output;
}

XVectorCampPlusInfo xvector_campplus_info(
    int64_t feat_dim,
    int64_t embedding_size,
    int64_t growth_rate,
    int64_t bn_size,
    int64_t init_channels,
    const std::string& config_str,
    bool memory_efficient,
    const std::string& output_level,
    std::vector<int64_t> block_num_layers,
    std::vector<int64_t> block_kernel_sizes,
    std::vector<int64_t> block_dilations,
    int64_t fcm_m_channels,
    int64_t fcm_layer1_blocks,
    int64_t fcm_layer2_blocks) {
  if (feat_dim <= 0 || embedding_size <= 0 || growth_rate <= 0 ||
      bn_size <= 0 || init_channels <= 0) {
    throw Error("xvector CAMPPlus dimensions must be positive");
  }
  if (output_level != "segment" && output_level != "frame") {
    throw Error("xvector CAMPPlus output_level must be segment or frame");
  }
  if (block_num_layers.size() != block_kernel_sizes.size() ||
      block_num_layers.size() != block_dilations.size()) {
    throw Error("xvector CAMPPlus block metadata sizes must match");
  }

  XVectorCampPlusInfo info;
  info.head = xvector_fcm_info(feat_dim, fcm_m_channels, fcm_layer1_blocks, fcm_layer2_blocks);
  int64_t channels = info.head.out_channels;
  info.tdnn = xvector_tdnn_layer_info(channels,
                                      init_channels,
                                      5,
                                      2,
                                      -1,
                                      1,
                                      false,
                                      config_str);
  channels = init_channels;
  info.blocks.reserve(block_num_layers.size());
  info.transits.reserve(block_num_layers.size());
  for (size_t i = 0; i < block_num_layers.size(); ++i) {
    const int64_t num_layers = block_num_layers.at(i);
    if (num_layers <= 0) {
      throw Error("xvector CAMPPlus block layer counts must be positive");
    }
    info.blocks.push_back(xvector_cam_dense_tdnn_block_info(num_layers,
                                                            channels,
                                                            growth_rate,
                                                            bn_size * growth_rate,
                                                            block_kernel_sizes.at(i),
                                                            1,
                                                            block_dilations.at(i),
                                                            false,
                                                            config_str,
                                                            memory_efficient));
    channels = checked_add_positive(
        channels,
        checked_mul_positive(num_layers,
                             growth_rate,
                             "xvector CAMPPlus channel count is too large"),
        "xvector CAMPPlus channel count is too large");
    info.transits.push_back(xvector_transit_layer_info(channels,
                                                       channels / 2,
                                                       false,
                                                       config_str));
    channels /= 2;
  }
  info.out_nonlinear = parse_nonlinear_config(config_str);
  info.output_level = output_level;
  if (output_level == "segment") {
    info.dense = xvector_dense_layer_info(channels * 2, embedding_size, false, "batchnorm_");
  }
  info.batch_norm_eps = 1e-5;
  return info;
}

FloatTensorData xvector_campplus_forward(const XVectorCampPlusInfo& info,
                                         const FloatTensorData& x,
                                         const XVectorCampPlusWeights& weights) {
  if (weights.blocks.size() != info.blocks.size() ||
      weights.transits.size() != info.transits.size() ||
      info.blocks.size() != info.transits.size()) {
    throw Error("xvector CAMPPlus block/transit weight count mismatch");
  }

  FloatTensorData hidden = xvector_time_feature_to_feature_time(x, "xvector CAMPPlus");
  hidden = xvector_fcm_forward(info.head, hidden, weights.head);
  hidden = xvector_tdnn_layer_forward(info.tdnn, hidden, weights.tdnn);
  for (size_t i = 0; i < info.blocks.size(); ++i) {
    hidden = xvector_cam_dense_tdnn_block_forward(info.blocks.at(i),
                                                  hidden,
                                                  weights.blocks.at(i));
    hidden = xvector_transit_layer_forward(info.transits.at(i),
                                           hidden,
                                           weights.transits.at(i));
  }
  xvector_apply_nonlinear(hidden,
                          info.out_nonlinear,
                          weights.out_batch_norm_weight,
                          weights.out_batch_norm_bias,
                          weights.out_batch_norm_running_mean,
                          weights.out_batch_norm_running_var,
                          weights.out_prelu_weight,
                          info.batch_norm_eps,
                          "xvector CAMPPlus out_nonlinear");
  if (info.output_level == "frame") {
    return xvector_feature_time_to_time_feature(hidden, "xvector CAMPPlus");
  }
  if (info.output_level != "segment") {
    throw Error("xvector CAMPPlus output_level must be segment or frame");
  }
  FloatTensorData stats = xvector_statistics_pooling_batch(hidden, "xvector CAMPPlus");
  return xvector_dense_layer_forward(info.dense, stats, weights.dense);
}

SubsamplingInfo subsampling_info(const std::string& class_name) {
  if (class_name == "embed" || class_name == "EmbedinigNoSubsampling" ||
      class_name == "linear" || class_name == "LinearNoSubsampling" ||
      class_name == "linear_legacy" || class_name == "LegacyLinearNoSubsampling" ||
      class_name == "paraformer_dummy") {
    return {1, 0};
  }
  if (class_name == "conv1d2" || class_name == "Conv1dSubsampling2") {
    return {2, 4};
  }
  if (class_name == "conv2d" || class_name == "Conv2dSubsampling4") {
    return {4, 6};
  }
  if (class_name == "conv2d6" || class_name == "Conv2dSubsampling6") {
    return {6, 10};
  }
  if (class_name == "conv2d8" || class_name == "Conv2dSubsampling8") {
    return {8, 14};
  }
  throw Error("unknown subsampling class: " + class_name);
}

std::vector<int64_t> subsampling_mask_indices(int64_t input_length,
                                              const std::string& class_name) {
  if (input_length < 0) {
    throw Error("input_length must be non-negative");
  }

  int64_t start = 0;
  int64_t step = 1;
  if (class_name == "embed" || class_name == "EmbedinigNoSubsampling" ||
      class_name == "linear" || class_name == "LinearNoSubsampling" ||
      class_name == "linear_legacy" || class_name == "LegacyLinearNoSubsampling" ||
      class_name == "paraformer_dummy") {
    start = 0;
    step = 1;
  } else if (class_name == "conv1d2" || class_name == "Conv1dSubsampling2") {
    start = (input_length + 1) % 2;
    step = 2;
  } else if (class_name == "conv2d" || class_name == "Conv2dSubsampling4") {
    start = 6;
    step = 4;
  } else if (class_name == "conv2d6" || class_name == "Conv2dSubsampling6") {
    start = 10;
    step = 6;
  } else if (class_name == "conv2d8" || class_name == "Conv2dSubsampling8") {
    start = 14;
    step = 8;
  } else {
    throw Error("unknown subsampling class: " + class_name);
  }

  std::vector<int64_t> indices;
  for (int64_t index = start; index < input_length; index += step) {
    indices.push_back(index);
  }
  return indices;
}

const std::vector<std::string>& COSYVOICE_ACTIVATION_CLASS_NAMES() {
  static const std::vector<std::string> names = {
      "hardtanh", "tanh", "relu", "selu", "swish", "gelu"};
  return names;
}

const std::vector<std::string>& COSYVOICE_SUBSAMPLE_CLASS_NAMES() {
  static const std::vector<std::string> names = {
      "linear", "linear_legacy", "embed", "conv1d2",
      "conv2d", "conv2d6", "conv2d8", "paraformer_dummy"};
  return names;
}

const std::vector<std::string>& COSYVOICE_EMB_CLASS_NAMES() {
  static const std::vector<std::string> names = {
      "embed", "abs_pos", "rel_pos", "rel_pos_espnet",
      "no_pos", "abs_pos_whisper", "embed_learnable_pe"};
  return names;
}

const std::vector<std::string>& COSYVOICE_ATTENTION_CLASS_NAMES() {
  static const std::vector<std::string> names = {"selfattn", "rel_selfattn"};
  return names;
}

}  // namespace chatterbox
