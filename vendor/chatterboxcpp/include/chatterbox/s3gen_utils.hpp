#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "chatterbox/model_config.hpp"
#include "chatterbox/types.hpp"

namespace chatterbox {

struct BoolMatrix {
  int64_t rows = 0;
  int64_t cols = 0;
  std::vector<uint8_t> values;

  bool at(int64_t row, int64_t col) const;
};

struct FloatMatrix {
  int64_t rows = 0;
  int64_t cols = 0;
  std::vector<float> values;

  float at(int64_t row, int64_t col) const;
};

struct FloatTensorData {
  std::vector<int64_t> shape;
  std::vector<float> values;
};

struct NamedFloatTensor {
  std::string name;
  FloatTensorData tensor;
};

std::vector<NamedFloatTensor> load_safetensors_as_named_float_tensors(
    const std::string& path);

std::vector<NamedFloatTensor> load_pytorch_checkpoint_as_named_float_tensors(
    const std::string& path);
std::vector<NamedFloatTensor> load_pytorch_checkpoint_as_named_float_tensors_flat(
    const std::string& path);

std::vector<NamedFloatTensor> load_checkpoint_as_named_float_tensors(
    const std::string& path);

enum class NonlinearLayerKind {
  Relu,
  PRelu,
  BatchNorm,
  BatchNormNoAffine,
};

enum class MatchaDecoderBlockKind {
  Transformer,
  Conformer,
};

enum class MatchaDecoderStageKind {
  Down,
  Mid,
  Up,
};

enum class MatchaDecoderSamplingKind {
  None,
  Downsample,
  Upsample,
  Conv1d,
};

enum class MatchaFeedForwardActivationKind {
  Gelu,
  GeluApproximate,
  Geglu,
  GegluApproximate,
  SnakeBeta,
};

enum class MatchaTransformerNormKind {
  LayerNorm,
  AdaLayerNorm,
  AdaLayerNormZero,
};

enum class S3PositionalEncodingKind {
  Absolute,
  Relative,
  Whisper,
  Learnable,
  None,
  EspnetRelative,
};

enum class S3SubsamplingKind {
  EmbeddingNoSubsampling,
  LinearNoSubsampling,
  LegacyLinearNoSubsampling,
  Conv1dSubsampling2,
  Conv2dSubsampling4,
  Conv2dSubsampling6,
  Conv2dSubsampling8,
  Identity,
};

enum class S3TensorDType {
  Bool,
  Int64,
  Float16,
  Float32,
  Float64,
};

struct S3CastAllPlanItem {
  S3TensorDType input_dtype = S3TensorDType::Float32;
  S3TensorDType output_dtype = S3TensorDType::Float32;
  bool input_is_floating_point = true;
  bool casts_to_target_dtype = false;
};

struct SubsamplingInfo {
  int64_t subsampling_rate = 1;
  int64_t right_context = 0;
};

struct HifiganSourceDownsampleConv {
  int64_t kernel_size = 1;
  int64_t stride = 1;
  int64_t padding = 0;
};

struct HifiganConv1dInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t stride = 1;
  int64_t padding = 0;
  int64_t dilation = 1;
  bool transposed = false;
  bool bias = true;
  bool weight_norm = false;
  double weight_init_mean = 0.0;
  double weight_init_std = 0.01;
};

struct HifiganConv1dWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct XVectorTdnnLayerInfo {
  HifiganConv1dInfo linear;
  std::vector<NonlinearLayerKind> nonlinear;
  double batch_norm_eps = 1e-5;
};

struct XVectorTdnnLayerWeights {
  HifiganConv1dWeights linear;
  std::vector<float> batch_norm_weight;
  std::vector<float> batch_norm_bias;
  std::vector<float> batch_norm_running_mean;
  std::vector<float> batch_norm_running_var;
  std::vector<float> prelu_weight;
};

struct XVectorTransitLayerInfo {
  HifiganConv1dInfo linear;
  std::vector<NonlinearLayerKind> nonlinear;
  double batch_norm_eps = 1e-5;
};

struct XVectorTransitLayerWeights {
  HifiganConv1dWeights linear;
  std::vector<float> batch_norm_weight;
  std::vector<float> batch_norm_bias;
  std::vector<float> batch_norm_running_mean;
  std::vector<float> batch_norm_running_var;
  std::vector<float> prelu_weight;
};

struct XVectorDenseLayerInfo {
  HifiganConv1dInfo linear;
  std::vector<NonlinearLayerKind> nonlinear;
  double batch_norm_eps = 1e-5;
};

struct XVectorDenseLayerWeights {
  HifiganConv1dWeights linear;
  std::vector<float> batch_norm_weight;
  std::vector<float> batch_norm_bias;
  std::vector<float> batch_norm_running_mean;
  std::vector<float> batch_norm_running_var;
  std::vector<float> prelu_weight;
};

struct XVectorCamLayerInfo {
  HifiganConv1dInfo linear_local;
  HifiganConv1dInfo linear1;
  HifiganConv1dInfo linear2;
  int64_t segment_length = 100;
  std::string segment_pooling_mode = "avg";
};

struct XVectorCamLayerWeights {
  HifiganConv1dWeights linear_local;
  HifiganConv1dWeights linear1;
  HifiganConv1dWeights linear2;
};

struct XVectorCamDenseTdnnLayerInfo {
  std::vector<NonlinearLayerKind> nonlinear1;
  HifiganConv1dInfo linear1;
  std::vector<NonlinearLayerKind> nonlinear2;
  XVectorCamLayerInfo cam_layer;
  double batch_norm_eps = 1e-5;
  bool memory_efficient = false;
};

struct XVectorCamDenseTdnnLayerWeights {
  HifiganConv1dWeights linear1;
  XVectorCamLayerWeights cam_layer;
  std::vector<float> nonlinear1_batch_norm_weight;
  std::vector<float> nonlinear1_batch_norm_bias;
  std::vector<float> nonlinear1_batch_norm_running_mean;
  std::vector<float> nonlinear1_batch_norm_running_var;
  std::vector<float> nonlinear1_prelu_weight;
  std::vector<float> nonlinear2_batch_norm_weight;
  std::vector<float> nonlinear2_batch_norm_bias;
  std::vector<float> nonlinear2_batch_norm_running_mean;
  std::vector<float> nonlinear2_batch_norm_running_var;
  std::vector<float> nonlinear2_prelu_weight;
};

struct XVectorCamDenseTdnnBlockInfo {
  std::vector<XVectorCamDenseTdnnLayerInfo> layers;
};

struct XVectorCamDenseTdnnBlockWeights {
  std::vector<XVectorCamDenseTdnnLayerWeights> layers;
};

struct XVectorConv2dInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_height = 0;
  int64_t kernel_width = 0;
  int64_t stride_height = 1;
  int64_t stride_width = 1;
  int64_t padding_height = 0;
  int64_t padding_width = 0;
  bool bias = true;
};

struct XVectorConv2dWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct XVectorBasicResBlockInfo {
  XVectorConv2dInfo conv1;
  XVectorConv2dInfo conv2;
  XVectorConv2dInfo shortcut;
  bool has_shortcut = false;
  double batch_norm_eps = 1e-5;
};

struct XVectorBasicResBlockWeights {
  XVectorConv2dWeights conv1;
  XVectorConv2dWeights conv2;
  XVectorConv2dWeights shortcut;
  std::vector<float> bn1_weight;
  std::vector<float> bn1_bias;
  std::vector<float> bn1_running_mean;
  std::vector<float> bn1_running_var;
  std::vector<float> bn2_weight;
  std::vector<float> bn2_bias;
  std::vector<float> bn2_running_mean;
  std::vector<float> bn2_running_var;
  std::vector<float> shortcut_bn_weight;
  std::vector<float> shortcut_bn_bias;
  std::vector<float> shortcut_bn_running_mean;
  std::vector<float> shortcut_bn_running_var;
};

struct XVectorFcmInfo {
  XVectorConv2dInfo conv1;
  std::vector<XVectorBasicResBlockInfo> layer1;
  std::vector<XVectorBasicResBlockInfo> layer2;
  XVectorConv2dInfo conv2;
  int64_t out_channels = 0;
  double batch_norm_eps = 1e-5;
};

struct XVectorFcmWeights {
  XVectorConv2dWeights conv1;
  std::vector<XVectorBasicResBlockWeights> layer1;
  std::vector<XVectorBasicResBlockWeights> layer2;
  XVectorConv2dWeights conv2;
  std::vector<float> bn1_weight;
  std::vector<float> bn1_bias;
  std::vector<float> bn1_running_mean;
  std::vector<float> bn1_running_var;
  std::vector<float> bn2_weight;
  std::vector<float> bn2_bias;
  std::vector<float> bn2_running_mean;
  std::vector<float> bn2_running_var;
};

struct XVectorCampPlusInfo {
  XVectorFcmInfo head;
  XVectorTdnnLayerInfo tdnn;
  std::vector<XVectorCamDenseTdnnBlockInfo> blocks;
  std::vector<XVectorTransitLayerInfo> transits;
  std::vector<NonlinearLayerKind> out_nonlinear;
  XVectorDenseLayerInfo dense;
  std::string output_level = "segment";
  double batch_norm_eps = 1e-5;
};

struct XVectorCampPlusWeights {
  XVectorFcmWeights head;
  XVectorTdnnLayerWeights tdnn;
  std::vector<XVectorCamDenseTdnnBlockWeights> blocks;
  std::vector<XVectorTransitLayerWeights> transits;
  XVectorDenseLayerWeights dense;
  std::vector<float> out_batch_norm_weight;
  std::vector<float> out_batch_norm_bias;
  std::vector<float> out_batch_norm_running_mean;
  std::vector<float> out_batch_norm_running_var;
  std::vector<float> out_prelu_weight;
};

struct XVectorExtractFeatureResult {
  FloatTensorData features;
  std::vector<int64_t> feature_lengths;
  std::vector<int64_t> feature_times;
};

struct HifiganSnakeInfo {
  int64_t in_features = 0;
  double alpha = 1.0;
  bool alpha_trainable = true;
  bool alpha_logscale = false;
  double no_div_by_zero = 1e-9;
  std::vector<int64_t> parameter_shape;
  double stored_alpha_initial_value = 1.0;
  double runtime_alpha_initial_value = 1.0;
};

struct HifiganSnakeWeights {
  std::vector<float> alpha;
};

struct HifiganResBlockInfo {
  int64_t channels = 512;
  int64_t kernel_size = 3;
  std::vector<int64_t> dilations;
  std::vector<HifiganConv1dInfo> convs1;
  std::vector<HifiganConv1dInfo> convs2;
  std::vector<HifiganSnakeInfo> activations1;
  std::vector<HifiganSnakeInfo> activations2;
};

struct HifiganResBlockWeights {
  std::vector<HifiganConv1dWeights> convs1;
  std::vector<HifiganConv1dWeights> convs2;
  std::vector<HifiganSnakeWeights> activations1;
  std::vector<HifiganSnakeWeights> activations2;
};

struct HifiganSineGenInfo {
  int64_t sampling_rate = 0;
  int64_t harmonic_num = 0;
  double sine_amp = 0.1;
  double noise_std = 0.003;
  double voiced_threshold = 0.0;
};

struct HifiganSineGenForwardResult {
  FloatTensorData sine_waves;
  FloatTensorData uv;
  FloatTensorData noise;
};

struct HifiganSourceModuleInfo {
  int64_t sampling_rate = 0;
  int64_t upsample_scale = 0;
  int64_t harmonic_num = 0;
  double sine_amp = 0.1;
  double noise_std = 0.003;
  double voiced_threshold = 0.0;
  HifiganSineGenInfo sine_gen;
  int64_t linear_in_features = 1;
  int64_t linear_out_features = 1;
  bool uses_tanh = true;
};

struct HifiganSourceModuleWeights {
  std::vector<float> linear_weight;
  std::vector<float> linear_bias;
};

struct HifiganSourceModuleForwardResult {
  FloatTensorData sine_source;
  FloatTensorData noise_source;
  FloatTensorData uv;
  HifiganSineGenForwardResult sine_gen;
};

struct HifiganStftForwardResult {
  FloatTensorData real;
  FloatTensorData imag;
  FloatTensorData features;
};

struct HifiganGeneratorInfo {
  int64_t in_channels = 80;
  int64_t base_channels = 512;
  int64_t out_channels = 1;
  int64_t nb_harmonics = 8;
  int64_t sampling_rate = 22050;
  double nsf_alpha = 0.1;
  double nsf_sigma = 0.003;
  double nsf_voiced_threshold = 10.0;
  std::vector<int64_t> upsample_rates;
  std::vector<int64_t> upsample_kernel_sizes;
  int64_t istft_n_fft = 16;
  int64_t istft_hop_len = 4;
  std::vector<int64_t> resblock_kernel_sizes;
  std::vector<std::vector<int64_t>> resblock_dilation_sizes;
  std::vector<int64_t> source_resblock_kernel_sizes;
  std::vector<std::vector<int64_t>> source_resblock_dilation_sizes;
  double lrelu_slope = 0.1;
  double audio_limit = 0.99;
  int64_t num_kernels = 0;
  int64_t num_upsamples = 0;
  HifiganSourceModuleInfo source_module;
  int64_t f0_upsample_scale = 0;
  HifiganConv1dInfo conv_pre;
  std::vector<HifiganConv1dInfo> ups;
  std::vector<HifiganConv1dInfo> source_downs;
  std::vector<HifiganResBlockInfo> source_resblocks;
  std::vector<HifiganResBlockInfo> resblocks;
  HifiganConv1dInfo conv_post;
  int64_t reflection_pad_left = 1;
  int64_t reflection_pad_right = 0;
  int64_t stft_window_size = 16;
  bool has_f0_predictor = true;
};

struct HifiganGeneratorWeights {
  HifiganConv1dWeights conv_pre;
  std::vector<HifiganConv1dWeights> ups;
  std::vector<HifiganConv1dWeights> source_downs;
  std::vector<HifiganResBlockWeights> source_resblocks;
  std::vector<HifiganResBlockWeights> resblocks;
  HifiganConv1dWeights conv_post;
};

struct HifiganGeneratorDecodeResult {
  FloatTensorData audio;
  HifiganStftForwardResult source_stft;
  FloatTensorData features;
};

struct S3LinearLayerInfo {
  int64_t in_features = 0;
  int64_t out_features = 0;
  bool bias = true;
};

struct S3PositionwiseFeedForwardInfo {
  int64_t idim = 0;
  int64_t hidden_units = 0;
  double dropout_rate = 0.0;
  std::string activation_fn = "relu";
  S3LinearLayerInfo w_1;
  S3LinearLayerInfo w_2;
  bool output_dim_matches_input = true;
};

struct S3MoEFFNLayerInfo {
  int64_t n_expert = 0;
  int64_t n_expert_per_token = 0;
  int64_t idim = 0;
  int64_t hidden_units = 0;
  double dropout_rate = 0.0;
  std::string activation_fn = "relu";
  S3LinearLayerInfo gate;
  std::vector<S3PositionwiseFeedForwardInfo> experts;
  bool flattens_batch_time = true;
  bool uses_topk_router = true;
  bool uses_softmax_weights = true;
  bool output_dim_matches_input = true;
};

struct S3F0PredictorInfo {
  int64_t num_class = 1;
  int64_t in_channels = 80;
  int64_t cond_channels = 512;
  std::vector<HifiganConv1dInfo> condnet_convs;
  std::string activation_fn = "elu";
  int64_t activation_count = 0;
  S3LinearLayerInfo classifier;
  bool transposes_before_classifier = true;
  bool applies_abs_output = true;
};

struct S3F0PredictorWeights {
  std::vector<HifiganConv1dWeights> condnet_convs;
  std::vector<float> classifier_weight;
  std::vector<float> classifier_bias;
};

struct S3F0PredictorForwardResult {
  FloatTensorData output;
  FloatTensorData condnet;
};

struct HifiganGeneratorForwardWeights {
  S3F0PredictorWeights f0_predictor;
  HifiganSourceModuleWeights source_module;
  HifiganGeneratorWeights decoder;
};

struct HifiganGeneratorForwardResult {
  FloatTensorData audio;
  FloatTensorData f0;
  FloatTensorData upsampled_f0;
  FloatTensorData source;
  S3F0PredictorForwardResult f0_prediction;
  HifiganSourceModuleForwardResult source_module;
  HifiganGeneratorDecodeResult decode;
};

struct S3MultiHeadedAttentionInfo {
  int64_t n_head = 0;
  int64_t n_feat = 0;
  int64_t d_k = 0;
  double dropout_rate = 0.0;
  bool key_bias = true;
  S3LinearLayerInfo linear_q;
  S3LinearLayerInfo linear_k;
  S3LinearLayerInfo linear_v;
  S3LinearLayerInfo linear_out;
  bool qkv_transpose_batch_head_time_dim = true;
  bool supports_empty_mask = true;
  bool masks_zero_entries = true;
  bool supports_kv_cache = true;
  int64_t cache_last_dim = 0;
  bool scales_scores_by_sqrt_dk = true;
};

struct S3PositionwiseFeedForwardWeights {
  std::vector<float> w_1_weight;
  std::vector<float> w_1_bias;
  std::vector<float> w_2_weight;
  std::vector<float> w_2_bias;
};

struct S3MultiHeadedAttentionWeights {
  std::vector<float> linear_q_weight;
  std::vector<float> linear_q_bias;
  std::vector<float> linear_k_weight;
  std::vector<float> linear_k_bias;
  std::vector<float> linear_v_weight;
  std::vector<float> linear_v_bias;
  std::vector<float> linear_out_weight;
  std::vector<float> linear_out_bias;
};

struct S3MultiHeadedAttentionForwardResult {
  FloatTensorData output;
  FloatTensorData attention;
  FloatTensorData cache;
};

struct S3RelPositionMultiHeadedAttentionInfo {
  S3MultiHeadedAttentionInfo base;
  S3LinearLayerInfo linear_pos;
  std::vector<int64_t> pos_bias_shape;
  bool pos_bias_xavier_uniform_initialized = true;
  bool uses_matrix_ac_bd = true;
  bool applies_rel_shift_when_shapes_differ = true;
};

struct S3RelPositionMultiHeadedAttentionWeights {
  S3MultiHeadedAttentionWeights base;
  std::vector<float> linear_pos_weight;
  std::vector<float> pos_bias_u;
  std::vector<float> pos_bias_v;
};

struct ConformerConvolutionInfo {
  int64_t depthwise_padding = 0;
  int64_t left_context = 0;
  bool uses_layer_norm = false;
};

struct S3Conv1dLayerInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t stride = 1;
  int64_t padding = 0;
  int64_t groups = 1;
  bool bias = true;
};

struct S3Conv2dLayerInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t stride = 1;
  int64_t padding = 0;
  bool bias = true;
};

struct S3ConvolutionModuleInfo {
  int64_t channels = 0;
  int64_t kernel_size = 15;
  std::string activation_fn = "relu";
  std::string norm = "batch_norm";
  double norm_eps = 1e-5;
  bool causal = false;
  bool bias = true;
  int64_t lorder = 0;
  bool use_layer_norm = false;
  S3Conv1dLayerInfo pointwise_conv1;
  S3Conv1dLayerInfo depthwise_conv;
  S3Conv1dLayerInfo pointwise_conv2;
  bool transposes_time_channel_before_conv = true;
  bool masks_padding_before_and_after = true;
  bool uses_glu = true;
  bool returns_fake_cache_when_noncausal = true;
  bool uses_left_context_cache_when_causal = true;
  int64_t cache_channels = 0;
  int64_t cache_length = 0;
};

struct S3ConvolutionModuleWeights {
  std::vector<float> pointwise_conv1_weight;
  std::vector<float> pointwise_conv1_bias;
  std::vector<float> depthwise_conv_weight;
  std::vector<float> depthwise_conv_bias;
  std::vector<float> norm_weight;
  std::vector<float> norm_bias;
  std::vector<float> norm_running_mean;
  std::vector<float> norm_running_var;
  std::vector<float> pointwise_conv2_weight;
  std::vector<float> pointwise_conv2_bias;
};

struct S3ConvolutionModuleForwardResult {
  FloatTensorData output;
  FloatTensorData cache;
};

struct S3TransformerEncoderLayerInfo {
  int64_t size = 0;
  std::string self_attention_type = "rel_selfattn";
  int64_t attention_heads = 8;
  double attention_dropout_rate = 0.1;
  bool key_bias = true;
  bool uses_relative_position_self_attention = true;
  S3MultiHeadedAttentionInfo self_attention;
  S3RelPositionMultiHeadedAttentionInfo rel_self_attention;
  S3PositionwiseFeedForwardInfo feed_forward;
  double dropout_rate = 0.1;
  bool normalize_before = true;
  double layer_norm_eps = 1e-12;
  int64_t norm1_shape = 0;
  int64_t norm2_shape = 0;
  bool uses_pos_emb_interface = true;
  bool ignores_mask_pad = true;
  bool returns_fake_cnn_cache = true;
};

struct S3ConformerEncoderLayerInfo {
  int64_t size = 0;
  std::string self_attention_type = "rel_selfattn";
  int64_t attention_heads = 8;
  double attention_dropout_rate = 0.1;
  bool key_bias = true;
  bool uses_relative_position_self_attention = true;
  S3MultiHeadedAttentionInfo self_attention;
  S3RelPositionMultiHeadedAttentionInfo rel_self_attention;
  S3PositionwiseFeedForwardInfo feed_forward;
  bool has_macaron_feed_forward = false;
  S3PositionwiseFeedForwardInfo macaron_feed_forward;
  bool has_conv_module = false;
  ConformerConvolutionInfo conv_module;
  S3ConvolutionModuleInfo convolution_module;
  int64_t cnn_module_kernel = 15;
  bool causal = false;
  std::string cnn_module_norm = "batch_norm";
  double dropout_rate = 0.1;
  bool normalize_before = true;
  double layer_norm_eps = 1e-12;
  int64_t norm_ff_shape = 0;
  int64_t norm_mha_shape = 0;
  int64_t norm_ff_macaron_shape = 0;
  int64_t norm_conv_shape = 0;
  int64_t norm_final_shape = 0;
  double ff_scale = 1.0;
  bool returns_cnn_cache = true;
};

struct S3ConformerEncoderLayerWeights {
  S3MultiHeadedAttentionWeights self_attention;
  S3RelPositionMultiHeadedAttentionWeights rel_self_attention;
  S3PositionwiseFeedForwardWeights feed_forward;
  S3PositionwiseFeedForwardWeights macaron_feed_forward;
  S3ConvolutionModuleWeights convolution_module;
  std::vector<float> norm_ff_weight;
  std::vector<float> norm_ff_bias;
  std::vector<float> norm_mha_weight;
  std::vector<float> norm_mha_bias;
  std::vector<float> norm_ff_macaron_weight;
  std::vector<float> norm_ff_macaron_bias;
  std::vector<float> norm_conv_weight;
  std::vector<float> norm_conv_bias;
  std::vector<float> norm_final_weight;
  std::vector<float> norm_final_bias;
};

struct S3ConformerEncoderLayerForwardResult {
  FloatTensorData output;
  FloatTensorData mask;
  FloatTensorData attention;
  FloatTensorData att_cache;
  FloatTensorData cnn_cache;
};

struct Conv1dSpec {
  int64_t kernel_size = 0;
  int64_t stride = 0;
  int64_t padding = 0;
  bool transposed = false;
  bool uses_convolution = false;
};

struct MatchaConv1dLayerInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t stride = 1;
  int64_t padding = 0;
  bool transposed = false;
  bool zero_initialized = false;
  bool kaiming_relu_initialized = false;
};

struct MatchaLinearLayerInfo {
  int64_t in_features = 0;
  int64_t out_features = 0;
  bool bias = true;
  bool kaiming_relu_initialized = false;
};

struct MatchaBlock1DInfo {
  int64_t dim = 0;
  int64_t dim_out = 0;
  int64_t groups = 8;
  MatchaConv1dLayerInfo conv;
  int64_t group_norm_groups = 8;
  int64_t group_norm_channels = 0;
  double group_norm_eps = 1e-5;
  double group_norm_weight_initial_value = 1.0;
  double group_norm_bias_initial_value = 0.0;
  std::string activation_fn = "mish";
};

struct MatchaBlock1DWeights {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  std::vector<float> group_norm_weight;
  std::vector<float> group_norm_bias;
};

struct MatchaResnetBlock1DInfo {
  int64_t dim = 0;
  int64_t dim_out = 0;
  int64_t time_emb_dim = 0;
  int64_t groups = 8;
  std::string time_activation_fn = "mish";
  MatchaLinearLayerInfo time_linear;
  MatchaBlock1DInfo block1;
  MatchaBlock1DInfo block2;
  MatchaConv1dLayerInfo res_conv;
};

struct MatchaResnetBlock1DWeights {
  MatchaBlock1DWeights block1;
  std::vector<float> time_linear_weight;
  std::vector<float> time_linear_bias;
  MatchaBlock1DWeights block2;
  std::vector<float> res_conv_weight;
  std::vector<float> res_conv_bias;
};

struct MatchaTimestepEmbeddingInfo {
  int64_t in_channels = 0;
  int64_t time_embed_dim = 0;
  std::string act_fn = "silu";
  int64_t out_dim = 0;
  int64_t time_embed_dim_out = 0;
  std::string post_act_fn;
  int64_t cond_proj_dim = 0;
  bool has_cond_proj = false;
  bool has_post_act = false;
  MatchaLinearLayerInfo linear_1;
  MatchaLinearLayerInfo cond_proj;
  MatchaLinearLayerInfo linear_2;
};

struct MatchaTimestepEmbeddingWeights {
  std::vector<float> linear_1_weight;
  std::vector<float> linear_1_bias;
  std::vector<float> cond_proj_weight;
  std::vector<float> linear_2_weight;
  std::vector<float> linear_2_bias;
};

struct S3TransposeInfo {
  int64_t dim0 = 0;
  int64_t dim1 = 0;
};

struct S3CausalConv1dInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t stride = 1;
  int64_t dilation = 1;
  int64_t groups = 1;
  bool bias = true;
  std::string padding_mode = "zeros";
  int64_t conv_padding = 0;
  int64_t causal_padding_left = 0;
  int64_t causal_padding_right = 0;
  bool kaiming_relu_initialized = true;
  bool zero_bias_initialized = true;
};

struct S3CausalBlock1DInfo {
  int64_t dim = 0;
  int64_t dim_out = 0;
  S3CausalConv1dInfo conv;
  S3TransposeInfo pre_norm_transpose;
  int64_t layer_norm_shape = 0;
  double layer_norm_eps = 1e-5;
  S3TransposeInfo post_norm_transpose;
  std::string activation_fn = "mish";
};

struct S3CausalResnetBlock1DInfo {
  int64_t dim = 0;
  int64_t dim_out = 0;
  int64_t time_emb_dim = 0;
  int64_t groups_argument = 8;
  std::string time_activation_fn = "mish";
  MatchaLinearLayerInfo time_linear;
  S3CausalBlock1DInfo block1;
  S3CausalBlock1DInfo block2;
  MatchaConv1dLayerInfo res_conv;
};

struct S3CausalBlock1DWeights {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  std::vector<float> layer_norm_weight;
  std::vector<float> layer_norm_bias;
};

struct S3CausalResnetBlock1DWeights {
  S3CausalBlock1DWeights block1;
  std::vector<float> time_linear_weight;
  std::vector<float> time_linear_bias;
  S3CausalBlock1DWeights block2;
  std::vector<float> res_conv_weight;
  std::vector<float> res_conv_bias;
};

struct IntMeanflowTimeMixerInfo {
  int64_t in_features = 0;
  int64_t out_features = 0;
  bool bias = false;
  bool initialized_as_left_identity = true;
};

struct MatchaDecoderBlockInfo {
  MatchaDecoderBlockKind kind = MatchaDecoderBlockKind::Transformer;
  int64_t dim = 0;
  int64_t attention_head_dim = 0;
  int64_t num_heads = 0;
  double dropout = 0.0;
  std::string activation_fn;
  int64_t conformer_ff_mult = 0;
  int64_t conformer_conv_expansion_factor = 0;
  int64_t conformer_conv_kernel_size = 0;
};

struct MatchaDecoderStageInfo {
  MatchaDecoderStageKind stage = MatchaDecoderStageKind::Down;
  int64_t index = 0;
  int64_t resnet_input_channels = 0;
  int64_t resnet_output_channels = 0;
  int64_t time_embedding_dim = 0;
  MatchaResnetBlock1DInfo resnet;
  int64_t block_count = 0;
  MatchaDecoderBlockInfo block;
  MatchaDecoderSamplingKind sampling = MatchaDecoderSamplingKind::None;
  Conv1dSpec sampling_conv;
};

struct MatchaDecoderTopology {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  std::vector<int64_t> channels;
  int64_t time_embedding_dim = 0;
  std::string time_activation_fn;
  MatchaTimestepEmbeddingInfo time_mlp;
  std::vector<MatchaDecoderStageInfo> down_blocks;
  std::vector<MatchaDecoderStageInfo> mid_blocks;
  std::vector<MatchaDecoderStageInfo> up_blocks;
  int64_t final_block_channels = 0;
  MatchaBlock1DInfo final_block;
  int64_t final_proj_in_channels = 0;
  int64_t final_proj_out_channels = 0;
  MatchaConv1dLayerInfo final_proj;
};

struct MatchaBaseCFMInfo {
  int64_t n_feats = 0;
  int64_t n_spks = 1;
  int64_t spk_emb_dim = 128;
  CFMParams cfm_params;
  std::string solver = "euler";
  double sigma_min = 1e-6;
  double sigma_min_fallback = 1e-4;
  bool estimator_initialized = false;
  bool forward_samples_noise_by_temperature = true;
  bool forward_uses_linear_t_span = true;
  bool solve_euler_tracks_intermediate_solution = true;
  bool solve_euler_updates_dt_from_t_span = true;
  bool compute_loss_samples_random_timestep = true;
  bool compute_loss_samples_noise = true;
  bool compute_loss_uses_conditional_flow = true;
  bool compute_loss_uses_vector_field_target = true;
  bool compute_loss_passes_cond_to_estimator = false;
  bool compute_loss_uses_unmasked_mse = true;
  bool compute_loss_normalizes_by_mask_sum_and_channels = true;
};

struct MatchaCFMInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t n_spks = 1;
  int64_t spk_emb_dim = 64;
  int64_t effective_estimator_in_channels = 0;
  bool speaker_channels_added_when_n_spks_gt_one = true;
  MatchaBaseCFMInfo base;
  std::string estimator_type = "Decoder";
  MatchaDecoderTopology estimator;
};

struct MatchaSnakeBetaInfo {
  int64_t in_features = 0;
  std::vector<int64_t> out_features;
  int64_t projection_in_features = 0;
  std::vector<int64_t> projection_out_features;
  std::vector<int64_t> parameter_shape;
  int64_t parameter_count = 0;
  double alpha = 1.0;
  bool alpha_trainable = true;
  bool alpha_logscale = true;
  double no_div_by_zero = 1e-9;
  std::vector<double> alpha_initial_values;
  std::vector<double> beta_initial_values;
  std::vector<double> alpha_runtime_values;
  std::vector<double> beta_runtime_values;
};

struct MatchaFeedForwardInfo {
  int64_t dim = 0;
  int64_t dim_out = 0;
  int64_t mult = 0;
  int64_t inner_dim = 0;
  double dropout = 0.0;
  MatchaFeedForwardActivationKind activation = MatchaFeedForwardActivationKind::Geglu;
  std::string activation_fn;
  bool final_dropout = false;
  bool approximate = false;
  bool uses_snake_beta = false;
  MatchaSnakeBetaInfo snake_beta;
};

struct MatchaFeedForwardWeights {
  std::vector<float> proj_in_weight;
  std::vector<float> proj_in_bias;
  std::vector<float> proj_out_weight;
  std::vector<float> proj_out_bias;
  std::vector<float> snake_alpha;
  std::vector<float> snake_beta;
};

struct MatchaAttentionInfo {
  int64_t query_dim = 0;
  int64_t cross_attention_dim = 0;
  int64_t heads = 0;
  int64_t dim_head = 0;
  double dropout = 0.0;
  bool bias = false;
  bool upcast_attention = false;
  bool uses_cross_attention = false;
};

struct MatchaAttentionWeights {
  std::vector<float> to_q_weight;
  std::vector<float> to_q_bias;
  std::vector<float> to_k_weight;
  std::vector<float> to_k_bias;
  std::vector<float> to_v_weight;
  std::vector<float> to_v_bias;
  std::vector<float> to_out_weight;
  std::vector<float> to_out_bias;
};

struct MatchaAttentionForwardResult {
  FloatTensorData output;
  FloatTensorData attention;
};

struct MatchaTransformerBlockInfo {
  int64_t dim = 0;
  int64_t num_attention_heads = 0;
  int64_t attention_head_dim = 0;
  double dropout = 0.0;
  int64_t cross_attention_dim = 0;
  std::string activation_fn;
  int64_t num_embeds_ada_norm = 0;
  bool attention_bias = false;
  bool only_cross_attention = false;
  bool double_self_attention = false;
  bool upcast_attention = false;
  bool norm_elementwise_affine = true;
  std::string norm_type;
  bool final_dropout = false;
  bool use_ada_layer_norm_zero = false;
  bool use_ada_layer_norm = false;
  MatchaTransformerNormKind norm1 = MatchaTransformerNormKind::LayerNorm;
  bool has_norm2 = false;
  MatchaTransformerNormKind norm2 = MatchaTransformerNormKind::LayerNorm;
  MatchaTransformerNormKind norm3 = MatchaTransformerNormKind::LayerNorm;
  MatchaAttentionInfo attn1;
  bool has_attn2 = false;
  MatchaAttentionInfo attn2;
  MatchaFeedForwardInfo feed_forward;
  int64_t chunk_size = 0;
  int64_t chunk_dim = 0;
};

struct MatchaTransformerBlockWeights {
  std::vector<float> norm1_weight;
  std::vector<float> norm1_bias;
  MatchaAttentionWeights attn1;
  std::vector<float> norm2_weight;
  std::vector<float> norm2_bias;
  MatchaAttentionWeights attn2;
  std::vector<float> norm3_weight;
  std::vector<float> norm3_bias;
  MatchaFeedForwardWeights feed_forward;
};

struct MatchaTransformerBlockForwardResult {
  FloatTensorData output;
  FloatTensorData attn1_attention;
  FloatTensorData attn2_attention;
};

struct MatchaDecoderBlockWeights {
  MatchaTransformerBlockWeights transformer_block;
};

struct MatchaDecoderBlockForwardResult {
  FloatTensorData output;
  MatchaTransformerBlockForwardResult transformer_block;
};

struct MatchaDecoderStageWeights {
  MatchaResnetBlock1DWeights resnet;
  std::vector<MatchaDecoderBlockWeights> blocks;
  std::vector<float> sampling_weight;
  std::vector<float> sampling_bias;
};

struct MatchaDecoderStageForwardResult {
  FloatTensorData output;
  FloatTensorData residual;
  FloatTensorData next_mask;
  std::vector<MatchaDecoderBlockForwardResult> blocks;
};

struct MatchaDecoderWeights {
  MatchaTimestepEmbeddingWeights time_mlp;
  std::vector<MatchaDecoderStageWeights> down_blocks;
  std::vector<MatchaDecoderStageWeights> mid_blocks;
  std::vector<MatchaDecoderStageWeights> up_blocks;
  MatchaBlock1DWeights final_block;
  std::vector<float> final_proj_weight;
  std::vector<float> final_proj_bias;
};

struct MatchaDecoderForwardResult {
  FloatTensorData output;
  FloatTensorData time_embedding;
  std::vector<MatchaDecoderStageForwardResult> down_blocks;
  std::vector<MatchaDecoderStageForwardResult> mid_blocks;
  std::vector<MatchaDecoderStageForwardResult> up_blocks;
};

struct MatchaTextLayerNormInfo {
  int64_t channels = 0;
  double eps = 1e-4;
  std::vector<int64_t> parameter_shape;
  double gamma_initial_value = 1.0;
  double beta_initial_value = 0.0;
};

struct MatchaTextConv1dInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t padding = 0;
  bool zero_initialized = false;
};

struct MatchaConvReluNormInfo {
  int64_t in_channels = 0;
  int64_t hidden_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_size = 0;
  int64_t n_layers = 0;
  double p_dropout = 0.0;
  std::vector<MatchaTextConv1dInfo> conv_layers;
  std::vector<MatchaTextLayerNormInfo> norm_layers;
  MatchaTextConv1dInfo projection;
  bool residual = true;
};

struct MatchaConvReluNormWeights {
  std::vector<std::vector<float>> conv_weights;
  std::vector<std::vector<float>> conv_biases;
  std::vector<std::vector<float>> norm_gammas;
  std::vector<std::vector<float>> norm_betas;
  std::vector<float> projection_weight;
  std::vector<float> projection_bias;
};

struct MatchaDurationPredictorInfo {
  int64_t in_channels = 0;
  int64_t filter_channels = 0;
  int64_t kernel_size = 0;
  double p_dropout = 0.0;
  MatchaTextConv1dInfo conv_1;
  MatchaTextLayerNormInfo norm_1;
  MatchaTextConv1dInfo conv_2;
  MatchaTextLayerNormInfo norm_2;
  MatchaTextConv1dInfo projection;
};

struct MatchaDurationPredictorWeights {
  std::vector<float> conv_1_weight;
  std::vector<float> conv_1_bias;
  std::vector<float> norm_1_gamma;
  std::vector<float> norm_1_beta;
  std::vector<float> conv_2_weight;
  std::vector<float> conv_2_bias;
  std::vector<float> norm_2_gamma;
  std::vector<float> norm_2_beta;
  std::vector<float> projection_weight;
  std::vector<float> projection_bias;
};

struct MatchaTextFfnInfo {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t filter_channels = 0;
  int64_t kernel_size = 0;
  double p_dropout = 0.0;
  MatchaTextConv1dInfo conv_1;
  MatchaTextConv1dInfo conv_2;
};

struct MatchaTextFfnWeights {
  std::vector<float> conv_1_weight;
  std::vector<float> conv_1_bias;
  std::vector<float> conv_2_weight;
  std::vector<float> conv_2_bias;
};

struct MatchaRotaryPositionalEmbeddingInfo {
  int64_t dim = 0;
  int64_t base = 10000;
  int64_t cached_seq_len = 0;
  int64_t theta_count = 0;
  std::vector<int64_t> cache_shape;
  int64_t input_channels = 0;
  int64_t pass_through_channels = 0;
};

struct MatchaTextMultiHeadAttentionInfo {
  int64_t channels = 0;
  int64_t out_channels = 0;
  int64_t n_heads = 0;
  int64_t k_channels = 0;
  bool heads_share = true;
  double p_dropout = 0.0;
  bool proximal_bias = false;
  bool proximal_init = false;
  int64_t query_rotary_dim = 0;
  int64_t key_rotary_dim = 0;
  MatchaRotaryPositionalEmbeddingInfo query_rotary;
  MatchaRotaryPositionalEmbeddingInfo key_rotary;
  double attention_scale = 0.0;
  double mask_fill_value = -1.0e4;
  MatchaTextConv1dInfo conv_q;
  MatchaTextConv1dInfo conv_k;
  MatchaTextConv1dInfo conv_v;
  MatchaTextConv1dInfo conv_o;
  bool conv_q_xavier_uniform = true;
  bool conv_k_xavier_uniform = true;
  bool conv_v_xavier_uniform = true;
  bool conv_k_copied_from_q = false;
};

struct MatchaTextMultiHeadAttentionWeights {
  std::vector<float> conv_q_weight;
  std::vector<float> conv_q_bias;
  std::vector<float> conv_k_weight;
  std::vector<float> conv_k_bias;
  std::vector<float> conv_v_weight;
  std::vector<float> conv_v_bias;
  std::vector<float> conv_o_weight;
  std::vector<float> conv_o_bias;
};

struct MatchaTextMultiHeadAttentionForwardResult {
  FloatTensorData output;
  FloatTensorData attention;
};

struct MatchaTextEncoderStackInfo {
  int64_t hidden_channels = 0;
  int64_t filter_channels = 0;
  int64_t n_heads = 0;
  int64_t n_layers = 0;
  int64_t kernel_size = 1;
  double p_dropout = 0.0;
  std::vector<MatchaTextMultiHeadAttentionInfo> attn_layers;
  std::vector<MatchaTextLayerNormInfo> norm_layers_1;
  std::vector<MatchaTextFfnInfo> ffn_layers;
  std::vector<MatchaTextLayerNormInfo> norm_layers_2;
};

struct MatchaTextEncoderStackWeights {
  std::vector<MatchaTextMultiHeadAttentionWeights> attn_weights;
  std::vector<std::vector<float>> norm_1_gamma;
  std::vector<std::vector<float>> norm_1_beta;
  std::vector<MatchaTextFfnWeights> ffn_weights;
  std::vector<std::vector<float>> norm_2_gamma;
  std::vector<std::vector<float>> norm_2_beta;
};

struct MatchaTextEncoderStackForwardResult {
  FloatTensorData output;
  std::vector<FloatTensorData> attentions;
};

struct MatchaTextEncoderInfo {
  std::string encoder_type;
  int64_t n_vocab = 0;
  int64_t n_feats = 0;
  int64_t n_channels = 0;
  int64_t spk_emb_dim = 128;
  int64_t n_spks = 1;
  bool uses_speaker_conditioning = false;
  bool uses_prenet = false;
  double embedding_init_mean = 0.0;
  double embedding_init_std = 0.0;
  double embedding_scale = 0.0;
  MatchaConvReluNormInfo prenet;
  int64_t encoder_input_channels = 0;
  MatchaTextEncoderStackInfo encoder;
  MatchaTextConv1dInfo proj_m;
  MatchaDurationPredictorInfo proj_w;
};

struct MatchaTextEncoderWeights {
  std::vector<float> embedding_weight;
  MatchaConvReluNormWeights prenet_weights;
  MatchaTextEncoderStackWeights encoder_weights;
  std::vector<float> proj_m_weight;
  std::vector<float> proj_m_bias;
  MatchaDurationPredictorWeights proj_w_weights;
};

struct MatchaTextEncoderForwardResult {
  FloatTensorData mu;
  FloatTensorData logw;
  FloatTensorData x_mask;
  std::vector<FloatTensorData> encoder_attentions;
};

struct S3ConditionalDecoderStageInfo {
  MatchaDecoderStageKind stage = MatchaDecoderStageKind::Down;
  int64_t index = 0;
  int64_t resnet_input_channels = 0;
  int64_t resnet_output_channels = 0;
  int64_t time_embedding_dim = 0;
  bool causal = true;
  bool uses_causal_resnet = true;
  MatchaResnetBlock1DInfo resnet;
  S3CausalResnetBlock1DInfo causal_resnet;
  int64_t block_count = 0;
  MatchaTransformerBlockInfo transformer_block;
  int64_t static_chunk_size = 0;
  MatchaDecoderSamplingKind sampling = MatchaDecoderSamplingKind::None;
  Conv1dSpec sampling_conv;
  bool uses_causal_sampling_conv = false;
  S3CausalConv1dInfo causal_sampling_conv;
};

struct S3ConditionalDecoderStageWeights {
  MatchaResnetBlock1DWeights resnet;
  S3CausalResnetBlock1DWeights causal_resnet;
  std::vector<MatchaTransformerBlockWeights> blocks;
  std::vector<float> sampling_weight;
  std::vector<float> sampling_bias;
};

struct S3ConditionalDecoderStageForwardResult {
  FloatTensorData output;
  FloatTensorData residual;
  FloatTensorData next_mask;
  std::vector<MatchaTransformerBlockForwardResult> blocks;
};

struct S3ConditionalDecoderWeights {
  MatchaTimestepEmbeddingWeights time_mlp;
  std::vector<float> time_embed_mixer_weight;
  std::vector<S3ConditionalDecoderStageWeights> down_blocks;
  std::vector<S3ConditionalDecoderStageWeights> mid_blocks;
  std::vector<S3ConditionalDecoderStageWeights> up_blocks;
  MatchaBlock1DWeights final_block;
  S3CausalBlock1DWeights causal_final_block;
  std::vector<float> final_proj_weight;
  std::vector<float> final_proj_bias;
};

struct S3ConditionalDecoderForwardResult {
  FloatTensorData output;
  FloatTensorData time_embedding;
  FloatTensorData meanflow_end_time_embedding;
  std::vector<S3ConditionalDecoderStageForwardResult> down_blocks;
  std::vector<S3ConditionalDecoderStageForwardResult> mid_blocks;
  std::vector<S3ConditionalDecoderStageForwardResult> up_blocks;
};

struct S3ConditionalDecoderTopology {
  int64_t in_channels = 320;
  int64_t out_channels = 80;
  bool causal = true;
  bool meanflow = false;
  std::vector<int64_t> channels;
  double dropout = 0.0;
  int64_t attention_head_dim = 64;
  int64_t n_blocks = 4;
  int64_t num_mid_blocks = 12;
  int64_t num_heads = 8;
  std::string activation_fn = "gelu";
  int64_t static_chunk_size = 0;
  int64_t sinusoidal_time_embedding_dim = 0;
  double sinusoidal_time_embedding_scale = 1000.0;
  int64_t time_embedding_dim = 0;
  std::string time_activation_fn = "silu";
  MatchaTimestepEmbeddingInfo time_mlp;
  bool has_time_embed_mixer = false;
  IntMeanflowTimeMixerInfo time_embed_mixer;
  std::vector<S3ConditionalDecoderStageInfo> down_blocks;
  std::vector<S3ConditionalDecoderStageInfo> mid_blocks;
  std::vector<S3ConditionalDecoderStageInfo> up_blocks;
  int64_t final_block_channels = 0;
  bool uses_causal_final_block = true;
  MatchaBlock1DInfo final_block;
  S3CausalBlock1DInfo causal_final_block;
  int64_t final_proj_in_channels = 0;
  int64_t final_proj_out_channels = 0;
  MatchaConv1dLayerInfo final_proj;
};

struct S3EmbeddingInfo {
  int64_t num_embeddings = 0;
  int64_t embedding_dim = 0;
};

struct S3PositionalEncodingInfo {
  S3PositionalEncodingKind kind = S3PositionalEncodingKind::Absolute;
  std::string registry_key = "abs_pos";
  std::string class_name = "PositionalEncoding";
  int64_t d_model = 0;
  double dropout_rate = 0.0;
  int64_t max_len = 0;
  double xscale = 1.0;
  bool reverse = false;
  bool adds_to_input = true;
  bool scales_input_by_xscale = true;
  bool uses_standard_sinusoidal_table = true;
  bool uses_whisper_sinusoidal_table = false;
  bool uses_learnable_parameter = false;
  bool returns_zero_embedding = false;
  bool uses_espnet_relative_window = false;
  bool extends_pe_on_forward = false;
  bool supports_batched_offsets = true;
  bool clamps_negative_batched_offsets = true;
  bool ignores_offset = false;
  bool dropout_applied_to_input = true;
  bool dropout_applied_to_positional_embedding = true;
  std::vector<int64_t> pe_shape;
};

struct S3SubsamplingModuleInfo {
  S3SubsamplingKind kind = S3SubsamplingKind::LinearNoSubsampling;
  std::string registry_key = "linear";
  std::string class_name = "LinearNoSubsampling";
  int64_t idim = 0;
  int64_t odim = 0;
  double dropout_rate = 0.0;
  int64_t subsampling_rate = 1;
  int64_t right_context = 0;
  bool has_embedding = false;
  S3EmbeddingInfo embedding;
  bool has_linear = false;
  S3LinearLayerInfo linear;
  bool has_output_linear = false;
  S3LinearLayerInfo output_linear;
  bool has_layer_norm = false;
  int64_t layer_norm_shape = 0;
  double layer_norm_eps = 1e-5;
  bool has_dropout = false;
  bool has_relu = false;
  bool has_gelu = false;
  int64_t activation_count = 0;
  std::vector<S3Conv1dLayerInfo> conv1d_layers;
  std::vector<S3Conv2dLayerInfo> conv2d_layers;
  bool transposes_time_channel_for_conv1d = false;
  bool unsqueezes_channel_for_conv2d = false;
  bool flattens_conv2d_feature_axis = false;
  std::vector<int64_t> mask_slice_starts;
  std::vector<int64_t> mask_slice_steps;
  bool mask_start_depends_on_input_length = false;
  int64_t mask_even_input_start = 0;
  int64_t mask_odd_input_start = 0;
  S3PositionalEncodingInfo pos_enc;
  bool returns_positional_embedding = true;
};

struct S3SubsamplingModuleWeights {
  std::vector<float> linear_weight;
  std::vector<float> linear_bias;
  std::vector<float> layer_norm_weight;
  std::vector<float> layer_norm_bias;
};

struct S3SubsamplingModuleForwardResult {
  FloatTensorData output;
  FloatTensorData pos_emb;
  FloatTensorData mask;
};

struct S3PreLookaheadLayerInfo {
  int64_t channels = 512;
  int64_t pre_lookahead_len = 3;
  int64_t conv1_kernel_size = 4;
  int64_t conv1_pad_right = 3;
  int64_t conv2_kernel_size = 3;
  int64_t conv2_pad_left = 2;
  bool residual = true;
};

struct S3PreLookaheadLayerWeights {
  std::vector<float> conv1_weight;
  std::vector<float> conv1_bias;
  std::vector<float> conv2_weight;
  std::vector<float> conv2_bias;
};

struct S3Upsample1DInfo {
  int64_t channels = 512;
  int64_t out_channels = 512;
  int64_t stride = 2;
  int64_t interpolate_scale = 2;
  std::string interpolate_mode = "nearest";
  int64_t conv_kernel_size = 5;
  int64_t conv_stride = 1;
  int64_t pad_left = 4;
  int64_t pad_right = 0;
};

struct S3Upsample1DWeights {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
};

struct S3Upsample1DForwardResult {
  FloatTensorData output;
  std::vector<int64_t> output_lengths;
};

struct S3UpsampleConformerEncoderInfo {
  int64_t input_size = 512;
  int64_t output_size = 512;
  int64_t attention_heads = 8;
  int64_t linear_units = 2048;
  int64_t num_blocks = 6;
  int64_t up_num_blocks = 4;
  double dropout_rate = 0.1;
  double positional_dropout_rate = 0.1;
  double attention_dropout_rate = 0.1;
  bool normalize_before = true;
  std::string input_layer = "linear";
  std::string pos_enc_layer_type = "rel_pos_espnet";
  std::string selfattention_layer_type = "rel_selfattn";
  std::string activation_type = "swish";
  int64_t static_chunk_size = 0;
  bool use_dynamic_chunk = false;
  bool use_dynamic_left_chunk = false;
  int64_t positionwise_conv_kernel_size = 1;
  bool macaron_style = false;
  bool use_cnn_module = false;
  int64_t cnn_module_kernel = 15;
  bool causal = false;
  std::string cnn_module_norm = "batch_norm";
  bool key_bias = true;
  bool gradient_checkpointing = false;
  double after_norm_eps = 1e-5;
  S3SubsamplingModuleInfo embed;
  S3PositionalEncodingInfo positional_encoding;
  S3PreLookaheadLayerInfo pre_lookahead;
  std::vector<S3ConformerEncoderLayerInfo> encoders;
  S3Upsample1DInfo upsample;
  S3SubsamplingModuleInfo up_embed;
  S3PositionalEncodingInfo up_positional_encoding;
  std::vector<S3ConformerEncoderLayerInfo> up_encoders;
};

struct S3UpsampleConformerEncoderWeights {
  S3SubsamplingModuleWeights embed;
  S3PreLookaheadLayerWeights pre_lookahead;
  std::vector<S3ConformerEncoderLayerWeights> encoders;
  S3Upsample1DWeights upsample;
  S3SubsamplingModuleWeights up_embed;
  std::vector<S3ConformerEncoderLayerWeights> up_encoders;
  std::vector<float> after_norm_weight;
  std::vector<float> after_norm_bias;
};

struct S3UpsampleConformerEncoderForwardResult {
  FloatTensorData output;
  FloatTensorData mask;
  std::vector<int64_t> output_lengths;
};

struct S3ConditionalCFMInfo {
  bool meanflow = false;
  int64_t in_channels = 240;
  int64_t n_feats = 240;
  int64_t n_spks = 1;
  int64_t spk_emb_dim = 80;
  int64_t effective_estimator_in_channels = 320;
  int64_t estimator_out_channels = 80;
  CFMParams cfm_params;
  std::string solver = "euler";
  std::string t_scheduler = "cosine";
  double sigma_min = 1e-6;
  double training_cfg_rate = 0.2;
  double inference_cfg_rate = 0.7;
  std::string estimator_type = "ConditionalDecoder";
  S3ConditionalDecoderTopology estimator;
  bool forward_not_implemented_on_base_conditional = true;
  bool casts_inputs_to_estimator_dtype = true;
  bool duplicates_batch_for_cfg = true;
  int64_t cfg_batch_multiplier = 2;
  bool zero_initializes_cfg_buffers = true;
  bool unconditional_branch_zeros_mu_spks_cond = true;
  bool applies_classifier_free_guidance = true;
  std::vector<std::string> cast_all_argument_names;
  bool cast_all_preserves_non_floating = true;
  bool cast_all_preserves_target_dtype = true;
  bool cast_all_casts_other_floating_to_estimator_dtype = true;
  std::vector<std::string> solve_euler_cfg_buffer_names;
  std::vector<std::string> solve_euler_cfg_buffer_shapes;
  std::vector<std::string> solve_euler_both_half_inputs;
  std::vector<std::string> solve_euler_conditional_half_inputs;
  std::vector<std::string> solve_euler_estimator_input_names;
  bool solve_euler_avoids_concat_for_trt_memory_format = true;
  bool solve_euler_passes_r_only_for_meanflow = true;
  bool solve_euler_splits_estimator_output_by_batch = true;
  bool solve_euler_uses_cfg_formula = true;
  bool solve_euler_updates_sample_by_dt_dxdt = true;
  bool solve_euler_returns_original_input_dtype = true;
  bool compute_loss_samples_random_timestep = true;
  bool compute_loss_applies_cosine_scheduler = true;
  bool compute_loss_drops_conditions_by_training_cfg = true;
  bool compute_loss_uses_masked_mse = true;
};

struct S3CausalConditionalCFMInfo {
  int64_t in_channels = 240;
  int64_t n_spks = 1;
  int64_t spk_emb_dim = 80;
  int64_t effective_estimator_in_channels = 320;
  CFMParams cfm_params;
  std::string estimator_type = "ConditionalDecoder";
  S3ConditionalDecoderTopology estimator;
  S3ConditionalCFMInfo conditional;
  bool rand_noise_cache_disabled = true;
  bool cosine_scheduler_disabled_for_meanflow = true;
  bool cfg_used_when_not_meanflow = true;
  bool basic_euler_used_for_meanflow = true;
  bool supports_noised_mels = true;
  bool noised_mels_overwrite_tail_noise = true;
  bool returns_sample_and_empty_cache = true;
  std::vector<std::string> basic_euler_estimator_input_names;
  bool basic_euler_uses_single_batch_without_cfg = true;
  bool basic_euler_passes_r_to_estimator = true;
  bool basic_euler_updates_sample_by_dt_dxdt = true;
  bool basic_euler_returns_original_input_dtype = true;
};

struct S3CausalConditionalCFMForwardResult {
  FloatTensorData sample;
  FloatTensorData flow_cache;
};

struct S3CausalMaskedDiffWithXvecInfo {
  int64_t input_size = 512;
  int64_t output_size = 80;
  int64_t spk_embed_dim = 192;
  std::string output_type = "mel";
  int64_t vocab_size = SPEECH_VOCAB_SIZE;
  int64_t input_frame_rate = S3_TOKEN_RATE;
  bool only_mask_loss = true;
  int64_t token_mel_ratio = 2;
  int64_t pre_lookahead_len = 3;
  S3EmbeddingInfo input_embedding;
  S3LinearLayerInfo spk_embed_affine_layer;
  S3UpsampleConformerEncoderInfo encoder;
  S3LinearLayerInfo encoder_proj;
  S3CausalConditionalCFMInfo decoder;
  bool compute_loss_normalizes_embedding = true;
  bool compute_loss_masks_token_embedding = true;
  bool compute_loss_randomly_conditions_prefix = true;
  double compute_loss_condition_probability = 0.5;
  double compute_loss_max_condition_fraction = 0.3;
  bool compute_loss_uses_encoder_lengths_sum_for_mask = true;
  bool compute_loss_transposes_encoder_output_to_decoder_mu = true;
  bool compute_loss_passes_conditions_to_decoder = true;
  bool inference_normalizes_embedding = true;
  bool inference_repeats_prompt_inputs_to_batch = true;
  bool inference_repeats_embedding_to_batch = true;
  bool inference_concatenates_prompt_tokens_before_tokens = true;
  bool inference_masks_input_embedding_by_token_lengths = true;
  bool inference_logs_out_of_range_tokens = true;
  bool inference_trims_pre_lookahead_when_not_finalized = true;
  int64_t finalize_false_trim_frames = 6;
  bool inference_splits_prompt_and_generated_mel_lengths = true;
  bool inference_builds_prompt_condition_prefix = true;
  bool inference_transposes_conditions_to_channels_first = true;
  bool inference_repeats_mask_to_batch_when_needed = true;
  bool inference_passes_noised_mels_to_decoder = true;
  bool inference_passes_meanflow_to_decoder = true;
  bool inference_slices_prompt_frames_from_output = true;
  bool inference_returns_feature_and_empty_cache = true;
};

struct S3CausalMaskedDiffWithXvecWeights {
  std::vector<float> input_embedding_weight;
  std::vector<float> spk_embed_affine_weight;
  std::vector<float> spk_embed_affine_bias;
  S3UpsampleConformerEncoderWeights encoder;
  std::vector<float> encoder_proj_weight;
  std::vector<float> encoder_proj_bias;
  S3ConditionalDecoderWeights decoder;
};

struct S3CausalMaskedDiffWithXvecPreparedInference {
  FloatTensorData mu;
  FloatTensorData mask;
  FloatTensorData speaker_embedding;
  FloatTensorData cond;
  std::vector<int64_t> encoded_lengths;
  int64_t prompt_frames = 0;
  int64_t generated_frames = 0;
};

struct S3CausalMaskedDiffWithXvecInferenceResult {
  FloatTensorData feature;
  S3CausalMaskedDiffWithXvecPreparedInference prepared;
  S3CausalConditionalCFMForwardResult decoder;
};

struct S3Token2MelTopology {
  bool meanflow = false;
  std::string tokenizer_name = "speech_tokenizer_v2_25hz";
  int64_t tokenizer_sample_rate = S3_SR;
  int64_t mel_sample_rate = S3GEN_SR;
  std::string mel_extractor = "mel_spectrogram";
  std::string speaker_encoder_type = "CAMPPlus";
  bool speaker_encoder_memory_efficient = false;
  int64_t speaker_encoder_embedding_size = 192;
  S3CausalMaskedDiffWithXvecInfo flow;
  bool accepts_ref_wav_or_ref_dict = true;
  bool batch_size_one_documented = true;
  int64_t max_reference_seconds_warning = 10;
  int64_t reference_token_to_mel_ratio = 2;
};

struct S3Token2MelWeights {
  S3CausalMaskedDiffWithXvecWeights flow;
};

struct S3Token2MelForwardResult {
  FloatTensorData mel;
  S3CausalMaskedDiffWithXvecInferenceResult flow;
};

struct S3Token2MelReference {
  std::vector<int64_t> prompt_token;
  int64_t prompt_token_time = 0;
  std::vector<int64_t> prompt_token_lengths;
  FloatTensorData prompt_feat;
  FloatTensorData embedding;
  int64_t prompt_feat_time = 0;
  int64_t original_prompt_token_time = 0;
  bool trimmed_prompt_tokens = false;
};

struct S3Token2WavTopology {
  S3Token2MelTopology token2mel;
  S3F0PredictorInfo f0_predictor;
  HifiganGeneratorInfo mel2wav;
  std::vector<std::string> ignore_state_dict_missing;
  int64_t trim_fade_half_samples = S3GEN_SR / 50;
  int64_t trim_fade_total_samples = 2 * (S3GEN_SR / 50);
  std::string estimator_dtype = "fp32";
  bool skip_vocoder_supported = true;
  bool hift_cache_source_initialized_empty = true;
  int64_t flow_default_timesteps = 10;
  int64_t meanflow_default_timesteps = 2;
};

struct S3Token2WavWeights {
  S3Token2MelWeights token2mel;
  HifiganGeneratorForwardWeights mel2wav;
};

struct S3Token2WavForwardResult {
  FloatTensorData output;
  bool returned_mel = true;
  S3Token2MelForwardResult token2mel;
  HifiganGeneratorForwardResult vocoder;
};

std::string to_string(NonlinearLayerKind kind);

std::string to_string(MatchaDecoderBlockKind kind);

std::string to_string(MatchaDecoderStageKind kind);

std::string to_string(MatchaDecoderSamplingKind kind);

std::string to_string(MatchaFeedForwardActivationKind kind);

std::string to_string(MatchaTransformerNormKind kind);

std::string to_string(S3PositionalEncodingKind kind);

std::string to_string(S3SubsamplingKind kind);

std::string to_string(S3TensorDType dtype);

bool s3_tensor_dtype_is_floating_point(S3TensorDType dtype);

std::vector<S3CastAllPlanItem> s3_cast_all_plan(
    const std::vector<S3TensorDType>& input_dtypes,
    S3TensorDType target_dtype);

MatchaDecoderBlockKind matcha_decoder_block_kind(const std::string& block_type);

MatchaTransformerNormKind matcha_transformer_norm_kind(
    const std::string& norm_type,
    int64_t num_embeds_ada_norm = 0);

MatchaFeedForwardActivationKind matcha_feed_forward_activation_kind(
    const std::string& activation_fn);

MatchaSnakeBetaInfo matcha_snake_beta_info(
    int64_t in_features,
    int64_t out_features,
    double alpha = 1.0,
    bool alpha_trainable = true,
    bool alpha_logscale = true);

MatchaSnakeBetaInfo matcha_snake_beta_info(
    int64_t in_features,
    const std::vector<int64_t>& out_features,
    double alpha = 1.0,
    bool alpha_trainable = true,
    bool alpha_logscale = true);

MatchaFeedForwardInfo matcha_feed_forward_info(
    int64_t dim,
    int64_t dim_out = 0,
    int64_t mult = 4,
    double dropout = 0.0,
    const std::string& activation_fn = "geglu",
    bool final_dropout = false);

FloatTensorData matcha_feed_forward_forward(
    const MatchaFeedForwardInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaFeedForwardWeights& weights);

MatchaAttentionInfo matcha_attention_info(
    int64_t query_dim,
    int64_t heads,
    int64_t dim_head,
    double dropout = 0.0,
    bool bias = false,
    int64_t cross_attention_dim = 0,
    bool upcast_attention = false);

MatchaAttentionForwardResult matcha_attention_forward(
    const MatchaAttentionInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaAttentionWeights& weights,
    const FloatTensorData* encoder_hidden_states = nullptr,
    const FloatTensorData* attention_mask = nullptr);

MatchaTransformerBlockInfo matcha_transformer_block_info(
    int64_t dim,
    int64_t num_attention_heads,
    int64_t attention_head_dim,
    double dropout = 0.0,
    int64_t cross_attention_dim = 0,
    const std::string& activation_fn = "geglu",
    int64_t num_embeds_ada_norm = 0,
    bool attention_bias = false,
    bool only_cross_attention = false,
    bool double_self_attention = false,
    bool upcast_attention = false,
    bool norm_elementwise_affine = true,
    const std::string& norm_type = "layer_norm",
    bool final_dropout = false);

MatchaTransformerBlockInfo matcha_transformer_block_set_chunk_feed_forward(
    MatchaTransformerBlockInfo info,
    int64_t chunk_size,
    int64_t chunk_dim);

int64_t matcha_feed_forward_chunk_count(int64_t dimension_size, int64_t chunk_size);

MatchaTransformerBlockForwardResult matcha_transformer_block_forward(
    const MatchaTransformerBlockInfo& info,
    const FloatTensorData& hidden_states,
    const MatchaTransformerBlockWeights& weights,
    const FloatTensorData* attention_mask = nullptr,
    const FloatTensorData* encoder_hidden_states = nullptr,
    const FloatTensorData* encoder_attention_mask = nullptr);

MatchaConv1dLayerInfo matcha_conv1d_layer_info(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride = 1,
    int64_t padding = 0,
    bool transposed = false,
    bool zero_initialized = false,
    bool kaiming_relu_initialized = false);

MatchaLinearLayerInfo matcha_linear_layer_info(
    int64_t in_features,
    int64_t out_features,
    bool bias = true,
    bool kaiming_relu_initialized = false);

MatchaBlock1DInfo matcha_block1d_info(int64_t dim,
                                      int64_t dim_out,
                                      int64_t groups = 8);

FloatTensorData matcha_block1d_forward(
    const MatchaBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const MatchaBlock1DWeights& weights);

MatchaResnetBlock1DInfo matcha_resnet_block1d_info(int64_t dim,
                                                   int64_t dim_out,
                                                   int64_t time_emb_dim,
                                                   int64_t groups = 8);

FloatTensorData matcha_resnet_block1d_forward(
    const MatchaResnetBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const MatchaResnetBlock1DWeights& weights);

MatchaTimestepEmbeddingInfo matcha_timestep_embedding_info(
    int64_t in_channels,
    int64_t time_embed_dim,
    const std::string& act_fn = "silu",
    int64_t out_dim = 0,
    const std::string& post_act_fn = "",
    int64_t cond_proj_dim = 0);

FloatTensorData matcha_timestep_embedding_forward(
    const MatchaTimestepEmbeddingInfo& info,
    const FloatTensorData& sample,
    const MatchaTimestepEmbeddingWeights& weights,
    const FloatTensorData* condition = nullptr);

S3TransposeInfo s3_transpose_info(int64_t dim0, int64_t dim1);

S3CausalConv1dInfo s3_causal_conv1d_info(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride = 1,
    int64_t dilation = 1,
    int64_t groups = 1,
    bool bias = true,
    const std::string& padding_mode = "zeros");

S3CausalBlock1DInfo s3_causal_block1d_info(int64_t dim, int64_t dim_out);

FloatTensorData s3_causal_conv1d_forward(
    const S3CausalConv1dInfo& info,
    const FloatTensorData& x,
    const std::vector<float>& weight,
    const std::vector<float>& bias);

FloatTensorData s3_causal_block1d_forward(
    const S3CausalBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const S3CausalBlock1DWeights& weights);

S3CausalResnetBlock1DInfo s3_causal_resnet_block1d_info(
    int64_t dim,
    int64_t dim_out,
    int64_t time_emb_dim,
    int64_t groups = 8);

FloatTensorData s3_causal_resnet_block1d_forward(
    const S3CausalResnetBlock1DInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const S3CausalResnetBlock1DWeights& weights);

IntMeanflowTimeMixerInfo intmeanflow_time_mixer_info(int64_t dims);

MatchaTextLayerNormInfo matcha_text_layer_norm_info(int64_t channels,
                                                    double eps = 1e-4);

FloatTensorData matcha_text_layer_norm_forward(const FloatTensorData& x,
                                               const std::vector<float>& gamma,
                                               const std::vector<float>& beta,
                                               double eps = 1e-4);

MatchaTextConv1dInfo matcha_text_conv1d_info(int64_t in_channels,
                                             int64_t out_channels,
                                             int64_t kernel_size,
                                             bool zero_initialized = false);

FloatTensorData matcha_text_conv1d_forward(const MatchaTextConv1dInfo& info,
                                           const FloatTensorData& x,
                                           const std::vector<float>& weight,
                                           const std::vector<float>& bias);

MatchaConvReluNormInfo matcha_conv_relu_norm_info(int64_t in_channels,
                                                  int64_t hidden_channels,
                                                  int64_t out_channels,
                                                  int64_t kernel_size,
                                                  int64_t n_layers,
                                                  double p_dropout);

FloatTensorData matcha_conv_relu_norm_forward(
    const MatchaConvReluNormInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const MatchaConvReluNormWeights& weights);

MatchaDurationPredictorInfo matcha_duration_predictor_info(
    int64_t in_channels,
    int64_t filter_channels,
    int64_t kernel_size,
    double p_dropout);

FloatTensorData matcha_duration_predictor_forward(
    const MatchaDurationPredictorInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const MatchaDurationPredictorWeights& weights);

MatchaTextFfnInfo matcha_text_ffn_info(int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t filter_channels,
                                       int64_t kernel_size,
                                       double p_dropout = 0.0);

FloatTensorData matcha_text_ffn_forward(const MatchaTextFfnInfo& info,
                                        const FloatTensorData& x,
                                        const FloatTensorData& x_mask,
                                        const MatchaTextFfnWeights& weights);

MatchaRotaryPositionalEmbeddingInfo matcha_rotary_positional_embedding_info(
    int64_t dim,
    int64_t cached_seq_len = 0,
    int64_t input_channels = 0,
    int64_t base = 10000);

MatchaTextMultiHeadAttentionInfo matcha_text_multi_head_attention_info(
    int64_t channels,
    int64_t out_channels,
    int64_t n_heads,
    bool heads_share = true,
    double p_dropout = 0.0,
    bool proximal_bias = false,
    bool proximal_init = false);

MatchaTextMultiHeadAttentionForwardResult matcha_text_multi_head_attention_forward(
    const MatchaTextMultiHeadAttentionInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& c,
    const MatchaTextMultiHeadAttentionWeights& weights,
    const FloatTensorData* attn_mask = nullptr);

MatchaTextEncoderStackInfo matcha_text_encoder_stack_info(
    int64_t hidden_channels,
    int64_t filter_channels,
    int64_t n_heads,
    int64_t n_layers,
    int64_t kernel_size = 1,
    double p_dropout = 0.0);

MatchaTextEncoderStackForwardResult matcha_text_encoder_stack_forward(
    const MatchaTextEncoderStackInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const MatchaTextEncoderStackWeights& weights);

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
    int64_t n_spks = 1,
    int64_t spk_emb_dim = 128);

MatchaTextEncoderForwardResult matcha_text_encoder_forward(
    const MatchaTextEncoderInfo& info,
    const std::vector<int64_t>& token_ids,
    int64_t batch,
    const std::vector<int64_t>& x_lengths,
    const MatchaTextEncoderWeights& weights,
    const FloatTensorData* speaker_embeddings = nullptr);

MatchaDecoderBlockInfo matcha_decoder_block_info(
    const std::string& block_type,
    int64_t dim,
    int64_t attention_head_dim,
    int64_t num_heads,
    double dropout,
    const std::string& act_fn = "snake");

MatchaDecoderBlockForwardResult matcha_decoder_block_forward(
    const MatchaDecoderBlockInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const MatchaDecoderBlockWeights& weights);

MatchaDecoderStageForwardResult matcha_decoder_stage_forward(
    const MatchaDecoderStageInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const MatchaDecoderStageWeights& weights);

MatchaDecoderForwardResult matcha_decoder_forward(
    const MatchaDecoderTopology& topology,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& mu,
    const std::vector<float>& timesteps,
    const MatchaDecoderWeights& weights,
    const FloatTensorData* speaker_embeddings = nullptr);

MatchaDecoderTopology matcha_decoder_topology(
    int64_t in_channels,
    int64_t out_channels,
    const std::vector<int64_t>& channels = {256, 256},
    double dropout = 0.05,
    int64_t attention_head_dim = 64,
    int64_t n_blocks = 1,
    int64_t num_mid_blocks = 2,
    int64_t num_heads = 4,
    const std::string& act_fn = "snake",
    const std::string& down_block_type = "transformer",
    const std::string& mid_block_type = "transformer",
    const std::string& up_block_type = "transformer");

MatchaBaseCFMInfo matcha_base_cfm_info(int64_t n_feats,
                                       int64_t n_spks = 1,
                                       int64_t spk_emb_dim = 128);

MatchaCFMInfo matcha_cfm_info(
    int64_t in_channels,
    int64_t out_channels,
    int64_t n_spks = 1,
    int64_t spk_emb_dim = 64,
    const std::vector<int64_t>& decoder_channels = {256, 256},
    double dropout = 0.05,
    int64_t attention_head_dim = 64,
    int64_t n_blocks = 1,
    int64_t num_mid_blocks = 2,
    int64_t num_heads = 4,
    const std::string& act_fn = "snake",
    const std::string& down_block_type = "transformer",
    const std::string& mid_block_type = "transformer",
    const std::string& up_block_type = "transformer");

S3ConditionalDecoderTopology s3_conditional_decoder_topology(
    int64_t in_channels = 320,
    int64_t out_channels = 80,
    bool causal = true,
    const std::vector<int64_t>& channels = {256},
    double dropout = 0.0,
    int64_t attention_head_dim = 64,
    int64_t n_blocks = 4,
    int64_t num_mid_blocks = 12,
    int64_t num_heads = 8,
    const std::string& act_fn = "gelu",
    bool meanflow = false);

S3ConditionalDecoderStageForwardResult s3_conditional_decoder_stage_forward(
    const S3ConditionalDecoderStageInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& time_emb,
    const S3ConditionalDecoderStageWeights& weights);

S3ConditionalDecoderForwardResult s3_conditional_decoder_forward(
    const S3ConditionalDecoderTopology& topology,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& mu,
    const std::vector<float>& timesteps,
    const S3ConditionalDecoderWeights& weights,
    const FloatTensorData* speaker_embeddings = nullptr,
    const FloatTensorData* cond = nullptr,
    const std::vector<float>* meanflow_end_timesteps = nullptr);

S3ConditionalDecoderWeights s3_conditional_decoder_weights_from_state_dict(
    const S3ConditionalDecoderTopology& topology,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3ConditionalDecoderWeights s3_conditional_decoder_weights_from_checkpoint(
    const S3ConditionalDecoderTopology& topology,
    const std::string& path,
    const std::string& prefix = "");

S3EmbeddingInfo s3_embedding_info(int64_t num_embeddings,
                                  int64_t embedding_dim);

S3PositionalEncodingInfo s3_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate,
    int64_t max_len = 5000,
    bool reverse = false);

S3PositionalEncodingInfo s3_rel_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate,
    int64_t max_len = 5000);

S3PositionalEncodingInfo s3_whisper_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate,
    int64_t max_len = 1500);

S3PositionalEncodingInfo s3_learnable_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate,
    int64_t max_len = 448);

S3PositionalEncodingInfo s3_no_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate);

S3PositionalEncodingInfo s3_espnet_rel_positional_encoding_module_info(
    int64_t d_model,
    double dropout_rate,
    int64_t max_len = 5000);

S3PositionalEncodingInfo s3_positional_encoding_module_info(
    const std::string& registry_key,
    int64_t d_model,
    double dropout_rate,
    int64_t max_len = 0);

S3SubsamplingModuleInfo s3_subsampling_module_info(
    const std::string& registry_key,
    int64_t idim,
    int64_t odim,
    double dropout_rate,
    const std::string& pos_enc_layer_type = "rel_pos_espnet",
    double positional_dropout_rate = 0.1,
    int64_t pos_enc_max_len = 0);

S3SubsamplingModuleForwardResult s3_subsampling_module_forward(
    const S3SubsamplingModuleInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& x_mask,
    const S3SubsamplingModuleWeights& weights,
    int64_t offset = 0);

S3SubsamplingModuleWeights s3_subsampling_module_weights_from_state_dict(
    const S3SubsamplingModuleInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3PreLookaheadLayerInfo s3_pre_lookahead_layer_info(
    int64_t channels = 512,
    int64_t pre_lookahead_len = 3);

FloatTensorData s3_pre_lookahead_layer_forward(
    const S3PreLookaheadLayerInfo& info,
    const FloatTensorData& inputs,
    const S3PreLookaheadLayerWeights& weights);

S3PreLookaheadLayerWeights s3_pre_lookahead_layer_weights_from_state_dict(
    const S3PreLookaheadLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3Upsample1DInfo s3_upsample1d_info(int64_t channels = 512,
                                    int64_t out_channels = 512,
                                    int64_t stride = 2);

S3Upsample1DForwardResult s3_upsample1d_forward(
    const S3Upsample1DInfo& info,
    const FloatTensorData& inputs,
    const std::vector<int64_t>& input_lengths,
    const S3Upsample1DWeights& weights);

S3Upsample1DWeights s3_upsample1d_weights_from_state_dict(
    const S3Upsample1DInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3UpsampleConformerEncoderInfo s3_upsample_conformer_encoder_info(
    int64_t input_size = 512,
    int64_t output_size = 512,
    int64_t attention_heads = 8,
    int64_t linear_units = 2048,
    int64_t num_blocks = 6,
    int64_t up_num_blocks = 4,
    double dropout_rate = 0.1,
    double positional_dropout_rate = 0.1,
    double attention_dropout_rate = 0.1,
    bool normalize_before = true,
    const std::string& input_layer = "linear",
    const std::string& pos_enc_layer_type = "rel_pos_espnet",
    const std::string& selfattention_layer_type = "rel_selfattn",
    const std::string& activation_type = "swish",
    bool macaron_style = false,
    bool use_cnn_module = false);

S3UpsampleConformerEncoderForwardResult s3_upsample_conformer_encoder_forward(
    const S3UpsampleConformerEncoderInfo& info,
    const FloatTensorData& xs,
    const std::vector<int64_t>& xs_lens,
    const S3UpsampleConformerEncoderWeights& weights,
    int64_t decoding_chunk_size = 0,
    int64_t num_decoding_left_chunks = -1);

S3UpsampleConformerEncoderWeights
s3_upsample_conformer_encoder_weights_from_state_dict(
    const S3UpsampleConformerEncoderInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3UpsampleConformerEncoderWeights
s3_upsample_conformer_encoder_weights_from_checkpoint(
    const S3UpsampleConformerEncoderInfo& info,
    const std::string& path,
    const std::string& prefix = "");

S3ConditionalCFMInfo s3_conditional_cfm_info(
    bool meanflow = false,
    int64_t in_channels = 240,
    int64_t n_spks = 1,
    int64_t spk_emb_dim = 80,
    int64_t estimator_out_channels = 80);

S3CausalConditionalCFMInfo s3_causal_conditional_cfm_info(
    bool meanflow = false,
    int64_t in_channels = 240,
    int64_t n_spks = 1,
    int64_t spk_emb_dim = 80);

S3CausalConditionalCFMForwardResult s3_causal_conditional_cfm_forward(
    const S3CausalConditionalCFMInfo& info,
    const FloatTensorData& mu,
    const FloatTensorData& mask,
    int64_t n_timesteps,
    const S3ConditionalDecoderWeights& weights,
    const FloatTensorData& initial_noise,
    const FloatTensorData* speaker_embeddings = nullptr,
    const FloatTensorData* cond = nullptr,
    const FloatTensorData* noised_mels = nullptr,
    bool meanflow = false);

S3CausalMaskedDiffWithXvecInfo s3_causal_masked_diff_with_xvec_info(
    bool meanflow = false,
    int64_t input_size = 512,
    int64_t output_size = 80,
    int64_t spk_embed_dim = 192,
    int64_t vocab_size = SPEECH_VOCAB_SIZE,
    const std::string& output_type = "mel",
    int64_t input_frame_rate = S3_TOKEN_RATE,
    bool only_mask_loss = true,
    int64_t token_mel_ratio = 2,
    int64_t pre_lookahead_len = 3);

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
    bool finalize = true);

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
    bool finalize = true,
    int64_t n_timesteps = 10,
    const FloatTensorData* noised_mels = nullptr,
    bool meanflow = false);

S3CausalMaskedDiffWithXvecWeights
s3_causal_masked_diff_with_xvec_weights_from_state_dict(
    const S3CausalMaskedDiffWithXvecInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3CausalMaskedDiffWithXvecWeights
s3_causal_masked_diff_with_xvec_weights_from_checkpoint(
    const S3CausalMaskedDiffWithXvecInfo& info,
    const std::string& path,
    const std::string& prefix = "");

S3Token2MelTopology s3_token2mel_topology(bool meanflow = false);

FloatTensorData s3gen_mel_spectrogram(const std::vector<float>& audio,
                                      int64_t n_fft = 1920,
                                      int64_t num_mels = 80,
                                      int sample_rate = S3GEN_SR,
                                      int64_t hop_size = 480,
                                      int64_t win_size = 1920,
                                      int64_t fmin = 0,
                                      int64_t fmax = 8000);

S3Token2MelReference s3_token2mel_embed_ref(
    const S3Token2MelTopology& topology,
    const Audio& ref_audio,
    const std::vector<int64_t>& prompt_tokens,
    int64_t prompt_token_time,
    const XVectorCampPlusInfo& speaker_info,
    const XVectorCampPlusWeights& speaker_weights,
    int64_t speaker_num_mel_bins = 80);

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
    bool finalize = false,
    int64_t n_cfm_timesteps = 0,
    const FloatTensorData* noised_mels = nullptr);
S3Token2MelForwardResult s3_token2mel_forward_generated(
    const S3Token2MelTopology& topology,
    const std::vector<int64_t>& generated_speech_tokens,
    const S3Token2MelReference& reference,
    const S3Token2MelWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize = true,
    int64_t n_cfm_timesteps = 0,
    const FloatTensorData* noised_mels = nullptr,
    bool drop_invalid_tokens = true);

S3Token2MelWeights s3_token2mel_weights_from_state_dict(
    const S3Token2MelTopology& topology,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3Token2MelWeights s3_token2mel_weights_from_checkpoint(
    const S3Token2MelTopology& topology,
    const std::string& path,
    const std::string& prefix = "");

S3Token2WavTopology s3_token2wav_topology(bool meanflow = false);

S3Token2WavWeights s3_token2wav_weights_from_state_dict(
    const S3Token2WavTopology& topology,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3Token2WavWeights s3_token2wav_weights_from_checkpoint(
    const S3Token2WavTopology& topology,
    const std::string& path,
    const std::string& prefix = "");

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
    bool finalize = false,
    bool skip_vocoder = true,
    int64_t n_cfm_timesteps = 0,
    const FloatTensorData* noised_mels = nullptr);
S3Token2WavForwardResult s3_token2wav_forward_generated(
    const S3Token2WavTopology& topology,
    const std::vector<int64_t>& generated_speech_tokens,
    const S3Token2MelReference& reference,
    const S3Token2WavWeights& weights,
    const FloatTensorData& initial_noise,
    bool finalize = true,
    bool skip_vocoder = true,
    int64_t n_cfm_timesteps = 0,
    const FloatTensorData* noised_mels = nullptr,
    bool drop_invalid_tokens = true);

BoolMatrix subsequent_mask(int64_t size);

BoolMatrix subsequent_chunk_mask(int64_t size,
                                 int64_t chunk_size,
                                 int64_t num_left_chunks = -1);

BoolMatrix add_optional_chunk_mask(const BoolMatrix& masks,
                                   bool use_dynamic_chunk,
                                   bool use_dynamic_left_chunk,
                                   int64_t decoding_chunk_size,
                                   int64_t static_chunk_size,
                                   int64_t num_decoding_left_chunks,
                                   bool enable_full_context = true);

BoolMatrix make_pad_mask(const std::vector<int64_t>& lengths, int64_t max_len = 0);

BoolMatrix sequence_mask(const std::vector<int64_t>& lengths, int64_t max_length = 0);

FloatMatrix mask_to_bias(const BoolMatrix& mask);

FloatMatrix attention_bias_proximal(int64_t length);

int64_t hifigan_get_padding(int64_t kernel_size, int64_t dilation = 1);

int64_t hifigan_upsample_padding(int64_t kernel_size, int64_t upsample_rate);

int64_t hifigan_upsample_scale(const std::vector<int64_t>& upsample_rates,
                               int64_t hop_len);

std::vector<int64_t> hifigan_source_downsample_rates(
    const std::vector<int64_t>& upsample_rates);

HifiganSourceDownsampleConv hifigan_source_downsample_conv(int64_t rate);

HifiganConv1dInfo hifigan_conv1d_info(int64_t in_channels,
                                      int64_t out_channels,
                                      int64_t kernel_size,
                                      int64_t stride = 1,
                                      int64_t padding = 0,
                                      int64_t dilation = 1,
                                      bool transposed = false,
                                      bool weight_norm = false,
                                      bool bias = true);

HifiganSnakeInfo hifigan_snake_info(int64_t in_features,
                                    double alpha = 1.0,
                                    bool alpha_trainable = true,
                                    bool alpha_logscale = false);

HifiganResBlockInfo hifigan_resblock_info(
    int64_t channels = 512,
    int64_t kernel_size = 3,
    const std::vector<int64_t>& dilations = {1, 3, 5});

FloatTensorData hifigan_snake_forward(const HifiganSnakeInfo& info,
                                      const FloatTensorData& input,
                                      const HifiganSnakeWeights& weights);

FloatTensorData hifigan_resblock_forward(const HifiganResBlockInfo& info,
                                         const FloatTensorData& input,
                                         const HifiganResBlockWeights& weights);

HifiganConv1dWeights hifigan_conv1d_weights_from_state_dict(
    const HifiganConv1dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix);

HifiganSnakeWeights hifigan_snake_weights_from_state_dict(
    const HifiganSnakeInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix);

HifiganResBlockWeights hifigan_resblock_weights_from_state_dict(
    const HifiganResBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix);

HifiganSineGenInfo hifigan_sinegen_info(int64_t sampling_rate,
                                        int64_t harmonic_num = 0,
                                        double sine_amp = 0.1,
                                        double noise_std = 0.003,
                                        double voiced_threshold = 0.0);

HifiganSineGenForwardResult hifigan_sinegen_forward(
    const HifiganSineGenInfo& info,
    const FloatTensorData& f0,
    const FloatTensorData& standard_noise = FloatTensorData(),
    const std::vector<float>& phases = {});

HifiganSourceModuleInfo hifigan_source_module_info(
    int64_t sampling_rate,
    int64_t upsample_scale,
    int64_t harmonic_num = 0,
    double sine_amp = 0.1,
    double add_noise_std = 0.003,
    double voiced_threshold = 0.0);

HifiganSourceModuleForwardResult hifigan_source_module_forward(
    const HifiganSourceModuleInfo& info,
    const FloatTensorData& f0,
    const HifiganSourceModuleWeights& weights,
    const FloatTensorData& sine_standard_noise = FloatTensorData(),
    const FloatTensorData& source_standard_noise = FloatTensorData(),
    const std::vector<float>& phases = {});

HifiganSourceModuleWeights hifigan_source_module_weights_from_state_dict(
    const HifiganSourceModuleInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix);

HifiganGeneratorInfo hifigan_generator_info(
    int64_t in_channels = 80,
    int64_t base_channels = 512,
    int64_t nb_harmonics = 8,
    int64_t sampling_rate = 22050,
    double nsf_alpha = 0.1,
    double nsf_sigma = 0.003,
    double nsf_voiced_threshold = 10.0,
    const std::vector<int64_t>& upsample_rates = {8, 8},
    const std::vector<int64_t>& upsample_kernel_sizes = {16, 16},
    int64_t istft_n_fft = 16,
    int64_t istft_hop_len = 4,
    const std::vector<int64_t>& resblock_kernel_sizes = {3, 7, 11},
    const std::vector<std::vector<int64_t>>& resblock_dilation_sizes = {
        {1, 3, 5}, {1, 3, 5}, {1, 3, 5}},
    const std::vector<int64_t>& source_resblock_kernel_sizes = {7, 11},
    const std::vector<std::vector<int64_t>>& source_resblock_dilation_sizes = {
        {1, 3, 5}, {1, 3, 5}},
    double lrelu_slope = 0.1,
    double audio_limit = 0.99,
    bool has_f0_predictor = true);

HifiganGeneratorDecodeResult hifigan_generator_decode_forward(
    const HifiganGeneratorInfo& info,
    const FloatTensorData& mel,
    const FloatTensorData& source,
    const HifiganGeneratorWeights& weights,
    int64_t output_length = 0);

HifiganGeneratorWeights hifigan_generator_decode_weights_from_state_dict(
    const HifiganGeneratorInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

HifiganGeneratorWeights hifigan_generator_decode_weights_from_checkpoint(
    const HifiganGeneratorInfo& info,
    const std::string& path,
    const std::string& prefix = "");

HifiganGeneratorForwardResult hifigan_generator_forward(
    const HifiganGeneratorInfo& info,
    const S3F0PredictorInfo& f0_info,
    const FloatTensorData& speech_feat,
    const HifiganGeneratorForwardWeights& weights,
    const FloatTensorData& cache_source = FloatTensorData(),
    const FloatTensorData& sine_standard_noise = FloatTensorData(),
    const FloatTensorData& source_standard_noise = FloatTensorData(),
    const std::vector<float>& phases = {},
    int64_t output_length = 0);

S3LinearLayerInfo s3_linear_layer_info(int64_t in_features,
                                       int64_t out_features,
                                       bool bias = true);

S3PositionwiseFeedForwardInfo s3_positionwise_feed_forward_info(
    int64_t idim,
    int64_t hidden_units,
    double dropout_rate,
    const std::string& activation_fn = "relu");

FloatTensorData s3_positionwise_feed_forward_forward(
    const S3PositionwiseFeedForwardInfo& info,
    const FloatTensorData& xs,
    const S3PositionwiseFeedForwardWeights& weights);

S3PositionwiseFeedForwardWeights s3_positionwise_feed_forward_weights_from_state_dict(
    const S3PositionwiseFeedForwardInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3MoEFFNLayerInfo s3_moe_ffn_layer_info(
    int64_t n_expert,
    int64_t n_expert_per_token,
    int64_t idim,
    int64_t hidden_units,
    double dropout_rate,
    const std::string& activation_fn = "relu");

S3F0PredictorInfo s3_f0_predictor_info(int64_t num_class = 1,
                                       int64_t in_channels = 80,
                                       int64_t cond_channels = 512);

S3F0PredictorForwardResult s3_f0_predictor_forward(
    const S3F0PredictorInfo& info,
    const FloatTensorData& input,
    const S3F0PredictorWeights& weights);

S3F0PredictorWeights s3_f0_predictor_weights_from_state_dict(
    const S3F0PredictorInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3F0PredictorWeights s3_f0_predictor_weights_from_checkpoint(
    const S3F0PredictorInfo& info,
    const std::string& path,
    const std::string& prefix = "");

HifiganGeneratorForwardWeights hifigan_generator_forward_weights_from_state_dict(
    const HifiganGeneratorInfo& info,
    const S3F0PredictorInfo& f0_info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

HifiganGeneratorForwardWeights hifigan_generator_forward_weights_from_checkpoint(
    const HifiganGeneratorInfo& info,
    const S3F0PredictorInfo& f0_info,
    const std::string& path,
    const std::string& prefix = "");

S3MultiHeadedAttentionInfo s3_multi_headed_attention_info(
    int64_t n_head,
    int64_t n_feat,
    double dropout_rate,
    bool key_bias = true);

S3MultiHeadedAttentionForwardResult s3_multi_headed_attention_forward(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const S3MultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask = nullptr);

S3MultiHeadedAttentionForwardResult s3_multi_headed_attention_forward(
    const S3MultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const S3MultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask,
    const FloatTensorData* cache);

S3MultiHeadedAttentionWeights s3_multi_headed_attention_weights_from_state_dict(
    const S3MultiHeadedAttentionInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3RelPositionMultiHeadedAttentionInfo s3_rel_position_multi_headed_attention_info(
    int64_t n_head,
    int64_t n_feat,
    double dropout_rate,
    bool key_bias = true);

S3MultiHeadedAttentionForwardResult s3_rel_position_multi_headed_attention_forward(
    const S3RelPositionMultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const FloatTensorData& pos_emb,
    const S3RelPositionMultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask = nullptr);

S3MultiHeadedAttentionForwardResult s3_rel_position_multi_headed_attention_forward(
    const S3RelPositionMultiHeadedAttentionInfo& info,
    const FloatTensorData& query,
    const FloatTensorData& key,
    const FloatTensorData& value,
    const FloatTensorData& pos_emb,
    const S3RelPositionMultiHeadedAttentionWeights& weights,
    const FloatTensorData* mask,
    const FloatTensorData* cache);

S3RelPositionMultiHeadedAttentionWeights
s3_rel_position_multi_headed_attention_weights_from_state_dict(
    const S3RelPositionMultiHeadedAttentionInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

int64_t hifigan_istft_feature_channels(int64_t n_fft);

int64_t hifigan_istft_magnitude_channels(int64_t n_fft);

int64_t hifigan_istft_phase_channels(int64_t n_fft);

std::vector<float> hifigan_periodic_hann_window(int64_t n_fft);

HifiganStftForwardResult hifigan_stft_forward(const FloatTensorData& audio,
                                              int64_t n_fft,
                                              int64_t hop_len,
                                              bool center = true);

FloatTensorData hifigan_istft_forward(const FloatTensorData& magnitude,
                                      const FloatTensorData& phase,
                                      int64_t n_fft,
                                      int64_t hop_len,
                                      int64_t length = 0,
                                      bool center = true);

FloatTensorData hifigan_istft_features_forward(const FloatTensorData& features,
                                               int64_t n_fft,
                                               int64_t hop_len,
                                               double audio_limit = 0.99,
                                               int64_t length = 0,
                                               bool center = true);

std::vector<float> s3_token2wav_trim_fade_window(
    int64_t half_samples = S3GEN_SR / 50);

FloatTensorData s3_token2wav_apply_trim_fade(
    const FloatTensorData& audio,
    int64_t half_samples = S3GEN_SR / 50);

ConformerConvolutionInfo conformer_convolution_info(
    int64_t kernel_size,
    bool causal = false,
    const std::string& norm = "batch_norm");

S3Conv1dLayerInfo s3_conv1d_layer_info(int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t kernel_size,
                                       int64_t stride = 1,
                                       int64_t padding = 0,
                                       int64_t groups = 1,
                                       bool bias = true);

S3Conv2dLayerInfo s3_conv2d_layer_info(int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t kernel_size,
                                       int64_t stride = 1,
                                       int64_t padding = 0,
                                       bool bias = true);

S3ConvolutionModuleInfo s3_convolution_module_info(
    int64_t channels,
    int64_t kernel_size = 15,
    const std::string& activation_fn = "relu",
    const std::string& norm = "batch_norm",
    bool causal = false,
    bool bias = true);

S3ConvolutionModuleForwardResult s3_convolution_module_forward(
    const S3ConvolutionModuleInfo& info,
    const FloatTensorData& x,
    const S3ConvolutionModuleWeights& weights,
    const FloatTensorData* mask_pad = nullptr,
    const FloatTensorData* cache = nullptr);

S3ConvolutionModuleWeights s3_convolution_module_weights_from_state_dict(
    const S3ConvolutionModuleInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3TransformerEncoderLayerInfo s3_transformer_encoder_layer_info(
    int64_t size,
    const std::string& self_attention_type = "rel_selfattn",
    int64_t hidden_units = 2048,
    double dropout_rate = 0.1,
    const std::string& activation_fn = "swish",
    bool normalize_before = true,
    int64_t attention_heads = 8,
    double attention_dropout_rate = 0.1,
    bool key_bias = true);

S3ConformerEncoderLayerInfo s3_conformer_encoder_layer_info(
    int64_t size,
    const std::string& self_attention_type = "rel_selfattn",
    int64_t hidden_units = 2048,
    double dropout_rate = 0.1,
    const std::string& activation_fn = "swish",
    bool normalize_before = true,
    bool macaron_style = false,
    bool use_cnn_module = false,
    int64_t cnn_module_kernel = 15,
    bool causal = false,
    const std::string& cnn_module_norm = "batch_norm",
    int64_t attention_heads = 8,
    double attention_dropout_rate = 0.1,
    bool key_bias = true);

S3ConformerEncoderLayerWeights s3_conformer_encoder_layer_weights_from_state_dict(
    const S3ConformerEncoderLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

S3ConformerEncoderLayerForwardResult s3_conformer_encoder_layer_forward(
    const S3ConformerEncoderLayerInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& pos_emb,
    const S3ConformerEncoderLayerWeights& weights);

S3ConformerEncoderLayerForwardResult s3_conformer_encoder_layer_forward(
    const S3ConformerEncoderLayerInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& pos_emb,
    const S3ConformerEncoderLayerWeights& weights,
    const FloatTensorData* mask_pad,
    const FloatTensorData* cnn_cache);

S3ConformerEncoderLayerForwardResult s3_conformer_encoder_layer_forward(
    const S3ConformerEncoderLayerInfo& info,
    const FloatTensorData& x,
    const FloatTensorData& mask,
    const FloatTensorData& pos_emb,
    const S3ConformerEncoderLayerWeights& weights,
    const FloatTensorData* mask_pad,
    const FloatTensorData* att_cache,
    const FloatTensorData* cnn_cache);

Conv1dSpec downsample1d_conv_spec();

Conv1dSpec upsample1d_conv_spec(bool use_conv = false,
                                bool use_conv_transpose = true);

int64_t downsample1d_output_length(int64_t input_length);

int64_t upsample1d_output_length(int64_t input_length);

FloatTensorData downsample1d_forward(const FloatTensorData& input,
                                     const std::vector<float>& weight,
                                     const std::vector<float>& bias);

FloatTensorData upsample1d_forward(const FloatTensorData& input,
                                   const std::vector<float>& weight,
                                   const std::vector<float>& bias,
                                   bool use_conv = false,
                                   bool use_conv_transpose = true);

std::vector<int64_t> drop_invalid_s3gen_tokens(const std::vector<int64_t>& tokens);

std::vector<float> cfm_t_span(int64_t n_timesteps,
                              const std::string& scheduler = "cosine");

std::vector<float> cfm_conditional_flow(const std::vector<float>& x1,
                                        const std::vector<float>& z,
                                        const std::vector<float>& t,
                                        int64_t batch,
                                        int64_t channels,
                                        int64_t frames,
                                        double sigma_min = 1e-4);

std::vector<float> cfm_vector_field_target(const std::vector<float>& x1,
                                           const std::vector<float>& z,
                                           double sigma_min = 1e-4);

std::vector<float> cfm_euler_step(const std::vector<float>& x,
                                  const std::vector<float>& dphi_dt,
                                  double dt);

double cfm_estimator_mse_loss(const std::vector<float>& estimated,
                              const std::vector<float>& target,
                              const std::vector<float>& mask,
                              int64_t batch,
                              int64_t channels,
                              int64_t frames);

std::vector<float> sinegen_voiced_mask(const std::vector<float>& f0,
                                       double voiced_threshold = 0.0);

std::vector<float> sinegen_noise_amplitudes(const std::vector<float>& f0,
                                            double sine_amp = 0.1,
                                            double noise_std = 0.003,
                                            double voiced_threshold = 0.0);

std::vector<float> sinegen_sine_waves(const std::vector<float>& f0,
                                      int64_t batch,
                                      int64_t sample_len,
                                      int64_t harmonic_num = 0,
                                      int sample_rate = kSampleRate,
                                      double sine_amp = 0.1,
                                      const std::vector<float>& phases = {});

std::vector<float> dynamic_range_compression(const std::vector<float>& values,
                                             double C = 1.0,
                                             double clip_val = 1e-5);

std::vector<float> spectral_normalize(const std::vector<float>& magnitudes);

std::vector<float> intmeanflow_time_mixer_weight(int64_t dims);

double swish(double x);

double silu(double x);

double mish(double x);

double snake(double x, double alpha = 1.0, double no_div_by_zero = 1e-9);

double snake_beta(double x,
                  double alpha = 1.0,
                  double beta = 1.0,
                  double no_div_by_zero = 1e-9);

std::vector<float> sinusoidal_positional_embedding(const std::vector<float>& positions,
                                                   int64_t dim,
                                                   double scale = 1000.0);

FloatMatrix matcha_sinusoidal_pos_embedding(const std::vector<float>& positions,
                                            int64_t dim,
                                            double scale = 1000.0);

FloatMatrix transformer_positional_encoding(int64_t size,
                                            int64_t d_model,
                                            int64_t offset = 0);

FloatMatrix whisper_positional_encoding(int64_t size,
                                        int64_t d_model,
                                        int64_t offset = 0);

FloatMatrix no_positional_encoding(int64_t size, int64_t d_model);

FloatMatrix espnet_relative_positional_encoding(int64_t size, int64_t d_model);

std::vector<float> espnet_rel_shift(const std::vector<float>& values,
                                    int64_t batch,
                                    int64_t heads,
                                    int64_t time1,
                                    int64_t width);

std::vector<float> rotary_positional_embedding(const std::vector<float>& values,
                                               int64_t batch,
                                               int64_t heads,
                                               int64_t time,
                                               int64_t channels,
                                               int64_t rotary_dim,
                                               double base = 10000.0);

FloatMatrix pad_list(const std::vector<std::vector<float>>& sequences,
                     float pad_value = 0.0f);

FloatTensorData repeat_batch_dim(const std::vector<float>& values,
                                 const std::vector<int64_t>& shape,
                                 int64_t batch,
                                 int64_t ndim);

std::vector<float> statistics_pooling(const std::vector<float>& values,
                                      int64_t channels,
                                      int64_t frames,
                                      bool unbiased = true);

std::vector<float> segment_pooling(const std::vector<float>& values,
                                   int64_t channels,
                                   int64_t frames,
                                   int64_t segment_length = 100,
                                   const std::string& mode = "avg");

std::vector<NonlinearLayerKind> parse_nonlinear_config(const std::string& config_str);

FloatTensorData xvector_kaldi_fbank(const std::vector<float>& audio,
                                    int64_t num_mel_bins = 80,
                                    int sample_rate = kS3SampleRate);

XVectorExtractFeatureResult xvector_extract_feature(
    const std::vector<Audio>& audio,
    int64_t num_mel_bins = 80);

XVectorTdnnLayerInfo xvector_tdnn_layer_info(
    int64_t in_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride = 1,
    int64_t padding = 0,
    int64_t dilation = 1,
    bool bias = false,
    const std::string& config_str = "batchnorm-relu");

FloatTensorData xvector_tdnn_layer_forward(const XVectorTdnnLayerInfo& info,
                                           const FloatTensorData& x,
                                           const XVectorTdnnLayerWeights& weights);

XVectorTransitLayerInfo xvector_transit_layer_info(
    int64_t in_channels,
    int64_t out_channels,
    bool bias = true,
    const std::string& config_str = "batchnorm-relu");

FloatTensorData xvector_transit_layer_forward(
    const XVectorTransitLayerInfo& info,
    const FloatTensorData& x,
    const XVectorTransitLayerWeights& weights);

XVectorDenseLayerInfo xvector_dense_layer_info(
    int64_t in_channels,
    int64_t out_channels,
    bool bias = false,
    const std::string& config_str = "batchnorm-relu");

FloatTensorData xvector_dense_layer_forward(const XVectorDenseLayerInfo& info,
                                            const FloatTensorData& x,
                                            const XVectorDenseLayerWeights& weights);

XVectorCamLayerInfo xvector_cam_layer_info(
    int64_t bn_channels,
    int64_t out_channels,
    int64_t kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t dilation,
    bool bias,
    int64_t reduction = 2,
    int64_t segment_length = 100,
    const std::string& segment_pooling_mode = "avg");

FloatTensorData xvector_cam_layer_forward(const XVectorCamLayerInfo& info,
                                          const FloatTensorData& x,
                                          const XVectorCamLayerWeights& weights);

XVectorCamDenseTdnnLayerInfo xvector_cam_dense_tdnn_layer_info(
    int64_t in_channels,
    int64_t out_channels,
    int64_t bn_channels,
    int64_t kernel_size,
    int64_t stride = 1,
    int64_t dilation = 1,
    bool bias = false,
    const std::string& config_str = "batchnorm-relu",
    bool memory_efficient = false);

FloatTensorData xvector_cam_dense_tdnn_layer_forward(
    const XVectorCamDenseTdnnLayerInfo& info,
    const FloatTensorData& x,
    const XVectorCamDenseTdnnLayerWeights& weights);

XVectorCamDenseTdnnBlockInfo xvector_cam_dense_tdnn_block_info(
    int64_t num_layers,
    int64_t in_channels,
    int64_t out_channels,
    int64_t bn_channels,
    int64_t kernel_size,
    int64_t stride = 1,
    int64_t dilation = 1,
    bool bias = false,
    const std::string& config_str = "batchnorm-relu",
    bool memory_efficient = false);

FloatTensorData xvector_cam_dense_tdnn_block_forward(
    const XVectorCamDenseTdnnBlockInfo& info,
    const FloatTensorData& x,
    const XVectorCamDenseTdnnBlockWeights& weights);

XVectorBasicResBlockInfo xvector_basic_res_block_info(int64_t in_planes,
                                                      int64_t planes,
                                                      int64_t stride = 1);

FloatTensorData xvector_basic_res_block_forward(
    const XVectorBasicResBlockInfo& info,
    const FloatTensorData& x,
    const XVectorBasicResBlockWeights& weights);

XVectorFcmInfo xvector_fcm_info(int64_t feat_dim = 80,
                                int64_t m_channels = 32,
                                int64_t layer1_blocks = 2,
                                int64_t layer2_blocks = 2);

FloatTensorData xvector_fcm_forward(const XVectorFcmInfo& info,
                                    const FloatTensorData& x,
                                    const XVectorFcmWeights& weights);

XVectorCampPlusInfo xvector_campplus_info(
    int64_t feat_dim = 80,
    int64_t embedding_size = 192,
    int64_t growth_rate = 32,
    int64_t bn_size = 4,
    int64_t init_channels = 128,
    const std::string& config_str = "batchnorm-relu",
    bool memory_efficient = true,
    const std::string& output_level = "segment",
    std::vector<int64_t> block_num_layers = {12, 24, 16},
    std::vector<int64_t> block_kernel_sizes = {3, 3, 3},
    std::vector<int64_t> block_dilations = {1, 2, 2},
    int64_t fcm_m_channels = 32,
    int64_t fcm_layer1_blocks = 2,
    int64_t fcm_layer2_blocks = 2);

FloatTensorData xvector_campplus_forward(const XVectorCampPlusInfo& info,
                                         const FloatTensorData& x,
                                         const XVectorCampPlusWeights& weights);

XVectorConv2dWeights xvector_conv2d_weights_from_state_dict(
    const XVectorConv2dInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorTdnnLayerWeights xvector_tdnn_layer_weights_from_state_dict(
    const XVectorTdnnLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorTransitLayerWeights xvector_transit_layer_weights_from_state_dict(
    const XVectorTransitLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorDenseLayerWeights xvector_dense_layer_weights_from_state_dict(
    const XVectorDenseLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorCamLayerWeights xvector_cam_layer_weights_from_state_dict(
    const XVectorCamLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorCamDenseTdnnLayerWeights xvector_cam_dense_tdnn_layer_weights_from_state_dict(
    const XVectorCamDenseTdnnLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorCamDenseTdnnBlockWeights xvector_cam_dense_tdnn_block_weights_from_state_dict(
    const XVectorCamDenseTdnnBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorBasicResBlockWeights xvector_basic_res_block_weights_from_state_dict(
    const XVectorBasicResBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorFcmWeights xvector_fcm_weights_from_state_dict(
    const XVectorFcmInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorCampPlusWeights xvector_campplus_weights_from_state_dict(
    const XVectorCampPlusInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");

XVectorCampPlusWeights xvector_campplus_weights_from_checkpoint(
    const XVectorCampPlusInfo& info,
    const std::string& path,
    const std::string& prefix = "");

SubsamplingInfo subsampling_info(const std::string& class_name);

std::vector<int64_t> subsampling_mask_indices(int64_t input_length,
                                              const std::string& class_name);

const std::vector<std::string>& COSYVOICE_ACTIVATION_CLASS_NAMES();
const std::vector<std::string>& COSYVOICE_SUBSAMPLE_CLASS_NAMES();
const std::vector<std::string>& COSYVOICE_EMB_CLASS_NAMES();
const std::vector<std::string>& COSYVOICE_ATTENTION_CLASS_NAMES();

}  // namespace chatterbox
