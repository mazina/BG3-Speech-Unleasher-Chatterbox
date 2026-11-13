#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "chatterbox/sampler.hpp"
#include "chatterbox/types.hpp"

namespace chatterbox {

struct NamedFloatTensor;

struct TransformerConfig {
  int64_t vocab_size = 0;
  int64_t max_position_embeddings = 0;
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t head_dim = 0;
  int64_t num_key_value_heads = 0;
  std::string model_type;
};

struct T3LinearLayerInfo {
  int64_t in_features = 0;
  int64_t out_features = 0;
  bool bias = true;
};

struct LearnedPositionEmbeddingsInfo {
  int64_t seq_len = 0;
  int64_t model_dim = 0;
  double init_std = 0.02;
  std::vector<int64_t> embedding_shape;
};

struct T3RelativePositionBiasInfo {
  double scale = 1.0;
  bool causal = false;
  int64_t num_buckets = 32;
  int64_t max_distance = 128;
  int64_t heads = 8;
  std::vector<int64_t> embedding_shape;
};

struct T3AttentionQKVInfo {
  int64_t n_heads = 0;
  int64_t head_dim = 0;
  double scale = 0.0;
  bool flash = false;
  double dropout_rate = 0.1;
  bool has_flash_config = false;
  bool flash_enable_flash = false;
  bool flash_enable_math = true;
  bool flash_enable_mem_efficient = false;
};

struct T3AttentionBlockInfo {
  int64_t channels = 0;
  int64_t num_heads_argument = 1;
  int64_t num_head_channels_argument = -1;
  int64_t num_heads = 1;
  int64_t head_dim = 0;
  bool relative_pos_embeddings = false;
  bool flash_attention = true;
  double dropout_rate = 0.2;
  double scale = 0.0;
  int64_t layer_norm_shape = 0;
  double layer_norm_eps = 1e-5;
  T3LinearLayerInfo to_q;
  T3LinearLayerInfo to_k;
  T3LinearLayerInfo to_v;
  T3AttentionQKVInfo attention;
  T3LinearLayerInfo proj_out;
  T3RelativePositionBiasInfo relative_position_bias;
};

struct T3AttentionBlockWeights {
  std::vector<float> layer_norm_weight;
  std::vector<float> layer_norm_bias;
  std::vector<float> to_q_weight;
  std::vector<float> to_q_bias;
  std::vector<float> to_k_weight;
  std::vector<float> to_k_bias;
  std::vector<float> to_v_weight;
  std::vector<float> to_v_bias;
  std::vector<float> proj_out_weight;
  std::vector<float> proj_out_bias;
};

struct T3PerceiverInfo {
  int64_t pre_attention_query_token = 32;
  int64_t pre_attention_query_size = 1024;
  int64_t embedding_dim = 1024;
  int64_t num_attn_heads = 4;
  std::vector<int64_t> pre_attention_query_shape;
  double pre_attention_query_uniform_bound = 0.0;
  T3AttentionBlockInfo attention_block;
  int64_t forward_cross_attention_calls = 1;
  int64_t forward_self_attention_calls = 1;
};

struct T3PerceiverWeights {
  std::vector<float> pre_attention_query;
  T3AttentionBlockWeights attention;
};

struct T3CondEncInfo {
  std::string encoder_type = "voice_encoder";
  int64_t speaker_embed_size = 256;
  int64_t n_channels = 1024;
  T3LinearLayerInfo speaker_projection;
  bool emotion_adv = true;
  T3LinearLayerInfo emotion_adv_projection;
  bool use_perceiver_resampler = true;
  T3PerceiverInfo perceiver;
  bool clap_implemented = false;
  int64_t speaker_token_count = 1;
  int64_t clap_token_count = 0;
  int64_t emotion_token_count = 1;
  int64_t perceiver_prompt_token_count = 32;
};

struct T3CondEncForwardResult {
  std::vector<float> values;
  int64_t batch = 0;
  int64_t token_count = 0;
  int64_t channels = 0;

  float at(int64_t batch_index, int64_t token_index, int64_t channel_index) const;
};

struct T3CondEncWeights {
  std::vector<float> speaker_weight;
  std::vector<float> speaker_bias;
  std::vector<float> emotion_adv_weight;
  T3PerceiverWeights perceiver;
};

struct T3Tensor3D {
  std::vector<float> values;
  int64_t batch = 0;
  int64_t length = 0;
  int64_t channels = 0;

  float at(int64_t batch_index, int64_t time_index, int64_t channel_index) const;
};

struct T3InputEmbedsResult {
  T3Tensor3D embeddings;
  int64_t cond_length = 0;
};

struct T3InputEmbeddingInfo {
  int64_t text_vocab_size = 0;
  int64_t speech_vocab_size = 0;
  int64_t hidden_size = 0;
  int64_t max_text_tokens = 0;
  int64_t max_speech_tokens = 0;
  bool learned_position_embeddings = false;
  LearnedPositionEmbeddingsInfo text_position;
  LearnedPositionEmbeddingsInfo speech_position;
};

struct T3InputEmbeddingWeights {
  std::vector<float> text_embedding_weight;
  std::vector<float> speech_embedding_weight;
  std::vector<float> text_position_weight;
  std::vector<float> speech_position_weight;
};

struct T3ForwardPostprocessInfo {
  int64_t hidden_size = 0;
  int64_t text_vocab_size = 0;
  int64_t speech_vocab_size = 0;
  T3LinearLayerInfo text_head;
  T3LinearLayerInfo speech_head;
};

struct T3ForwardPostprocessWeights {
  std::vector<float> text_head_weight;
  std::vector<float> speech_head_weight;
  std::vector<float> speech_head_bias;
};

struct T3ForwardPostprocessResult {
  T3Tensor3D text_latents;
  T3Tensor3D speech_latents;
  T3Tensor3D text_logits;
  T3Tensor3D speech_logits;
  T3Tensor3D hidden_states;
};

struct T3LlamaRmsNormInfo {
  int64_t hidden_size = 0;
  double eps = 1e-5;
  std::vector<int64_t> weight_shape;
};

struct T3LlamaAttentionInfo {
  int64_t hidden_size = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;
  double rope_theta = 500000.0;
  double scale = 0.0;
  bool attention_bias = false;
  bool causal = true;
  T3LinearLayerInfo q_proj;
  T3LinearLayerInfo k_proj;
  T3LinearLayerInfo v_proj;
  T3LinearLayerInfo o_proj;
};

struct T3LlamaAttentionWeights {
  std::vector<float> q_proj_weight;
  std::vector<float> q_proj_bias;
  std::vector<float> k_proj_weight;
  std::vector<float> k_proj_bias;
  std::vector<float> v_proj_weight;
  std::vector<float> v_proj_bias;
  std::vector<float> o_proj_weight;
  std::vector<float> o_proj_bias;
};

struct T3LlamaKvCache {
  int64_t batch = 0;
  int64_t num_key_value_heads = 0;
  int64_t length = 0;
  int64_t head_dim = 0;
  std::vector<float> key;
  std::vector<float> value;
};

struct T3LlamaAttentionForwardResult {
  T3Tensor3D hidden_states;
  T3LlamaKvCache present;
};

struct T3LlamaMlpInfo {
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  bool mlp_bias = false;
  std::string hidden_act = "silu";
  T3LinearLayerInfo gate_proj;
  T3LinearLayerInfo up_proj;
  T3LinearLayerInfo down_proj;
};

struct T3LlamaMlpWeights {
  std::vector<float> gate_proj_weight;
  std::vector<float> gate_proj_bias;
  std::vector<float> up_proj_weight;
  std::vector<float> up_proj_bias;
  std::vector<float> down_proj_weight;
  std::vector<float> down_proj_bias;
};

struct T3LlamaDecoderLayerInfo {
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;
  double rms_norm_eps = 1e-5;
  double rope_theta = 500000.0;
  T3LlamaRmsNormInfo input_layernorm;
  T3LlamaAttentionInfo self_attn;
  T3LlamaRmsNormInfo post_attention_layernorm;
  T3LlamaMlpInfo mlp;
};

struct T3LlamaDecoderLayerWeights {
  std::vector<float> input_layernorm_weight;
  T3LlamaAttentionWeights self_attn;
  std::vector<float> post_attention_layernorm_weight;
  T3LlamaMlpWeights mlp;
};

struct T3LlamaDecoderLayerForwardResult {
  T3Tensor3D hidden_states;
  T3LlamaKvCache present;
};

struct T3LlamaModelInfo {
  int64_t hidden_size = 0;
  int64_t num_hidden_layers = 0;
  T3LlamaRmsNormInfo final_norm;
  std::vector<T3LlamaDecoderLayerInfo> layers;
};

struct T3LlamaModelWeights {
  std::vector<T3LlamaDecoderLayerWeights> layers;
  std::vector<float> final_norm_weight;
};

struct T3LlamaModelCache {
  std::vector<T3LlamaKvCache> layers;
};

struct T3LlamaModelForwardResult {
  T3Tensor3D last_hidden_state;
  std::vector<T3Tensor3D> hidden_states;
};

struct T3LlamaModelCachedForwardResult {
  T3Tensor3D last_hidden_state;
  std::vector<T3Tensor3D> hidden_states;
  T3LlamaModelCache past_key_values;
};

struct T3LlamaGenerateStepResult {
  std::vector<float> logits;
  T3Tensor3D speech_logits;
  T3Tensor3D last_hidden_state;
  T3LlamaModelCache past_key_values;
};

struct T3AutoregressiveGenerateResult {
  std::vector<int64_t> all_ids;
  std::vector<int64_t> generated_ids;
  std::vector<int64_t> speech_tokens;
  bool stopped = false;
};

struct T3LlamaGenerateResult {
  T3AutoregressiveGenerateResult generation;
  T3LlamaModelCache past_key_values;
};

struct T3Gpt2LayerNormInfo {
  int64_t hidden_size = 0;
  double eps = 1e-5;
  std::vector<int64_t> weight_shape;
  std::vector<int64_t> bias_shape;
};

struct T3Gpt2Conv1DInfo {
  int64_t in_features = 0;
  int64_t out_features = 0;
  bool bias = true;
};

struct T3Gpt2Conv1DWeights {
  std::vector<float> weight;
  std::vector<float> bias;
};

struct T3Gpt2AttentionInfo {
  int64_t hidden_size = 0;
  int64_t num_heads = 0;
  int64_t head_dim = 0;
  double scale = 0.0;
  bool causal = true;
  T3Gpt2Conv1DInfo c_attn;
  T3Gpt2Conv1DInfo c_proj;
};

struct T3Gpt2AttentionWeights {
  T3Gpt2Conv1DWeights c_attn;
  T3Gpt2Conv1DWeights c_proj;
};

struct T3Gpt2KvCache {
  int64_t batch = 0;
  int64_t num_heads = 0;
  int64_t length = 0;
  int64_t head_dim = 0;
  std::vector<float> key;
  std::vector<float> value;
};

struct T3Gpt2AttentionForwardResult {
  T3Tensor3D hidden_states;
  T3Gpt2KvCache present;
};

struct T3Gpt2MlpInfo {
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  std::string activation_function = "gelu_new";
  T3Gpt2Conv1DInfo c_fc;
  T3Gpt2Conv1DInfo c_proj;
};

struct T3Gpt2MlpWeights {
  T3Gpt2Conv1DWeights c_fc;
  T3Gpt2Conv1DWeights c_proj;
};

struct T3Gpt2BlockInfo {
  int64_t hidden_size = 0;
  int64_t num_heads = 0;
  int64_t head_dim = 0;
  int64_t intermediate_size = 0;
  double layer_norm_eps = 1e-5;
  T3Gpt2LayerNormInfo ln_1;
  T3Gpt2AttentionInfo attn;
  T3Gpt2LayerNormInfo ln_2;
  T3Gpt2MlpInfo mlp;
};

struct T3Gpt2BlockWeights {
  std::vector<float> ln_1_weight;
  std::vector<float> ln_1_bias;
  T3Gpt2AttentionWeights attn;
  std::vector<float> ln_2_weight;
  std::vector<float> ln_2_bias;
  T3Gpt2MlpWeights mlp;
};

struct T3Gpt2BlockForwardResult {
  T3Tensor3D hidden_states;
  T3Gpt2KvCache present;
};

struct T3Gpt2ModelInfo {
  int64_t hidden_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t max_position_embeddings = 0;
  LearnedPositionEmbeddingsInfo wpe;
  T3Gpt2LayerNormInfo ln_f;
  std::vector<T3Gpt2BlockInfo> h;
};

struct T3Gpt2ModelWeights {
  std::vector<float> wpe_weight;
  std::vector<T3Gpt2BlockWeights> h;
  std::vector<float> ln_f_weight;
  std::vector<float> ln_f_bias;
};

struct T3Gpt2ModelCache {
  std::vector<T3Gpt2KvCache> h;
};

struct T3Gpt2ModelForwardResult {
  T3Tensor3D last_hidden_state;
  std::vector<T3Tensor3D> hidden_states;
};

struct T3Gpt2ModelCachedForwardResult {
  T3Tensor3D last_hidden_state;
  std::vector<T3Tensor3D> hidden_states;
  T3Gpt2ModelCache past_key_values;
};

struct T3Gpt2GenerateStepResult {
  std::vector<float> logits;
  T3Tensor3D speech_logits;
  T3Tensor3D last_hidden_state;
  T3Gpt2ModelCache past_key_values;
};

struct T3Gpt2GenerateResult {
  T3AutoregressiveGenerateResult generation;
  T3Gpt2ModelCache past_key_values;
};

struct T3LlamaRuntimeInfo {
  T3InputEmbeddingInfo input_embedding;
  T3CondEncInfo cond_enc;
  T3LlamaModelInfo model;
  T3ForwardPostprocessInfo postprocess;
};

struct T3LlamaRuntimeWeights {
  T3InputEmbeddingWeights input_embedding;
  T3CondEncWeights cond_enc;
  T3LlamaModelWeights model;
  T3ForwardPostprocessWeights postprocess;
};

struct T3Gpt2RuntimeInfo {
  T3InputEmbeddingInfo input_embedding;
  T3CondEncInfo cond_enc;
  T3Gpt2ModelInfo model;
  T3ForwardPostprocessInfo postprocess;
};

struct T3Gpt2RuntimeWeights {
  T3InputEmbeddingWeights input_embedding;
  T3CondEncWeights cond_enc;
  T3Gpt2ModelWeights model;
  T3ForwardPostprocessWeights postprocess;
};

using T3NextLogitsCallback =
    std::function<std::vector<float>(int64_t,
                                     const std::vector<int64_t>&)>;
using T3NextEmbeddingCallback =
    std::function<T3Tensor3D(int64_t,
                             const std::vector<int64_t>&)>;

T3Tensor3D t3_token_embedding_forward(int64_t num_embeddings,
                                      int64_t embedding_dim,
                                      const std::vector<float>& embedding_weight,
                                      const std::vector<int64_t>& token_ids,
                                      int64_t batch);
T3Tensor3D t3_add_learned_position_embeddings(
    const T3Tensor3D& token_embeddings,
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& position_weight);
T3Tensor3D t3_add_fixed_position_embeddings(
    const T3Tensor3D& token_embeddings,
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& position_weight,
    const std::vector<int64_t>& position_indices);
T3InputEmbeddingWeights t3_input_embedding_weights_from_state_dict(
    const T3InputEmbeddingInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");
T3Tensor3D t3_text_tokens_to_embeds(
    const T3InputEmbeddingInfo& info,
    const std::vector<int64_t>& text_tokens,
    int64_t batch,
    const T3InputEmbeddingWeights& weights);
T3Tensor3D t3_speech_tokens_to_embeds(
    const T3InputEmbeddingInfo& info,
    const std::vector<int64_t>& speech_tokens,
    int64_t batch,
    const T3InputEmbeddingWeights& weights,
    const std::vector<int64_t>& position_indices = {});
T3InputEmbedsResult t3_prepare_input_embeds(const T3Tensor3D& cond_emb,
                                            const T3Tensor3D& text_emb,
                                            const T3Tensor3D& speech_emb,
                                            double cfg_weight = 0.0,
                                            bool is_gpt = false);
T3InputEmbedsResult t3_prepare_input_embeds_from_ids(
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& speech_tokens,
    int64_t batch,
    const T3InputEmbeddingInfo& info,
    const T3InputEmbeddingWeights& weights,
    double cfg_weight = 0.0,
    bool is_gpt = false);

const std::unordered_map<std::string, TransformerConfig>& LLAMA_CONFIGS();

struct T3Config {
  int64_t start_text_token = 255;
  int64_t stop_text_token = 0;
  int64_t text_tokens_dict_size = 704;
  int64_t max_text_tokens = 2048;

  int64_t start_speech_token = 6561;
  int64_t stop_speech_token = 6562;
  int64_t speech_tokens_dict_size = 8194;
  int64_t max_speech_tokens = 4096;

  std::string llama_config_name = "Llama_520M";
  std::optional<std::string> input_pos_emb = std::string("learned");
  int64_t speech_cond_prompt_len = 150;

  std::string encoder_type = "voice_encoder";
  int64_t speaker_embed_size = 256;
  bool use_perceiver_resampler = true;
  bool emotion_adv = true;

  explicit T3Config(int64_t text_tokens_dict_size = 704);

  int64_t n_channels() const;
  bool is_multilingual() const;

  static T3Config english_only();
  static T3Config multilingual();
  static T3Config turbo();
};

T3InputEmbeddingInfo t3_input_embedding_info(
    const T3Config& hp = T3Config::english_only());

struct VoiceEncConfig {
  int64_t num_mels = 40;
  int64_t sample_rate = 16000;
  int64_t speaker_embed_size = 256;
  int64_t ve_hidden_size = 256;
  bool flatten_lstm_params = false;
  int64_t n_fft = 400;
  int64_t hop_size = 160;
  int64_t win_size = 400;
  int64_t fmax = 8000;
  int64_t fmin = 0;
  double preemphasis = 0.0;
  double mel_power = 2.0;
  std::string mel_type = "amp";
  bool normalized_mels = false;
  int64_t ve_partial_frames = 160;
  bool ve_final_relu = true;
  double stft_magnitude_min = 1e-4;
};

struct CFMParams {
  double sigma_min = 1e-6;
  std::string solver = "euler";
  std::string t_scheduler = "cosine";
  double training_cfg_rate = 0.2;
  double inference_cfg_rate = 0.7;
  std::string reg_loss_type = "l1";
};

const CFMParams& CFM_PARAMS();

T3LinearLayerInfo t3_linear_layer_info(int64_t in_features,
                                       int64_t out_features,
                                       bool bias = true);
LearnedPositionEmbeddingsInfo learned_position_embeddings_info(
    int64_t seq_len,
    int64_t model_dim,
    double init_std = 0.02);
T3Tensor3D learned_position_embeddings_forward(
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& embedding_weight,
    int64_t sequence_length);
T3Tensor3D learned_position_embeddings_fixed(
    const LearnedPositionEmbeddingsInfo& info,
    const std::vector<float>& embedding_weight,
    const std::vector<int64_t>& indices,
    int64_t batch = 1);
T3RelativePositionBiasInfo t3_relative_position_bias_info(
    double scale,
    bool causal = false,
    int64_t num_buckets = 32,
    int64_t max_distance = 128,
    int64_t heads = 8);
T3AttentionQKVInfo t3_attention_qkv_info(int64_t n_heads,
                                         int64_t head_dim,
                                         double dropout_rate = 0.1,
                                         double scale = 0.0,
                                         bool flash = false);
T3Tensor3D t3_attention_qkv_forward(const T3AttentionQKVInfo& info,
                                    const std::vector<float>& q,
                                    const std::vector<float>& k,
                                    const std::vector<float>& v,
                                    int64_t batch,
                                    int64_t query_length,
                                    int64_t key_length,
                                    const std::vector<uint8_t>& mask = {});
T3AttentionBlockInfo t3_attention_block_info(
    int64_t channels,
    int64_t num_heads = 1,
    int64_t num_head_channels = -1,
    bool relative_pos_embeddings = false,
    bool flash_attention = true,
    double dropout_rate = 0.2,
    double scale = 0.0);
T3Tensor3D t3_attention_block_forward(const T3AttentionBlockInfo& info,
                                      const std::vector<float>& x1,
                                      const std::vector<float>& x2,
                                      int64_t batch,
                                      int64_t query_length,
                                      int64_t key_length,
                                      const T3AttentionBlockWeights& weights,
                                      const std::vector<uint8_t>& mask = {});
T3AttentionBlockWeights t3_attention_block_weights_from_state_dict(
    const T3AttentionBlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");
T3PerceiverInfo t3_perceiver_info(int64_t pre_attention_query_token = 32,
                                  int64_t pre_attention_query_size = 1024,
                                  int64_t embedding_dim = 1024,
                                  int64_t num_attn_heads = 4);
T3Tensor3D t3_perceiver_forward(const T3PerceiverInfo& info,
                                const std::vector<float>& h,
                                int64_t batch,
                                int64_t input_length,
                                const T3PerceiverWeights& weights,
                                const std::vector<uint8_t>& cross_mask = {},
                                const std::vector<uint8_t>& self_mask = {});
T3PerceiverWeights t3_perceiver_weights_from_state_dict(
    const T3PerceiverInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");
T3CondEncInfo t3_cond_enc_info(const T3Config& hp = T3Config::english_only());
T3CondEncForwardResult t3_cond_enc_forward(
    const T3CondEncInfo& info,
    const std::vector<float>& speaker_emb,
    int64_t batch,
    const std::vector<float>& speaker_weight,
    const std::vector<float>& speaker_bias,
    const std::vector<float>& cond_prompt_speech_emb = {},
    int64_t prompt_token_count = 0,
    const std::vector<float>& emotion_adv = {},
    const std::vector<float>& emotion_adv_weight = {},
    const T3PerceiverWeights* perceiver_weights = nullptr);
T3CondEncWeights t3_cond_enc_weights_from_state_dict(
    const T3CondEncInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "cond_enc");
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
    const std::vector<float>& emotion_adv = {},
    const std::vector<float>& emotion_adv_weight = {},
    const T3PerceiverWeights* perceiver_weights = nullptr);
T3ForwardPostprocessInfo t3_forward_postprocess_info(
    const T3Config& hp = T3Config::english_only(),
    bool is_gpt = false);
T3ForwardPostprocessResult t3_forward_postprocess(
    const T3ForwardPostprocessInfo& info,
    const T3Tensor3D& hidden_states,
    int64_t cond_length,
    int64_t text_length,
    int64_t speech_length,
    const std::vector<int64_t>& text_token_lens,
    const std::vector<int64_t>& speech_token_lens,
    const T3ForwardPostprocessWeights& weights);
T3ForwardPostprocessWeights t3_forward_postprocess_weights_from_state_dict(
    const T3ForwardPostprocessInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");
T3LlamaRmsNormInfo t3_llama_rms_norm_info(int64_t hidden_size,
                                          double eps = 1e-5);
T3Tensor3D t3_llama_rms_norm_forward(
    const T3LlamaRmsNormInfo& info,
    const T3Tensor3D& hidden_states,
    const std::vector<float>& weight);
T3LlamaAttentionInfo t3_llama_attention_info(
    int64_t hidden_size,
    int64_t num_attention_heads,
    int64_t num_key_value_heads,
    int64_t head_dim,
    bool attention_bias = false,
    double rope_theta = 500000.0);
T3Tensor3D t3_llama_attention_forward(
    const T3LlamaAttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaAttentionWeights& weights,
    const std::vector<uint8_t>& attention_mask = {});
T3LlamaAttentionForwardResult t3_llama_attention_forward_cached(
    const T3LlamaAttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaAttentionWeights& weights,
    const T3LlamaKvCache* past_key_value = nullptr,
    const std::vector<uint8_t>& attention_mask = {},
    int64_t position_offset = -1);
T3LlamaMlpInfo t3_llama_mlp_info(int64_t hidden_size,
                                 int64_t intermediate_size,
                                 bool mlp_bias = false,
                                 const std::string& hidden_act = "silu");
T3Tensor3D t3_llama_mlp_forward(const T3LlamaMlpInfo& info,
                                const T3Tensor3D& hidden_states,
                                const T3LlamaMlpWeights& weights);
T3LlamaDecoderLayerInfo t3_llama_decoder_layer_info(
    const TransformerConfig& config);
T3LlamaDecoderLayerInfo t3_llama_decoder_layer_info(
    const T3Config& hp = T3Config::english_only());
T3Tensor3D t3_llama_decoder_layer_forward(
    const T3LlamaDecoderLayerInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaDecoderLayerWeights& weights,
    const std::vector<uint8_t>& attention_mask = {});
T3LlamaDecoderLayerForwardResult t3_llama_decoder_layer_forward_cached(
    const T3LlamaDecoderLayerInfo& info,
    const T3Tensor3D& hidden_states,
    const T3LlamaDecoderLayerWeights& weights,
    const T3LlamaKvCache* past_key_value = nullptr,
    const std::vector<uint8_t>& attention_mask = {},
    int64_t position_offset = -1);
T3LlamaDecoderLayerWeights t3_llama_decoder_layer_weights_from_state_dict(
    const T3LlamaDecoderLayerInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");
T3LlamaModelInfo t3_llama_model_info(const TransformerConfig& config);
T3LlamaModelInfo t3_llama_model_info(const T3Config& hp = T3Config::english_only());
T3LlamaModelForwardResult t3_llama_model_forward(
    const T3LlamaModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3LlamaModelWeights& weights,
    const std::vector<uint8_t>& attention_mask = {},
    bool output_hidden_states = true);
T3LlamaModelCachedForwardResult t3_llama_model_forward_cached(
    const T3LlamaModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3LlamaModelWeights& weights,
    const T3LlamaModelCache* past_key_values = nullptr,
    const std::vector<uint8_t>& attention_mask = {},
    bool output_hidden_states = true,
    int64_t position_offset = -1);
T3LlamaGenerateStepResult t3_llama_generate_step(
    const T3LlamaModelInfo& model_info,
    const T3Tensor3D& inputs_embeds,
    const T3LlamaModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const T3LlamaModelCache* past_key_values = nullptr,
    const std::vector<uint8_t>& attention_mask = {},
    double cfg_weight = 0.0,
    int64_t position_offset = -1);
T3LlamaGenerateResult t3_llama_generate_from_embeds(
    const T3LlamaModelInfo& model_info,
    const T3Tensor3D& prompt_embeds,
    const T3LlamaModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const std::vector<int64_t>& prompt_ids,
    const GenerationOptions& options,
    const T3NextEmbeddingCallback& next_embedding,
    const T3Config& hp = T3Config::english_only(),
    const std::vector<uint8_t>& attention_mask = {});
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
    const T3Config& hp = T3Config::english_only(),
    const std::vector<uint8_t>& attention_mask = {});
T3LlamaModelWeights t3_llama_model_weights_from_state_dict(
    const T3LlamaModelInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "model");
T3LlamaRuntimeInfo t3_llama_runtime_info(
    const T3Config& hp = T3Config::english_only());
T3LlamaRuntimeWeights t3_llama_runtime_weights_from_state_dict(
    const T3LlamaRuntimeInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& input_embedding_prefix = "",
    const std::string& cond_enc_prefix = "cond_enc",
    const std::string& model_prefix = "model",
    const std::string& postprocess_prefix = "");
T3LlamaRuntimeWeights t3_llama_runtime_weights_from_checkpoint(
    const T3LlamaRuntimeInfo& info,
    const std::string& path,
    const std::string& input_embedding_prefix = "",
    const std::string& cond_enc_prefix = "cond_enc",
    const std::string& model_prefix = "model",
    const std::string& postprocess_prefix = "");
T3LlamaGenerateResult t3_llama_generate_from_ids(
    const T3LlamaRuntimeInfo& info,
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3LlamaRuntimeWeights& weights,
    const GenerationOptions& options,
    const T3Config& hp = T3Config::english_only(),
    const std::vector<uint8_t>& attention_mask = {});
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
    const T3Config& hp = T3Config::english_only(),
    const std::vector<float>& emotion_adv = {},
    const std::vector<uint8_t>& attention_mask = {});
T3Gpt2LayerNormInfo t3_gpt2_layer_norm_info(int64_t hidden_size,
                                            double eps = 1e-5);
T3Tensor3D t3_gpt2_layer_norm_forward(
    const T3Gpt2LayerNormInfo& info,
    const T3Tensor3D& hidden_states,
    const std::vector<float>& weight,
    const std::vector<float>& bias);
T3Gpt2Conv1DInfo t3_gpt2_conv1d_info(int64_t in_features,
                                      int64_t out_features,
                                      bool bias = true);
T3Tensor3D t3_gpt2_conv1d_forward(const T3Gpt2Conv1DInfo& info,
                                  const T3Tensor3D& hidden_states,
                                  const T3Gpt2Conv1DWeights& weights);
T3Gpt2AttentionInfo t3_gpt2_attention_info(int64_t hidden_size,
                                           int64_t num_heads);
T3Tensor3D t3_gpt2_attention_forward(
    const T3Gpt2AttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2AttentionWeights& weights,
    const std::vector<uint8_t>& attention_mask = {});
T3Gpt2AttentionForwardResult t3_gpt2_attention_forward_cached(
    const T3Gpt2AttentionInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2AttentionWeights& weights,
    const T3Gpt2KvCache* past_key_value = nullptr,
    const std::vector<uint8_t>& attention_mask = {});
T3Gpt2MlpInfo t3_gpt2_mlp_info(int64_t hidden_size,
                               int64_t intermediate_size = 0,
                               const std::string& activation_function = "gelu_new");
T3Tensor3D t3_gpt2_mlp_forward(const T3Gpt2MlpInfo& info,
                               const T3Tensor3D& hidden_states,
                               const T3Gpt2MlpWeights& weights);
T3Gpt2BlockInfo t3_gpt2_block_info(const TransformerConfig& config);
T3Gpt2BlockInfo t3_gpt2_block_info(const T3Config& hp = T3Config::turbo());
T3Tensor3D t3_gpt2_block_forward(
    const T3Gpt2BlockInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2BlockWeights& weights,
    const std::vector<uint8_t>& attention_mask = {});
T3Gpt2BlockForwardResult t3_gpt2_block_forward_cached(
    const T3Gpt2BlockInfo& info,
    const T3Tensor3D& hidden_states,
    const T3Gpt2BlockWeights& weights,
    const T3Gpt2KvCache* past_key_value = nullptr,
    const std::vector<uint8_t>& attention_mask = {});
T3Gpt2BlockWeights t3_gpt2_block_weights_from_state_dict(
    const T3Gpt2BlockInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "");
T3Gpt2ModelInfo t3_gpt2_model_info(const TransformerConfig& config);
T3Gpt2ModelInfo t3_gpt2_model_info(const T3Config& hp = T3Config::turbo());
T3Gpt2ModelForwardResult t3_gpt2_model_forward(
    const T3Gpt2ModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3Gpt2ModelWeights& weights,
    const std::vector<uint8_t>& attention_mask = {},
    bool output_hidden_states = true,
    int64_t position_offset = 0);
T3Gpt2ModelCachedForwardResult t3_gpt2_model_forward_cached(
    const T3Gpt2ModelInfo& info,
    const T3Tensor3D& inputs_embeds,
    const T3Gpt2ModelWeights& weights,
    const T3Gpt2ModelCache* past_key_values = nullptr,
    const std::vector<uint8_t>& attention_mask = {},
    bool output_hidden_states = true,
    int64_t position_offset = -1);
T3Gpt2GenerateStepResult t3_gpt2_generate_step(
    const T3Gpt2ModelInfo& model_info,
    const T3Tensor3D& inputs_embeds,
    const T3Gpt2ModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const T3Gpt2ModelCache* past_key_values = nullptr,
    const std::vector<uint8_t>& attention_mask = {},
    double cfg_weight = 0.0,
    int64_t position_offset = -1);
T3Gpt2GenerateResult t3_gpt2_generate_from_embeds(
    const T3Gpt2ModelInfo& model_info,
    const T3Tensor3D& prompt_embeds,
    const T3Gpt2ModelWeights& model_weights,
    const T3ForwardPostprocessInfo& postprocess_info,
    const T3ForwardPostprocessWeights& postprocess_weights,
    const std::vector<int64_t>& prompt_ids,
    const GenerationOptions& options,
    const T3NextEmbeddingCallback& next_embedding,
    const T3Config& hp = T3Config::turbo(),
    const std::vector<uint8_t>& attention_mask = {});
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
    const T3Config& hp = T3Config::turbo(),
    const std::vector<uint8_t>& attention_mask = {});
T3Gpt2ModelWeights t3_gpt2_model_weights_from_state_dict(
    const T3Gpt2ModelInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& prefix = "transformer");
T3Gpt2RuntimeInfo t3_gpt2_runtime_info(
    const T3Config& hp = T3Config::turbo());
T3Gpt2RuntimeWeights t3_gpt2_runtime_weights_from_state_dict(
    const T3Gpt2RuntimeInfo& info,
    const std::vector<NamedFloatTensor>& tensors,
    const std::string& input_embedding_prefix = "",
    const std::string& cond_enc_prefix = "cond_enc",
    const std::string& model_prefix = "transformer",
    const std::string& postprocess_prefix = "");
T3Gpt2RuntimeWeights t3_gpt2_runtime_weights_from_checkpoint(
    const T3Gpt2RuntimeInfo& info,
    const std::string& path,
    const std::string& input_embedding_prefix = "",
    const std::string& cond_enc_prefix = "cond_enc",
    const std::string& model_prefix = "transformer",
    const std::string& postprocess_prefix = "");
T3Gpt2GenerateResult t3_gpt2_generate_from_ids(
    const T3Gpt2RuntimeInfo& info,
    const T3Tensor3D& cond_emb,
    const std::vector<int64_t>& text_tokens,
    const std::vector<int64_t>& initial_speech_tokens,
    int64_t batch,
    const T3Gpt2RuntimeWeights& weights,
    const GenerationOptions& options,
    const T3Config& hp = T3Config::turbo(),
    const std::vector<uint8_t>& attention_mask = {});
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
    const T3Config& hp = T3Config::turbo(),
    const std::vector<float>& emotion_adv = {},
    const std::vector<uint8_t>& attention_mask = {});
std::vector<float> t3_last_logits_row(const T3Tensor3D& logits,
                                      double cfg_weight = 0.0);
T3AutoregressiveGenerateResult t3_autoregressive_generate(
    const std::vector<int64_t>& prompt_ids,
    const std::vector<float>& initial_logits,
    const GenerationOptions& options,
    const T3NextLogitsCallback& next_logits,
    const T3Config& hp = T3Config::english_only());

void ensure_BOT_EOT(const std::vector<int64_t>& text_tokens,
                    int64_t batch_size,
                    const T3Config& hp = T3Config::english_only());
std::vector<int64_t> learned_position_indices(int64_t sequence_length);
std::vector<int64_t> fixed_position_indices(int64_t index);
std::vector<int64_t> fixed_position_indices(const std::vector<int64_t>& indices);
std::vector<int64_t> t3_prompt_position_ids(
    const std::vector<int64_t>& ids,
    const T3Config& hp = T3Config::english_only());
SamplerStyle t3_sampler_style(const T3Config& hp);
int64_t t3_next_speech_position_id(
    const std::vector<int64_t>& all_ids,
    const T3Config& hp = T3Config::english_only());
int64_t relative_position_bucket(int64_t relative_position,
                                 bool causal = true,
                                 int64_t num_buckets = 32,
                                 int64_t max_distance = 128);
std::vector<int64_t> relative_position_bucket_matrix(int64_t query_length,
                                                     int64_t key_length,
                                                     bool causal = true,
                                                     int64_t num_buckets = 32,
                                                     int64_t max_distance = 128);

}  // namespace chatterbox
