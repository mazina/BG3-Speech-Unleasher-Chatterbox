#include "chatterbox/backend.hpp"

#ifdef CHATTERBOXCPP_WITH_ONNXRUNTIME

#include <windows.h>
#include <onnxruntime_cxx_api.h>
#include "cancel.h"
#include "s3_stream.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <numeric>
#include <string>
#include <utility>

#include "chatterbox/model_config.hpp"
#include "chatterbox/sampler.hpp"

namespace chatterbox {
namespace {

struct FloatTensor {
  std::vector<float> data;
  std::vector<int64_t> shape;
};

struct IntTensor {
  std::vector<int64_t> data;
  std::vector<int64_t> shape;
};

bool starts_with(const std::string& text, const std::string& prefix) {
  return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

std::vector<std::string> input_names(Ort::Session& session,
                                     Ort::AllocatorWithDefaultOptions& allocator) {
  std::vector<std::string> names;
  const size_t count = session.GetInputCount();
  names.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    auto name = session.GetInputNameAllocated(i, allocator);
    names.emplace_back(name.get());
  }
  return names;
}

std::vector<std::string> output_names(Ort::Session& session,
                                      Ort::AllocatorWithDefaultOptions& allocator) {
  std::vector<std::string> names;
  const size_t count = session.GetOutputCount();
  names.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    auto name = session.GetOutputNameAllocated(i, allocator);
    names.emplace_back(name.get());
  }
  return names;
}

std::vector<const char*> c_names(const std::vector<std::string>& names) {
  std::vector<const char*> out;
  out.reserve(names.size());
  for (const std::string& name : names) {
    out.push_back(name.c_str());
  }
  return out;
}

FloatTensor copy_float_tensor(Ort::Value& value) {
  auto info = value.GetTensorTypeAndShapeInfo();
  FloatTensor tensor;
  tensor.shape = info.GetShape();
  const size_t count = info.GetElementCount();
  const float* data = value.GetTensorData<float>();
  tensor.data.assign(data, data + count);
  return tensor;
}

IntTensor copy_int_tensor(Ort::Value& value) {
  auto info = value.GetTensorTypeAndShapeInfo();
  IntTensor tensor;
  tensor.shape = info.GetShape();
  const size_t count = info.GetElementCount();
  const int64_t* data = value.GetTensorData<int64_t>();
  tensor.data.assign(data, data + count);
  return tensor;
}

FloatTensor concat_sequence(const FloatTensor& a, const FloatTensor& b) {
  if (a.shape.size() != 3 || b.shape.size() != 3 || a.shape[0] != b.shape[0] ||
      a.shape[2] != b.shape[2]) {
    throw Error("cannot concatenate tensors with incompatible [B,T,C] shapes");
  }
  FloatTensor out;
  out.shape = {a.shape[0], a.shape[1] + b.shape[1], a.shape[2]};
  out.data.reserve(a.data.size() + b.data.size());
  const size_t a_batch_size = static_cast<size_t>(a.shape[1] * a.shape[2]);
  const size_t b_batch_size = static_cast<size_t>(b.shape[1] * b.shape[2]);
  for (int64_t batch = 0; batch < a.shape[0]; ++batch) {
    const size_t a_offset = static_cast<size_t>(batch) * a_batch_size;
    const size_t b_offset = static_cast<size_t>(batch) * b_batch_size;
    out.data.insert(out.data.end(),
                    a.data.begin() + static_cast<std::ptrdiff_t>(a_offset),
                    a.data.begin() + static_cast<std::ptrdiff_t>(a_offset + a_batch_size));
    out.data.insert(out.data.end(),
                    b.data.begin() + static_cast<std::ptrdiff_t>(b_offset),
                    b.data.begin() + static_cast<std::ptrdiff_t>(b_offset + b_batch_size));
  }
  return out;
}

FloatTensor repeat_batch(const FloatTensor& tensor, int64_t batch_size) {
  if (tensor.shape.size() != 3 || tensor.shape[0] <= 0 || batch_size <= 0 ||
      (tensor.shape[0] != 1 && tensor.shape[0] != batch_size)) {
    throw Error("cannot repeat tensor with incompatible [B,T,C] shape");
  }
  if (tensor.shape[0] == batch_size) {
    return tensor;
  }
  FloatTensor out;
  out.shape = {batch_size, tensor.shape[1], tensor.shape[2]};
  const size_t per_batch = static_cast<size_t>(tensor.shape[1] * tensor.shape[2]);
  out.data.reserve(per_batch * static_cast<size_t>(batch_size));
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    (void)batch;
    out.data.insert(out.data.end(), tensor.data.begin(), tensor.data.end());
  }
  return out;
}

void zero_batch(FloatTensor& tensor, int64_t batch_index) {
  if (tensor.shape.size() != 3 || batch_index < 0 || batch_index >= tensor.shape[0]) {
    throw Error("cannot zero tensor batch with incompatible [B,T,C] shape");
  }
  const size_t per_batch = static_cast<size_t>(tensor.shape[1] * tensor.shape[2]);
  const size_t offset = static_cast<size_t>(batch_index) * per_batch;
  std::fill(tensor.data.begin() + static_cast<std::ptrdiff_t>(offset),
            tensor.data.begin() + static_cast<std::ptrdiff_t>(offset + per_batch),
            0.0f);
}

int64_t cache_sequence_length(const std::unordered_map<std::string, FloatTensor>& cache) {
  for (const auto& item : cache) {
    if (item.second.shape.size() >= 3) {
      return item.second.shape[2];
    }
  }
  return 0;
}

std::string present_to_past(std::string name) {
  // Handle optimum-style: present.0.key -> past_key_values.0.key
  if (starts_with(name, "present.") || starts_with(name, "present_key_values")) {
    name.replace(0, std::string("present").size(), "past_key_values");
    return name;
  }
  // Handle our export style: present_key_0 -> past_key_0
  if (starts_with(name, "present_key_")) {
    return "past_key_" + name.substr(std::string("present_key_").size());
  }
  if (starts_with(name, "present_value_")) {
    return "past_value_" + name.substr(std::string("present_value_").size());
  }
  return name;
}

bool is_past_cache_input(const std::string& name) {
  return starts_with(name, "past_key_values") ||
         starts_with(name, "past_key_") ||
         starts_with(name, "past_value_");
}

bool is_present_cache_output(const std::string& name) {
  return starts_with(name, "present");
}

#ifdef MAZZLE_CHATTERBOX_CUDA
void append_cuda(Ort::SessionOptions& options) {
  Ort::CUDAProviderOptions cuda;
  cuda.Update({
      {"gpu_mem_limit", "2147483648"},
      {"cudnn_conv_algo_search", "DEFAULT"},
      {"cudnn_conv1d_pad_to_nc1d", "1"},
  });
  options.AppendExecutionProvider_CUDA_V2(*static_cast<OrtCUDAProviderOptionsV2*>(cuda));
}
#endif

class OnnxBackend final : public Backend {
 public:
  explicit OnnxBackend(const BundleManifest& manifest)
      : env_(ORT_LOGGING_LEVEL_ERROR, "chatterboxcpp"),
        memory_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU)),
        variant_(manifest.variant) {
    // Use all available CPU threads for maximum parallelism
    session_options_.SetIntraOpNumThreads(2);  // 0 = use all cores
    session_options_.SetInterOpNumThreads(1);  // 0 = use all cores
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    session_options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    session_options_.EnableMemPattern();
    session_options_.EnableCpuMemArena();

    const auto root = manifest.root;
    embed_ = std::make_unique<Ort::Session>(
        env_, (root / manifest.embed_tokens).c_str(), session_options_);
    speech_ = std::make_unique<Ort::Session>(
        env_, (root / manifest.speech_encoder).c_str(), session_options_);
    auto& decoderOptions=decoderOptions_;
    decoderOptions.SetIntraOpNumThreads(2);
    decoderOptions.DisableMemPattern();
    decoderOptions.SetExecutionMode(ORT_SEQUENTIAL);
    decoderOptions.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
#ifdef MAZZLE_CHATTERBOX_CUDA
    append_cuda(decoderOptions);
#else
    using AppendDml=OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*,int);
    auto append=reinterpret_cast<AppendDml>(GetProcAddress(GetModuleHandleW(L"onnxruntime.dll"),"OrtSessionOptionsAppendExecutionProvider_DML"));
    if(!append)throw Error("Bundled ONNX Runtime lacks DirectML");
    Ort::ThrowOnError(append(decoderOptions,0));
#endif
    Ort::SessionOptions languageOptions;
    languageOptions.SetIntraOpNumThreads(2);
    languageOptions.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
#ifdef MAZZLE_CHATTERBOX_CUDA
    languageOptions.AddConfigEntry("session.record_ep_graph_assignment_info", "1");
    append_cuda(languageOptions);
#endif
    lm_ = std::make_unique<Ort::Session>(
        env_, (root / manifest.language_model).c_str(), languageOptions);
#ifdef MAZZLE_CHATTERBOX_CUDA
    size_t cudaMatMuls = 0;
    size_t otherMatMuls = 0;
    for (const auto& graph : lm_->GetEpGraphAssignmentInfo()) {
      const bool onCuda = graph.GetEpName() == "CUDAExecutionProvider";
      for (const auto& node : graph.GetNodes()) {
        const auto op = node.GetOperatorType();
        if (op == "MatMul" || op == "MatMulNBits" || op == "FusedMatMul") {
          ++(onCuda ? cudaMatMuls : otherMatMuls);
        }
      }
    }
    if (cudaMatMuls == 0 || otherMatMuls != 0) {
      throw Error("Language model matrix multiplication assignment: CUDA=" +
                  std::to_string(cudaMatMuls) + ", other=" + std::to_string(otherMatMuls));
    }
#endif
    streamRoot_ = root / "onnx";
    decoderPath_ = root / manifest.conditional_decoder;

    embed_inputs_ = input_names(*embed_, allocator_);
    embed_outputs_ = output_names(*embed_, allocator_);
    speech_outputs_ = output_names(*speech_, allocator_);
    lm_inputs_ = input_names(*lm_, allocator_);
    lm_outputs_ = output_names(*lm_, allocator_);
    supports_cfg_ = std::find(embed_inputs_.begin(), embed_inputs_.end(), "position_ids") !=
                    embed_inputs_.end();

    // Detect if LM KV-cache uses FP16 (q4f16 model variant)
    for (size_t i = 0; i < lm_->GetInputCount(); ++i) {
      auto type_info = lm_->GetInputTypeInfo(i);
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      auto name_alloc = lm_->GetInputNameAllocated(i, allocator_);
      std::string iname(name_alloc.get());
      if (is_past_cache_input(iname) &&
          tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        lm_cache_fp16_ = true;
        break;
      }
    }
  }

  void warmup_inference(const SpeakerEmbedding& speaker,
                        const std::function<void(const std::string&)>& progress, bool stream) override {
#ifdef MAZZLE_CHATTERBOX_CUDA
    // Exercise real inference kernels without sampling or playing synthetic audio.
    // A single short utterance misses kernel changes at longer attention lengths.
    if (stream ? streamWarm_ : decoderWarm_) return;
    if(stream){decoder_.reset();decoderWarm_=false;}
    else {streamAllocator_.reset();streamFlow_.reset();streamFinal_.reset();streamWarm_=false;}
    auto token = run_embed({kStartSpeechToken}, {0}, 0.0f);
    std::unordered_map<std::string, FloatTensor> cache;
    auto prefill = [&](int64_t length) {
      CheckSynthesisCancelled();
      progress("language prefill " + std::to_string(length));
      gpu_cache_.clear();
      cache.clear();
      FloatTensor prompt;
      prompt.shape = {1, length, token.shape.at(2)};
      prompt.data.reserve(static_cast<size_t>(length) * token.data.size());
      for (int64_t i = 0; i < length; ++i)
        prompt.data.insert(prompt.data.end(), token.data.begin(), token.data.end());
      run_lm(prompt, length, cache);
    };
    try {
      if(!languageWarm_) {
      for (int64_t length : {128, 256, 512}) prefill(length);
      prefill(32);
      for (int64_t length = 33; length <= 1025; ++length) {
        CheckSynthesisCancelled();
        if (length == 33 || length % 128 == 0 || length == 1025)
          progress("language decode " + std::to_string(length) + "/1025");
        run_lm(token, length, cache);
      }
      gpu_cache_.clear();
      cache.clear();
      languageWarm_=true;
      }
      if(stream) {
        progress("streaming decoder load");load_streaming();
        for(size_t length : {28,53,128,256,400}) {
          CheckSynthesisCancelled();progress("streaming decode " + std::to_string(length));
          std::vector<int64_t> tokens(length,kSilenceToken);
          auto state=stream_state(speaker);
          if(length>28){
            state.offset=length-28;
            std::vector<float> mel(80*8),source(3840);
            state.mel=stream_upload<float>(mel,{1,80,8});state.source=stream_upload<float>(source,{1,1,3840});
          }
          stream_chunk(tokens,false,state);
          tokens.insert(tokens.end(),{kSilenceToken,kSilenceToken,kSilenceToken});
          stream_chunk(tokens,true,state);
        }
        streamWarm_=true;
      } else {
      progress("waveform decoder load");load_decoder();
      const auto reference = speaker_int(speaker, "audio_tokens");
      for (size_t length : {8, 32, 64, 128, 256, 400, 1000}) {
        CheckSynthesisCancelled();
        progress("waveform decode " + std::to_string(length));
        auto tokens = reference;
        tokens.insert(tokens.end(), length + 3, kSilenceToken);
        const auto audio = run_decoder(tokens, speaker);
        if (audio.samples.empty()) throw Error("Warmup decoder returned no audio");
      }
      decoderWarm_=true;
      }
    } catch (...) {
      gpu_cache_.clear();
      throw;
    }
#endif
  }

  SpeakerEmbedding encode_speaker(const Audio& reference_audio) override {
    std::vector<int64_t> shape = {1, static_cast<int64_t>(reference_audio.samples.size())};
    auto audio = Ort::Value::CreateTensor<float>(
        memory_, const_cast<float*>(reference_audio.samples.data()),
        reference_audio.samples.size(), shape.data(), shape.size());
    std::vector<const char*> in_names = {"audio_values"};
    std::vector<Ort::Value> inputs;
    inputs.push_back(std::move(audio));
    std::vector<const char*> out_names = c_names(speech_outputs_);
    CheckSynthesisCancelled();
    std::vector<Ort::Value> outputs =
        speech_->Run(Ort::RunOptions{nullptr}, in_names.data(), inputs.data(), inputs.size(),
                     out_names.data(), out_names.size());

    SpeakerEmbedding speaker;
    for (size_t i = 0; i < speech_outputs_.size(); ++i) {
      const std::string& name = speech_outputs_[i];
      if (name == "audio_tokens") {
        IntTensor tensor = copy_int_tensor(outputs[i]);
        speaker.ints[name] = std::move(tensor.data);
        speaker.shapes[name] = std::move(tensor.shape);
      } else {
        FloatTensor tensor = copy_float_tensor(outputs[i]);
        speaker.floats[name] = std::move(tensor.data);
        speaker.shapes[name] = std::move(tensor.shape);
      }
    }
    return speaker;
  }

  GenerationTrace generate_with_trace(const EncodedText& text,
                                      const SpeakerEmbedding& speaker,
                                      const GenerationOptions& options) override {
    // Clear GPU KV-cache from any previous generation
    gpu_cache_.clear();

    const bool use_cfg = options.cfg_weight != 0.0f;
    if (use_cfg && !supports_cfg_) {
      throw Error("cfg_weight is not supported by this bundle variant; use 0.0");
    }
    FloatTensor text_embeds = run_embed(text.input_ids, t3_prompt_position_ids(text.input_ids),
                                       options.exaggeration);
    FloatTensor audio_features = speaker_float(speaker, "audio_features");
    if (use_cfg) {
      audio_features = repeat_batch(audio_features, 2);
      text_embeds = repeat_batch(text_embeds, 2);
      zero_batch(text_embeds, 1);
    }
    FloatTensor inputs_embeds = concat_sequence(audio_features, text_embeds);

    std::unordered_map<std::string, FloatTensor> cache;
    FloatTensor logits = run_lm(inputs_embeds, inputs_embeds.shape[1], cache);

    // Turbo mirrors T3.inference_turbo (repetition penalty last); every other
    // variant mirrors T3.inference (repetition penalty first).
    const SamplerStyle sampler_style =
        variant_ == "turbo" ? SamplerStyle::Gpt2 : SamplerStyle::Llama;
    Sampler sampler(options, sampler_style);
    std::vector<int64_t> all_ids = text.input_ids;
    std::vector<int64_t> generated = {kStartSpeechToken};
    const int64_t max_length =
        static_cast<int64_t>(text.input_ids.size()) + options.max_new_tokens;
    bool emitted_stop_token = false;
    std::unique_ptr<StreamState> streaming;
    std::vector<int64_t> streamTokens;
    if(options.stream_audio){
      if(variant_!="turbo")throw Error("Streaming requires the Turbo bundle");
      load_streaming();
      streaming=std::make_unique<StreamState>(stream_state(speaker));
    }

    while (static_cast<int64_t>(all_ids.size()) < max_length) {
      std::vector<float> last_logits = last_logits_row(logits, use_cfg ? options.cfg_weight : 0.0f);
      const int64_t next = sampler.sample(last_logits, generated);
      generated.push_back(next);
      all_ids.push_back(next);
      if (next == kStopSpeechToken) {
        emitted_stop_token = true;
        break;
      }

      if(streaming && next<kSpeechVocabSize){
        streamTokens.push_back(next);
        if(streamTokens.size()>=(streaming->offset+28)){
          auto pcm=stream_chunk(streamTokens,false,*streaming);
          CheckSynthesisCancelled();
          if(!pcm.empty())options.stream_audio(Audio{kSampleRate,std::move(pcm)},false);
        }
      }
      FloatTensor next_embed =
          run_embed({next}, {t3_next_speech_position_id(all_ids)}, options.exaggeration);
      if (use_cfg) {
        next_embed = repeat_batch(next_embed, 2);
      }
      const int64_t attention_length = cache_sequence_length(cache) + 1;
      logits = run_lm(next_embed, attention_length, cache);
    }

    if(!emitted_stop_token)throw Error("Speech exceeded max_tokens before its end token; no audio will be played");
    if (emitted_stop_token && !generated.empty()) {
      generated.pop_back();
    }

    if(streaming){
      streamTokens.insert(streamTokens.end(),{kSilenceToken,kSilenceToken,kSilenceToken});
      auto pcm=stream_chunk(streamTokens,true,*streaming);
      options.stream_audio(Audio{kSampleRate,std::move(pcm)},true);
      return GenerationTrace{Audio{},std::move(generated),std::move(streamTokens)};
    }
    const bool multilingual = variant_ == "multilingual";
    // Upstream mtl_tts.py only slices SOS..EOS via drop_invalid_tokens and does
    // not apply the < SPEECH_VOCAB_SIZE filter; English and Turbo do filter.
    std::vector<int64_t> decoder_tokens =
        multilingual ? slice_speech_tokens(generated) : drop_invalid_speech_tokens(generated);
    std::vector<int64_t> speech_tokens = speaker_int(speaker, "audio_tokens");
    speech_tokens.insert(speech_tokens.end(), decoder_tokens.begin(), decoder_tokens.end());
    if (variant_ == "turbo") {
      speech_tokens.insert(speech_tokens.end(), {kSilenceToken, kSilenceToken, kSilenceToken});
    }
    Audio audio = run_decoder(speech_tokens, speaker);
    if (multilingual) {
      const size_t generated_frames =
          std::max<size_t>(1, decoder_tokens.empty() ? 0 : decoder_tokens.size() - 1);
      const size_t target_samples = generated_frames * static_cast<size_t>(kSamplesPerS3Token);
      if (audio.samples.size() > target_samples) {
        audio.samples.resize(target_samples);
      }
    }
    return GenerationTrace{std::move(audio), std::move(generated), std::move(speech_tokens)};
  }

  Audio synthesize_tokens(const std::vector<int64_t>& speech_tokens,
                          const SpeakerEmbedding& speaker) override {
    return run_decoder(speech_tokens, speaker);
  }

 private:
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  Ort::AllocatorWithDefaultOptions allocator_;
  Ort::MemoryInfo memory_;
  std::unique_ptr<Ort::Session> embed_;
  std::unique_ptr<Ort::Session> speech_;
  std::unique_ptr<Ort::Session> lm_;
  std::unique_ptr<Ort::Session> decoder_;
  std::vector<std::string> embed_inputs_;
  std::vector<std::string> embed_outputs_;
  std::vector<std::string> speech_outputs_;
  std::vector<std::string> lm_inputs_;
  std::vector<std::string> lm_outputs_;
  std::vector<std::string> decoder_outputs_;
  std::string variant_;
  bool supports_cfg_ = false;
  // GPU KV-cache: keeps Ort::Value tensors on GPU between autoregressive steps
  mutable std::unordered_map<std::string, Ort::Value> gpu_cache_;
  bool lm_cache_fp16_ = false;
  // Sessions must be destroyed before the earlier-declared ONNX environment.
  #include "onnx_streaming.inl"

  FloatTensor speaker_float(const SpeakerEmbedding& speaker, const std::string& name) const {
    auto data = speaker.floats.find(name);
    auto shape = speaker.shapes.find(name);
    if (data == speaker.floats.end() || shape == speaker.shapes.end()) {
      throw Error("speaker embedding is missing " + name);
    }
    return {data->second, shape->second};
  }

  std::vector<int64_t> speaker_int(const SpeakerEmbedding& speaker,
                                   const std::string& name) const {
    auto data = speaker.ints.find(name);
    if (data == speaker.ints.end()) {
      throw Error("speaker embedding is missing " + name);
    }
    return data->second;
  }

  FloatTensor run_embed(const std::vector<int64_t>& ids,
                        const std::vector<int64_t>& position_ids,
                        float exaggeration) {
    std::vector<int64_t> shape = {1, static_cast<int64_t>(ids.size())};
    std::vector<float> exag = {exaggeration};
    std::vector<int64_t> exag_shape = {1};

    std::vector<Ort::Value> inputs;
    std::vector<const char*> in_names;
    inputs.reserve(embed_inputs_.size());
    in_names.reserve(embed_inputs_.size());
    for (const std::string& name : embed_inputs_) {
      in_names.push_back(name.c_str());
      if (name == "input_ids") {
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            memory_, const_cast<int64_t*>(ids.data()), ids.size(), shape.data(), shape.size()));
      } else if (name == "position_ids") {
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(
            memory_, const_cast<int64_t*>(position_ids.data()), position_ids.size(),
            shape.data(), shape.size()));
      } else if (name == "exaggeration") {
        inputs.push_back(Ort::Value::CreateTensor<float>(
            memory_, exag.data(), exag.size(), exag_shape.data(), exag_shape.size()));
      } else {
        throw Error("unhandled embed_tokens input: " + name);
      }
    }
    std::vector<const char*> out_names = c_names(embed_outputs_);
    CheckSynthesisCancelled();
    std::vector<Ort::Value> outputs =
        embed_->Run(Ort::RunOptions{nullptr}, in_names.data(), inputs.data(), inputs.size(),
                    out_names.data(), out_names.size());
    return copy_float_tensor(outputs[0]);
  }

  FloatTensor run_lm(FloatTensor& inputs_embeds,
                     int64_t attention_length,
                     std::unordered_map<std::string, FloatTensor>& cache) {
    const int64_t batch_size = inputs_embeds.shape.at(0);
    std::vector<int64_t> attention_mask(static_cast<size_t>(batch_size * attention_length), 1);
    std::vector<int64_t> attention_shape = {batch_size, attention_length};
    const int64_t sequence_length = inputs_embeds.shape.at(1);
    std::vector<int64_t> lm_position_ids(static_cast<size_t>(batch_size * sequence_length));
    const int64_t first_position = attention_length - sequence_length;
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      for (int64_t i = 0; i < sequence_length; ++i) {
        lm_position_ids[static_cast<size_t>(batch * sequence_length + i)] = first_position + i;
      }
    }
    std::vector<int64_t> lm_position_shape = {batch_size, sequence_length};

    std::vector<Ort::Value> values;
    std::vector<const char*> names;
    float zero_length_dummy = 0.0f;
    values.reserve(lm_inputs_.size());
    names.reserve(lm_inputs_.size());

    for (const std::string& name : lm_inputs_) {
      names.push_back(name.c_str());
      if (name == "inputs_embeds") {
        values.push_back(Ort::Value::CreateTensor<float>(
            memory_, inputs_embeds.data.data(), inputs_embeds.data.size(),
            inputs_embeds.shape.data(), inputs_embeds.shape.size()));
      } else if (name == "attention_mask") {
        values.push_back(Ort::Value::CreateTensor<int64_t>(
            memory_, attention_mask.data(), attention_mask.size(), attention_shape.data(),
            attention_shape.size()));
      } else if (name == "position_ids") {
        values.push_back(Ort::Value::CreateTensor<int64_t>(
            memory_, lm_position_ids.data(), lm_position_ids.size(), lm_position_shape.data(),
            lm_position_shape.size()));
      } else if (is_past_cache_input(name)) {
        auto it = gpu_cache_.find(name);
        if (it != gpu_cache_.end()) {
          // Pass the GPU tensor directly from previous Run() output - zero copy!
          values.push_back(std::move(it->second));
        } else {
          // First call: empty cache - detect if model expects FP16
          std::vector<int64_t> empty_shape = {batch_size, 16, 0, 64};
          if (lm_cache_fp16_) {
            values.push_back(Ort::Value::CreateTensor(
                memory_, static_cast<void*>(&zero_length_dummy), 0,
                empty_shape.data(), empty_shape.size(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16));
          } else {
            values.push_back(Ort::Value::CreateTensor<float>(
                memory_, &zero_length_dummy, 0, empty_shape.data(), empty_shape.size()));
          }
        }
      } else {
        throw Error("unhandled language_model input: " + name);
      }
    }

    CheckSynthesisCancelled();
#ifdef MAZZLE_CHATTERBOX_CUDA
    // Keep past/present attention tensors on device across token steps.
    // The sampler only needs the logits on the host.
    Ort::MemoryInfo device("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    Ort::IoBinding binding(*lm_);
    for (size_t i = 0; i < names.size(); ++i) {
      binding.BindInput(names[i], values[i]);
    }
    for (const auto& name : lm_outputs_) {
      binding.BindOutput(name.c_str(), is_present_cache_output(name) ? device : memory_);
    }
    binding.SynchronizeInputs();
    lm_->Run(Ort::RunOptions{nullptr}, binding);
    binding.SynchronizeOutputs();
    auto outputs = binding.GetOutputValues();
#else
    std::vector<const char*> out_names = c_names(lm_outputs_);
    auto outputs = lm_->Run(Ort::RunOptions{nullptr}, names.data(), values.data(), values.size(),
                            out_names.data(), out_names.size());
#endif

    FloatTensor logits;
    gpu_cache_.clear();
    for (size_t i = 0; i < lm_outputs_.size(); ++i) {
      if (lm_outputs_[i] == "logits") {
        logits = copy_float_tensor(outputs[i]);
      } else if (is_present_cache_output(lm_outputs_[i])) {
        // Keep the Ort::Value on GPU - pass it directly as input next time
        std::string past_name = present_to_past(lm_outputs_[i]);
        gpu_cache_.emplace(std::move(past_name), std::move(outputs[i]));
      }
    }
    // Update cache shape info for sequence length tracking
    cache.clear();
    for (const auto& [name, val] : gpu_cache_) {
      auto info = val.GetTensorTypeAndShapeInfo();
      auto shape = info.GetShape();
      cache[name] = FloatTensor{{}, shape};
    }
    return logits;
  }

  static std::vector<float> last_logits_row(const FloatTensor& logits, float cfg_weight) {
    if (logits.shape.size() != 3) {
      throw Error("language_model logits are not [B,T,V]");
    }
    const int64_t batch = logits.shape[0];
    const int64_t seq = logits.shape[1];
    const int64_t vocab = logits.shape[2];
    const size_t cond_offset = static_cast<size_t>((seq - 1) * vocab);
    if (cfg_weight == 0.0f) {
      return std::vector<float>(
          logits.data.begin() + static_cast<std::ptrdiff_t>(cond_offset),
          logits.data.begin() + static_cast<std::ptrdiff_t>(cond_offset + vocab));
    }
    if (batch < 2) {
      throw Error("CFG generation expected batch-2 language model logits");
    }
    const size_t uncond_offset = static_cast<size_t>((seq - 1 + seq) * vocab);
    std::vector<float> out(static_cast<size_t>(vocab));
    for (int64_t i = 0; i < vocab; ++i) {
      const size_t index = static_cast<size_t>(i);
      const float cond = logits.data[cond_offset + index];
      const float uncond = logits.data[uncond_offset + index];
      out[index] = cond + cfg_weight * (cond - uncond);
    }
    return out;
  }

  Audio run_decoder(const std::vector<int64_t>& speech_tokens,
                    const SpeakerEmbedding& speaker) {
    load_decoder();
    FloatTensor speaker_embeddings = speaker_float(speaker, "speaker_embeddings");
    FloatTensor speaker_features = speaker_float(speaker, "speaker_features");
    std::vector<int64_t> tokens_shape = {1, static_cast<int64_t>(speech_tokens.size())};

    std::vector<Ort::Value> inputs;
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(
        memory_, const_cast<int64_t*>(speech_tokens.data()), speech_tokens.size(),
        tokens_shape.data(), tokens_shape.size()));
    inputs.push_back(Ort::Value::CreateTensor<float>(
        memory_, speaker_embeddings.data.data(), speaker_embeddings.data.size(),
        speaker_embeddings.shape.data(), speaker_embeddings.shape.size()));
    inputs.push_back(Ort::Value::CreateTensor<float>(
        memory_, speaker_features.data.data(), speaker_features.data.size(),
        speaker_features.shape.data(), speaker_features.shape.size()));

    std::vector<const char*> in_names = {"speech_tokens", "speaker_embeddings", "speaker_features"};
    std::vector<const char*> out_names = c_names(decoder_outputs_);
    CheckSynthesisCancelled();
    std::vector<Ort::Value> outputs =
        decoder_->Run(Ort::RunOptions{nullptr}, in_names.data(), inputs.data(), inputs.size(),
                      out_names.data(), out_names.size());
    FloatTensor waveform = copy_float_tensor(outputs[0]);
    return Audio{kSampleRate, std::move(waveform.data)};
  }
};

}  // namespace

std::unique_ptr<Backend> create_backend(const BundleManifest& manifest) {
  Ort::InitApi();
  if (manifest.backend == "native") {
    return create_native_backend(manifest);
  }
  return std::make_unique<OnnxBackend>(manifest);
}

}  // namespace chatterbox

#endif
