#include "vulkan_tts.h"
#include "voice_cache.h"

#include <windows.h>
#include <delayimp.h>
#include <atomic>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include "cancel.h"
#include "campplus.h"
#include "chatterbox/sampler.hpp"
#include "chatterbox/text.hpp"
#include "chatterbox_t3_internal.h"
#include "ggml-vulkan.h"
#include "gpt2_bpe.h"
#include "gguf.h"
#include "dr_wav.h"
#include "s3tokenizer.h"
#include "tts-cpp/chatterbox/s3gen_pipeline.h"
#include "voice_encoder.h"
#include "voice_features.h"
#include "vulkan_gpu.h"

extern "C" int MazzleVkDeviceInfo(int, uint8_t*, char*) noexcept;
extern "C" int MazzleVkTakeFailure(size_t*, char*) noexcept;
extern "C" int MazzleChatterboxVkIndex() {
    return SpeechGpu::Index(MazzleVkDeviceInfo,MazzleVkTakeFailure);
}

namespace {
// ggml imports Vulkan through this module's delay-import table. Keep the
// selected loader resident for the lifetime of its cached entry points.
std::atomic<HMODULE> speechLoader{nullptr};

HMODULE LoadSpeechVulkan(const std::filesystem::path& assets) {
    static const HMODULE loader = [&] {
        const bool privateLoader = GetModuleHandleW(L"bg3.exe") == GetModuleHandleW(nullptr);
        const auto path = privateLoader
            ? std::filesystem::absolute(assets / L"MazzleChatterboxVulkanLoader.dll")
            : std::filesystem::path(L"vulkan-1.dll");
        const DWORD flags = LOAD_LIBRARY_SEARCH_SYSTEM32 | (privateLoader ? LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR : 0);
        HMODULE module = LoadLibraryExW(path.c_str(), nullptr, flags);
        if (!module) throw std::runtime_error(privateLoader
            ? "Cannot load MazzleChatterboxVulkanLoader.dll from the Chatterbox runtime"
            : "Cannot load the system Vulkan loader");
        speechLoader.store(module);
        return module;
    }();
    return loader;
}

FARPROC WINAPI SelectSpeechVulkan(unsigned event, PDelayLoadInfo info) {
    if (event == dliNotePreLoadLibrary && _stricmp(info->szDll, "vulkan-1.dll") == 0)
        return reinterpret_cast<FARPROC>(speechLoader.load());
    return nullptr;
}
}

extern "C" const PfnDliHook __pfnDliNotifyHook2 = SelectSpeechVulkan;

namespace mazzle {
namespace t3 = tts_cpp::chatterbox::detail;
namespace {

constexpr int Threads = 2;
constexpr int VulkanLayers = 99;
constexpr int SpeechHop = 25;
constexpr int LookaheadTokens = 3;
constexpr size_t Overlap = 3840;

std::string Utf8(const std::filesystem::path& path) {
    auto value = path.u8string();
    return {reinterpret_cast<const char*>(value.data()), value.size()};
}

template<class T> bool Finite(const std::vector<T>& data) {
    return std::all_of(data.begin(), data.end(), [](T value) { return std::isfinite(value); });
}

void CheckModel(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) == 0)
        throw std::runtime_error("Missing " + Utf8(path.filename()));
}

} // namespace

std::string VulkanCapability(const std::filesystem::path& assets) {
    try {
        CheckModel(assets / "model/chatterbox-t3-turbo.gguf");
        CheckModel(assets / "model/chatterbox-s3gen.gguf");
        CheckModel(assets / "model/default_voice.wav");
        HMODULE loader = LoadSpeechVulkan(assets);
        const auto enumerateVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            GetProcAddress(loader, "vkEnumerateInstanceVersion"));
        if (!GetProcAddress(loader, "vkGetInstanceProcAddr") || !enumerateVersion)
            return "Vulkan loader must support Vulkan 1.2";
        uint32_t version = 0;
        if (enumerateVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_2)
            return "Vulkan loader must support Vulkan 1.2";
        if (ggml_backend_vk_get_device_count() < 1) return "No compatible Vulkan GPU is available";
        return {};
    } catch (const std::exception& error) {
        return error.what();
    }
}

struct VulkanTTS::Impl {
    std::string languagePath;
    std::string decoderPath;
    t3::chatterbox_model language{};
    gpt2_bpe tokenizer;
    ggml_gallocr_t allocator = nullptr;
    ggml_tensor* modelPromptTokens = nullptr;
    voice_encoder_weights voiceEncoder;
    s3tokv2_weights speechTokenizer;
    campplus_weights speakerEncoder;
    std::vector<float> promptMelFilters, speakerMelFilters;
    std::vector<int32_t> currentPromptTokens;
    std::vector<float> currentSpeaker;
    ggml_tensor* overridePromptTokens = nullptr;
    bool languageWarmed = false;
    std::filesystem::path cacheDirectory;
    std::string cacheModel;
    bool cacheHit = false;

    explicit Impl(const std::filesystem::path& assets)
        : languagePath(Utf8(assets / "model/chatterbox-t3-turbo.gguf")),
          decoderPath(Utf8(assets / "model/chatterbox-s3gen.gguf")) {}

    ~Impl() {
        s3gen_unload();
        if (allocator) ggml_gallocr_free(allocator);
        if (language.buffer_override) ggml_backend_buffer_free(language.buffer_override);
        if (language.buffer_kv) ggml_backend_buffer_free(language.buffer_kv);
        if (language.buffer_w) ggml_backend_buffer_free(language.buffer_w);
        if (language.ctx_override) ggml_free(language.ctx_override);
        if (language.ctx_kv) ggml_free(language.ctx_kv);
        if (language.ctx_w) ggml_free(language.ctx_w);
        if (language.backend) ggml_backend_free(language.backend);
    }

    void load() {
        ggml_time_init();
        // The API supports 2000 UTF-8 bytes plus a 15 s reference and 1000
        // speech tokens. Leave room for all three without allocating the full 8196.
        constexpr int Context = 4096;
        if (!t3::load_model_gguf(languagePath, language, Context, VulkanLayers) ||
            !ggml_backend_is_vk(language.backend))
            throw std::runtime_error("Cannot load the Turbo language model on Vulkan");
        if (language.hparams.variant != t3::CHBX_VARIANT_TURBO ||
            language.hparams.start_speech_token != chatterbox::kStartSpeechToken ||
            language.hparams.stop_speech_token != chatterbox::kStopSpeechToken ||
            !tokenizer.load_from_arrays(language.tok_tokens, language.tok_merges))
            throw std::runtime_error("Incompatible Chatterbox Turbo language model");
        modelPromptTokens = language.builtin_cond_prompt_tokens;
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(language.backend));
        if (!allocator) throw std::runtime_error("Cannot create the Vulkan language graph allocator");
        CheckSynthesisCancelled();
        if (!voice_encoder_load(languagePath, voiceEncoder))
            throw std::runtime_error("Missing Turbo voice encoder weights");
        CheckSynthesisCancelled();
        load_reference_weights();
        CheckSynthesisCancelled();
        s3gen_preload_or_throw(decoderPath, VulkanLayers);
    }

    void load_reference_weights() {
        ggml_context* rawTensors = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(decoderPath.c_str(), {false, &rawTensors}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(rawTensors, ggml_free);
        if (!file || !tensors || !s3tokv2_load(file.get(), tensors.get(), speechTokenizer) ||
            !campplus_load(file.get(), tensors.get(), speakerEncoder))
            throw std::runtime_error("Cannot load Turbo decoder reference weights");
        const auto copy_filter = [&](const char* name, size_t size) {
            const auto* tensor = ggml_get_tensor(tensors.get(), name);
            if (!tensor || tensor->type != GGML_TYPE_F32 || size_t(ggml_nelements(tensor)) != size)
                throw std::runtime_error(std::string("Invalid Turbo reference filter ") + name);
            const float* data = ggml_get_data_f32(tensor);
            return std::vector<float>(data, data + size);
        };
        promptMelFilters = copy_filter("s3gen/mel_fb/24k_80", 80 * 961);
        speakerMelFilters = copy_filter("campplus/mel_fb_kaldi_80", 80 * 257);
    }

    void set_voice(const Voice& voice) {
        if (voice.speaker.size() != size_t(ggml_nelements(language.builtin_speaker_emb)) ||
            voice.conditioningTokens.empty())
            throw std::runtime_error("Invalid Turbo voice conditioning");
        if (currentSpeaker != voice.speaker) {
            auto speaker = voice.speaker;
            ggml_backend_tensor_set(language.builtin_speaker_emb, speaker.data(), 0,
                                    ggml_nbytes(language.builtin_speaker_emb));
            currentSpeaker.swap(speaker);
        }
        if (currentPromptTokens == voice.conditioningTokens) return;
        auto newTokens = voice.conditioningTokens;
        ggml_tensor* target = modelPromptTokens;
        if (ggml_nelements(target) != int64_t(newTokens.size())) {
            target = overridePromptTokens;
            if (!target || ggml_nelements(target) != int64_t(newTokens.size())) {
                // Keep the old device tensor valid until its replacement is
                // allocated and uploaded, so another request can retry safely.
                ggml_init_params params{ggml_tensor_overhead(), nullptr, true};
                std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init(params), ggml_free);
                if (!context) throw std::runtime_error("Cannot allocate Turbo reference metadata");
                target = ggml_new_tensor_1d(context.get(), GGML_TYPE_I32, int64_t(newTokens.size()));
                std::unique_ptr<struct ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
                    ggml_backend_alloc_ctx_tensors(context.get(), language.backend), ggml_backend_buffer_free);
                if (!buffer) throw std::runtime_error("Cannot allocate Vulkan reference tokens");
                ggml_backend_tensor_set(target, newTokens.data(), 0, newTokens.size() * sizeof(int32_t));
                if (language.buffer_override) ggml_backend_buffer_free(language.buffer_override);
                if (language.ctx_override) ggml_free(language.ctx_override);
                language.buffer_override = buffer.release();
                language.ctx_override = context.release();
                overridePromptTokens = target;
                language.builtin_cond_prompt_tokens = target;
                language.hparams.cond_prompt_len = int32_t(newTokens.size());
                currentPromptTokens.swap(newTokens);
                return;
            }
        }
        ggml_backend_tensor_set(target, newTokens.data(), 0, newTokens.size() * sizeof(int32_t));
        language.builtin_cond_prompt_tokens = target;
        language.hparams.cond_prompt_len = int32_t(newTokens.size());
        currentPromptTokens.swap(newTokens);
    }

    s3gen_synthesize_opts decoder_opts(const Voice& voice, uint32_t seed) const {
        s3gen_synthesize_opts result;
        result.s3gen_gguf_path = decoderPath;
        result.n_gpu_layers = VulkanLayers;
        result.n_threads = Threads;
        result.seed = seed;
        result.check_cancel = CheckSynthesisCancelled;
        result.mazzle_prompt_feat = &voice.features;
        result.prompt_feat_rows_override = int(voice.features.size() / 80);
        result.mazzle_prompt_tokens = &voice.promptTokens;
        result.mazzle_embedding = &voice.embedding;
        return result;
    }

    static std::vector<float> decode(const std::vector<int32_t>& tokens, s3gen_synthesize_opts& options) {
        CheckSynthesisCancelled();
        std::vector<float> pcm;
        options.pcm_out = &pcm;
        const int result = s3gen_synthesize_to_wav(tokens, options);
        options.pcm_out = nullptr;
        CheckSynthesisCancelled();
        if (result != 0 || pcm.empty() || !Finite(pcm))
            throw std::runtime_error("Vulkan S3Gen returned invalid audio");
        return pcm;
    }

    void prefill(const std::vector<int32_t>& text, std::vector<float>& logits, int& length) {
        CheckSynthesisCancelled();
        if (!t3::eval_prompt(language, allocator, Threads, text, logits, length) || !Finite(logits))
            throw std::runtime_error("Vulkan Turbo text prefill failed");
    }

    void step(int length, int32_t token, std::vector<float>& logits) {
        CheckSynthesisCancelled();
        if (length >= language.hparams.n_ctx)
            throw std::runtime_error("Speech exceeded the Turbo model context before its end token");
        if (!t3::eval_step(language, allocator, Threads, length, token, logits) || !Finite(logits))
            throw std::runtime_error("Vulkan Turbo token generation failed");
    }

    chatterbox::Audio generate(const std::string& text, const chatterbox::GenerationOptions& options,
                               const Voice& voice) {
        set_voice(voice);
        const auto textTokens = tokenizer.tokenize(chatterbox::normalize_punctuation(
            text, chatterbox::PunctuationMode::Turbo));
        if (textTokens.empty()) throw std::runtime_error("Speech text contains no Turbo tokens");
        std::vector<float> logits;
        int length = 0;
        prefill(textTokens, logits, length);

        const auto seed = options.seed == 0 ? std::random_device{}() : uint32_t(options.seed);
        auto decoder = decoder_opts(voice, seed);
        chatterbox::Sampler sampler(options, chatterbox::SamplerStyle::Gpt2);
        std::vector<int64_t> generated{chatterbox::kStartSpeechToken};
        std::vector<int32_t> speechTokens;
        std::vector<float> melCache, sourceCache, waveformTail;
        size_t consumed = 0;
        const auto emit = [&](bool final) {
            decoder.finalize = final;
            decoder.append_lookahead_silence = final;
            decoder.apply_trim_fade = consumed == 0;
            decoder.skip_mel_frames = int(consumed * 2);
            decoder.mazzle_mel_cache = &melCache;
            decoder.hift_cache_source = std::move(sourceCache);
            decoder.hift_source_tail_out = final ? nullptr : &sourceCache;
            decoder.source_tail_samples = int(Overlap);
            auto pcm = decode(speechTokens, decoder);
            if (pcm.size() < waveformTail.size())
                throw std::runtime_error("Short Vulkan streaming overlap");
            static const auto window = [] {
                std::vector<float> values(Overlap * 2);
                for (size_t i = 0; i < values.size(); ++i)
                    values[i] = float(.54 - .46 * std::cos(2 * 3.14159265358979323846 * i / (values.size() - 1)));
                return values;
            }();
            for (size_t i = 0; i < waveformTail.size(); ++i)
                pcm[i] = pcm[i] * window[i] + waveformTail[i] * window[i + Overlap];
            if (!final) {
                if (pcm.size() <= Overlap || sourceCache.size() != Overlap)
                    throw std::runtime_error("Short Vulkan streaming cache");
                waveformTail.assign(pcm.end() - Overlap, pcm.end());
                pcm.resize(pcm.size() - Overlap);
                consumed += SpeechHop;
            }
            options.stream_audio(chatterbox::Audio{chatterbox::kSampleRate, std::move(pcm)}, final);
        };

        for (int64_t i = 0; i < options.max_new_tokens; ++i) {
            CheckSynthesisCancelled();
            const auto next = sampler.sample(logits, generated);
            if (next == chatterbox::kStopSpeechToken) {
                // The final three silence tokens also permit an empty EOS.
                if (speechTokens.empty()) speechTokens.assign(LookaheadTokens, chatterbox::kSilenceToken);
                if (!options.stream_audio)
                    return {chatterbox::kSampleRate, decode(speechTokens, decoder)};
                emit(true);
                return {};
            }
            generated.push_back(next);
            if (next >= 0 && next < chatterbox::kSpeechVocabSize) speechTokens.push_back(int32_t(next));
            if (options.stream_audio && speechTokens.size() == consumed + SpeechHop + LookaheadTokens)
                emit(false);
            if (i + 1 < options.max_new_tokens) step(length++, int32_t(next), logits);
        }
        throw std::runtime_error("Speech exceeded max_tokens before its end token");
    }
};

VulkanTTS::VulkanTTS(const std::filesystem::path& assets) : impl_(std::make_unique<Impl>(assets)) {
    LoadSpeechVulkan(assets);
    impl_->load();
    impl_->cacheModel = voice_cache::model_identity(assets);
}

VulkanTTS::~VulkanTTS() = default;

void VulkanTTS::set_cache_directory(const std::filesystem::path& path) { impl_->cacheDirectory=path; }
bool VulkanTTS::last_voice_cache_hit() const { return impl_->cacheHit; }

VulkanTTS::Voice VulkanTTS::prepare_voice(const std::filesystem::path& path) {
    CheckSynthesisCancelled();
    const auto bytes = std::filesystem::file_size(path);
    if (bytes > 16 * 1024 * 1024) throw std::runtime_error("Reference WAV exceeds 16 MiB");
    std::vector<uint8_t> payload(static_cast<size_t>(bytes));
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(payload.data()), std::streamsize(payload.size())))
        throw std::runtime_error("Cannot read reference WAV");
    impl_->cacheHit = false;
    std::filesystem::path cacheFile;
    if (!impl_->cacheDirectory.empty()) {
        cacheFile = voice_cache::path(impl_->cacheDirectory, impl_->cacheModel, payload);
        Voice cached;
        if (voice_cache::read(cacheFile, cached, size_t(ggml_nelements(impl_->language.builtin_speaker_emb)))) {
            CheckSynthesisCancelled();
            impl_->cacheHit = true;
            return cached;
        }
    }
    drwav decoder;
    if (!drwav_init_memory(&decoder, payload.data(), payload.size(), nullptr))
        throw std::runtime_error("Invalid reference WAV");
    std::unique_ptr<drwav, decltype(&drwav_uninit)> close(&decoder, drwav_uninit);
    const int rate = int(decoder.sampleRate);
    const auto frames = decoder.totalPCMFrameCount;
    const auto channels = decoder.channels;
    if ((decoder.translatedFormatTag != DR_WAVE_FORMAT_PCM &&
         decoder.translatedFormatTag != DR_WAVE_FORMAT_IEEE_FLOAT) ||
        rate < 8000 || rate > 192000 || channels < 1 || channels > 8 ||
        frames < uint64_t(rate) / 4 || frames > uint64_t(rate) * 30)
        throw std::runtime_error("Invalid reference WAV duration or sample format");

    std::vector<float> wav(static_cast<size_t>(frames));
    std::vector<float> buffer(4096 * channels);
    for (size_t position = 0; position < wav.size();) {
        CheckSynthesisCancelled();
        const auto count = std::min<size_t>(4096, wav.size() - position);
        if (drwav_read_pcm_frames_f32(&decoder, count, buffer.data()) != count)
            throw std::runtime_error("Truncated reference WAV");
        for (size_t frame = 0; frame < count; ++frame) {
            float sum = 0;
            for (size_t channel = 0; channel < channels; ++channel)
                sum += buffer[frame * channels + channel];
            wav[position + frame] = sum / channels;
        }
        position += count;
    }
    if (!Finite(wav)) throw std::runtime_error("Non-finite reference WAV samples");

    Voice voice;
    normalise_lufs(wav, rate);
    auto wav16k = rate == 16000 ? wav : resample_sinc(wav, rate, 16000);
    if (!voice_encoder_embed(wav16k, impl_->voiceEncoder, impl_->language.backend, voice.speaker))
        throw std::runtime_error("Vulkan Turbo voice encoder failed");
    CheckSynthesisCancelled();

    if (wav16k.size() > 15 * 16000) wav16k.resize(15 * 16000);
    if (!s3tokv2_tokenize(wav16k, impl_->speechTokenizer, 375, voice.conditioningTokens,
                         Threads, impl_->language.backend))
        throw std::runtime_error("Vulkan Turbo reference tokenization failed");
    if (wav16k.size() > 10 * 16000) {
        wav16k.resize(10 * 16000);
        CheckSynthesisCancelled();
        if (!s3tokv2_tokenize(wav16k, impl_->speechTokenizer, 250, voice.promptTokens,
                             Threads, impl_->language.backend))
            throw std::runtime_error("Vulkan Turbo decoder reference tokenization failed");
    } else {
        voice.promptTokens = voice.conditioningTokens;
    }
    CheckSynthesisCancelled();

    auto wav24k = rate == 24000 ? std::move(wav) : resample_sinc(wav, rate, 24000);
    if (wav24k.size() > 10 * 24000) wav24k.resize(10 * 24000);
    voice.features = mel_extract_24k_80(wav24k, impl_->promptMelFilters);
    auto fbank = fbank_kaldi_80(wav16k, impl_->speakerMelFilters);
    const size_t featureFrames = fbank.size() / 80;
    if (featureFrames < 2) throw std::runtime_error("Too few frames for Turbo reference conditioning");
    for (size_t bin = 0; bin < 80; ++bin) {
        float mean = 0;
        for (size_t frame = 0; frame < featureFrames; ++frame) mean += fbank[frame * 80 + bin];
        mean /= float(featureFrames);
        for (size_t frame = 0; frame < featureFrames; ++frame) fbank[frame * 80 + bin] -= mean;
    }
    // The upstream scalar CAMPPlus path matches the reference speaker
    // embedding. Its ggml graph yields different conditioning on real voices.
    if (!campplus_embed(fbank, int(featureFrames), impl_->speakerEncoder, nullptr, voice.embedding, CheckSynthesisCancelled))
        throw std::runtime_error("Turbo decoder speaker embedding failed");
    CheckSynthesisCancelled();
    // Match Chatterbox embed_ref: align mel pairs to the shorter prompt tensor.
    const size_t tokens = std::min(voice.promptTokens.size(), voice.features.size() / 160);
    if (tokens == 0 || voice.embedding.size() != 192 || voice.conditioningTokens.empty() ||
        !Finite(voice.speaker) || !Finite(voice.features) || !Finite(voice.embedding))
        throw std::runtime_error("Turbo reference conditioning is incomplete");
    voice.promptTokens.resize(tokens);
    voice.features.resize(tokens * 2 * 80);
    if (!voice_cache::valid(voice, size_t(ggml_nelements(impl_->language.builtin_speaker_emb))))
        throw std::runtime_error("Invalid voice conditioning tensors");
    CheckSynthesisCancelled();
    if (!cacheFile.empty()) voice_cache::write(cacheFile, voice);
    return voice;
}

void VulkanTTS::warmup(const Voice& voice, bool streaming,
                       const std::function<void(const std::string&)>& progress) {
    impl_->set_voice(voice);
    if (!impl_->languageWarmed) {
        std::vector<float> logits;
        int length = 0;
        for (int size : {32, 128, 256, 512}) {
            progress("Vulkan language prefill " + std::to_string(size));
            impl_->prefill(std::vector<int32_t>(size, 0), logits, length);
            impl_->step(length, chatterbox::kSilenceToken, logits);
        }
        progress("Vulkan language attention through 1025");
        impl_->prefill(std::vector<int32_t>(1024 - impl_->language.hparams.cond_prompt_len, 0), logits, length);
        impl_->step(length, chatterbox::kSilenceToken, logits);
        impl_->languageWarmed = true;
    }
    auto decoder = impl_->decoder_opts(voice, 42);
    const auto warm_decoder = [&](int count) {
        progress(std::string(streaming ? "Vulkan streaming decoder " : "Vulkan full decoder ") +
                 std::to_string(count));
        Impl::decode(std::vector<int32_t>(count, chatterbox::kSilenceToken), decoder);
    };
    if (streaming) {
        std::vector<float> mel, source;
        decoder.finalize = false;
        decoder.append_lookahead_silence = false;
        decoder.mazzle_mel_cache = &mel;
        decoder.hift_source_tail_out = &source;
        decoder.source_tail_samples = int(Overlap);
        warm_decoder(SpeechHop + LookaheadTokens);
        decoder.finalize = true;
        decoder.append_lookahead_silence = true;
        decoder.skip_mel_frames = SpeechHop * 2;
        decoder.hift_source_tail_out = nullptr;
        decoder.hift_cache_source = std::move(source);
        warm_decoder(SpeechHop * 2);
    } else {
        // Warm typical speech shapes. Eagerly decoding the maximum 1000
        // tokens here triggered a Windows GPU timeout before the first line.
        // The decoder adds the prompt and three lookahead tokens before
        // doubling the frame count. Include both an aligned attention tile
        // and a partial tile without running another synthesis pass.
        const int aligned = 96 - int((voice.promptTokens.size() + LookaheadTokens) % 32);
        for (int size : {8, 32, aligned, 128}) warm_decoder(size);
    }
}

chatterbox::Audio VulkanTTS::generate(const std::string& text, const chatterbox::GenerationOptions& options,
                                    const Voice& voice) {
    return impl_->generate(text, options, voice);
}

} // namespace mazzle
