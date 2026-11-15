#pragma once

#include <filesystem>
#include <memory>
#include "chatterbox/types.hpp"

namespace mazzle {

std::string VulkanCapability(const std::filesystem::path& assets);

class VulkanTTS {
public:
    struct Voice {
        std::vector<float> speaker;
        std::vector<int32_t> conditioningTokens;
        std::vector<int32_t> promptTokens;
        std::vector<float> features;
        std::vector<float> embedding;
    };

    explicit VulkanTTS(const std::filesystem::path& assets);
    ~VulkanTTS();
    void set_cache_directory(const std::filesystem::path& path);
    bool last_voice_cache_hit() const;
    Voice prepare_voice(const std::filesystem::path& path);
    void warmup(const Voice& voice, bool streaming,
                const std::function<void(const std::string&)>& progress);
    chatterbox::Audio generate(const std::string& text, const chatterbox::GenerationOptions& options,
                               const Voice& voice);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace mazzle
