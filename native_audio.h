#pragma once
#include <filesystem>
#include <vector>
#include <span>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include "speech.h"
struct AudioData { int rate=0; std::vector<float> samples; };
AudioData DecodeAudio(std::span<uint8_t const>,std::filesystem::path const&);
std::vector<float> Resample16k(AudioData const&);
void WriteWave(std::filesystem::path const&,std::span<float const>,int);
Json AnalyzeVisemes(std::span<float const>,int,std::filesystem::path const&);
