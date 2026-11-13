#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "chatterbox/types.hpp"

namespace chatterbox {

// Mirrors the two upstream logits-processor orderings.
//   Llama -> T3.inference:        repetition_penalty -> temperature -> min_p -> top_p
//   Gpt2  -> T3.inference_turbo:  temperature -> top_k -> top_p -> repetition_penalty
enum class SamplerStyle {
  Llama,
  Gpt2,
};

class Sampler {
 public:
  explicit Sampler(GenerationOptions options, SamplerStyle style = SamplerStyle::Llama);

  int64_t sample(const std::vector<float>& logits,
                 const std::vector<int64_t>& generated_ids);

 private:
  GenerationOptions options_;
  SamplerStyle style_;
  std::mt19937_64 rng_;

  void apply_repetition_penalty(std::vector<float>& logits,
                                const std::vector<int64_t>& generated_ids) const;
  void apply_top_k(const std::vector<float>& logits, std::vector<size_t>& indices) const;
  void apply_min_p(const std::vector<float>& logits, std::vector<size_t>& indices) const;
  void apply_top_p(const std::vector<float>& logits, std::vector<size_t>& indices) const;
};

}  // namespace chatterbox
