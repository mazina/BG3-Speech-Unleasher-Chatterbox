#include "chatterbox/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace chatterbox {
namespace {

size_t best_index(const std::vector<float>& logits, const std::vector<size_t>& indices) {
  return *std::max_element(indices.begin(), indices.end(), [&](size_t a, size_t b) {
    return logits[a] < logits[b];
  });
}

void keep_only(std::vector<size_t>& indices, size_t index) {
  indices.clear();
  indices.push_back(index);
}

}  // namespace

Sampler::Sampler(GenerationOptions options, SamplerStyle style)
    : options_(options),
      style_(style),
      rng_(options.seed == 0 ? std::random_device{}() : options.seed) {}

void Sampler::apply_repetition_penalty(std::vector<float>& logits,
                                       const std::vector<int64_t>& generated_ids) const {
  if (options_.repetition_penalty == 1.0f) {
    return;
  }
  std::unordered_set<int64_t> seen(generated_ids.begin(), generated_ids.end());
  for (int64_t id : seen) {
    if (id < 0 || static_cast<size_t>(id) >= logits.size()) {
      continue;
    }
    float& value = logits[static_cast<size_t>(id)];
    if (value < 0.0f) {
      value *= options_.repetition_penalty;
    } else {
      value /= options_.repetition_penalty;
    }
  }
}

void Sampler::apply_top_k(const std::vector<float>& logits,
                          std::vector<size_t>& indices) const {
  if (options_.top_k > 0 && static_cast<size_t>(options_.top_k) < indices.size()) {
    std::partial_sort(indices.begin(), indices.begin() + options_.top_k, indices.end(),
                      [&](size_t a, size_t b) { return logits[a] > logits[b]; });
    indices.resize(static_cast<size_t>(options_.top_k));
  }
}

void Sampler::apply_min_p(const std::vector<float>& logits,
                          std::vector<size_t>& indices) const {
  if (options_.min_p <= 0.0f) {
    return;
  }
  if (options_.min_p >= 1.0f) {
    keep_only(indices, best_index(logits, indices));
    return;
  }
  const size_t best = best_index(logits, indices);
  const float threshold =
      logits[best] + static_cast<float>(std::log(static_cast<double>(options_.min_p)));
  indices.erase(std::remove_if(indices.begin(), indices.end(),
                               [&](size_t index) { return logits[index] < threshold; }),
                indices.end());
  if (indices.empty()) {
    indices.push_back(best);
  }
}

void Sampler::apply_top_p(const std::vector<float>& logits,
                          std::vector<size_t>& indices) const {
  if (options_.top_p >= 1.0f) {
    return;
  }
  std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
    return logits[a] > logits[b];
  });
  if (options_.top_p <= 0.0f) {
    indices.resize(1);
    return;
  }
  const float max_logit = logits[indices.front()];
  double total = 0.0;
  std::vector<double> weights;
  weights.reserve(indices.size());
  for (size_t index : indices) {
    const double weight = std::exp(static_cast<double>(logits[index] - max_logit));
    weights.push_back(weight);
    total += weight;
  }
  double cumulative = 0.0;
  size_t keep = 0;
  while (keep < weights.size()) {
    cumulative += weights[keep];
    ++keep;
    if (total > 0.0 && cumulative / total >= options_.top_p) {
      break;
    }
  }
  indices.resize(std::max<size_t>(1, keep));
}

int64_t Sampler::sample(const std::vector<float>& raw_logits,
                        const std::vector<int64_t>& generated_ids) {
  if (raw_logits.empty()) {
    throw Error("cannot sample from empty logits");
  }

  std::vector<float> logits = raw_logits;

  if (!options_.do_sample) {
    apply_repetition_penalty(logits, generated_ids);
    return static_cast<int64_t>(
        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
  }

  std::vector<size_t> indices(logits.size());
  std::iota(indices.begin(), indices.end(), 0);

  if (style_ == SamplerStyle::Llama) {
    // Upstream T3.inference order:
    //   repetition_penalty -> temperature -> min_p -> top_p
    apply_repetition_penalty(logits, generated_ids);
    if (options_.temperature > 0.0f && options_.temperature != 1.0f) {
      for (float& value : logits) {
        value /= options_.temperature;
      }
    }
    apply_min_p(logits, indices);
    apply_top_p(logits, indices);
  } else {
    // Upstream T3.inference_turbo order:
    //   temperature -> top_k -> top_p -> repetition_penalty
    if (options_.temperature > 0.0f && options_.temperature != 1.0f) {
      for (float& value : logits) {
        value /= options_.temperature;
      }
    }
    apply_top_k(logits, indices);
    apply_top_p(logits, indices);
    apply_repetition_penalty(logits, generated_ids);
  }

  const float max_logit = logits[best_index(logits, indices)];
  std::vector<double> weights;
  weights.reserve(indices.size());
  for (size_t index : indices) {
    weights.push_back(std::exp(static_cast<double>(logits[index] - max_logit)));
  }

  std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
  return static_cast<int64_t>(indices[dist(rng_)]);
}

}  // namespace chatterbox
