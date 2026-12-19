// src/models/museglimmer/split.hpp - gpu-mode split for Muse Glimmer (docs/architecture/multi-gpu.md): the layers cut
// between up to 8 cards in order, each layer's weights and cells on its card. The main card keeps the embedding, the head
// and sampling, the image encoder's region and the conversation's fixed region; a window or prompt chunk crosses from card
// to card as fp32 rows, so the cut rounds nothing.
#pragma once

#include "basalt/model/memory_plan.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// The most cards a split takes.
constexpr int kSplitCards = 8;

/// Where the layers run: card i runs layers [first[i], first[i + 1]) (the last up to n) on devices[i]. One card: first
/// {0}, devices {the main card}.
struct CardCut {
    std::vector<int> first{0};
    std::vector<int> devices{0};
    /// per card: an older card (a peer architecture of a -DPEER_AMPERE / -DPEER_ADA build, GpuModes::split_older): its
    /// layers' windows run the cp.async twins of the products (window_gemm), its prompt chunks A16 (PromptPath::forward_a16)
    std::vector<uint8_t> older{0};
    int n_layers = 0;
    int cards() const { return (int) first.size(); }
    bool split() const { return cards() > 1; }
    int begin(int card) const { return first[(size_t) card]; }
    int end(int card) const { return card + 1 < cards() ? first[(size_t) card + 1] : n_layers; }
    int card_of(int l) const;
    int device_of(int card) const { return devices[(size_t) card]; }
    bool older_card(int card) const { return (size_t) card < older.size() && older[(size_t) card]; }
    bool older_device(int dev) const {
        for (int c = 0; c < cards(); ++c)
            if (devices[(size_t) c] == dev) return older_card(c);
        return false;
    }
    bool any_older() const {
        for (int c = 1; c < cards(); ++c)
            if (older_card(c)) return true;
        return false;
    }
};

/// What a split divides (model::SplitSpec) for `cards`: per layer its pack bytes (every blk.N tensor) plus its cells at
/// `context` (a global layer) or a window and a chunk (a window layer) for one conversation; per card what it holds
/// whatever its layers: the main card `main_fixed` (embedding, head, the fixed region, the shared scratch and anything
/// the caller adds, such as the image encoder's room), every card `card_fixed` (its scratch and prompt buffers); per card
/// its free bytes past `reserve` on the main card and a margin on each.
model::SplitSpec split_spec_of(const Pack& pack, int64_t context, KvType kv, const model::GpuCards& cards, uint64_t main_fixed,
                               uint64_t card_fixed, uint64_t reserve);

/// What every card keeps free past its part.
constexpr uint64_t kSplitMargin = 512ull << 20;

/// The dry run of a split start (memory_plan.hpp): the cut over the asked cards and each card's part.
void plan_split_memory(const model::MemoryAsk& ask, const Pack& pack, int64_t want, KvType kv, model::MemoryPlan& p);

}  // namespace basalt::models::museglimmer
