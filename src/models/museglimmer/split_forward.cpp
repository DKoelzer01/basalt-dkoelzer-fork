// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs (one a card), a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

namespace basalt::models::museglimmer {

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        if (c.done) cudaEventDestroy(c.done);
        if (c.copied) cudaEventDestroy(c.copied);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&cd.copied, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: the flags, then each later card's input (x fp32, act bf16), then the rows back
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2, flags = 256;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t bytes = flags + (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    uint32_t* flag = reinterpret_cast<uint32_t*>(at);
    at += flags;
    into.assign((size_t) n, Hand{});
    for (int c = 1; c < n; ++c) {
        Hand& h = into[(size_t) c];
        h.flag = flag + 16 * c;   // each flag on its own 64 bytes
        h.x = reinterpret_cast<float*>(at);
        h.act = reinterpret_cast<float*>(at + x);
        at += x + act;
    }
    ret_flag = flag;
    ret = reinterpret_cast<float*>(at);
    at += x;
    tap.assign(kTaps, nullptr);
    for (int j = 0; j < kTaps; ++j)
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            tap[(size_t) j] = reinterpret_cast<float*>(at);
            at += x;
        }
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// ---- a window: one graph a card

// The main card: the embedding, its layers, the rows to the next card; then the last card's final-normed rows back and the
// head over the last `head` rows (as body()).
void Session::split_main_body(int rows, int head, int64_t full_keys, float* logits) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        const Mat& em = m_.embedding();
        embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, full_keys, stream_);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
    bk::signal_flag(h.flag, 1, stream_);
    bk::wait_flag_ge(sp.ret_flag, 1, stream_);
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps, in j order after the main card's
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(x.mlp, sp.tap[(size_t) j], n, stream_);
            drafter_tap(j, x.mlp, rows);
        }
    if (head <= 0) return;
    bk::copy_from_mapped(x.xn + (size_t) (rows - head) * E, sp.ret + (size_t) (rows - head) * E, (int64_t) head * E, stream_);
    bk::PdlScope pdl(true, true);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, int64_t full_keys) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::wait_flag_ge(in.flag, 1, st);
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, full_keys, st);
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
        bk::signal_flag(out.flag, 1, st);
    } else {
        bk::copy_from_mapped(sp.ret, x.xn, n, st);
        bk::signal_flag(sp.ret_flag, 1, st);
    }
}

// A window over the cards: every card's graph for the window's shape (a decode window's `shape`, or a batch's composition
// from view_), captured before any of them runs (a graph waits on the card before it, so no kernel may load lazily while a
// wait holds a card), the later cards' launched first. The window before has run on every card when the flags come down.
bool Session::split_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err) {
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) *(volatile uint32_t*) sp.into[(size_t) c].flag = 0;
    *(volatile uint32_t*) sp.ret_flag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
    }
    std::vector<core::CapturedGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<core::CapturedGraph> fresh((size_t) n);
        for (int c = n - 1; c >= 0; --c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            if (!fresh[(size_t) c].begin(st, err)) return false;
            if (c > 0) split_card_body(c, rows, full_keys);
            else split_main_body(rows, head, full_keys, logits);
            if (!fresh[(size_t) c].end(st, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    for (int c = n - 1; c > 0; --c) {
        const core::OnDevice on(m_.device_of(c));
        if (!(*gs)[(size_t) c].launch(sp.cards[(size_t) c].stream, err)) return false;
    }
    if (!(*gs)[0].launch(stream_, err)) return false;
    // [debug, fork] BASALT_SPLIT_DUMP=<prefix>: each window's rows (tokens, positions), the main card's output rows (the
    // next card's input) and the last card's final-normed rows, appended to <prefix>.<pid>
    if (const char* dp = std::getenv("BASALT_SPLIT_DUMP")) {
        cudaStreamSynchronize(stream_);
        sp.sync();
        const std::string path = std::string(dp) + "." + std::to_string((long) getpid());
        if (FILE* f = std::fopen(path.c_str(), "ab")) {
            const int32_t hdr[3] = {rows, g_.n_embd, view_ ? view_->n : 0};
            std::fwrite(hdr, 4, 3, f);
            std::fwrite(staged_h_, 4, (size_t) rows, f);
            std::fwrite(staged_h_ + x_->R, 4, (size_t) rows, f);
            std::fwrite(sp.into[1].x, 4, (size_t) rows * g_.n_embd, f);
            std::fwrite(sp.ret, 4, (size_t) rows * g_.n_embd, f);
            std::fclose(f);
        }
    }
    return true;
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut); the main card's stream waits for the last card. An older card
// (CardCut::older) takes the residual alone and runs its layers A16 (PromptPath::forward_a16); the card after one makes
// its first layer's input itself.
// (fork) Pipelined chunks (PromptPath::pipe_wanted): the main card's chunk k+1 runs while the later cards run chunk k. A
// card's rows are free for its next chunk once the card after it copied them (its `copied`); the chunk before's later
// taps (their bf16 rows staged on the main card) and its drafter commit run on the main card after its last card is done
// (split_prompt_finish), into the tap sum of their own chunk (two alternate). The same kernels on the same rows as
// split_prompt: only the order across the cards changes.
bool Session::split_pipe_ok(bool beside) const {
    if (beside || !m_.cut().split() || !PromptPath::pipe_wanted()) return false;
    if (!m_.has_drafter()) return true;
    int later = 0;
    for (int j = 0; j < kTaps; ++j)
        if (kTapLayers[j] >= m_.cut().end(0)) {
            if (j == 0) return false;
            ++later;
        }
    return later <= PromptPath::kLaterTaps && sh_->prompt.pipe_ready();
}

void Session::split_prompt_pipe(const int32_t* tokens, int n, int64_t pos0) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    PromptPath& mp = sh_->prompt;
    cudaStreamWaitEvent(stream_, sp.cards[1].copied, 0);   // the main card's rows of the chunk before, copied on
    mp.use_dacc(pipe_k_ & 1);
    mp.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0));
    {
        const core::OnDevice on(sp.cards[0].dev);
        cudaEventRecord(sp.cards[0].done, stream_);
    }
    split_prompt_finish();   // the chunk before's last card, then its later taps and commit, after this chunk's main layers
    const PromptPath* prev = &mp;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        if (c > 1) {
            const core::OnDevice on(before.dev);
            cudaEventRecord(before.done, prev_st);
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&mp, stream_, true);
        cudaStreamWaitEvent(cd.stream, before.done, 0);
        if (c + 1 < m_.cut().cards()) cudaStreamWaitEvent(cd.stream, sp.cards[(size_t) c + 1].copied, 0);   // its rows of the chunk before, copied on
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        const bool older = m_.cut().older_card(c), after_older = m_.cut().older_card(c - 1);
        cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, (size_t) n * E * 4, cd.stream);
        if (!older && !after_older) {
            cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, basalt::prefill::fp4_dense::act_bytes(n, E), cd.stream);
            cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream);
        }
        cudaEventRecord(cd.copied, cd.stream);
        if (older) p.forward_a16(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream);
        else p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false, after_older);
        prev = &p;
        prev_st = cd.stream;
    }
    {
        const SplitShared::Card& last = sp.cards.back();
        const core::OnDevice on(last.dev);
        cudaEventRecord(last.done, prev_st);
    }
    pipe_pending_ = true, pipe_n_ = n, pipe_pos_ = pos0, ++pipe_k_;
}

void Session::split_prompt_finish() {
    if (!pipe_pending_) return;
    pipe_pending_ = false;
    SplitShared& sp = *sh_->split;
    cudaStreamWaitEvent(stream_, sp.cards.back().done, 0);
    PromptPath& mp = sh_->prompt;
    if (!ds_) return;
    mp.use_dacc((pipe_k_ - 1) & 1);
    mp.later_taps(pipe_n_, stream_);
    mp.draft_commit(*ds_, pipe_n_, pipe_pos_, stream_);
}

void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0));
    else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        {
            const core::OnDevice on(before.dev);
            cudaEventRecord(before.done, prev_st);
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_);
        cudaStreamWaitEvent(cd.stream, before.done, 0);
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        const bool older = m_.cut().older_card(c), after_older = m_.cut().older_card(c - 1);
        cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, (size_t) n * E * 4, cd.stream);
        if (!older && !after_older) {
            cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, basalt::prefill::fp4_dense::act_bytes(n, E), cd.stream);
            cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream);
        }
        if (older) p.forward_a16(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream);
        else p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false, after_older);
        prev = &p;
        prev_st = cd.stream;
    }
    const SplitShared::Card& last = sp.cards.back();
    {
        const core::OnDevice on(last.dev);
        cudaEventRecord(last.done, prev_st);
    }
    cudaStreamWaitEvent(stream_, last.done, 0);
}

}  // namespace basalt::models::museglimmer
