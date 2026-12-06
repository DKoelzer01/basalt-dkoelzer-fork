// include/basalt/model/beside.hpp - a prompt read beside decode windows: the serving thread and the chunk's worker thread
// share these (session_engine.cpp read_beside, a model's paced prefill_chunk).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

namespace basalt::model {

/// Set while the serving thread runs a round's short serial work (each session's drafts and their reads): a prompt chunk
/// reading beside (on another thread) launches no further layers until it clears, so those small launches find the card
/// free instead of queueing behind the chunk's long blocks. The chunk's bits do not change: the same launches, later.
inline std::atomic<bool>& beside_yield() {
    static std::atomic<bool> yield{false};
    return yield;
}

/// The step budget of a prompt read beside decode windows, in prompt tokens: vLLM's chunked-prefill policy (each step
/// serves every running request's rows first, drafts included, then prompt tokens up to max_num_batched_tokens, 2048 on a
/// card of this class). After each round of `rows` rows the chunk may read step_tokens(rows) prompt tokens, then the next
/// round runs, so no decoder waits longer than one step. A chunk reading beside spends a slice of its layers' share of its
/// rows from the credit and waits while it is spent.
constexpr int64_t kStepTokens = 2048;
inline int64_t step_tokens(int rows) { return kStepTokens > rows ? kStepTokens - rows : 0; }
inline std::atomic<int64_t>& beside_credit() {
    static std::atomic<int64_t> credit{0};
    return credit;
}
/// Set by the chunk while it waits for credit: the serving thread then runs the next step's round.
inline std::atomic<bool>& beside_waiting() {
    static std::atomic<bool> waiting{false};
    return waiting;
}

/// A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit
/// holds less than `cost` prompt tokens (beside_waiting set meanwhile), then spends them.
inline void beside_take(int64_t cost) {
    while (beside_yield().load(std::memory_order_acquire) || beside_credit().load(std::memory_order_acquire) < cost) {
        beside_waiting().store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    beside_waiting().store(false, std::memory_order_release);
    beside_credit().fetch_sub(cost, std::memory_order_acq_rel);
}

/// Work a read beside decode windows hands to the serving thread: what touches state the windows also use (the residency
/// table, the drafter, the tiers) runs there between two rounds while the chunk's worker waits for it.  One job at a time.
struct BesideMail {
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> job;   ///< the waiting job (only the serving thread runs it, while its worker waits)
    bool pending = false;        ///< a job waits to run
    bool done = false;
};
inline BesideMail& beside_mail() {
    static BesideMail m;
    return m;
}
/// On a chunk's worker: run `fn` on the serving thread (read_beside's loop takes it between rounds) and wait for it.
inline void beside_on_serving(std::function<void()> fn) {
    BesideMail& m = beside_mail();
    std::unique_lock<std::mutex> lk(m.mu);
    m.job = std::move(fn);
    m.done = false;
    m.pending = true;
    m.cv.wait(lk, [&] { return m.done; });
    m.job = nullptr;
}
/// On the serving thread: run the job a worker waits on, if any.  True when one ran.
inline bool beside_serve_mail() {
    BesideMail& m = beside_mail();
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (!m.pending) return false;
        m.pending = false;
    }
    m.job();
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.done = true;
    }
    m.cv.notify_all();
    return true;
}

}  // namespace basalt::model
