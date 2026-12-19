#ifndef EDSP_RING_BUFFER_HPP
#define EDSP_RING_BUFFER_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace edsp {

/**
 * @brief Lock-free single-producer, single-consumer (SPSC) ring buffer.
 *
 * Designed for deterministic embedded real-time pipelines (e.g., STM32H7/Cortex-M
 * ISR-to-main-loop streaming or dual-core/threaded audio & biosignal transport).
 *
 * Guarantees:
 * - Zero dynamic memory allocation (all storage is statically sized).
 * - Power-of-two compile-time capacity enables bitmask wrap-around (no modulo).
 * - Acquire/release atomic index handoff ensures strict visibility of element
 *   payloads without locks or full sequential-consistency barriers.
 * - Separate cache-line alignment on producer/consumer indices avoids false sharing.
 */
template <typename T, std::size_t Capacity>
class RingBuffer {
  static_assert(Capacity >= 2 && ((Capacity & (Capacity - 1)) == 0),
                "RingBuffer Capacity must be a power of two >= 2.");
  static_assert(std::is_trivially_copyable<T>::value,
                "RingBuffer element type T must be trivially copyable.");

 public:
  static constexpr std::size_t kCapacity = Capacity;
  static constexpr std::size_t kMask = Capacity - 1;

  RingBuffer() noexcept = default;

  RingBuffer(const RingBuffer&) = delete;
  RingBuffer& operator=(const RingBuffer&) = delete;

  static constexpr std::size_t capacity() noexcept { return kCapacity; }

  /**
   * @brief Non-concurrent reset. Call only when both producer and consumer are idle.
   */
  void reset() noexcept {
    write_idx_.store(0, std::memory_order_relaxed);
    read_idx_.store(0, std::memory_order_relaxed);
    overrun_count_.store(0, std::memory_order_relaxed);
  }

  /**
   * @brief Push one element (producer side only).
   * @return true if pushed, false if full (increments overrun counter).
   */
  bool push(const T& item) noexcept {
    const std::size_t w = write_idx_.load(std::memory_order_relaxed);
    const std::size_t r = read_idx_.load(std::memory_order_acquire);

    if ((w - r) >= kCapacity) {
      overrun_count_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }

    buffer_[w & kMask] = item;
    write_idx_.store(w + 1, std::memory_order_release);
    return true;
  }

  /**
   * @brief Pop one element (consumer side only).
   * @return true if popped into @p out, false if buffer is empty.
   */
  bool pop(T& out) noexcept {
    const std::size_t r = read_idx_.load(std::memory_order_relaxed);
    const std::size_t w = write_idx_.load(std::memory_order_acquire);

    if (w == r) {
      return false;
    }

    out = buffer_[r & kMask];
    read_idx_.store(r + 1, std::memory_order_release);
    return true;
  }

  /**
   * @brief Push up to @p count elements in a single contiguous/wrapped block (producer only).
   * @return Actual number of elements written. Any unwritten tail is counted as overruns.
   */
  std::size_t push_block(const T* src, std::size_t count) noexcept {
    if (src == nullptr || count == 0) {
      return 0;
    }

    const std::size_t w = write_idx_.load(std::memory_order_relaxed);
    const std::size_t r = read_idx_.load(std::memory_order_acquire);
    const std::size_t free_slots = kCapacity - (w - r);
    const std::size_t to_write = (count <= free_slots) ? count : free_slots;

    if (to_write < count) {
      overrun_count_.fetch_add(count - to_write, std::memory_order_relaxed);
    }
    if (to_write == 0) {
      return 0;
    }

    const std::size_t start = w & kMask;
    const std::size_t first_chunk =
        ((kCapacity - start) < to_write) ? (kCapacity - start) : to_write;
    std::memcpy(&buffer_[start], src, first_chunk * sizeof(T));

    const std::size_t second_chunk = to_write - first_chunk;
    if (second_chunk > 0) {
      std::memcpy(&buffer_[0], src + first_chunk, second_chunk * sizeof(T));
    }

    write_idx_.store(w + to_write, std::memory_order_release);
    return to_write;
  }

  /**
   * @brief Pop up to @p max_count elements in a single block (consumer only).
   * @return Actual number of elements read into @p dst.
   */
  std::size_t pop_block(T* dst, std::size_t max_count) noexcept {
    if (dst == nullptr || max_count == 0) {
      return 0;
    }

    const std::size_t r = read_idx_.load(std::memory_order_relaxed);
    const std::size_t w = write_idx_.load(std::memory_order_acquire);
    const std::size_t avail = w - r;
    const std::size_t to_read = (max_count <= avail) ? max_count : avail;

    if (to_read == 0) {
      return 0;
    }

    const std::size_t start = r & kMask;
    const std::size_t first_chunk =
        ((kCapacity - start) < to_read) ? (kCapacity - start) : to_read;
    std::memcpy(dst, &buffer_[start], first_chunk * sizeof(T));

    const std::size_t second_chunk = to_read - first_chunk;
    if (second_chunk > 0) {
      std::memcpy(dst + first_chunk, &buffer_[0], second_chunk * sizeof(T));
    }

    read_idx_.store(r + to_read, std::memory_order_release);
    return to_read;
  }

  std::size_t size() const noexcept {
    const std::size_t w = write_idx_.load(std::memory_order_acquire);
    const std::size_t r = read_idx_.load(std::memory_order_acquire);
    return w - r;
  }

  std::size_t free_space() const noexcept { return kCapacity - size(); }
  bool empty() const noexcept { return size() == 0; }
  bool full() const noexcept { return size() == kCapacity; }

  std::size_t overrun_count() const noexcept {
    return overrun_count_.load(std::memory_order_relaxed);
  }

 private:
  alignas(64) std::atomic<std::size_t> write_idx_{0};
  alignas(64) std::atomic<std::size_t> read_idx_{0};
  alignas(64) std::atomic<std::size_t> overrun_count_{0};
  alignas(64) T buffer_[kCapacity]{};
};

/**
 * @brief Circular Ping-Pong DMA double buffer modeling STM32H723 TIM6 + ADC/SPI DMA.
 *
 * Models the hardware pattern where a circular DMA peripheral continuously fills
 * `dma_buffer_[0 .. 2*HalfSize - 1]`:
 * - When DMA finishes index `HalfSize - 1`, the Half-Transfer (HT) ISR calls
 *   `on_half_transfer_isr()`, handing Ping `[0 .. HalfSize - 1]` to DSP while DMA
 *   fills Pong `[HalfSize .. 2*HalfSize - 1]`.
 * - When DMA finishes index `2*HalfSize - 1`, the Transfer-Complete (TC) ISR calls
 *   `on_transfer_complete_isr()`, handing Pong to DSP while DMA wraps back to Ping.
 *
 * Buffer storage is aligned to 32 bytes to match STM32H7 Cortex-M7 D-Cache lines
 * (`SCB_InvalidateDCache_by_Addr` requires 32-byte alignment & multiple-of-32 size).
 */
template <typename T, std::size_t HalfSize>
class PingPongDmaBuffer {
  static_assert(HalfSize >= 1, "PingPongDmaBuffer HalfSize must be >= 1.");
  static_assert(std::is_trivially_copyable<T>::value,
                "PingPongDmaBuffer element type T must be trivially copyable.");

 public:
  enum class Half : std::uint8_t {
    Ping = 0,  // First half:  [0 .. HalfSize - 1] (Half-Transfer ISR)
    Pong = 1   // Second half: [HalfSize .. 2*HalfSize - 1] (Transfer-Complete ISR)
  };

  struct BlockView {
    const T* data{nullptr};
    std::size_t length{0};
    Half half{Half::Ping};
    std::uint32_t sequence{0};
  };

  static constexpr std::size_t kHalfSize = HalfSize;
  static constexpr std::size_t kTotalSize = 2 * HalfSize;

  PingPongDmaBuffer() noexcept = default;

  PingPongDmaBuffer(const PingPongDmaBuffer&) = delete;
  PingPongDmaBuffer& operator=(const PingPongDmaBuffer&) = delete;

  static constexpr std::size_t half_size() noexcept { return kHalfSize; }
  static constexpr std::size_t total_size() noexcept { return kTotalSize; }

  /**
   * @brief Raw contiguous buffer pointer for peripheral DMA register setup.
   */
  T* raw_dma_buffer() noexcept { return dma_buffer_; }
  const T* raw_dma_buffer() const noexcept { return dma_buffer_; }

  void reset() noexcept {
    sim_write_pos_ = 0;
    ready_state_.store(kReadyNone, std::memory_order_relaxed);
    sequence_.store(0, std::memory_order_relaxed);
    ht_isr_count_.store(0, std::memory_order_relaxed);
    tc_isr_count_.store(0, std::memory_order_relaxed);
    overrun_count_.store(0, std::memory_order_relaxed);
  }

  /**
   * @brief Invoke from STM32 HAL_ADC_ConvHalfCpltCallback / DMA HT ISR.
   * Marks Ping half [0 .. HalfSize-1] ready for consumer processing.
   */
  void on_half_transfer_isr() noexcept {
    ht_isr_count_.fetch_add(1, std::memory_order_relaxed);
    sequence_.fetch_add(1, std::memory_order_relaxed);
    const std::uint8_t prev =
        ready_state_.exchange(kReadyPing, std::memory_order_acq_rel);
    if (prev != kReadyNone) {
      // Previous half was not consumed before DMA wrapped into it.
      overrun_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  /**
   * @brief Invoke from STM32 HAL_ADC_ConvCpltCallback / DMA TC ISR.
   * Marks Pong half [HalfSize .. 2*HalfSize-1] ready for consumer processing.
   */
  void on_transfer_complete_isr() noexcept {
    tc_isr_count_.fetch_add(1, std::memory_order_relaxed);
    sequence_.fetch_add(1, std::memory_order_relaxed);
    const std::uint8_t prev =
        ready_state_.exchange(kReadyPong, std::memory_order_acq_rel);
    if (prev != kReadyNone) {
      // Previous half was not consumed before DMA wrapped into it.
      overrun_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  /**
   * @brief Software DMA feeder for host-side simulation and deterministic tests.
   * Writes one sample to the circular DMA buffer and triggers HT/TC callbacks at
   * exact HalfSize and 2*HalfSize boundaries.
   * @return true if this write triggered an HT or TC boundary event.
   */
  bool dma_push_sample_sim(const T& sample) noexcept {
    dma_buffer_[sim_write_pos_] = sample;
    ++sim_write_pos_;
    if (sim_write_pos_ == kHalfSize) {
      on_half_transfer_isr();
      return true;
    }
    if (sim_write_pos_ == kTotalSize) {
      sim_write_pos_ = 0;
      on_transfer_complete_isr();
      return true;
    }
    return false;
  }

  /**
   * @brief Claim a zero-copy view of the currently ready inactive DMA half.
   * Consumer must finish reading before the next HT/TC interrupt fires.
   */
  bool acquire_ready_block(BlockView& out_view) noexcept {
    const std::uint8_t state =
        ready_state_.exchange(kReadyNone, std::memory_order_acquire);
    if (state == kReadyNone) {
      return false;
    }

    const std::uint32_t seq = sequence_.load(std::memory_order_relaxed);
    if (state == kReadyPing) {
      out_view.data = &dma_buffer_[0];
      out_view.half = Half::Ping;
    } else {
      out_view.data = &dma_buffer_[kHalfSize];
      out_view.half = Half::Pong;
    }
    out_view.length = kHalfSize;
    out_view.sequence = seq;
    return true;
  }

  /**
   * @brief Atomically claim and copy the ready half into caller-owned storage.
   */
  bool consume_ready_block_copy(T* dst_half,
                                Half* out_half = nullptr,
                                std::uint32_t* out_sequence = nullptr) noexcept {
    BlockView view{};
    if (!acquire_ready_block(view)) {
      return false;
    }
    if (dst_half != nullptr) {
      std::memcpy(dst_half, view.data, kHalfSize * sizeof(T));
    }
    if (out_half != nullptr) {
      *out_half = view.half;
    }
    if (out_sequence != nullptr) {
      *out_sequence = view.sequence;
    }
    return true;
  }

  bool has_ready_block() const noexcept {
    return ready_state_.load(std::memory_order_acquire) != kReadyNone;
  }

  std::size_t ht_isr_count() const noexcept {
    return ht_isr_count_.load(std::memory_order_relaxed);
  }

  std::size_t tc_isr_count() const noexcept {
    return tc_isr_count_.load(std::memory_order_relaxed);
  }

  std::size_t overrun_count() const noexcept {
    return overrun_count_.load(std::memory_order_relaxed);
  }

 private:
  static constexpr std::uint8_t kReadyNone = 0;
  static constexpr std::uint8_t kReadyPing = 1;
  static constexpr std::uint8_t kReadyPong = 2;

  alignas(32) T dma_buffer_[kTotalSize]{};
  std::size_t sim_write_pos_{0};
  alignas(64) std::atomic<std::uint8_t> ready_state_{kReadyNone};
  std::atomic<std::uint32_t> sequence_{0};
  std::atomic<std::size_t> ht_isr_count_{0};
  std::atomic<std::size_t> tc_isr_count_{0};
  std::atomic<std::size_t> overrun_count_{0};
};

}  // namespace edsp

#endif  // EDSP_RING_BUFFER_HPP
