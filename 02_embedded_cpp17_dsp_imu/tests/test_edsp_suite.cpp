#include <pthread.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "edsp/biquad_cascade.hpp"
#include "edsp/dual_imu_kinematics.hpp"
#include "edsp/fir_filter.hpp"
#include "edsp/ring_buffer.hpp"

// ============================================================================
// Global operator new/delete Audit Hook (Active in Non-ASan Builds)
// ============================================================================
#if !defined(__SANITIZE_ADDRESS__) && \
    !(defined(__has_feature) && __has_feature(address_sanitizer))
#define EDSP_ENABLE_NEW_HOOK 1
#else
#define EDSP_ENABLE_NEW_HOOK 0
#endif

namespace {

std::atomic<bool> g_heap_audit_active{false};
std::atomic<std::size_t> g_heap_alloc_count{0};
std::atomic<std::size_t> g_heap_alloc_bytes{0};

#if EDSP_ENABLE_NEW_HOOK
void record_alloc(std::size_t sz) noexcept {
  if (g_heap_audit_active.load(std::memory_order_relaxed)) {
    g_heap_alloc_count.fetch_add(1, std::memory_order_relaxed);
    g_heap_alloc_bytes.fetch_add(sz, std::memory_order_relaxed);
  }
}
#endif

}  // namespace

#if EDSP_ENABLE_NEW_HOOK

void* operator new(std::size_t size) {
  record_alloc(size);
  void* ptr = std::malloc(size == 0 ? 1 : size);
  if (ptr == nullptr) {
    std::abort();
  }
  return ptr;
}

void* operator new[](std::size_t size) {
  record_alloc(size);
  void* ptr = std::malloc(size == 0 ? 1 : size);
  if (ptr == nullptr) {
    std::abort();
  }
  return ptr;
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  record_alloc(size);
  return std::malloc(size == 0 ? 1 : size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
  record_alloc(size);
  return std::malloc(size == 0 ? 1 : size);
}

void* operator new(std::size_t size, std::align_val_t al) {
  record_alloc(size);
  std::size_t alignment = static_cast<std::size_t>(al);
  if (alignment < sizeof(void*)) {
    alignment = sizeof(void*);
  }
  void* ptr = nullptr;
  if (posix_memalign(&ptr, alignment, size == 0 ? alignment : size) != 0) {
    std::abort();
  }
  return ptr;
}

void* operator new[](std::size_t size, std::align_val_t al) {
  return ::operator new(size, al);
}

void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
  std::free(ptr);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
  std::free(ptr);
}

#endif  // EDSP_ENABLE_NEW_HOOK

// ============================================================================
// Test Infrastructure & Deterministic Math Helpers
// ============================================================================
namespace {

constexpr double kPi = 3.14159265358979323846;

int g_failed_assertions = 0;

void check_cond(bool cond, const char* desc, int line) {
  if (!cond) {
    std::printf("  [FAIL] Line %d: %s\n", line, desc);
    ++g_failed_assertions;
  }
}

#define CHECK(expr) check_cond((expr), #expr, __LINE__)

struct DeterministicRng {
  std::uint32_t state{0x9E3779B9U};

  std::uint32_t next_u32() noexcept {
    std::uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
  }

  float uniform01() noexcept {
    return static_cast<float>((next_u32() & 0x00FFFFFFU) + 1U) / 16777217.0f;
  }

  float gaussian(float stddev) noexcept {
    const float u1 = uniform01();
    const float u2 = uniform01();
    const float mag = std::sqrt(-2.0f * std::log(u1));
    return stddev * mag * std::cos(static_cast<float>(2.0 * kPi) * u2);
  }
};

template <typename FilterT>
double measure_gain_db(FilterT& filter,
                       double fs,
                       double freq_hz,
                       std::size_t warmup_samples,
                       std::size_t measure_samples) {
  filter.reset();
  const double w = 2.0 * kPi * freq_hz / fs;
  double in_sq = 0.0;
  double out_sq = 0.0;
  const std::size_t total = warmup_samples + measure_samples;
  for (std::size_t n = 0; n < total; ++n) {
    const float x = static_cast<float>(std::sin(w * static_cast<double>(n)));
    const float y = filter.process(x);
    if (n >= warmup_samples) {
      in_sq += static_cast<double>(x) * static_cast<double>(x);
      out_sq += static_cast<double>(y) * static_cast<double>(y);
    }
  }
  const double rms_in = std::sqrt(in_sq / static_cast<double>(measure_samples));
  const double rms_out = std::sqrt(out_sq / static_cast<double>(measure_samples));
  if (rms_out <= 1e-12) {
    return -240.0;
  }
  return 20.0 * std::log10(rms_out / rms_in);
}

double compute_pearson_r(const double* a,
                         const double* b,
                         std::size_t n) noexcept {
  double mean_a = 0.0;
  double mean_b = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    mean_a += a[i];
    mean_b += b[i];
  }
  mean_a /= static_cast<double>(n);
  mean_b /= static_cast<double>(n);

  double cov = 0.0;
  double var_a = 0.0;
  double var_b = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double da = a[i] - mean_a;
    const double db = b[i] - mean_b;
    cov += da * db;
    var_a += da * da;
    var_b += db * db;
  }
  if (var_a <= 1e-18 || var_b <= 1e-18) {
    return 0.0;
  }
  return cov / std::sqrt(var_a * var_b);
}

template <typename T>
inline void do_not_optimize(const T& val) noexcept {
  volatile T sink = val;
  (void)sink;
}

// ============================================================================
// TEST 1: Zero Heap Allocation Audit
// ============================================================================
void test_1_zero_heap_audit() {
  std::printf("\n[TEST 1] Zero Heap Allocation Audit\n");

#if EDSP_ENABLE_NEW_HOOK
  // Sanity-check that our global operator new hook is genuinely active.
  g_heap_alloc_count.store(0, std::memory_order_relaxed);
  g_heap_alloc_bytes.store(0, std::memory_order_relaxed);
  g_heap_audit_active.store(true, std::memory_order_seq_cst);
  char* volatile probe = new char[16];
  g_heap_audit_active.store(false, std::memory_order_seq_cst);
  const std::size_t hook_probe_count =
      g_heap_alloc_count.load(std::memory_order_relaxed);
  delete[] probe;
  CHECK(hook_probe_count == 1);
#endif

  g_heap_alloc_count.store(0, std::memory_order_relaxed);
  g_heap_alloc_bytes.store(0, std::memory_order_relaxed);
  g_heap_audit_active.store(true, std::memory_order_seq_cst);

  // Exercise EVERY library component: construction, filter design, and runtime calls.
  edsp::RingBuffer<float, 256> rb;
  edsp::PingPongDmaBuffer<float, 64> dma;
  auto notch = edsp::design_notch_2nd_order(1000.0f, 50.0f, 20.0f);
  auto lp4 = edsp::design_butterworth_lowpass_4th_order(1000.0f, 100.0f);
  auto hp4 = edsp::design_butterworth_highpass_4th_order(1000.0f, 20.0f);
  auto bp4 = edsp::design_butterworth_bandpass_4th_order(1000.0f, 20.0f, 150.0f);
  edsp::BiquadQ15 bq15(lp4.section_coeffs(0));
  edsp::BiquadCascadeQ15<2> bqc15;
  bqc15.set_section_from_float(0, lp4.section_coeffs(0));
  bqc15.set_section_from_float(1, lp4.section_coeffs(1));
  auto fir_lp = edsp::design_lowpass_fir<65>(8000.0f, 700.0f);
  auto fir_bp = edsp::design_bandpass_fir<65>(1000.0f, 20.0f, 150.0f);
  edsp::ImuPacketParser parser;
  edsp::DualImuKneeEstimator knee(0.005f, 0.985f, 1.0f);

  float acc = 0.0f;
  std::int32_t acc_q15 = 0;
  std::uint8_t pkt[edsp::ImuPacketParser::kPacketSize]{};
  edsp::DualImuFrame tx{};
  edsp::DualImuFrame rx{};

  for (int i = 0; i < 512; ++i) {
    const float s = 0.5f * std::sin(0.1f * static_cast<float>(i));
    rb.push(s);
    float popped = 0.0f;
    rb.pop(popped);

    if (dma.dma_push_sample_sim(popped)) {
      edsp::PingPongDmaBuffer<float, 64>::BlockView view{};
      if (dma.acquire_ready_block(view)) {
        for (std::size_t k = 0; k < view.length; ++k) {
          float v = notch.process(view.data[k]);
          v = lp4.process(v);
          v = hp4.process(v);
          v = bp4.process(v);
          v = fir_lp.process(v);
          v = fir_bp.process(v);
          acc += v;
          const std::int16_t qin = edsp::float_to_q15(view.data[k]);
          acc_q15 += bq15.process(qin) + bqc15.process(qin);
        }
      }
    }

    tx.seq = static_cast<std::uint16_t>(i);
    tx.timestamp_us = static_cast<std::uint32_t>(i * 5000);
    tx.thigh.az = 1.0f;
    tx.shank.az = 1.0f;
    edsp::ImuPacketParser::encode(tx, pkt);
    for (std::size_t b = 0; b < edsp::ImuPacketParser::kPacketSize; ++b) {
      if (parser.feed_byte(pkt[b], rx)) {
        const auto st = knee.update(rx);
        acc += st.knee_flexion_deg;
      }
    }
  }

  g_heap_audit_active.store(false, std::memory_order_seq_cst);
  do_not_optimize(acc);
  do_not_optimize(acc_q15);

  const std::size_t allocs = g_heap_alloc_count.load(std::memory_order_relaxed);
  const std::size_t bytes = g_heap_alloc_bytes.load(std::memory_order_relaxed);

#if EDSP_ENABLE_NEW_HOOK
  std::printf("  operator new interceptor : ACTIVE (self-check probe = 1 alloc)\n");
  std::printf("  Runtime DSP/DMA/IMU calls: alloc_count = %zu, alloc_bytes = %zu\n",
              allocs, bytes);
  CHECK(allocs == 0);
  CHECK(bytes == 0);
#else
  (void)bytes;
  std::printf(
      "  ASan build active        : custom operator new hook deferred to -O2 "
      "build (alloc_count = %zu, ASan memory audit active)\n",
      allocs);
  CHECK(allocs == 0);
#endif
}

// ============================================================================
// TEST 2: SPSC RingBuffer (Single + Multi-Threaded) & Ping-Pong DMA Integrity
// ============================================================================
struct SpscThreadCtx {
  edsp::RingBuffer<std::uint32_t, 256>* rb{nullptr};
  std::uint32_t total_items{0};
  std::uint64_t checksum_out{0};
  std::size_t order_errors{0};
};

void* spsc_producer_thread(void* arg) {
  auto* ctx = static_cast<SpscThreadCtx*>(arg);
  for (std::uint32_t i = 0; i < ctx->total_items; ++i) {
    while (!ctx->rb->push(i)) {
      // Spin until consumer frees a slot.
    }
  }
  return nullptr;
}

void* spsc_consumer_thread(void* arg) {
  auto* ctx = static_cast<SpscThreadCtx*>(arg);
  std::uint64_t sum = 0;
  std::size_t errs = 0;
  for (std::uint32_t expected = 0; expected < ctx->total_items; ++expected) {
    std::uint32_t val = 0;
    while (!ctx->rb->pop(val)) {
      // Spin until producer publishes next item.
    }
    if (val != expected) {
      ++errs;
    }
    sum += val;
  }
  ctx->checksum_out = sum;
  ctx->order_errors = errs;
  return nullptr;
}

void test_2_ring_buffer_and_dma() {
  std::printf("\n[TEST 2] SPSC RingBuffer & Ping-Pong DMA Integrity\n");

  // 2a. Block push/pop streaming across 100,000 samples (with wraparound).
  constexpr std::uint32_t kTotalSamples = 100000;
  edsp::RingBuffer<std::uint32_t, 256> rb;
  std::uint32_t tx_blk[37]{};
  std::uint32_t rx_blk[37]{};
  std::uint32_t produced = 0;
  std::uint32_t consumed = 0;
  std::size_t block_mismatches = 0;

  while (consumed < kTotalSamples) {
    const std::uint32_t rem = kTotalSamples - produced;
    const std::size_t chunk = (rem > 37) ? 37 : rem;
    for (std::size_t i = 0; i < chunk; ++i) {
      tx_blk[i] = produced + static_cast<std::uint32_t>(i);
    }
    if (chunk > 0) {
      const std::size_t pushed = rb.push_block(tx_blk, chunk);
      CHECK(pushed == chunk);
      produced += static_cast<std::uint32_t>(pushed);
    }
    const std::size_t popped = rb.pop_block(rx_blk, 37);
    for (std::size_t i = 0; i < popped; ++i) {
      if (rx_blk[i] != consumed) {
        ++block_mismatches;
      }
      ++consumed;
    }
  }
  CHECK(block_mismatches == 0);
  CHECK(rb.empty());
  CHECK(rb.overrun_count() == 0);

  // 2b. Overrun counter verification.
  rb.reset();
  for (std::uint32_t i = 0; i < 256; ++i) {
    CHECK(rb.push(i));
  }
  CHECK(rb.full());
  for (std::uint32_t i = 0; i < 50; ++i) {
    CHECK(!rb.push(9999U + i));
  }
  CHECK(rb.overrun_count() == 50);
  std::uint32_t first_val = 0;
  CHECK(rb.pop(first_val) && first_val == 0);

  // 2c. True concurrent 2-thread SPSC lock-free stress test (100,000 samples).
  rb.reset();
  SpscThreadCtx ctx{};
  ctx.rb = &rb;
  ctx.total_items = kTotalSamples;
  pthread_t prod_tid{};
  pthread_t cons_tid{};
  CHECK(pthread_create(&prod_tid, nullptr, spsc_producer_thread, &ctx) == 0);
  CHECK(pthread_create(&cons_tid, nullptr, spsc_consumer_thread, &ctx) == 0);
  CHECK(pthread_join(prod_tid, nullptr) == 0);
  CHECK(pthread_join(cons_tid, nullptr) == 0);
  const std::uint64_t expected_sum =
      static_cast<std::uint64_t>(kTotalSamples) * (kTotalSamples - 1ULL) / 2ULL;
  CHECK(ctx.order_errors == 0);
  CHECK(ctx.checksum_out == expected_sum);

  // 2d. PingPongDmaBuffer<uint32_t, 128>: 100,096 samples (782 half-blocks).
  constexpr std::size_t kHalf = 128;
  constexpr std::size_t kDmaBlocks = 782;  // 782 * 128 = 100,096 samples
  constexpr std::size_t kDmaSamples = kDmaBlocks * kHalf;
  edsp::PingPongDmaBuffer<std::uint32_t, kHalf> dma;
  std::size_t dma_mismatches = 0;
  std::size_t dma_consumed = 0;
  std::size_t half_alternation_errors = 0;
  edsp::PingPongDmaBuffer<std::uint32_t, kHalf>::Half expected_half =
      edsp::PingPongDmaBuffer<std::uint32_t, kHalf>::Half::Ping;

  for (std::uint32_t s = 0; s < kDmaSamples; ++s) {
    if (dma.dma_push_sample_sim(s)) {
      edsp::PingPongDmaBuffer<std::uint32_t, kHalf>::BlockView view{};
      CHECK(dma.acquire_ready_block(view));
      if (view.half != expected_half) {
        ++half_alternation_errors;
      }
      expected_half =
          (expected_half ==
           edsp::PingPongDmaBuffer<std::uint32_t, kHalf>::Half::Ping)
              ? edsp::PingPongDmaBuffer<std::uint32_t, kHalf>::Half::Pong
              : edsp::PingPongDmaBuffer<std::uint32_t, kHalf>::Half::Ping;

      for (std::size_t k = 0; k < view.length; ++k) {
        if (view.data[k] != static_cast<std::uint32_t>(dma_consumed)) {
          ++dma_mismatches;
        }
        ++dma_consumed;
      }
    }
  }
  CHECK(dma_consumed == kDmaSamples);
  CHECK(dma_mismatches == 0);
  CHECK(half_alternation_errors == 0);
  CHECK(dma.ht_isr_count() == kDmaBlocks / 2);
  CHECK(dma.tc_isr_count() == kDmaBlocks / 2);
  CHECK(dma.overrun_count() == 0);

  // 2e. Deliberate DMA overrun check (consumer skips reading Ping before TC fires).
  dma.reset();
  for (std::uint32_t s = 0; s < 2 * kHalf; ++s) {
    dma.dma_push_sample_sim(s);
  }
  CHECK(dma.overrun_count() == 1);

  std::printf(
      "  RingBuffer block stream  : %u samples, mismatches = %zu, overruns = 0\n",
      kTotalSamples, block_mismatches);
  std::printf(
      "  RingBuffer overrun test  : 50 excess pushes -> overrun_count = 50\n");
  std::printf(
      "  RingBuffer 2-thread SPSC : %u samples, order_errors = %zu, checksum OK\n",
      kTotalSamples, ctx.order_errors);
  std::printf(
      "  PingPongDmaBuffer<128>   : %zu samples (%zu HT + %zu TC), mismatches = "
      "%zu, alt_errors = %zu, overrun_detect = OK\n",
      dma_consumed, kDmaBlocks / 2, kDmaBlocks / 2, dma_mismatches,
      half_alternation_errors);
}

// ============================================================================
// TEST 3: 50 Hz Notch, 4th-Order Butterworth (LP & BP), and 65-Tap FIR Sweep
// ============================================================================
void test_3_frequency_response() {
  std::printf(
      "\n[TEST 3] Frequency Response Sweep (Notch, Butterworth 4th, 65-Tap FIR)\n");

  // 3a. 50 Hz Notch (fs = 1000 Hz, Q = 20)
  auto notch = edsp::design_notch_2nd_order(1000.0f, 50.0f, 20.0f);
  const double n_10 = measure_gain_db(notch, 1000.0, 10.0, 4000, 2000);
  const double n_25 = measure_gain_db(notch, 1000.0, 25.0, 4000, 2000);
  const double n_50 = measure_gain_db(notch, 1000.0, 50.0, 4000, 2000);
  const double n_100 = measure_gain_db(notch, 1000.0, 100.0, 4000, 2000);
  const double n_200 = measure_gain_db(notch, 1000.0, 200.0, 4000, 2000);

  std::printf(
      "  50Hz Notch (fs=1kHz, Q=20): 10Hz=%+.3f dB | 25Hz=%+.3f dB | "
      "50Hz=%+.2f dB (atten %.2f dB) | 100Hz=%+.3f dB | 200Hz=%+.3f dB\n",
      n_10, n_25, n_50, -n_50, n_100, n_200);
  CHECK(-n_50 > 40.0);
  CHECK(std::fabs(n_10) < 0.15);
  CHECK(std::fabs(n_200) < 0.15);

  // 3b. 4th-Order Butterworth Lowpass (fs = 1000 Hz, fc = 100 Hz)
  auto lp4 = edsp::design_butterworth_lowpass_4th_order(1000.0f, 100.0f);
  const double lp_10 = measure_gain_db(lp4, 1000.0, 10.0, 1000, 2000);
  const double lp_50 = measure_gain_db(lp4, 1000.0, 50.0, 1000, 2000);
  const double lp_100 = measure_gain_db(lp4, 1000.0, 100.0, 1000, 2000);
  const double lp_300 = measure_gain_db(lp4, 1000.0, 300.0, 1000, 2000);
  const double lp_400 = measure_gain_db(lp4, 1000.0, 400.0, 1000, 2000);

  std::printf(
      "  4th-Order Butter LP (100Hz): 10Hz=%+.3f dB | 50Hz=%+.3f dB | "
      "100Hz=%+.3f dB | 300Hz=%+.2f dB | 400Hz=%+.2f dB\n",
      lp_10, lp_50, lp_100, lp_300, lp_400);
  CHECK(std::fabs(lp_10) < 0.05);
  CHECK(std::fabs(lp_50) < 0.05);
  CHECK(std::fabs(lp_100 - (-3.0103)) < 0.05);
  CHECK(-lp_300 > 38.0);
  CHECK(-lp_400 > 55.0);

  // 3c. 4th-Order Butterworth Bandpass (fs = 1000 Hz, 20 - 150 Hz)
  auto bp4 = edsp::design_butterworth_bandpass_4th_order(1000.0f, 20.0f, 150.0f);
  const double bp_2 = measure_gain_db(bp4, 1000.0, 2.0, 2000, 2000);
  const double bp_20 = measure_gain_db(bp4, 1000.0, 20.0, 2000, 2000);
  const double bp_55 = measure_gain_db(bp4, 1000.0, 55.0, 2000, 2000);
  const double bp_150 = measure_gain_db(bp4, 1000.0, 150.0, 2000, 2000);
  const double bp_350 = measure_gain_db(bp4, 1000.0, 350.0, 2000, 2000);
  const double bp_400 = measure_gain_db(bp4, 1000.0, 400.0, 2000, 2000);

  std::printf(
      "  4th-Order Butter BP (20-150Hz): 2Hz=%+.2f dB | 20Hz=%+.3f dB | "
      "55Hz=%+.3f dB | 150Hz=%+.3f dB | 350Hz=%+.2f dB | 400Hz=%+.2f dB\n",
      bp_2, bp_20, bp_55, bp_150, bp_350, bp_400);
  CHECK(std::fabs(bp_55) < 0.05);
  CHECK(std::fabs(bp_20 - (-3.0103)) < 0.08);
  CHECK(std::fabs(bp_150 - (-3.0103)) < 0.08);
  CHECK(-bp_2 > 35.0);
  CHECK(-bp_350 > 25.0);
  CHECK(-bp_400 > 33.0);

  // 3d. 65-Tap Windowed-Sinc FIR Lowpass (fs = 8000 Hz, fc = 700 Hz, Blackman-Harris)
  auto fir65 = edsp::design_lowpass_fir<65>(8000.0f, 700.0f,
                                            edsp::FirWindow::BlackmanHarris);
  const double fir_200 = measure_gain_db(fir65, 8000.0, 200.0, 256, 4000);
  const double fir_300 = measure_gain_db(fir65, 8000.0, 300.0, 256, 4000);
  const double fir_700 = measure_gain_db(fir65, 8000.0, 700.0, 256, 4000);
  const double fir_1100 = measure_gain_db(fir65, 8000.0, 1100.0, 256, 4000);
  const double fir_2000 = measure_gain_db(fir65, 8000.0, 2000.0, 256, 4000);

  std::printf(
      "  65-Tap FIR LP (fs=8kHz, fc=700Hz, Blackman-Harris): 200Hz=%+.4f dB | "
      "300Hz=%+.4f dB | 700Hz=%+.2f dB | 1100Hz=%+.2f dB (atten %.2f dB) | "
      "2000Hz=%+.2f dB\n",
      fir_200, fir_300, fir_700, fir_1100, -fir_1100, fir_2000);
  CHECK(std::fabs(fir_200) < 0.05);
  CHECK(std::fabs(fir_300) < 0.05);
  CHECK(-fir_1100 > 60.0);
  CHECK(-fir_2000 > 80.0);
}

// ============================================================================
// TEST 4: Q15 Fixed-Point vs FP32 Biquad Accuracy (SNR, RMSE, Pearson r)
// ============================================================================
void test_4_q15_vs_fp32() {
  std::printf("\n[TEST 4] Q15 Fixed-Point vs FP32 Biquad Accuracy\n");

  constexpr float kFs = 200.0f;
  constexpr float kFc = 25.0f;
  constexpr std::size_t kTotal = 2000;
  constexpr std::size_t kWarmup = 100;
  constexpr std::size_t kEval = kTotal - kWarmup;

  // 4a. Single 2nd-order Butterworth LP (fs=200 Hz, fc=25 Hz)
  auto fp_2nd = edsp::design_butterworth_lowpass_2nd_order(kFs, kFc);
  edsp::BiquadQ15 q15_2nd(fp_2nd.section_coeffs(0));

  // 4b. Cascaded 4th-order Butterworth LP (fs=200 Hz, fc=25 Hz)
  auto fp_4th = edsp::design_butterworth_lowpass_4th_order(kFs, kFc);
  edsp::BiquadCascadeQ15<2> q15_4th;
  q15_4th.set_section_from_float(0, fp_4th.section_coeffs(0));
  q15_4th.set_section_from_float(1, fp_4th.section_coeffs(1));

  static double ref_2nd[kEval]{};
  static double tst_2nd[kEval]{};
  static double ref_4th[kEval]{};
  static double tst_4th[kEval]{};

  double sig2_p = 0.0, err2_p = 0.0, max_err2 = 0.0;
  double sig4_p = 0.0, err4_p = 0.0, max_err4 = 0.0;

  for (std::size_t n = 0; n < kTotal; ++n) {
    const double t = static_cast<double>(n) / static_cast<double>(kFs);
    const float x = static_cast<float>(
        0.35 * std::sin(2.0 * kPi * 2.0 * t) +
        0.20 * std::sin(2.0 * kPi * 8.0 * t) +
        0.12 * std::sin(2.0 * kPi * 18.0 * t) +
        0.10 * std::sin(2.0 * kPi * 55.0 * t));
    const std::int16_t x_q15 = edsp::float_to_q15(x);

    const float y2_fp = fp_2nd.process(x);
    const float y2_q = edsp::q15_to_float(q15_2nd.process(x_q15));

    const float y4_fp = fp_4th.process(x);
    const float y4_q = edsp::q15_to_float(q15_4th.process(x_q15));

    if (n >= kWarmup) {
      const std::size_t idx = n - kWarmup;
      ref_2nd[idx] = static_cast<double>(y2_fp);
      tst_2nd[idx] = static_cast<double>(y2_q);
      const double e2 = ref_2nd[idx] - tst_2nd[idx];
      sig2_p += ref_2nd[idx] * ref_2nd[idx];
      err2_p += e2 * e2;
      if (std::fabs(e2) > max_err2) max_err2 = std::fabs(e2);

      ref_4th[idx] = static_cast<double>(y4_fp);
      tst_4th[idx] = static_cast<double>(y4_q);
      const double e4 = ref_4th[idx] - tst_4th[idx];
      sig4_p += ref_4th[idx] * ref_4th[idx];
      err4_p += e4 * e4;
      if (std::fabs(e4) > max_err4) max_err4 = std::fabs(e4);
    }
  }

  const double r_2nd = compute_pearson_r(ref_2nd, tst_2nd, kEval);
  const double rmse_2nd = std::sqrt(err2_p / static_cast<double>(kEval));
  const double snr_2nd = 10.0 * std::log10(sig2_p / err2_p);

  const double r_4th = compute_pearson_r(ref_4th, tst_4th, kEval);
  const double rmse_4th = std::sqrt(err4_p / static_cast<double>(kEval));
  const double snr_4th = 10.0 * std::log10(sig4_p / err4_p);

  std::printf(
      "  2nd-Order Butter LP Q15 vs FP32: r = %.6f | RMSE = %.6f (%.2f LSB) | "
      "MaxErr = %.6f | SNR = %.2f dB\n",
      r_2nd, rmse_2nd, rmse_2nd * 32768.0, max_err2, snr_2nd);
  std::printf(
      "  4th-Order Butter LP Q15 vs FP32: r = %.6f | RMSE = %.6f (%.2f LSB) | "
      "MaxErr = %.6f | SNR = %.2f dB\n",
      r_4th, rmse_4th, rmse_4th * 32768.0, max_err4, snr_4th);

  CHECK(r_2nd > 0.9999);
  CHECK(snr_2nd > 55.0);
  CHECK(r_4th > 0.9999);
  CHECK(snr_4th > 50.0);
}

// ============================================================================
// TEST 5: Binary Dual-IMU Framing & CRC-16/CCITT Integrity
// ============================================================================
void test_5_imu_framing_and_crc() {
  std::printf("\n[TEST 5] Dual-IMU Binary Framing & CRC-16/CCITT Integrity\n");

  // 5a. Standard CRC-16/CCITT-FALSE vector check: "123456789" -> 0x29B1.
  const std::uint8_t check_vec[9] = {'1', '2', '3', '4', '5',
                                     '6', '7', '8', '9'};
  const std::uint16_t crc_check = edsp::crc16_ccitt(check_vec, 9);
  CHECK(crc_check == 0x29B1U);

  // 5b. 1,000 valid 12-channel packets with noisy junk prefixes & 0xAA 0xAA 0x55 edge cases.
  edsp::ImuPacketParser parser;
  DeterministicRng rng{0xCAFEBABEU};
  std::uint8_t pkt[edsp::ImuPacketParser::kPacketSize]{};

  constexpr std::size_t kValidCount = 1000;
  std::size_t exact_matches = 0;

  for (std::size_t i = 0; i < kValidCount; ++i) {
    edsp::DualImuFrame tx{};
    tx.seq = static_cast<std::uint16_t>(i);
    tx.timestamp_us = static_cast<std::uint32_t>(i * 5000U + 1234U);
    tx.thigh.ax = rng.gaussian(1.0f);
    tx.thigh.ay = rng.gaussian(1.0f);
    tx.thigh.az = rng.gaussian(1.0f);
    tx.thigh.gx = rng.gaussian(50.0f);
    tx.thigh.gy = rng.gaussian(50.0f);
    tx.thigh.gz = rng.gaussian(50.0f);
    tx.shank.ax = rng.gaussian(1.0f);
    tx.shank.ay = rng.gaussian(1.0f);
    tx.shank.az = rng.gaussian(1.0f);
    tx.shank.gx = rng.gaussian(50.0f);
    tx.shank.gy = rng.gaussian(50.0f);
    tx.shank.gz = rng.gaussian(50.0f);

    edsp::ImuPacketParser::encode(tx, pkt);

    // Prepend tricky junk bytes including consecutive 0xAA before valid sync header.
    edsp::DualImuFrame rx{};
    const std::uint8_t junk[4] = {0x00U, 0xFFU, 0xAAU, 0xAAU};
    for (std::size_t j = 0; j < 4; ++j) {
      CHECK(!parser.feed_byte(junk[j], rx));
    }

    bool got_frame = false;
    for (std::size_t b = 0; b < edsp::ImuPacketParser::kPacketSize; ++b) {
      if (parser.feed_byte(pkt[b], rx)) {
        got_frame = true;
      }
    }
    auto fbits_eq = [](float a, float b) noexcept -> bool {
      return std::memcmp(&a, &b, sizeof(float)) == 0;
    };
    const bool fields_match =
        rx.seq == tx.seq && rx.timestamp_us == tx.timestamp_us &&
        fbits_eq(rx.thigh.ax, tx.thigh.ax) && fbits_eq(rx.thigh.ay, tx.thigh.ay) &&
        fbits_eq(rx.thigh.az, tx.thigh.az) && fbits_eq(rx.thigh.gx, tx.thigh.gx) &&
        fbits_eq(rx.thigh.gy, tx.thigh.gy) && fbits_eq(rx.thigh.gz, tx.thigh.gz) &&
        fbits_eq(rx.shank.ax, tx.shank.ax) && fbits_eq(rx.shank.ay, tx.shank.ay) &&
        fbits_eq(rx.shank.az, tx.shank.az) && fbits_eq(rx.shank.gx, tx.shank.gx) &&
        fbits_eq(rx.shank.gy, tx.shank.gy) && fbits_eq(rx.shank.gz, tx.shank.gz);
    if (got_frame && fields_match) {
      ++exact_matches;
    }
  }
  CHECK(exact_matches == kValidCount);
  CHECK(parser.valid_packet_count() == kValidCount);
  CHECK(parser.crc_error_count() == 0);

  // 5c. 1,000 corrupted packets (single-bit flips across all payload/meta/CRC bytes + burst flips).
  parser.reset();
  constexpr std::size_t kCorruptCount = 1000;
  std::size_t false_accepts = 0;
  for (std::size_t i = 0; i < kCorruptCount; ++i) {
    edsp::DualImuFrame tx{};
    tx.seq = static_cast<std::uint16_t>(i);
    tx.timestamp_us = static_cast<std::uint32_t>(i * 5000U);
    tx.thigh.ax = 0.25f * static_cast<float>(i % 7);
    tx.shank.az = 1.0f;
    edsp::ImuPacketParser::encode(tx, pkt);

    // Flip 1 bit in bytes [2 .. kPacketSize-1], plus burst flip on every 5th packet.
    const std::size_t byte_idx = 2 + (i % (edsp::ImuPacketParser::kPacketSize - 2));
    const std::uint8_t bit_mask = static_cast<std::uint8_t>(1U << (i % 8));
    pkt[byte_idx] ^= bit_mask;
    if ((i % 5) == 0 && (byte_idx + 1) < edsp::ImuPacketParser::kPacketSize) {
      pkt[byte_idx + 1] ^= 0x5AU;
    }

    edsp::DualImuFrame rx{};
    for (std::size_t b = 0; b < edsp::ImuPacketParser::kPacketSize; ++b) {
      if (parser.feed_byte(pkt[b], rx)) {
        ++false_accepts;
      }
    }
  }
  CHECK(false_accepts == 0);
  CHECK(parser.crc_error_count() == kCorruptCount);

  std::printf("  CRC-16/CCITT(\"123456789\"): 0x%04X (expected 0x29B1)\n",
              crc_check);
  std::printf(
      "  Valid 12-ch packets      : %zu / %zu bit-exact decoded (with 0xAA "
      "resync stress)\n",
      exact_matches, kValidCount);
  std::printf(
      "  Corrupted packets        : %zu / %zu rejected (100.00%%), false_accepts = %zu\n",
      parser.crc_error_count(), kCorruptCount, false_accepts);
}

// ============================================================================
// TEST 6: Dual-IMU Knee Flexion Angle Estimation (0-90 deg Squat Trajectory)
// ============================================================================
void test_6_dual_imu_knee_estimation() {
  std::printf("\n[TEST 6] Dual-IMU Knee Flexion Estimation (0-90 deg Squat)\n");

  constexpr double kFs = 200.0;
  constexpr float kDt = static_cast<float>(1.0 / kFs);
  constexpr std::size_t kSamples = 4000;  // 20 seconds @ 200 Hz (5 squat reps)
  constexpr std::size_t kSteadyStart = 600;  // t >= 3.0 s

  constexpr double kSquatFreq = 0.25;  // 4 s per squat rep
  constexpr double kThighPeak = -65.0;
  constexpr double kShankPeak = 25.0;
  constexpr float kThighBias = 1.8f;   // deg/s uncalibrated bias
  constexpr float kShankBias = -1.5f;  // deg/s uncalibrated bias

  edsp::DualImuKneeEstimator estimator(kDt, 0.985f, 1.0f);
  DeterministicRng rng{0xBEEF2026U};

  static double true_knee_arr[kSamples]{};
  static double est_knee_arr[kSamples]{};

  double acc_sq_err = 0.0;
  double gyro_sq_err = 0.0;
  double est_sq_err_all = 0.0;
  double est_sq_err_ss = 0.0;
  double max_abs_err_ss = 0.0;

  double gyro_only_thigh = 0.0;
  double gyro_only_shank = 0.0;
  double final_gyro_drift = 0.0;

  for (std::size_t n = 0; n < kSamples; ++n) {
    const double t = static_cast<double>(n) / kFs;
    const double p = 0.5 * (1.0 - std::cos(2.0 * kPi * kSquatFreq * t));
    const double dp_dt =
        0.5 * (2.0 * kPi * kSquatFreq) * std::sin(2.0 * kPi * kSquatFreq * t);

    // Common-mode whole-body sway (+/- 5 deg) that must cancel in relative knee angle.
    const double sway = 5.0 * std::sin(2.0 * kPi * 0.125 * t);
    const double sway_vel =
        5.0 * (2.0 * kPi * 0.125) * std::cos(2.0 * kPi * 0.125 * t);

    const double thigh_true = kThighPeak * p + sway;
    const double shank_true = kShankPeak * p + sway;
    const double thigh_vel = kThighPeak * dp_dt + sway_vel;
    const double shank_vel = kShankPeak * dp_dt + sway_vel;
    const double knee_true = shank_true - thigh_true;

    const double thigh_rad = thigh_true * (kPi / 180.0);
    const double shank_rad = shank_true * (kPi / 180.0);

    edsp::ImuSample6Axis thigh{};
    thigh.ax = static_cast<float>(-std::sin(thigh_rad)) + rng.gaussian(0.12f);
    thigh.ay = rng.gaussian(0.05f);
    thigh.az = static_cast<float>(std::cos(thigh_rad)) + rng.gaussian(0.12f);
    thigh.gx = rng.gaussian(0.5f);
    thigh.gy = static_cast<float>(thigh_vel) + kThighBias + rng.gaussian(0.5f);
    thigh.gz = rng.gaussian(0.5f);

    edsp::ImuSample6Axis shank{};
    shank.ax = static_cast<float>(-std::sin(shank_rad)) + rng.gaussian(0.12f);
    shank.ay = rng.gaussian(0.05f);
    shank.az = static_cast<float>(std::cos(shank_rad)) + rng.gaussian(0.12f);
    shank.gx = rng.gaussian(0.5f);
    shank.gy = static_cast<float>(shank_vel) + kShankBias + rng.gaussian(0.5f);
    shank.gz = rng.gaussian(0.5f);

    // Baseline 1: raw accelerometer-only angle
    const double acc_thigh =
        std::atan2(-static_cast<double>(thigh.ax), static_cast<double>(thigh.az)) *
        (180.0 / kPi);
    const double acc_shank =
        std::atan2(-static_cast<double>(shank.ax), static_cast<double>(shank.az)) *
        (180.0 / kPi);
    const double acc_knee = acc_shank - acc_thigh;
    const double acc_err = acc_knee - knee_true;
    acc_sq_err += acc_err * acc_err;

    // Baseline 2: raw uncalibrated gyro integration
    if (n > 0) {
      gyro_only_thigh += static_cast<double>(thigh.gy) * (1.0 / kFs);
      gyro_only_shank += static_cast<double>(shank.gy) * (1.0 / kFs);
    }
    const double gyro_knee = gyro_only_shank - gyro_only_thigh;
    const double gyro_err = gyro_knee - knee_true;
    gyro_sq_err += gyro_err * gyro_err;
    final_gyro_drift = std::fabs(gyro_err);

    // Estimator output
    const auto st = estimator.update(thigh, shank);
    const double est_knee = static_cast<double>(st.knee_flexion_deg);
    true_knee_arr[n] = knee_true;
    est_knee_arr[n] = est_knee;

    const double err = est_knee - knee_true;
    est_sq_err_all += err * err;
    if (n >= kSteadyStart) {
      est_sq_err_ss += err * err;
      if (std::fabs(err) > max_abs_err_ss) {
        max_abs_err_ss = std::fabs(err);
      }
    }
  }

  const double acc_rmse = std::sqrt(acc_sq_err / static_cast<double>(kSamples));
  const double gyro_rmse = std::sqrt(gyro_sq_err / static_cast<double>(kSamples));
  const double est_rmse_all =
      std::sqrt(est_sq_err_all / static_cast<double>(kSamples));
  const double est_rmse_ss = std::sqrt(
      est_sq_err_ss / static_cast<double>(kSamples - kSteadyStart));
  const double pearson_r =
      compute_pearson_r(true_knee_arr, est_knee_arr, kSamples);

  std::printf(
      "  Raw Accel-Only Baseline  : RMSE = %.3f deg (sigma_a = 0.12 g)\n",
      acc_rmse);
  std::printf(
      "  Raw Gyro-Only Baseline   : RMSE = %.3f deg, final drift = %.2f deg "
      "(biases +1.8/-1.5 deg/s)\n",
      gyro_rmse, final_gyro_drift);
  std::printf(
      "  DualImuKneeEstimator     : Full RMSE = %.3f deg | Steady-State RMSE "
      "(t>=3s) = %.3f deg | MaxErr(ss) = %.3f deg | Pearson r = %.6f\n",
      est_rmse_all, est_rmse_ss, max_abs_err_ss, pearson_r);
  std::printf(
      "  Converged Gyro Biases    : thigh = %+.3f deg/s (true +1.800) | shank = "
      "%+.3f deg/s (true -1.500)\n",
      static_cast<double>(estimator.thigh_filter().gyro_bias_dps()),
      static_cast<double>(estimator.shank_filter().gyro_bias_dps()));

  CHECK(est_rmse_all < 1.5);
  CHECK(est_rmse_ss < 1.0);
  CHECK(pearson_r > 0.999);
}

// ============================================================================
// TEST 7: Microbenchmarks (ns/sample and M samples/sec)
// ============================================================================
void test_7_microbenchmarks() {
  std::printf("\n[TEST 7] Real-Time DSP & IMU Microbenchmarks\n");

#if EDSP_ENABLE_NEW_HOOK
  constexpr std::size_t kItersBiquad = 5000000;
  constexpr std::size_t kItersFir = 2000000;
  constexpr std::size_t kItersImu = 2000000;
  constexpr std::size_t kItersPkt = 500000;
#else
  // Lighter iteration counts under ASan/UBSan so sanitizer pass finishes rapidly.
  constexpr std::size_t kItersBiquad = 500000;
  constexpr std::size_t kItersFir = 200000;
  constexpr std::size_t kItersImu = 200000;
  constexpr std::size_t kItersPkt = 100000;
#endif

  // 7a. 4th-order BiquadCascade<2> (DF2T FP32)
  {
    auto bq = edsp::design_butterworth_bandpass_4th_order(1000.0f, 20.0f, 150.0f);
    float acc = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kItersBiquad; ++i) {
      const float x = static_cast<float>((i & 63U) - 32U) * 0.01f;
      acc += bq.process(x);
    }
    const auto t1 = std::chrono::steady_clock::now();
    do_not_optimize(acc);
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double ns_per = ns / static_cast<double>(kItersBiquad);
    const double msps = 1000.0 / ns_per;
    std::printf(
        "  BiquadCascade<2> (4th-ord FP32) : %6.2f ns/sample | %6.2f M samples/sec (%zu iters)\n",
        ns_per, msps, kItersBiquad);
  }

  // 7b. 4th-order BiquadCascadeQ15<2> (DF1 Q15 fixed-point)
  {
    auto lp4 = edsp::design_butterworth_lowpass_4th_order(200.0f, 25.0f);
    edsp::BiquadCascadeQ15<2> bq15;
    bq15.set_section_from_float(0, lp4.section_coeffs(0));
    bq15.set_section_from_float(1, lp4.section_coeffs(1));
    std::int64_t acc = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kItersBiquad; ++i) {
      const std::int16_t x = static_cast<std::int16_t>(((i & 63U) - 32U) * 256);
      acc += bq15.process(x);
    }
    const auto t1 = std::chrono::steady_clock::now();
    do_not_optimize(acc);
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double ns_per = ns / static_cast<double>(kItersBiquad);
    const double msps = 1000.0 / ns_per;
    std::printf(
        "  BiquadCascadeQ15<2> (4th Q15)   : %6.2f ns/sample | %6.2f M samples/sec (%zu iters)\n",
        ns_per, msps, kItersBiquad);
  }

  // 7c. 65-Tap FirFilter<65> (Mirrored Circular Delay Line FP32)
  {
    auto fir = edsp::design_lowpass_fir<65>(8000.0f, 700.0f);
    float acc = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kItersFir; ++i) {
      const float x = static_cast<float>((i & 63U) - 32U) * 0.01f;
      acc += fir.process(x);
    }
    const auto t1 = std::chrono::steady_clock::now();
    do_not_optimize(acc);
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double ns_per = ns / static_cast<double>(kItersFir);
    const double msps = 1000.0 / ns_per;
    std::printf(
        "  FirFilter<65> (65-tap FP32)     : %6.2f ns/sample | %6.2f M samples/sec (%zu iters)\n",
        ns_per, msps, kItersFir);
  }

  // 7d. DualImuKneeEstimator::update (2x6-axis -> knee flexion + velocity)
  {
    edsp::DualImuKneeEstimator est(0.005f, 0.985f, 1.0f);
    edsp::DualImuFrame frame{};
    frame.thigh = {0.3f, 0.0f, 0.95f, 0.0f, -15.0f, 0.0f};
    frame.shank = {-0.2f, 0.0f, 0.98f, 0.0f, 10.0f, 0.0f};
    float acc = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kItersImu; ++i) {
      // Vary both thigh and shank inputs every iteration to prevent LICM hoisting.
      const float delta = 0.0005f * static_cast<float>(i & 31U);
      frame.thigh.ax = 0.30f + delta;
      frame.thigh.az = 0.95f - delta;
      frame.thigh.gy = -15.0f + delta * 10.0f;
      frame.shank.ax = -0.20f - delta;
      frame.shank.az = 0.98f - delta;
      frame.shank.gy = 10.0f - delta * 10.0f;
      const auto st = est.update(frame);
      acc += st.knee_flexion_deg + st.knee_velocity_dps;
    }
    const auto t1 = std::chrono::steady_clock::now();
    do_not_optimize(acc);
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double ns_per = ns / static_cast<double>(kItersImu);
    const double msps = 1000.0 / ns_per;
    std::printf(
        "  DualImuKneeEstimator::update    : %6.2f ns/frame  | %6.2f M frames/sec  (%zu iters)\n",
        ns_per, msps, kItersImu);
  }

  // 7e. ImuPacketParser (58-byte binary decode + CRC-16/CCITT check)
  {
    edsp::ImuPacketParser parser;
    edsp::DualImuFrame tx{};
    tx.seq = 42;
    tx.timestamp_us = 123456;
    tx.thigh = {0.1f, 0.2f, 0.98f, 1.0f, -2.0f, 0.5f};
    tx.shank = {-0.1f, 0.0f, 0.99f, 0.3f, 4.0f, -0.2f};
    std::uint8_t pkt[edsp::ImuPacketParser::kPacketSize]{};
    edsp::ImuPacketParser::encode(tx, pkt);

    edsp::DualImuFrame rx{};
    std::uint64_t seq_sum = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kItersPkt; ++i) {
      for (std::size_t b = 0; b < edsp::ImuPacketParser::kPacketSize; ++b) {
        if (parser.feed_byte(pkt[b], rx)) {
          seq_sum += rx.seq;
        }
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    do_not_optimize(seq_sum);
    CHECK(parser.valid_packet_count() == kItersPkt);
    const double ns = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    const double ns_per = ns / static_cast<double>(kItersPkt);
    const double mpkts = 1000.0 / ns_per;
    std::printf(
        "  ImuPacketParser (58B + CRC-16)  : %6.2f ns/packet | %6.2f M packets/sec (%zu iters)\n",
        ns_per, mpkts, kItersPkt);
  }
}

}  // namespace

int main() {
#if EDSP_ENABLE_NEW_HOOK
  std::printf("================================================================\n");
  std::printf(" EDSP Embedded C++17 Verification Suite (-O2, Zero-Alloc Audit)\n");
  std::printf("================================================================\n");
#else
  std::printf("================================================================\n");
  std::printf(" EDSP Embedded C++17 Verification Suite (ASan + UBSan Build)\n");
  std::printf("================================================================\n");
#endif

  test_1_zero_heap_audit();
  test_2_ring_buffer_and_dma();
  test_3_frequency_response();
  test_4_q15_vs_fp32();
  test_5_imu_framing_and_crc();
  test_6_dual_imu_knee_estimation();
  test_7_microbenchmarks();

  std::printf("\n================================================================\n");
  if (g_failed_assertions == 0) {
    std::printf(" ALL 7 TEST SUITES PASSED (0 failed assertions)\n");
  } else {
    std::printf(" SUITE FAILED (%d failed assertions)\n", g_failed_assertions);
  }
  std::printf("================================================================\n");
  return (g_failed_assertions == 0) ? 0 : 1;
}
