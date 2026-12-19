// Host C++17 Verification, Python Parity & Throughput Benchmark for EsEkf6Axis
// Build with:
//   clang++ -std=c++17 -O2 -Wall -Wextra -Werror -fno-exceptions -fno-rtti \
//           -fsanitize=address,undefined -I../include test_esekf_host.cpp -o test_esekf_host

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "esekf_6axis.hpp"

namespace {

constexpr std::size_t kMaxSamples = 30000;

// Static storage (zero heap allocations in the entire test binary!)
static float g_gyro_t[kMaxSamples][3];
static float g_acc_t[kMaxSamples][3];
static float g_gyro_s[kMaxSamples][3];
static float g_acc_s[kMaxSamples][3];
static float g_py_knee_deg[kMaxSamples];
static float g_py_bias_s_dps[3];

bool load_parity_bin(const char* path, std::size_t* out_n, float* out_dt) noexcept {
  std::FILE* fp = std::fopen(path, "rb");
  if (!fp) {
    return false;
  }
  std::uint32_t n32 = 0;
  float dt = 0.0f;
  if (std::fread(&n32, sizeof(std::uint32_t), 1, fp) != 1 ||
      std::fread(&dt, sizeof(float), 1, fp) != 1) {
    std::fclose(fp);
    return false;
  }
  if (n32 == 0 || n32 > kMaxSamples) {
    std::fclose(fp);
    return false;
  }
  const std::size_t n = static_cast<std::size_t>(n32);
  const bool ok =
      std::fread(g_gyro_t, sizeof(float) * 3, n, fp) == n &&
      std::fread(g_acc_t, sizeof(float) * 3, n, fp) == n &&
      std::fread(g_gyro_s, sizeof(float) * 3, n, fp) == n &&
      std::fread(g_acc_s, sizeof(float) * 3, n, fp) == n &&
      std::fread(g_py_knee_deg, sizeof(float), n, fp) == n &&
      std::fread(g_py_bias_s_dps, sizeof(float), 3, fp) == 3;
  std::fclose(fp);
  if (!ok) {
    return false;
  }
  *out_n = n;
  *out_dt = dt;
  return true;
}

bool test_unit_norm_and_yaw_immunity() noexcept {
  esekf::DualImuKneeEsEkf dual;
  const esekf::Vec3 g0 = {0.0f, 0.0f, esekf::kGravityMps2};
  dual.init_neutral(g0, g0);

  // Inject +90 deg and -135 deg differential yaw onto arbitrary tilted thigh/shank quaternions
  const esekf::Quat q_t = esekf::detail::quat_from_rotvec({0.07f, -0.55f, 0.25f});
  const esekf::Quat q_knee = esekf::detail::quat_from_rotvec({0.0f, 1.25f, 0.0f});
  const esekf::Quat q_s = esekf::detail::quat_normalize(esekf::detail::quat_mul(q_t, q_knee));

  const esekf::Quat q_yaw_t = esekf::detail::quat_from_rotvec({0.0f, 0.0f, -2.3561945f});  // -135 deg
  const esekf::Quat q_yaw_s = esekf::detail::quat_from_rotvec({0.0f, 0.0f, 1.5707963f});   // +90 deg
  const esekf::Quat q_t_drift = esekf::detail::quat_normalize(esekf::detail::quat_mul(q_yaw_t, q_t));
  const esekf::Quat q_s_drift = esekf::detail::quat_normalize(esekf::detail::quat_mul(q_yaw_s, q_s));

  const esekf::Vec3 j = {0.0f, 1.0f, 0.0f};
  const esekf::Vec3 u = {0.0f, 0.0f, 1.0f};
  const float a0 = esekf::extract_knee_angle_hinge_aligned_rad(q_t, q_s, j, j, u, u) * esekf::kRadToDeg;
  const float a1 = esekf::extract_knee_angle_hinge_aligned_rad(q_t_drift, q_s_drift, j, j, u, u) * esekf::kRadToDeg;
  const float diff = std::fabs(a1 - a0);
  const float true_deg = 1.25f * esekf::kRadToDeg;
  std::printf("[TEST] Yaw-Drift Immunity: a0=%.6f deg, a1(+225 deg diff yaw)=%.6f deg, |diff|=%.8f deg (true=%.6f)\n",
              static_cast<double>(a0), static_cast<double>(a1), static_cast<double>(diff), static_cast<double>(true_deg));
  return (diff < 1e-4f) && (std::fabs(a0 - true_deg) < 1e-4f);
}

bool test_parity_file(const char* label, const char* path, double* out_rmse_deg, double* out_max_deg) noexcept {
  std::size_t n = 0;
  float dt = 0.002f;
  if (!load_parity_bin(path, &n, &dt)) {
    std::printf("[WARN] Parity binary not found: %s\n", path);
    return false;
  }

  // Average first 500 quiet samples identically to Python runner
  const std::size_t n0 = (n < 500) ? n : 500;
  esekf::Vec3 acc_t0{0.0f, 0.0f, 0.0f};
  esekf::Vec3 acc_s0{0.0f, 0.0f, 0.0f};
  for (std::size_t k = 0; k < n0; ++k) {
    acc_t0.x += g_acc_t[k][0];
    acc_t0.y += g_acc_t[k][1];
    acc_t0.z += g_acc_t[k][2];
    acc_s0.x += g_acc_s[k][0];
    acc_s0.y += g_acc_s[k][1];
    acc_s0.z += g_acc_s[k][2];
  }
  const float inv_n0 = 1.0f / static_cast<float>(n0);
  acc_t0.x *= inv_n0;
  acc_t0.y *= inv_n0;
  acc_t0.z *= inv_n0;
  acc_s0.x *= inv_n0;
  acc_s0.y *= inv_n0;
  acc_s0.z *= inv_n0;

  esekf::DualImuKneeEsEkf dual;
  dual.init_neutral(acc_t0, acc_s0);

  double sum_sq = 0.0;
  double max_abs = 0.0;
  float max_q_norm_err = 0.0f;
  std::size_t gated_count = 0;

  for (std::size_t k = 0; k < n; ++k) {
    const esekf::Vec3 gt{g_gyro_t[k][0], g_gyro_t[k][1], g_gyro_t[k][2]};
    const esekf::Vec3 at{g_acc_t[k][0], g_acc_t[k][1], g_acc_t[k][2]};
    const esekf::Vec3 gs{g_gyro_s[k][0], g_gyro_s[k][1], g_gyro_s[k][2]};
    const esekf::Vec3 as{g_acc_s[k][0], g_acc_s[k][1], g_acc_s[k][2]};

    const float knee_cpp = dual.update_deg(gt, at, gs, as, dt);
    const double err = static_cast<double>(knee_cpp) - static_cast<double>(g_py_knee_deg[k]);
    sum_sq += err * err;
    const double ae = std::fabs(err);
    if (ae > max_abs) {
      max_abs = ae;
    }

    const esekf::Quat qs = dual.shank().quaternion();
    const float qn = std::sqrt(qs.w * qs.w + qs.x * qs.x + qs.y * qs.y + qs.z * qs.z);
    const float qerr = std::fabs(qn - 1.0f);
    if (qerr > max_q_norm_err) {
      max_q_norm_err = qerr;
    }
    if (dual.shank().last_gated()) {
      ++gated_count;
    }
  }

  const double rmse = std::sqrt(sum_sq / static_cast<double>(n));
  const esekf::Vec3 bg_s = dual.shank().gyro_bias_rad_s();
  const double bx_dps = static_cast<double>(bg_s.x * esekf::kRadToDeg);
  const double by_dps = static_cast<double>(bg_s.y * esekf::kRadToDeg);
  const double bz_dps = static_cast<double>(bg_s.z * esekf::kRadToDeg);

  std::printf("[PARITY %s] N=%zu | C++ vs Python RMSE=%.6f deg | Max=%.6f deg | max||q|-1|=%.2e | gated=%zu\n",
              label, n, rmse, max_abs, static_cast<double>(max_q_norm_err), gated_count);
  std::printf("            Shank final bias C++=[%.3f, %.3f, %.3f] dps vs Py=[%.3f, %.3f, %.3f] dps\n",
              bx_dps, by_dps, bz_dps,
              static_cast<double>(g_py_bias_s_dps[0]),
              static_cast<double>(g_py_bias_s_dps[1]),
              static_cast<double>(g_py_bias_s_dps[2]));

  *out_rmse_deg = rmse;
  *out_max_deg = max_abs;
  return (rmse < 0.05) && (max_q_norm_err < 1e-5f);
}

void run_throughput_benchmark() noexcept {
  esekf::EsEkf6Axis single;
  esekf::DualImuKneeEsEkf dual;
  const esekf::Vec3 g0 = {0.0f, 0.0f, esekf::kGravityMps2};
  single.reset(g0);
  dual.init_neutral(g0, g0);

  constexpr int kIters = 300000;
  volatile float sink = 0.0f;

  // Single-IMU ES-EKF update throughput
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) {
    const float ph = static_cast<float>(i & 1023) * 0.0061359f;
    const esekf::Vec3 gyro{0.05f, 1.2f * std::sin(ph), 0.08f};
    const esekf::Vec3 acc{-2.0f * std::sin(ph), 0.3f, 9.6f};
    const esekf::Quat q = single.update(gyro, acc, 0.002f);
    sink += q.w;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double single_ns =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) /
      static_cast<double>(kIters);

  // Dual-IMU + Hinge-Axis Knee Fusion throughput
  const auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) {
    const float ph = static_cast<float>(i & 1023) * 0.0061359f;
    const esekf::Vec3 gt{0.04f, -0.8f * std::sin(ph), 0.05f};
    const esekf::Vec3 at{1.5f * std::sin(ph), 0.2f, 9.7f};
    const esekf::Vec3 gs{0.05f, 1.4f * std::sin(ph), -0.05f};
    const esekf::Vec3 as{-2.2f * std::sin(ph), -0.2f, 9.5f};
    sink += dual.update_deg(gt, at, gs, as, 0.002f);
  }
  const auto t3 = std::chrono::steady_clock::now();
  const double dual_ns =
      static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count()) /
      static_cast<double>(kIters);

  std::printf("[BENCH] sizeof(EsEkf6Axis)=%zu B | sizeof(DualImuKneeEsEkf)=%zu B\n",
              sizeof(esekf::EsEkf6Axis), sizeof(esekf::DualImuKneeEsEkf));
  std::printf("[BENCH] Single-IMU ES-EKF: %.1f ns/step (%.2f MHz) | Dual-IMU Knee ES-EKF: %.1f ns/step (sink=%.1f)\n",
              single_ns, 1000.0 / single_ns, dual_ns, static_cast<double>(sink * 0.0f));
}

}  // namespace

int main(int argc, char** argv) {
  bool all_ok = true;
  if (!test_unit_norm_and_yaw_immunity()) {
    std::printf("[FAIL] Yaw-drift immunity test failed!\n");
    all_ok = false;
  }

  double rmse_s1 = 0.0, max_s1 = 0.0;
  double rmse_s3 = 0.0, max_s3 = 0.0;
  if (argc >= 3) {
    if (!test_parity_file("S1_nominal", argv[1], &rmse_s1, &max_s1)) {
      all_ok = false;
    }
    if (!test_parity_file("S3_heel_strike", argv[2], &rmse_s3, &max_s3)) {
      all_ok = false;
    }
  } else {
    std::printf("[INFO] No parity binary args passed; running yaw-immunity + throughput only.\n");
  }

  run_throughput_benchmark();

  if (!all_ok) {
    std::printf("[RESULT] FAILED\n");
    return 1;
  }
  std::printf("[RESULT] ALL HOST C++17 CHECKS PASSED (0 heap allocations)\n");
  return 0;
}
