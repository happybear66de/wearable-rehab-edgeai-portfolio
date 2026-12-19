// Standalone translation unit for ARM Cortex-M4F symbol & size audit of EsEkf6Axis
#include "esekf_6axis.hpp"

static esekf::DualImuKneeEsEkf g_dual_ekf;

extern "C" {

void esekf_init_neutral(const float acc_t0[3], const float acc_s0[3]) noexcept {
  g_dual_ekf.init_neutral(
      {acc_t0[0], acc_t0[1], acc_t0[2]},
      {acc_s0[0], acc_s0[1], acc_s0[2]});
}

float esekf_step_knee_deg(const float gyro_t[3],
                          const float acc_t[3],
                          const float gyro_s[3],
                          const float acc_s[3],
                          float dt) noexcept {
  return g_dual_ekf.update_deg(
      {gyro_t[0], gyro_t[1], gyro_t[2]},
      {acc_t[0], acc_t[1], acc_t[2]},
      {gyro_s[0], gyro_s[1], gyro_s[2]},
      {acc_s[0], acc_s[1], acc_s[2]},
      dt);
}

void esekf_get_shank_bias(float out_bg[3]) noexcept {
  const esekf::Vec3 b = g_dual_ekf.shank().gyro_bias_rad_s();
  out_bg[0] = b.x;
  out_bg[1] = b.y;
  out_bg[2] = b.z;
}

int esekf_shank_gated(void) noexcept {
  return g_dual_ekf.shank().last_gated() ? 1 : 0;
}

}  // extern "C"
