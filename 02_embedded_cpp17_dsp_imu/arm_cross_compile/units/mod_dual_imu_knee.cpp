#include "edsp/dual_imu_kinematics.hpp"

namespace {
edsp::DualImuKneeEstimator g_knee;
}

extern "C" void mod_knee_init(float dt_s, float alpha, float ki_bias) noexcept {
  g_knee.configure(dt_s, alpha, ki_bias);
  g_knee.reset();
}

extern "C" float mod_knee_update(const edsp::DualImuFrame* frame,
                                 float* out_vel_dps) noexcept {
  const auto st = g_knee.update(*frame);
  *out_vel_dps = st.knee_velocity_dps;
  return st.knee_flexion_deg;
}
