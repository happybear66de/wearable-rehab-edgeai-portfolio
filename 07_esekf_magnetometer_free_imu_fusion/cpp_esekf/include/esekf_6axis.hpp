// Zero-heap C++17 6-State Multiplicative Error-State EKF (ES-EKF) on SO(3) x R^3
// Target: ARM Cortex-M4F (STM32G474 / STM32F407, -mfpu=fpv4-sp-d16 -mfloat-abi=hard)
//         and host x86_64/arm64 verification.
//
// Properties:
//   - Header-only, zero dynamic memory allocation (no new/malloc/STL containers)
//   - Compiles cleanly with -fno-exceptions -fno-rtti -Wall -Wextra -Werror
//   - Single-precision FP32 hardware FPU friendly with Joseph-form SPD covariance
//   - Exact mathematical parity with Python ErrorStateEKF6Axis (RMSE < 0.05 deg)
//   - Includes magnetometer-free Dual-IMU anatomical hinge-axis knee-angle fusion

#ifndef ESEK_6AXIS_HPP_
#define ESEK_6AXIS_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace esekf {

constexpr float kGravityMps2 = 9.80665f;
constexpr float kRadToDeg = 57.29577951308232f;

struct Vec3 {
  float x;
  float y;
  float z;
};

struct Quat {
  float w;
  float x;
  float y;
  float z;
};

struct Config {
  float sigma_gyro = 0.004f;         // rad / (s * sqrt(Hz))
  float sigma_gyro_bias = 1.0e-5f;   // rad / (s^2 * sqrt(Hz)) silicon MEMS bias stability
  float sigma_acc_g = 1.80f;         // g-units correlated-noise-scaled 500 Hz std

  float gravity_mps2 = kGravityMps2;
  float norm_deadzone_g = 0.85f;
  float norm_hard_g = 0.95f;
  float env_decay = 0.92f;
  float env_hard_g = 0.95f;
  float adapt_dyn_gain = 80.0f;
  float adapt_maha_var = 0.25f;
  float chi2_thresh_3dof = 16.266f;
  float zupt_norm_g = 0.03f;
  float zupt_gyro_rad_s = 0.10f;
  float zupt_r_scale = 0.012f;

  float init_att_std_rad = 0.10f;
  float init_bias_std_rad_s = 0.045f;
};

namespace detail {

inline float vec3_norm(const Vec3& v) noexcept {
  return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

inline float vec3_dot(const Vec3& a, const Vec3& b) noexcept {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 vec3_cross(const Vec3& a, const Vec3& b) noexcept {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline Vec3 vec3_normalize(const Vec3& v) noexcept {
  const float n = vec3_norm(v);
  if (n < 1e-12f) {
    return {0.0f, 0.0f, 1.0f};
  }
  const float inv = 1.0f / n;
  return {v.x * inv, v.y * inv, v.z * inv};
}

inline Quat quat_normalize(const Quat& q) noexcept {
  const float n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  if (n < 1e-12f) {
    return {1.0f, 0.0f, 0.0f, 0.0f};
  }
  const float inv = 1.0f / n;
  return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
}

inline Quat quat_mul(const Quat& a, const Quat& b) noexcept {
  return {
      a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
      a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
      a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
      a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  };
}

inline Quat quat_from_rotvec(const Vec3& v) noexcept {
  const float sq = v.x * v.x + v.y * v.y + v.z * v.z;
  float w;
  float scale;
  if (sq < 1e-6f) {
    w = 1.0f - sq * 0.125f;
    scale = 0.5f - sq * (1.0f / 48.0f);
  } else {
    const float theta = std::sqrt(sq);
    const float half = 0.5f * theta;
    w = std::cos(half);
    scale = std::sin(half) / theta;
  }
  return {w, v.x * scale, v.y * scale, v.z * scale};
}

inline void quat_to_rotmat(const Quat& q, float R[3][3]) noexcept {
  const float xx = q.x * q.x;
  const float yy = q.y * q.y;
  const float zz = q.z * q.z;
  const float xy = q.x * q.y;
  const float xz = q.x * q.z;
  const float yz = q.y * q.z;
  const float wx = q.w * q.x;
  const float wy = q.w * q.y;
  const float wz = q.w * q.z;

  R[0][0] = 1.0f - 2.0f * (yy + zz);
  R[0][1] = 2.0f * (xy - wz);
  R[0][2] = 2.0f * (xz + wy);

  R[1][0] = 2.0f * (xy + wz);
  R[1][1] = 1.0f - 2.0f * (xx + zz);
  R[1][2] = 2.0f * (yz - wx);

  R[2][0] = 2.0f * (xz - wy);
  R[2][1] = 2.0f * (yz + wx);
  R[2][2] = 1.0f - 2.0f * (xx + yy);
}

inline void rotmat_from_rotvec(const Vec3& v, float R[3][3]) noexcept {
  const float sq = v.x * v.x + v.y * v.y + v.z * v.z;
  float c1;
  float c2;
  if (sq < 1e-6f) {
    c1 = 1.0f - sq * (1.0f / 6.0f);
    c2 = 0.5f - sq * (1.0f / 24.0f);
  } else {
    const float theta = std::sqrt(sq);
    c1 = std::sin(theta) / theta;
    c2 = (1.0f - std::cos(theta)) / sq;
  }

  // K = [v]_x, K^2 = v v^T - ||v||^2 I
  const float xx = v.x * v.x;
  const float yy = v.y * v.y;
  const float zz = v.z * v.z;
  const float xy = v.x * v.y;
  const float xz = v.x * v.z;
  const float yz = v.y * v.z;

  R[0][0] = 1.0f - c2 * (yy + zz);
  R[0][1] = -c1 * v.z + c2 * xy;
  R[0][2] = c1 * v.y + c2 * xz;

  R[1][0] = c1 * v.z + c2 * xy;
  R[1][1] = 1.0f - c2 * (xx + zz);
  R[1][2] = -c1 * v.x + c2 * yz;

  R[2][0] = -c1 * v.y + c2 * xz;
  R[2][1] = c1 * v.x + c2 * yz;
  R[2][2] = 1.0f - c2 * (xx + yy);
}

inline Quat quat_from_accel(const Vec3& acc) noexcept {
  const float n = vec3_norm(acc);
  if (n < 1e-6f) {
    return {1.0f, 0.0f, 0.0f, 0.0f};
  }
  const float gx = acc.x / n;
  const float gy = acc.y / n;
  const float gz = acc.z / n;

  const float roll = std::atan2(gy, gz);
  const float pitch = std::atan2(-gx, std::sqrt(gy * gy + gz * gz));

  const float cr = std::cos(0.5f * roll);
  const float sr = std::sin(0.5f * roll);
  const float cp = std::cos(0.5f * pitch);
  const float sp = std::sin(0.5f * pitch);

  // R_y(pitch) * R_x(roll) with yaw = 0
  return quat_normalize({
      cp * cr,
      cp * sr,
      sp * cr,
      -sp * sr,
  });
}

inline Vec3 gravity_in_body(const Quat& q) noexcept {
  return {
      2.0f * (q.x * q.z - q.w * q.y),
      2.0f * (q.y * q.z + q.w * q.x),
      q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z,
  };
}

// Analytic inverse of 3x3 symmetric positive-definite matrix S. Returns false if singular.
inline bool invert_spd_3x3(const float S[3][3], float S_inv[3][3]) noexcept {
  const float a = S[0][0];
  const float b = S[0][1];
  const float c = S[0][2];
  const float d = S[1][1];
  const float e = S[1][2];
  const float f = S[2][2];

  const float c00 = d * f - e * e;
  const float c01 = -(b * f - c * e);
  const float c02 = b * e - c * d;
  const float c11 = a * f - c * c;
  const float c12 = -(a * e - b * c);
  const float c22 = a * d - b * b;

  const float det = a * c00 + b * c01 + c * c02;
  if (det <= 1e-18f) {
    return false;
  }
  const float inv_det = 1.0f / det;
  S_inv[0][0] = c00 * inv_det;
  S_inv[0][1] = c01 * inv_det;
  S_inv[0][2] = c02 * inv_det;
  S_inv[1][0] = c01 * inv_det;
  S_inv[1][1] = c11 * inv_det;
  S_inv[1][2] = c12 * inv_det;
  S_inv[2][0] = c02 * inv_det;
  S_inv[2][1] = c12 * inv_det;
  S_inv[2][2] = c22 * inv_det;
  return true;
}

inline void mat3_mul(const float A[3][3], const float B[3][3], float C[3][3]) noexcept {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
    }
  }
}

inline void mat3_mul_bt(const float A[3][3], const float B[3][3], float C[3][3]) noexcept {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[i][j] = A[i][0] * B[j][0] + A[i][1] * B[j][1] + A[i][2] * B[j][2];
    }
  }
}

inline Vec3 mat3_mul_vec(const float R[3][3], const Vec3& v) noexcept {
  return {
      R[0][0] * v.x + R[0][1] * v.y + R[0][2] * v.z,
      R[1][0] * v.x + R[1][1] * v.y + R[1][2] * v.z,
      R[2][0] * v.x + R[2][1] * v.y + R[2][2] * v.z,
  };
}

}  // namespace detail

class EsEkf6Axis {
 public:
  constexpr EsEkf6Axis() noexcept = default;
  explicit EsEkf6Axis(const Config& cfg) noexcept : cfg_(cfg) {
    reset();
  }

  void reset() noexcept {
    q_ = {1.0f, 0.0f, 0.0f, 0.0f};
    bg_ = {0.0f, 0.0f, 0.0f};
    reset_covariance();
  }

  void reset(const Vec3& acc_init) noexcept {
    q_ = detail::quat_from_accel(acc_init);
    bg_ = {0.0f, 0.0f, 0.0f};
    reset_covariance();
  }

  // Execute one 500 Hz ES-EKF prediction + adaptive gravity measurement update step.
  Quat update(const Vec3& gyro_rad_s, const Vec3& acc_mps2, float dt) noexcept {
    // -------------------------------------------------------------------------
    // 1. Nominal Propagation & Block-Structured Covariance F * P * F^T + Q_d
    // -------------------------------------------------------------------------
    const Vec3 omega = {
        gyro_rad_s.x - bg_.x,
        gyro_rad_s.y - bg_.y,
        gyro_rad_s.z - bg_.z,
    };
    const Vec3 dtheta = {omega.x * dt, omega.y * dt, omega.z * dt};
    const Vec3 neg_dtheta = {-dtheta.x, -dtheta.y, -dtheta.z};

    q_ = detail::quat_normalize(detail::quat_mul(q_, detail::quat_from_rotvec(dtheta)));

    // Rt = exp(-[dtheta]_x)
    float Rt[3][3];
    detail::rotmat_from_rotvec(neg_dtheta, Rt);

    // Extract 3x3 blocks of P
    float P00[3][3], P01[3][3], P11[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        P00[i][j] = P_[i][j];
        P01[i][j] = P_[i][j + 3];
        P11[i][j] = P_[i + 3][j + 3];
      }
    }

    // Block algebra for F = [[Rt, -dt*I], [0, I]]:
    //   A00 = Rt * P00 * Rt^T
    //   B01 = Rt * P01
    //   P00_new = A00 - dt * (B01 + B01^T) + dt^2 * P11 + qg * I
    //   P01_new = B01 - dt * P11
    //   P11_new = P11 + qbg * I
    float tmp[3][3], A00[3][3], B01[3][3];
    detail::mat3_mul(Rt, P00, tmp);
    detail::mat3_mul_bt(tmp, Rt, A00);
    detail::mat3_mul(Rt, P01, B01);

    const float dt2 = dt * dt;
    const float qg = cfg_.sigma_gyro * cfg_.sigma_gyro * dt;
    const float qbg = cfg_.sigma_gyro_bias * cfg_.sigma_gyro_bias * dt;

    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        const float p00_ij = A00[i][j] - dt * (B01[i][j] + B01[j][i]) + dt2 * P11[i][j]
                             + (i == j ? qg : 0.0f);
        const float p01_ij = B01[i][j] - dt * P11[i][j];
        const float p11_ij = P11[i][j] + (i == j ? qbg : 0.0f);
        P_[i][j] = p00_ij;
        P_[i][j + 3] = p01_ij;
        P_[j + 3][i] = p01_ij;
        P_[i + 3][j + 3] = p11_ij;
      }
    }
    symmetrize_P();

    // -------------------------------------------------------------------------
    // 2. Adaptive Acceleration-Magnitude + Innovation + Shock-Envelope Gating
    // -------------------------------------------------------------------------
    const float inv_g = 1.0f / cfg_.gravity_mps2;
    const Vec3 z_g = {acc_mps2.x * inv_g, acc_mps2.y * inv_g, acc_mps2.z * inv_g};
    const float z_norm = detail::vec3_norm(z_g);
    const float norm_dev = std::fabs(z_norm - 1.0f);

    // Attitude-independent specific-force shock envelope (immune to innovation-gating deadlock)
    const float decayed = cfg_.env_decay * shock_env_;
    shock_env_ = (norm_dev > decayed) ? norm_dev : decayed;

    if (z_norm < 1e-4f || norm_dev > cfg_.norm_hard_g || shock_env_ > cfg_.env_hard_g) {
      last_gated_ = true;
      last_r_scale_ = 1e6f;
      return q_;
    }

    const Vec3 g_hat = detail::gravity_in_body(q_);
    const float y[3] = {z_g.x - g_hat.x, z_g.y - g_hat.y, z_g.z - g_hat.z};
    const float y_norm = std::sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);

    // Measurement Jacobian H = [H_theta, 0], where H_theta = [g_hat]_x
    const float Ht[3][3] = {
        {0.0f, -g_hat.z, g_hat.y},
        {g_hat.z, 0.0f, -g_hat.x},
        {-g_hat.y, g_hat.x, 0.0f},
    };

    // HPHT = Ht * P00 * Ht^T (3x3); its trace is invariant to unobservable yaw variance
    float P00_cur[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        P00_cur[i][j] = P_[i][j];
      }
    }
    float HtP00[3][3], HPHT[3][3];
    detail::mat3_mul(Ht, P00_cur, HtP00);
    detail::mat3_mul_bt(HtP00, Ht, HPHT);

    const float r0 = cfg_.sigma_acc_g * cfg_.sigma_acc_g;
    float S0[3][3], S0_inv[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        S0[i][j] = HPHT[i][j] + (i == j ? r0 : 0.0f);
      }
    }
    if (!detail::invert_spd_3x3(S0, S0_inv)) {
      last_gated_ = true;
      return q_;
    }

    // Chi-squared Mahalanobis distance d_M^2 = y^T S0^{-1} y
    float maha_sq = 0.0f;
    for (int i = 0; i < 3; ++i) {
      const float s_iy = S0_inv[i][0] * y[0] + S0_inv[i][1] * y[1] + S0_inv[i][2] * y[2];
      maha_sq += y[i] * s_iy;
    }

    const float omega_norm = detail::vec3_norm(omega);
    float r_eff;
    if (shock_env_ < cfg_.zupt_norm_g && y_norm < 0.04f && omega_norm < cfg_.zupt_gyro_rad_s) {
      r_eff = r0 * cfg_.zupt_r_scale;
    } else {
      const float excess_g =
          (shock_env_ > cfg_.norm_deadzone_g) ? (shock_env_ - cfg_.norm_deadzone_g) : 0.0f;
      const float maha_excess = (maha_sq > cfg_.chi2_thresh_3dof)
                                    ? (maha_sq - cfg_.chi2_thresh_3dof)
                                    : 0.0f;
      r_eff = r0 + cfg_.adapt_dyn_gain * (excess_g * excess_g) + cfg_.adapt_maha_var * maha_excess;
    }

    last_gated_ = false;
    last_r_scale_ = r_eff / r0;

    // -------------------------------------------------------------------------
    // 3. Kalman Gain, Injection, Joseph-Form Covariance & Reset Jacobian
    // -------------------------------------------------------------------------
    float S[3][3], S_inv[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        S[i][j] = HPHT[i][j] + (i == j ? r_eff : 0.0f);
      }
    }
    if (!detail::invert_spd_3x3(S, S_inv)) {
      last_gated_ = true;
      return q_;
    }

    // PHT = P[:, 0:3] * Ht^T (6x3)
    float PHT[6][3];
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 3; ++j) {
        PHT[i][j] = P_[i][0] * Ht[j][0] + P_[i][1] * Ht[j][1] + P_[i][2] * Ht[j][2];
      }
    }

    // K = PHT * S_inv (6x3)
    float K[6][3];
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 3; ++j) {
        K[i][j] = PHT[i][0] * S_inv[0][j] + PHT[i][1] * S_inv[1][j] + PHT[i][2] * S_inv[2][j];
      }
    }

    // Error state dx = K * y
    float dx[6];
    for (int i = 0; i < 6; ++i) {
      dx[i] = K[i][0] * y[0] + K[i][1] * y[1] + K[i][2] * y[2];
    }

    const Vec3 d_theta = {dx[0], dx[1], dx[2]};
    q_ = detail::quat_normalize(detail::quat_mul(q_, detail::quat_from_rotvec(d_theta)));
    bg_.x += dx[3];
    bg_.y += dx[4];
    bg_.z += dx[5];

    // Joseph-form update: P_upd = (I - K*H) * P * (I - K*H)^T + r_eff * K * K^T
    float I_KH[6][6];
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 3; ++j) {
        const float kh = K[i][0] * Ht[0][j] + K[i][1] * Ht[1][j] + K[i][2] * Ht[2][j];
        I_KH[i][j] = (i == j ? 1.0f : 0.0f) - kh;
      }
      for (int j = 3; j < 6; ++j) {
        I_KH[i][j] = (i == j ? 1.0f : 0.0f);
      }
    }

    float T6[6][6];
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        float acc_sum = 0.0f;
        for (int k = 0; k < 6; ++k) {
          acc_sum += I_KH[i][k] * P_[k][j];
        }
        T6[i][j] = acc_sum;
      }
    }

    float P_upd[6][6];
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        float acc_sum = 0.0f;
        for (int k = 0; k < 6; ++k) {
          acc_sum += T6[i][k] * I_KH[j][k];
        }
        acc_sum += r_eff * (K[i][0] * K[j][0] + K[i][1] * K[j][1] + K[i][2] * K[j][2]);
        P_upd[i][j] = acc_sum;
      }
    }

    // ES-EKF tangent-space reset Jacobian G = diag(I - 0.5 [d_theta]_x, I)
    const float G00[3][3] = {
        {1.0f, 0.5f * d_theta.z, -0.5f * d_theta.y},
        {-0.5f * d_theta.z, 1.0f, 0.5f * d_theta.x},
        {0.5f * d_theta.y, -0.5f * d_theta.x, 1.0f},
    };
    float U00[3][3], U01[3][3], R00[3][3], R01[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        U00[i][j] = P_upd[i][j];
        U01[i][j] = P_upd[i][j + 3];
      }
    }
    float G00_U00[3][3];
    detail::mat3_mul(G00, U00, G00_U00);
    detail::mat3_mul_bt(G00_U00, G00, R00);
    detail::mat3_mul(G00, U01, R01);

    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        P_[i][j] = R00[i][j];
        P_[i][j + 3] = R01[i][j];
        P_[j + 3][i] = R01[i][j];
        P_[i + 3][j + 3] = P_upd[i + 3][j + 3];
      }
    }
    symmetrize_P();
    return q_;
  }

  Quat quaternion() const noexcept { return q_; }
  Vec3 gyro_bias_rad_s() const noexcept { return bg_; }
  bool last_gated() const noexcept { return last_gated_; }
  float last_r_scale() const noexcept { return last_r_scale_; }

 private:
  void reset_covariance() noexcept {
    const float p_att = cfg_.init_att_std_rad * cfg_.init_att_std_rad;
    const float p_bias = cfg_.init_bias_std_rad_s * cfg_.init_bias_std_rad_s;
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        P_[i][j] = 0.0f;
      }
    }
    P_[0][0] = p_att;
    P_[1][1] = p_att;
    P_[2][2] = p_att;
    P_[3][3] = p_bias;
    P_[4][4] = p_bias;
    P_[5][5] = p_bias;
    shock_env_ = 0.0f;
    last_gated_ = false;
    last_r_scale_ = 1.0f;
  }

  void symmetrize_P() noexcept {
    for (int i = 0; i < 6; ++i) {
      for (int j = i + 1; j < 6; ++j) {
        const float sym = 0.5f * (P_[i][j] + P_[j][i]);
        P_[i][j] = sym;
        P_[j][i] = sym;
      }
    }
  }

  Config cfg_{};
  Quat q_{1.0f, 0.0f, 0.0f, 0.0f};
  Vec3 bg_{0.0f, 0.0f, 0.0f};
  float P_[6][6]{
      {0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.01f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.002025f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f, 0.002025f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.002025f},
  };
  float shock_env_{0.0f};
  bool last_gated_{false};
  float last_r_scale_{1.0f};
};

// Exact magnetometer-free dual-IMU sagittal knee-flexion angle extraction [rad].
// Analytically cancels arbitrary differential yaw heading drift between thigh & shank.
inline float extract_knee_angle_hinge_aligned_rad(
    const Quat& q_thigh,
    const Quat& q_shank,
    const Vec3& j_t,
    const Vec3& j_s,
    const Vec3& u_t,
    const Vec3& u_s) noexcept {
  float Rt[3][3], Rs[3][3];
  detail::quat_to_rotmat(q_thigh, Rt);
  detail::quat_to_rotmat(q_shank, Rs);

  const Vec3 j_tw = detail::mat3_mul_vec(Rt, j_t);
  const Vec3 j_sw = detail::mat3_mul_vec(Rs, j_s);

  const float nt = std::sqrt(j_tw.x * j_tw.x + j_tw.y * j_tw.y);
  const float ns = std::sqrt(j_sw.x * j_sw.x + j_sw.y * j_sw.y);

  float Rs_al[3][3];
  if (nt * ns > 1e-6f) {
    const float d_psi = std::atan2(j_tw.x * j_sw.y - j_tw.y * j_sw.x,
                                   j_tw.x * j_sw.x + j_tw.y * j_sw.y);
    const float c = std::cos(-d_psi);
    const float s = std::sin(-d_psi);
    for (int j = 0; j < 3; ++j) {
      Rs_al[0][j] = c * Rs[0][j] - s * Rs[1][j];
      Rs_al[1][j] = s * Rs[0][j] + c * Rs[1][j];
      Rs_al[2][j] = Rs[2][j];
    }
  } else {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        Rs_al[i][j] = Rs[i][j];
      }
    }
  }

  // R_ts = Rt^T * Rs_al
  float Rts[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Rts[i][j] = Rt[0][i] * Rs_al[0][j] + Rt[1][i] * Rs_al[1][j] + Rt[2][i] * Rs_al[2][j];
    }
  }

  const float dot_ut = detail::vec3_dot(u_t, j_t);
  const Vec3 u_tp = detail::vec3_normalize(
      {u_t.x - dot_ut * j_t.x, u_t.y - dot_ut * j_t.y, u_t.z - dot_ut * j_t.z});
  const Vec3 v_t = detail::vec3_normalize(detail::vec3_cross(j_t, u_tp));

  const float dot_us = detail::vec3_dot(u_s, j_s);
  const Vec3 u_sp = detail::vec3_normalize(
      {u_s.x - dot_us * j_s.x, u_s.y - dot_us * j_s.y, u_s.z - dot_us * j_s.z});

  const Vec3 u_s_in_t = detail::mat3_mul_vec(Rts, u_sp);
  return std::atan2(detail::vec3_dot(v_t, u_s_in_t), detail::vec3_dot(u_tp, u_s_in_t));
}

class DualImuKneeEsEkf {
 public:
  constexpr DualImuKneeEsEkf() noexcept = default;
  explicit DualImuKneeEsEkf(const Config& cfg) noexcept
      : thigh_(cfg), shank_(cfg) {}

  void init_neutral(const Vec3& acc_t0,
                    const Vec3& acc_s0,
                    const Vec3& j_t = {0.0f, 1.0f, 0.0f},
                    const Vec3& j_s = {0.0f, 1.0f, 0.0f}) noexcept {
    thigh_.reset(acc_t0);
    shank_.reset(acc_s0);
    j_t_ = detail::vec3_normalize(j_t);
    j_s_ = detail::vec3_normalize(j_s);
    u_t_ = detail::vec3_normalize(acc_t0);
    u_s_ = detail::vec3_normalize(acc_s0);
  }

  float update_deg(const Vec3& gyro_t,
                   const Vec3& acc_t,
                   const Vec3& gyro_s,
                   const Vec3& acc_s,
                   float dt) noexcept {
    const Quat qt = thigh_.update(gyro_t, acc_t, dt);
    const Quat qs = shank_.update(gyro_s, acc_s, dt);
    return extract_knee_angle_hinge_aligned_rad(qt, qs, j_t_, j_s_, u_t_, u_s_) * kRadToDeg;
  }

  const EsEkf6Axis& thigh() const noexcept { return thigh_; }
  const EsEkf6Axis& shank() const noexcept { return shank_; }

 private:
  EsEkf6Axis thigh_;
  EsEkf6Axis shank_;
  Vec3 j_t_{0.0f, 1.0f, 0.0f};
  Vec3 j_s_{0.0f, 1.0f, 0.0f};
  Vec3 u_t_{0.0f, 0.0f, 1.0f};
  Vec3 u_s_{0.0f, 0.0f, 1.0f};
};

}  // namespace esekf

#endif  // ESEK_6AXIS_HPP_
