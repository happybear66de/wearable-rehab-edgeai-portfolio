// Bare-metal STM32G474 / ARM Cortex-M4F executable entry point for exact ELF Flash/SRAM audit
#include <cstdint>

extern "C" {
void esekf_init_neutral(const float acc_t0[3], const float acc_s0[3]) noexcept;
float esekf_step_knee_deg(const float gyro_t[3],
                          const float acc_t[3],
                          const float gyro_s[3],
                          const float acc_s[3],
                          float dt) noexcept;
void esekf_get_shank_bias(float out_bg[3]) noexcept;
int esekf_shank_gated(void) noexcept;
}

static volatile float g_sink_angle = 0.0f;
static volatile float g_sink_bias[3] = {0.0f, 0.0f, 0.0f};
static volatile int g_sink_gated = 0;

int main(void) {
  const float acc_t0[3] = {0.0f, 0.0f, 9.80665f};
  const float acc_s0[3] = {0.0f, 0.0f, 9.80665f};
  esekf_init_neutral(acc_t0, acc_s0);

  const float gt[3] = {0.02f, -0.60f, 0.03f};
  const float at[3] = {1.20f, 0.10f, 9.73f};
  const float gs[3] = {-0.02f, 1.15f, -0.02f};
  const float as[3] = {-1.85f, -0.15f, 9.63f};

  float out_bg[3] = {0.0f, 0.0f, 0.0f};
  for (std::uint32_t i = 0; i < 16U; ++i) {
    g_sink_angle = esekf_step_knee_deg(gt, at, gs, as, 0.002f);
    esekf_get_shank_bias(out_bg);
    g_sink_bias[0] = out_bg[0];
    g_sink_bias[1] = out_bg[1];
    g_sink_bias[2] = out_bg[2];
    g_sink_gated = esekf_shank_gated();
  }
  return 0;
}
