#include <cstddef>
#include <cstdint>
#include "edsp/dual_imu_kinematics.hpp"

namespace {
edsp::ImuPacketParser g_parser;
}

extern "C" void mod_imu_parser_reset(void) noexcept {
  g_parser.reset();
}

extern "C" void mod_imu_encode(const edsp::DualImuFrame* frame,
                               std::uint8_t* out58) noexcept {
  std::uint8_t pkt[edsp::ImuPacketParser::kPacketSize];
  edsp::ImuPacketParser::encode(*frame, pkt);
  for (std::size_t i = 0; i < edsp::ImuPacketParser::kPacketSize; ++i) {
    out58[i] = pkt[i];
  }
}

extern "C" bool mod_imu_feed_byte(std::uint8_t byte,
                                  edsp::DualImuFrame* out_frame) noexcept {
  return g_parser.feed_byte(byte, *out_frame);
}

extern "C" std::uint16_t mod_crc16(const std::uint8_t* data,
                                   std::size_t len) noexcept {
  return edsp::crc16_ccitt(data, len);
}
