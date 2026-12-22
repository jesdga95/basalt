#pragma once
#include "basalt/platform/tcp.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::expert_wire {
constexpr size_t kHeaderBytes = 40;
constexpr uint32_t kMaxPayload = 2u << 20;
constexpr uint32_t kMaxPrefillPayload = 24u << 20;
constexpr uint32_t kIdentityBytes = 148;
constexpr uint64_t kMaxTicket = UINT64_MAX >> 3;
using Session = std::array<uint8_t, 16>;
enum class Kind : uint16_t { Hello=1, Welcome, Ping, Pong, Close, Closed, Error, Load, Loaded, Execute, Result, Telemetry, Prefill, Prefilled, PrefillQ8 };
struct Header {
    Kind kind = Kind::Hello;
    uint32_t bytes = 0;
    Session session{};
    uint64_t ticket = 0;
};
struct Frame { Header header; std::vector<uint8_t> payload; };
using EncodedHeader = std::array<uint8_t, kHeaderBytes>;
bool encode_header(const Header& header, EncodedHeader& out, std::string& err);
bool decode_header(const EncodedHeader& bytes, Header& out, std::string& err);
/// A failed receive publishes no partial payload. One absolute deadline covers header and body.
/// After any framing/I/O error the connection must be abandoned, not resynchronized.
bool receive(platform::TcpStream& stream, Frame& out, platform::TcpDeadline deadline, std::string& err);
bool send(platform::TcpStream& stream, const Frame& frame, platform::TcpDeadline deadline, std::string& err);
void append_u32(std::vector<uint8_t>& out, uint32_t value);
void append_u64(std::vector<uint8_t>& out, uint64_t value);
}  // namespace basalt::core::expert_wire
