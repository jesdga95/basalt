#include "basalt/core/expert_wire.hpp"
#include <algorithm>
#include <cstring>

namespace basalt::core::expert_wire {
namespace {
constexpr char magic[] = "BASALTX1";
uint64_t get(const uint8_t* p, size_t n) {
    uint64_t value = 0;
    for (size_t i=0; i<n; ++i) value |= uint64_t(p[i]) << (8*i);
    return value;
}
void put(uint8_t* p, uint64_t value, size_t n) {
    for (size_t i=0; i<n; ++i) p[i] = (uint8_t) (value >> (8*i));
}
bool valid(const Header& h, std::string& err) {
    const auto fail = [&](const char* why) { err = std::string("expert wire: ")+why; return false; };
    const bool prefill = h.kind == Kind::Prefill || h.kind == Kind::Prefilled || h.kind == Kind::PrefillQ8;
    if (h.bytes > (prefill ? kMaxPrefillPayload : kMaxPayload)) return fail("payload exceeds frame bound");
    if (std::all_of(h.session.begin(),h.session.end(),[](uint8_t b){return b==0;})) return fail("zero session identity");
    if (h.ticket > kMaxTicket) return fail("ticket exceeds execution bound");
    switch (h.kind) {
        case Kind::Hello: case Kind::Welcome:
            return h.ticket == 0 && h.bytes == kIdentityBytes ? true : fail("invalid handshake envelope");
        case Kind::Ping: case Kind::Pong:
            return h.ticket != 0 ? true : fail("missing control ticket");
        case Kind::Close: case Kind::Closed: case Kind::Load:
            return h.ticket != 0 && h.bytes == 0 ? true : fail("invalid close envelope");
        case Kind::Loaded:
            return h.ticket != 0 && h.bytes>=40 && h.bytes<=40+65*56 && (h.bytes-40)%56==0 ? true : fail("invalid load report envelope");
        case Kind::Prefill: case Kind::PrefillQ8:
            return h.ticket != 0 && h.bytes >= 36 && h.bytes % 4 == 0 ? true : fail("invalid prefill envelope");
        case Kind::Prefilled:
            return h.ticket != 0 && h.bytes >= 52 && h.bytes % 4 == 0 ? true : fail("invalid prefill result envelope");
        case Kind::Execute:
            return h.ticket!=0 && h.bytes>=32 && h.bytes%4==0 ? true : fail("invalid execute envelope");
        case Kind::Result:
            return h.ticket!=0 && h.bytes>=56 && h.bytes%4==0 ? true : fail("invalid result envelope");
        case Kind::Telemetry:
            return h.ticket!=0 && h.bytes>=48 && h.bytes<=16384 ? true : fail("invalid telemetry envelope");
        case Kind::Error:
            return h.bytes == 4 ? true : fail("invalid error envelope");
    }
    return fail("unknown message kind");
}
}
void append_u32(std::vector<uint8_t>& out, uint32_t v) { for(int i=0;i<4;++i) out.push_back((uint8_t)(v>>(8*i))); }
void append_u64(std::vector<uint8_t>& out, uint64_t v) { for(int i=0;i<8;++i) out.push_back((uint8_t)(v>>(8*i))); }
bool encode_header(const Header& h, EncodedHeader& out, std::string& err) {
    out = {};
    if (!valid(h,err)) return false;
    std::memcpy(out.data(),magic,8);
    put(out.data()+8,2,2); put(out.data()+10,(uint16_t)h.kind,2); put(out.data()+12,h.bytes,4);
    std::copy(h.session.begin(),h.session.end(),out.begin()+16);
    put(out.data()+32,h.ticket,8);
    return true;
}
bool decode_header(const EncodedHeader& raw, Header& out, std::string& err) {
    out = {};
    if (std::memcmp(raw.data(),magic,8) || get(raw.data()+8,2)!=2) { err="expert wire: bad magic or version"; return false; }
    Header h;
    h.kind=(Kind)get(raw.data()+10,2); h.bytes=(uint32_t)get(raw.data()+12,4); h.ticket=get(raw.data()+32,8);
    std::copy_n(raw.begin()+16,16,h.session.begin());
    if (!valid(h,err)) return false;
    out=h;
    return true;
}
bool receive(platform::TcpStream& stream, Frame& out, platform::TcpDeadline deadline, std::string& err) {
    out={};
    EncodedHeader raw{};
    Frame frame;
    if (!stream.read_exact(raw.data(),raw.size(),deadline,err) || !decode_header(raw,frame.header,err)) return false;
    frame.payload.resize(frame.header.bytes);
    if (!stream.read_exact(frame.payload.data(),frame.payload.size(),deadline,err)) return false;
    out=std::move(frame);
    return true;
}
bool send(platform::TcpStream& stream, const Frame& frame, platform::TcpDeadline deadline, std::string& err) {
    if (frame.payload.size()!=frame.header.bytes) { err="expert wire: payload size mismatch"; return false; }
    EncodedHeader raw{};
    return encode_header(frame.header,raw,err) && stream.write_all(raw.data(),raw.size(),deadline,err) &&
           stream.write_all(frame.payload.data(),frame.payload.size(),deadline,err);
}
}  // namespace basalt::core::expert_wire
