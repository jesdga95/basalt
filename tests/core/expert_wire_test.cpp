#include "basalt/core/expert_wire.hpp"
#include "basalt/core/expert_execution.hpp"
#include <cstdio>

namespace {
int failures=0;
void check(bool ok,const char* what) { if (!ok) { std::printf("FAIL: %s\n",what); ++failures; } }
}
int main() {
    namespace wire=basalt::core::expert_wire;
    static_assert(wire::kMaxTicket==basalt::core::ExpertCompletion::kMaxTicket);
    std::string err;
    wire::Header h{wire::Kind::Ping,wire::kMaxPayload,{},wire::kMaxTicket};
    h.session[0]=1;
    wire::EncodedHeader raw;
    check(wire::encode_header(h,raw,err),"maximum payload and ticket encode");
    check(raw[0]=='B' && raw[8]==2 && raw[10]==3 && raw[14]==32 && raw[32]==255 && raw[39]==31,"fixed little-endian envelope");
    wire::Header parsed;
    check(wire::decode_header(raw,parsed,err) && parsed.ticket==h.ticket && parsed.bytes==h.bytes && parsed.session==h.session,"round trip");
    for (auto kind : {wire::Kind::Hello,wire::Kind::Welcome,wire::Kind::Ping,wire::Kind::Pong,wire::Kind::Close,wire::Kind::Closed,wire::Kind::Error,wire::Kind::Load,wire::Kind::Loaded,wire::Kind::Execute,wire::Kind::Result,wire::Kind::Telemetry}) {
        auto valid=h;
        valid.kind=kind;
        valid.ticket=(kind==wire::Kind::Hello || kind==wire::Kind::Welcome)?0:7;
        valid.bytes=(kind==wire::Kind::Hello || kind==wire::Kind::Welcome)?wire::kIdentityBytes:
                    (kind==wire::Kind::Close || kind==wire::Kind::Closed || kind==wire::Kind::Load)?0:kind==wire::Kind::Error?4:
                    kind==wire::Kind::Loaded?96:kind==wire::Kind::Execute?32:kind==wire::Kind::Result?56:kind==wire::Kind::Telemetry?48:19;
        check(wire::encode_header(valid,raw,err) && wire::decode_header(raw,parsed,err),"each control kind encodes");
    }
    check(wire::encode_header(h,raw,err),"restore valid envelope");
    const auto good=raw;
    raw=good;raw[8]=1;
    check(!wire::decode_header(raw,parsed,err),"older worker version refused before loading");
    for (int index : {0,7,8,9,11}) {
        raw=good; raw[(size_t)index]^=0x80;
        check(!wire::decode_header(raw,parsed,err),"bad magic, version or kind refused");
        check(parsed.bytes==0 && parsed.ticket==0,"no partial header published");
    }
    raw=good; raw[15]=255;
    check(!wire::decode_header(raw,parsed,err),"oversized declaration refused before payload allocation");
    raw=good; for(size_t i=16;i<32;++i) raw[i]=0;
    check(!wire::decode_header(raw,parsed,err),"zero nonce refused");
    raw=good; raw[39]=255;
    check(!wire::decode_header(raw,parsed,err),"ticket overflow refused");
    raw=good; for(size_t i=32;i<40;++i) raw[i]=0;
    check(!wire::decode_header(raw,parsed,err),"missing request ticket refused");
    for (auto kind : {wire::Kind::Hello,wire::Kind::Welcome,wire::Kind::Close,wire::Kind::Closed,wire::Kind::Error,wire::Kind::Load,wire::Kind::Loaded}) {
        auto invalid=h; invalid.kind=kind;
        check(!wire::encode_header(invalid,raw,err),"kind-specific malformed payload shape refused");
    }
    // Deterministic mutations may remain valid, but every accepted envelope must round-trip exactly.
    uint64_t rng=41;
    for(int trial=0;trial<4096;++trial) {
        raw=good;
        rng=rng*6364136223846793005ull+1;
        raw[(size_t)((rng>>32)%raw.size())]^=(uint8_t)(rng|1);
        if(wire::decode_header(raw,parsed,err)) {
            wire::EncodedHeader encoded;
            check(wire::encode_header(parsed,encoded,err) && encoded==raw,"accepted mutation has canonical encoding");
        }
    }
    std::printf("expert wire: %d failures\n",failures);
    return failures?1:0;
}
