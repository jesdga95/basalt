#include "basalt/core/sha256.hpp"
#include <cstdio>
#include <string>

int main() {
    int failures=0;
    const auto check=[&](const std::string& input,const char* expected) {
        const auto actual=basalt::core::sha256_hex(basalt::core::sha256(input.data(),input.size()));
        if (actual!=expected) { std::printf("FAIL SHA-256 length %zu: %s\n",input.size(),actual.c_str()); ++failures; }
    };
    check("","e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    check("abc","ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq","248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    check(std::string(1000000,'a'),"cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    std::printf("SHA-256: %d failures\n",failures);
    return failures?1:0;
}
