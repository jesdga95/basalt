#pragma once

#include <atomic>
#include "basalt/platform/clock.hpp"
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::platform {

using TcpDeadline = std::chrono::steady_clock::time_point;
struct TcpEndpoint { std::string address; uint16_t port = 0; };
/// Numeric IPv4:port. Port zero is useful for a listener that reports its assigned port.
bool parse_tcp_endpoint(const std::string& text, TcpEndpoint& out, std::string& err);

class TcpListener;
class TcpStream {
public:
    TcpStream() = default;
    ~TcpStream();
    TcpStream(const TcpStream&) = delete;
    TcpStream& operator=(const TcpStream&) = delete;
    TcpStream(TcpStream&& other) noexcept;
    TcpStream& operator=(TcpStream&& other) noexcept;
    bool connect(const TcpEndpoint& endpoint, TcpDeadline deadline, std::string& err);
    bool read_exact(void* data, size_t bytes, TcpDeadline deadline, std::string& err);
    /// Nonblocking peek. Input or EOF sets ready; no byte is consumed. One I/O driver at a time.
    bool probe_input(bool& ready,std::string& err);
    bool write_all(const void* data, size_t bytes, TcpDeadline deadline, std::string& err);
    /// May run beside I/O to wake it. Join the I/O driver before close, move or destruction.
    void shutdown() noexcept;
    void close() noexcept;
    bool valid() const { return handle_ != kInvalid; }
private:
    friend class TcpListener;
    static constexpr uintptr_t kInvalid = ~(uintptr_t) 0;
    uintptr_t handle_ = kInvalid;
    // The worker protocol has no half-close. EOF and local shutdown both end the session.
    std::atomic<bool> stopped_{false};
};

class TcpListener {
public:
    TcpListener() = default;
    ~TcpListener();
    TcpListener(const TcpListener&) = delete;
    TcpListener& operator=(const TcpListener&) = delete;
    bool open(const TcpEndpoint& endpoint, std::string& err);
    bool accept(TcpStream& out, TcpDeadline deadline, std::string& err);
    uint16_t port() const { return port_; }
    void close() noexcept;
private:
    uintptr_t handle_ = ~(uintptr_t) 0;
    uint16_t port_ = 0;
};

}  // namespace basalt::platform
