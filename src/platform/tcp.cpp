#include "basalt/platform/tcp.hpp"

#include <algorithm>
#include <climits>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace basalt::platform {
namespace {
constexpr uintptr_t invalid = ~(uintptr_t) 0;
#if defined(_WIN32)
using Socket = SOCKET;
using SockLen = int;
int error_code() { return WSAGetLastError(); }
bool retry(int e) { return e == WSAEWOULDBLOCK || e == WSAEINTR || e == WSAEINPROGRESS; }
void close_socket(Socket s) { closesocket(s); }
bool init(std::string& err) {
    struct Runtime {
        WSADATA data{};
        int error = WSAStartup(MAKEWORD(2, 2), &data);
        ~Runtime() { if (!error) WSACleanup(); }
    };
    static Runtime runtime;
    if (!runtime.error) return true;
    err = "TCP startup error " + std::to_string(runtime.error);
    return false;
}
bool nonblocking(Socket s) { u_long on = 1; return ioctlsocket(s, FIONBIO, &on) == 0; }
Socket make_socket() { return WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT); }
#else
using Socket = int;
using SockLen = socklen_t;
int error_code() { return errno; }
bool retry(int e) { return e == EAGAIN || e == EWOULDBLOCK || e == EINTR || e == EINPROGRESS; }
void close_socket(Socket s) { ::close(s); }
bool init(std::string&) { return true; }
bool nonblocking(Socket s) {
    return fcntl(s, F_SETFL, O_NONBLOCK) == 0 && fcntl(s, F_SETFD, FD_CLOEXEC) == 0;
}
Socket make_socket() { return socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP); }
#endif
Socket socket_of(uintptr_t h) { return (Socket) h; }
bool fail(std::string& err, const char* what, int code) {
    err = std::string("TCP ") + what + " error " + std::to_string(code);
    return false;
}
bool address(const TcpEndpoint& endpoint, sockaddr_in& out, std::string& err) {
    if (!init(err)) return false;
    out = {};
    out.sin_family = AF_INET;
    out.sin_port = htons(endpoint.port);
    if (inet_pton(AF_INET, endpoint.address.c_str(), &out.sin_addr) == 1) return true;
    err = "TCP endpoint requires a numeric IPv4 address";
    return false;
}
bool configure(Socket s, std::string& err) {
#if defined(_WIN32)
    if (!SetHandleInformation((HANDLE) s, HANDLE_FLAG_INHERIT, 0))
        return fail(err, "handle inheritance", (int) GetLastError());
#endif
    const int on = 1;
    if (nonblocking(s) && setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*) &on, sizeof(on)) == 0) return true;
    return fail(err, "configure", error_code());
}
bool wait(Socket s, bool writing, TcpDeadline deadline, std::string& err,
          const std::atomic<bool>* stopped = nullptr) {
    for (;;) {
        if (stopped && stopped->load()) { err = "TCP stream shut down"; return false; }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) { err = "TCP deadline expired"; return false; }
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int timeout = (int) std::min<int64_t>(left + 1, INT_MAX);
#if defined(_WIN32)
        WSAPOLLFD item{s, (SHORT) (writing ? POLLWRNORM : POLLRDNORM), 0};
        // Winsock need not wake a pending poll on local shutdown. Bound cancellation latency
        // without shortening the caller's deadline for quiet, healthy connections.
        const int n = WSAPoll(&item, 1, stopped ? std::min(timeout, 20) : timeout);
#else
        pollfd item{s, (short) (writing ? POLLOUT : POLLIN), 0};
        const int n = poll(&item, 1, timeout);
#endif
        if (n > 0) return true; // EOF/error readiness is interpreted by recv/send/SO_ERROR.
        if (!n) continue;
        const int code = error_code();
        if (!retry(code)) return fail(err, "poll", code);
    }
}
}  // namespace

bool parse_tcp_endpoint(const std::string& text, TcpEndpoint& out, std::string& err) {
    out = {};
    const size_t colon = text.find(':');
    if (colon == std::string::npos || colon + 1 == text.size()) { err = "expected IPv4:port"; return false; }
    unsigned port = 0;
    for (size_t i = colon + 1; i < text.size(); ++i) {
        if (text[i] < '0' || text[i] > '9' || port > 6553) { err = "invalid TCP port"; return false; }
        port = port * 10 + (unsigned) (text[i] - '0');
        if (port > 65535) { err = "invalid TCP port"; return false; }
    }
    TcpEndpoint candidate{text.substr(0, colon), (uint16_t) port};
    sockaddr_in addr{};
    if (!address(candidate, addr, err)) return false;
    out = std::move(candidate);
    return true;
}

TcpStream::~TcpStream() { close(); }
TcpStream::TcpStream(TcpStream&& other) noexcept
    : handle_(std::exchange(other.handle_, kInvalid)), stopped_(other.stopped_.load()) {}
TcpStream& TcpStream::operator=(TcpStream&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = std::exchange(other.handle_, kInvalid);
        stopped_.store(other.stopped_.load());
    }
    return *this;
}
void TcpStream::close() noexcept {
    if (valid()) close_socket(socket_of(std::exchange(handle_, kInvalid)));
    stopped_.store(false);
}
void TcpStream::shutdown() noexcept {
    if (!valid() || stopped_.exchange(true)) return;
#if defined(_WIN32)
    ::shutdown(socket_of(handle_), SD_BOTH);
#else
    ::shutdown(socket_of(handle_), SHUT_RDWR);
#endif
}
bool TcpStream::connect(const TcpEndpoint& endpoint, TcpDeadline deadline, std::string& err) {
    close();
    if (std::chrono::steady_clock::now() >= deadline) { err = "TCP deadline expired"; return false; }
    sockaddr_in addr{};
    if (!address(endpoint, addr, err)) return false;
    if (!endpoint.port) { err = "TCP connect requires a nonzero port"; return false; }
    const Socket s = make_socket();
    if ((uintptr_t) s == invalid) return fail(err, "socket", error_code());
    handle_ = (uintptr_t) s;
    bool ok = configure(s, err);
    if (ok && ::connect(s, (sockaddr*) &addr, sizeof(addr)) != 0) {
        const int code = error_code();
        ok = retry(code) ? wait(s, true, deadline, err) : fail(err, "connect", code);
        if (ok) {
            int result = 0;
            SockLen size = sizeof(result);
            if (getsockopt(s, SOL_SOCKET, SO_ERROR, (char*) &result, &size) != 0) ok = fail(err, "connect", error_code());
            else if (result) ok = fail(err, "connect", result);
        }
    }
    if (!ok) close();
    return ok;
}
bool TcpStream::read_exact(void* data, size_t bytes, TcpDeadline deadline, std::string& err) {
    if (!valid() || (bytes && !data)) { err = "invalid TCP read"; return false; }
    auto* dst = (char*) data;
    while (bytes) {
        if (!wait(socket_of(handle_), false, deadline, err, &stopped_)) return false;
        const int n = (int) recv(socket_of(handle_), dst, (int) std::min<size_t>(bytes, INT_MAX), 0);
        if (n == 0) { shutdown(); err = "TCP peer closed"; return false; }
        if (n < 0) { const int code = error_code(); if (retry(code)) continue; return fail(err, "read", code); }
        dst += n;
        bytes -= (size_t) n;
    }
    return true;
}
bool TcpStream::probe_input(bool& ready,std::string& err) {
    ready=false;
    if(!valid()) {err="TCP stream is closed";return false;}
    char byte=0;
    const int n=(int)::recv(socket_of(handle_),&byte,1,MSG_PEEK);
    if(n==0) shutdown();
    if(n>=0) {ready=true;return true;}
    const int code=error_code();
    if(retry(code)) return true;
    return fail(err,"peek",code);
}
bool TcpStream::write_all(const void* data, size_t bytes, TcpDeadline deadline, std::string& err) {
    if (!valid() || (bytes && !data)) { err = "invalid TCP write"; return false; }
    const auto* src = (const char*) data;
    while (bytes) {
        if (!wait(socket_of(handle_), true, deadline, err, &stopped_)) return false;
#if defined(_WIN32)
        const int flags = 0;
#else
        const int flags = MSG_NOSIGNAL;
#endif
        const int n = (int) send(socket_of(handle_), src, (int) std::min<size_t>(bytes, INT_MAX), flags);
        if (n == 0) { err = "TCP peer closed during write"; return false; }
        if (n < 0) { const int code = error_code(); if (retry(code)) continue; return fail(err, "write", code); }
        src += n;
        bytes -= (size_t) n;
    }
    return true;
}

TcpListener::~TcpListener() { close(); }
void TcpListener::close() noexcept {
    if (handle_ != invalid) close_socket(socket_of(std::exchange(handle_, invalid)));
    port_ = 0;
}
bool TcpListener::open(const TcpEndpoint& endpoint, std::string& err) {
    close();
    sockaddr_in addr{};
    if (!address(endpoint, addr, err)) return false;
    const Socket s = make_socket();
    if ((uintptr_t) s == invalid) return fail(err, "socket", error_code());
    handle_ = (uintptr_t) s;
    const int on = 1;
#if defined(_WIN32)
    const int option = SO_EXCLUSIVEADDRUSE;
#else
    const int option = SO_REUSEADDR;
#endif
    bool ok = setsockopt(s, SOL_SOCKET, option, (const char*) &on, sizeof(on)) == 0 && nonblocking(s);
    if (!ok) fail(err, "listener configure", error_code());
    if (ok && (::bind(s, (sockaddr*) &addr, sizeof(addr)) != 0 || ::listen(s, 1) != 0)) ok = fail(err, "listen", error_code());
    SockLen size = sizeof(addr);
    if (ok && getsockname(s, (sockaddr*) &addr, &size) != 0) ok = fail(err, "local address", error_code());
    if (ok) port_ = ntohs(addr.sin_port);
    else close();
    return ok;
}
bool TcpListener::accept(TcpStream& out, TcpDeadline deadline, std::string& err) {
    out.close();
    if (handle_ == invalid) { err = "invalid TCP listener"; return false; }
    for (;;) {
        if (!wait(socket_of(handle_), false, deadline, err)) return false;
#if defined(_WIN32)
        const Socket s = ::accept(socket_of(handle_), nullptr, nullptr);
#else
        const Socket s = ::accept4(socket_of(handle_), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
#endif
        if ((uintptr_t) s != invalid) {
            if (!configure(s, err)) { close_socket(s); return false; }
            out.handle_ = (uintptr_t) s;
            return true;
        }
        const int code = error_code();
        if (!retry(code)) return fail(err, "accept", code);
    }
}

}  // namespace basalt::platform
