#include "basalt/platform/tcp.hpp"
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
using namespace basalt::platform;
int failures=0;
void check(bool ok,const char* what) { if(!ok) { std::printf("FAIL: %s\n",what); ++failures; } }
auto deadline(int ms=2000) { return std::chrono::steady_clock::now()+std::chrono::milliseconds(ms); }
}
int main() {
    std::string err;
    TcpEndpoint endpoint;
    for(const char* bad : {"localhost:1","127.0.0.1:","127.0.0.1:-1","127.0.0.1:65536","127.0.0.1:99999999999999999","::1:80","256.1.1.1:2"})
        check(!parse_tcp_endpoint(bad,endpoint,err),"invalid endpoint refused");
    check(parse_tcp_endpoint("127.0.0.1:0",endpoint,err),"ephemeral endpoint");
    TcpListener listener;
    if(!listener.open(endpoint,err)) { std::printf("listen: %s\n",err.c_str()); return 1; }
    check(listener.port()!=0,"listener reports assigned port");
    TcpStream none;
    check(!listener.accept(none,deadline(5),err),"accept deadline");
    endpoint.port=listener.port();
    TcpStream client,server;
    check(client.connect(endpoint,deadline(),err),"connect");
    check(listener.accept(server,deadline(),err),"accept");
    char byte=0;
    bool input=true;
    check(server.probe_input(input,err) && !input,"nonblocking empty probe");
    byte=19;
    check(client.write_all(&byte,1,deadline(),err) && server.probe_input(input,err) && input,"probe sees input");
    byte=0;
    check(server.read_exact(&byte,1,deadline(),err) && byte==19,"probe does not consume input");
    check(!server.read_exact(&byte,1,deadline(10),err) && err.find("deadline")!=std::string::npos,"stalled read times out");
    check(!server.read_exact(nullptr,1,deadline(),err),"null nonempty read refused");
    std::vector<uint8_t> sent(4u<<20),got(sent.size());
    for(size_t i=0;i<sent.size();++i) sent[i]=(uint8_t)(i*37);
    bool wrote=false;
    std::thread writer([&]{std::string detail; wrote=client.write_all(sent.data(),sent.size(),deadline(),detail);});
    check(server.read_exact(got.data(),got.size(),deadline(),err),"large receive over short reads");
    writer.join();
    check(wrote && got==sent,"large stream payload exact");
    TcpStream moved(std::move(client));
    check(!client.valid() && moved.valid(),"move transfers ownership");
    std::atomic<bool> waiting{false};
    bool read_ok=true;
    std::thread reader([&]{std::string detail; waiting.store(true); read_ok=server.read_exact(&byte,1,deadline(5000),detail);});
    while(!waiting.load()) std::this_thread::yield();
    const auto wake_by = deadline(1500);
    server.shutdown();
    reader.join();
    check(!read_ok && std::chrono::steady_clock::now() < wake_by,"shutdown interrupts pending I/O before its deadline");
    server.close();
    check(moved.probe_input(input,err) && input,"probe detects peer EOF");
    check(!moved.read_exact(&byte,1,deadline(),err),"peer close detected");
    client = std::move(moved);
    check(!client.write_all(sent.data(),sent.size(),deadline(),err),"closed peer fails without broken-pipe signal");
    check(client.connect(endpoint,deadline(),err) && listener.accept(server,deadline(),err),"reuse after EOF and shutdown");
    check(client.write_all(&byte,1,deadline(),err) && server.read_exact(&byte,1,deadline(),err),"new connection is live");
    server.close();
    check(!client.read_exact(&byte,1,deadline(),err),"read detects EOF without probing");
    check(!client.write_all(&byte,1,deadline(),err),"single-byte write refused after EOF");
    client.close();
    listener.close();
    check(!client.connect(endpoint,deadline(100),err),"refused connect reported");
    check(!client.connect({"127.0.0.1",0},deadline(),err),"zero destination port refused");
    std::printf("TCP: %d failures\n",failures);
    return failures?1:0;
}
