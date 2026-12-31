// A staging error must reach the caller and leave the worker ready for the next request.
#include "models/deepseek41/prefill_internal.hpp"

#include <string>
#include <system_error>

int main() {
    using namespace basalt::models::deepseek41::prefill_detail;
    StageWorker worker;
    EngramTiming timing;
    std::string err;
    if (!worker.start(err)) return 1;
    const auto fail = [](std::string&, EngramTiming&) -> bool {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
    };
    if (!worker.post(fail) || worker.wait(err, timing) || err.empty() || worker.outstanding()) return 2;
    if (!worker.post(fail)) return 3;
    worker.drain();
    if (!worker.post([](std::string&, EngramTiming& t) { t.io = 1; return true; })) return 4;
    if (!worker.wait(err, timing) || !err.empty() || timing.io != 1) return 5;
    return 0;
}
