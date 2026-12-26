// src/core/kv_reservoir.cpp - the driver as a reservoir's page source (kv_reservoir.hpp).
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::core {

PageSource vmm_page_source(bool host) {
    PageSource s;
    s.create = host ? vmm::create_host : vmm::create;
    s.release = [](unsigned long long h) { vmm::release(h); };
    return s;
}

}  // namespace basalt::core
