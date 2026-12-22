#pragma once
#include "basalt/platform/dynlib.hpp"
#include "basalt/core/expert_telemetry.hpp"
#include <string>
#include <vector>
#include <utility>

namespace basalt::core {
class Nvml {
public:
    struct Snap {
        std::string name;
        double power_limit_w = -1, power_max_w = -1;
        double power_enforced_w = -1;   // the limit the driver applies now (the management limit when it cannot say)
        double effective_power_limit_w() const { return power_limit_w > 0 ? power_limit_w : power_enforced_w; }
        double vram_gib = -1;
        int sm_mhz = -1, mem_mhz = -1;
        int pcie_gen = -1, pcie_width = -1;   // the link's maximum generation and its current width: the generation drops at idle, the width does not, and the
                                          // maximum width is the card's, not the slot's
    };

    bool open() {
        lib_ = platform::DynLib::open_nvml();
        if (!lib_) return false;
        init_ = lib_.sym<int (*)()>("nvmlInit_v2");
        shut_ = lib_.sym<int (*)()>("nvmlShutdown");
        drv_ = lib_.sym<int (*)(char*, unsigned)>("nvmlSystemGetDriverVersion");
        cuda_ = lib_.sym<int (*)(int*)>("nvmlSystemGetCudaDriverVersion");
        count_ = lib_.sym<int (*)(unsigned*)>("nvmlDeviceGetCount_v2");
        handle_ = lib_.sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
        name_ = lib_.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetName");
        plim_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetPowerManagementLimit");
        pcon_ = lib_.sym<int (*)(void*, unsigned*, unsigned*)>("nvmlDeviceGetPowerManagementLimitConstraints");
        clk_ = lib_.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetClockInfo");
        enf_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetEnforcedPowerLimit");
        mem_ = lib_.sym<int (*)(void*, MemInfo*)>("nvmlDeviceGetMemoryInfo");
        bus_ = lib_.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
        maxgen_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetMaxPcieLinkGeneration");
        maxwid_ = lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
        if (!init_ || !count_ || !handle_ || init_() != 0) return false;
        initialized_=true;
        unsigned n = 0;
        if (count_(&n) != 0) return false;
        for (unsigned i = 0; i < n; ++i) {
            void* d = nullptr;
            if (handle_(i, &d) == 0) {dev_.push_back(d);indices_.push_back(i);}
        }
        ok_ = true;
        return true;
    }
    ~Nvml() {
        if (initialized_ && shut_) shut_();
    }
    bool ok() const { return ok_; }
    std::vector<ExpertGpuTelemetry> telemetry() const {
        std::vector<ExpertGpuTelemetry> out;
        if(!ok_) return out;
        const auto utilization=lib_.sym<int (*)(void*, Utilization*)>("nvmlDeviceGetUtilizationRates");
        const auto power=lib_.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetPowerUsage");
        const auto temp=lib_.sym<int (*)(void*, unsigned, unsigned*)>("nvmlDeviceGetTemperature");
        const auto uuid=lib_.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetUUID");
        for(size_t i=0;i<dev_.size();++i) {
            void* h=dev_[i];
            ExpertGpuTelemetry g;unsigned value=0;
            if(indices_[i]>=64) continue;
            g.index=indices_[i];
            char text[96]={};
            if(name_ && name_(h,text,sizeof text)==0) g.name=text;
            if(uuid && uuid(h,text,sizeof text)==0) g.uuid=text;
            MemInfo m{};Utilization u{};
            if(mem_ && mem_(h,&m)==0) {g.used=m.used;g.total=m.total;}
            if(utilization && utilization(h,&u)==0) g.util=u.gpu;
            if(power && power(h,&value)==0) g.power_mw=value;
            if(plim_ && plim_(h,&value)==0) g.limit_mw=value;
            if(temp && temp(h,0,&value)==0) g.temperature=value;
            if(clk_ && clk_(h,1,&value)==0) g.sm_mhz=value;
            if(clk_ && clk_(h,2,&value)==0) g.mem_mhz=value;
            out.push_back(std::move(g));
        }
        return out;
    }
    size_t count() const { return dev_.size(); }
    std::string driver() const {
        char b[96] = {0};
        if (ok_ && drv_ && drv_(b, sizeof b) == 0) return b;
        return "unknown";
    }
    std::string cuda_driver() const {
        int v = 0;
        if (ok_ && cuda_ && cuda_(&v) == 0) return std::to_string(v / 1000)+"."+std::to_string((v % 1000) / 10);
        return "unknown";
    }
    Snap snap(size_t i) const { return i < dev_.size() ? snap_of(dev_[i]) : Snap{}; }
    /// The card at a PCI bus id (as the CUDA runtime prints it); false when NVML does not know it.
    bool snap_bus(const std::string& id, Snap& out) const {
        void* h = nullptr;
        if (!ok_ || !bus_ || bus_(id.c_str(), &h) != 0) return false;
        out = snap_of(h);
        return true;
    }

private:
    struct Utilization { unsigned gpu, memory; };
    struct MemInfo {
        unsigned long long total, free, used;
    };
    Snap snap_of(void* h) const {
        Snap s;
        if (!ok_ || h == nullptr) return s;
        char nm[128] = {0};
        if (name_ && name_(h, nm, sizeof nm) == 0) s.name = nm;
        unsigned mw = 0, lo = 0, hi = 0;
        if (plim_ && plim_(h, &mw) == 0) s.power_limit_w = mw / 1000.0;
        if (pcon_ && pcon_(h, &lo, &hi) == 0) s.power_max_w = hi / 1000.0;
        s.power_enforced_w = s.power_limit_w;
        if (enf_ && enf_(h, &mw) == 0) s.power_enforced_w = mw / 1000.0;
        MemInfo mi{};
        if (mem_ && mem_(h, &mi) == 0) s.vram_gib = (double) mi.total / (double) (1ull << 30);
        unsigned c = 0;
        if (clk_ && clk_(h, 1, &c) == 0) s.sm_mhz = (int) c;    // NVML_CLOCK_SM
        if (clk_ && clk_(h, 2, &c) == 0) s.mem_mhz = (int) c;   // NVML_CLOCK_MEM
        if (maxgen_ && maxgen_(h, &c) == 0) s.pcie_gen = (int) c;
        if (maxwid_ && maxwid_(h, &c) == 0) s.pcie_width = (int) c;
        return s;
    }
    platform::DynLib lib_;
    bool ok_ = false,initialized_=false;
    std::vector<void*> dev_;
    std::vector<unsigned> indices_;
    int (*enf_)(void*, unsigned*) = nullptr;
    int (*mem_)(void*, MemInfo*) = nullptr;
    int (*bus_)(const char*, void**) = nullptr;
    int (*maxgen_)(void*, unsigned*) = nullptr;
    int (*maxwid_)(void*, unsigned*) = nullptr;
    int (*init_)() = nullptr;
    int (*shut_)() = nullptr;
    int (*drv_)(char*, unsigned) = nullptr;
    int (*cuda_)(int*) = nullptr;
    int (*count_)(unsigned*) = nullptr;
    int (*handle_)(unsigned, void**) = nullptr;
    int (*name_)(void*, char*, unsigned) = nullptr;
    int (*plim_)(void*, unsigned*) = nullptr;
    int (*pcon_)(void*, unsigned*, unsigned*) = nullptr;
    int (*clk_)(void*, int, unsigned*) = nullptr;
};

}
