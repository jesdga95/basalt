// basalt-bench: the standard benchmark. It starts the engine as a child process and drives it over its
// stdin/stdout protocol (GEN requests, T / DONE lines) with pre-tokenized fixtures, so the tokenizer and the
// chat template cannot move the numbers. Decode fixtures run in a fixed order (draft state carries across
// requests), prefill runs on scaled, cache-busted prompts, and an optional quality session reports PPL / KLD.
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "basalt/platform/cpu.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/host_rates.hpp"
#include "basalt/program/engine_session.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"
#include "quality_suite.hpp"
#include "basalt_version.h"

#include <errno.h>

#ifndef BASALT_BENCH_ENGINE
#define BASALT_BENCH_ENGINE ""
#endif
#ifndef BASALT_BENCH_FIXTURES
#define BASALT_BENCH_FIXTURES "data/bench"
#endif
#if __has_include("basalt_git.h")
#include "basalt_git.h"
#include "basalt/log.hpp"
#endif
#ifndef BASALT_BENCH_GIT
#define BASALT_BENCH_GIT "unknown"
#endif
#ifndef BASALT_BENCH_DIRTY
#define BASALT_BENCH_DIRTY 0
#endif
#ifndef BASALT_BENCH_BUILD_TYPE
#define BASALT_BENCH_BUILD_TYPE "unknown"
#endif
#ifndef BASALT_BENCH_CUDA
#define BASALT_BENCH_CUDA "unknown"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace basalt::program;

namespace {

// ---------------------------------------------------------------------------------------------- small helpers

// Without --engine / --fixtures: the install's own (an unpacked release has them beside this program), else the build's.
// The device the hardware measurements run through follows the same rule.
std::string engine_default() { return default_engine(basalt::platform::module_path(), BASALT_BENCH_ENGINE); }
std::string device_default() { return default_beside(basalt::platform::module_path(), "basalt-device", BASALT_BENCH_DEVICE); }
std::string fixtures_default() { return default_fixtures(basalt::platform::install_root(), BASALT_BENCH_FIXTURES); }

std::string fmt(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s((size_t) std::max(n, 0), '\0');
    std::vsnprintf(s.data(), s.size() + 1, f, ap2);
    va_end(ap2);
    return s;
}

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

using basalt::program::json_quote;

// Streaming JSON writer: commas and key/value pairing are tracked here.
class JW {
public:
    void begin_obj() { pre(); s_ += '{'; first_.push_back(true); }
    void end_obj() { s_ += '}'; first_.pop_back(); }
    void begin_arr() { pre(); s_ += '['; first_.push_back(true); }
    void end_arr() { s_ += ']'; first_.pop_back(); }
    void key(const std::string& k) { pre(); s_ += json_quote(k); s_ += ':'; key_ = true; }
    void str(const std::string& v) { pre(); s_ += json_quote(v); }
    void num(double v) {
        pre();
        s_ += std::isfinite(v) ? fmt("%.6g", v) : std::string("null");
    }
    void integer(long long v) { pre(); s_ += std::to_string(v); }
    void boolean(bool v) { pre(); s_ += v ? "true" : "false"; }
    const std::string& text() const { return s_; }

private:
    void pre() {
        if (key_) { key_ = false; return; }
        if (!first_.empty()) {
            if (!first_.back()) s_ += ',';
            first_.back() = false;
        }
    }
    std::string s_;
    std::vector<bool> first_;
    bool key_ = false;
};

// ---------------------------------------------------------------------------------------------- NVML (dlopen)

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
        lib_ = basalt::platform::DynLib::open_nvml();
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
        unsigned n = 0;
        if (count_(&n) != 0) return false;
        for (unsigned i = 0; i < n; ++i) {
            void* d = nullptr;
            if (handle_(i, &d) == 0) dev_.push_back(d);
        }
        ok_ = true;
        return true;
    }
    ~Nvml() {
        if (ok_ && shut_) shut_();
    }
    bool ok() const { return ok_; }
    size_t count() const { return dev_.size(); }
    std::string driver() const {
        char b[96] = {0};
        if (ok_ && drv_ && drv_(b, sizeof b) == 0) return b;
        return "unknown";
    }
    std::string cuda_driver() const {
        int v = 0;
        if (ok_ && cuda_ && cuda_(&v) == 0) return fmt("%d.%d", v / 1000, (v % 1000) / 10);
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
    basalt::platform::DynLib lib_;
    bool ok_ = false;
    std::vector<void*> dev_;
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

// ---------------------------------------------------------------------------------------------- options

struct Options {
    std::string engine, model, config, fixtures, format = "md", logs, kld_base, power_label;
    std::vector<std::pair<std::string, std::string>> sets;
    std::vector<std::string> passthrough;
    std::string spec;                    // --spec N: the engine argument of the same name
    std::string gpu, gpu_mode, gpu_share;   // --gpu, --gpu-mode, --gpu-share: the cards (gpu_select.hpp); one after -- wins
    std::vector<std::string> decode;     // -t: conv, struct, prose
    std::vector<long long> depths;       // -p: prefill depths in tokens
    bool sel_decode = false, sel_prefill = false;
    int reps = 1;
    bool kld = false, quality = false, smoke = false, no_windows = false, print_command = false;
    bool community = false, hardware = false;
    std::string submitter;
    std::string community_dir;           // --community-dir: the community folder the run file is written under
    int kld_chunks = 20, kld_t = 3;
    std::string quality_ref;
    int quality_top = 256;
    basalt::program::quality::RoleFilter quality_role = basalt::program::quality::RoleFilter::Assistant;
    int quality_max_context = 5120;
    bool quality_max_context_set = false;
    int quality_boot = 2000;
    bool quality_mod_set = false;
    unsigned long long seed = 0;         // --seed N: the sampling seed of every decode request (0: the engine seeds from the clock)
};

void usage(const std::string& engine) {
    std::printf(
        "basalt-bench - the standard benchmark: decode fixtures, prefill depths, quality suite, wikitext KLD gate\n"
        "\n"
        "usage: basalt-bench (--model FILE.basalt | --config FILE) [options] [-- ENGINE ARGS...]\n"
        "\n"
        "what to run (default: -p 16384 -t conv,struct,prose; giving one of -p / -t runs only what is given)\n"
        "  -t LIST            decode fixtures, any of conv,struct,prose,grammar (grammar is opt-in: runs struct.ids\n"
        "                     under a matching JSON-array schema and passes --grammar on unless overridden); they\n"
        "                     always run in that order, because draft state carries across requests: one fixture\n"
        "                     alone does not match a full run\n"
        "  -p LIST            prefill depths in tokens (16384,32768,65536,131072; 32k style also accepted)\n"
        "  -r N               repetitions of the whole set (default 1); with N > 1 the table shows mean +- stddev\n"
        "                     and the first repetition is the cold one\n"
        "  --quality FILE     the quality suite against a stored BF16 .safetensors reference: KLD / top-1 / PPL\n"
        "                     with conversation-level bootstrap error bars. Alone it runs only the quality suite;\n"
        "                     with -p / -t it runs after them\n"
        "  --smoke            quality suite: fixed smoke slice (every 20th conversation shorter than 5000 tokens)\n"
        "  --quality-top K    quality suite: top-K ids written per row by the engine (default 256, 1..256)\n"
        "  --quality-role R   quality suite: rows to score: assistant (default), other, or all\n"
        "  --quality-max-context N  quality suite: --max-context N for the engine (unless overridden after --)\n"
        "                     and skip conversations longer than N (default 5120)\n"
        "  --quality-boot B   quality suite: conversation bootstrap resamples, fixed seed 0 (default 2000)\n"
        "  --kld [N]          the wikitext KLD gate on N chunks (default 20): PPL / KLD / top-1 against --kld-base,\n"
        "                     through the decode path, adaptation off, --spec 5. Alone it runs\n"
        "                     only the gate; with -p / -t it runs after them\n"
        "  --kld-base FILE    llama.cpp KL-divergence base for the wikitext KLD gate\n"
        "  --kld-t T          tokens per verify window in the wikitext KLD gate (default 3)\n"
        "  --seed N           sampling seed (N >= 1) sent with every decode request, so the sampled fixtures\n"
        "                     (conv, prose) give the same text on every run; without it each request is seeded\n"
        "                     from the clock\n"
        "\n"
        "community row\n"
        "  --community        the fixed preset \"community-1\" for the public benchmark table: the three decode\n"
        "                     fixtures, a 16384-token prefill and a 65536-token prefill, once each, with int8 KV cache\n"
        "                     where the model takes it, else the KV format the model's adapter names for community rows, else its own default (the row records the model and the\n"
        "                     KV format used), and the engine's own defaults otherwise (no warm-up, no repetition, drafting at its\n"
        "                     default). The decode fixtures and each prefill run in their own fresh engine process, so\n"
        "                     every number is cold. Prints the table, writes the row to its own file, runs/MODEL/ID.json, and prints it; the ID is a hash of the\n"
        "                     setup (submitter, model, quant, GPUs, CPU, RAM, system), so a run of the same setup overwrites its file and keeps its notes. prefill_16k_tps and\n"
        "                     prefill_64k_tps = engine tokens/s of those requests; the row also records the CPU, the RAM read speed and, per GPU, the\n"
        "                     PCIe link (maximum generation and width) and the pinned host-to-device copy speed, measured before the engine starts; decode_tps = tokens / decode time\n"
        "                     summed over conv, struct and prose (token-weighted); the per-fixture decode speeds, acceptance and draft length and the engine\n"
        "                     arguments are recorded too. Needs NVML for the GPU names, VRAM and enforced power limits. Only\n"
        "                     --model, --submitter, --community-dir, --fixtures, --logs and --print-command may be given with it:\n"
        "                     any other option or engine flag would make rows incomparable and is refused\n"
        "  --submitter NAME   the name shown in the table, written into the row (required with --community)\n"
        "  --community-dir DIR  the community folder the run file is written under, DIR/runs/MODEL/ID.json (default: docs/community\n"
        "                     of the checkout this build came from); when it cannot be written the row is printed instead\n"
        "\n"
        "  --hardware         measure and print this machine's CPU, RAM read speed and, per GPU, PCIe link and\n"
        "                     host-to-device copy speed (the figures --community records), then exit; no model, no engine\n"
        "\n"
        "engine\n"
        "  --model FILE       a .basalt model file\n"
        "  --config FILE      read the model, GPUs and engine flags from a single-model serve config (needs Python).\n"
        "                     Command-line flags win. Cannot be used with --model, --community or --hardware\n"
        "  --gpu A,B,..|all   the GPUs, as for the server and the engine (default: GPU 0 alone); --gpu-mode MODE and\n"
        "                     --gpu-share A,B,.. as for the engine (two or more GPUs need a mode; --community takes all three). Every\n"
        "                     other --flag is an engine flag, passed on as given (same names as `basalt`; the engine\n"
        "                     rejects a bad one at startup); --print-command shows the command and exits\n"
        "  --engine BIN       engine binary (default: basalt beside this program, else the build's)\n"
        "  --set \"F V ...\"    FLAG VALUE pairs that replace or add engine arguments (repeatable)\n"
        "  --spec N           speculation window for the engine (--spec N, e.g. 7; also --spec after --); without it\n"
        "                     the engine default (speculation with the pack drafter, window 8); --spec 0 is a\n"
        "                     plain-decode baseline\n"
        "  -- ARGS...         the same engine arguments, after --: replacing and adding flags\n"
        "  built in (only what the measurement needs, each replaced by giving the flag): --max-context sized\n"
        "  to the fixtures\n"
        "\n"
        "output\n"
        "  -o md|json         a markdown table (default), or the full detail as JSON on stdout: per-repetition\n"
        "                     values, tokens, drafted, accepted, ms/window, verify ms by window width, GPU names,\n"
        "                     driver, clocks, model, expert tiers, engine arguments, lossy flags\n"
        "  --power-label W    the power limit to print, instead of the one read from the GPU\n"
        "  --logs DIR         keep the engine log, the draft log and the quality rows there\n"
        "  --no-windows       do not ask the engine for the per-window log (no window statistics)\n"
        "  progress goes to stderr\n"
        "\n"
        "fixtures (--fixtures DIR, default %s)\n"
        "  conv.ids struct.ids prose.ids   one line each: the comma-separated token ids of the chat-templated\n"
        "                                  prompt (thinking off, generation prompt added)\n"
        "  prefill.ids                     three lines: the ids before the body, the body, the ids after the body;\n"
        "                                  the body is the 16384-token depth, cut or repeated to the asked depth,\n"
        "                                  and 4 random ids are inserted before it so the prompt cache cannot match\n"
        "  Prompts: conv  \"Explain how a B-tree differs from an LSM tree, with a worked example of\n"
        "  each. About 600 words.\" (1200 tokens, temperature 0.6); struct  the JSON-array prompt (up to 8192 tokens,\n"
        "  temperature 0); prose  \"Write an essay on the Odyssey.\" (1200 tokens,\n"
        "  temperature 0.6); prefill  40000 characters of filler as the body, then \"In one sentence, what is this\n"
        "  document?\".\n"
        "  Make the files once, on a machine with the model, with the server's own tokenizer and template:\n"
        "    python3 -c \"import sys; sys.path[:0]=['.','tools']; from tokenizer import Tokenizer;\n"
        "      from serve.frontend import ChatTemplate; t=Tokenizer.from_gguf(GGUF_SHARD_1);\n"
        "      c=ChatTemplate.from_file('serve/chat_template.jinja'); r=lambda p: t.encode(c.render(\n"
        "      [{'role':'user','content':p}], enable_thinking=False), parse_special=True)\n"
        "      print(','.join(map(str, r(PROMPT))))\"\n"
        "  (for prefill, render with a marker in place of the body and split the ids around it)\n",
        fixtures_default().c_str());
    // the engine's flags are defined once, in the engine: print its own help
    std::string bin = engine.empty() ? engine_default() : engine;
    if (!bin.empty() && fs::exists(bin)) {
        std::printf("\nEngine flags (passed to basalt):\n");
        std::fflush(stdout);
        if (const auto help = basalt::platform::capture_output({bin, "--help"}, true)) std::fputs(help->c_str(), stdout);
    }
}

// The --submitter a community row needs, as the table checker accepts it; empty when fine, else the message (also in err).
std::string community_submitter_error(const Options& o, std::string& err) {
    std::string who = o.submitter;
    for (char& c : who) c = (char) std::toupper((unsigned char) c);
    if (who.find_first_not_of(" \t") == std::string::npos || who == "YOUR_NAME")
        err = "--community needs --submitter NAME, the name shown in the table";
    else if (o.submitter.size() > 40) err = "--submitter must be at most 40 characters";
    else
        for (unsigned char c : o.submitter)
            if (c < 0x20 || c == 0x7f || std::isspace(c)) err = "--submitter must be one name with no spaces or control characters";
    return err;
}

bool parse_args(int argc, char** argv, Options& o, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) { err = std::string(what) + " needs a value"; return ""; }
            return argv[++i];
        };
        if (a == "--") {
            for (++i; i < argc; ++i) o.passthrough.push_back(argv[i]);
        } else if (a == "--help" || a == "-h") {
            std::string engine;
            for (int k = 1; k + 1 < argc; ++k)
                if (std::string(argv[k]) == "--engine") engine = argv[k + 1];
            usage(engine);
            std::exit(0);
        } else if (a == "--model") o.model = next("--model");
        else if (a == "--config" || a.rfind("--config=", 0) == 0) {
            if (!o.config.empty()) { err = "give --config only once"; return false; }
            o.config = a == "--config" ? next("--config") : a.substr(9);
            if (o.config.empty() || o.config.rfind("--", 0) == 0) { err = "--config needs a file"; return false; }
        } else if (a == "--engine") o.engine = next("--engine");
        else if (a == "--spec") o.spec = next("--spec");
        else if (a == "--community") o.community = true;
        else if (a == "--gpu") o.gpu = next("--gpu");
        else if (a == "--gpu-mode") o.gpu_mode = next("--gpu-mode");
        else if (a == "--gpu-share") o.gpu_share = next("--gpu-share");
        else if (a == "--hardware") o.hardware = true;
        else if (a == "--submitter") o.submitter = next("--submitter");
        else if (a == "--community-dir") o.community_dir = next("--community-dir");
        else if (a == "--fixtures") o.fixtures = next("--fixtures");
        else if (a == "-o") o.format = next("-o");
        else if (a == "--power-label") o.power_label = next("--power-label");
        else if (a == "--logs") o.logs = next("--logs");
        else if (a == "--kld-base") { o.kld_base = next("--kld-base"); o.quality_mod_set = true; }
        else if (a == "--no-windows") o.no_windows = true;
        else if (a == "-r") o.reps = std::atoi(next("-r").c_str());
        else if (a == "--seed") {
            const std::string v = next("--seed");
            if (!all_digits(v.c_str()) || std::strtoull(v.c_str(), nullptr, 10) == 0) { err = "--seed needs an integer >= 1"; return false; }
            o.seed = std::strtoull(v.c_str(), nullptr, 10);
        } else if (a == "--kld-t") { o.kld_t = std::atoi(next("--kld-t").c_str()); o.quality_mod_set = true; }
        else if (a == "--smoke") { o.smoke = true; o.quality_mod_set = true; }
        else if (a == "--quality-top") { o.quality_top = std::atoi(next("--quality-top").c_str()); o.quality_mod_set = true; }
        else if (a == "--quality-role") {
            const std::string r = next("--quality-role");
            if (err.empty() && !basalt::program::quality::parse_role_filter(r, o.quality_role)) {
                err = "--quality-role takes assistant, other, or all";
                return false;
            }
            o.quality_mod_set = true;
        } else if (a == "--quality-max-context") {
            o.quality_max_context = std::atoi(next("--quality-max-context").c_str());
            o.quality_max_context_set = true;
            o.quality_mod_set = true;
        } else if (a == "--quality-boot") {
            o.quality_boot = std::atoi(next("--quality-boot").c_str());
            o.quality_mod_set = true;
        }
        else if (a == "-p") {
            o.sel_prefill = true;
            for (const auto& d : split(next("-p"), ',')) {
                long long t = 0;
                if (!parse_depth(d, t)) { err = "-p: bad depth " + d; return false; }
                o.depths.push_back(t);
            }
        } else if (a == "-t") {
            o.sel_decode = true;
            o.decode = split(next("-t"), ',');
        } else if (a == "--quality") {
            o.quality = true;
            o.quality_ref = next("--quality");
        } else if (a == "--kld") {
            o.kld = true;
            if (i + 1 < argc && all_digits(argv[i + 1])) o.kld_chunks = std::atoi(argv[++i]);
        } else if (a == "--set") {
            const std::vector<std::string> w = split(next("--set"), ' ');
            if (w.size() % 2 != 0) { err = "--set takes FLAG VALUE pairs"; return false; }
            for (size_t k = 0; k < w.size(); k += 2) o.sets.emplace_back(w[k], w[k + 1]);
        } else if (a == "--print-command") o.print_command = true;
        else if (a.rfind("--", 0) == 0) {
            // any other long flag is the engine's, with its value when one follows; a following option
            // (anything starting with '-' that is not a negative number) means the flag is a switch
            o.passthrough.push_back(a);
            if (i + 1 < argc) {
                const std::string v = argv[i + 1];
                const bool option = !v.empty() && v[0] == '-' &&
                                    !(v.size() > 1 && (std::isdigit(static_cast<unsigned char>(v[1])) || v[1] == '.'));
                if (!option) o.passthrough.push_back(argv[++i]);
            }
        } else {
            err = "unknown argument " + a + " (see --help)";
        }
        if (!err.empty()) return false;
    }
    if (o.community) {
        const char* bad = o.sel_decode || o.sel_prefill ? "-t / -p" : o.reps != 1 ? "-r"
                        : !o.config.empty() ? "--config"
                        : o.quality ? "--quality" : o.kld ? "--kld" : o.quality_mod_set ? "--quality / --kld options"
                        : !o.spec.empty() ? "--spec" : !o.engine.empty() ? "--engine"
                        : o.seed ? "--seed" : o.no_windows ? "--no-windows"
                        : o.format != "md" ? "-o" : nullptr;   // engine flags (--set, others) are refused in main, which can ask the engine
        if (bad != nullptr) {
            err = std::string("--community runs the fixed preset: ") + bad + " would make the row incomparable";
            return false;
        }
        if (o.model.empty()) { err = "--community needs --model FILE"; return false; }
        // an engine flag is refused first (in main, which asks the engine whether it is lossy): a run with one needs no submitter
        if (o.passthrough.empty() && o.sets.empty() && !community_submitter_error(o, err).empty()) return false;
    }
    if (!o.community_dir.empty() && !o.community) { err = "--community-dir needs --community"; return false; }
    if (o.reps < 1) { err = "-r needs N >= 1"; return false; }
    if (o.format != "md" && o.format != "json") { err = "-o takes md or json"; return false; }
    if (o.kld_chunks < 1 || o.kld_t < 1) { err = "--kld and --kld-t need values >= 1"; return false; }
    if (o.quality_top < 1 || o.quality_top > 256) { err = "--quality-top needs a value in 1..256"; return false; }
    if (o.quality_max_context < 2) { err = "--quality-max-context needs a value >= 2"; return false; }
    if (o.quality_boot < 0) { err = "--quality-boot needs a value >= 0"; return false; }
    for (const auto& s : o.decode)
        if (s != "conv" && s != "struct" && s != "prose" && s != "grammar") {
            err = "-t: unknown fixture " + s + " (conv, struct, prose, grammar)";
            return false;
        }
    if (o.hardware && !o.config.empty()) { err = "--hardware does not take --config"; return false; }
    if (o.model.empty() && o.config.empty() && o.passthrough.empty() && !o.hardware) {
        err = "give --model FILE, --config FILE or engine arguments after --";
        return false;
    }
    return true;
}

// The server's parser returns NUL-separated words. A command-line option replaces the whole group,
// including switches and flags with more than one value. The GPU options have their own fields.
bool config_defaults(const Options& o, const std::string& engine, std::vector<std::string>& args, std::string& err) {
    if (has_arg(args, "--model")) {
        err = "the config file names the model; do not give --model";
        return false;
    }
    const std::string root = basalt::platform::install_root();
    const std::string python = basalt::platform::python_interpreter(root);
    const auto reply = basalt::platform::capture_output(
        {python, "-I", "-S", root + "/serve/config.py", o.config, fs::absolute(engine).string()}, true);
    if (!reply || !reply->starts_with("--model") || !reply->ends_with(std::string("\0\0", 2))) {
        err = reply && !reply->empty() ? *reply : "cannot read the config with " + python + " and serve/config.py";
        return false;
    }
    bool keep = false;
    for (const auto& word : split(*reply, '\0')) {
        if (word.starts_with("--"))
            keep = !has_arg(args, word) && !(word == "--gpu" && !o.gpu.empty()) &&
                   !(word == "--gpu-mode" && !o.gpu_mode.empty()) && !(word == "--gpu-share" && !o.gpu_share.empty());
        if (keep) args.push_back(word);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- fixtures

struct Fixture {
    const char* name;
    const char* file;
    long long max_new;
    double temperature;   // 0: greedy
    const char* grammar;  // nullptr: unconstrained; else compact ASCII JSON passed as grammar=...
};

// Compact JSON-object schema constraining conv.ids (B-tree vs LSM-tree) into a structured multi-field reply.
constexpr const char* kConvGrammar =
    R"({"kind":"json_schema","schema":{"type":"object","properties":{)"
    R"("topic":{"type":"string"},"summary":{"type":"string"},)"
    R"("comparison":{"type":"array","minItems":4,"items":{"type":"object","properties":{)"
    R"("dimension":{"type":"string"},"btree_behavior":{"type":"string"},)"
    R"("lsm_tree_behavior":{"type":"string"},)"
    R"("winner":{"type":"string","enum":["btree","lsm_tree","depends"]}},)"
    R"("required":["dimension","btree_behavior","lsm_tree_behavior","winner"],"additionalProperties":false}},)"
    R"("btree_worked_example":{"type":"string"},"lsm_tree_worked_example":{"type":"string"}},)"
    R"("required":["topic","summary","comparison","btree_worked_example","lsm_tree_worked_example"],)"
    R"("additionalProperties":false}})";

// Same content and order as the standard decode set; sampling keys as a server config sends them.
// "grammar" is opt-in (-t grammar) so default and --community runs stay comparable.
const Fixture kDecode[] = {
    {"conv", "conv.ids", 1200, 0.6, nullptr},
    {"struct", "struct.ids", 8192, 0.0, nullptr},
    {"prose", "prose.ids", 1200, 0.6, nullptr},
    {"grammar", "conv.ids", 2048, 0.0, kConvGrammar},
};
constexpr size_t kDecodeCount = std::size(kDecode);
constexpr long long kPrefillBase = 16384;   // the base body's depth in tokens
constexpr long long kCommunityPrefillShort = 16384, kCommunityPrefillLong = 65536;   // the community preset's depths
constexpr long long kPrefillBaseDecode = 32;

std::string sampling_keys(double temperature, unsigned long long seed) {
    std::string k;
    if (temperature > 0.0) k += fmt(" temperature=%.17g", temperature);
    k += " top_p=0.95 top_k=20";
    if (seed) k += " seed=" + std::to_string(seed);
    return k;
}

// ---------------------------------------------------------------------------------------------- window log

struct WinStats {
    bool present = false;
    long long windows = 0;
    double mean_t = 0, tokens_per_window = 0;
    std::array<double, 17> verify_ms{};   // median verify ms by window width T (0: none)
    std::array<double, 17> share{};       // share of the windows by T
    double mix = 0;                       // sum over T of share * median verify ms
};

using LogBlock = std::vector<std::array<double, 6>>;   // T, accepted, from-suffix, pre ms, verify ms, post ms

std::vector<LogBlock> read_draft_log(const std::string& path) {
    std::vector<LogBlock> blocks;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("R ", 0) == 0) {
            blocks.emplace_back();
        } else if (line.rfind("W ", 0) == 0 && !blocks.empty()) {
            int t = 0, a = 0, s = 0;
            double x = 0, y = 0, z = 0;
            if (std::sscanf(line.c_str(), "W %d %d %d %lf %lf %lf", &t, &a, &s, &x, &y, &z) == 6)
                blocks.back().push_back({(double) t, (double) a, (double) s, x, y, z});
        }
    }
    return blocks;
}

WinStats window_stats(const LogBlock& b) {
    WinStats s;
    if (b.empty()) return s;
    s.present = true;
    s.windows = (long long) b.size();
    std::array<std::vector<double>, 17> by;
    double sum_t = 0, toks = 0;
    for (const auto& w : b) {
        sum_t += w[0];
        toks += w[1] + 1;
        const int t = std::clamp((int) w[0], 0, 16);
        if (w[2] == 0) by[(size_t) t].push_back(w[4]);
    }
    s.mean_t = sum_t / (double) b.size();
    s.tokens_per_window = toks / (double) b.size();
    size_t n_all = 0;
    for (const auto& v : by) n_all += v.size();
    for (size_t t = 0; t < by.size(); ++t) {
        if (by[t].empty()) continue;
        std::sort(by[t].begin(), by[t].end());
        s.verify_ms[t] = by[t][by[t].size() / 2];
        s.share[t] = (double) by[t].size() / (double) std::max<size_t>(n_all, 1);
        s.mix += s.share[t] * s.verify_ms[t];
    }
    return s;
}

// ---------------------------------------------------------------------------------------------- results

struct Result {
    std::string name;   // conv, struct, prose, prefill
    int run = 0;
    long long depth = 0;   // prefill: requested depth in tokens
    Done d;
    int sm_mhz = -1, mem_mhz = -1;
    WinStats win;
};

double tok_s(const Done& d) { return d.decode_ms > 0 ? (double) d.generated / (d.decode_ms / 1000.0) : 0.0; }
double prefill_engine_ts(const Done& d) {
    const long long n = d.prompt - d.reused;
    return d.prompt_ms > 0 && n > 0 ? (double) n / (d.prompt_ms / 1000.0) : 0.0;
}
double prefill_wall_ts(const Done& d) {
    const double w = d.first_token_s > 0 ? d.first_token_s : d.wall_s;
    return w > 0 ? (double) d.prompt / w : 0.0;
}
// windows the draft log did not show are estimated as tokens minus accepted drafts
double window_count(const Result& r) {
    return r.win.present ? (double) r.win.windows : (double) std::max<long long>(r.d.generated - r.d.accepted, 1);
}

struct KldGate {
    bool ran = false;
    std::string err;
    long long rows = 0, chunks = 0;
    double ppl = 0, ppl_err = 0, base_ppl = 0, ln_ratio = 0, kld_mean = 0, kld_median = 0, kld_p99 = 0, kld_max = 0;
    double top1_pct = 0, dlogp = 0, load_s = 0, run_s = 0, prompt_ms_chunk = 0, decode_ms_chunk = 0;
    int t = 3, n_chunks_asked = 0;
    std::string args;
};

void summarize_rows(const std::string& path, KldGate& q) {
    std::ifstream f(path);
    std::string line;
    std::vector<double> nll, nllb, kld, dlp;
    long long same = 0;
    std::vector<long long> chunk_ids;
    bool kld_finite = true;
    bool kld_nan = false;
    while (std::getline(f, line)) {
        std::vector<std::string> c = split(line, '\t');
        if (c.size() < 10) continue;
        chunk_ids.push_back(std::atoll(c[0].c_str()));
        nll.push_back(std::atof(c[3].c_str()));
        nllb.push_back(std::atof(c[4].c_str()));
        const double kv = std::atof(c[5].c_str());
        if (!std::isfinite(kv)) {
            kld_finite = false;
            if (std::isnan(kv)) kld_nan = true;
        }
        kld.push_back(kv);
        same += std::atoll(c[6].c_str());
        dlp.push_back(std::atof(c[9].c_str()));
    }
    const size_t n = nll.size();
    if (n == 0) { q.err = "no rows in " + path; return; }
    std::sort(chunk_ids.begin(), chunk_ids.end());
    q.chunks = (long long) (std::unique(chunk_ids.begin(), chunk_ids.end()) - chunk_ids.begin());
    q.rows = (long long) n;
    double mn = 0, mb = 0, sq = 0, mk = 0, md = 0;
    for (size_t i = 0; i < n; ++i) { mn += nll[i]; mb += nllb[i]; sq += nll[i] * nll[i]; mk += kld[i]; md += dlp[i]; }
    mn /= (double) n; mb /= (double) n; mk /= (double) n; md /= (double) n;
    const double var = sq / (double) n - mn * mn;
    const double se = std::isnan(var) ? var : std::sqrt(std::max(0.0, var) / (double) std::max<size_t>(1, n - 1));
    q.ppl = std::exp(mn);
    q.ppl_err = q.ppl * se;
    q.base_ppl = std::exp(mb);
    q.ln_ratio = mn - mb;
    q.kld_mean = mk;
    if (kld_finite || !kld_nan) {
        std::sort(kld.begin(), kld.end());
        auto pct = [&](double p) { return kld[std::min(n - 1, (size_t) std::llround(p * (double) (n - 1)))]; };
        q.kld_median = pct(0.5);
        q.kld_p99 = pct(0.99);
        q.kld_max = kld.back();
    } else {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        q.kld_median = nan;
        q.kld_p99 = nan;
        q.kld_max = nan;
    }
    q.top1_pct = 100.0 * (double) same / (double) n;
    q.dlogp = md;
    q.ran = true;
}

bool read_kld_base(const std::string& path, uint32_t& n_ctx, int32_t& n_vocab, int32_t& n_chunk,
                   std::vector<std::vector<int64_t>>& chunks, long long want, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    char magic[8];
    if (!f.read(magic, 8) || std::memcmp(magic, "_logits_", 8) != 0) { err = path + ": not a KL-divergence base"; return false; }
    if (!f.read((char*) &n_ctx, 4) || !f.read((char*) &n_vocab, 4) || !f.read((char*) &n_chunk, 4) || n_ctx < 4 || n_chunk < 1) {
        err = path + ": truncated header";
        return false;
    }
    const long long take = std::min<long long>(want, n_chunk);
    for (long long k = 0; k < take; ++k) {
        std::vector<int32_t> t(n_ctx);
        if (!f.read((char*) t.data(), (std::streamsize) (4ull * n_ctx))) { err = path + ": truncated tokens"; return false; }
        chunks.emplace_back(t.begin(), t.end());
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- hardware

// The host figures a community row records, measured while no engine runs.
struct Hardware {
    std::string cpu;
    double ram_gbps = 0;
    std::vector<std::pair<std::string, double>> h2d;   // PCI bus id as the runtime spells it, GB/s
};

Hardware measure_hardware() {
    Hardware h;
    const basalt::platform::CpuInfo c = basalt::platform::cpu_info();
    h.cpu = basalt::program::cpu_label(c.name, c.physical_cores);
    h.ram_gbps = basalt::program::measure_ram_read_gbps();
    const std::string dev = device_default();
    if (!dev.empty() && fs::exists(dev))
        if (const auto out = basalt::platform::capture_output({dev, "--link-rates"}, false)) h.h2d = basalt::program::parse_link_rates(*out);
    return h;
}

double h2d_of(const Hardware& h, const std::string& bus_id) {
    const std::string k = basalt::program::normalize_bus_id(bus_id);
    for (const auto& x : h.h2d)
        if (basalt::program::normalize_bus_id(x.first) == k) return x.second;
    return 0;
}

std::string pcie_text(const Nvml::Snap& s) { return s.pcie_gen > 0 && s.pcie_width > 0 ? fmt("%d.0 x%d", s.pcie_gen, s.pcie_width) : ""; }

std::string short_card(std::string n) {
    for (const char* v : {"NVIDIA ", "GeForce "})
        if (n.rfind(v, 0) == 0) n.erase(0, std::strlen(v));
    return n;
}

// "hardware" block: one line each for the CPU, the RAM and every GPU in `cards` (bus id, snapshot, h2d).
std::string hardware_text(const Hardware& h, const std::vector<std::pair<std::string, Nvml::Snap>>& cards) {
    std::string t = "hardware (measured before the engine starts)\n";
    t += "  CPU   " + (h.cpu.empty() ? std::string("unknown") : h.cpu) + "\n";
    t += h.ram_gbps > 0 ? fmt("  RAM   read %.1f GB/s\n", h.ram_gbps) : std::string("  RAM   read speed not measured\n");
    for (const auto& c : cards) {
        const double g = h2d_of(h, c.first);
        const std::string link = pcie_text(c.second);
        // an integrated GPU (NVML gives it no memory size) has no PCIe link, whatever NVML answers for one
        const std::string where = c.second.vram_gib <= 0 ? std::string("integrated")
                                                         : "PCIe " + (link.empty() ? std::string("unknown") : link);
        t += "  GPU   " + short_card(c.second.name) + "  " + where +
             (g > 0 ? fmt("  host-to-device %.1f GB/s", g) : std::string("  host-to-device not measured")) + "\n";
    }
    return t;
}

// What the engine said about a plan that did not come off.  The plan's JSON answer is empty then, so the log the
// probe left behind is the only thing naming the cause; without it the caller has the pack's metadata to blame.
std::string plan_complaint(const std::string& log_path) {
    std::ifstream lg(log_path);
    std::string line, last, err;
    while (std::getline(lg, line)) {
        if (line.empty()) continue;
        last = line;
        if (line.find("error:") != std::string::npos) err = line;
    }
    return err.empty() ? last : err;
}

// ---------------------------------------------------------------------------------------------- main

}  // namespace

int main(int argc, char** argv) {
    Options o;
    std::string err;
    if (!parse_args(argc, argv, o, err)) {
        basalt::log::error("basalt-bench", "%s", err.c_str());
        return 2;
    }
    basalt::platform::ignore_broken_pipe();   // a closed pipe surfaces as a failed write
    basalt::platform::install_child_stop_signals();

    if (o.hardware) {
        Nvml nvml;
        if (!nvml.open()) basalt::log::warn("basalt-bench", "NVML is unavailable: PCIe links are NOT recorded");
        const Hardware hw = measure_hardware();
        std::vector<std::pair<std::string, Nvml::Snap>> cards;
        for (const auto& x : hw.h2d) {
            Nvml::Snap sn;
            nvml.snap_bus(x.first, sn);
            cards.emplace_back(x.first, sn);
        }
        std::fputs(hardware_text(hw, cards).c_str(), stdout);
        return 0;
    }

    if (o.community) o.no_windows = true;   // the draft log is analysis, not part of the preset

    // what to run
    const bool aux_only = (o.quality || o.kld) && !o.sel_decode && !o.sel_prefill;
    if (!o.sel_decode && !o.sel_prefill && !aux_only) {   // one of -t / -p runs only what it names
        o.decode = {"conv", "struct", "prose"};
        o.depths = {kPrefillBase};
    }
    if (o.community) o.depths = {kCommunityPrefillShort, kCommunityPrefillLong};
    auto wants = [&](const std::string& s) { return std::find(o.decode.begin(), o.decode.end(), s) != o.decode.end(); };
    const bool do_quality = o.quality;
    const bool do_kld = o.kld;
    const bool do_decode = !o.decode.empty();
    const bool do_prefill = !o.depths.empty();
    const bool do_perf = do_decode || do_prefill;
    if (do_kld && o.kld_base.empty()) {
        basalt::log::error("basalt-bench", "--kld needs --kld-base FILE");
        return 2;
    }

    // engine command from the model and the overrides
    const std::string engine_bin = o.engine.empty() ? engine_default() : o.engine;
    std::vector<std::string> args;
    if (!o.model.empty()) {
        args = {"--model", fs::absolute(o.model).string()};
    }
    if (engine_bin.empty() || !fs::exists(engine_bin)) {
        basalt::log::error("basalt-bench", "the engine binary %s does not exist (--engine BIN)", engine_bin.c_str());
        return 2;
    }
    for (const auto& kv : o.sets) set_arg(args, kv.first, kv.second);
    if (!o.spec.empty()) set_arg(args, "--spec", o.spec);
    if (o.model.empty() && o.config.empty()) for (const auto& a : o.passthrough) args.push_back(a);
    else merge_args(args, o.passthrough);
    if (!o.config.empty() && !config_defaults(o, engine_bin, args, err)) {
        basalt::log::error("basalt-bench", "--config %s: %s", o.config.c_str(), err.c_str());
        return 2;
    }
    const std::string model_path = o.model.empty() ? arg_value(args, "--model") : o.model;
    // the GPUs, chosen here once as the server chooses them: the engine sees only those cards and says nothing again
    std::string gpu_value;
    if (!model_path.empty()) {
        std::string gerr;
        std::vector<basalt::program::GpuCard> used;
        // a community run takes the user's cards and mode like any other, and its row records them in engine_args
        const auto given = [&](const char* flag, const std::string& own) { return has_arg(args, flag) ? arg_value(args, flag) : own; };
        const std::string want = given("--gpu", o.gpu), mode = given("--gpu-mode", o.gpu_mode), share = given("--gpu-share", o.gpu_share);
        if (!basalt::program::select_gpus(want, mode, share, "basalt-bench", gpu_value, used, gerr)) {
            basalt::log::error("basalt-bench", "%s", gerr.c_str());
            return 2;
        }
        set_arg(args, "--gpu", gpu_value);
        if (!mode.empty()) set_arg(args, "--gpu-mode", mode);
        if (!share.empty()) set_arg(args, "--gpu-share", share);
    }
    // the plan probes ask about these cards and not about GPU 0: on a box whose first visible card is not the main
    // card's architecture - a Blackwell card with an older expert-tier peer, where enumeration may name the older
    // one first - a probe at --gpu 0 plans an engine that could never start, and an answer with no plan in it has
    // no model name in it either.  A probe is not a measurement, so a row made this way is the same row.
    const std::string probe_gpu = gpu_value.empty() ? std::string("0") : gpu_value;
    // the model, then the cards as the run has them (cards, mode, shares), then `tail`: what a plan probe passes the engine
    const auto probe_args = [&](const std::string& model, const std::vector<std::string>& tail) {
        std::vector<std::string> v = {"--model", model, "--gpu", probe_gpu};
        for (const char* flag : {"--gpu-mode", "--gpu-share"})
            if (has_arg(args, flag)) v.insert(v.end(), {flag, arg_value(args, flag)});
        v.insert(v.end(), tail.begin(), tail.end());
        return v;
    };
    if (o.community && (!o.passthrough.empty() || !o.sets.empty())) {
        // any engine flag is refused; the engine's plan for them says which are lossy, so the refusal can name those
        std::vector<std::string> extra = o.passthrough;
        for (const auto& kv : o.sets) {
            extra.push_back(kv.first);
            extra.push_back(kv.second);
        }
        std::vector<std::string> plan_args = probe_args(fs::absolute(model_path).string(), {});
        merge_args(plan_args, extra);
        std::string answer;
        const std::string plan_log = basalt::platform::temp_dir() + "/basalt-bench-plan-" + std::to_string((long long) basalt::platform::process_id());
        (void) engine_plan(engine_bin, plan_args, plan_log, answer);
        std::error_code rm_ec;
        fs::remove(plan_log, rm_ec);
        basalt::log::error("basalt-bench", "%s", basalt::program::community_refusal(extra, answer).c_str());
        return 2;
    }
    if (o.community) {
        std::string serr;
        if (!community_submitter_error(o, serr).empty()) {
            basalt::log::error("basalt-bench", "%s", serr.c_str());
            return 2;
        }
    }
    std::string community_model, community_arch, community_plan_err;
    std::string community_kv;   // the cache format a community run passes; empty when the model takes neither
    if ((do_perf && o.fixtures.empty()) || o.community) {   // the model's own fixtures, when it has them; the community row's model name
        std::string answer;
        const std::string plan_log = basalt::platform::temp_dir() + "/basalt-bench-plan-" + std::to_string((long long) basalt::platform::process_id());
        const std::string abs_model = model_path.empty() ? std::string() : fs::absolute(model_path).string();
        const int asked = abs_model.empty() ? 0 : engine_plan(engine_bin, probe_args(abs_model, {}), plan_log, answer);
        if (o.community) {
            community_model = asked == 0 ? basalt::program::plan_field(answer, "model") : std::string();
            community_arch = basalt::program::plan_field(answer, "arch");
            const std::string adapter_kv = basalt::program::plan_field(answer, "community_kv");
            if (asked != 0) community_plan_err = plan_complaint(plan_log);   // read it before the probes below reuse the log
            // the cache format users run, when the engine accepts one of the flags for this model
            std::string unused;
            if (engine_plan(engine_bin, probe_args(abs_model, {"--kv", "int8"}), plan_log, unused) == 0) community_kv = "int8";
            // else the format the model's adapter names for community rows; a model that names none runs its default
            else if (!adapter_kv.empty() &&
                     engine_plan(engine_bin, probe_args(abs_model, {"--kv", adapter_kv}), plan_log, unused) == 0) community_kv = adapter_kv;
        }
        std::error_code rm_ec;
        fs::remove(plan_log, rm_ec);
        if (o.fixtures.empty()) o.fixtures = fixtures_for(fixtures_default(), answer);
    }
    std::vector<std::string> kld_flags;
    if (do_kld && !model_path.empty()) {   // what the wikitext KLD gate starts this model with, and the window it scores
        std::string answer;
        const std::string plan_log = basalt::platform::temp_dir() + "/basalt-bench-plan-" + std::to_string((long long) basalt::platform::process_id()) + ".log";
        const int asked = engine_plan(engine_bin, probe_args(fs::absolute(model_path).string(), {"--ppl-base", o.kld_base}), plan_log, answer);
        std::error_code rm_ec;
        fs::remove(plan_log, rm_ec);
        if (asked != 0) {
            basalt::log::error("basalt-bench", "--kld: the engine cannot plan this model");
            return 1;
        }
        kld_flags = split(basalt::program::plan_field(answer, "quality_flags"), ' ');
        const int window = std::atoi(basalt::program::plan_field(answer, "quality_window").c_str());
        if (window > 0) o.kld_t = std::min(o.kld_t, window);
    }
    // fixtures, read before anything is started
    std::vector<std::vector<int64_t>> decode_ids(kDecodeCount);
    std::vector<std::vector<int64_t>> prefill_parts;
    if (do_decode)
        for (size_t i = 0; i < kDecodeCount; ++i) {
            if (!wants(kDecode[i].name)) continue;
            std::vector<std::vector<int64_t>> lines;
            if (!read_id_lines((fs::path(o.fixtures) / kDecode[i].file).string(), lines, err) || lines.empty()) {
                basalt::log::error("basalt-bench", "%s", err.empty() ? (std::string(kDecode[i].file) + " is empty").c_str() : err.c_str());
                return 2;
            }
            for (auto& l : lines) decode_ids[i].insert(decode_ids[i].end(), l.begin(), l.end());
        }
    if (do_prefill) {
        if (!read_id_lines((fs::path(o.fixtures) / "prefill.ids").string(), prefill_parts, err) || prefill_parts.size() != 3) {
            basalt::log::error("basalt-bench", "%s", err.empty() ? "prefill.ids needs three lines (before, body, after)" : err.c_str());
            return 2;
        }
    }

    const bool user_max_context = has_arg(args, "--max-context");
    const std::vector<std::string> base_args = args;
    // the context the fixtures need, unless the command line gives one
    if (!user_max_context) {
        if (do_perf) {
            long long need = basalt::program::kDefaultContext;
            for (size_t i = 0; i < kDecodeCount; ++i)
                if (!decode_ids[i].empty()) need = std::max(need, (long long) decode_ids[i].size() + kDecode[i].max_new + 16);
            if (do_prefill)
                for (long long depth : o.depths) {
                    const double scale = (double) depth / (double) kPrefillBase;
                    need = std::max(need, (long long) ((double) prefill_parts[1].size() * scale) + (long long) prefill_parts[0].size() +
                                              (long long) prefill_parts[2].size() + kPrefillBaseDecode + 16);
                }
            set_arg(args, "--max-context", std::to_string(need));
        } else if (do_quality) {
            set_arg(args, "--max-context", std::to_string(o.quality_max_context));
        } else {
            set_arg(args, "--max-context", std::to_string(basalt::program::kDefaultContext));
        }
    }
    if (!do_perf && do_quality && !has_arg(args, "--prompt-cache"))
        set_arg(args, "--prompt-cache", "0");
    if (wants("grammar") && !has_arg(args, "--grammar"))
        set_arg(args, "--grammar", "on");
    if (!community_kv.empty()) set_arg(args, "--kv", community_kv);
    if (o.print_command) {
        std::printf("%s --serve", engine_bin.c_str());
        for (const auto& a : args) std::printf(" %s", a.c_str());
        std::printf("\n");
        return 0;
    }
    if (o.community && community_model.empty()) {
        const std::string why = fmt("--community: the engine reports no community model name for %s (architecture '%s'); "
                                    "no row was written", o.model.c_str(), community_arch.c_str()) +
                                (community_plan_err.empty() ? std::string() : "\n  the engine's plan said: " + community_plan_err);
        basalt::log::error("basalt-bench", "%s", why.c_str());
        return 1;
    }

    // scratch files
    std::string work = o.logs;
    bool temp_work = false;
    if (work.empty()) {
        work = basalt::platform::temp_dir() + "/basalt-bench-" + std::to_string((long long) basalt::platform::process_id());
        temp_work = true;
    }
    std::error_code ec;
    fs::create_directories(work, ec);
    if (ec) { basalt::log::error("basalt-bench", "cannot create %s", work.c_str()); return 2; }
    struct Cleanup {
        std::string dir;
        bool on;
        ~Cleanup() {
            if (on) {
                std::error_code e;
                fs::remove_all(dir, e);
            }
        }
    } cleanup{work, temp_work};

    Nvml nvml;
    const bool have_nvml = nvml.open();
    if (!have_nvml) basalt::log::warn("basalt-bench", "NVML is unavailable: power limits and clocks are NOT recorded");
    if (o.community && (!have_nvml || nvml.count() == 0)) {
        basalt::log::error("basalt-bench", "--community needs NVML (the NVIDIA driver's management library) to read the GPU names, "
                             "VRAM and enforced power limits for the row; it could not be loaded");
        return 1;
    }
    if (o.community && std::string(BASALT_BENCH_GIT).find_first_not_of("0123456789abcdef") != std::string::npos) {
        basalt::log::error("basalt-bench", "--community needs a build from a git checkout: the row records the commit");
        return 1;
    }
    if (o.community && BASALT_BENCH_DIRTY)
        basalt::log::warn("basalt-bench", "tracked files differ from commit %s; the row names that commit", BASALT_BENCH_GIT);
    Hardware hw;
    if (o.community) {
        hw = measure_hardware();
        if (hw.cpu.empty()) basalt::log::warn("basalt-bench", "the CPU could not be read; the row has no cpu");
        if (hw.ram_gbps <= 0) basalt::log::warn("basalt-bench", "the RAM read speed could not be measured (needs 3 GiB free); the row has no ram_gbps");
        if (hw.h2d.empty()) basalt::log::warn("basalt-bench", "the host-to-device copy speed could not be measured; the rows' gpus have no h2d_gbps");
    }
    std::vector<Nvml::Snap> gpus_start;
    for (size_t i = 0; i < nvml.count(); ++i) gpus_start.push_back(nvml.snap(i));

    std::vector<Result> results;
    std::map<std::string, std::string> info;
    std::string peer_line;
    std::string engine_args_text;
    std::string lossy;   // the engine's flags that change the model's output (its INFO lossy=), comma separated
    basalt::program::quality::Summary quality;
    KldGate kld;

    // ---- performance session
    std::vector<std::string> perf_args = args;
    const std::string draft_log = (fs::path(work) / "draft.log").string();
    const bool windows_on = !o.no_windows;
    if (do_perf) {
        if (windows_on) {
            std::remove(draft_log.c_str());
            set_arg(perf_args, "--draft-log", draft_log);
        }
        for (const auto& a : perf_args) engine_args_text += (engine_args_text.empty() ? "" : " ") + a;
        // Normally one engine process runs everything. The community preset runs the decode fixtures in one
        // fresh process and each prefill depth in its own, so every measurement is the first of its kind.
        struct Session {
            std::vector<std::string> decode;
            std::vector<long long> depths;
        };
        std::vector<Session> sessions;
        if (o.community) {
            sessions.push_back({o.decode, {}});
            for (long long d : o.depths) sessions.push_back({{}, {d}});
        } else {
            sessions.push_back({o.decode, o.depths});
        }
        // --seed also seeds the prompts' random part, so two runs of a depth send the same tokens (the nonce below is the
        // only random part of a prefill prompt); without it the prompts differ between invocations as before
        std::mt19937_64 rng(o.seed > 0 ? (uint64_t) o.seed * 0x9E3779B97F4A7C15ull
                                       : (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() ^
                                             ((uint64_t) basalt::platform::process_id() << 32));
        int n_requests = 0, n_decode_requests = 0;
        bool failed = false;
        for (size_t si = 0; si < sessions.size() && !failed; ++si) {
        const Session& sess = sessions[si];
        const std::string log_path = (fs::path(work) / (si == 0 ? "engine.log" : fmt("engine-%zu.log", si))).string();
        Engine eng;
        basalt::log::info("basalt-bench", "starting %s (log: %s)", engine_bin.c_str(), log_path.c_str());
        if (!eng.start(engine_bin, perf_args, log_path, err)) {
            cleanup.on = false;   // the line above names this log: keep the directory it sits in
            basalt::log::error("basalt-bench", "%s (engine log: %s)", err.c_str(), log_path.c_str());
            return 1;
        }
        {   // fixtures of another tokenizer would fail at the first request with ids past the vocabulary
            int64_t max_id = -1;
            for (const auto& v : decode_ids)
                for (int64_t t : v) max_id = std::max(max_id, t);
            for (const auto& v : prefill_parts)
                for (int64_t t : v) max_id = std::max(max_id, t);
            const int64_t n_vocab = eng.info.count("logit_bias") ? std::atoll(eng.info["logit_bias"].c_str()) : 0;
            if (const std::string why = basalt::program::fixture_vocab_refusal(max_id, n_vocab, o.fixtures); !why.empty()) {
                eng.stop();
                basalt::log::error("basalt-bench", "%s", why.c_str());
                return 2;
            }
        }
        if (eng.info.count("lossy")) {
            lossy = eng.info["lossy"];
            if (o.community) {
                eng.stop();
                basalt::log::error("basalt-bench", "the engine runs with flags that change the model's output (%s). No row was written.",
                                   lossy.c_str());
                return 1;
            }
        }
        if (o.community) {
            // every expert must sit in VRAM, the peer GPU or RAM: reads from the file would make the row incomparable
            const char* k = "spill_bytes";
            const double spill = eng.info.count(k) ? std::atof(eng.info[k].c_str()) / 1073741824.0 : -1.0;
            if (spill != 0.0) {
                eng.stop();
                if (spill < 0)
                    basalt::log::warn("basalt-bench", "the engine did not report where the experts live; cannot check for SSD spill");
                else
                    basalt::log::error("basalt-bench", "this run would read %.1f GiB of experts from the SSD. Community runs need every "
                                 "expert in VRAM, the peer GPU or RAM: free roughly %.0f GiB more RAM (close other programs) "
                                 "and run again. No row was written.", spill, std::ceil(spill));
                return 1;
            }
        }
        if (o.community && eng.info.count("host_weight_bytes")) {
            // a dense model keeps every weight on the card and the whole KV in VRAM; weights the engine holds in host
            // RAM would make the row incomparable. The token embedding (host_embedding_bytes) is a row lookup per
            // token and the --vision dynamic encoder (host_vision_bytes) loads per request: both are reported, not refused.
            const double host = std::atof(eng.info["host_weight_bytes"].c_str()) / 1073741824.0;
            if (host > 0.0) {
                eng.stop();
                basalt::log::error("basalt-bench", "this run keeps %.2f GiB of weights in host RAM. Community runs need every weight "
                                   "on the card. No row was written.", host);
                return 1;
            }
            if (eng.info.count("host_embedding_bytes") && std::atof(eng.info["host_embedding_bytes"].c_str()) > 0.0)
                basalt::log::info("basalt-bench", "note: the token embedding (%.2f GiB) stays in page-locked host RAM by design; not counted as spill",
                                  std::atof(eng.info["host_embedding_bytes"].c_str()) / 1073741824.0);
            if (eng.info.count("host_vision_bytes") && std::atof(eng.info["host_vision_bytes"].c_str()) > 0.0)
                basalt::log::info("basalt-bench", "note: the vision encoder (%.2f GiB) waits in host RAM and loads per request; not counted as spill",
                                  std::atof(eng.info["host_vision_bytes"].c_str()) / 1073741824.0);
        }
        if (si == 0) {
            info = eng.info;
            std::ifstream lg(log_path);
            std::string l;
            while (std::getline(lg, l))
                if (l.find("peer GPU") != std::string::npos && l.find("experts") != std::string::npos) peer_line = l;
        }
        const std::string eng_primary_bus = eng.info.count("gpus") ? eng.info["gpus"].substr(0, eng.info["gpus"].find(',')) : std::string();
        auto snap_primary = [&]() {
            Nvml::Snap s;
            if (!eng_primary_bus.empty() && nvml.snap_bus(eng_primary_bus, s)) return s;
            return nvml.snap(0);
        };
        for (int run = 1; run <= o.reps && !failed; ++run) {
            for (size_t i = 0; i < kDecodeCount && !failed; ++i) {
                if (std::find(sess.decode.begin(), sess.decode.end(), kDecode[i].name) == sess.decode.end()) continue;
                Result r;
                r.name = kDecode[i].name;
                r.run = run;
                std::string keys = sampling_keys(kDecode[i].temperature, o.seed);
                if (kDecode[i].grammar != nullptr) {
                    keys += " grammar=";
                    keys += kDecode[i].grammar;
                }
                if (!eng.request(keys, kDecode[i].max_new, decode_ids[i], r.d)) {
                    basalt::log::error("basalt-bench", "%s (run %d): %s", r.name.c_str(), run, r.d.err.c_str());
                    failed = true;
                    break;
                }
                const Nvml::Snap s = snap_primary();
                r.sm_mhz = s.sm_mhz;
                r.mem_mhz = s.mem_mhz;
                ++n_requests;
                ++n_decode_requests;
                basalt::log::raw("  run %d %-7s %.1f tok/s, %lld tokens\n", run, r.name.c_str(), tok_s(r.d), r.d.generated);
                results.push_back(std::move(r));
            }
            for (size_t pi = 0; pi < sess.depths.size() && !failed; ++pi) {
                const long long depth = sess.depths[pi];
                const auto& pre = prefill_parts[0];
                const auto& body = prefill_parts[1];
                const auto& post = prefill_parts[2];
                const size_t n_body = std::max<size_t>(1, (size_t) std::llround((double) body.size() * (double) depth / (double) kPrefillBase));
                std::vector<int64_t> ids(pre);
                // a nonce below the vocabulary (the engine reports its size as logit_bias), so no prompt prefix repeats
                const int64_t n_vocab = eng.info.count("logit_bias") ? std::atoll(eng.info["logit_bias"].c_str()) : 0;
                std::uniform_int_distribution<int64_t> nonce(1000, n_vocab > 1000 ? std::min<int64_t>(150000, n_vocab - 1) : 150000);
                for (int k = 0; k < 4; ++k) ids.push_back(nonce(rng));
                ids.reserve(ids.size() + n_body + post.size());
                for (size_t k = 0; k < n_body; ++k) ids.push_back(body[k % body.size()]);
                ids.insert(ids.end(), post.begin(), post.end());
                Result r;
                r.name = "prefill";
                r.run = run;
                r.depth = depth;
                if (!eng.request(" top_p=0.95 top_k=20", depth == kPrefillBase ? kPrefillBaseDecode : 1, ids, r.d)) {
                    basalt::log::error("basalt-bench", "pp%lld (run %d): %s", depth, run, r.d.err.c_str());
                    failed = true;
                    break;
                }
                const Nvml::Snap s = snap_primary();
                r.sm_mhz = s.sm_mhz;
                r.mem_mhz = s.mem_mhz;
                ++n_requests;
                basalt::log::raw("  run %d pp%lld %lld tokens, %.0f t/s engine, %.0f t/s wall\n", run, depth, r.d.prompt,
                             prefill_engine_ts(r.d), prefill_wall_ts(r.d));
                results.push_back(std::move(r));
            }
        }
        std::vector<Nvml::Snap> gpus_end;
        for (size_t i = 0; i < nvml.count(); ++i) gpus_end.push_back(nvml.snap(i));
        eng.stop();
        for (size_t i = 0; i < gpus_end.size() && i < gpus_start.size(); ++i)
            if (gpus_end[i].power_limit_w != gpus_start[i].power_limit_w)
                basalt::log::warn("basalt-bench", "the power limit of GPU %zu changed during the run (%.0f W -> %.0f W)", i,
                             gpus_start[i].power_limit_w, gpus_end[i].power_limit_w);
        }
        if (failed) return 1;

        // the draft log: one block per request, in order
        if (windows_on) {
            const std::vector<LogBlock> blocks = read_draft_log(draft_log);
            std::vector<size_t> order;   // indexes into results that own a block
            if ((int) blocks.size() == n_requests) {
                for (size_t i = 0; i < results.size(); ++i) order.push_back(i);
            } else if ((int) blocks.size() == n_decode_requests) {
                for (size_t i = 0; i < results.size(); ++i)
                    if (results[i].name != "prefill") order.push_back(i);
            } else {
                basalt::log::warn("basalt-bench", "the draft log has %zu request blocks for %d requests: window statistics skipped",
                             blocks.size(), n_requests);
            }
            for (size_t k = 0; k < order.size(); ++k) results[order[k]].win = window_stats(blocks[k]);
        }
    }

    // ---- quality suite session (--quality FILE)
    if (do_quality) {
        quality.ref_path = o.quality_ref;
        quality.role = o.quality_role;
        quality.smoke = o.smoke;
        quality.top_k = o.quality_top;
        quality.boot = o.quality_boot;
        int eff_max_context = o.quality_max_context;
        if (!o.quality_max_context_set && user_max_context) {
            const int parsed = std::atoi(arg_value(base_args, "--max-context").c_str());
            if (parsed >= 2) eff_max_context = parsed;
        }
        quality.max_context = eff_max_context;

        basalt::program::quality::Reference ref;
        if (!basalt::program::quality::load_reference(o.quality_ref, ref, quality.err)) {
            basalt::log::error("basalt-bench", "%s", quality.err.c_str());
        } else {
            quality.ref_model = ref.model_name;
            const std::vector<int64_t> convs =
                basalt::program::quality::select_conversations(ref, o.smoke, eff_max_context, quality.n_convs_skipped);
            if (convs.empty()) {
                quality.err = "no conversations selected from reference (check --quality-max-context / --smoke)";
                basalt::log::error("basalt-bench", "%s", quality.err.c_str());
            } else {
                std::vector<std::string> qa = base_args;
                if (!user_max_context) set_arg(qa, "--max-context", std::to_string(o.quality_max_context));
                if (!has_arg(qa, "--prompt-cache")) set_arg(qa, "--prompt-cache", "0");
                const std::string rows_path = (fs::path(work) / "quality_rows.txt").string();
                basalt::platform::remove_file(rows_path);
                set_arg(qa, "--ppl-out", rows_path);
                for (const auto& a : qa) quality.engine_args += (quality.engine_args.empty() ? "" : " ") + a;

                Engine eng;
                const auto t0 = Clock::now();
                basalt::log::info("basalt-bench", "starting the engine for the quality suite (%zu conversations)", convs.size());
                if (!eng.start(engine_bin, qa, (fs::path(work) / "engine-quality.log").string(), quality.err)) {
                    basalt::log::error("basalt-bench", "%s", quality.err.c_str());
                } else {
                    if (info.empty()) info = eng.info;
                    if (eng.info.count("lossy")) lossy = eng.info["lossy"];
                    quality.load_s = secs(t0, Clock::now());
                    const auto t1 = Clock::now();
                    basalt::program::quality::Scorer scorer(ref, o.quality_role);
                    uint64_t prev_off = 0;
                    bool ok = true;
                    std::vector<basalt::program::quality::ParsedRow> parsed;
                    for (size_t idx = 0; idx < convs.size(); ++idx) {
                        const int64_t c = convs[idx];
                        const int64_t first_pos = basalt::program::quality::first_scored_pos(ref, c, o.quality_role);
                        if (first_pos < 0) continue;
                        const int64_t a = ref.conv_off[static_cast<size_t>(c)];
                        const int64_t b = ref.conv_off[static_cast<size_t>(c + 1)];
                        std::vector<int64_t> ids;
                        ids.reserve(static_cast<size_t>(b - a));
                        for (int64_t k = a; k < b; ++k) ids.push_back(static_cast<int64_t>(ref.tokens[static_cast<size_t>(k)]));
                        const std::string keys = fmt(" score=%lld score_top=%d ppl_t=16", (long long) first_pos, o.quality_top);
                        Done d;
                        if (!eng.request(keys, 1, ids, d)) {
                            quality.err = fmt("conv %lld: %s", (long long) c, d.err.c_str());
                            ok = false;
                            break;
                        }
                        uint64_t cur_size = 0;
                        if (!basalt::platform::file_size(rows_path, cur_size) || cur_size < prev_off) {
                            quality.err = fmt("conv %lld: cannot read %s", (long long) c, rows_path.c_str());
                            ok = false;
                            break;
                        }
                        const uint64_t delta = cur_size - prev_off;
                        std::string chunk(static_cast<size_t>(delta), '\0');
                        if (delta > 0) {
                            const int fd = basalt::platform::open_fd_utf8(rows_path);
                            const bool r_ok = fd >= 0 && basalt::platform::pread_all(fd, chunk.data(), delta, prev_off);
                            if (fd >= 0) basalt::platform::close_fd(fd);
                            if (!r_ok) {
                                quality.err = fmt("conv %lld: failed reading %s", (long long) c, rows_path.c_str());
                                ok = false;
                                break;
                            }
                        }
                        prev_off = cur_size;
                        if (!basalt::program::quality::parse_basalt_rows(chunk.data(), chunk.size(), parsed, quality.err) ||
                            !scorer.add_conversation(c, parsed, quality.err)) {
                            ok = false;
                            break;
                        }
                        if ((idx + 1) % 10 == 0 || idx + 1 == convs.size())
                            basalt::log::raw("  quality %zu/%zu convs (conv %lld, %zu rows) %.0f s\n",
                                             idx + 1, convs.size(), (long long) c, parsed.size(), secs(t1, Clock::now()));
                    }
                    quality.run_s = secs(t1, Clock::now());
                    eng.stop();
                    if (ok) {
                        quality.missing_ref_ids = scorer.missing_ref_ids();
                        if (quality.missing_ref_ids > 0) {
                            basalt::log::warn("basalt-bench", "%lld reference ids were not in the engine top-K rows (non-target ids bounded by row minimum)",
                                              (long long) quality.missing_ref_ids);
                        }
                        if (!basalt::program::quality::summarize(scorer.scored_rows(), o.quality_role, o.quality_boot, 0, quality, quality.err)) {
                            basalt::log::error("basalt-bench", "%s", quality.err.c_str());
                        }
                    } else {
                        basalt::log::error("basalt-bench", "%s", quality.err.c_str());
                    }
                }
            }
        }
    }

    // ---- wikitext KLD gate session (--kld)
    if (do_kld) {
        uint32_t n_ctx = 0;
        int32_t n_vocab = 0, n_chunk = 0;
        std::vector<std::vector<int64_t>> chunks;
        kld.t = o.kld_t;
        kld.n_chunks_asked = o.kld_chunks;
        if (!read_kld_base(o.kld_base, n_ctx, n_vocab, n_chunk, chunks, o.kld_chunks, kld.err)) {
            basalt::log::error("basalt-bench", "%s", kld.err.c_str());
        } else {
            std::vector<std::string> qa = args;
            for (size_t f = 0; f < kld_flags.size(); ++f) {
                const std::string& a = kld_flags[f];
                if (a.empty()) continue;
                if (f + 1 < kld_flags.size() && kld_flags[f + 1].rfind("--", 0) != 0) {
                    set_arg(qa, a, kld_flags[++f]);
                } else if (!has_arg(qa, a) && !(a == "--resident-experts" && has_arg(qa, "--mmap-experts"))) {
                    qa.push_back(a);
                }
            }
            const std::string rows = (fs::path(work) / "rows.tsv").string();
            basalt::platform::remove_file(rows);
            set_arg(qa, "--ppl-base", o.kld_base);
            set_arg(qa, "--ppl-out", rows);
            for (const auto& a : qa) kld.args += (kld.args.empty() ? "" : " ") + a;
            Engine eng;
            const auto t0 = Clock::now();
            basalt::log::info("basalt-bench", "starting the engine for the wikitext KLD gate");
            if (!eng.start(engine_bin, qa, (fs::path(work) / "engine-kld.log").string(), kld.err)) {
                basalt::log::error("basalt-bench", "%s", kld.err.c_str());
            } else {
                if (info.empty()) info = eng.info;
                if (eng.info.count("lossy")) lossy = eng.info["lossy"];
                kld.load_s = secs(t0, Clock::now());
                const auto t1 = Clock::now();
                const int64_t first = (int64_t) (n_ctx / 2);
                double pp_ms = 0, dec_ms = 0;
                bool ok = true;
                for (size_t k = 0; k < chunks.size(); ++k) {
                    std::vector<int64_t> ids(chunks[k].begin(), chunks[k].begin() + first + 1);
                    Done d;
                    const std::string keys = fmt(" ppl=%zu ppl_t=%d", k, o.kld_t);
                    if (!eng.request(keys, (long long) n_ctx - 1 - first, ids, d)) {
                        kld.err = fmt("chunk %zu: %s", k, d.err.c_str());
                        ok = false;
                        break;
                    }
                    pp_ms += d.prompt_ms;
                    dec_ms += d.decode_ms;
                    if ((k + 1) % 10 == 0) basalt::log::raw("  kld %zu/%zu chunks, %.0f s\n", k + 1, chunks.size(), secs(t1, Clock::now()));
                }
                kld.run_s = secs(t1, Clock::now());
                eng.stop();
                if (ok) {
                    summarize_rows(rows, kld);
                    kld.prompt_ms_chunk = pp_ms / (double) chunks.size();
                    kld.decode_ms_chunk = dec_ms / (double) chunks.size();
                }
            }
        }
    }


    // ---- report
    const std::string model = arg_value(args, "--model");

    // First finite positive value on the first line of an nvidia-smi CSV reply (e.g. "[N/A], 250.00" -> 250.0).
    auto first_positive_csv = [](const std::string& csv) -> double {
        const size_t nl = csv.find_first_of("\r\n");
        const std::string line = nl == std::string::npos ? csv : csv.substr(0, nl);
        for (const std::string& field : split(line, ',')) {
            char* end = nullptr;
            const double v = std::strtod(field.c_str(), &end);
            if (end == field.c_str()) continue;
            while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
            if (*end == '\0' && std::isfinite(v) && v > 0) return v;
        }
        return -1;
    };

    // the power limit of the primary GPU (the first card the engine reports, by PCI bus id): as set now, or the label the caller gave
    std::string primary_bus;
    if (info.count("gpus")) primary_bus = info["gpus"].substr(0, info["gpus"].find(','));
    Nvml::Snap primary;
    const bool have_primary = !primary_bus.empty() && nvml.snap_bus(primary_bus, primary);
    std::string power = "unknown";
    if (!o.power_label.empty()) {
        power = o.power_label;
        if (all_digits(power)) power += " W";
    } else if (have_primary && primary.effective_power_limit_w() > 0) {
        power = fmt("%.0f W", primary.effective_power_limit_w());
    } else if (primary_bus.empty() && !gpus_start.empty() && gpus_start[0].effective_power_limit_w() > 0) {
        power = fmt("%.0f W", gpus_start[0].effective_power_limit_w());
    } else if (const auto smi = basalt::platform::capture_output(
                   {"nvidia-smi", "-i", primary_bus.empty() ? "0" : primary_bus,
                    "--query-gpu=power.limit,enforced.power.limit", "--format=csv,noheader,nounits"}, false);
               smi) {
        if (const double w = first_positive_csv(*smi); w > 0) power = fmt("%.0f W", w);
    }
    // an integrated GPU has no power limit NVML reads (the system's is not the GPU's): no warning, the table says unknown.
    // Under --community a discrete GPU cannot use --power-label; the community-row check below reports any unread limit.
    const bool primary_integrated = have_primary && primary.vram_gib <= 0;
    if (power == "unknown" && !primary_integrated && !o.community)
        basalt::log::warn("basalt-bench", "the power limit could not be read; pass --power-label W");

    // one table row per test: values over the repetitions
    struct Row {
        std::string test;
        bool decode = false;
        std::vector<double> ts, acc, dlen;
        bool spec = false;   // some request drafted
    };
    std::vector<Row> rows;
    for (long long depth : o.depths) {
        Row r;
        r.test = fmt("pp%lld", depth);
        for (const Result& x : results)
            if (x.name == "prefill" && x.depth == depth) r.ts.push_back(prefill_engine_ts(x.d));
        if (!r.ts.empty()) rows.push_back(std::move(r));
    }
    for (size_t i = 0; i < kDecodeCount; ++i) {
        Row r;
        r.test = std::string("tg ") + kDecode[i].name;
        r.decode = true;
        for (const Result& x : results)
            if (x.name == kDecode[i].name) {
                r.ts.push_back(tok_s(x.d));
                r.acc.push_back(x.d.offered > 0 ? 100.0 * (double) x.d.accepted / (double) x.d.offered : 0.0);
                r.dlen.push_back(x.d.offered > 0 ? (double) x.d.offered / window_count(x) : 0.0);
                r.spec = r.spec || x.d.offered > 0;
            }
        if (!r.ts.empty()) rows.push_back(std::move(r));
    }
    auto mean = [](const std::vector<double>& v) {
        double s = 0;
        for (double x : v) s += x;
        return v.empty() ? 0.0 : s / (double) v.size();
    };
    auto sd = [&](const std::vector<double>& v) {
        if (v.size() < 2) return 0.0;
        const double m = mean(v);
        double s = 0;
        for (double x : v) s += (x - m) * (x - m);
        return std::sqrt(s / (double) (v.size() - 1));
    };
    auto ulen = [](const std::string& s) {
        size_t n = 0;
        for (unsigned char c : s)
            if ((c & 0xC0) != 0x80) ++n;
        return n;
    };

    std::string rep;
    if (o.format == "md" && do_perf) {
        rep += fmt("basalt-bench  build %s  power limit %s%s\n\n", BASALT_BENCH_GIT, power.c_str(), lossy.empty() ? "" : "  LOSSY");
        std::vector<std::array<std::string, 4>> cells;
        cells.push_back({"test", "t/s", "accept %", "draft len"});
        for (const Row& r : rows) {
            std::string ts = o.reps > 1 ? fmt("%.0f \xC2\xB1 %.0f", mean(r.ts), sd(r.ts)) : fmt("%.0f", mean(r.ts));
            cells.push_back({r.test, ts, r.decode && r.spec ? fmt("%.1f", mean(r.acc)) : "-",
                             r.decode && r.spec ? fmt("%.2f", mean(r.dlen)) : "-"});
        }
        size_t w[4] = {0, 0, 0, 0};
        for (const auto& c : cells)
            for (size_t k = 0; k < 4; ++k) w[k] = std::max(w[k], ulen(c[k]));
        auto cell = [&](const std::string& s, size_t k) {
            const std::string pad(w[k] - ulen(s), ' ');
            return k == 0 ? s + pad : pad + s;
        };
        for (size_t ri = 0; ri < cells.size(); ++ri) {
            std::string l = "|";
            for (size_t k = 0; k < 4; ++k) l += " " + cell(cells[ri][k], k) + " |";
            rep += l + "\n";
            if (ri == 0) {
                std::string s = "|";
                for (size_t k = 0; k < 4; ++k) s += " " + std::string(w[k] - (k == 0 ? 0 : 1), '-') + (k == 0 ? "" : ":") + " |";
                rep += s + "\n";
            }
        }
    }
    std::string community_row;
    basalt::program::CommunityRow crow;
    if (o.community) {
        // one aggregate per direction over the single cold pass: tokens over time summed across requests
        double pre_tps[2] = {0, 0}, pre_s[2] = {0, 0}, dec_tok = 0, dec_ms = 0;
        double t_tok[3] = {}, t_ms[3] = {}, t_acc[3] = {}, t_off[3] = {}, t_win[3] = {};   // per decode fixture
        for (const Result& x : results) {
            if (x.name == "prefill") {
                const int k = x.depth == kCommunityPrefillLong ? 1 : 0;
                pre_tps[k] = prefill_engine_ts(x.d);
                pre_s[k] = x.d.prompt_ms / 1000.0;
            } else {
                dec_tok += (double) x.d.generated;
                dec_ms += x.d.decode_ms;
                for (int k = 0; k < 3; ++k)
                    if (x.name == basalt::program::kCommunityTestNames[k]) {
                        t_tok[k] += (double) x.d.generated;
                        t_ms[k] += x.d.decode_ms;
                        t_acc[k] += (double) x.d.accepted;
                        t_off[k] += (double) x.d.offered;
                        t_win[k] += window_count(x);   // the table's draft length counts windows the same way
                    }
            }
        }
        std::string gpu_err;
        std::vector<std::pair<std::string, Nvml::Snap>> cards;
        const uint64_t ram_b = basalt::platform::total_physical_memory();
        for (const std::string& id : basalt::program::split_gpu_ids(info.count("gpus") ? info["gpus"] : "")) {
            Nvml::Snap g;
            if (!nvml.snap_bus(id, g) || g.name.empty()) {
                gpu_err = "NVML could not read the GPU at " + id;
                break;
            }
            // NVML gives an integrated GPU no memory size and no power limit: its memory is the machine's, and
            // its power is the submitter's to state, since the SoC's limit is not the GPU's
            const bool integrated = g.vram_gib <= 0;
            if (integrated) {
                g.vram_gib = (double) ram_b / (double) (1ull << 30);
                g.power_enforced_w = o.power_label.empty() ? -1 : std::atof(o.power_label.c_str());
                g.pcie_gen = g.pcie_width = -1;   // no PCIe link: NVML's answer for one is not a link
                if (g.power_enforced_w <= 0) {
                    gpu_err = "the GPU at " + id + " is integrated and NVML reads no power limit for it: pass --power-label W "
                              "with the system's power limit";
                    break;
                }
            }
            if (!integrated && !o.power_label.empty()) {   // a discrete card's row takes the limit NVML reads, never a label
                gpu_err = "--power-label is for an integrated GPU; NVML reads the limit of the GPU at " + id;
                break;
            }
            if (g.vram_gib <= 0 || g.power_enforced_w <= 0) {
                gpu_err = "NVML could not read the GPU at " + id;
                break;
            }
            g.name = short_card(g.name);
            crow.gpus.push_back({g.name, g.vram_gib, g.power_enforced_w, pcie_text(g), h2d_of(hw, id)});
            cards.emplace_back(id, g);
        }
        if (gpu_err.empty() && crow.gpus.empty()) gpu_err = "the engine did not report which GPUs it used";
        if (gpu_err.empty() && (pre_tps[0] <= 0 || pre_tps[1] <= 0 || dec_ms <= 0)) gpu_err = "a request reported no time";
        if (gpu_err.empty() && ram_b == 0) gpu_err = "the system RAM size could not be read";
        if (!gpu_err.empty()) {
            basalt::log::error("basalt-bench", "cannot write the community row: %s", gpu_err.c_str());
            std::fputs(rep.c_str(), stdout);
            return 1;
        }
        std::time_t now = std::time(nullptr);
        char day[16] = {};
        std::strftime(day, sizeof day, "%Y-%m-%d", std::localtime(&now));
        crow.submitter = o.submitter;
        crow.date = day;
        crow.commit = BASALT_BENCH_GIT;
        crow.engine_version = BASALT_VERSION;
        crow.preset = "community-1";
        crow.model = community_model;
        if (!info.count("kv") || info["kv"].empty()) {
            basalt::log::error("basalt-bench", "cannot write the community row: the engine did not report its KV cache format");
            return 1;
        }
        crow.kv = info["kv"];
        crow.ram_gib = (double) ram_b / (double) (1ull << 30);
        crow.cpu = hw.cpu;
        crow.ram_gbps = hw.ram_gbps;
        crow.os = basalt::platform::host_os_name();
        crow.quant = info.count("quant") ? info["quant"] : basalt::program::kUnknownLabel;
        crow.prefill_16k_tps = pre_tps[0];
        crow.prefill_64k_tps = pre_tps[1];
        crow.decode_tps = dec_tok / (dec_ms / 1000.0);
        for (int k = 0; k < 3; ++k) {
            crow.tests[k].decode_tps = t_ms[k] > 0 ? t_tok[k] / (t_ms[k] / 1000.0) : 0.0;
            if (t_off[k] > 0) {
                crow.tests[k].accept_pct = 100.0 * t_acc[k] / t_off[k];
                crow.tests[k].draft_len = t_off[k] / t_win[k];
            }
        }
        // the arguments the preset passed, without the model's path (the row names the model and quant)
        for (size_t k = 0; k < perf_args.size(); ++k) {
            if (perf_args[k] == "--model") { ++k; continue; }
            crow.engine_args += (crow.engine_args.empty() ? "" : " ") + perf_args[k];
        }
        community_row = basalt::program::community_row_text(crow);
        rep += "\n" + hardware_text(hw, cards);
        rep += fmt("\ncommunity-1: prefill 16K %.1f t/s (%.1f s), prefill 64K %.1f t/s (%.1f s), decode %.1f t/s (%.0f tokens in %.1f s), "
                   "each measured cold\n",
                   pre_tps[0], pre_s[0], pre_tps[1], pre_s[1], dec_tok / (dec_ms / 1000.0), dec_tok, dec_ms / 1000.0);
    }
    if (o.format == "md" && do_quality) {
        rep += fmt("\nquality suite: %s (role=%s, top=%d, max_context=%d, boot=%d%s)\n",
                   quality.ref_path.c_str(), basalt::program::quality::role_filter_name(quality.role),
                   quality.top_k, quality.max_context, quality.boot, quality.smoke ? ", smoke" : "");
        if (!quality.ran) {
            rep += "quality suite failed: " + quality.err + "\n";
        } else {
            rep += fmt("rows %lld  conversations %lld", (long long) quality.n_rows, (long long) quality.n_convs);
            if (quality.n_convs_skipped > 0) rep += fmt(" (%lld skipped > max_context)", (long long) quality.n_convs_skipped);
            rep += "\n";
            rep += fmt("KLD mean %.6f +/- %.6f  (naive +/- %.6f)\n", quality.kld_mean, quality.kld_se, quality.kld_naive_se);
            rep += fmt("  median %.6f  p90 %.6f  p95 %.6f  p99 %.6f  p99.9 %.6f  max %.6f\n",
                       quality.kld_median, quality.kld_p90, quality.kld_p95, quality.kld_p99, quality.kld_p99_9, quality.kld_max);
            rep += fmt("same top-1 %.2f +/- %.2f%%   mean dp %.2f +/- %.2f%%   RMS dp %.2f +/- %.2f%%\n",
                       quality.top1 * 100.0, quality.top1_se * 100.0,
                       quality.dp_mean * 100.0, quality.dp_mean_se * 100.0,
                       quality.dp_rms * 100.0, quality.dp_rms_se * 100.0);
            rep += fmt("PPL %.4f +/- %.4f   base PPL %.4f +/- %.4f   ln(PPL/base) %.6f +/- %.6f   ratio %.6f +/- %.6f\n",
                       quality.ppl_q, quality.ppl_q_se, quality.ppl_base, quality.ppl_base_se,
                       quality.ln_ppl_ratio, quality.ln_ppl_ratio_se, quality.ppl_ratio, quality.ppl_ratio_se);
            if (quality.rows_target_outside_topk > 0)
                rep += fmt("rows with next token outside top-K (excluded from PPL): %lld\n", (long long) quality.rows_target_outside_topk);
            if (quality.missing_ref_ids > 0)
                rep += fmt("warning: %lld reference ids missing from top-K rows (non-target ids bounded by row minimum)\n", (long long) quality.missing_ref_ids);
        }
    }
    if (o.format == "md" && do_kld) {
        rep += fmt("\nkld gate: %d chunks asked, T=%d\n", kld.n_chunks_asked, kld.t);
        if (!kld.ran) {
            rep += "kld gate failed: " + kld.err + "\n";
        } else {
            rep += fmt("chunks %lld  rows %lld\n", kld.chunks, kld.rows);
            rep += fmt("PPL %.4f +/- %.4f   base PPL %.4f   ln(PPL/base) %.5f\n", kld.ppl, kld.ppl_err, kld.base_ppl, kld.ln_ratio);
            rep += fmt("KLD mean %.5f  median %.5f  p99 %.4f  max %.4f\n", kld.kld_mean, kld.kld_median, kld.kld_p99, kld.kld_max);
            rep += fmt("same top-1 %.2f%%   mean |dlogp| of the base top-1 %.5f\n", kld.top1_pct, kld.dlogp);
        }
    }
    if (o.format == "md" && !lossy.empty()) rep += "\nLOSSY: lossy flags were on, so these numbers don't compare with a run without them\n";

    if (o.format == "json") {
        JW j;
        j.begin_obj();
        j.key("engine_version"); j.str(BASALT_VERSION);
        j.key("commit"); j.str(BASALT_BENCH_GIT);
        j.key("build_type"); j.str(BASALT_BENCH_BUILD_TYPE);
        j.key("cuda_toolkit"); j.str(BASALT_BENCH_CUDA);
        j.key("power_limit"); j.str(power);
        j.key("repetitions"); j.integer(o.reps);
        j.key("driver"); j.str(nvml.driver());
        j.key("cuda_driver"); j.str(nvml.cuda_driver());
        j.key("gpus");
        j.begin_arr();
        for (const auto& g : gpus_start) {
            j.begin_obj();
            j.key("name"); j.str(g.name);
            j.key("power_limit_w"); j.num(g.effective_power_limit_w());
            j.key("power_max_w"); j.num(g.power_max_w);
            j.key("sm_mhz"); j.integer(g.sm_mhz);
            j.key("mem_mhz"); j.integer(g.mem_mhz);
            j.end_obj();
        }
        j.end_arr();
        j.key("model"); j.str(model);
        j.key("engine_info");
        j.begin_obj();
        for (const auto& kv : info) { j.key(kv.first); j.str(kv.second); }
        j.end_obj();
        j.key("peer_tier"); j.str(peer_line);
        j.key("engine_args"); j.str(engine_args_text);
        j.key("lossy");   // the flags that change the model's output; empty for a run of the model as it is
        j.begin_arr();
        for (const auto& f : split(lossy, ',')) j.str(f);
        j.end_arr();
        j.key("summary");
        j.begin_arr();
        for (const Row& r : rows) {
            j.begin_obj();
            j.key("test"); j.str(r.test);
            j.key("tok_s_mean"); j.num(mean(r.ts));
            j.key("tok_s_stddev"); j.num(sd(r.ts));
            if (r.decode) {
                j.key("accept_pct_mean"); j.num(mean(r.acc));
                j.key("draft_len_mean"); j.num(mean(r.dlen));
            }
            j.end_obj();
        }
        j.end_arr();
        j.key("results");
        j.begin_arr();
        for (const Result& r : results) {
            j.begin_obj();
            j.key("repetition"); j.integer(r.run);
            j.key("test"); j.str(r.name == "prefill" ? fmt("pp%lld", r.depth) : "tg " + r.name);
            if (r.name == "prefill") {
                j.key("depth_tokens"); j.integer(r.depth);
                j.key("prompt_tokens"); j.integer(r.d.prompt);
                j.key("reused_tokens"); j.integer(r.d.reused);
                j.key("prompt_ms"); j.num(r.d.prompt_ms);
                j.key("wall_s"); j.num(r.d.wall_s);
                j.key("first_token_s"); j.num(r.d.first_token_s);
                j.key("wall_tok_s"); j.num(prefill_wall_ts(r.d));
                j.key("engine_tok_s"); j.num(prefill_engine_ts(r.d));
            } else {
                j.key("tok_s"); j.num(tok_s(r.d));
                j.key("tokens"); j.integer(r.d.generated);
                j.key("decode_ms"); j.num(r.d.decode_ms);
                j.key("drafted"); j.integer(r.d.offered);
                j.key("accepted"); j.integer(r.d.accepted);
                j.key("acceptance_pct"); j.num(r.d.offered > 0 ? 100.0 * (double) r.d.accepted / (double) r.d.offered : 0.0);
                j.key("tokens_per_pass"); j.num(r.d.generated > r.d.accepted ? (double) r.d.generated / (double) (r.d.generated - r.d.accepted) : 0.0);
                j.key("mean_draft_len"); j.num(r.d.offered > 0 ? (double) r.d.offered / window_count(r) : 0.0);
                j.key("finish"); j.str(r.d.finish);
                j.key("hit_pct"); j.num(r.d.lookups > 0 ? 100.0 * (double) r.d.hits / (double) r.d.lookups : 0.0);
                j.key("hits"); j.integer(r.d.hits);
                j.key("lookups"); j.integer(r.d.lookups);
                if (r.win.present) {
                    j.key("windows"); j.integer(r.win.windows);
                    j.key("mean_t"); j.num(r.win.mean_t);
                    j.key("tokens_per_window"); j.num(r.win.tokens_per_window);
                    j.key("ms_per_window"); j.num(r.d.decode_ms / (double) r.win.windows);
                    j.key("passes_per_s"); j.num(1000.0 * (double) r.win.windows / r.d.decode_ms);
                    j.key("mix_verify_ms"); j.num(r.win.mix);
                    j.key("verify_ms_by_t");
                    j.begin_obj();
                    for (size_t t = 1; t < r.win.verify_ms.size(); ++t)
                        if (r.win.verify_ms[t] > 0) { j.key(std::to_string(t)); j.num(r.win.verify_ms[t]); }
                    j.end_obj();
                    j.key("window_share_by_t");
                    j.begin_obj();
                    for (size_t t = 1; t < r.win.share.size(); ++t)
                        if (r.win.share[t] > 0) { j.key(std::to_string(t)); j.num(r.win.share[t]); }
                    j.end_obj();
                }
            }
            j.key("sm_mhz_after"); j.integer(r.sm_mhz);
            j.key("mem_mhz_after"); j.integer(r.mem_mhz);
            j.end_obj();
        }
        j.end_arr();
        if (do_quality) {
            j.key("quality");
            j.begin_obj();
            j.key("ran"); j.boolean(quality.ran);
            j.key("error"); j.str(quality.err);
            j.key("ref"); j.str(quality.ref_path);
            j.key("ref_model"); j.str(quality.ref_model);
            j.key("role"); j.str(basalt::program::quality::role_filter_name(quality.role));
            j.key("smoke"); j.boolean(quality.smoke);
            j.key("top_k"); j.integer(quality.top_k);
            j.key("max_context"); j.integer(quality.max_context);
            j.key("boot"); j.integer(quality.boot);
            j.key("rows"); j.integer(quality.n_rows);
            j.key("conversations"); j.integer(quality.n_convs);
            j.key("conversations_skipped"); j.integer(quality.n_convs_skipped);
            j.key("missing_ref_ids"); j.integer(quality.missing_ref_ids);
            j.key("rows_target_outside_topk"); j.integer(quality.rows_target_outside_topk);
            j.key("kld_mean"); j.num(quality.kld_mean);
            j.key("kld_se"); j.num(quality.kld_se);
            j.key("kld_naive_se"); j.num(quality.kld_naive_se);
            j.key("kld_median"); j.num(quality.kld_median);
            j.key("kld_p90"); j.num(quality.kld_p90);
            j.key("kld_p95"); j.num(quality.kld_p95);
            j.key("kld_p99"); j.num(quality.kld_p99);
            j.key("kld_p99_9"); j.num(quality.kld_p99_9);
            j.key("kld_max"); j.num(quality.kld_max);
            j.key("top1_pct"); j.num(quality.top1 * 100.0);
            j.key("top1_pct_se"); j.num(quality.top1_se * 100.0);
            j.key("dp_mean_pct"); j.num(quality.dp_mean * 100.0);
            j.key("dp_mean_pct_se"); j.num(quality.dp_mean_se * 100.0);
            j.key("dp_rms_pct"); j.num(quality.dp_rms * 100.0);
            j.key("dp_rms_pct_se"); j.num(quality.dp_rms_se * 100.0);
            j.key("ppl_q"); j.num(quality.ppl_q);
            j.key("ppl_q_se"); j.num(quality.ppl_q_se);
            j.key("ppl_base"); j.num(quality.ppl_base);
            j.key("ppl_base_se"); j.num(quality.ppl_base_se);
            j.key("ln_ppl_ratio"); j.num(quality.ln_ppl_ratio);
            j.key("ln_ppl_ratio_se"); j.num(quality.ln_ppl_ratio_se);
            j.key("ppl_ratio"); j.num(quality.ppl_ratio);
            j.key("ppl_ratio_se"); j.num(quality.ppl_ratio_se);
            j.key("load_s"); j.num(quality.load_s);
            j.key("run_s"); j.num(quality.run_s);
            j.key("engine_args"); j.str(quality.engine_args);
            j.end_obj();
        }
        if (do_kld) {
            j.key("kld");
            j.begin_obj();
            j.key("ran"); j.boolean(kld.ran);
            j.key("error"); j.str(kld.err);
            j.key("chunks"); j.integer(kld.chunks);
            j.key("rows"); j.integer(kld.rows);
            j.key("t"); j.integer(kld.t);
            j.key("ppl"); j.num(kld.ppl);
            j.key("ppl_err"); j.num(kld.ppl_err);
            j.key("base_ppl"); j.num(kld.base_ppl);
            j.key("kld_mean"); j.num(kld.kld_mean);
            j.key("kld_median"); j.num(kld.kld_median);
            j.key("kld_p99"); j.num(kld.kld_p99);
            j.key("kld_max"); j.num(kld.kld_max);
            j.key("top1_pct"); j.num(kld.top1_pct);
            j.key("prompt_ms_per_chunk"); j.num(kld.prompt_ms_chunk);
            j.key("decode_ms_per_chunk"); j.num(kld.decode_ms_chunk);
            j.key("engine_args"); j.str(kld.args);
            j.end_obj();
        }
        j.end_obj();
        rep = j.text() + "\n";
    }
    std::fputs(rep.c_str(), stdout);
    if (!community_row.empty()) {
        const std::string dir = o.community_dir.empty() ? std::string(BASALT_BENCH_SOURCE_DIR) + "/docs/community" : o.community_dir;
        std::string why;
        basalt::program::CommunityEdit edit;
        bool added = false;
        std::error_code dir_ec;
        // a release build names the checkout of the machine that built it: never create that path here
        if (o.community_dir.empty() && !fs::is_directory(dir, dir_ec))
            why = "the checkout this build came from is not on this machine; give --community-dir DIR";
        else
            added = basalt::program::community_write_run(dir, crow, why, &edit);
        std::printf("\nCOMMUNITY ROW:\n%s\n", (added ? edit.row_text : community_row).c_str());
        std::fflush(stdout);
        if (added && edit.replaced) {
            basalt::log::info("basalt-bench", "%s already held a run of this setup (submitter, model, quant, GPUs, CPU, RAM, system): it was overwritten",
                              edit.path.c_str());
            if (!edit.notes.empty())
                basalt::log::info("basalt-bench", "its notes were kept: \"%s\". Check they still apply to this run", edit.notes.c_str());
            basalt::log::info("basalt-bench", "review the file, commit it and open a pull request (docs/community.md)");
        } else if (added) {
            basalt::log::info("basalt-bench", "the run was written to %s; review it, commit it and open a pull request (docs/community.md)",
                              edit.path.c_str());
        } else {
            basalt::log::warn("basalt-bench", "the run was not written under %s (%s); save the row above as docs/community/runs/MODEL/ID.json "
                              "(MODEL: the model name in lower case, ID: see docs/community.md), run python3 tools/check_benchmarks.py --fix on "
                              "docs/community and open a pull request (docs/community.md)", dir.c_str(), why.c_str());
        }
    }
    return (do_kld && !kld.ran) || (do_quality && !quality.ran) ? 1 : 0;
}
