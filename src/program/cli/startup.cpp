#include "startup.hpp"
#include "arguments.hpp"
#include "doctor.hpp"
#include "help.hpp"
#include "serve.hpp"

#include "basalt_git.h"
#include "basalt_version.h"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace basalt::program::cli {

namespace {

// Resolves the registered adapter for the pack at `path`. When `quiet` is true, errors leave `adapter` null without
// logging (used when `-h`/`--help` also appears in argv and may be a help request rather than a flag value).
std::optional<int> resolve_adapter(const std::string& path, const model::ModelAdapter*& adapter,
                                   program::PackIdentity& identity, core::ModelFile& file, bool quiet = false) {
    std::string err;
    if (!file.open(path, err, true) || !file.load_meta(err)) {
        if (quiet) return std::nullopt;
        basalt::log::error("basalt", "--model: %s", err.c_str());
        return 2;
    }
    const basalt::core::Json* kv = file.meta().get("gguf_kv");
    const basalt::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    const std::string name = arch && arch->is_string() ? arch->s : std::string();
    adapter = model::find_adapter(name);
    if (adapter == nullptr) {
        if (quiet) return std::nullopt;
        basalt::log::error("basalt", "--model: %s", model::unavailable_architecture(name).c_str());
        return 2;
    }
    identity = program::identify_pack(file);
    return std::nullopt;
}

// The architecture named in the file --model gives; empty without one. An exit code when it cannot be used.
std::optional<int> find_model(int argc, char** argv, const model::ModelAdapter*& adapter,
                              program::PackIdentity& identity, core::ModelFile& file) {
    std::string path;
    bool saw_help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            path = argv[++i];
        } else if (a == "--help" || a == "-h") {
            saw_help = true;
        }
    }
    if (path.empty()) return std::nullopt;
    return resolve_adapter(path, adapter, identity, file, saw_help);
}

// Some special token names have a pack-specific part denoted by one '*'.
struct TokenPattern {
    std::string_view name;
    size_t star = name.find('*');

    bool matches(std::string_view text) const {
        if (star == std::string_view::npos) return text == name;
        return text.size() >= name.size() - 1 && text.starts_with(name.substr(0, star)) && text.ends_with(name.substr(star + 1));
    }
};

// What the flags left unset: each id is the pack's own token.
void pack_tokens(const model::ModelAdapter& adapter, CommonOptions& o, const core::ModelFile& file) {
    std::string err;
    std::vector<uint8_t> text;
    basalt::core::Json vocab;
    const model::TokenNames names = adapter.token_names();
    // Only a few token names matter to startup. Keep wildcard candidates in map order
    // so the first matching spelling and duplicate-key rules stay the same.
    std::vector<TokenPattern> patterns;
    for (const auto& name : names.eos) patterns.push_back({name});
    for (const auto* name : {&names.turn, &names.image_pad, &names.video_pad, &names.reply_role, &names.system_role})
        patterns.push_back({*name});
    const auto wanted = [&](const std::string& key) {
        for (const auto& pattern : patterns)
            if (pattern.matches(key)) return true;
        return false;
    };
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), text, err) ||
        !basalt::core::parse_json((const char*) text.data(), text.size(), vocab, err, wanted)) {
        basalt::log::warn("basalt", "the pack's vocabulary cannot be read (%s): no end-of-turn or turn token", err.c_str());
        return;
    }
    auto id_of = [&](const std::string& name) -> int64_t {
        const TokenPattern pattern{name};
        for (const auto& [text, v] : vocab.members)
            if (pattern.matches(text)) return (int64_t) v.u64();
        return -1;
    };
    if (o.eos_ids.empty())
        for (const std::string& name : names.eos)
            if (const int64_t id = id_of(name); id >= 0) o.eos_ids.push_back(id);
    if (!o.turn_token_given) o.turn_token = id_of(names.turn);
    if (!names.reply_role.empty()) o.reply_role_token = id_of(names.reply_role);
    if (!names.system_role.empty()) o.system_role_token = id_of(names.system_role);
    if (!o.image_pad_given) o.image_pad_id = id_of(names.image_pad);
    if (!names.video_pad.empty()) o.video_pad_id = id_of(names.video_pad);
}

}  // namespace

std::optional<int> start(int argc, char** argv, std::unique_ptr<CommonOptions>& out, const model::ModelAdapter*& adapter) {
    // **UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH.**  `stdout` redirected to a
    // pipe or a file is block-buffered, so a program that dies loses every line it had already printed - which
    // turns "it crashed at step 7" into "it crashed somewhere", and the difference is a debugging session.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
        // the release and the commit it was built from (none outside a git checkout); the server reads both from here
        if (std::strcmp(BASALT_BENCH_GIT, "unknown") == 0) std::printf("v%s\n", BASALT_VERSION);
        else std::printf("v%s (%s%s)\n", BASALT_VERSION, BASALT_BENCH_GIT, BASALT_BENCH_DIRTY ? "-dirty" : "");
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--list-flags") == 0) {   // the server's flag check: before anything touches CUDA
        for (const char* flag : model::built_flag_names()) std::printf("%s\n", flag);
        return 0;
    }
    if (argc >= 2 && std::strcmp(argv[1], "serve") == 0) return serve_subcommand(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "doctor") == 0) return doctor_subcommand(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "config") == 0) return config_subcommand(argc, argv);
    basalt::platform::install_crash_handler();
    // if memory runs out the kernel ends this process first, not the rest of the machine
    basalt::platform::prefer_oom_victim();
    // the CPU expert pool keeps its speed while the window is in the background
    if (!basalt::platform::keep_full_speed())
        basalt::log::warn("basalt", "full-speed scheduling refused: decode slows while the window is in the background");
    // a scheduled task starts its program at below-normal priority, and its pages are then the first to go to the page
    // file when memory runs short
    if (basalt::platform::leave_background_priority())
        basalt::log::info("basalt", "started at background priority (a scheduled task's default): raised to normal");
    // Windows' battery usage lists the engine under its own name instead of adding its energy to "System"
    basalt::platform::show_in_battery_usage();
    // Kernels load on first use: loading every kernel of the engine and of cuBLAS at context creation holds a few
    // hundred MiB of device memory for code that never runs.  The expert cache's sizing keeps back room for what loads
    // later (`kLazyKernelsMib`).  CUDA_MODULE_LOADING=EAGER restores the up-front load; batched serving sets it (below).
    const bool module_loading_set = std::getenv("CUDA_MODULE_LOADING") != nullptr;
    if (!module_loading_set) basalt::platform::set_env("CUDA_MODULE_LOADING", "LAZY");
    program::PackIdentity identity;
    core::ModelFile file;
    if (const auto code = find_model(argc, argv, adapter, identity, file)) return *code;
    auto fill_adapter_meta = [&](CommonOptions& opts) {
        opts.arch = adapter->arch();
        opts.model_name = identity.known ? identity.model : "";   // empty: the bench writes no community row
        opts.community_kv = identity.community_kv;
        opts.quality_flags = adapter->quality_flags();
        opts.quality_window = adapter->quality_window();
    };
    out = adapter != nullptr ? adapter->make_options() : std::make_unique<CommonOptions>();
    if (adapter != nullptr) fill_adapter_meta(*out);
    if (const auto code = parse_options(argc, argv, *out, adapter)) return *code;
    // If another flag masked --model during the pre-scan, resolve now and re-parse into the adapter's options object.
    if (adapter == nullptr && !out->model.empty()) {
        if (const auto code = resolve_adapter(out->model, adapter, identity, file)) return *code;
        out = adapter->make_options();
        fill_adapter_meta(*out);
        if (const auto code = parse_options(argc, argv, *out, adapter)) return *code;
    }
    CommonOptions& o = *out;
    // the dry run (--gpu-plan) generates nothing: no token ids and no grammar forms
    if (adapter != nullptr && o.gpu_plan) {
        o.plan_spec = adapter->planned_spec(o);
    } else if (adapter != nullptr) {
        // The pre-scan can see a different path when a flag consumes a model-looking argument.
        std::string ferr;
        if (file.path() != o.model && (!file.open(o.model, ferr, true) || !file.load_meta(ferr))) {
            basalt::log::error("basalt", "--model: %s", ferr.c_str());
            return 2;
        }
        pack_tokens(*adapter, o, file);
        // nothing would end a reply
        if (o.eos_ids.empty() && o.generates && (o.serve || (o.max_new > 0 && o.stop_eos))) {
            basalt::log::error("basalt", "this pack names no end-of-text token: give --eos-ids");
            return 2;
        }
        basalt::program::grammar::set_tool_form(adapter->tool_form(file));
        basalt::program::grammar::set_reply_form(adapter->reply_form(file));
    }
    // Batched serving reads a prompt on its own thread while verify windows run.  A lazy kernel load on that thread
    // synchronizes the context and can wait on a window kernel that waits on the load, so batched serving of a model that
    // reads beside windows loads every kernel up front.  An explicit CUDA_MODULE_LOADING wins.
    if (o.serve && o.batch >= 2 && !module_loading_set && (adapter == nullptr || adapter->reads_beside(o))) {
        basalt::platform::set_env("CUDA_MODULE_LOADING", "EAGER");
        // CUDA otherwise finalizes the engine and cuBLAS binaries on one CPU thread. Bound the work
        // to the process's physical cores and stop at eight, where startup stopped improving.
        if (!std::getenv("CUDA_BINARY_LOADER_THREAD_COUNT")) {
            const size_t cores = basalt::platform::detect_cpu_topology(false).worker_cores.size();
            if (cores > 1)
                basalt::platform::set_env("CUDA_BINARY_LOADER_THREAD_COUNT", std::to_string(std::min<size_t>(cores, 8)));
        }
    }
    // cuBLAS allocates a default workspace pool with each handle. A model whose handles all run on workspaces of their
    // own never uses it, so it gets the smallest pool the cuBLAS guide names. Such a handle keeps that only while it sets
    // its workspace after every cublasSetStream (which resets the handle to the default pool). An explicit
    // CUBLAS_WORKSPACE_CONFIG wins.
    if (adapter != nullptr && adapter->blas_own_workspaces() && std::getenv("CUBLAS_WORKSPACE_CONFIG") == nullptr)
        basalt::platform::set_env("CUBLAS_WORKSPACE_CONFIG", ":16:8");
    return std::nullopt;
}

std::optional<int> prepare_model_process(const CommonOptions& o) {
    if (o.model.empty()) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        usage();
        return 2;
    }
    // The pack's section digests are checked once here, at the load boundary: metadata reads and --gpu-plan keep
    // reading only the header and meta, and a corrupted pack is refused before any loader touches its weights.
    {
        core::ModelFile container;
        std::string verr;
        if (!container.open(o.model, verr, true)) {
            basalt::log::error("basalt", "--model: %s", verr.c_str());
            return 2;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!container.verify_sections(verr)) {
            basalt::log::error("basalt", "--model: %s", verr.c_str());
            return 2;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t section_bytes = 0;
        for (const auto& section : container.sections()) section_bytes += section.bytes;
        basalt::log::info("basalt", "container digest check: %zu sections, %.2f GiB in %.1f s",
                          container.sections().size(), (double) section_bytes / 1073741824.0, s);
    }
    // a load that exhausts the RAM ends here instead of swapping the machine to a halt; stopped at READY
    if (o.serve) basalt::platform::start_memory_watchdog(basalt::platform::load_ram_floor(basalt::platform::ram_reserve()));
    // the serve protocol's pipes carry bytes, so its newlines are the engine's own
    if (o.serve) basalt::platform::set_stdio_binary();
    return std::nullopt;
}

}  // namespace basalt::program::cli
