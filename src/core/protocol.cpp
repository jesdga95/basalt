// src/core/protocol.cpp - the protocol lines the server reads from stdout (protocol.hpp).
#include "basalt/protocol.hpp"

#include "basalt/log_text.hpp"

#include <cstdarg>
#include <cstdio>

namespace basalt::protocol {

void emit_text(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

void emit(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_text(basalt::log::format_v(fmt, ap));
    va_end(ap);
}

std::string context_overflow_line(long long prompt, long long max_new, long long context, int slot) {
    std::string l = "ERR context_overflow prompt=" + std::to_string(prompt) + " max_new=" + std::to_string(max_new) +
                    " context=" + std::to_string(context);
    if (slot >= 0) l += " slot=" + std::to_string(slot);
    l += ": prompt (" + std::to_string(prompt) + " tokens) + max_new (" + std::to_string(max_new) + ") exceeds ";
    l += slot >= 0 ? "slot " + std::to_string(slot) + "'s context (" : "the context (";
    return l + std::to_string(context) + ")\n";
}

std::string context_no_room_line(long long prompt, long long context) {
    return "ERR context_no_room prompt=" + std::to_string(prompt) + " context=" + std::to_string(context) +
           ": prompt (" + std::to_string(prompt) + " tokens) leaves no room to answer in the context (" +
           std::to_string(context) + ")\n";
}

std::string context_kv_room_line(long long prompt, const std::string& why) {
    return "ERR context_kv_room prompt=" + std::to_string(prompt) + ": prompt (" + std::to_string(prompt) +
           " tokens) exceeds the context the KV pool has room for (" + why + ")\n";
}

std::string conversation_line(size_t parked, size_t bytes, size_t retained, size_t evictions, size_t dropped,
                              uint64_t refused, long long restored, double restored_ms,
                              const DiskFigures* disk, long long locked_mib,
                              long long lock_skipped_mib, const core::ParkFigures* park) {
    std::string l = "CONV parked=" + std::to_string(parked) + " bytes=" + std::to_string(bytes) +
                    " retained=" + std::to_string(retained) + " evictions=" + std::to_string(evictions) +
                    " dropped=" + std::to_string(dropped) + " refused=" + std::to_string(refused);
    if (locked_mib >= 0) l += " locked_mib=" + std::to_string(locked_mib);
    if (lock_skipped_mib >= 0) l += " lock_skipped_mib=" + std::to_string(lock_skipped_mib);
    if (disk) {
        const auto word = [&l](const char* name, uint64_t v) { l += " disk_"; l += name; l += "=" + std::to_string(v); };
        word("files", disk->files);
        word("bytes", disk->bytes);
        word("counted", disk->counted);
        word("budget", disk->budget);
        word("written", disk->written);
        word("written_bytes", disk->written_bytes);
        word("whole_bytes", disk->whole_bytes);
        word("read_bytes", disk->read_bytes);
        word("restored", disk->restored);
        word("evicted", disk->evicted);
        word("dropped", disk->dropped);
        word("streamed", disk->streamed);
        word("streamed_bytes", disk->streamed_bytes);
        word("kv_in_files", disk->kv_in_files);
        word("refused_budget", disk->refused_budget);
        word("refused_volume", disk->refused_volume);
        word("refused_queue", disk->refused_queue);
    }
    if (park) {
        const auto word = [&l](const char* name, uint64_t v) { l += " "; l += name; l += "=" + std::to_string(v); };
        word("refused_no_telemetry", park->refused_no_telemetry);
        word("refused_guard", park->refused_guard);
        word("refused_short", park->refused_short);
        word("not_stored", park->not_stored);
        word("yield_short", park->yield_short);
    }
    if (restored >= 0) {
        char ms[32];
        std::snprintf(ms, sizeof ms, "%.1f", restored_ms);
        l += " restored=" + std::to_string(restored) + " restored_ms=" + ms;
    }
    return l + "\n";
}

}  // namespace basalt::protocol
