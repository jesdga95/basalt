// include/basalt/protocol.hpp - the engine's one way to write a protocol line to stdout.
//
// The server reads stdout line by line. A line is built whole and written with one call, so lines from different
// threads never interleave and a line is never split by another. A line made of several pieces (a token list) is
// built into a string first and passed to `emit_text`.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <string>

#include "basalt/log.hpp"
#include "basalt/platform/format_check.hpp"

namespace basalt::protocol {

/// Writes `line` (its newline included) to stdout in one call and flushes.
inline void emit_text(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

inline void emit(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);
inline void emit(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_text(basalt::log::detail::format(fmt, ap));
    va_end(ap);
}

/// `ERR context_overflow prompt=N max_new=M context=C[ slot=S]: <message>`: the prompt and its answer do not fit the
/// context (a slot's own, when `slot` >= 0). The fields are the facts the server reads; the message is for people.
inline std::string context_overflow_line(long long prompt, long long max_new, long long context, int slot = -1) {
    std::string l = "ERR context_overflow prompt=" + std::to_string(prompt) + " max_new=" + std::to_string(max_new) +
                    " context=" + std::to_string(context);
    if (slot >= 0) l += " slot=" + std::to_string(slot);
    l += ": prompt (" + std::to_string(prompt) + " tokens) + max_new (" + std::to_string(max_new) + ") exceeds ";
    l += slot >= 0 ? "slot " + std::to_string(slot) + "'s context (" : "the context (";
    return l + std::to_string(context) + ")\n";
}

/// `ERR context_no_room prompt=N context=C: <message>`: the prompt leaves no room to answer.
inline std::string context_no_room_line(long long prompt, long long context) {
    return "ERR context_no_room prompt=" + std::to_string(prompt) + " context=" + std::to_string(context) +
           ": prompt (" + std::to_string(prompt) + " tokens) leaves no room to answer in the context (" +
           std::to_string(context) + ")\n";
}

/// `ERR context_kv_room prompt=N: <message>`: the KV pool cannot back the prompt's cells and nothing runs that could
/// give room back. `why` is the pool's own reason (the model's, e.g. its elastic KV's figures).
inline std::string context_kv_room_line(long long prompt, const std::string& why) {
    return "ERR context_kv_room prompt=" + std::to_string(prompt) + ": prompt (" + std::to_string(prompt) +
           " tokens) exceeds the context the KV pool has room for (" + why + ")\n";
}

/// The streamed park/restore figures of the conversation cache, carried by the `CONV` line: what the paths that move
/// a conversation one block-file-sized piece at a time carried, and what the window pool is doing right now.
struct ConversationStream {
    uint64_t streamed = 0;        // conversations streamed to disk when the RAM park tier refused them
    uint64_t drops = 0;           // streamed parks the windowed RAM gate or the disk queue refused
    uint64_t stream_bytes = 0;    // the small parts and K/V tail those parks carried through host RAM
    uint64_t restored = 0;        // restores that read a parked conversation through the window pool, not whole
    size_t win_slots = 0;         // transfer-window slots in the pool (zero until the first streamed restore)
    uint64_t win_slot_bytes = 0;  // one slot: one block's K/V cells across every layer
    uint64_t win_acquires = 0;    // blocks the pool has carried on streamed restores: times win_slot_bytes moved
    uint64_t win_waits = 0;       // acquisitions that found every slot out: the transfer pipeline's backpressure
};

/// `CONV parked=N bytes=N evictions=N refused=N[ restored=N restored_ms=X][ streamed=N drops=N stream_bytes=N
/// stream_restored=N win_slots=N win_slot_bytes=N win_acquires=N win_waits=N]`: the conversation cache's RAM tier and
/// the parkings RAM admission refused since startup, after a park, a refusal or (with `restored` >= 0, the tokens a request
/// got back and the ms it took) a restore.  With `stream`, the streamed paths and their window pool as well:
/// the engine sends it once the pool exists or something has streamed, so a server that never sees it has nothing to
/// report.
inline std::string conversation_line(size_t parked, size_t bytes, size_t evictions, uint64_t refused,
                                     long long restored = -1, double restored_ms = 0,
                                     const ConversationStream* stream = nullptr) {
    std::string l = "CONV parked=" + std::to_string(parked) + " bytes=" + std::to_string(bytes) +
                    " evictions=" + std::to_string(evictions) + " refused=" + std::to_string(refused);
    if (restored >= 0) {
        char ms[32];
        std::snprintf(ms, sizeof ms, "%.1f", restored_ms);
        l += " restored=" + std::to_string(restored) + " restored_ms=" + ms;
    }
    if (stream != nullptr)
        l += " streamed=" + std::to_string(stream->streamed) + " drops=" + std::to_string(stream->drops) +
             " stream_bytes=" + std::to_string(stream->stream_bytes) +
             " stream_restored=" + std::to_string(stream->restored) +
             " win_slots=" + std::to_string(stream->win_slots) +
             " win_slot_bytes=" + std::to_string(stream->win_slot_bytes) +
             " win_acquires=" + std::to_string(stream->win_acquires) +
             " win_waits=" + std::to_string(stream->win_waits);
    return l + "\n";
}

}  // namespace basalt::protocol
