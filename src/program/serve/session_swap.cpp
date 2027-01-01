// src/program/serve/session_swap.cpp - the session server's batch rounds: a slot swapped out and in, preemption, the next
// batch window, and the image encoder's commands.
#include "err_line.hpp"
#include "preempt_policy.hpp"
#include "session_runtime.hpp"
#include "basalt/model/image_pair.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace basalt::program::serve {

constexpr size_t kImagesAhead = 32;   // the pictures read ahead for encode_images

// The second read may move ahead of the first write only for distinct files. A different spelling or a link can
// name the same file. Unknown paths (including a not-yet-created input) keep the serial read-after-write order.
static bool independent_image_input(const std::string& output, const std::string& input) {
    if (output == input) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path src{std::u8string(input.begin(), input.end())};
    if (!fs::is_regular_file(src, ec)) return false;
    const fs::path dst{std::u8string(output.begin(), output.end())};
    if (!fs::exists(dst, ec)) return !ec;
    return !fs::equivalent(dst, src, ec) && !ec;
}

// Slot `b` preempted: its cells to RAM and its pool pages back (swap preemption); false when they could not be saved.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    basalt::core::RunningState rs;
    basalt::model::Result r = s.running_state(sl.p, true, rs);
    if (r.ok()) r = s.save_cells(sl.swap, sl.p);
    if (r.ok()) {   // the running state too (its head, then its regions): the session's own buffers go back with its cells
        sl.swap_state.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), sl.swap_state.begin());
        if (std::string e; !basalt::core::running_copy_out(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    }
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not be preempted (%s)", b, r.message.c_str());
        sl.swap.clear();
        sl.swap_state.clear();
        return false;
    }
    s.kv_trim(0);
    sl.swapped = true;
    if ((size_t) b < pool_ready_.size()) pool_ready_[(size_t) b] = 0;
    ++preempted_total_;
    basalt::log::info("basalt serve", "KV pool: slot %d preempted at %lld positions, its cells in RAM (%s)", b, (long long) sl.p,
                      s.kv_pool_line().c_str());
    return true;
}

// A request that no single running slot's end can make room for (its pool's free room plus that slot's backing) takes
// its room from the newest running slots (preempted: they resume, oldest first, once the pool backs them); a request
// whose room a running slot's end will cover waits for that end. Models without a pool-fit check fall back to comparing
// against the longest running conversation. `refused` is the pool's refusal of the request: returned as it is when no
// slot is preempted, so the request ends with the pool's own reason.
basalt::model::Result SessionRuntime::preempt_for(int b, int64_t positions, basalt::model::Result refused) {
    std::vector<RunningSlotCandidate> running;
    for (int i = 0; i < (int) bs.size(); ++i)
        if (i != b && bs[(size_t) i].active && !bs[(size_t) i].swapped) {
            running.push_back({i, bs[(size_t) i].p, (int64_t) bs[(size_t) i].t0.time_since_epoch().count(),
                               sessions_[(size_t) b]->kv_fits_after(positions, *sessions_[(size_t) i])});
        }
    basalt::model::Result r = std::move(refused);
    const std::vector<int> order = preempt_order(positions, running);
    if (order.empty()) return r;
    for (const int y : order) {
        if (!swap_out(y)) continue;
        r = pool_back(b, positions, b != 0);
        if (r.status != basalt::model::Status::Refused || r.host_pressure) break;
    }
    return r;
}

// A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot.
bool SessionRuntime::swap_in(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    // idle conversations leave VRAM for it first (pool_back), as for any running slot
    if (const basalt::model::Result backed = pool_back(b, want, true, /*force_yield=*/true); backed.status == basalt::model::Status::Refused) {
        // the pool could not back it: say why (once a second a slot) so a stall can be told from a spin
        const double now = busy_now();
        double& said = bs[(size_t) b].resume_said;
        if (now - said >= 1.0) {
            said = now;
            // who holds the pool at this moment: every active slot's state and backing
            std::string owners;
            for (int i = 0; i < (int) bs.size(); ++i) {
                const BSlot& o2 = bs[(size_t) i];
                const std::string line = sessions_[(size_t) i]->kv_pool_line();
                if (!o2.active && line.find("backs 0 MiB") != std::string::npos) continue;
                owners += " | slot " + std::to_string(i) + (o2.active ? "" : " idle") + (o2.swapped ? " swapped" : "") +
                          (o2.partial ? " partial" : "") + (o2.cached ? " cached" : "") +
                          (park_refused(i) ? " park-refused" : "") + " idle=" + std::to_string((int)(busy_now() - o2.idle_busy)) +
                          "s p=" + std::to_string(o2.p) + " " + line;
            }
            basalt::log::warn("basalt serve", "KV pool: slot %d cannot resume at %lld positions (%s)%s", b, (long long) sl.p,
                              backed.message.c_str(), owners.c_str());
        }
        return false;
    }
    basalt::model::Result r = s.restore_cells(sl.swap, sl.p);
    basalt::core::RunningState rs;
    if (r.ok()) r = s.running_restore_begin(sl.p);
    if (r.ok()) r = s.running_state(sl.p, false, rs);
    if (r.ok() && rs.bytes() != sl.swap_state.size()) r = {basalt::model::Status::Error, "the running state's size"};
    if (std::string e; r.ok() && !basalt::core::running_copy_in(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    if (r.ok()) r = s.running_restored(sl.p, sl.swap_state.data());
    if (r.ok() && (int64_t) sl.ids.size() >= sl.p) r = s.set_history(sl.ids.data(), sl.p);
    if (r.ok()) s.set_adapter(sl.active_adapter());
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not resume (%s)", b, r.message.c_str());
        return false;
    }
    sl.swap.clear();
    sl.swap_state.clear();
    sl.swapped = false;
    basalt::log::info("basalt serve", "KV pool: slot %d resumes at %lld positions (%s)", b, (long long) sl.p, s.kv_pool_line().c_str());
    return true;
}

void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    // a slot that resumes and another preempted in one round leave both counts as they were: the slots and the
    // preemption count still moved, so the line goes out again
    if (running == sched_running_ && swapped == sched_swapped_ && preempted_total_ == sched_preemptions_ &&
        which == sched_which_)
        return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    sched_preemptions_ = preempted_total_;
    sched_which_ = which;
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s\n", running, swapped, (long long) preempted_total_,
                which.empty() ? "-" : which.c_str());
    std::fflush(stdout);
}

// Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest
// first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cells to RAM) and asks
// again; when nothing newer is left to preempt it sits out the round. When none can run, including when every active
// slot is swapped and none could resume, the newest such request ends (finish `room`): its conversation stays cached,
// so the next round's room comes from it. When every active slot is swapped and none resumes, a bounded grace first
// lets a pending release (a PFREE of a partial read, a slot ending) or a re-admission free room before `room` ends
// requests. While no slot can run beside a disk write, a bounded heartbeat says which slots wait for room.
namespace {
constexpr auto kSwappedRoomGrace = std::chrono::milliseconds(2000);
}

bool SessionRuntime::next_batch_window() {
    drain_partial_releases();
    struct InWindow {
        bool& on;
        const bool was;
        ~InWindow() { on = was; }
    } in_window{in_window_, in_window_};
    in_window_ = true;
    burst_held = 0;
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        BSlot& sl = bs[(size_t) b];
        if (!sl.swapped) continue;
        if (sl.stop) {   // a stopped request ends without coming back (end_slot drops its swapped state and cache)
            end_slot(b, "cancel");
            continue;
        }
        if (!swap_in(b)) continue;   // a younger (smaller) one may still fit: do not wait behind it
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0, newest = -1, newest_swapped = -1;
    bool landed = false;   // a pipelined job landed in this pass: its slots are not backed for a next window
    for (const int b : order) {
        if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently running on card 1
            ++ready;
            continue;
        }
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.swapped) {
            pool_ready_[(size_t) b] = 0;
            bs[(size_t) b].gap_armed = false;   // a KV wait is not a judged gap, also when this pass ends without a round
            newest_swapped = b;
            continue;
        }
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        basalt::model::Result r = pool_back(b, want, true, false, 0, /*decode_window=*/true);
        // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
        for (auto it = order.rbegin(); r.status == basalt::model::Status::Refused && !r.host_pressure && it != order.rend() && *it != b; ++it) {
            const BSlot& y = bs[(size_t) *it];
            if (!y.active || y.swapped) continue;
            // a job in flight on the split pipeline lands before a running slot gives its pages up: the job may hold that slot
            bool job_in_flight = false;
            for (int s = 0; s < (int) bs.size() && !job_in_flight; ++s) job_in_flight = pipeline_slot_inflight(s);
            if (!drain_split_pipeline()) return false;
            landed = landed || job_in_flight;
            if (job_in_flight) {   // the landed job may have freed the room: ask again before a running slot is swapped out
                r = pool_back(b, want, true, false, 0, /*decode_window=*/true);
                if (r.status != basalt::model::Status::Refused || r.host_pressure) continue;
            }
            if (!y.active || !swap_out(*it)) continue;   // the drain may have ended this slot
            r = pool_back(b, want, true, false, 0, /*decode_window=*/true);
        }
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) basalt::log::info("basalt serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != basalt::model::Status::Refused) {
            emit_err("%s", r.message.c_str());
            return false;
        }
        if (sl.stop) {   // a stopped request that cannot run its window ends here
            end_slot(b, "cancel");
            continue;
        }
        pool_ready_[(size_t) b] = 0;
        bs[(size_t) b].gap_armed = false;
        newest = b;
        if (!waited) basalt::log::info("basalt serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    // Every active slot is swapped and none could resume: no running slot can give room back, so this is the same
    // none-can-run escape as a running slot the pool cannot back (the newest such request ends with `room`), after a
    // bounded grace so a pending PFREE/release can free a partial or idle holder first.
    const bool all_swapped_blocked = ready == 0 && newest < 0 && newest_swapped >= 0;
    if (all_swapped_blocked) newest = newest_swapped;
    if (ready == 0 && newest >= 0 && disk.writing_here()) {   // beside a write: its end may make room
        const Clock::time_point now = Clock::now();
        if (room_beat_.time_since_epoch().count() == 0 || now - room_beat_ >= std::chrono::seconds(10)) {
            room_beat_ = now;
            for (const int b : order)
                if (bs[(size_t) b].active && !pool_ready_[(size_t) b]) {
                    basalt::log::info("basalt serve", "KV pool: slot %d still waits at %lld positions for room (write in progress)",
                                      b, (long long) bs[(size_t) b].p);
                    std::printf("WAIT %d %lld\n", b, (long long) bs[(size_t) b].p);
                }
            std::fflush(stdout);
        }
        return true;
    }
    if (all_swapped_blocked) {
        const Clock::time_point now = Clock::now();
        if (swapped_room_since_.time_since_epoch().count() == 0) {
            swapped_room_since_ = now;
            basalt::log::info("basalt serve", "KV pool: every active slot is swapped; waiting up to %lld ms for a release before ending slot %d's request",
                              (long long) kSwappedRoomGrace.count(), newest_swapped);
        }
        if (now - swapped_room_since_ < kSwappedRoomGrace) {
            sched_note();
            return true;
        }
    } else {
        swapped_room_since_ = Clock::time_point{};
    }
    if (ready == 0 && newest >= 0) {
        basalt::log::warn("basalt serve", "KV pool: every active slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        // The last active slot left: the next batch must start its own grace, not inherit the expired one. While other
        // slots remain blocked in this batch the timer stays expired so they end newest-first without another wait.
        if (!batch_running()) swapped_room_since_ = Clock::time_point{};
        std::fflush(stdout);
        sched_note();
        return true;
    }
    const bool ok = landed || batch_round();   // the next pass backs the landed slots before their next window
    sched_note();
    return ok;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms> [fit=WxH]` per image, or one `ENC ERR
// <message>`. `fit` is the encoder's pixel canvas, independent of the embedding grid.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
SessionRuntime::EncOutcome SessionRuntime::enc_run_job(
    const std::string& cmd, const std::vector<basalt::model::ModelSession::ImageKvHold>& holds,
    basalt::model::ModelSession* sp, bool worker) {
    basalt::model::ModelSession& S = *sp;
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    const bool retain = cmd.rfind("ENCM ", 0) == 0;
    EncOutcome out;
    std::vector<std::string>& replies = out.replies;
    std::string& fail = out.fail;
    std::vector<basalt::model::ModelSession::ImageKvHold> holds_now = holds;
    const auto images_begin = [&] {
        if (!worker) {
            holds_now.assign(sessions_.size(), {});
            for (size_t b = 0; b < bs.size() && b < holds_now.size(); ++b) {
                const BSlot& sl = bs[b];
                if (!sl.swapped)
                    holds_now[b] = {std::max<int64_t>((int64_t) sl.ids.size(), sl.active ? sl.p : 0), sl.active};
            }
            // Slot 0 also serves the solo path. Keep both books' positions if they name the same model session.
            if (solo_out != nullptr || live_ok || solo_busy) {
                const auto& ids = solo_out != nullptr ? solo_out->live : live;
                holds_now[0].positions = std::max<int64_t>(holds_now[0].positions, (int64_t) ids.size());
                holds_now[0].active = holds_now[0].active || solo_busy;
            }
        }
        S.images_begin(holds_now);
    };
    struct ImagesDone {
        basalt::model::ModelSession& session;
        bool worker;
        bool active = true;
        ~ImagesDone() noexcept {
            if (!active) return;
            try { finish(); }
            catch (...) { basalt::log::error("basalt serve", "image encoder cleanup failed"); }
        }
        void finish() {
            active = false;
            if (!worker) session.set_encode_turn({});
            session.images_done();
        }
    } images_done{S, worker};
    images_begin();
    // Between two parts of an encode the running slots take their turn, as between two chunks of a prompt.
    bool windows_ok = true;
    auto part = Clock::now();
    const auto windows = [&] {
        if (worker) return true;
        const bool ran = read_window_ready();
        windows_ok = prompt_decode_windows(part, [&] { return read_window_ready(); }, [&] { return next_batch_window(); }) &&
                     drain_split_pipeline();
        if (ran) basalt::core::progress_at("encode");
        part = Clock::now();
        return windows_ok;
    };
    using EncodeTurns = basalt::model::ModelSession::EncodeTurns;
    const EncodeTurns turns = S.encode_turns();
    if (!worker && turns == EncodeTurns::InsideImage) S.set_encode_turn(windows);
    const auto before_picture = [&] {
        if (worker) return true;
        if (turns != EncodeTurns::BetweenImages || !read_window_ready()) {
            part = Clock::now();
            return true;
        }
        S.images_done();
        if (!windows()) return false;
        images_begin();
        return true;
    };
    // EYIELD: another request waits. The encode ends with the pictures or groups under way, and the server asks for the rest.
    bool asked = false, yielded = false;
    int groups_done = 0;
    const auto gives_way = [&] {
        if (worker) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        const auto it = std::find(in_lines.begin(), in_lines.end(), "EYIELD");
        if (it != in_lines.end()) {
            in_lines.erase(it);
            asked = true;
        }
        return asked;
    };
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    using RecordHeader = int32_t[5];
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, basalt::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const RecordHeader hdr = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (video) {
        std::string vpath, opath;
        basalt::vision::VideoOptions vo;
        const basalt::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        basalt::vision::Video v;
        const auto te = Clock::now();
        if (!S.reads_patches()) vo.fps = 0;   // a request that names no rate takes the model processor's
        if (!S.reads_patches() && !S.reads_video()) fail = "this model reads no video";
        else if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!S.reads_patches()) {   // the model's own processor
            std::FILE* fo = basalt::platform::open_file_utf8(opath, vo.from > 0 ? "r+b" : "wb");
            const int we = errno;
            if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
            uint64_t prefix_bytes = 0;
            if (fo && vo.from > 0 && (!basalt::platform::file_size(opath, prefix_bytes) || !prefix_bytes ||
                                      basalt::platform::fseek64(fo, 0, SEEK_END) != 0))
                fail = "cannot resume video rows in " + opath;
            int groups = 0;
            basalt::model::ImageGrid grid;
            std::vector<double> times;
            groups_done = vo.from;
            using VideoNext = basalt::model::ModelSession::VideoNext;
            const auto put = [&](const std::vector<float>& rows, int n) {
                // Every group uses the same canvas. Check the saved prefix before appending the first new group.
                if (n > 0 && vo.from > 0 && groups_done == vo.from &&
                    prefix_bytes != (uint64_t) vo.from * (sizeof(RecordHeader) + rows.size() * sizeof(float))) {
                    fail = "incomplete or stale video rows in " + opath;
                    return VideoNext::Stop;
                }
                if (n > 0 && !write_record(fo, rows, n, {0, 0})) fail = "short write to " + opath;
                if (!fail.empty()) return VideoNext::Stop;
                if (n > 0) {   // a call without rows only asks: it is no progress
                    basalt::core::progress_beat();
                    ++groups_done;
                }
                yielded = gives_way();
                return yielded ? VideoNext::Pause : VideoNext::Go;
            };
            if (fo && fail.empty()) {
                const basalt::model::Result er = S.encode_video(vpath, vo.fps, vo.max_frames, vo.from, put, groups, grid, times);
                if (er.ok()) {
                    yielded = false;
                    if (fail.empty() && (groups_done != groups || vo.from >= groups)) fail = "invalid video group count";
                } else if (!yielded && fail.empty()) fail = er.message.empty() ? "video encoding failed" : er.message;
            }
            if (fo && std::fclose(fo) != 0 && fail.empty()) fail = "short write to " + opath;
            if (fail.empty() && !yielded)
                replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) +
                                  " " + std::to_string(ms_since(te)) + " " + basalt::vision::times_text(times));
        } else if (!basalt::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            std::vector<uint8_t>().swap(v.frames);   // release decoded RGB frames before group encoding
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                std::FILE* fo = basalt::platform::open_file_utf8(opath, "wb");
                const int we = errno;                       // the code from the failed open, taken at the failing call
                if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
                for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                    basalt::core::progress_beat();
                    const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                    const basalt::model::Result er = S.encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message.empty() ? "video encoding failed" : er.message;
                    else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                }
                if (fo) std::fclose(fo);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(ms_since(te)) + " " +
                                      basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        constexpr const char* usage = "expected: ENC <image> <out> ...";
        for (;;) {
            in >> std::ws;
            if (in.eof()) break;
            if (!(in >> std::quoted(word)) || word.empty()) { fail = usage; break; }
            const int next = in.peek();
            if (next != std::char_traits<char>::eof() && !std::isspace(static_cast<unsigned char>(next))) {
                fail = usage;
                break;
            }
            words.push_back(word);
        }
        if (words.empty() || words.size() % 2 != 0) fail = usage;
        const auto read_image = [&](size_t i, std::vector<uint8_t>& bytes) {
            if (std::FILE* fi = basalt::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            return !bytes.empty();
        };
        const auto finish_image = [&](size_t i, basalt::model::ImageEncoding image, Clock::time_point start) {
            basalt::core::progress_beat();   // pictures encoded together come back one by one
            // A serial image uses its original start. A concurrent image already carries its own encode time.
            const auto elapsed = [&] { return ms_since(start) + std::max(0, image.encoder_ms); };
            if (basalt::core::diagnostics().decode_timing)
                basalt::log::info("basalt serve", "image %zu/%zu: grid %dx%d, %d rows, encoder %d ms",
                                  i / 2 + 1, words.size() / 2, image.grid.nx, image.grid.ny, image.n_rows, elapsed());
            std::FILE* fo = basalt::platform::open_file_utf8(words[i + 1], "wb");
            const int we = errno;                           // the code from the failed open, before write_record/fclose touch it
            const bool ok = fo && write_record(fo, image.rows, image.n_rows, image.grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); return; }
            std::string handle;
            if (retain) {
                Block block;
                block.n_rows = image.n_rows;
                block.grid = image.grid;
                const int64_t dims[3] = {image.n_rows, image.grid.nx, image.grid.ny};
                block.hash = fnv1a(dims, sizeof dims);
                block.hash = fnv1a(image.rows.data(), image.rows.size() * sizeof(float), block.hash);
                block.rows = std::make_shared<const std::vector<float>>(std::move(image.rows));
                handle = media_cache.put(std::move(block));
            }
            const std::string fit = image.grid.w > 0 && image.grid.h > 0
                ? " fit=" + std::to_string(image.grid.w) + "x" + std::to_string(image.grid.h) : "";
            replies.push_back("ENC OK " + std::to_string(image.n_rows) + " " + std::to_string(image.grid.nx) + " " +
                              std::to_string(image.grid.ny) + " " + std::to_string(elapsed()) + fit +
                              (handle.empty() ? "" : " media=" + handle));
        };
        for (size_t i = 0; i + 1 < words.size() && fail.empty() && !(yielded = i > 0 && gives_way()) && before_picture();) {
            basalt::core::progress_beat();
            std::vector<uint8_t> first_bytes;
            if (!read_image(i, first_bytes)) { fail = "cannot read the image " + words[i]; break; }
            if (i + 3 < words.size() && S.batches_images()) {
                // A picture is read ahead while the output before it does not exist yet, so its file cannot be that output.
                std::vector<std::vector<uint8_t>> files;
                files.push_back(std::move(first_bytes));
                std::error_code ec;
                for (size_t j = i + 2; j + 1 < words.size() && files.size() < kImagesAhead; j += 2) {
                    const std::string& out = words[j - 1];
                    if (std::filesystem::exists(std::filesystem::path{std::u8string(out.begin(), out.end())}, ec) || ec) break;
                    const std::string& in = words[j];
                    if (!std::filesystem::is_regular_file(std::filesystem::path{std::u8string(in.begin(), in.end())}, ec)) break;
                    std::vector<uint8_t> bytes;
                    if (!read_image(j, bytes)) break;   // reported when its turn comes, after the pictures before it
                    files.push_back(std::move(bytes));
                }
                if (files.size() > 1) {
                    auto start = Clock::now();
                    const basalt::model::Result er = S.encode_images(files, [&](size_t n, basalt::model::ImageEncoding&& image) {
                        // Concurrent batch members carry their own encoder time, including preparation.
                        if (image.encoder_ms >= 0) start = Clock::now();
                        finish_image(i + n * 2, std::move(image), start);
                        start = Clock::now();
                        yielded = gives_way();
                        return fail.empty() && !yielded;
                    });
                    if (yielded && fail.empty()) {   // asked with the last pictures, it has nothing left to give way with
                        yielded = replies.size() < words.size() / 2;
                        break;
                    }
                    if (!er.ok() && fail.empty()) fail = er.message.empty() ? "image encoding failed" : er.message;
                    i += files.size() * 2;
                    continue;
                }
                first_bytes = std::move(files.front());
            }
            const auto te = Clock::now();
            basalt::model::ImageEncoding first;
            // An output reused as the next input must be written before that input is read.
            if (i + 3 < words.size() && S.pairs_images() && independent_image_input(words[i + 1], words[i + 2])) {
                std::vector<uint8_t> second_bytes;
                if (!read_image(i + 2, second_bytes)) {
                    // No pair was offered. Preserve stock serial side effects for the valid first image before reporting
                    // the missing/empty second input.
                    const basalt::model::Result one = basalt::model::encode_image_serial(
                        S, {first_bytes.data(), first_bytes.size()}, first);
                    if (!one.ok()) fail = one.message.empty() ? "image encoding failed" : one.message;
                    else finish_image(i, std::move(first), te);
                    if (fail.empty()) fail = "cannot read the image " + words[i + 2];
                    break;
                }
                basalt::model::ImageEncoding second;
                basalt::model::Result er = basalt::model::try_encode_image_pair(
                    S, {first_bytes.data(), first_bytes.size()}, {second_bytes.data(), second_bytes.size()}, first, second);
                if (er.status == basalt::model::Status::NotImplemented) {
                    auto serial_start = Clock::now();
                    er = basalt::model::encode_image_pair_serial(
                        S, {first_bytes.data(), first_bytes.size()}, {second_bytes.data(), second_bytes.size()},
                        [&](int n, basalt::model::ImageEncoding image) {
                            finish_image(i + (size_t) n * 2, std::move(image), serial_start);
                            serial_start = Clock::now();
                            return fail.empty();
                        });
                } else if (er.ok()) {
                    if (basalt::core::diagnostics().decode_timing)
                        basalt::log::info("basalt serve", "parallel images %zu and %zu: %d ms", i / 2 + 1, i / 2 + 2, ms_since(te));
                    finish_image(i, std::move(first), Clock::now());
                    if (fail.empty()) finish_image(i + 2, std::move(second), Clock::now());
                }
                if (!er.ok() && fail.empty()) fail = er.message.empty() ? "image encoding failed" : er.message;
                i += 4;
            } else {
                const basalt::model::Result er = basalt::model::encode_image_serial(
                    S, {first_bytes.data(), first_bytes.size()}, first);
                if (!er.ok()) { fail = er.message.empty() ? "image encoding failed" : er.message; break; }
                finish_image(i, std::move(first), te);
                i += 2;
            }
        }
    }
    images_done.finish();
    if (!windows_ok) { out.ok = false; return out; }
    // the engine log keeps the refusal beside the cache and KV lines that explain it
    if (!fail.empty()) basalt::log::info("basalt serve", "the %s could not be read: %s", video ? "video" : "image", fail.c_str());
    if (yielded) {
        const size_t n = video ? (size_t) groups_done : replies.size();
        replies.push_back("ENC YIELDED " + std::to_string(n));
    }
    return out;
}


void SessionRuntime::enc_drain_worker() {
    std::unique_lock<std::mutex> lk(enc_mu_);
    enc_cv_.wait(lk, [&] { return !enc_thread_.joinable() || (enc_queue_.empty() && !enc_busy_); });
}

void SessionRuntime::enc_worker_loop() {
    for (;;) {
        EncJob job;
        {
            std::unique_lock<std::mutex> lk(enc_mu_);
            enc_cv_.wait(lk, [&] { return enc_stop_ || !enc_queue_.empty(); });
            if (enc_stop_ && enc_queue_.empty()) return;
            job = std::move(enc_queue_.front());
            enc_queue_.pop_front();
            enc_busy_ = true;
        }
        EncOutcome out;
        try {
            std::lock_guard<std::mutex> run(enc_run_mu_);
            out = enc_run_job(job.cmd, job.holds, sessions_[0].get(), true);
        } catch (const std::exception& e) {
            out.fail = e.what();
        } catch (...) {
            out.fail = "image encoding failed";
        }
        {
            std::lock_guard<std::mutex> lk(enc_mu_);
            enc_busy_ = false;
            for (std::string& r : out.replies) enc_out_.push_back(std::move(r));
            if (!out.ok && out.fail.empty()) out.fail = "image encoding failed";
            if (!out.fail.empty()) enc_out_.push_back("ENC ERR " + out.fail);
        }
        enc_cv_.notify_all();
    }
}


bool SessionRuntime::enc_working() {
    std::lock_guard<std::mutex> lk(enc_mu_);
    return enc_busy_ || !enc_queue_.empty() || !enc_out_.empty();
}

void SessionRuntime::enc_poll() {
    std::deque<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(enc_mu_);
        if (enc_out_.empty()) return;
        lines.swap(enc_out_);
    }
    for (const std::string& l : lines) std::printf("%s\n", l.c_str());
    std::fflush(stdout);
}

void SessionRuntime::stop_enc_worker() {
    {
        std::lock_guard<std::mutex> lk(enc_mu_);
        enc_stop_ = true;
        enc_queue_.clear();
    }
    enc_cv_.notify_all();
    if (enc_thread_.joinable()) enc_thread_.join();
}

bool SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    const bool retain = cmd.rfind("ENCM ", 0) == 0;
    std::vector<basalt::model::ModelSession::ImageKvHold> holds(sessions_.size());
    for (size_t b = 0; b < bs.size() && b < holds.size(); ++b) {
        const BSlot& sl = bs[b];
        if (!sl.swapped)
            holds[b] = {std::max<int64_t>((int64_t) sl.ids.size(), sl.active ? sl.p : 0), sl.active};
    }
    // Slot 0 also serves the solo path. Keep both books' positions if they name the same model session.
    if (solo_out != nullptr || live_ok || solo_busy) {
        const auto& ids = solo_out != nullptr ? solo_out->live : live;
        holds[0].positions = std::max<int64_t>(holds[0].positions, (int64_t) ids.size());
        holds[0].active = holds[0].active || solo_busy;
    }
    // An offloaded encoder owns its card and buffers: while decode windows run, ENC goes to the encoder worker instead
    // of holding the serving thread. Video and retained rows (media_cache) stay synchronous.
    if (!video && !retain && o.batch > 0 && batch_on() && sessions_[0]->encode_on_worker()) {
        const size_t cap = std::max<size_t>(4, (size_t) o.batch * 2);
        size_t pending = 0;
        bool full = false;
        {
            std::lock_guard<std::mutex> lk(enc_mu_);
            if (!enc_thread_.joinable()) enc_thread_ = std::thread([this] { enc_worker_loop(); });
            pending = enc_queue_.size() + (enc_busy_ ? 1u : 0u);
            if (pending >= cap) full = true;
            else enc_queue_.push_back({cmd, std::move(holds)});
        }
        if (full) {
            basalt::log::info("basalt serve", "image encoder queue full: %zu jobs in flight (cap %zu)", pending, cap);
            std::printf("ENC ERR image encoder queue full (%zu pending); retry\n", pending);
            std::fflush(stdout);
            return true;
        }
        enc_cv_.notify_one();
        return true;
    }
    // Earlier worker jobs finish and answer first, so replies stay in command order on the pipe.
    enc_drain_worker();
    enc_poll();
    EncOutcome out;
    {
        std::lock_guard<std::mutex> run(enc_run_mu_);
        out = enc_run_job(cmd, holds, &session(), false);
    }
    if (!out.ok) return false;
    if (!out.fail.empty()) std::printf("ENC ERR %s\n", out.fail.c_str());
    else for (const std::string& r : out.replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
    return true;
}

}  // namespace basalt::program::serve
