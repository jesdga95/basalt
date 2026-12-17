// Real checkpoint transfers and conversation matching with synthetic GDP and positional state.
// No weights needed. A turn crosses both the DSA boundary and a disk block.
#include "models/nemochonk/checkpoint.hpp"
#include "program/serve/prompt_parts.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace {
using namespace basalt;
using namespace basalt::models::nemochonk;
constexpr int turn = 4099, kLive = turn + 7, capacity = kLive + 32;
constexpr size_t budget = size_t(256) << 20;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void check(model::Result r) {
    if (!r.ok()) throw std::runtime_error(r.message);
}
void check_cuda(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

class Fixture final : public CheckpointSession {
public:
    Fixture(bool fp8, bool mtp) : CheckpointSession(capacity,fp8) {
        check_cuda(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
        check_cuda(cudaMalloc(&states_, sizeof(Recurrent)));
        if (mtp) check_cuda(cudaMalloc(&mtp_hidden_,width*sizeof(float)));
        check_cuda(cudaMalloc(&kv_, cells_bytes(capacity)));
    }
    ~Fixture() override {
        if (mtp_hidden_) cudaFree(mtp_hidden_);
        cudaFree(kv_);
        cudaFree(states_);
        cudaStreamDestroy(st_);
    }
    model::Result prefill_chunk(const model::PrefillRequest&) override { return {model::Status::NotImplemented, ""}; }
    model::Result decode_window(const model::DecodeRequest&) override { return {model::Status::NotImplemented, ""}; }

    void set_position(int pos, int tag) {
        check_cuda(cudaMemsetAsync(states_, tag, sizeof(Recurrent), st_));
        if (mtp_hidden_) check_cuda(cudaMemsetAsync(mtp_hidden_,tag,width*sizeof(float),st_));
        next_ = pos;
        has_logits_ = true;
    }
    void fill_cache(bool clear) {
        auto* current = kv_;
        for (int l = 0; l < cache_layers(); ++l) {
            std::vector<uint16_t> data(size_t(capacity)*cache_words(l));
            if (!clear)
                for (size_t i = 0; i < data.size(); ++i) data[i] = uint16_t(101 * i + 257 * l);
            check_cuda(cudaMemcpyAsync(current, data.data(), data.size() * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, st_));
            check_cuda(cudaStreamSynchronize(st_));
            current += data.size();
        }
    }
    void verify(int pos, int tag) {
        require(next_ == pos && !has_logits_, "wrong restored position or stale logits");
        std::vector<uint8_t> state(sizeof(Recurrent));
        check_cuda(cudaMemcpyAsync(state.data(), states_, state.size(), cudaMemcpyDeviceToHost, st_));
        check_cuda(cudaStreamSynchronize(st_));
        require(std::all_of(state.begin(), state.end(), [tag](uint8_t b) { return b == tag; }), "bad GDP or conv");
        if (mtp_hidden_) {
            std::vector<uint8_t> hidden(width*sizeof(float));
            check_cuda(cudaMemcpy(hidden.data(),mtp_hidden_,hidden.size(),cudaMemcpyDeviceToHost));
            require(std::all_of(hidden.begin(),hidden.end(),[tag](uint8_t b) { return b == tag; }),"bad MTP hidden");
        }
        auto* current = kv_;
        for (int l = 0; l < cache_layers(); ++l) {
            std::vector<uint16_t> data(size_t(pos-int(l==kv_layers))*cache_words(l));
            check_cuda(cudaMemcpyAsync(data.data(), current, data.size() * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, st_));
            check_cuda(cudaStreamSynchronize(st_));
            current += size_t(capacity)*cache_words(l);
            for (size_t i = 0; i < data.size(); ++i)
                require(data[i] == uint16_t(101 * i + 257 * l), "bad key, value, or index key");
        }
    }
};

void run(bool fp8, bool mtp) {
    Fixture session(fp8,mtp);
    core::SavedConversation image;
    std::vector<int64_t> prompt(turn + 1, 1500);
    prompt[0] = 1;
    prompt[2048] = 3;
    prompt.back() = 4;
    require(program::serve::turn_boundary(prompt, prompt.size(), 0, 3, -1, true) == turn, "turn boundary");
    require(program::serve::root_boundary(prompt, turn, 3, -1, 2048) == 2048, "system root");
    require(session.cells_bytes(kLive) == size_t(kLive) * ((fp8 ? 5280 : 10240)+(mtp ? 1280 : 0)), "KV estimate");
    std::vector<int32_t> ids;
    for (auto id : prompt) ids.push_back(static_cast<int32_t>(id));
    image.live.ids = ids;
    image.live.ids.resize(kLive, 1501);
    image.checkpoints.resize(1);
    auto& saved = image.checkpoints.front();
    saved.ids.assign(ids.begin(), ids.end() - 1);
    session.fill_cache(false);
    session.set_position(turn, 37);
    core::RunningState rs;
    require(!session.running_state(turn - 1, true, rs).ok(), "past running state cannot be saved");
    require(!session.running_state(capacity + 1, false, rs).ok(), "invalid capacity accepted");
    check(session.running_state(turn, true, rs));
    require(rs.bytes() == session.running_bytes(), "running size");

    // Same snapshot path as Runtime::capture_check. Mutate the state immediately after queuing the save.
    core::CheckpointDeferral transfer;
    std::string err;
    if (!transfer.reserve(rs.bytes(), err)) throw std::runtime_error(err);
    require(core::CheckpointBytes::allocator_type::reserve(rs.bytes(), 1, &core::kCheckpointPin), "pinned block");
    auto& bytes = saved.state_a;
    bytes.resize(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    if (!transfer.save({{bytes.data() + rs.head.size(), rs.regions}}, static_cast<cudaStream_t>(rs.stream),
                       bytes.data(), err)) throw std::runtime_error(err);
    session.set_position(kLive, 89);
    if (!transfer.finish(err)) throw std::runtime_error(err);
    check(session.running_state(kLive, true, rs));
    auto& tail = image.live.state_a;
    tail.resize(rs.bytes());
    std::memcpy(tail.data(), rs.head.data(), rs.head.size());
    if (!core::running_copy_out(rs, tail.data(), err)) throw std::runtime_error(err);
    check(session.save_cells(image.kv, kLive));
    size_t total = 0;
    for (const auto& layer : image.kv) total += layer.k.size();
    require(image.kv.size() == size_t(kv_layers+int(mtp)) && total == session.cells_bytes(kLive), "saved cell count");
    if (mtp) {
        require(image.kv.back().k.visit(size_t(kLive-1)*1280,1280,[](const uint8_t* src, size_t n, size_t) {
            return std::all_of(src,src+n,[](uint8_t x) { return x==0; });
        }),"unverified MTP position persisted");
    }
    auto restore = [&](const core::ConversationCheckpoint& cp) {
        const auto pos = static_cast<int64_t>(cp.ids.size());
        check(session.running_state(pos, false, rs));
        require(rs.bytes() == cp.state_a.size(), "saved state size");
        if (!transfer.restore({{cp.state_a.data() + rs.head.size(), rs.regions}},
                              static_cast<cudaStream_t>(rs.stream), err)) throw std::runtime_error(err);
        check(session.running_restored(pos, cp.state_a.data()));
    };
    restore(saved);    // the in-place rewind leaves the prefix K/V intact
    session.verify(turn, 37);

    core::ConversationCache cache(budget, 1);
    require(cache.put(std::move(image)), "park in RAM");
    auto hit = cache.best(prompt, {}, true);
    require(hit.tokens == turn && !hit.live, "repeat must hit the n-1 turn checkpoint");
    std::vector<int64_t> changed = prompt;
    changed[42]++;
    require(cache.best(changed, {}, true).tokens == 0, "mismatched prompt hit");
    image = cache.take(hit.index);
    auto longer = image.live.ids;
    longer.push_back(2);
    cache.put_slot(std::move(image), 1);
    auto slot = cache.best(longer, {}, true);
    require(cache.slot_size() == 1 && slot.live && slot.tokens == kLive, "full parked slot prefix");
    image = cache.take(slot.index);
    require(image.from_slot && !cache.slot_size(), "wrong parked slot");
    session.fill_cache(true);
    session.set_position(2, 0);
    auto& kv = image.kv;
    kv.back().format++;
    require(!session.restore_cells(kv, kLive).ok(), "foreign layer format accepted");
    kv.back().format--;
    require(!session.restore_cells(kv, kLive + 1).ok(), "wrong layer length accepted");
    check(session.restore_cells(kv, kLive));
    require(!session.running_state(kLive, true, rs).ok(), "half-restored checkpoint usable");
    restore(image.live);
    session.verify(kLive, 89);
    restore(image.checkpoints.front());
    session.verify(turn, 37);

    // Persist the longer branch and ask the disk store for the shorter checkpoint.
    const auto path = std::filesystem::temp_directory_path() /
                      ("basalt-nano-" + std::to_string(platform::process_id()) + "-" +
                       std::to_string(core::conversation_monotonic_ns()));
    require(std::filesystem::create_directory(path), "cannot create scratch directory");
    const auto unique = path.u8string();
    const std::string dir(unique.begin(), unique.end());
    {
        core::ConversationStore store;
        if (!store.open(dir, 42, budget, err)) throw std::runtime_error(err);
        require(store.put(std::move(image), budget), "queue disk write");
        store.flush();
        require(store.stats().written == 1, "disk write failed");
    }
    {
        core::ConversationStore store;
        if (!store.open(dir, 42, budget, err)) throw std::runtime_error(err);
        auto match = store.best(ids.data(), ids.size(), {}, true);
        require(match.tokens == turn, "disk prefix missing");
        core::SavedConversation cut;
        if (!store.load(match, cut, err)) throw std::runtime_error(err);
        session.set_position(1, 0);
        session.fill_cache(true);
        check(session.restore_cells(cut.kv, turn));
        restore(cut.live);
        session.verify(turn, 37);
        cut.live.state_a.front() ^= 1;
        require(!session.running_restored(turn, cut.live.state_a.data()).ok(), "corrupt header accepted");
        cut.kv.back().k.pop_back();
        require(!session.restore_cells(cut.kv, turn).ok(), "truncated KV accepted");
        store.clear();
    }
    std::filesystem::remove(path);
    std::printf("checkpoint: RAM and disk prefix %d/%zu, GDP %zu bytes, KV %zu bytes per token, exact\n",
                turn, prompt.size(), sizeof(Recurrent), session.cells_bytes(1));
}
}  // namespace

int main() try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    run(false,false);
    run(true,true);
    run(false,true);
    run(true,false);
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n", e.what());
    return 1;
}
