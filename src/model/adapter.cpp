// src/model/adapter.cpp - what a model answers when it does not override a call of the interface (adapter.hpp).
#include "basalt/model/adapter.hpp"

namespace basalt::model {

int ModelSession::round_rows(int slots) const {
    (void) slots;
    return batch_rows();
}

bool ModelSession::full_draft_windows(int slots) const {
    (void) slots;
    return false;
}

std::pair<int, int> ModelSession::routed_experts() const { return {0, 0}; }

Result ModelSession::decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
    for (int i = 0; i < n; ++i)
        if (Result r = sessions[i]->decode_window(reqs[i]); !r.ok()) return r;
    return {};
}

Result ModelSession::decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
    (void) sessions; (void) reqs; (void) n;
    return {Status::NotImplemented, "split pipeline not supported"};
}

Result ModelSession::decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n) {
    (void) sessions; (void) reqs; (void) n;
    return {Status::NotImplemented, "split pipeline not supported"};
}

Result ModelSession::round_begin(int running) {
    (void) running;
    return {};
}

Result ModelSession::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    (void) sessions; (void) kept; (void) n;
    return {};
}

Result ModelSession::prepare() { return {}; }

Result ModelSession::set_logit_bias(const float* bias) { (void) bias; return {Status::NotImplemented, "this model takes no logit bias"}; }

Result ModelSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) { (void) row; (void) allow_mask; (void) bias; (void) token; return {Status::NotImplemented, "this model cannot draw again"}; }

core::DecodeHostTiming::AdaptStats ModelSession::decode_adapt_stats() const { return {}; }

Result ModelSession::draft_begin(int32_t anchor, int64_t pos, int n) { (void) anchor; (void) pos; (void) n; return {Status::NotImplemented, "this model has no drafter"}; }

Result ModelSession::draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    for (int i = 0; i < count; ++i)
        if (Result r = peers[i]->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
    return {};
}

Result ModelSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) { (void) ids; (void) conf; (void) max_n; (void) n; (void) need; return {Status::NotImplemented, "this model has no drafter"}; }

Result ModelSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) { (void) row0; (void) n; (void) picks; (void) top; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }

Result ModelSession::copy_logits(int row, float* out) { (void) row; (void) out; return {Status::NotImplemented, "this model keeps no logits"}; }

Result ModelSession::set_low_memory(bool low, int64_t& expert_slots) { (void) low; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }

Result ModelSession::set_vram_reserve(int64_t mib, int64_t& expert_slots) { (void) mib; (void) expert_slots; return {Status::NotImplemented, "this model cannot give VRAM back"}; }

Result ModelSession::running_state(int64_t pos, bool save, core::RunningState& s) { (void) pos; (void) save; (void) s; return {Status::NotImplemented, "this model keeps no checkpoint"}; }

Result ModelSession::running_restored(int64_t pos, const uint8_t* head) { (void) pos; (void) head; return {}; }

Result ModelSession::running_restore_begin(int64_t) { return {}; }

size_t ModelSession::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse*) const {
    return cells_bytes(positions);
}

Result ModelSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }

size_t ModelSession::park_cells_bytes(int64_t positions, size_t& full_segments) const {
    full_segments = 0;
    return cells_bytes(positions);
}

std::vector<size_t> ModelSession::park_prefault_sizes(int64_t) const { return {}; }

Result ModelSession::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions, core::ConversationSegmentPool*) {
    return save_cells(kv, positions);
}

Result ModelSession::save_branch_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool, int64_t, bool) {
    return save_park_cells(kv, positions, pool);
}

std::shared_ptr<core::ConversationPrefix> ModelSession::park_prefix(int64_t, int64_t, size_t& unused) const {
    unused = 0;
    return {};
}

Result ModelSession::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationKvReuse&, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    return save_cells(kv, positions);
}

Result ModelSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }

Result ModelSession::copy_cells_from(ModelSession& from, int64_t positions) { (void) from; (void) positions; return {Status::NotImplemented, "this model copies no cells"}; }

Result ModelSession::copy_idle_end(ModelSession&, int64_t) { return {Status::NotImplemented, "this model copies only checkpoints"}; }

Result ModelSession::cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) { (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }

Result ModelSession::restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv, int64_t positions) { (void) shapes; (void) kv; (void) positions; return {Status::NotImplemented, "this model keeps no cells"}; }

Result ModelSession::set_history(const int32_t* tokens, int64_t n) { (void) tokens; (void) n; return {}; }

ModelSession::ExpertCounts ModelSession::expert_counts() const { return {}; }

std::vector<ModelSession::CardExperts> ModelSession::experts_by_card() const { return {}; }

std::vector<ModelSession::CardKv> ModelSession::kv_by_card() const { return {}; }

std::vector<ModelSession::CardKv> ModelSession::kv_unmapped_by_card() const { return {}; }

bool ModelSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    (void) total; (void) homes; (void) routed;
    return false;
}

bool ModelSession::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    (void) total; (void) homes; (void) routed;
    return false;
}

std::string ModelSession::info_words() const { return {}; }

Result ModelSession::kv_back(int64_t positions) { (void) positions; return {}; }

std::string ModelSession::kv_pool_line() const { return {}; }

int ModelSession::kv_fits_after(int64_t positions, const ModelSession& freed) {
    (void) positions;
    (void) freed;
    return -1;
}

uint64_t ModelSession::prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                             const ModelSession* const* idle, int n_idle) {
    (void) positions;
    (void) prompt_tokens;
    (void) idle;
    (void) n_idle;
    return 0;
}

std::string ModelSession::take_vram_line() { return {}; }

Result ModelSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) {
    (void) data; (void) bytes; (void) rows; (void) n_rows; (void) grid;
    return {Status::NotImplemented, "this model takes no images"};
}

Result ModelSession::encode_image_pair(const uint8_t* first_data, size_t first_bytes, const uint8_t* second_data,
                                       size_t second_bytes, ImageEncoding& first, ImageEncoding& second) {
    (void) first_data; (void) first_bytes; (void) second_data; (void) second_bytes; (void) first; (void) second;
    return {Status::NotImplemented, "this model has no paired image encoder"};
}

Result ModelSession::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    (void) patches; (void) w; (void) h; (void) rows;
    return {Status::NotImplemented, "this model reads no video"};
}

Result ModelSession::encode_video(const std::string& path, double fps, int max_frames, int from,
                                  const std::function<VideoNext(const std::vector<float>& rows, int n)>& group, int& groups,
                                  ImageGrid& grid, std::vector<double>& times) {
    (void) path; (void) fps; (void) max_frames; (void) from; (void) group; (void) groups; (void) grid; (void) times;
    return {Status::NotImplemented, "this model reads no video"};
}

Result ModelSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid,
                                        const PrefillCallbacks&) {
    (void) rows; (void) n_rows; (void) pos; (void) grid;
    return {Status::NotImplemented, "this model takes no images"};
}

Result ModelSession::prefill_image_group(const PrefillImageSpan*, int, const PrefillCallbacks&) {
    return {Status::NotImplemented, "this model does not group picture prefills"};
}

Result ModelSession::prefill_image_text_pair(const PrefillImageSpan*, const PrefillTextSpan&, const PrefillCallbacks&) {
    return {Status::NotImplemented, "this model does not group text between pictures"};
}

std::string LoadedModel::gpu_report(int card) const { return peer() ? peer()->peer_report((size_t) card) : std::string(); }

std::unique_ptr<LoadedModel> ModelAdapter::make_model() const { return nullptr; }

std::vector<std::string> ModelAdapter::shipped_profiles(const std::string& /*key*/) const { return {}; }

std::string ModelAdapter::profile_key_override(const core::Json& /*meta*/, const std::string& base_key) const { return base_key; }

std::vector<SideTableSpec> ModelAdapter::side_tables(const ModelDesc&) const { return {}; }

std::optional<int> ModelAdapter::run(program::CommonOptions& o, std::vector<program::GpuCard>& cards) const {
    (void) o; (void) cards;
    return std::nullopt;
}

KvFormats ModelAdapter::kv_formats() const { return {}; }

bool ModelAdapter::pooled_slots(const program::CommonOptions& o) const {
    (void) o;
    return false;
}

bool ModelAdapter::reads_beside(const program::CommonOptions& o) const {
    (void) o;
    return true;
}

std::vector<ModelAdapter::PreTokenizer> ModelAdapter::pretokenizers() const { return {pretokenizer()}; }

program::grammar::ToolForm ModelAdapter::tool_form(const core::ModelFile& /*file*/) const { return tool_form(); }

program::grammar::ReplyForm ModelAdapter::reply_form() const { return {}; }

program::grammar::ReplyForm ModelAdapter::reply_form(const core::ModelFile& /*file*/) const { return reply_form(); }

bool ModelAdapter::apply_flag(const FlagRow& row, const FlagValue& value, FlagArgs& args, program::CommonOptions& o, int& code) const {
    (void) row; (void) value; (void) args; (void) o; (void) code;
    return false;
}

std::optional<int> ModelAdapter::finish_flags(program::CommonOptions& o) const { (void) o; return std::nullopt; }

}  // namespace basalt::model
