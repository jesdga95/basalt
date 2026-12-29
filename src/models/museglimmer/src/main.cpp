// Muse-Glimmer 1.5 TP2 engine process (sFNX line protocol subset used by Basalt's server).
#include "model.hpp"

#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "pack.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <deque>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace gl;

namespace {
std::mutex g_q_mu;
std::condition_variable g_q_cv;
std::deque<std::string> g_q;
bool g_eof = false;
std::atomic<bool> g_stop{false}, g_quit{false};

void reader() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "STOP") { g_stop.store(true); continue; }
        if (line == "QUIT") { g_quit.store(true); g_q_cv.notify_all(); return; }
        {
            std::lock_guard<std::mutex> lk(g_q_mu);
            g_q.push_back(line);
        }
        g_q_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lk(g_q_mu);
        g_eof = true;
    }
    g_q_cv.notify_all();
}

std::vector<uint32_t> parse_ids(const std::string& s) {
    std::vector<uint32_t> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) v.push_back((uint32_t) std::stoul(s.substr(i, j - i)));
        i = j + 1;
    }
    return v;
}

struct EmbRec { int n = 0, nx = 0, ny = 0; size_t off = 0; };

uint64_t hash_words(const void* data, size_t bytes, uint64_t h) {
    const unsigned char* p = (const unsigned char*) data;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h ^= v;
        h *= 1099511628211ull;
    }
    for (; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

void read_embeddings(const std::string& path, int embd, std::vector<float>& rows, std::vector<EmbRec>& recs) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("GENI: cannot open " + path);
    rows.clear();
    recs.clear();
    for (;;) {
        int32_t h[5];
        const size_t got = std::fread(h, 4, 5, f);
        if (got == 0) break;
        if (got != 5 || h[0] != 0x31455653 || h[1] < 1 || h[2] < 1 || h[3] < 1 || (int64_t) h[2] * h[3] != h[1] ||
            h[4] != embd) {
            std::fclose(f);
            throw std::runtime_error("GENI: bad embeddings file (expected SVE1 records of width " + std::to_string(embd) + ")");
        }
        const size_t off = rows.size() / (size_t) embd;
        rows.resize(rows.size() + (size_t) h[1] * (size_t) embd);
        if (std::fread(rows.data() + off * (size_t) embd, 4, (size_t) h[1] * (size_t) embd, f) !=
            (size_t) h[1] * (size_t) embd) {
            std::fclose(f);
            throw std::runtime_error("GENI: short embeddings file");
        }
        recs.push_back({h[1], h[2], h[3], off});
    }
    std::fclose(f);
}

void append_json_contents(std::string& out, const std::string& s) {
    static const char hex[] = "0123456789abcdef";
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += hex[c >> 4];
                    out += hex[c & 15];
                } else {
                    out += (char) c;
                }
        }
    }
}

bool build_grammar_vocab(const gl::Engine& m, basalt::program::grammar::PackVocab& out, std::string& err) {
    basalt::program::grammar::ToolForm form;
    form.call_open = "<atem:function_calls>\n";
    form.call_close = "</atem:function_calls>";
    form.fn_open = "<atem:invoke name=\"";
    form.fn_mid = "\">\n";
    form.fn_close = "</atem:invoke>\n";
    form.param_open = "<atem:parameter name=\"";
    form.param_mid_text = form.param_mid_value = "\">";
    form.param_close = "</atem:parameter>\n";
    form.text_end = "</atem:parameter>";
    form.trigger = "<atem:function_calls>";
    basalt::program::grammar::set_tool_form(form);
    basalt::program::grammar::ReplyForm rf;
    rf.answer_open = " to=user<|message|>";
    basalt::program::grammar::set_reply_form(rf);

    const auto& tokens = m.tokens();
    const auto& types = m.token_types();
    if (types.size() < tokens.size()) {
        err = "tokenizer.ggml.token_type has " + std::to_string(types.size()) + " entries for " +
              std::to_string(tokens.size()) + " tokens";
        return false;
    }
    std::string vocab = "{";
    std::string type_json = "[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i) {
            vocab += ',';
            type_json += ',';
        }
        vocab += '"';
        append_json_contents(vocab, tokens[i]);
        vocab += "\":";
        vocab += std::to_string(i);
        type_json += std::to_string(types[i]);
    }
    vocab += '}';
    type_json += ']';
    std::vector<int32_t> ends = {(int32_t) m.eot_token(), (int32_t) m.eos_token()};
    return basalt::program::grammar::vocab_from_pack(vocab, type_json, tokens.size(), ends, out, err);
}
}  // namespace

int main(int argc, char** argv) {
    // Diagnostic: decode selected (row, column) values of a pack's NVFP4 tensor and print them, for checking the
    // planes layout against an independent reference.
    if (argc >= 3 && std::string(argv[1]) == "--check-dequant") {
        try {
            gl::Pack p(argv[2]);
            const gl::Tensor& t = p.t(argv[3]);
            if (t.type != T_NVFP4) throw std::runtime_error(std::string(argv[3]) + " is not NVFP4");
            std::string scale_name(argv[3]);
            const std::string wext = ".weight";
            if (scale_name.size() < wext.size() || scale_name.compare(scale_name.size() - wext.size(), wext.size(), wext) != 0)
                throw std::runtime_error("tensor name does not end in .weight");
            scale_name = scale_name.substr(0, scale_name.size() - wext.size()) + ".scale";
            const gl::Tensor& st = p.t(scale_name);
            float S;
            std::memcpy(&S, st.data, 4);
            gl::NVF4 w;
            gl::nvf4_load(t.data, (int) t.ne[1], (int) t.ne[0], 0, 0, (int) t.ne[1], (int) t.ne[0], S, w, 0);
            std::vector<int> rows;
            for (int i = 4; i < argc; ++i) {
                const std::string a = argv[i];
                const size_t comma = a.find(',');
                if (comma == std::string::npos) throw std::runtime_error("expected row,col: " + a);
                rows.push_back(std::stoi(a.substr(0, comma)));
            }
            int* d_rows = nullptr;
            cudaMalloc((void**) &d_rows, rows.size() * sizeof(int));
            cudaMemcpy(d_rows, rows.data(), rows.size() * sizeof(int), cudaMemcpyHostToDevice);
            float* d_out = nullptr;
            cudaMalloc((void**) &d_out, rows.size() * t.ne[0] * sizeof(float));
            gl::nvf4_rows(w, (int) t.ne[0], d_rows, (int) rows.size(), d_out, 0);
            std::vector<float> host(rows.size() * t.ne[0]);
            cudaMemcpy(host.data(), d_out, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_rows);
            cudaFree(d_out);
            for (size_t i = 4; i < (size_t) argc; ++i) {
                const std::string a = argv[i];
                const size_t comma = a.find(',');
                const int r = rows[i - 4], c = std::stoi(a.substr(comma + 1));
                printf("%s %.9g\n", a.c_str(), host[(size_t) (i - 4) * t.ne[0] + c]);
            }
            return 0;
        } catch (const std::exception& e) {
            fprintf(stderr, "check-dequant: %s\n", e.what());
            return 1;
        }
    }
    // Diagnostic: decode a grid of positions of every NVFP4 tensor in a pack and print them, for checking the
    // planes layout against an independent reference across all weights.
    if (argc >= 3 && std::string(argv[1]) == "--check-all") {
        try {
            gl::Pack p(argv[2]);
            for (const auto& [name, t] : p.all()) {
                if (t.type != T_NVFP4) continue;
                std::string scale_name(name);
                const std::string wext = ".weight";
                if (scale_name.size() < wext.size() ||
                    scale_name.compare(scale_name.size() - wext.size(), wext.size(), wext) != 0) continue;
                scale_name = scale_name.substr(0, scale_name.size() - wext.size()) + ".scale";
                const gl::Tensor* st = p.find(scale_name);
                float S = 0.f;
                if (st && st->type == T_F32 && st->nbytes >= 4) std::memcpy(&S, st->data, 4);
                const int rows = (int) t.ne[1], K = (int) t.ne[0];
                gl::NVF4 w;
                gl::nvf4_load(t.data, rows, K, 0, 0, rows, K, S, w, 0);
                std::vector<int> probes;
                for (int r : {0, 1, rows / 2, rows - 2, rows - 1})
                    for (int c : {0, 1, K / 2, K - 2, K - 1}) probes.push_back(r);
                // decode the probed rows once each, then pick the columns on the host
                std::vector<int> uniq = probes;
                std::sort(uniq.begin(), uniq.end());
                uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
                std::vector<float> host((size_t) uniq.size() * K);
                int* d_rows = nullptr;
                float* d_out = nullptr;
                cudaMalloc((void**)&d_rows, uniq.size() * sizeof(int));
                cudaMemcpy(d_rows, uniq.data(), uniq.size() * sizeof(int), cudaMemcpyHostToDevice);
                cudaMalloc((void**)&d_out, host.size() * sizeof(float));
                gl::nvf4_rows(w, K, d_rows, (int) uniq.size(), d_out, 0);
                cudaMemcpy(host.data(), d_out, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaFree(d_rows);
                cudaFree(d_out);
                // print the five columns for each probed row
                for (size_t ri = 0; ri < uniq.size(); ++ri) {
                    const int r = uniq[ri];
                    for (int c : {0, 1, K / 2, K - 2, K - 1})
                        printf("%s %d,%d %.9g\n", name.c_str(), r, c, host[ri * K + c]);
                }
            }
            return 0;
        } catch (const std::exception& e) {
            fprintf(stderr, "check-all: %s\n", e.what());
            return 1;
        }
    }
    std::string native, draft_model, draft = "none";
    gl::CacheOptions cache_opts;
    int max_ctx = 8192, spec = -1, batch = 1;
    int lookup = -1, lookup_ngram = -1, lookup_drafts = -1;
    float draft_min_joint_p = -1.0f;
    bool serve = false, grammar = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--serve") serve = true;
            else if (a == "--native") native = val();
            else if (a == "--draft") draft = val();
            else if (a == "--draft-model") draft_model = val();
            else if (a == "--draft-vocab") val();
            else if (a == "--mtp") val();
            else if (a == "--max-context") max_ctx = std::stoi(val());
            else if (a == "--spec") spec = std::stoi(val());
            else if (a == "--lookup") lookup = std::stoi(val());
            else if (a == "--lookup-ngram") lookup_ngram = std::stoi(val());
            else if (a == "--lookup-draft-tokens") lookup_drafts = std::stoi(val());
            else if (a == "--draft-min-joint-p") draft_min_joint_p = std::stof(val());
            else if (a == "--conversation-cache-mib")
                cache_opts.ram_bytes = (size_t) std::stoull(val()) << 20;
            else if (a == "--conversation-cache-slots") cache_opts.slots = (size_t) std::stoull(val());
            else if (a == "--conversation-cache-disk-mib")
                cache_opts.disk_bytes = (size_t) std::stoull(val()) << 20;
            else if (a == "--conversation-cache-dir") cache_opts.disk_dir = val();
            else if (a == "--conversation-cache-min-tokens") cache_opts.min_tokens = std::stoi(val());
            else if (a == "--conversation-cache-disk-min-tokens") cache_opts.disk_min_tokens = std::stoi(val());
            else if (a == "--conversation-cache-eviction") val();
            else if (a == "--prompt-cache") cache_opts.prompt_cache = std::stoi(val());
            else if (a == "--prompt-cache-every") cache_opts.prompt_every = std::stoi(val());
            else if (a == "--prompt-cache-root") cache_opts.prompt_root = std::stoi(val());
            else if (a == "--checkpoint-pool-mib")
                cache_opts.checkpoint_bytes = (size_t) std::stoull(val()) << 20;
            else if (a == "--batch") batch = std::stoi(val());
            else if (a == "--grammar") {
                const std::string v = val();
                if (v == "on") grammar = true;
                else if (v == "off") grammar = false;
                else throw std::runtime_error("--grammar takes on or off, got " + v);
            }
            else if (a == "--vision" || a == "--vision-external") {}
            else if (a == "--model") val();
            else if (a == "--gpu" || a == "--gpu-mode" || a == "--gpu-share") val();
            else throw std::runtime_error("unknown argument " + a);
        }
        if (!serve) throw std::runtime_error("run as --serve");
        if (native.empty()) throw std::runtime_error("--native is required");
        bool use_draft = (draft == "dflash2" || draft == "dflash") && !draft_model.empty();
        if (spec < 0) spec = use_draft ? 16 : 0;
        if (!use_draft) spec = 0;
        // Context lookup: NInfer Muse Glimmer runs 8-gram lookup beside DFlash2 by default (up to 15 drafts).
        // `--lookup 0` disables; `--lookup K` sets lookup max drafts K (with 8-gram); `--lookup-ngram` /
        // `--lookup-draft-tokens` can also override separately.
        if (lookup == 0 || lookup_ngram == 0) {
            lookup_ngram = 0;
            lookup_drafts = 0;
        } else {
            if (lookup_ngram < 0) lookup_ngram = (use_draft || lookup > 0 || lookup_drafts > 0) ? 8 : 0;
            if (lookup_drafts < 0) lookup_drafts = lookup > 0 ? std::min(15, lookup) : (lookup_ngram > 0 ? 7 : 0);
        }
        if (cache_opts.disk_min_tokens < 0) cache_opts.disk_min_tokens = 8192;
        const bool cache_on = cache_opts.prompt_cache > 0 || cache_opts.ram_bytes > 0 || cache_opts.disk_bytes > 0;
        std::unique_ptr<Engine> eng;
        try {
            eng = std::make_unique<Engine>(native, use_draft ? draft_model : std::string(), max_ctx, spec);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "glimmer-tp2: load failed: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            return 1;
        }
        eng->set_cache_options(cache_opts);
        eng->set_lookup(lookup_ngram, lookup_drafts);
        if (draft_min_joint_p >= 0.0f) eng->set_draft_min_joint_p(draft_min_joint_p);
        std::thread th(reader);
        std::printf("INFO engine=glimmer-tp2 version=0.1 spec=%d\n", spec);
        std::optional<basalt::program::grammar::PackVocab> grammar_vocab;
        if (grammar) {
            basalt::program::grammar::PackVocab pv;
            std::string gerr;
            if (!build_grammar_vocab(*eng, pv, gerr)) throw std::runtime_error("grammar: " + gerr);
            grammar_vocab = std::move(pv);
        }
        std::printf("READY %d stop\n", eng->context());
        std::fflush(stdout);
        std::vector<float> work;
        while (true) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(g_q_mu);
                g_q_cv.wait(lk, [] { return !g_q.empty() || g_eof || g_quit.load(); });
                if (g_quit.load()) break;
                if (g_q.empty()) {
                    if (g_eof) break;
                    continue;
                }
                line = std::move(g_q.front());
                g_q.pop_front();
            }
            if (line.empty()) continue;
            std::string cmd;
            {
                size_t sp = line.find(' ');
                cmd = sp == std::string::npos ? line : line.substr(0, sp);
            }
            if (cmd == "CACHE") {
                if (line == "CACHE CLEAR") {
                    const gl::CacheStats before = eng->cache_stats();
                    eng->clear_conversation_cache();
                    std::printf("CACHE conversations=%zu ram_mib=%zu disk_conversations=%zu disk_mib=%zu\n",
                                before.parked, before.ram_bytes >> 20, before.disk_conversations,
                                before.disk_bytes >> 20);
                    if (cache_on) std::printf("%s\n", eng->cache_conv_line().c_str());
                } else {
                    std::printf("CACHE ERR unknown cache command\n");
                }
                std::fflush(stdout);
                continue;
            }
            if (cmd == "STATS" || cmd == "VRAM") continue;
            if (cmd != "GEN" && cmd != "GENI") {
                if (cmd == "STOP" || cmd == "BSTOP") continue;
                std::printf("ERR %s: not supported by glimmer-tp2\n", cmd.c_str());
                std::fflush(stdout);
                continue;
            }
            g_stop.store(false);
            try {
                std::vector<std::string> words;
                {
                    size_t i = 0;
                    while (i < line.size()) {
                        while (i < line.size() && line[i] == ' ') ++i;
                        size_t j = i;
                        while (j < line.size() && line[j] != ' ') ++j;
                        if (j > i) words.push_back(line.substr(i, j - i));
                        i = j;
                    }
                }
                if (words.size() < 3) throw std::runtime_error(cmd + ": missing max_new/ids");
                const bool is_geni = (cmd == "GENI");
                const int max_new_in = std::stoi(words[1]);
                Sampling samp;
                std::string ids_word, emb_path;
                std::string grammar_text;
                long long gprompt = 0;
                size_t wi = 2;
                for (; wi < words.size(); ++wi) {
                    const std::string& w = words[wi];
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (is_geni && emb_path.empty()) { emb_path = w; continue; }
                        ids_word = w;
                        break;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "temperature") samp.temperature = std::stof(v);
                    else if (k == "top_p") samp.top_p = std::stof(v);
                    else if (k == "top_k") samp.top_k = std::stoi(v);
                    else if (k == "min_p") samp.min_p = std::stof(v);
                    else if (k == "penalty_repeat") samp.rep = std::stof(v);
                    else if (k == "penalty_freq") samp.freq = std::stof(v);
                    else if (k == "penalty_present") samp.pres = std::stof(v);
                    else if (k == "penalty_last_n") samp.penalty_last_n = std::stoi(v);
                    else if (k == "seed") { samp.seed = std::stoull(v); samp.has_seed = true; }
                    else if (k == "grammar") grammar_text = v;
                    else if (k == "gprompt") gprompt = std::stoll(v);
                }
                if (ids_word.empty()) throw std::runtime_error(cmd + ": no token ids");
                std::vector<uint32_t> ids = parse_ids(ids_word);
                if (ids.empty()) throw std::runtime_error(cmd + ": empty prompt");
                std::vector<float> img_emb;
                std::vector<EmbRec> recs;
                std::vector<int> img_row_of_pos(ids.size(), -1);
                std::vector<uint64_t> img_fp(ids.size(), 0);
                if (is_geni) {
                    if (emb_path.empty()) throw std::runtime_error("GENI: no embeddings file");
                    const int embd = eng->embd();
                    read_embeddings(emb_path, embd, img_emb, recs);
                    // Per-picture content fingerprint: the prefix cache matches pictures by what they are, since
                    // every picture's token ids are the same pad id and a new picture at the same place must not
                    // inherit the old one's K/V.
                    std::vector<uint64_t> rec_hash(recs.size(), 0);
                    for (size_t r = 0; r < recs.size(); ++r) {
                        uint64_t h = 1469598103934665603ull;
                        h ^= (uint64_t) recs[r].n;
                        h *= 1099511628211ull;
                        h ^= (uint64_t) recs[r].nx;
                        h *= 1099511628211ull;
                        h ^= (uint64_t) recs[r].ny;
                        h *= 1099511628211ull;
                        h = hash_words(img_emb.data() + recs[r].off * (size_t) embd,
                                       (size_t) recs[r].n * (size_t) embd * sizeof(float), h);
                        rec_hash[r] = h ? h : 1;
                    }
                    size_t ri = 0;
                    for (size_t i = 0; i < ids.size();) {
                        if ((int) ids[i] != eng->pad_token()) { ++i; continue; }
                        size_t j = i;
                        while (j < ids.size() && (int) ids[j] == eng->pad_token()) ++j;
                        const size_t run = j - i;
                        if (ri >= recs.size()) throw std::runtime_error("GENI: more image tokens in prompt than images");
                        if ((size_t) recs[ri].n != run) throw std::runtime_error("GENI: image token count mismatch");
                        for (size_t k = 0; k < run; ++k) {
                            img_row_of_pos[i + k] = (int) (recs[ri].off + k);
                            img_fp[i + k] = rec_hash[ri];
                        }
                        ++ri;
                        i = j;
                    }
                    if (ri != recs.size()) throw std::runtime_error("GENI: more images than image token runs");
                }
                if ((long long) ids.size() > eng->context()) {
                    std::printf("ERR context_overflow prompt=%zu max_new=%d context=%d: prompt does not fit the context\n",
                                ids.size(), max_new_in, eng->context());
                    std::fflush(stdout);
                    continue;
                }
                int max_new = max_new_in;
                if ((long long) ids.size() + max_new > eng->context()) max_new = eng->context() - (int) ids.size();
                if (max_new < 1) {
                    std::printf("ERR context_no_room prompt=%zu max_new=%d context=%d: no room for a new token\n",
                                ids.size(), max_new_in, eng->context());
                    std::fflush(stdout);
                    continue;
                }
                std::unique_ptr<basalt::program::grammar::Guard> guard;
                if (!grammar_text.empty()) {
                    if (!grammar_vocab) {
                        std::printf("ERR grammar: this engine was started without --grammar\n");
                        std::fflush(stdout);
                        continue;
                    }
                    std::string gerr;
                    guard = std::make_unique<basalt::program::grammar::Guard>(*grammar_vocab);
                    const size_t n = ids.size();
                    const size_t gp = gprompt > 0 && (size_t) gprompt < n ? (size_t) gprompt : n;
                    std::vector<int64_t> prompt_ids(ids.begin(), ids.begin() + (std::ptrdiff_t) gp);
                    if (!guard->begin(grammar_text, prompt_ids.data(), gp, gerr)) {
                        std::printf("ERR grammar: %s\n", gerr.c_str());
                        std::fflush(stdout);
                        continue;
                    }
                    if (!guard->on()) guard.reset();
                    else if (gp < n) {
                        std::vector<int32_t> done(ids.begin() + (std::ptrdiff_t) gp, ids.end());
                        if (guard->scan(done.data(), (int) done.size(), 0) >= 0) {
                            std::printf("ERR grammar: the tokens already generated do not satisfy the grammar\n");
                            std::fflush(stdout);
                            continue;
                        }
                    }
                }
                const auto t0 = std::chrono::steady_clock::now();
                bool first = true;
                auto t_first = t0;
                auto emit = [&](uint32_t tok) -> bool {
                    if (first) { t_first = std::chrono::steady_clock::now(); first = false; }
                    std::printf("T %u\n", tok);
                    std::fflush(stdout);
                    return !g_stop.load();
                };
                std::atomic<bool>* cancel = &g_stop;
                const bool trace_gen = std::getenv("GL_DEBUG_GEN") != nullptr;
                auto on_reused = [&](long long reused) {
                    std::printf("RESUME %lld %zu %d\n", reused, ids.size(), max_new);
                    std::fflush(stdout);
                };
                GenOut o = eng->generate(ids, img_row_of_pos, img_emb, max_new, samp, [&](uint32_t tok) {
                    if (trace_gen) {
                        std::fprintf(stderr, "GEN tok %u\n", tok);
                        std::fflush(stderr);
                    }
                    return emit(tok);
                }, cancel, guard.get(), &img_fp, on_reused);
                const auto t1 = std::chrono::steady_clock::now();
                const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const double prompt_ms = first ? total_ms : std::chrono::duration<double, std::milli>(t_first - t0).count();
                const double decode_ms = first ? 0.0 : total_ms - prompt_ms;
                std::printf("DONE %lld %zu %.0f %.0f %s %u %u %lld\n", o.generated, ids.size(), prompt_ms, decode_ms,
                            o.finish.c_str(), o.accepted, o.offered, o.reused);
                std::fflush(stdout);
                if (cache_on) {
                    std::printf("%s\n", eng->cache_conv_line().c_str());
                    std::fflush(stdout);
                }
            } catch (const std::exception& e) {
                std::printf("ERR %s\n", e.what());
                std::fflush(stdout);
            }
            g_stop.store(false);
        }
        th.join();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glimmer-tp2: %s\n", e.what());
        std::printf("ERR %s\n", e.what());
        std::fflush(stdout);
        return 2;
    }
}
