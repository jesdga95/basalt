// src/adapter/adapter.cpp - the files of one adapter, checked against the model's places and summed at each.
#include "steps.hpp"

#include "basalt/adapter/cuts.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>

namespace basalt::adapter {
namespace detail {

std::string shown(const std::string& name) {
    std::string s = name.substr(0, 120);
    for (char& c : s)
        if (c < 32 || c > 126) c = '?';
    return s;
}

Reader::Reader(const std::string& path) {
    require(platform::file_size(path, size), "cannot open");
    fd = platform::open_fd_utf8(path);
    require(fd >= 0, "cannot open");
}
Reader::~Reader() {
    if (fd >= 0) platform::close_fd(fd);
}
void Reader::bytes(void* dst, uint64_t n, uint64_t off) const {
    require(off <= size && n <= size - off && platform::pread_all(fd, dst, n, off), "cannot read the file to its end");
}

void add_steps(std::vector<Step>& steps, const Places& places, const Names& names, const std::string& name, int64_t in,
               int64_t out_rows, int64_t experts, const Step& made) {
    const auto range = names.equal_range(name);
    require(range.first != range.second, shown(name) + " is not supported by this model");
    int64_t taken = 0;
    for (auto it = range.first; it != range.second; ++it) {
        const Place& p = places.list[(size_t) it->second.first];
        const Source* s = it->second.second;
        const int64_t rows = s->rows ? s->rows : p.out;
        require(in == p.in, shown(name) + ": made for another model (" + std::to_string(in) + " wide, this model's is " + std::to_string(p.in) + ")");
        require(out_rows == rows, shown(name) + ": made for another model (" + std::to_string(out_rows) + " outputs, this model's has " +
                                      std::to_string(rows) + ")");
        require(experts == std::max(p.experts, 1), shown(name) + ": factors for " + std::to_string(experts) + " experts, this model has " +
                                                       std::to_string(p.experts));
        taken += s->rows ? s->take : p.out;
        Step step = made;
        step.place = it->second.first;
        step.source = s;
        steps.push_back(step);
    }
    require(taken == out_rows, shown(name) + ": the model does not take all of its outputs");
}

namespace {

struct Open {
    std::unique_ptr<Reader> file;
    std::vector<Step> steps;
    float scale = 1.0f;
    bool no_alpha = false;
};

Open open(const File& f, const Places& places) {
    require(std::isfinite(f.scale) && f.scale != 0.0f, "a scale of " + std::to_string(f.scale));
    require(f.first_layer < 0 || f.first_layer <= f.last_layer, "the first layer is past the last");
    Open o;
    o.scale = f.scale;
    const std::string tail = ".gguf";
    if (f.path.size() > tail.size() && f.path.compare(f.path.size() - tail.size(), tail.size(), tail) == 0) {
        o.file = std::make_unique<Reader>(f.path);
        o.steps = gguf_steps(*o.file, f, places, o.no_alpha);
    } else {
        const std::string weights = "adapter_model.safetensors";
        std::string dir = f.path;
        if (dir.size() >= weights.size() && dir.compare(dir.size() - weights.size(), weights.size(), weights) == 0) dir.resize(dir.size() - weights.size());
        else {
            const std::string st = ".safetensors";
            require(dir.size() < st.size() || dir.compare(dir.size() - st.size(), st.size(), st) != 0,
                    "a PEFT adapter is its directory, or the adapter_model.safetensors in it");
            if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
        }
        uint64_t size = 0;
        require(platform::file_size(dir + weights, size), "neither a .gguf file nor a directory with adapter_model.safetensors");
        require(platform::file_size(dir + "adapter_config.json", size), "no adapter_config.json beside the factors");
        require(f.mode.empty(), "mode is for control vectors, this is a LoRA");
        o.file = std::make_unique<Reader>(dir + weights);
        o.steps = peft_steps(*o.file, Reader(dir + "adapter_config.json"), places);
    }
    if (f.first_layer >= 0)
        std::erase_if(o.steps, [&](const Step& s) {
            const int l = places.list[(size_t) s.place].layer;
            return l < f.first_layer || l > f.last_layer;
        });
    require(!o.steps.empty(), "nothing in it for the layers asked for");
    return o;
}

/// The steps of every file at one place, and the shape their sum takes.
struct Sum {
    std::vector<std::pair<const Open*, const Step*>> steps;
    int rank = 0;
    bool bias = false;
    Num type = Num::F32;
    uint64_t bytes = 0;
    uint64_t slab = 0;
};

std::map<int, Sum> sums(const std::vector<Open>& files, const Places& places) {
    std::map<int, Sum> out;
    for (const Open& f : files)
        for (const Step& s : f.steps) {
            Sum& m = out[s.place];
            m.steps.emplace_back(&f, &s);
            m.rank += s.rank;
            m.bias |= s.kind == Step::Kind::Add;
        }
    for (auto& [at, m] : out) {
        const Place& p = places.list[(size_t) at];
        require(m.rank <= kMaxRank, "the files together have rank " + std::to_string(m.rank) + " at one place, at most " + std::to_string(kMaxRank));
        // keep the file's 16-bit factors when one LoRA step supplies both sides in the same type (FP32 and Q8_0 stay FP32;
        // a sum of steps folds each step's scale into B, so it widens to FP32)
        const Step& s = *m.steps[0].second;
        if (m.steps.size() == 1 && s.kind == Step::Kind::LowRank && s.a.type == s.b.type && !s.a.q8 && !s.b.q8) m.type = s.a.type;
        const uint64_t e = (uint64_t) std::max(p.experts, 1), r = (uint64_t) m.rank, u = size_of(m.type);
        const uint64_t a_bytes = e * r * (uint64_t) p.in * u;
        const uint64_t b_bytes = e * r * (uint64_t) p.out * u;
        const uint64_t bias_bytes = m.bias ? (uint64_t) p.out * 4 : 0;
        m.bytes = a_bytes + b_bytes + bias_bytes;
        m.slab = (r > 0 ? slab_aligned(a_bytes) + slab_aligned(b_bytes) : 0) + (m.bias ? slab_aligned(bias_bytes) : 0);
    }
    return out;
}

float value(const uint8_t* raw, Num type, uint64_t i) {
    if (type == Num::F32) {
        float v;
        std::memcpy(&v, raw + i * 4, 4);
        return v;
    }
    uint16_t v;
    std::memcpy(&v, raw + i * 2, 2);
    return type == Num::F16 ? fp16_to_fp32(v) : bf16_to_fp32(v);
}

struct Raw {
    std::vector<uint8_t> bytes;
    Num type;
    Raw(const Reader& f, const Mat& m) : bytes((size_t) m.bytes()), type(m.type) {
        f.bytes(bytes.data(), bytes.size(), m.offset);
        if (m.q8) {
            const std::vector<uint8_t> blocks = std::move(bytes);
            bytes.resize((size_t) m.count * 4);
            for (uint64_t i = 0; i < m.count; ++i) {
                const uint8_t* b = blocks.data() + i / 32 * 34;
                const float v = value(b, Num::F16, 0) * (float) (int8_t) b[2 + i % 32];
                std::memcpy(bytes.data() + i * 4, &v, 4);
            }
        }
        for (uint64_t i = 0; i < m.count; ++i) require(std::isfinite(value(bytes.data(), type, i)), "a factor holds a value that is not finite");
    }
    float at(uint64_t i) const { return value(bytes.data(), type, i); }
    const uint8_t* bits(uint64_t i) const { return bytes.data() + i * size_of(type); }
};

/// A direction's strength is its length, as llama.cpp's projection has it: far past 1 the model is destroyed.
constexpr double kMaxStrength = 8.0;

/// A fused file tensor has the ranks of all its parts, and B is zero where a rank is another part's: those go.
void drop_idle_ranks(Factors& f, const Place& p) {
    const size_t unit = (size_t) size_of(f.type), in = (size_t) p.in * unit, out = (size_t) p.out * unit;
    int kept = 0;
    for (int r = 0; r < f.rank; ++r) {
        const uint8_t* b = f.b.data() + (size_t) r * out;
        bool idle = true;
        for (int j = 0; j < p.out && idle; ++j) idle = value(b, f.type, (uint64_t) j) == 0.0f;
        if (idle) continue;
        if (kept != r) {
            std::memmove(f.b.data() + (size_t) kept * out, b, out);
            std::memmove(f.a.data() + (size_t) kept * in, f.a.data() + (size_t) r * in, in);
        }
        ++kept;
    }
    f.rank = kept;
    f.a.resize((size_t) kept * in);
    f.b.resize((size_t) kept * out);
}

void fill(Factors& out, const Sum& sum, const Place& p) {
    const uint64_t E = (uint64_t) std::max(p.experts, 1), R = (uint64_t) sum.rank, unit = size_of(sum.type);
    const uint64_t in = (uint64_t) p.in, rows = (uint64_t) p.out;
    out.rank = sum.rank;
    out.type = sum.type;
    out.a.assign((size_t) (E * R * in * unit), 0);
    out.b.assign((size_t) (E * R * rows * unit), 0);
    if (sum.bias) out.bias.assign((size_t) rows, 0.0f);
    const bool one = sum.steps.size() == 1;
    out.scale = 1.0f;
    const auto put = [](std::vector<uint8_t>& d, uint64_t i, float v) { std::memcpy(d.data() + i * 4, &v, 4); };
    uint64_t r0 = 0, first = 0;   // the step's first rank, and its file's
    const Open* last = nullptr;
    for (const auto& [file, step] : sum.steps) {
        if (file != last) first = r0, last = file;
        const Raw a(*file->file, step->a);
        const double user = file->scale;
        if (step->kind == Step::Kind::Add) {
            for (uint64_t j = 0; j < rows; ++j) out.bias[(size_t) j] += (float) (user * a.at(j));
        } else if (step->kind == Step::Kind::Project) {   // h -= s (h . v) v, v the direction at length 1 and s its length
            double len = 0;
            for (uint64_t j = 0; j < rows; ++j) len += (double) a.at(j) * a.at(j);
            len = std::sqrt(len);
            const double s = len * user;
            require(len > 0, "direction." + std::to_string(p.layer) + " is zero");
            require(std::fabs(s) <= kMaxStrength, "direction." + std::to_string(p.layer) + " has strength " + std::to_string(s) +
                                                      ", at most " + std::to_string((int) kMaxStrength) + " (its length times the scale)");
            for (uint64_t j = 0; j < rows; ++j) {
                const double v = a.at(j) / len;
                put(out.a, r0 * in + j, (float) v);
                put(out.b, r0 * rows + j, (float) (one ? -v : -v * s));
            }
            for (uint64_t r = first; r < r0; ++r) {   // a sum of projections is one only onto directions at right angles
                double dot = 0;
                for (uint64_t j = 0; j < rows; ++j) dot += (double) value(out.a.data(), Num::F32, r * in + j) * a.at(j) / len;
                require(std::fabs(dot) < 1e-3, "direction." + std::to_string(p.layer) + ": its directions are not at right angles");
            }
            if (one) out.scale = (float) s;
        } else {
            const Raw b(*file->file, step->b);
            const Source& src = *step->source;
            const double s = user * step->scale;
            require(std::isfinite((float) s) && (float) s != 0.0f, "a scale out of range");
            if (one) out.scale = (float) s;
            const int take = src.rows ? src.take : p.out, row = src.rows ? src.row : 0, at = src.rows ? src.at : 0;
            for (uint64_t e = 0; e < E; ++e)
                for (uint64_t r = 0; r < (uint64_t) step->rank; ++r) {
                    const uint64_t to = e * R + r0 + r;
                    const uint64_t fa = e * step->a.se + r * step->a.sr, fb = e * step->b.se + r * step->b.sr;
                    for (int i = 0; i < p.in; ++i) {
                        const uint64_t k = fa + (uint64_t) src.in.source(i) * step->a.sj;
                        if (sum.type == Num::F32) put(out.a, to * in + (uint64_t) i, a.at(k));
                        else std::memcpy(out.a.data() + (to * in + (uint64_t) i) * unit, a.bits(k), unit);
                    }
                    for (int j = 0; j < take; ++j) {
                        const uint64_t k = fb + (uint64_t) src.out.source(row + j) * step->b.sj;
                        const uint64_t d = to * rows + (uint64_t) (at + j);
                        if (sum.type == Num::F32) put(out.b, d, one ? b.at(k) : (float) (s * b.at(k)));
                        else std::memcpy(out.b.data() + d * unit, b.bits(k), unit);
                    }
                }
        }
        r0 += (uint64_t) step->rank;
    }
    if (p.experts == 0) drop_idle_ranks(out, p);
}

uint64_t mix(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    const auto word = [&](uint64_t w) {
        h = (h ^ w) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 32;
    };
    word(n);
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        word(w);
    }
    uint64_t w = 0;
    if (n > 0) std::memcpy(&w, p, n);
    word(w);
    return h;
}

/// What a start says of a file: its places, ranks and the scales its factors run at.
std::string described(const File& f, const Open& o) {
    int lo = kMaxRank, hi = 0;
    double s_lo = HUGE_VAL, s_hi = -HUGE_VAL;
    bool factors = false;
    for (const Step& s : o.steps) {
        lo = std::min(lo, s.rank);
        hi = std::max(hi, s.rank);
        factors |= s.kind == Step::Kind::LowRank;
        const double v = (double) f.scale * s.scale;
        s_lo = std::min(s_lo, v);
        s_hi = std::max(s_hi, v);
    }
    const auto range = [](const auto& a, const auto& b, const char* form) {
        char t[64];
        int n = std::snprintf(t, sizeof t, form, a);
        if (a != b) std::snprintf(t + n, sizeof t - (size_t) n, (std::string("-") + form).c_str(), b);
        return std::string(t);
    };
    return f.path + ": " + std::to_string(o.steps.size()) + " places, " +
           (factors ? "rank " + range(lo, hi, "%d") : "control vector, mode " + std::string(o.steps[0].kind == Step::Kind::Add ? "add" : "project")) +
           ", scale " + range(s_lo, s_hi, "%.4g") + (o.no_alpha ? " (the file states no alpha)" : "");
}

/// Runs `body` over the opened files; an exception becomes the error, under the name of the file it is about.
template <class Body>
bool with_files(const std::vector<File>& files, const Places& places, std::string& err, const Body& body, bool tell = false) {
    std::vector<Open> open_files;
    std::string at = "adapter";
    try {
        for (const File& f : files) {
            at = "adapter " + f.path;
            open_files.push_back(open(f, places));
        }
        if (files.size() > 1) at = "adapters";
        body(sums(open_files, places));
        for (size_t i = 0; tell && i < files.size(); ++i) basalt::log::info("basalt adapter", "%s", described(files[i], open_files[i]).c_str());
        return true;
    } catch (const std::exception& e) {
        err = at + ": " + e.what();
        return false;
    }
}

}  // namespace
}  // namespace detail

uint64_t Adapter::bytes() const {
    uint64_t n = 0;
    for (const Factors& f : at) n += f.a.size() + f.b.size() + f.bias.size() * 4;
    return n;
}

bool measure(const std::vector<File>& files, const Places& places, Cost& cost, std::string& err) {
    cost = Cost{};
    return detail::with_files(files, places, err, [&](const std::map<int, detail::Sum>& sums) {
        for (const auto& [at, m] : sums) {
            const bool experts = places.list[(size_t) at].experts > 0;
            (experts ? cost.experts : cost.dense) += m.bytes;
            if (!experts) cost.rank = std::max(cost.rank, m.rank);
        }
    });
}

bool read(const std::vector<File>& files, const Places& places, uint64_t max_bytes, Adapter& out, std::string& err) {
    out = Adapter{};
    if (files.empty()) return true;
    Adapter made;
    const bool ok = detail::with_files(files, places, err, [&](const std::map<int, detail::Sum>& sums) {
        uint64_t bytes = 0;
        for (const auto& [at, m] : sums) {
            detail::require(m.bytes <= max_bytes - bytes, "its factors take more than the " + std::to_string(max_bytes >> 20) + " MiB there is room for");
            bytes += m.bytes;
        }
        uint64_t h = 0x62617361ull;
        for (const auto& [at, m] : sums) {
            Factors f;
            f.place = at;
            detail::fill(f, m, places.list[(size_t) at]);
            if (f.rank == 0 && f.bias.empty()) continue;
            const int32_t head[] = {f.place, f.rank, (int32_t) f.type};
            h = detail::mix(h, head, sizeof head);
            h = detail::mix(h, &f.scale, sizeof f.scale);
            h = detail::mix(h, f.a.data(), f.a.size());
            h = detail::mix(h, f.b.data(), f.b.size());
            h = detail::mix(h, f.bias.data(), f.bias.size() * 4);
            made.at.push_back(std::move(f));
        }
        made.id = std::max<uint64_t>(h, 1);   // 0: the base model
    }, true);
    if (ok) out = std::move(made);
    return ok;
}

bool parse(const std::string& value, std::vector<Named>& out, std::string& err) {
    File f;
    std::string name;
    bool decode_only = false;
    size_t end = value.size();
    std::set<std::string> seen;
    const auto number = [](const std::string& s, double& v) {
        char* e = nullptr;
        v = std::strtod(s.c_str(), &e);
        return !s.empty() && *e == '\0' && std::isfinite(v);
    };
    for (size_t comma; (comma = value.rfind(',', end == 0 ? 0 : end - 1)) != std::string::npos && comma > 0;) {   // from the end: what is no key is the path's
        const std::string item = value.substr(comma + 1, end - comma - 1);
        const size_t eq = item.find('=');
        const std::string key = item.substr(0, eq), text = eq == std::string::npos ? "" : item.substr(eq + 1);
        if (eq == std::string::npos ||
            (key != "scale" && key != "layers" && key != "mode" && key != "decode-only" && key != "name"))
            break;
        if (!seen.insert(key).second) { err = key + " is given twice"; return false; }
        if (key == "scale") {
            double v = 0;
            if (!number(text, v) || v == 0.0) { err = "scale=" + text + " is not a number other than 0"; return false; }
            f.scale = (float) v;
        } else if (key == "layers") {
            const size_t dash = text.find('-');
            double a = 0, b = 0;
            if (dash == std::string::npos || !number(text.substr(0, dash), a) || !number(text.substr(dash + 1), b) || a < 0 || b < a ||
                b > 100000 || a != std::floor(a) || b != std::floor(b)) {
                err = "layers=" + text + " is not a range A-B";
                return false;
            }
            f.first_layer = (int) a;
            f.last_layer = (int) b;
        } else if (key == "mode") {
            if (text != "add" && text != "project") { err = "mode=" + text + ", expected add or project"; return false; }
            f.mode = text;
        } else if (key == "decode-only") {
            if (text == "1" || text == "true") decode_only = true;
            else if (text == "0" || text == "false") decode_only = false;
            else { err = "decode-only=" + text + ", expected 1, 0, true or false"; return false; }
        } else {
            if (text.empty() || text.find_first_of(" \t\r\n") != std::string::npos) { err = "a name is one word"; return false; }
            name = text;
        }
        end = comma;
    }
    f.path = value.substr(0, end);
    if (f.path.empty()) { err = "no file is named"; return false; }
    for (Named& n : out)
        if (n.name == name) {
            if (n.decode_only != decode_only) {
                err = "decode-only must match across every file of the same adapter";
                return false;
            }
            n.files.push_back(f);
            return true;
        }
    out.push_back({name, {f}, decode_only});
    return true;
}

bool validate_decode_only(const Adapter& adapter, const Places& places, const std::string& name, std::string& err) {
    const std::string label = name.empty() ? std::string("adapter") : "adapter " + name;
    if (adapter.at.empty()) {
        err = label + ": decode-only adapter has no residual factors";
        return false;
    }
    for (const Factors& f : adapter.at) {
        if (f.place < 0 || (size_t) f.place >= places.list.size() ||
            places.list[(size_t) f.place].kind != Place::Kind::Residual) {
            err = label + ": decode-only applies only to control vectors (not weight or embedding LoRAs)";
            return false;
        }
    }
    return true;
}

uint64_t decode_only_id(uint64_t base_id) {
    const uint8_t tag = 1;
    uint64_t h = std::max<uint64_t>(detail::mix(base_id, &tag, sizeof tag), 1);
    if (h == base_id) h = h == UINT64_MAX ? 1 : h + 1;
    return h;
}

bool cost(const Places& places, const std::vector<Named>& named, Cost& out, std::string& err) {
    out = Cost{};
    uint64_t dense_slab = 0, experts_slab = 0;
    for (const Named& n : named) {
        if (!detail::with_files(n.files, places, err, [&](const std::map<int, detail::Sum>& sums) {
                if (n.decode_only) {
                    detail::require(!sums.empty(), "decode-only adapter has no residual factors");
                    for (const auto& [at, m] : sums)
                        detail::require(places.list[(size_t) at].kind == Place::Kind::Residual,
                                        "decode-only applies only to control vectors (not weight or embedding LoRAs)");
                }
                for (const auto& [at, m] : sums) {
                    const bool experts = places.list[(size_t) at].experts > 0;
                    (experts ? experts_slab : dense_slab) += m.slab;
                    if (!experts) out.rank = std::max(out.rank, m.rank);
                }
            }))
            return false;
    }
    if (dense_slab > 0) out.dense = core::cuda_malloc_bytes(dense_slab);
    if (!named.empty() && !places.list.empty())
        out.dense += core::cuda_malloc_bytes((uint64_t) named.size() * (uint64_t) places.list.size() * sizeof(kernels::adapter::Factors));
    if (experts_slab > 0) out.experts = core::cuda_malloc_bytes(experts_slab);
    return true;
}

bool cost_for_cuts(const Places& places, const std::vector<Named>& named, const std::vector<CardRange>& cuts,
                   std::vector<uint64_t>& out, std::string& err) {
    out.assign(cuts.size(), 0);
    if (named.empty()) return true;
    std::vector<uint64_t> dense(cuts.size(), 0), experts(cuts.size(), 0);
    for (const Named& n : named) {
        if (!detail::with_files(n.files, places, err, [&](const std::map<int, detail::Sum>& sums) {
                for (const auto& [at, m] : sums) {
                    const Place& p = places.list[(size_t) at];
                    for (size_t c = 0; c < cuts.size(); ++c) {
                        if (p.experts > 0) {
                            if (p.layer >= cuts[c].first && p.layer < cuts[c].last) experts[c] += m.slab;
                        } else if (place_on_card(p, (int) c, (int) cuts.size(), cuts[c].first, cuts[c].last)) {
                            dense[c] += m.slab;
                        }
                    }
                }
            }))
            return false;
    }
    const uint64_t table = !places.list.empty()
                               ? core::cuda_malloc_bytes((uint64_t) named.size() * (uint64_t) places.list.size() *
                                                         sizeof(kernels::adapter::Factors))
                               : 0;
    for (size_t c = 0; c < cuts.size(); ++c) {
        if (dense[c] > 0) out[c] += core::cuda_malloc_bytes(dense[c]);
        if (experts[c] > 0) out[c] += core::cuda_malloc_bytes(experts[c]);
        out[c] += table;
    }
    return true;
}

void add_expert(const Factors& f, const Place& p, int expert, const float* h, float* y) {
    const size_t in = (size_t) p.in, out = (size_t) p.out, R = (size_t) f.rank, unit = detail::size_of(f.type);
    const auto widened = [&](const std::vector<uint8_t>& m, size_t row, size_t n, float* v) {   // one rank's values
        const uint8_t* at = m.data() + ((size_t) expert * R + row) * n * unit;
        if (f.type == Num::F32) { std::memcpy(v, at, n * 4); return; }
        for (size_t i = 0; i < n; ++i) {
            uint16_t u;
            std::memcpy(&u, at + i * 2, 2);
            if (f.type == Num::F16) { v[i] = fp16_to_fp32(u); continue; }
            const uint32_t w = (uint32_t) u << 16;
            std::memcpy(v + i, &w, 4);
        }
    };
    thread_local std::vector<float> row;
    row.resize(std::max(in, out));
    for (size_t r = 0; r < R; ++r) {
        widened(f.a, r, in, row.data());
        float lane[16] = {}, z = 0.0f;   // sixteen sums, which a compiler keeps in registers
        for (size_t i = 0; i < in; ++i) lane[i % 16] += row[i] * h[i];
        for (const float l : lane) z += l;
        z *= f.scale;
        widened(f.b, r, out, row.data());
        for (size_t j = 0; j < out; ++j) y[j] += z * row[j];
    }
}

}  // namespace basalt::adapter
