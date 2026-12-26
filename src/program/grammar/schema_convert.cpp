// src/program/grammar/schema_convert.cpp - the string and primitive rules and the SchemaConverter members.
#include "schema_convert_internal.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/log.hpp"

#include <tuple>
#include "basalt/program/grammar/schema.hpp"

namespace basalt::program::grammar {

std::string SchemaConverter::Impl::class_hex_escape(uint32_t cp) {
    if (cp >= 0x80) return cpt_to_utf8(cp);
    static const char* h = "0123456789abcdef";
    return std::string("\\x") + h[(cp >> 4) & 0xF] + h[cp & 0xF];
}

void SchemaConverter::Impl::set_excluded_string_tag(const std::string& tag) {
    excl_tag_pts.clear();
    excl_string_rule.clear();
    excl_string1_rule.clear();
    excl_object_rule.clear();
    excl_array_rule.clear();
    excl_value_rule.clear();
    if (tag.empty()) return;
    std::vector<uint32_t> pts = utf8_points(tag);
    if (pts.empty()) return;
    // Verify full valid UTF-8 round-trip and skip tags containing any character already impossible raw in a JSON string.
    std::string roundtrip;
    for (uint32_t cp : pts) {
        if (cp < 0x20 || cp == 0x7F || cp == '"' || cp == '\\') return;
        roundtrip += cpt_to_utf8(cp);
    }
    if (roundtrip != tag) return;
    excl_tag_pts = std::move(pts);
}

// A one-character delimiter can be escaped directly, including in constant values and property names.
std::string SchemaConverter::Impl::escape_json(std::string json) const {
    if (excl_tag_pts.size() != 1 || excl_tag_pts.front() >= 128) return json;
    const char ch = static_cast<char>(excl_tag_pts.front());
    const std::string escaped = "\\u00" + class_hex_escape(ch).substr(2);
    bool quoted = false;
    for (size_t pos = 0; pos < json.size(); ++pos) {
        if (json[pos] == '\\') ++pos;
        else if (json[pos] == '"') quoted = !quoted;
        else if (quoted && json[pos] == ch) {
            json.replace(pos, 1, escaped);
            pos += escaped.size() - 1;
        }
    }
    return json;
}

std::string SchemaConverter::Impl::ensure_excl_string(bool nonempty) {
    if (!excl_string_rule.empty() && rules.find(excl_string_rule) != rules.end())
        return nonempty ? excl_string1_rule : excl_string_rule;
    const size_t n = excl_tag_pts.size();
    if (n == 1) {
        const auto ch = prim("char");
        excl_string_rule = add_rule("param-string", "\"\\\"\" " + ch + "* \"\\\"\"");
        excl_string1_rule = add_rule("param-string-1", "\"\\\"\" " + ch + "+ \"\\\"\"");
        return nonempty ? excl_string1_rule : excl_string_rule;
    }
    std::vector<uint32_t> alpha;
    for (uint32_t cp : excl_tag_pts) {
        if (std::find(alpha.begin(), alpha.end(), cp) == alpha.end()) alpha.push_back(cp);
    }
    const std::string esc = add_rule("param-str-esc", "[\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}");
    std::string state0_nonempty;
    for (size_t i = 0; i < n; ++i) {
        std::vector<std::string> alts;
        std::string excl_chars;
        for (uint32_t a : alpha) {
            std::vector<uint32_t> seen(excl_tag_pts.begin(), excl_tag_pts.begin() + (std::ptrdiff_t) i);
            seen.push_back(a);
            size_t k = (std::min)(seen.size(), n);
            while (k > 0 && !std::equal(excl_tag_pts.begin(), excl_tag_pts.begin() + (std::ptrdiff_t) k,
                                        seen.end() - (std::ptrdiff_t) k)) {
                --k;
            }
            if (k == 0) continue;   // folds into the negated class -> param-str-0
            excl_chars += class_hex_escape(a);
            if (k == n) continue;   // forbids completing the parameter closing delimiter
            alts.push_back(gbnf_format_literal(cpt_to_utf8(a)) + " param-str-" + std::to_string(k));
        }
        alts.push_back("[^\"\\\\\\x7F\\x00-\\x1F" + excl_chars + "] param-str-0");
        alts.push_back("[\\\\] " + esc + " param-str-0");
        if (i == 0) state0_nonempty = join(alts, " | ");
        alts.push_back("\"\"");
        add_rule("param-str-" + std::to_string(i), join(alts, " | "));
    }
    excl_string_rule = add_rule("param-string", "\"\\\"\" param-str-0 \"\\\"\"");
    excl_string1_rule = add_rule("param-string-1", "\"\\\"\" (" + state0_nonempty + ") \"\\\"\"");
    return nonempty ? excl_string1_rule : excl_string_rule;
}

std::string SchemaConverter::Impl::excl_prim(const std::string& name) {
    if (name == "string") return ensure_excl_string(false);
    if (excl_value_rule.empty() || rules.find(excl_value_rule) == rules.end()) {
        const std::string s = ensure_excl_string(false);
        const std::string num = add_primitive("number", primitive_rules().at("number"));
        const std::string boo = add_primitive("boolean", primitive_rules().at("boolean"));
        const std::string nul = add_primitive("null", primitive_rules().at("null"));
        const std::string prefix = excl_tag_pts.size() == 1 ? "param-" + std::to_string(excl_tag_pts.front()) + "-" : "param-";
        excl_object_rule = prefix + "object";
        excl_array_rule = prefix + "array";
        excl_value_rule = prefix + "value";
        add_rule(excl_object_rule,
                 "\"{\" space ( " + s + " \":\" space " + excl_value_rule +
                     " (\",\" space " + s + " \":\" space " + excl_value_rule + ")* )? space \"}\"");
        add_rule(excl_array_rule,
                 "\"[\" space ( " + excl_value_rule + " (\",\" space " + excl_value_rule + ")* )? space \"]\"");
        add_rule(excl_value_rule,
                 excl_object_rule + " | " + excl_array_rule + " | " + s + " | " + num + " | " + boo + " | " + nul);
    }
    if (name == "object") return excl_object_rule;
    if (name == "array") return excl_array_rule;
    return excl_value_rule;
}

std::string SchemaConverter::Impl::add_rule(const std::string& name, const std::string& rule) {
    std::string esc_name = sanitize(name);
    if (rules.find(esc_name) == rules.end() || rules[esc_name] == rule) {
        rules[esc_name] = rule;
        return esc_name;
    }
    int i = 0;
    while (rules.find(esc_name + std::to_string(i)) != rules.end() && rules[esc_name + std::to_string(i)] != rule) i++;
    std::string key = esc_name + std::to_string(i);
    rules[key] = rule;
    return key;
}

std::string SchemaConverter::Impl::add_primitive(const std::string& name, const BuiltinRule& rule) {
    auto n = add_rule(name, rule.content);
    for (const auto& dep : rule.deps) {
        auto it = primitive_rules().find(dep);
        if (it == primitive_rules().end()) {
            it = string_format_rules().find(dep);
            if (it == string_format_rules().end()) {
                errors.push_back("Rule " + dep + " not known");
                continue;
            }
        }
        if (rules.find(dep) == rules.end()) add_primitive(dep, it->second);
    }
    return n;
}

std::string SchemaConverter::Impl::prim(const std::string& name) {
    if (name == "char" && excl_tag_pts.size() == 1)
        return add_rule("param-char", json_char_rule(class_hex_escape(excl_tag_pts.front())));
    if (!excl_tag_pts.empty() && is_excl_prim_name(name)) return excl_prim(name);
    return add_primitive(name, primitive_rules().at(name));
}

std::string SchemaConverter::Impl::generate_union_rule(const std::string& name, const std::vector<SchemaPtr>& alt_schemas) {
    std::vector<std::string> rs;
    rs.reserve(alt_schemas.size());
    for (size_t i = 0; i < alt_schemas.size(); i++) {
        rs.push_back(visit(*alt_schemas[i], name + (name.empty() ? "alternative-" : "-") + std::to_string(i)));
    }
    return join(rs, " | ");
}

std::string SchemaConverter::Impl::visit_pattern(const std::string& pattern, const std::string& name) {
    auto rules_snapshot = rules;
    try {
        return pattern_to_rule(pattern, name);
    } catch (const unsupported_pattern& err) {
        rules = std::move(rules_snapshot);
        if (excl_tag_pts.size() == 1) {
            errors.push_back("unsupported pattern in a delimited JSON parameter: " + std::string(err.what()));
            return "";
        }
        skipped_pattern = true;
        return add_rule(name, prim("string"));
    } catch (const invalid_pattern& err) {
        rules = std::move(rules_snapshot);
        errors.push_back("Invalid pattern " + pattern + ": " + err.what());
        return "";
    }
}

SchemaConverter::SchemaConverter(bool dotall) : impl_(std::make_shared<Impl>(dotall)) {}

std::string SchemaConverter::add_rule(const std::string& name, const std::string& rule) {
    return impl_->add_rule(name, rule);
}

std::string SchemaConverter::add_extra_parameter_name(const std::string& name, const JsonValue* properties) {
    const std::string_view first = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz";
    const std::string_view rest = "-.0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz";
    constexpr const char* tail = "[a-zA-Z0-9_.-]*";
    std::vector<std::string> reserved;
    if (properties && properties->is(JsonValue::Type::Object)) {
        for (const auto& member : properties->members) {
            const std::string& key = member.first;
            if (!key.empty() && first.find(key[0]) != first.npos && key.find_first_not_of(rest) == key.npos)
                reserved.push_back(key);
        }
    }
    if (reserved.empty()) return add_rule(name, std::string("[a-zA-Z_]") + tail);

    const Trie trie(reserved);
    const auto class_char = [](char ch) { return ch == '-' ? std::string("\\-") : std::string(1, ch); };
    // At a trie node, a different character leaves the reserved names behind. A shared prefix is valid as a name
    // unless that prefix itself is declared. The root needs at least one character.
    std::vector<std::string> states(trie.nodes.size());
    for (size_t i = states.size(); i-- > 0;) {
        const auto& node = trie.nodes[i];
        const std::string_view alphabet = i == 0 ? first : rest;
        std::string other;
        for (size_t begin = 0; begin < alphabet.size();) {
            if (node.children.count(alphabet[begin])) { ++begin; continue; }
            size_t end = begin + 1;
            while (end < alphabet.size() && alphabet[end] == alphabet[end - 1] + 1 &&
                   !node.children.count(alphabet[end])) ++end;
            other += class_char(alphabet[begin]);
            if (end - begin > 1) other += "-" + class_char(alphabet[end - 1]);
            begin = end;
        }
        std::string rule;
        if (!other.empty()) rule = "[" + other + "] " + tail;
        for (const auto& [ch, next] : node.children) {
            if (!rule.empty()) rule += " | ";
            rule += gbnf_format_literal(std::string(1, static_cast<char>(ch))) + " " + states[next];
        }
        if (i != 0 && node.pattern < 0) rule += " | \"\"";
        states[i] = add_rule(i == 0 ? name : name + "-" + std::to_string(i), rule);
    }
    return states.front();
}

std::string SchemaConverter::add_schema(const std::string& name, const SchemaNode& schema) {
    struct ScopeClear {
        Impl& impl;
        ScopeClear(Impl& i) : impl(i) {
            impl.ref_rule_names.clear();
            impl.reserved_ref_names.clear();
        }
        ~ScopeClear() {
            impl.ref_rule_names.clear();
            impl.reserved_ref_names.clear();
        }
    } scope(*impl_);
    return impl_->visit(schema, name == "root" ? "" : name);
}

// For an open upper bound, names already holds the unrestricted suffix at each delimiter state.
template <class Transitions>
static void add_length_blocks(SchemaConverter& converter, const std::string& name, const SchemaNode& schema,
                              std::vector<std::string>& names, const Transitions& transitions) {
    using Rules = std::vector<std::string>;
    // Each block consumes exactly this many decoded characters. Carry the delimiter prefix
    // across blocks, including when the last character needs a section close and reopen.
    constexpr int block = 64;
    const size_t n = names.size();
    size_t count = 0;
    auto rule = [&](const std::string& body) {
        if (body.empty()) return std::string{};
        if (++count > 65536) throw std::invalid_argument("text constraints too complex");
        return converter.add_rule(name + "-block-" + std::to_string(count), body);
    };
    auto prepend = [&](Rules tail, int length, bool optional) {
        while (length-- > 0) {
            Rules next(n);
            for (size_t i = 0; i < n; ++i) next[i] = rule(transitions(i, tail, optional));
            tail = std::move(next);
        }
        return tail;
    };
    const int extra = schema.max_length < 0 ? -1 : schema.max_length - schema.min_length;
    // paths[end][start] matches one full block between these delimiter states.
    std::vector<Rules> paths;
    if (schema.min_length >= block || extra >= block) {
        for (size_t end = 0; end < n; ++end) {
            Rules target(n);
            target[end] = "\"\"";
            paths.push_back(prepend(std::move(target), block, false));
        }
    }
    // An optional block either ends early or consumes a full block and continues.
    // Right recursion keeps the number of pending delimiter choices independent of length.
    auto repeat_blocks = [&](int length, const Rules& shorter) {
        for (int k = 0; k < length / block; ++k) {
            Rules next(n);
            for (size_t i = 0; i < n; ++i) {
                Rules alts;
                if (!shorter.empty()) alts.push_back(shorter[i]);
                for (size_t end = 0; end < n; ++end)
                    if (!paths[end][i].empty()) alts.push_back(paths[end][i] + " " + names[end]);
                next[i] = rule(join(alts, " | "));
            }
            names = std::move(next);
        }
    };
    if (extra >= 0) {
        const Rules empty(n, "\"\"");
        names = prepend(empty, extra % block, true);
        if (extra >= block) repeat_blocks(extra, prepend(empty, block - 1, true));
    }
    names = prepend(std::move(names), schema.min_length % block, false);
    repeat_blocks(schema.min_length, {});
}

std::string SchemaConverter::add_text_parameter(const std::string& name, const SchemaNode& schema,
                                                const std::string& free_text) {
    if (schema.kind == SchemaNode::Ref && schema.target) return add_text_parameter(name, *schema.target, free_text);
    if (schema.kind == SchemaNode::Null) return "\"null\"";
    if (schema.kind == SchemaNode::AnyOf || schema.kind == SchemaNode::AllOf) {
        std::vector<std::string> rules;
        for (const auto& child : schema.children) {
            auto rule = add_text_parameter(name, *child, free_text);
            if (rule == free_text) return rule;
            rules.push_back(rule);
        }
        return add_rule(name, join(rules, " | "));
    }
    if (schema.kind != SchemaNode::String) throw std::invalid_argument("expected text or null");
    const bool bounded = schema.min_length || schema.max_length >= 0;
    if (!bounded && schema.pattern.empty() && schema.format == SchemaNode::FormatNone) return free_text;

    // Compile constraints in isolation so a failed pattern leaves no partial rules behind.
    std::vector<GrammarState> constraints;
    std::set<uint32_t> cuts{0, 0xd800, 0xe000, 0x110000};
    auto split = [&](uint32_t cp) {
        cuts.insert(cp);
        cuts.insert(cp + 1);
    };
    auto compile = [&](SchemaConverter& c, const std::string& root) {
        std::string err;
        auto g = Grammar::parse(c.format_grammar(), err, ParseOptions{root, {}});
        if (!g) throw std::invalid_argument(err);
        for (uint32_t i = 0; i < g->class_count(); ++i) cuts.insert(g->class_rep(i));
        constraints.emplace_back(g);
    };
    if (!schema.pattern.empty()) {
        SchemaConverter c;
        try {
            compile(c, c.impl_->pattern_to_rule(schema.pattern, "root", true));
        } catch (const unsupported_pattern& err) {
            basalt::log::warn("basalt grammar", "ignoring unsupported text pattern (%s)", err.what());
        }
    }
    if (schema.format != SchemaNode::FormatNone) {
        SchemaConverter c;
        if (schema.format == SchemaNode::FormatUuid) compile(c, c.add_rule("root", uuid_body()));
        else {
            const std::string fmt = schema.format == SchemaNode::FormatDate ? "date" :
                                    schema.format == SchemaNode::FormatTime ? "time" : "date-time";
            compile(c, c.impl_->add_primitive(fmt, string_format_rules().at(fmt)));
        }
    }
    if (!bounded && constraints.empty()) return free_text;

    if (schema.max_length >= 0 && schema.min_length > schema.max_length)
        throw std::invalid_argument("incompatible text constraints");
    // Without a pattern or format, count decoded characters in reusable blocks below.
    const bool length_only = constraints.empty();
    // Intersect the decoded languages with a length counter and the matched prefix of the section end.
    // All characters between adjacent cuts have identical transitions in every input grammar.
    const auto& form = tool_form();
    const std::string markup = "<&\n";
    for (unsigned char ch : markup + form.text_end) split(ch);
    struct State {
        std::vector<GrammarState> inputs;
        int length;
        size_t prefix;
        bool wrapped;
        bool accepts;
        bool live;
        std::vector<size_t> parents;
        std::map<size_t, std::string> classes;
        std::map<size_t, std::string> escapes;
    };
    std::vector<State> states;
    std::map<std::tuple<std::vector<int32_t>, int, size_t, bool>, size_t> ids;
    std::vector<size_t> live;
    auto intern = [&](std::vector<GrammarState> inputs, int length, size_t prefix, bool wrapped) {
        std::vector<int32_t> sets;
        for (const auto& input : inputs) sets.push_back(input.set_id_);
        auto [it, fresh] = ids.emplace(std::make_tuple(sets, length, prefix, wrapped), states.size());
        if (fresh) {
            // Bound expansion of the product for untrusted schemas.
            if (states.size() >= 65536) throw std::invalid_argument("text constraints too complex");
            const bool accepts = (length_only || length >= schema.min_length) &&
                std::all_of(inputs.begin(), inputs.end(), [](const auto& input) { return input.accepting(); });
            if (accepts) live.push_back(states.size());
            states.push_back({std::move(inputs), length, prefix, wrapped, accepts, accepts, {}, {}, {}});
        }
        return it->second;
    };
    const auto plain = intern(constraints, 0, 0, false);
    const auto section = intern(constraints, 0, 0, true);
    for (size_t i = 0; i < states.size(); ++i) {
        const int length = states[i].length;
        if (!length_only && length == schema.max_length) continue;
        const bool wrapped = states[i].wrapped;
        const int next_length = length_only || (schema.max_length < 0 && length >= schema.min_length)
                                    ? length : length + 1;
        for (auto it = cuts.begin(); std::next(it) != cuts.end(); ++it) {
            const auto lo = *it, hi = *std::next(it) - 1;
            if (lo >= 0xd800 && lo < 0xe000) continue;
            const auto ch = cpt_to_utf8(lo);
            if (!wrapped && markup.find(ch) != std::string::npos) continue;
            auto inputs = states[i].inputs;
            if (!std::all_of(inputs.begin(), inputs.end(), [&](auto& input) { return input.accept(ch); })) continue;
            auto seen = form.text_end.substr(0, states[i].prefix) + ch;
            while (!seen.empty() && form.text_end.compare(0, seen.size(), seen) != 0) seen.erase(0, 1);
            const bool escape = seen == form.text_end;
            if (escape && !wrapped) continue;
            const auto next = intern(std::move(inputs), next_length, escape ? 0 : seen.size(), wrapped);
            if (escape) {
                states[i].escapes[next] = gbnf_format_literal(form.text_end + form.text_reopen + ch);
            } else {
                auto& cls = states[i].classes[next];
                cls += Impl::class_hex_escape(lo);
                if (hi > lo) cls += "-" + Impl::class_hex_escape(hi);
            }
            states[next].parents.push_back(i);
        }
    }
    using Rules = std::vector<std::string>;
    auto transitions = [&](size_t i, const Rules& suffix, bool accepts) {
        Rules alts;
        if (accepts) alts.push_back("\"\"");
        for (const auto& [next, cls] : states[i].classes)
            if (!suffix[next].empty()) alts.push_back("[" + cls + "] " + suffix[next]);
        for (const auto& [next, literal] : states[i].escapes)
            if (!suffix[next].empty()) alts.push_back(literal + " " + suffix[next]);
        return join(alts, " | ");
    };
    Rules names(states.size());
    if (!length_only || schema.max_length < 0) {
        // Discard prefixes that cannot finish within the bounds, including cycles with no exit.
        for (size_t j = 0; j < live.size(); ++j) {
            for (auto parent : states[live[j]].parents) {
                if (states[parent].live) continue;
                states[parent].live = true;
                live.push_back(parent);
            }
        }
        if (!states[section].live) throw std::invalid_argument("incompatible text constraints");
        for (auto i : live) names[i] = add_rule(name + "-text-" + std::to_string(i), "# reserved");
        for (auto i : live) impl_->rules[names[i]] = transitions(i, names, states[i].accepts);
    }
    if (length_only) add_length_blocks(*this, name, schema, names, transitions);
    const auto wrapped = gbnf_format_literal(form.text_reopen) + " " + names[section] + " " + gbnf_format_literal(form.text_end);
    return "(" + (!names[plain].empty() ? names[plain] + " | " : "") + wrapped + ")";
}

void SchemaConverter::set_excluded_string_tag(const std::string& tag) {
    impl_->set_excluded_string_tag(tag);
}

void SchemaConverter::set_max_permute(size_t n) { impl_->max_permute = n; }

void SchemaConverter::check_errors() {
    if (!impl_->errors.empty()) {
        throw std::invalid_argument("JSON schema conversion failed:\n" + join(impl_->errors, "\n"));
    }
    // Warn once for the whole grammar without logging request text.
    if (impl_->skipped_pattern) {
        basalt::log::warn("basalt grammar", "unsupported JSON Schema pattern, accepting any string for affected fields");
    }
}

std::string SchemaConverter::format_grammar() const {
    std::stringstream ss;
    for (const auto& kv : impl_->rules) ss << kv.first << " ::= " << kv.second << '\n';
    return ss.str();
}

std::string schema_document_to_gbnf(const SchemaDocument& doc) {
    SchemaConverter converter(false);
    converter.add_schema("", *doc.root);
    converter.check_errors();
    return converter.format_grammar();
}

}  // namespace basalt::program::grammar
