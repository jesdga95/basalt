// src/program/grammar/schema_tools.cpp - tool-call grammars for the active model's ToolForm. See schema.hpp.
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/reply_form.hpp"

#include <algorithm>
#include <exception>
#include <set>

#include "schema_internal.hpp"
#include "schema_tool_params.hpp"

namespace basalt::program::grammar {

namespace {

using Type = JsonValue::Type;

std::string literal(const std::string& s) { return gbnf_format_literal(s); }

std::string text_literal(std::string value) {
    const auto& form = tool_form();
    if (!form.text_reopen.empty() && !form.text_end.empty()) {
        const bool plain = value.find_first_of("<&\n") == std::string::npos && value.find(form.text_end) == std::string::npos;
        const std::string boundary = form.text_end + form.text_reopen;
        size_t pos = 0;
        while ((pos = value.find(form.text_end, pos)) != std::string::npos) {
            pos += form.text_end.size() - 1;
            value.insert(pos, boundary);
            pos += boundary.size() + 1;
        }
        const auto wrapped = literal(form.text_reopen + value + form.text_end);
        return plain ? "(" + literal(value) + " | " + wrapped + ")" : wrapped;
    }
    return literal(value);
}

std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string o;
    for (size_t i = 0; i < v.size(); ++i) o += (i ? sep : "") + v[i];
    return o;
}

void mark_any_order_node(SchemaNode& node) {
    if ((node.kind == SchemaNode::Object || node.kind == SchemaNode::AllOf) && !node.keys_in_order)
        node.keys_any_order = true;
    for (auto& prop : node.properties)
        if (prop.schema) mark_any_order_node(*prop.schema);
    if (node.additional_properties) mark_any_order_node(*node.additional_properties);
    if (node.items) mark_any_order_node(*node.items);
    for (auto& child : node.children)
        if (child) mark_any_order_node(*child);
}

void mark_any_order(SchemaDocument& doc) {
    if (doc.root) mark_any_order_node(*doc.root);
    for (auto& kv : doc.refs)
        if (kv.second) mark_any_order_node(*kv.second);
}

ToolForm g_tool_form;

}  // namespace

void set_tool_form(const ToolForm& form) { g_tool_form = form; }
const ToolForm& tool_form() { return g_tool_form; }

std::string tool_call_gbnf(const std::string& tools_json, const ToolGrammarOptions& opt, std::string& err) {
    using namespace tool_params;
    const ToolForm& form = tool_form();
    if (form.call_open.empty()) {
        err = "tools: this model has no tool-call grammar";
        return "";
    }
    JsonValue tools;
    if (!JsonReader::parse(tools_json, tools, err)) return "";
    if (!tools.is(Type::Array) || tools.items.empty()) {
        err = "tools: expected a non-empty array";
        return "";
    }
    SchemaConverter c;
    const bool sections = !form.text_reopen.empty();
    if (!form.json_args && !sections) c.set_excluded_string_tag(form.text_end);
    auto json_value = [&](const std::string& name, const SchemaNode& schema) {
        if (!sections) return c.add_schema(name, schema);
        // Escape the first delimiter character in JSON strings. Each branch keeps the same schema.
        c.set_excluded_string_tag(form.param_close.substr(0, 1));
        const auto plain = c.add_schema(name, schema);
        c.set_excluded_string_tag(form.text_end.substr(0, 1));
        const auto wrapped = c.add_schema(name + "-wrapped", schema);
        return "(" + plain + " | " + literal(form.text_reopen) + " " + wrapped + " " + literal(form.text_end) + ")";
    };
    std::string text_rule, text_rule_strict, object_text_rule, object_text_rule_strict;
    std::vector<std::string> fns, fn_names;   // fn_names[i]: the name fns[i] calls
    for (size_t ti = 0; ti < tools.items.size(); ++ti) {
        const JsonValue* tool = &tools.items[ti];
        if (const JsonValue* f = tool->is(Type::Object) ? tool->get("function") : nullptr) tool = f;
        const JsonValue* nm = tool->is(Type::Object) ? tool->get("name") : nullptr;
        if (!nm || !nm->is(Type::String) || nm->s.empty()) {
            err = "tools: every tool needs a name";
            return "";
        }
        const JsonValue* params = tool->get("parameters");
        if (!params) params = tool->get("input_schema");
        JsonValue flat;
        if (flatten_union(params, flat)) params = &flat;
        JsonValue fixed;
        if (params && params->is(Type::Object)) {
            fixed = *params;
            replace_dangling_refs(fixed, fixed);
            params = &fixed;
        }
        const JsonValue* props = params && params->is(Type::Object) ? params->get("properties") : nullptr;
        std::set<std::string> required;
        if (const JsonValue* r = params && params->is(Type::Object) ? params->get("required") : nullptr) {
            for (const JsonValue& n : r->items) if (n.is(Type::String)) required.insert(n.s);
        }
        std::string fn_id = "fn" + std::to_string(ti);
        if (form.json_args) {   // one JSON object of the parameter schema (any object when the tool declares none)
            JsonValue any;
            any.type = Type::Object;
            any.set("type", json_string("object"));
            const JsonValue* schema = params && params->is(Type::Object) ? params : &any;
            std::string args;
            try {
                SchemaDocument d = build_schema_document(*schema, nullptr, true);
                if (form.sorted_args && d.root->kind == SchemaNode::Object) {
                    std::stable_sort(d.root->properties.begin(), d.root->properties.end(),
                                     [](const SchemaProperty& a, const SchemaProperty& b) { return a.name < b.name; });
                    d.root->keys_in_order = true;
                }
                // Unsorted tool objects (and nested objects inside sorted_args forms, which only sort top-level keys)
                // accept keys in any order; d.root keeps keys_in_order when sorted_args set it above.
                mark_any_order(d);
                args = c.add_schema(fn_id + "-args", *d.root);
            } catch (const std::exception& e) {
                err = "tools: " + nm->s + ": " + e.what();
                return "";
            }
            std::string mid = form.fn_mid;
            const std::string quoted = json_string(nm->s).dump();
            for (size_t p = mid.find("{name}"); p != std::string::npos; p = mid.find("{name}", p + quoted.size()))
                mid.replace(p, 6, quoted);
            fns.push_back(c.add_rule(fn_id, literal(form.fn_open + nm->s + mid) + " " + args + " " + literal(form.fn_close)));
            fn_names.push_back(nm->s);
            continue;
        }
        auto text_value = [&](const JsonValue* schema, const std::string& key, std::string& value) {
            if (text_rule.empty()) text_rule = free_text_rule(c, form.text_end, form.param_close, form.param_open, form.fn_close);
            try {
                const auto doc = build_schema_document(*schema, params);
                value = c.add_text_parameter(fn_id + "-" + key, *doc.root, text_rule);
                return true;
            } catch (const std::exception& e) {
                err = "tools: " + nm->s + "." + key + ": " + e.what();
                return false;
            }
        };
        const bool split_mids = sections || form.param_mid_text != form.param_mid_value;
        const std::string& tclose = form.param_close_text.empty() ? form.param_close : form.param_close_text;
        std::vector<std::string> req_items, opt_items, req_items_strict;
        struct ParamItem { std::string name, rule; bool req; };
        std::vector<ParamItem> all_items;
        if (props && props->is(Type::Object)) {
            for (const auto& m : props->members) {
                const JsonValue* ps = deref(params, &m.second);
                JsonValue any_schema;   // `true` and a missing target are the empty schema
                if (ps && ps->is(Type::Bool) && !ps->b) {   // `false`: no value is valid
                    if (required.count(m.first)) {
                        err = "tools: " + nm->s + "." + m.first + ": required parameter has the schema false, no value is valid";
                        return "";
                    }
                    continue;
                }
                if (!ps || ps->is(Type::Bool)) {
                    any_schema.type = Type::Object;
                    ps = &any_schema;
                }
                const JsonValue* ty = ps && ps->is(Type::Object) ? ps->get("type") : nullptr;
                const JsonValue* en = ps && ps->is(Type::Object) ? ps->get("enum") : nullptr;
                bool raw = false, mixed_split = false;
                std::string value;
                JsonValue json_rest;
                const JsonValue* json_schema = ps;
                bool typed = ps && ps->is(Type::Object) &&
                             (ps->get("anyOf") || ps->get("oneOf") || ps->get("allOf") || ps->get("const") ||
                              ps->get("properties") || ps->get("items"));
                auto choices = ps->is(Type::Object) ? string_choice_union(*ps) : std::vector<std::string>{};
                const auto* fixed = ps->get("const");
                if (sections && fixed && fixed->is(Type::String) && ty && ty->is(Type::String) && ty->s == "string" && !en) {
                    value = text_literal(fixed->s);
                    raw = true;
                } else if (en && en->is(Type::Array) && !en->items.empty()) {
                    bool all_str = std::all_of(en->items.begin(), en->items.end(),
                                               [](const JsonValue& v) { return v.is(Type::String); });
                    if (all_str) {
                        std::vector<std::string> vals;
                        for (const JsonValue& v : en->items) vals.push_back(text_literal(v.s));
                        value = c.add_rule(fn_id + "-" + m.first + "-enum", "(" + join(vals, " | ") + ")");
                        raw = true;
                    }
                } else if (!choices.empty()) {
                    for (auto& choice : choices) choice = text_literal(choice);
                    value = c.add_rule(fn_id + "-" + m.first + "-choices", "(" + join(choices, " | ") + ")");
                    raw = true;
                } else if (sections && is_plain_text(ps, params)) {
                    if (!text_value(ps, m.first, value)) return "";
                    raw = true;
                } else if (split_mids) {
                    bool has_text = false;
                    const bool has_rest = split_text_branches(ps, params, has_text, json_rest);
                    if (has_text && !has_rest) {
                        raw = true;
                    } else if (has_text && has_rest) {
                        mixed_split = true;
                        json_schema = &json_rest;
                    } else if (!has_rest) {
                        if (required.count(m.first)) {
                            err = "tools: " + nm->s + "." + m.first + ": required parameter has the schema false, no value is valid";
                            return "";
                        }
                        continue;
                    } else if (!ty && !typed) {
                        raw = true;
                    }
                } else if (ty && is_text_type(*ty)) {
                    raw = true;
                } else if (text_union(ps, params) || bare_type_union(ps, params)) {
                    raw = true;
                } else if (!ty && !typed) {
                    raw = true;
                } else if (!ty) {
                    bool has_text = false;
                    if (split_text_branches(ps, params, has_text, json_rest) &&
                        has_text && only_objects(&json_rest, params)) {
                        mixed_split = true;
                        json_schema = &json_rest;
                    }
                }
                if ((raw || mixed_split) && value.empty()) {
                    if (mixed_split && sections) {
                        err = "tools: " + nm->s + "." + m.first + ": ambiguous text and JSON parameter";
                        return "";
                    } else if (mixed_split && !split_mids) {
                        if (object_text_rule.empty()) object_text_rule = free_text_rule(c, form.text_end, form.param_close,
                                                                                       form.param_open, form.fn_close, false, true);
                    } else if (text_rule.empty()) {
                        text_rule = free_text_rule(c, form.text_end, form.param_close, form.param_open, form.fn_close);
                    }
                    if (raw) value = text_rule;
                }
                if (!raw) {
                    try {
                        SchemaDocument d = build_schema_document(*json_schema, params);
                        mark_any_order(d);
                        value = json_value(fn_id + "-" + m.first + (mixed_split ? "-json" : ""), *d.root);
                    } catch (const std::exception& e) {
                        err = "tools: " + nm->s + "." + m.first + ": " + e.what();
                        return "";
                    }
                }
                if (value.empty()) {
                    err = "tools: " + nm->s + "." + m.first + ": no rule";
                    return "";
                }
                const std::string& pclose = raw ? tclose : form.param_close;
                const std::string item_rule =
                    mixed_split
                        ? "(" + literal(form.param_open + m.first + form.param_mid_text) + " " +
                              (split_mids ? text_rule : object_text_rule) + " " + literal(tclose) +
                              " | " + literal(form.param_open + m.first + form.param_mid_value) + " " + value + " " +
                              literal(form.param_close) + ")"
                        : literal(form.param_open + m.first + (raw ? form.param_mid_text : form.param_mid_value)) + " " + value + " " +
                              literal(pclose);
                const bool is_req = required.count(m.first) != 0;
                if (is_req) {   // the same item with the strict text rule, used where more required parameters follow
                    std::string item_strict = item_rule;
                    if ((raw && value == text_rule) || mixed_split) {
                        const bool reserve_object = mixed_split && !split_mids;
                        std::string& strict_rule = reserve_object ? object_text_rule_strict : text_rule_strict;
                        if (strict_rule.empty()) strict_rule = free_text_rule(c, form.text_end, form.param_close,
                                                                            form.param_open, form.fn_close, true, reserve_object);
                        if (strict_rule.empty()) strict_rule = reserve_object ? object_text_rule : text_rule;
                        item_strict = mixed_split
                            ? "(" + literal(form.param_open + m.first + form.param_mid_text) + " " + strict_rule + " " + literal(tclose) +
                                  " | " + literal(form.param_open + m.first + form.param_mid_value) + " " + value + " " +
                                  literal(form.param_close) + ")"
                            : literal(form.param_open + m.first + form.param_mid_text) + " " + strict_rule + " " + literal(pclose);
                    }
                    req_items_strict.push_back(item_strict);
                }
                (is_req ? req_items : opt_items).push_back(item_rule);
                all_items.push_back({m.first, item_rule, is_req});
            }
        }
        // A tool whose parameter schema is open takes parameters it does not declare, as in the JSON-schema path: one
        // with no properties, or whose additionalProperties is true or a schema.  One that declares properties and does
        // not allow more rejects them (#995).
        const JsonValue* addl = params && params->is(Type::Object) ? params->get("additionalProperties") : nullptr;
        bool extra = false, extra_raw = true, extra_split = false;
        std::string extra_value;
        if (addl && addl->is(Type::Bool)) {
            extra = addl->b;
        } else if (addl && addl->is(Type::Object)) {
            extra = true;
            extra_raw = false;
            JsonValue extra_rest;
            const JsonValue* extra_schema = addl;
            const auto* resolved = deref(params, addl);
            if (sections && is_plain_text(resolved, params)) {
                extra_raw = true;
                if (!text_value(resolved, "additionalProperties", extra_value)) return "";
            } else if (split_mids) {
                bool has_text = false;
                const bool has_rest = split_text_branches(addl, params, has_text, extra_rest);
                if (has_text && !has_rest) {
                    extra_raw = true;
                } else if (has_text && has_rest) {
                    if (sections) {
                        err = "tools: " + nm->s + ": ambiguous text and JSON additionalProperties";
                        return "";
                    }
                    extra_split = true;
                    extra_schema = &extra_rest;
                } else if (!has_rest) {
                    extra = false;
                }
            }
            if (extra && !extra_raw) {
                try {
                    SchemaDocument d = build_schema_document(*extra_schema, params);
                    mark_any_order(d);
                    extra_value = json_value(fn_id + "-extra", *d.root);
                } catch (const std::exception& e) {
                    err = "tools: " + nm->s + ".additionalProperties: " + e.what();
                    return "";
                }
                if (extra_value.empty()) {
                    err = "tools: " + nm->s + ".additionalProperties: no rule";
                    return "";
                }
            }
        } else if (addl) {
            err = "tools: " + nm->s + ": additionalProperties must be a boolean or a schema";
            return "";
        } else if (!props) {
            extra = true;               // {"type":"object"} (or no parameters at all) accepts any parameter; as in
                                        // json_schema.cpp, a "properties" key (even {}) keeps it closed
        }
        if (extra && (extra_raw || extra_split)) {
            if (text_rule.empty()) text_rule = free_text_rule(c, form.text_end, form.param_close, form.param_open, form.fn_close);
            if (extra_raw && extra_value.empty()) extra_value = text_rule;    // an untyped addition takes free text, like an untyped parameter
        }
        auto make_extra_param = [&]() {
            const std::string name = c.add_extra_parameter_name(fn_id + "-extra-name", props);
            if (extra_split) {
                return c.add_rule(fn_id + "-extra-param",
                                  literal(form.param_open) + " " + name + " (" + literal(form.param_mid_text) + " " +
                                      text_rule + " " + literal(tclose) + " | " + literal(form.param_mid_value) + " " +
                                      extra_value + " " + literal(form.param_close) + ")");
            }
            const std::string& pclose = extra_raw ? tclose : form.param_close;
            return c.add_rule(fn_id + "-extra-param",
                              literal(form.param_open) + " " + name + " " +
                                  literal(extra_raw ? form.param_mid_text : form.param_mid_value) + " " + extra_value + " " +
                                  literal(pclose));
        };
        // As llama.cpp's Qwen3-Coder parser (common/chat-peg-parser.cpp permute, parsers/qwen3-coder.cpp): the required
        // parameters in any order, each once (one rule per set still to write; past max_permute they keep the declared
        // order), then the optional ones in any order, repeatable.
        const std::string sep = form.param_sep.empty() ? "" : (literal(form.param_sep) + " ");
        std::string body;
        if (form.sorted_args && !all_items.empty()) {
            std::sort(all_items.begin(), all_items.end(), [](const ParamItem& a, const ParamItem& b) { return a.name < b.name; });
            size_t first_req = all_items.size();
            for (size_t i = 0; i < all_items.size(); ++i) {
                if (all_items[i].req) { first_req = i; break; }
            }
            if (first_req < all_items.size()) {
                for (size_t i = 0; i < first_req; ++i)
                    body += "(" + all_items[i].rule + " " + sep + ")? ";
                body += all_items[first_req].rule + " ";
                for (size_t i = first_req + 1; i < all_items.size(); ++i) {
                    if (all_items[i].req) body += sep + all_items[i].rule + " ";
                    else body += "(" + sep + all_items[i].rule + ")? ";
                }
            } else if (!form.param_sep.empty()) {
                std::vector<std::string> opts;
                for (const auto& it : all_items) opts.push_back(it.rule);
                const std::string opt_r = c.add_rule(fn_id + "-opt", join(opts, " | "));
                body = "(" + opt_r + " (" + sep + opt_r + ")*)? ";
            } else {
                for (const auto& it : all_items) body += "(" + it.rule + ")? ";
            }
            if (extra) {
                const std::string ep = make_extra_param();
                body += "(" + (first_req < all_items.size() ? sep : "") + ep + ")* ";
            }
        } else {
        const size_t n = req_items.size();
        if (n == 1 || n > opt.max_permute) {
            for (size_t i = 0; i < n; ++i) body += (i ? sep : "") + (i + 1 < n ? req_items_strict[i] : req_items[i]) + " ";
        } else if (n > 1) {
            std::vector<std::string> req_rule((size_t) 1 << n);
            for (size_t remaining = 1; remaining < ((size_t) 1 << n); ++remaining) {
                std::vector<std::string> alts;
                for (size_t i = 0; i < n; ++i) {
                    const size_t bit = (size_t) 1 << i;
                    if (!(remaining & bit)) continue;
                    alts.push_back(remaining & ~bit ? req_items_strict[i] + " " + sep + req_rule[remaining & ~bit] : req_items[i]);
                }
                req_rule[remaining] = c.add_rule(fn_id + "-req" + std::to_string(remaining), join(alts, " | "));
            }
            body = req_rule[((size_t) 1 << n) - 1] + " ";
        }
        if (sections) {
            // Each declared XML parameter maps to one argument. Keep optional ones in declaration order
            // so they occur at most once, with undeclared names allowed between them.
            const std::string extras = extra ? make_extra_param() + "* " : "";
            body += extras;
            for (const auto& item : opt_items) body += "(" + item + " " + extras + ")? ";
        } else if (extra) {
            const std::string ep = make_extra_param();
            // The optional parameters and the undeclared ones in any order, as with a separator: the undeclared name
            // excludes the declared names, so an optional parameter after an undeclared one had no rule left.
            opt_items.push_back(ep);
            if (form.param_sep.empty()) body += "(" + c.add_rule(fn_id + "-opt", join(opt_items, " | ")) + ")* ";
        } else if (!opt_items.empty() && form.param_sep.empty()) {
            body += "(" + c.add_rule(fn_id + "-opt", join(opt_items, " | ")) + ")* ";
        }
        if (!opt_items.empty() && !form.param_sep.empty()) {
            const std::string opt_r = c.add_rule(fn_id + "-opt", join(opt_items, " | "));
            if (n > 0) body += "(" + sep + opt_r + ")* ";
            else body += "(" + opt_r + " (" + sep + opt_r + ")*)? ";
        }
        }
        // A call that writes no parameter may also close as the form's template renders it (fn_close_empty), so the
        // grammar does not hold the model on a parameter line it would not write.
        std::string tail = body + literal(form.fn_close);
        const bool none_required =
            std::none_of(all_items.begin(), all_items.end(), [](const ParamItem& it) { return it.req; });
        if (!form.fn_close_empty.empty() && none_required)
            tail = "(" + literal(form.fn_close_empty) + " | " + tail + ")";
        fns.push_back(c.add_rule(fn_id, literal(form.fn_open + nm->s + form.fn_mid) + " " + tail));
        fn_names.push_back(nm->s);
    }
    const std::string one = "(" + join(fns, " | ") + ")";
    const bool shared_block = form.calls_share_block && opt.multiple_calls;
    const std::string call_rule =
        c.add_rule("call", literal(form.call_open) + " " + (shared_block ? one + " ([ \\t\\n]* " + one + ")*" : one) + " " + literal(form.call_close));
    std::string root = opt.multiple_calls && !form.calls_share_block ? call_rule + " ([ \\t\\n]* " + call_rule + ")*" : call_rule;
    const bool with_head = opt.include_head && !form.call_head.empty();
    const bool multi_msg = opt.multiple_calls && !form.call_join.empty();
    if (with_head || multi_msg) {
        // Each message-per-call tool names its recipient in the header; with_head enforces the first call's header too.
        std::vector<std::string> firsts, laters;
        for (size_t i = 0; i < fns.size(); ++i) {
            const std::string call_i = c.add_rule("call" + std::to_string(i), literal(form.call_open) + " " + fns[i] + " " + literal(form.call_close));
            firsts.push_back(with_head ? c.add_rule("first" + std::to_string(i), literal(form.call_head + fn_names[i] + form.call_join_end) + " " + call_i) : call_i);
            if (multi_msg) laters.push_back(c.add_rule("next" + std::to_string(i), literal(form.call_join + fn_names[i] + form.call_join_end) + " " + call_i));
        }
        root = "(" + join(firsts, " | ") + ")" + (multi_msg ? " (" + join(laters, " | ") + ")*" : "");
    }
    if (!opt.answer_schema.empty()) {
        c.set_excluded_string_tag("");   // answer JSON is not wrapped in a tool parameter closing tag
        JsonValue answer;
        if (!JsonReader::parse(opt.answer_schema, answer, err)) return "";
        try {
            SchemaDocument d = build_schema_document(answer);
            const std::string& header = reply_form().answer_header;
            root = "(" + root + ") | " + (header.empty() ? "" : literal(header) + " ") + c.add_schema("answer", *d.root);
        } catch (const std::exception& e) {
            err = std::string("schema: ") + e.what();
            return "";
        }
    }
    c.add_rule("root", root);
    try {
        c.check_errors();
    } catch (const std::exception& e) {
        err = std::string("tools: ") + e.what();
        return "";
    }
    return c.format_grammar();
}

}  // namespace basalt::program::grammar
