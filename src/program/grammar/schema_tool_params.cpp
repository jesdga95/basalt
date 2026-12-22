// src/program/grammar/schema_tool_params.cpp - tool parameter references, object variants, and text vs JSON values.
#include "schema_tool_params.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

#include "schema_internal.hpp"

namespace basalt::program::grammar::tool_params {

using Type = JsonValue::Type;

// Follows local $ref links ("#/a/b") to the schema they name; null if one does not resolve.
const JsonValue* deref(const JsonValue* root, const JsonValue* s) {
    for (int guard = 0; s && s->is(Type::Object) && guard < 32; ++guard) {
        const JsonValue* r = s->get("$ref");
        if (!r || !r->is(Type::String)) break;
        if (r->s.compare(0, 2, "#/") != 0 || !root) return nullptr;
        const JsonValue* cur = root;
        size_t pos = 2;
        while (cur && pos <= r->s.size()) {
            size_t e = r->s.find('/', pos);
            std::string_view raw = std::string_view(r->s).substr(pos, e == std::string::npos ? std::string::npos : e - pos);
            std::string part;
            if (!json_pointer_unescape(raw, part)) {
                cur = nullptr;
                break;
            }
            if (cur->is(Type::Object)) {
                cur = cur->get(part);
            } else if (cur->is(Type::Array)) {
                size_t idx = 0;
                cur = json_pointer_index(part, cur->items.size(), idx) ? &cur->items[idx] : nullptr;
            } else {
                cur = nullptr;
            }
            if (e == std::string::npos) break;
            pos = e + 1;
        }
        s = cur;
    }
    if (s && s->is(Type::Object)) {
        if (const JsonValue* r = s->get("$ref"); r && r->is(Type::String)) return nullptr;
    }
    return s;
}

// A client may send a schema whose $ref names a $defs entry it dropped (some clients forward properties but not
// $defs). The reference cannot resolve; `true` (the empty schema) stands in for it so the tool stays callable,
// while every other parameter keeps its constraints.
void replace_dangling_refs(JsonValue& node, const JsonValue& root) {
    if (node.is(Type::Object)) {
        const JsonValue* ref = node.get("$ref");
        if (ref && ref->is(Type::String) && !deref(&root, &node)) {
            node = JsonValue();
            node.type = Type::Bool;
            node.b = true;
            return;
        }
        for (auto& m : node.members) replace_dangling_refs(m.second, root);
    } else if (node.is(Type::Array)) {
        for (JsonValue& v : node.items) replace_dangling_refs(v, root);
    }
}

JsonValue json_string(const std::string& text) {
    JsonValue v;
    v.type = Type::String;
    v.s = text;
    return v;
}

namespace {

// The object variants of a oneOf/anyOf union, nested unions flattened.
void collect_variants(const JsonValue* root, const JsonValue* s, std::vector<const JsonValue*>& out, int depth) {
    s = deref(root, s);
    if (!s || !s->is(Type::Object) || depth > 8) return;
    bool is_union = false;
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = s->get(k); u && u->is(Type::Array)) {
            is_union = true;
            for (const JsonValue& alt : u->items) collect_variants(root, &alt, out, depth + 1);
        }
    }
    const JsonValue* p = s->get("properties");
    if (!is_union && p && p->is(Type::Object)) out.push_back(s);
}

bool string_enum(const JsonValue& s) {
    const JsonValue* e = s.is(Type::Object) ? s.get("enum") : nullptr;
    return e && e->is(Type::Array) &&
           std::all_of(e->items.begin(), e->items.end(), [](const JsonValue& v) { return v.is(Type::String); });
}

// Two schemas for one property name in different variants: string enums are united, anything else becomes an anyOf.
JsonValue merge_property(const JsonValue& cur, const JsonValue& add) {
    if (cur.dump() == add.dump()) return cur;
    if (string_enum(cur) && string_enum(add)) {
        JsonValue merged = cur;
        JsonValue en = *cur.get("enum");
        for (const JsonValue& e : add.get("enum")->items) {
            auto same = [&](const JsonValue& x) { return x.s == e.s; };
            if (std::none_of(en.items.begin(), en.items.end(), same)) en.items.push_back(e);
        }
        merged.set("enum", en);
        return merged;
    }
    JsonValue alts;
    alts.type = Type::Array;
    const JsonValue* any = cur.get("anyOf");
    if (any && any->is(Type::Array) && cur.members.size() == 1) alts = *any;
    else alts.items.push_back(cur);
    auto same = [&](const JsonValue& x) { return x.dump() == add.dump(); };
    if (std::none_of(alts.items.begin(), alts.items.end(), same)) alts.items.push_back(add);
    JsonValue merged;
    merged.type = Type::Object;
    merged.set("anyOf", alts);
    return merged;
}

// One branch of an anyOf/oneOf/allOf: a plain string (type "string" or a list of string and null, no enum/const/
// structure) or null. `has_text` is set when it can be text.
bool plain_text_branch(const JsonValue* b, bool& has_text) {
    if (!b || !b->is(Type::Object)) return false;
    for (const char* k : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
        if (b->get(k)) return false;
    const JsonValue* t = b->get("type");
    if (!t) return false;
    if (t->is(Type::String)) {
        if (t->s == "string") has_text = true;
        return t->s == "string" || t->s == "null";
    }
    if (!t->is(Type::Array)) return false;
    for (const JsonValue& v : t->items) {
        if (!v.is(Type::String) || (v.s != "string" && v.s != "null")) return false;
        if (v.s == "string") has_text = true;
    }
    return true;
}

// An allOf whose every branch only checks a string ({"allOf":[{"pattern":"^[a-z]+$"},{"maxLength":300}]}). A string
// under it takes raw text like a plain string, which leaves these checks to the client too. Any other key in a branch
// (const, enum, a bound on a number) keeps the string a JSON value.
bool string_checks(const JsonValue* all) {
    if (!all || !all->is(Type::Array) || all->items.empty()) return false;
    for (const JsonValue& b : all->items) {
        if (!b.is(Type::Object)) return false;
        for (const auto& m : b.members)
            if (m.first != "pattern" && m.first != "minLength" && m.first != "maxLength" && m.first != "format" &&
                m.first != "title" && m.first != "description" &&
                !(m.first == "type" && m.second.is(Type::String) && m.second.s == "string"))
                return false;
    }
    return true;
}

bool split_text_branches(const JsonValue* node, const JsonValue* root, bool& has_text, JsonValue& out,
                         std::set<const JsonValue*>& visiting, int depth) {
    if (!node) return false;
    if (node->is(Type::Bool)) {
        if (!node->b) return false;
        out = *node;
        return true;
    }
    if (!node->is(Type::Object) || depth > 16 || !visiting.insert(node).second) {
        out = *node;
        return true;
    }
    struct Guard {
        std::set<const JsonValue*>& s;
        const JsonValue* p;
        ~Guard() { s.erase(p); }
    } guard{visiting, node};

    if (const JsonValue* ref = node->get("$ref"); ref && ref->is(Type::String)) {
        const JsonValue* target = deref(root, node);
        if (!target) {
            out = *node;
            return true;
        }
        bool sub_text = false;
        JsonValue sub_out;
        const bool sub_rest = split_text_branches(target, root, sub_text, sub_out, visiting, depth + 1);
        if (!sub_text) {
            out = *node;   // keep original $ref untouched (preserves recursive $refs)
            return sub_rest;
        }
        has_text = true;
        if (!sub_rest) return false;
        out = std::move(sub_out);
        return true;
    }

    // A string under an allOf of string checks is text at the top of a parameter. Inside a union it stays a JSON value,
    // as the parser decodes that branch.
    const JsonValue* all = node->get("allOf");
    const bool has_struct = node->get("enum") || node->get("const") || node->get("anyOf") || node->get("oneOf") ||
                            (all && !(depth == 0 && string_checks(all))) || node->get("properties") ||
                            node->get("items");
    if (const JsonValue* ty = node->get("type")) {
        if (ty->is(Type::String)) {
            if (ty->s == "string" && !has_struct) {
                has_text = true;
                return false;
            }
            out = *node;
            return true;
        }
        if (ty->is(Type::Array) && !node->get("enum") && !node->get("const") && !node->get("anyOf") &&
            !node->get("oneOf") && !node->get("allOf")) {
            bool found_str = false;
            std::vector<JsonValue> rest_types;
            for (const JsonValue& v : ty->items) {
                if (v.is(Type::String) && v.s == "string") found_str = true;
                else rest_types.push_back(v);
            }
            if (!found_str) {
                out = *node;
                return true;
            }
            has_text = true;
            if (rest_types.empty()) return false;
            out = *node;
            if (rest_types.size() == 1) {
                out.set("type", std::move(rest_types[0]));
            } else {
                JsonValue arr;
                arr.type = Type::Array;
                arr.items = std::move(rest_types);
                out.set("type", std::move(arr));
            }
            return true;
        }
        out = *node;
        return true;
    }

    if (!node->get("enum") && !node->get("const") && !node->get("properties") && !node->get("items")) {
        // Match json_schema.cpp precedence: oneOf before anyOf, then single-branch allOf wrapper.
        for (const char* k : {"oneOf", "anyOf"}) {
            const JsonValue* u = node->get(k);
            if (!u || !u->is(Type::Array) || u->items.empty()) continue;
            bool any_text = false;
            std::vector<JsonValue> kept;
            for (const JsonValue& b : u->items) {
                JsonValue branch_out;
                if (split_text_branches(&b, root, any_text, branch_out, visiting, depth + 1))
                    kept.push_back(std::move(branch_out));
            }
            if (any_text) has_text = true;
            if (kept.empty()) return false;
            if (kept.size() == 1) {
                out = std::move(kept[0]);
                return true;
            }
            out = *node;
            JsonValue arr;
            arr.type = Type::Array;
            arr.items = std::move(kept);
            out.set(k, std::move(arr));
            return true;
        }
        if (const JsonValue* a = node->get("allOf"); a && a->is(Type::Array) && a->items.size() == 1) {
            return split_text_branches(&a->items[0], root, has_text, out, visiting, depth + 1);
        }
    }

    out = *node;
    return true;
}

}  // namespace

// Parameters sent as a union of objects ({"properties": {}, "oneOf": [...]}, as zod-generated tools do) become one
// object: every property of every variant, and required only what every variant requires (the client still checks
// the variant). False when the parameters are not such a union.
bool flatten_union(const JsonValue* params, JsonValue& out) {
    if (!params || !params->is(Type::Object)) return false;
    if (const JsonValue* p = params->get("properties"); p && p->is(Type::Object) && !p->members.empty()) return false;
    std::vector<const JsonValue*> variants;
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = params->get(k); u && u->is(Type::Array))
            for (const JsonValue& alt : u->items) collect_variants(params, &alt, variants, 0);
    }
    if (variants.empty()) return false;

    JsonValue props;
    props.type = Type::Object;
    std::map<std::string, size_t> required_by;   // property -> number of variants that require it
    for (const JsonValue* v : variants) {
        for (const auto& m : v->get("properties")->members) {
            const JsonValue* r = deref(params, &m.second);
            JsonValue value;
            if (r) value = *r;
            else value.type = Type::Object;
            const JsonValue* cur = props.get(m.first);
            props.set(m.first, cur ? merge_property(*cur, value) : value);
        }
        if (const JsonValue* req = v->get("required"); req && req->is(Type::Array)) {
            for (const JsonValue& n : req->items)
                if (n.is(Type::String)) ++required_by[n.s];
        }
    }

    JsonValue required;
    required.type = Type::Array;
    for (const auto& m : props.members) {
        auto it = required_by.find(m.first);
        if (it != required_by.end() && it->second == variants.size()) required.items.push_back(json_string(m.first));
    }
    out = JsonValue();
    out.type = Type::Object;
    out.set("type", json_string("object"));
    out.set("properties", props);
    out.set("required", required);
    for (const char* k : {"$defs", "definitions"})
        if (const JsonValue* d = params->get(k)) out.set(k, *d);
    return true;
}

// True when the schema is a type that is raw text in a parameter: "string", or a type list naming "string".
bool is_text_type(const JsonValue& t) {
    if (t.is(Type::String)) return t.s == "string";
    return t.is(Type::Array) && std::any_of(t.items.begin(), t.items.end(),
                                            [](const JsonValue& v) { return v.is(Type::String) && v.s == "string"; });
}

// A parameter written as anyOf/oneOf (or a one-branch allOf) whose every branch is a plain string or null, with at
// least one string: it takes raw text like a string, and `null` is just text it may write.
bool text_union(const JsonValue* ps, const JsonValue* root) {
    if (!ps || !ps->is(Type::Object) || ps->get("type") || ps->get("enum") || ps->get("const") ||
        ps->get("properties") || ps->get("items"))
        return false;
    const JsonValue* u = nullptr;
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        if (const JsonValue* v = ps->get(k)) {
            if (u || !v->is(Type::Array) || v->items.empty()) return false;
            if (k[0] == 'a' && k[1] == 'l' && v->items.size() != 1) return false;
            u = v;
        }
    }
    if (!u) return false;
    bool has_text = false;
    for (const JsonValue& b : u->items)
        if (!plain_text_branch(deref(root, &b), has_text)) return false;
    return has_text;
}

bool is_plain_text(const JsonValue* ps, const JsonValue* root) {
    bool has_text = false;
    return (plain_text_branch(ps, has_text) && has_text) || text_union(ps, root);
}

// A union whose every branch is only a type ({"anyOf":[{"type":"number"},{"type":"string"}]}) is the type list it
// spells (["number","string"]), and takes raw text like that list (is_text_type) when one of its types is "string".
// Clients that cannot send type arrays write every type list this way. Any other key in a branch (enum, items, a
// bound) keeps the union a JSON value. The parser decodes the raw text as JSON when it parses.
bool bare_type_union(const JsonValue* ps, const JsonValue* root) {
    if (!ps || !ps->is(Type::Object) || ps->get("type") || ps->get("enum") || ps->get("const") ||
        ps->get("properties") || ps->get("items") || ps->get("allOf"))
        return false;
    const JsonValue* one = ps->get("oneOf");
    const JsonValue* any = ps->get("anyOf");
    if ((one != nullptr) == (any != nullptr)) return false;
    const JsonValue* u = one ? one : any;
    if (!u->is(Type::Array) || u->items.empty()) return false;
    bool has_text = false;
    for (const JsonValue& item : u->items) {
        const JsonValue* b = deref(root, &item);
        if (!b || !b->is(Type::Object)) return false;
        for (const auto& m : b->members)
            if (m.first != "type" && m.first != "title" && m.first != "description") return false;
        const JsonValue* t = b->get("type");
        if (!t) return false;
        if (t->is(Type::String)) {
            if (t->s == "string") has_text = true;
        } else if (t->is(Type::Array) && !t->items.empty()) {
            for (const JsonValue& v : t->items) {
                if (!v.is(Type::String)) return false;
                if (v.s == "string") has_text = true;
            }
        } else {
            return false;
        }
    }
    return has_text;
}

// All remaining JSON alternatives of a string-or-object parameter must be objects: a single opener
// can distinguish an object from the free text without making numeric or array unions ambiguous.
bool only_objects(const JsonValue* ps, const JsonValue* root, int depth) {
    ps = deref(root, ps);
    if (!ps || !ps->is(Type::Object) || depth > 16) return false;
    const JsonValue* t = ps->get("type");
    if (t) return t->is(Type::String) && t->s == "object";
    for (const char* k : {"oneOf", "anyOf"}) {
        if (const JsonValue* u = ps->get(k)) {
            return u->is(Type::Array) && !u->items.empty() &&
                   std::all_of(u->items.begin(), u->items.end(), [&](const JsonValue& b) {
                       return only_objects(&b, root, depth + 1);
                   });
        }
    }
    return false;
}

// A union of finite string literal branches takes the same raw form as an all-string enum.
std::vector<std::string> string_choice_union(const JsonValue& schema) {
    const JsonValue* one = schema.get("oneOf");
    const JsonValue* any = schema.get("anyOf");
    if ((one != nullptr) == (any != nullptr)) return {};
    const JsonValue* branches = one ? one : any;
    if (!branches->is(Type::Array) || branches->items.empty()) return {};
    for (const auto& m : schema.members)
        if (m.first != "oneOf" && m.first != "anyOf" && m.first != "title" && m.first != "description") return {};

    std::set<std::string> seen;
    std::vector<std::string> choices;
    for (const JsonValue& branch : branches->items) {
        if (!branch.is(Type::Object)) return {};
        for (const auto& m : branch.members)
            if (m.first != "type" && m.first != "enum" && m.first != "const" &&
                m.first != "title" && m.first != "description") return {};
        const JsonValue* type = branch.get("type");
        if (type && (!type->is(Type::String) || type->s != "string")) return {};
        const JsonValue* en = branch.get("enum");
        const JsonValue* cn = branch.get("const");
        if ((en != nullptr) == (cn != nullptr) || (en && (!en->is(Type::Array) || en->items.empty()))) return {};
        auto add = [&](const JsonValue& v) {
            // Keep choices that need escaping out of the raw parameter form.
            if (!v.is(Type::String) || v.s.empty() || std::any_of(v.s.begin(), v.s.end(), [](unsigned char c) {
                    return c < ' ' || c == 127 || c == '<';
                })) return false;
            if (!seen.insert(v.s).second) return !one;
            choices.push_back(v.s);
            return true;
        };
        if (en) {
            for (const JsonValue& v : en->items)
                if (!add(v)) return {};
        } else if (!add(*cn)) {
            return {};
        }
    }
    return choices;
}

bool split_text_branches(const JsonValue* node, const JsonValue* root, bool& has_text, JsonValue& out) {
    std::set<const JsonValue*> visiting;
    return split_text_branches(node, root, has_text, out, visiting, 0);
}

}  // namespace basalt::program::grammar::tool_params
