// src/program/grammar/schema_tool_params.hpp - private schema helpers for the tool-call grammar builder.
#pragma once

#include "json_value.hpp"

namespace basalt::program::grammar::tool_params {

JsonValue json_string(const std::string& text);
const JsonValue* deref(const JsonValue* root, const JsonValue* s);
void replace_dangling_refs(JsonValue& node, const JsonValue& root);
bool flatten_union(const JsonValue* params, JsonValue& out);

bool is_text_type(const JsonValue& t);
bool is_plain_text(const JsonValue* ps, const JsonValue* root);
bool text_union(const JsonValue* ps, const JsonValue* root);
bool bare_type_union(const JsonValue* ps, const JsonValue* root);
bool only_objects(const JsonValue* ps, const JsonValue* root, int depth = 0);
std::vector<std::string> string_choice_union(const JsonValue& schema);

// Splits plain-string branches out of a parameter schema for tool forms whose text and JSON delimiters differ.
// Sets `has_text` when at least one unconstrained string branch is found, and returns true with `out` holding
// the remaining non-text JSON branches (false when no JSON branch remains).
bool split_text_branches(const JsonValue* node, const JsonValue* root, bool& has_text, JsonValue& out);

}  // namespace basalt::program::grammar::tool_params
