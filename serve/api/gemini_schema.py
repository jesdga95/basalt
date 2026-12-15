"""Gemini's `Schema` (generationConfig.responseSchema, a function's parameters) as the JSON Schema the engine's grammar
takes: lowercase type names, `nullable` as "null" among the types, `propertyOrdering` as the order of the properties.
responseJsonSchema is already a JSON Schema and is not converted."""
from __future__ import annotations

TYPES = {"STRING": "string", "NUMBER": "number", "INTEGER": "integer", "BOOLEAN": "boolean", "ARRAY": "array",
         "OBJECT": "object", "NULL": "null"}
COPIED = ("format", "description", "title", "default", "example", "examples", "deprecated", "const",
          "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
          "pattern", "minItems", "maxItems", "uniqueItems", "minProperties", "maxProperties", "additionalProperties",
          "propertyNames", "patternProperties", "if", "then", "else", "allOf", "oneOf", "not")


def is_gemini_schema(value) -> bool:
    """True when `value` is written as a Gemini Schema (an uppercase TYPE), not as the JSON Schema it resembles."""
    kind = value.get("type") if isinstance(value, dict) else None
    upper = isinstance(kind, str) and kind.upper() in TYPES and kind != kind.lower()
    return upper or (isinstance(value, dict) and isinstance(value.get("propertyOrdering"), list))


def json_schema(schema, where: str) -> dict:
    """A Gemini Schema as JSON Schema. ValueError naming `where` for what is not a schema."""
    return _node(schema, where)


def _node(value, where: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a schema object, not {type(value).__name__}")
    out: dict = {}
    kind = value.get("type")
    if kind is not None:
        if isinstance(kind, list):                       # the SDK's typed pydantic may send a list of FormatEnum
            kind = kind[0] if kind else None
        if not isinstance(kind, str) or kind.upper() not in TYPES:
            raise ValueError(f"{where}.type: STRING, NUMBER, INTEGER, BOOLEAN, ARRAY, OBJECT or NULL, not {kind!r}")
        types = [TYPES[kind.upper()]]
        if value.get("nullable") is True and types != ["null"]:
            types.append("null")
        out["type"] = types[0] if len(types) == 1 else types
    elif value.get("nullable") is True:
        out["type"] = ["null"]
    elif "properties" in value or "required" in value:
        out["type"] = "object"
    elif "items" in value:
        out["type"] = "array"
    for key in COPIED:
        if key in value:
            out[key] = value[key]
    if "enum" in value:
        enum = value["enum"]
        if not isinstance(enum, list) or not enum:
            raise ValueError(f"{where}.enum: a non-empty list of values")
        out["enum"] = enum
    if "anyOf" in value:
        variants = value["anyOf"]
        if not isinstance(variants, list) or not variants or not all(isinstance(v, dict) for v in variants):
            raise ValueError(f"{where}.anyOf: a non-empty list of schema objects")
        out["anyOf"] = [_node(v, f"{where}.anyOf[{i}]") for i, v in enumerate(variants)]
    if "items" in value:
        items = value["items"]
        if isinstance(items, list):                      # a fixed-length array
            out["prefixItems"] = [_node(v, f"{where}.items[{i}]") for i, v in enumerate(items)]
        else:
            out["items"] = _node(items, f"{where}.items")
    if "properties" in value or "required" in value:
        props = value.get("properties") or {}
        if not isinstance(props, dict):
            raise ValueError(f"{where}.properties must be an object")
        names = list(props)
        ordering = [n for n in value.get("propertyOrdering") or [] if isinstance(n, str)]
        names = [n for n in ordering if n in props] + [n for n in names if n not in ordering]
        out["properties"] = {n: _node(props[n], f"{where}.properties.{n}") for n in names}
        required = value.get("required") or []
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise ValueError(f"{where}.required: a list of property names")
        missing = [r for r in required if r not in props]
        if missing:
            raise ValueError(f"{where}.required names properties that are not defined: {', '.join(missing)}")
        if required:
            out["required"] = required
    for defs in ("defs", "$defs", "definitions"):
        if defs in value:
            body = value[defs]
            if not isinstance(body, dict):
                raise ValueError(f"{where}.{defs} must be an object of named schemas")
            keep = "$defs" if defs == "$defs" else defs
            out[keep] = {n: _node(body[n], f"{where}.{defs}.{n}") for n in body}
    if "$ref" in value and isinstance(value["$ref"], str):
        out["$ref"] = value["$ref"]
    return out
