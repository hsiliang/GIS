"""Small JSON Schema validator (no extra dependency).

Supports only the keywords listed in SUPPORTED. A schema that uses any other
keyword is rejected, so a rule can never be skipped without notice.
"""
import re
from pathlib import Path

from .atomic import read_json

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "schemas"
ANNOTATIONS = {"$schema", "$id", "$defs", "title", "description"}
SUPPORTED = ANNOTATIONS | {
    "$ref", "type", "enum", "const", "pattern", "required", "properties", "additionalProperties",
    "items", "minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum", "minLength",
}
TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
}


class SchemaError(ValueError):
    pass


def load_schema(name):
    return read_json(SCHEMA_DIR / f"{name}.schema.json")


def errors(value, schema, root=None, path="$"):
    """Return a list of 'path: problem' strings. Values are not echoed (they may be private)."""
    root = schema if root is None else root
    unknown = set(schema) - SUPPORTED
    if unknown:
        raise SchemaError(f"unsupported schema keywords at {path}: {sorted(unknown)}")
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            raise SchemaError(f"unsupported $ref {ref}")
        return errors(value, root["$defs"][ref.removeprefix("#/$defs/")], root, path)
    out = []
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(TYPES[k](value) for k in kinds):
            return [f"{path}: expected {'/'.join(kinds)}"]
    if "enum" in schema and value not in schema["enum"]:
        out.append(f"{path}: not one of the allowed values")
    if "const" in schema and value != schema["const"]:
        out.append(f"{path}: not the required constant")
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            out.append(f"{path}: does not match the required pattern")
        if len(value) < schema.get("minLength", 0):
            out.append(f"{path}: too short")
    if TYPES["number"](value):
        if "minimum" in schema and value < schema["minimum"]:
            out.append(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            out.append(f"{path}: above maximum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            out.append(f"{path}: must be greater than the limit")
    if isinstance(value, dict):
        out += [f"{path}.{k}: missing" for k in schema.get("required", []) if k not in value]
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                out += errors(v, props[k], root, f"{path}.{k}")
            elif extra is False:
                out.append(f"{path}.{k}: unknown field")
            elif isinstance(extra, dict):
                out += errors(v, extra, root, f"{path}.{k}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", len(value)):
            out.append(f"{path}: wrong number of items")
        if "items" in schema:
            for i, v in enumerate(value):
                out += errors(v, schema["items"], root, f"{path}[{i}]")
    return out


def validate(value, name):
    found = errors(value, load_schema(name))
    if found:
        raise SchemaError(f"{name}: {len(found)} problem(s): " + "; ".join(found[:10]))
    return value
