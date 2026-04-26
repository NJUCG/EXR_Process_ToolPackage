from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Set


TEMPLATE_PATTERN = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\}\}")


@dataclass(frozen=True)
class TemplatePreview:
    rendered: Any
    used_variables: Set[str] = field(default_factory=set)
    missing_variables: Set[str] = field(default_factory=set)


class TemplateResolutionError(ValueError):
    pass


def collect_template_variables(value: Any) -> Set[str]:
    found: Set[str] = set()
    if isinstance(value, str):
        found.update(match.group(1) for match in TEMPLATE_PATTERN.finditer(value))
        return found
    if isinstance(value, Mapping):
        for item in value.values():
            found.update(collect_template_variables(item))
        return found
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray)):
        for item in value:
            found.update(collect_template_variables(item))
    return found


def resolve_variable(name: str, variables: Mapping[str, Any]) -> Any:
    current: Any = variables
    for part in name.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
            continue
        raise TemplateResolutionError(f"未找到模板变量: {name}")
    return current


def render_string(template: str, variables: Mapping[str, Any], *, strict: bool = True) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        try:
            value = resolve_variable(key, variables)
        except TemplateResolutionError:
            if strict:
                raise
            return match.group(0)
        return str(value)

    return TEMPLATE_PATTERN.sub(replace, template)


def render_string_or_value(template: str, variables: Mapping[str, Any], *, strict: bool = True) -> Any:
    match = TEMPLATE_PATTERN.fullmatch(template.strip())
    if match:
        try:
            return resolve_variable(match.group(1), variables)
        except TemplateResolutionError:
            if strict:
                raise
    return render_string(template, variables, strict=strict)


def render_object(value: Any, variables: Mapping[str, Any], *, strict: bool = True) -> Any:
    if isinstance(value, str):
        return render_string_or_value(value, variables, strict=strict)
    if isinstance(value, dict):
        return {key: render_object(item, variables, strict=strict) for key, item in value.items()}
    if isinstance(value, list):
        return [render_object(item, variables, strict=strict) for item in value]
    return value


def preview_render(value: Any, variables: Mapping[str, Any]) -> TemplatePreview:
    used = collect_template_variables(value)
    missing: Set[str] = set()
    for name in used:
        try:
            resolve_variable(name, variables)
        except TemplateResolutionError:
            missing.add(name)
    rendered = render_object(value, variables, strict=False)
    return TemplatePreview(rendered=rendered, used_variables=used, missing_variables=missing)


def merge_variable_values(
    defaults: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    merged = dict(defaults)
    merged.update(dict(overrides or {}))
    return merged


def resolve_variable_defaults(
    definitions: Mapping[str, Any],
    builtins: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    values: Dict[str, Any] = dict(builtins)
    for key, definition in definitions.items():
        if isinstance(definition, Mapping) and "default" in definition:
            values[key] = definition["default"]
        else:
            values[key] = definition
    values.update(dict(overrides or {}))

    for _ in range(5):
        updated = False
        for key, value in list(values.items()):
            rendered = render_object(value, values, strict=False)
            if rendered != value:
                values[key] = rendered
                updated = True
        if not updated:
            break
    return values