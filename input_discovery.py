from __future__ import annotations

import fnmatch
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

FRAME_PATTERN = re.compile(r"(\d+)\.[^.]+$")


@dataclass(frozen=True)
class DiscoveredSequence:
    name: str
    path: str
    file_count: int = 0
    frame_count: int = 0


@dataclass(frozen=True)
class SequencePair:
    target_sequence: str
    overlay_sequence: str
    output_sequence_name: str
    target_start_frame: int = 0
    overlay_start_frame: int = 0
    target_frame_step: int = 2
    overlay_frame_step: int = 1
    missing_behavior: str = "skip"
    frame_limit: Optional[int] = None
    buffer_mappings: List[Dict[str, str | None]] = field(default_factory=list)


def split_names(raw: object) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        values = re.split(r"[\n,;]+", raw)
    elif isinstance(raw, Iterable):
        values = [str(item) for item in raw]
    else:
        values = [str(raw)]
    return [value.strip() for value in values if value and value.strip()]


def normalize_suffixes(raw: object) -> Optional[List[str]]:
    suffixes = split_names(raw)
    return suffixes or None


def filter_names(
    names: Sequence[str],
    *,
    suffixes: Optional[Sequence[str]] = None,
    include: str = "",
    exclude: str = "",
) -> List[str]:
    selected = list(names)
    if suffixes:
        selected = [name for name in selected if any(name.endswith(suffix) for suffix in suffixes)]
    include = include.strip()
    if include:
        selected = [name for name in selected if fnmatch.fnmatch(name, include) or include in name]
    exclude = exclude.strip()
    if exclude:
        selected = [name for name in selected if not (fnmatch.fnmatch(name, exclude) or exclude in name)]
    return selected


def group_files_by_frame(file_names: Sequence[str]) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for file_name in file_names:
        match = FRAME_PATTERN.search(file_name)
        if match:
            groups.setdefault(match.group(1), []).append(file_name)
    return groups


def sort_frame_ids(frame_ids: Iterable[str]) -> List[str]:
    return sorted(frame_ids, key=lambda value: int(value))


def find_buffer(files: Sequence[str], keyword: str, sequence_name: str = "") -> Optional[str]:
    normalized_keyword = keyword.strip()
    if not normalized_keyword:
        return None
    if sequence_name:
        for pattern in (f"{sequence_name}{normalized_keyword}", f"{sequence_name}_{normalized_keyword}"):
            found = next((file_name for file_name in files if pattern in file_name), None)
            if found:
                return found
    return next((file_name for file_name in files if normalized_keyword in file_name), None)


def select_group_file(files: Sequence[str], keyword: Optional[str], sequence_name: str = "") -> Optional[str]:
    normalized_keyword = (keyword or "").strip()
    if normalized_keyword:
        return find_buffer(files, normalized_keyword, sequence_name)
    if len(files) == 1:
        return files[0]
    return None


def discover_sequences(
    input_root: str | Path,
    *,
    suffixes: Optional[Sequence[str]] = None,
    include: str = "",
    exclude: str = "",
    include_root_when_no_children: bool = True,
    count_files: bool = True,
) -> List[DiscoveredSequence]:
    root = Path(input_root)
    if not root.is_dir():
        raise ValueError(f"输入路径不存在或不是目录: {root}")

    child_names = sorted(child.name for child in root.iterdir() if child.is_dir())
    if not child_names:
        if not include_root_when_no_children:
            return []
        return [_make_sequence("", root, count_files)]

    selected_names = filter_names(child_names, suffixes=suffixes, include=include, exclude=exclude)
    return [_make_sequence(name, root / name, count_files) for name in selected_names]


def _make_sequence(name: str, path: Path, count_files: bool) -> DiscoveredSequence:
    if not count_files:
        return DiscoveredSequence(name=name, path=str(path))
    files = [child.name for child in path.iterdir() if child.is_file() and child.suffix.lower() == ".exr"] if path.is_dir() else []
    return DiscoveredSequence(name=name, path=str(path), file_count=len(files), frame_count=len(group_files_by_frame(files)))


def sequence_lookup(sequences: Iterable[DiscoveredSequence | Mapping[str, object] | Sequence[str]]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for item in sequences:
        if isinstance(item, DiscoveredSequence):
            if item.name:
                lookup[item.name] = item.path
            continue
        if isinstance(item, Mapping):
            name = str(item.get("name", "")).strip()
            path = str(item.get("path", "")).strip()
            if name and path:
                lookup[name] = path
            continue
        values = list(item)
        if len(values) >= 2 and str(values[0]).strip():
            lookup[str(values[0])] = str(values[1])
    return lookup


def build_sequence_pairs(
    sequences: Iterable[DiscoveredSequence | Mapping[str, object] | Sequence[str]],
    *,
    target_suffix: str = "_60",
    overlay_suffix: str = "_30",
    output_template: str = "{{scene}}_merge60with30",
    target_frame_step: int = 2,
    overlay_frame_step: int = 1,
    target_start_frame: int = 0,
    overlay_start_frame: int = 0,
    missing_behavior: str = "skip",
    buffer_mappings: Optional[List[Dict[str, str | None]]] = None,
) -> List[SequencePair]:
    lookup = sequence_lookup(sequences)
    overlay_by_scene: Dict[str, str] = {}
    for name in lookup:
        if name.endswith(overlay_suffix):
            overlay_by_scene[name[: -len(overlay_suffix)]] = name

    pairs: List[SequencePair] = []
    for target_name in sorted(lookup):
        if not target_name.endswith(target_suffix):
            continue
        scene = target_name[: -len(target_suffix)]
        overlay_name = overlay_by_scene.get(scene)
        if not overlay_name:
            continue
        output_name = output_template.replace("{{scene}}", scene).replace("{{target}}", target_name).replace("{{overlay}}", overlay_name)
        pairs.append(
            SequencePair(
                target_sequence=target_name,
                overlay_sequence=overlay_name,
                output_sequence_name=output_name,
                target_start_frame=target_start_frame,
                overlay_start_frame=overlay_start_frame,
                target_frame_step=target_frame_step,
                overlay_frame_step=overlay_frame_step,
                missing_behavior=missing_behavior,
                buffer_mappings=list(buffer_mappings or [{"target_keyword": "PreTonemapHDRColor", "overlay_keyword": "Color", "output_suffix": "Color"}]),
            )
        )
    return pairs


def to_plain_sequence(sequence: DiscoveredSequence) -> Dict[str, object]:
    return {
        "name": sequence.name,
        "path": sequence.path,
        "file_count": sequence.file_count,
        "frame_count": sequence.frame_count,
    }


def to_plain_pair(pair: SequencePair) -> Dict[str, object]:
    return {
        "target_sequence": pair.target_sequence,
        "overlay_sequence": pair.overlay_sequence,
        "output_sequence_name": pair.output_sequence_name,
        "target_start_frame": pair.target_start_frame,
        "overlay_start_frame": pair.overlay_start_frame,
        "target_frame_step": pair.target_frame_step,
        "overlay_frame_step": pair.overlay_frame_step,
        "missing_behavior": pair.missing_behavior,
        "frame_limit": pair.frame_limit,
        "buffer_mappings": pair.buffer_mappings,
    }
