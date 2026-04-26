from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from fnmatch import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from .contracts import (
    ArtifactRef,
    InputSpec,
    MutationMode,
    OutputSpec,
    ParamSpec,
    ParamType,
    ResourceKind,
    ResourceRef,
    SideEffect,
    TaskResult,
    UiControl,
    UiGroup,
    to_plain_data,
)

try:
    from process_exr.input_discovery import (
        build_sequence_pairs,
        discover_sequences as discover_input_sequences,
        group_files_by_frame,
        select_group_file,
        split_names,
        to_plain_pair,
        to_plain_sequence,
    )
except ModuleNotFoundError:
    from input_discovery import (
        build_sequence_pairs,
        discover_sequences as discover_input_sequences,
        group_files_by_frame,
        select_group_file,
        split_names,
        to_plain_pair,
        to_plain_sequence,
    )


PROCESS_EXR_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROCESS_EXR_DIR.parent
DEFAULT_RUN_ROOT = PROCESS_EXR_DIR / "output" / "workbench_runs"


def default_process_exr_path(*parts: str) -> str:
    return str((PROCESS_EXR_DIR.joinpath(*parts)).resolve())


DEFAULT_INPUT_DIR = default_process_exr_path("input")
DEFAULT_OUTPUT_DIR = default_process_exr_path("output")
DEFAULT_INPUT_MERGE_DIR = default_process_exr_path("input", "merge60with30")
DEFAULT_OUTPUT_TOWN_DIR = default_process_exr_path("output", "Town")
DEFAULT_OUTPUT_TONEMAP_DIR = default_process_exr_path("output", "tonemap")
DEFAULT_OUTPUT_ERRORMAP_DIR = default_process_exr_path("output", "errormap")
DEFAULT_OUTPUT_CHECK_REPORTS_DIR = default_process_exr_path("output", "check_reports")
DEFAULT_SHADOWMAP_DILATE_FILE = default_process_exr_path("output", "shadowmap", "dilate.exr")
DEFAULT_SHADOWMAP_DIFF_FILE = default_process_exr_path("output", "shadowmap", "diff.exr")


@dataclass(frozen=True)
class ServiceDefinition:
    service_type: str
    label: str
    description: str
    category: str
    mutation_mode: MutationMode
    node_kind: str = "process"
    inputs: Tuple[InputSpec, ...] = field(default_factory=tuple)
    outputs: Tuple[OutputSpec, ...] = field(default_factory=tuple)
    params: Tuple[ParamSpec, ...] = field(default_factory=tuple)
    default_config: Dict[str, Any] = field(default_factory=dict)
    config_style: str = "args"

    def to_dict(self) -> Dict[str, Any]:
        return to_plain_data(self)


@dataclass
class ServiceContext:
    step_id: str
    step_dir: Path
    dry_run: bool = False
    cancel_event: Any = None

    def is_cancelled(self) -> bool:
        return bool(self.cancel_event and self.cancel_event.is_set())


ServiceHandler = Callable[[Mapping[str, Any], ServiceContext], TaskResult]


class ServiceRegistry:
    def __init__(self) -> None:
        self._definitions: Dict[str, ServiceDefinition] = {}
        self._handlers: Dict[str, ServiceHandler] = {}

    def register(self, definition: ServiceDefinition, handler: ServiceHandler) -> None:
        self._definitions[definition.service_type] = definition
        self._handlers[definition.service_type] = handler

    def get(self, service_type: str) -> ServiceDefinition:
        if service_type not in self._definitions:
            raise KeyError(f"未知服务类型: {service_type}")
        return self._definitions[service_type]

    def list(self) -> List[ServiceDefinition]:
        return [self._definitions[key] for key in sorted(self._definitions)]

    def run(
        self,
        service_type: str,
        config: Mapping[str, Any],
        context: ServiceContext,
    ) -> TaskResult:
        if service_type not in self._handlers:
            raise KeyError(f"服务没有注册处理器: {service_type}")
        return self._handlers[service_type](config, context)


def p(
    param_id: str,
    label: str,
    param_type: ParamType = ParamType.STRING,
    *,
    required: bool = False,
    default: Any = None,
    description: str = "",
    group: UiGroup = UiGroup.BASIC,
    control: Optional[UiControl] = None,
    enum_values: Optional[List[str]] = None,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    step: Optional[float] = None,
    placeholder: str = "",
) -> ParamSpec:
    resolved_control = control or {
        ParamType.BOOLEAN: UiControl.CHECKBOX,
        ParamType.ENUM: UiControl.SELECT,
        ParamType.INTEGER: UiControl.NUMBER,
        ParamType.FLOAT: UiControl.NUMBER,
        ParamType.PATH: UiControl.PATH,
        ParamType.FILE: UiControl.FILE,
        ParamType.DIRECTORY: UiControl.DIRECTORY,
        ParamType.ARRAY: UiControl.TEXTAREA,
        ParamType.OBJECT: UiControl.TEXTAREA,
    }.get(param_type, UiControl.TEXT)

    return ParamSpec(
        id=param_id,
        label=label,
        param_type=param_type,
        required=required,
        default=default,
        description=description,
        group=group,
        control=resolved_control,
        enum_values=list(enum_values or []),
        minimum=minimum,
        maximum=maximum,
        step=step,
        placeholder=placeholder,
    )


def get_default_registry() -> ServiceRegistry:
    registry = ServiceRegistry()
    _register_control_services(registry)
    _register_input_services(registry)
    _register_json_config_services(registry)
    _register_cli_tool_services(registry)
    _register_direct_services(registry)
    # 加载 process_exr/workbench/nodes/ 下的第三方插件节点。
    # 插件机制详见 process_exr/workbench/nodes/__init__.py。
    try:
        from .nodes import load_plugins
    except Exception:  # pragma: no cover - 插件包损坏时不应阻断主流程
        pass
    else:
        load_plugins(registry)
    return registry


def resolve_process_exr_path(raw_path: str | Path) -> Path:
    path = Path(str(raw_path))
    if path.is_absolute():
        return path.resolve()
    return (PROCESS_EXR_DIR / path).resolve()


def resolve_workspace_path(raw_path: str | Path) -> Path:
    path = Path(str(raw_path))
    if path.is_absolute():
        return path.resolve()
    workspace_candidate = (WORKSPACE_ROOT / path).resolve()
    if workspace_candidate.exists():
        return workspace_candidate
    return (PROCESS_EXR_DIR / path).resolve()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON 顶层必须是对象: {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_plain_data(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def deep_merge(base: Dict[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def materialize_json_config(
    config: Mapping[str, Any],
    step_dir: Path,
    service_type: str,
) -> Tuple[Dict[str, Any], Path]:
    payload = dict(config)
    config_path = payload.pop("config_path", None)
    overrides = payload.pop("overrides", {})

    if config_path:
        base_config = read_json(resolve_workspace_path(str(config_path)))
    else:
        base_config = {}

    deep_merge(base_config, payload)
    if isinstance(overrides, Mapping):
        deep_merge(base_config, overrides)

    materialized_path = step_dir / f"{service_type}_config.json"
    write_json(materialized_path, base_config)
    return base_config, materialized_path


def make_resource(
    resource_id: str,
    raw_path: str | Path,
    kind: ResourceKind,
    role: str,
    description: str = "",
) -> ResourceRef:
    return ResourceRef.from_path(
        resource_id,
        resolve_process_exr_path(raw_path),
        kind=kind,
        role=role,
        description=description,
    )


def make_artifact(resource_id: str, raw_path: str | Path, kind: ResourceKind, role: str) -> ArtifactRef:
    resolved = resolve_process_exr_path(raw_path)
    return ArtifactRef(
        id=resource_id,
        path=str(resolved),
        kind=kind,
        role=role,
    )


def command_result(
    service_type: str,
    command: List[str],
    context: ServiceContext,
    *,
    inputs: Optional[List[ResourceRef]] = None,
    outputs: Optional[List[ResourceRef]] = None,
    artifacts: Optional[List[ArtifactRef]] = None,
    side_effects: Optional[List[SideEffect]] = None,
    summary: Optional[Dict[str, Any]] = None,
) -> TaskResult:
    context.step_dir.mkdir(parents=True, exist_ok=True)
    command_file = context.step_dir / "command.json"
    write_json(command_file, {"command": command, "cwd": str(WORKSPACE_ROOT)})

    stdout_log = context.step_dir / "stdout.log"
    stderr_log = context.step_dir / "stderr.log"

    if context.dry_run:
        return TaskResult(
            service_type=service_type,
            status="dry_run",
            summary={**(summary or {}), "command_file": str(command_file)},
            inputs=inputs or [],
            outputs=outputs or [],
            artifacts=[*(artifacts or []), make_artifact("command", command_file, ResourceKind.JSON, "command")],
            side_effects=side_effects or [],
            command=command,
            stdout_log=str(stdout_log),
            stderr_log=str(stderr_log),
        )

    process = subprocess.Popen(
        command,
        cwd=str(WORKSPACE_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    cancelled = False
    stdout_text = ""
    stderr_text = ""
    while True:
        try:
            stdout_text, stderr_text = process.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if context.is_cancelled():
                cancelled = True
                process.terminate()
                try:
                    stdout_text, stderr_text = process.communicate(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout_text, stderr_text = process.communicate()
                break
            time.sleep(0.05)

    stdout_log.write_text(stdout_text or "", encoding="utf-8")
    stderr_log.write_text(stderr_text or "", encoding="utf-8")

    status = "cancelled" if cancelled else ("success" if process.returncode == 0 else "failed")
    return TaskResult(
        service_type=service_type,
        status=status,
        summary={**(summary or {}), "command_file": str(command_file)},
        inputs=inputs or [],
        outputs=outputs or [],
        artifacts=[
            *(artifacts or []),
            make_artifact("command", command_file, ResourceKind.JSON, "command"),
            make_artifact("stdout", stdout_log, ResourceKind.LOG, "stdout"),
            make_artifact("stderr", stderr_log, ResourceKind.LOG, "stderr"),
        ],
        side_effects=side_effects or [],
        return_code=process.returncode,
        command=command,
        stdout_log=str(stdout_log),
        stderr_log=str(stderr_log),
        error=None if status == "success" else ("运行已中止" if status == "cancelled" else (stderr_text or stdout_text or "命令执行失败")),
    )


def _python_script(script_name: str) -> str:
    return str(PROCESS_EXR_DIR / script_name)


def _config_path_resource(path: Path, service_type: str) -> ArtifactRef:
    return ArtifactRef(
        id="materialized_config",
        path=str(path),
        kind=ResourceKind.JSON,
        role=f"{service_type}_config",
    )


def _json_config_handler(service_type: str, script_name: str) -> ServiceHandler:
    def handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
        materialized, config_path = materialize_json_config(config, context.step_dir, service_type)
        command = [sys.executable, _python_script(script_name), "--config", str(config_path)]

        inputs: List[ResourceRef] = []
        outputs: List[ResourceRef] = []
        if "input_root" in materialized:
            inputs.append(make_resource("input_root", materialized["input_root"], ResourceKind.SEQUENCE_ROOT, "input"))
        if "color_input_root" in materialized:
            inputs.append(make_resource("color_input_root", materialized["color_input_root"], ResourceKind.SEQUENCE_ROOT, "input"))
        if "mv_input_root" in materialized:
            inputs.append(make_resource("mv_input_root", materialized["mv_input_root"], ResourceKind.SEQUENCE_ROOT, "input"))
        if "output_root" in materialized:
            outputs.append(make_resource("output_root", materialized["output_root"], ResourceKind.DIRECTORY, "output"))
        if "report_output_dir" in materialized:
            outputs.append(make_resource("report_output_dir", materialized["report_output_dir"], ResourceKind.REPORT, "output"))

        return command_result(
            service_type,
            command,
            context,
            inputs=inputs,
            outputs=outputs,
            artifacts=[_config_path_resource(config_path, service_type)],
            side_effects=[SideEffect(MutationMode.WRITES_OUTPUT, description="写入配置指定的输出目录")],
            summary={"config_path": str(config_path), "config": materialized},
        )

    return handler


def _input_artifact(context: ServiceContext, name: str, payload: Mapping[str, Any]) -> ArtifactRef:
    context.step_dir.mkdir(parents=True, exist_ok=True)
    path = context.step_dir / f"{name}.json"
    write_json(path, payload)
    return make_artifact(name, path, ResourceKind.JSON, name)


def _foreach_handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
    items = config.get("items") or []
    if not isinstance(items, list):
        raise ValueError("foreach.items 必须是数组")
    item_name = str(config.get("item_name") or "item")
    index_name = str(config.get("index_name") or "index")
    payload = {
        "items": items,
        "item_name": item_name,
        "index_name": index_name,
        "iteration_count": len(items),
    }
    artifact = _input_artifact(context, "foreach_items", payload)
    return TaskResult(
        service_type="foreach",
        status="dry_run" if context.dry_run else "success",
        summary=payload,
        artifacts=[artifact],
        side_effects=[SideEffect(MutationMode.READ_ONLY, description="控制节点：遍历数组并为子步骤注入循环变量")],
    )


def _normalize_input_roots(raw_value: Any) -> List[Path]:
    if isinstance(raw_value, list):
        items = raw_value
    elif raw_value in (None, ""):
        items = []
    else:
        items = [raw_value]
    roots: List[Path] = []
    for item in items:
        if item in (None, ""):
            continue
        if isinstance(item, Mapping):
            path_value = item.get("path") or item.get("input_root") or item.get("root")
            if path_value in (None, ""):
                continue
            roots.append(resolve_process_exr_path(str(path_value)))
            continue
        roots.append(resolve_process_exr_path(str(item)))
    return roots


def _matches_folder_pattern(name: str, patterns: List[str]) -> bool:
    lower_name = name.lower()
    for pattern in patterns:
        text = str(pattern).strip()
        if not text:
            continue
        if any(char in text for char in "*?["):
            if fnmatch(name, text):
                return True
            continue
        if text.lower() in lower_name:
            return True
    return False


def _folder_discovery_handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
    input_roots = _normalize_input_roots(config.get("input_root", DEFAULT_INPUT_DIR))
    if not input_roots:
        raise ValueError("input_root 不能为空")

    patterns = split_names(config.get("patterns") or config.get("scenes"))
    suffixes = split_names(config.get("suffixes"))
    include = str(config.get("include", ""))
    exclude = str(config.get("exclude", ""))
    include_root_when_no_children = bool(config.get("include_root_when_no_children", True))

    items: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    for input_root in input_roots:
        discovered = discover_input_sequences(
            input_root,
            suffixes=suffixes,
            include=include,
            exclude=exclude,
            include_root_when_no_children=include_root_when_no_children,
        )
        for sequence in discovered:
            plain = to_plain_sequence(sequence)
            name = str(plain.get("name", "")).strip()
            if patterns and not _matches_folder_pattern(name, patterns):
                continue
            sequence_path = str(plain.get("path", ""))
            if sequence_path and sequence_path in seen_paths:
                continue
            seen_paths.add(sequence_path)
            items.append(plain)

    payload = {
        "input_root": str(input_roots[0]),
        "input_roots": [str(path) for path in input_roots],
        "items": items,
        "names": [str(item.get("name", "")) for item in items],
        "count": len(items),
    }
    if patterns:
        payload["patterns"] = patterns
    if suffixes:
        payload["suffixes"] = suffixes
    payload["include"] = include
    payload["exclude"] = exclude
    payload["include_root_when_no_children"] = include_root_when_no_children

    artifact = _input_artifact(context, "items", payload)
    return TaskResult(
        service_type="folder_discovery",
        status="dry_run" if context.dry_run else "success",
        summary=payload,
        inputs=[ResourceRef.from_path(f"input_root_{index}", root, kind=ResourceKind.DIRECTORY, role="input") for index, root in enumerate(input_roots, start=1)],
        outputs=[ResourceRef.from_path("items", artifact.path, kind=ResourceKind.SEQUENCE_LIST, role="output", metadata={"count": len(items)})],
        artifacts=[artifact],
        side_effects=[SideEffect(MutationMode.READ_ONLY, description="发现并筛选输入目录，输出目录对象数组")],
    )


def _sequence_pair_mapper_handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
    sequences = config.get("sequences") or []
    if isinstance(sequences, Mapping) and "sequences" in sequences:
        sequences = sequences["sequences"]
    if not isinstance(sequences, list):
        raise ValueError("sequences 必须来自 folder_discovery.summary.items 或手工数组")
    pairs = build_sequence_pairs(
        sequences,
        target_suffix=str(config.get("target_suffix") or "_60"),
        overlay_suffix=str(config.get("overlay_suffix") or "_30"),
        output_template=str(config.get("output_template") or "{{scene}}_merge60with30"),
        target_frame_step=int(config.get("target_frame_step") or 2),
        overlay_frame_step=int(config.get("overlay_frame_step") or 1),
        target_start_frame=int(config.get("target_start_frame") or 0),
        overlay_start_frame=int(config.get("overlay_start_frame") or 0),
        missing_behavior=str(config.get("missing_behavior") or "skip"),
        buffer_mappings=list(config.get("buffer_mappings") or [{"target_keyword": "PreTonemapHDRColor", "overlay_keyword": "Color", "output_suffix": "Color"}]),
    )
    merge_sequences = [to_plain_pair(pair) for pair in pairs]
    payload = {"merge_sequences": merge_sequences, "count": len(merge_sequences)}
    artifact = _input_artifact(context, "sequence_pairs", payload)
    return TaskResult(
        service_type="sequence_pair_mapper",
        status="dry_run" if context.dry_run else "success",
        summary=payload,
        outputs=[ResourceRef.from_path("sequence_pairs", artifact.path, kind=ResourceKind.SEQUENCE_PAIR_LIST, role="output", metadata={"count": len(merge_sequences)})],
        artifacts=[artifact],
        side_effects=[SideEffect(MutationMode.READ_ONLY, description="根据序列列表生成 merge/process 可消费的序列配对")],
    )


def _buffer_selection_handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
    sequence_path = resolve_process_exr_path(config.get("sequence_path", DEFAULT_INPUT_DIR))
    keywords = split_names(config.get("keywords"))
    sequence_name = str(config.get("sequence_name") or sequence_path.name)
    if not sequence_path.is_dir():
        raise ValueError(f"sequence_path 不存在或不是目录: {sequence_path}")
    files = sorted(child.name for child in sequence_path.iterdir() if child.is_file() and child.suffix.lower() == ".exr")
    groups = group_files_by_frame(files)
    matched = {}
    for keyword in keywords:
        matched[keyword] = sum(1 for group_files in groups.values() if select_group_file(group_files, keyword, sequence_name))
    payload = {
        "sequence_name": sequence_name,
        "sequence_path": str(sequence_path),
        "keywords": keywords,
        "matched_frames": matched,
        "frame_count": len(groups),
        "file_count": len(files),
    }
    artifact = _input_artifact(context, "buffer_selection", payload)
    return TaskResult(
        service_type="buffer_selection",
        status="dry_run" if context.dry_run else "success",
        summary=payload,
        inputs=[ResourceRef.from_path("sequence_path", sequence_path, kind=ResourceKind.EXR_SEQUENCE, role="input")],
        outputs=[ResourceRef.from_path("buffer_set", artifact.path, kind=ResourceKind.BUFFER_SET, role="output", metadata={"keywords": keywords})],
        artifacts=[artifact],
        side_effects=[SideEffect(MutationMode.READ_ONLY, description="按关键词预解析序列内 buffer，不执行图像处理")],
    )


def _register_input_services(registry: ServiceRegistry) -> None:
    registry.register(
        ServiceDefinition(
            "folder_discovery",
            "Folder Discovery",
            "统一目录发现节点：从一个或多个输入目录发现子目录，并按名称/后缀规则筛选；同时可覆盖场景层和序列层发现。",
            "input",
            MutationMode.READ_ONLY,
            node_kind="input",
            inputs=(InputSpec("input_root", ResourceKind.DIRECTORY_LIST),),
            outputs=(OutputSpec("items", ResourceKind.SEQUENCE_LIST, description="summary.items 为目录对象数组，每项包含 name/path/file_count/frame_count"),),
            params=(
                p("input_root", "输入根目录", ParamType.ARRAY, required=True, default=[DEFAULT_INPUT_DIR], group=UiGroup.REQUIRED, description="可填单个目录、目录数组，或上游目录对象数组；对象会自动读取其中的 path 字段"),
                p("patterns", "名称筛选", ParamType.ARRAY, default=[], group=UiGroup.BASIC, description="支持普通子串和通配符；既可用于场景名，也可用于序列名。留空表示不过滤"),
                p("suffixes", "后缀筛选", ParamType.ARRAY, default=[], group=UiGroup.BASIC, description="例如 [\"_30\", \"_60\"]；留空表示不过滤"),
                p("include", "包含规则", ParamType.STRING, default="", group=UiGroup.ADVANCED, description="支持通配符或普通子串"),
                p("exclude", "排除规则", ParamType.STRING, default="", group=UiGroup.ADVANCED),
                p("include_root_when_no_children", "无子目录时使用根目录", ParamType.BOOLEAN, default=True, group=UiGroup.ADVANCED),
            ),
            default_config={
                "input_root": [DEFAULT_INPUT_DIR],
                "patterns": [],
                "suffixes": [],
                "include": "",
                "exclude": "",
                "include_root_when_no_children": True,
            },
            config_style="input_node",
        ),
        _folder_discovery_handler,
    )
    registry.register(
        ServiceDefinition(
            "sequence_pair_mapper",
            "Sequence Pair Mapper",
            "把发现到的序列按 30/60fps 等规则配对，生成 merge 节点可消费的配置",
            "input",
            MutationMode.READ_ONLY,
            node_kind="input",
            inputs=(InputSpec("sequences", ResourceKind.SEQUENCE_LIST),),
            outputs=(OutputSpec("sequence_pairs", ResourceKind.SEQUENCE_PAIR_LIST, description="summary.merge_sequences 为 process_merge_sequences 可消费的合并规则数组"),),
            params=(
                p("sequences", "序列列表", ParamType.ARRAY, required=True, default=[], group=UiGroup.REQUIRED, description="通常填 {{steps.discover.summary.sequences}}"),
                p("target_suffix", "目标序列后缀", ParamType.STRING, default="_60", group=UiGroup.BASIC),
                p("overlay_suffix", "覆盖序列后缀", ParamType.STRING, default="_30", group=UiGroup.BASIC),
                p("output_template", "输出序列名模板", ParamType.STRING, default="{{scene}}_merge60with30", group=UiGroup.BASIC),
                p("buffer_mappings", "Buffer 映射", ParamType.ARRAY, default=[{"target_keyword": "PreTonemapHDRColor", "overlay_keyword": "Color", "output_suffix": "Color"}], group=UiGroup.BASIC),
                p("target_frame_step", "目标帧步长", ParamType.INTEGER, default=2, minimum=1, group=UiGroup.ADVANCED),
                p("overlay_frame_step", "覆盖帧步长", ParamType.INTEGER, default=1, minimum=1, group=UiGroup.ADVANCED),
                p("target_start_frame", "目标起始帧", ParamType.INTEGER, default=0, minimum=0, group=UiGroup.ADVANCED),
                p("overlay_start_frame", "覆盖起始帧", ParamType.INTEGER, default=0, minimum=0, group=UiGroup.ADVANCED),
                p("missing_behavior", "缺失行为", ParamType.ENUM, default="skip", enum_values=["skip", "fail"], group=UiGroup.ADVANCED),
            ),
            default_config={
                "sequences": [],
                "target_suffix": "_60",
                "overlay_suffix": "_30",
                "output_template": "{{scene}}_merge60with30",
                "target_frame_step": 2,
                "overlay_frame_step": 1,
                "target_start_frame": 0,
                "overlay_start_frame": 0,
                "missing_behavior": "skip",
                "buffer_mappings": [{"target_keyword": "PreTonemapHDRColor", "overlay_keyword": "Color", "output_suffix": "Color"}],
            },
            config_style="input_node",
        ),
        _sequence_pair_mapper_handler,
    )
    registry.register(
        ServiceDefinition(
            "buffer_selection",
            "Buffer Selection",
            "扫描单个序列目录，按关键词预览每类 buffer 的匹配情况",
            "input",
            MutationMode.READ_ONLY,
            node_kind="input",
            inputs=(InputSpec("sequence_path", ResourceKind.EXR_SEQUENCE),),
            outputs=(OutputSpec("buffer_set", ResourceKind.BUFFER_SET, description="summary.matched_frames 记录每个关键词匹配到的帧数"),),
            params=(
                p("sequence_path", "序列目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("sequence_name", "序列名", ParamType.STRING, default="", group=UiGroup.BASIC),
                p("keywords", "Buffer 关键词", ParamType.ARRAY, default=["Color", "MotionVector"], group=UiGroup.BASIC),
            ),
            default_config={"sequence_path": DEFAULT_INPUT_DIR, "sequence_name": "", "keywords": ["Color", "MotionVector"]},
            config_style="input_node",
        ),
        _buffer_selection_handler,
    )


def _register_json_config_services(registry: ServiceRegistry) -> None:
    process_params = (
        p("input_root", "输入根目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
        p("output_root", "输出根目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_DIR, group=UiGroup.REQUIRED),
        p("sequences", "输入节点序列", ParamType.ARRAY, default=[], description="可填 {{steps.discover.summary.sequences}}；非空时跳过 input_root 子目录筛选", group=UiGroup.BASIC),
        p("copy_buffers", "复制 Buffer", ParamType.ARRAY, default=["MyShadowMap"], group=UiGroup.BASIC),
        p("combinations", "组合规则", ParamType.ARRAY, default=[], group=UiGroup.ADVANCED),
        p("subfolder_suffixes", "旧式序列后缀", ParamType.ARRAY, default=["_60"], description="兼容旧配置；新 workflow 建议使用 Sequence Discovery 节点", group=UiGroup.ADVANCED),
        p("workers", "并行进程数", ParamType.INTEGER, default=0, minimum=0, group=UiGroup.ADVANCED),
    )
    process_default = {
        "input_root": DEFAULT_INPUT_DIR,
        "output_root": DEFAULT_OUTPUT_DIR,
        "sequences": [],
        "subfolder_suffixes": ["_60"],
        "workers": 0,
        "copy_buffers": ["MyShadowMap"],
        "combinations": [],
    }
    registry.register(
        ServiceDefinition(
            "process",
            "Process EXR",
            "配置驱动的 EXR 序列 copy/combine/merge 批处理",
            "workflow",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("input_root", ResourceKind.SEQUENCE_ROOT),),
            outputs=(OutputSpec("output_root", ResourceKind.DIRECTORY),),
            params=process_params,
            default_config=process_default,
            config_style="json_config",
        ),
        _json_config_handler("process", "process.py"),
    )
    registry.register(
        ServiceDefinition(
            "process_copy_combine",
            "Process Copy/Combine",
            "只执行 process.py 中的 copy_buffers 与 combinations 节点",
            "workflow",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("input_root", ResourceKind.SEQUENCE_ROOT),),
            outputs=(OutputSpec("output_root", ResourceKind.DIRECTORY),),
            params=process_params,
            default_config=process_default,
            config_style="json_config",
        ),
        _json_config_handler("process_copy_combine", "process.py"),
    )
    registry.register(
        ServiceDefinition(
            "process_merge_sequences",
            "Process Merge Sequences",
            "只执行 process.py 中的 merge_sequences 节点，用于 30/60fps 等序列合并",
            "workflow",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("input_root", ResourceKind.SEQUENCE_ROOT),),
            outputs=(OutputSpec("output_root", ResourceKind.DIRECTORY),),
            params=(
                p("input_root", "输入根目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("output_root", "输出根目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_DIR, group=UiGroup.REQUIRED),
                p("sequences", "输入节点序列", ParamType.ARRAY, default=[], group=UiGroup.BASIC, description="可填 {{steps.discover.summary.sequences}}；非空时跳过 input_root 子目录筛选"),
                p("merge_sequences", "合并规则", ParamType.ARRAY, required=True, default=[], group=UiGroup.BASIC, description="配置 target_sequence、overlay_sequence、映射步长和 buffer_mappings"),
            ),
            default_config={"input_root": DEFAULT_INPUT_DIR, "output_root": DEFAULT_OUTPUT_DIR, "sequences": [], "copy_buffers": [], "combinations": [], "merge_sequences": []},
            config_style="json_config",
        ),
        _json_config_handler("process_merge_sequences", "process.py"),
    )
    registry.register(
        ServiceDefinition(
            "check_input",
            "Quality Check",
            "按规则抽样检查 EXR 序列并输出报告",
            "workflow",
            MutationMode.REPORT_ONLY,
            inputs=(InputSpec("input_root", ResourceKind.SEQUENCE_ROOT),),
            outputs=(OutputSpec("report_output_dir", ResourceKind.REPORT),),
            params=(
                p("input_root", "输入根目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("report_output_dir", "报告输出目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_CHECK_REPORTS_DIR, group=UiGroup.REQUIRED),
                p("subfolder_suffixes", "序列后缀", ParamType.ARRAY, default=["_60"], group=UiGroup.BASIC),
                p("sample_ratio", "抽样比例", ParamType.FLOAT, default=0.03, minimum=0, maximum=1, step=0.01, group=UiGroup.BASIC),
                p("buffer_checks", "检查规则", ParamType.OBJECT, default={}, group=UiGroup.ADVANCED),
            ),
            default_config={
                "input_root": DEFAULT_INPUT_DIR,
                "report_output_dir": DEFAULT_OUTPUT_CHECK_REPORTS_DIR,
                "subfolder_suffixes": ["_60"],
                "sample_ratio": 0.03,
                "min_samples": 1,
                "sampling_mode": "uniform",
                "print_top_issues": 20,
                "buffer_checks": {},
            },
            config_style="json_config",
        ),
        _json_config_handler("check_input", "check_input.py"),
    )
    registry.register(
        ServiceDefinition(
            "taa",
            "Offline TAA",
            "离线 TAA 序列处理",
            "workflow",
            MutationMode.WRITES_OUTPUT,
            inputs=(
                InputSpec("color_input_root", ResourceKind.SEQUENCE_ROOT),
                InputSpec("mv_input_root", ResourceKind.SEQUENCE_ROOT),
            ),
            outputs=(OutputSpec("output_root", ResourceKind.DIRECTORY),),
            params=(
                p("color_input_root", "Color 输入目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_MERGE_DIR, group=UiGroup.REQUIRED),
                p("mv_input_root", "MotionVector 输入目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_MERGE_DIR, group=UiGroup.REQUIRED),
                p("output_root", "输出根目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_TOWN_DIR, group=UiGroup.REQUIRED),
                p("output_sequence_name", "输出序列名", ParamType.STRING, default="taa_output", group=UiGroup.BASIC),
                p("history_weight", "历史权重", ParamType.FLOAT, default=0.9, minimum=0, maximum=1, step=0.01, group=UiGroup.BASIC),
                p("min_history_weight", "最小历史权重", ParamType.FLOAT, default=0.55, minimum=0, maximum=1, step=0.01, group=UiGroup.ADVANCED),
                p("clamp_mode", "Clamp 模式", ParamType.ENUM, default="ycocg_variance", enum_values=["ycocg_variance", "rgb_aabb", "none"], group=UiGroup.ADVANCED),
                p("history_filter", "History Filter", ParamType.ENUM, default="lanczos4", enum_values=["lanczos4", "bicubic_catmullrom", "bilinear"], group=UiGroup.ADVANCED),
                p("mv_x_channel", "MV X 通道", ParamType.INTEGER, default=2, minimum=0, group=UiGroup.DEBUG),
                p("mv_y_channel", "MV Y 通道", ParamType.INTEGER, default=1, minimum=0, group=UiGroup.DEBUG),
                p("write_diagnostics", "输出诊断", ParamType.BOOLEAN, default=True, group=UiGroup.DEBUG),
            ),
            default_config={
                "color_input_root": DEFAULT_INPUT_MERGE_DIR,
                "mv_input_root": DEFAULT_INPUT_MERGE_DIR,
                "output_root": DEFAULT_OUTPUT_TOWN_DIR,
                "output_sequence_name": "taa_output",
                "history_weight": 0.9,
                "min_history_weight": 0.55,
                "clamp_mode": "ycocg_variance",
                "clamp_radius": 1,
                "clamp_gamma": 1.15,
                "disocclusion_strength": 1.0,
                "anti_ghosting_threshold": 0.0,
                "reset_on_cut": True,
                "cut_threshold": 0.25,
                "history_filter": "lanczos4",
                "luminance_weighting": True,
                "mv_x_channel": 2,
                "mv_y_channel": 1,
                "mv_sign_x": -1.0,
                "mv_sign_y": 1.0,
                "invert_y": False,
                "border_value": 0.0,
                "motion_ref_pixels": 8.0,
                "edge_aware_strength": 0.35,
                "edge_reference_std": 0.05,
                "write_diagnostics": True,
                "color_keyword": "Color",
                "mv_keyword": "MotionVector",
                "output_suffix": "Color",
            },
            config_style="json_config",
        ),
        _json_config_handler("taa", "taa.py"),
    )


def _get(config: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in config:
            return config[name]
    return default


def _append_bool(command: List[str], enabled: bool, flag: str) -> None:
    if enabled:
        command.append(flag)


def _append_value(command: List[str], flag: str, value: Any) -> None:
    if value is not None and value != "":
        command.extend([flag, str(value)])


def _tool_handler(service_type: str, builder: Callable[[Mapping[str, Any]], Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]]) -> ServiceHandler:
    def handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
        command, inputs, outputs, side_effects, summary = builder(config)
        return command_result(
            service_type,
            command,
            context,
            inputs=inputs,
            outputs=outputs,
            side_effects=side_effects,
            summary=summary,
        )

    return handler


def _build_tonemap(config: Mapping[str, Any]) -> Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]:
    input_dir = resolve_process_exr_path(_get(config, "input", "input_root"))
    output_dir = resolve_process_exr_path(_get(config, "output", "output_root"))
    command = [
        sys.executable,
        _python_script("tonemapInput.py"),
        "--input",
        str(input_dir),
        "--output",
        str(output_dir),
        "--operation",
        str(_get(config, "operation", default="detonemap")),
        "--output-format",
        str(_get(config, "output_format", "output-format", default="same")),
        "--pattern",
        str(_get(config, "pattern", default="*")),
    ]
    _append_value(command, "--gamma", _get(config, "gamma"))
    _append_bool(command, bool(_get(config, "normalize", default=False)), "--normalize")
    _append_bool(command, not bool(_get(config, "recursive", default=True)), "--no-recursive")
    _append_bool(command, bool(_get(config, "overwrite", default=False)), "--overwrite")
    return (
        command,
        [ResourceRef.from_path("input", input_dir, kind=ResourceKind.DIRECTORY, role="input")],
        [ResourceRef.from_path("output", output_dir, kind=ResourceKind.DIRECTORY, role="output")],
        [SideEffect(MutationMode.WRITES_OUTPUT, description="写入 tonemap 输出目录")],
        {"input": str(input_dir), "output": str(output_dir)},
    )


def _build_shadowmap_dilate(config: Mapping[str, Any]) -> Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]:
    input_file = resolve_process_exr_path(config["input"])
    output_file = resolve_process_exr_path(config["output"])
    command = [
        sys.executable,
        _python_script("shadowmap_ops.py"),
        "dilate",
        "--input",
        str(input_file),
        "--output",
        str(output_file),
        "--radius",
        str(config["radius"]),
    ]
    _append_value(command, "--threshold", _get(config, "threshold"))
    return (
        command,
        [ResourceRef.from_path("input", input_file, kind=ResourceKind.FILE, role="input")],
        [ResourceRef.from_path("output", output_file, kind=ResourceKind.FILE, role="output")],
        [SideEffect(MutationMode.WRITES_OUTPUT, description="写入 dilate 输出 EXR")],
        {"input": str(input_file), "output": str(output_file)},
    )


def _build_shadowmap_diff(config: Mapping[str, Any]) -> Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]:
    previous = resolve_process_exr_path(config["previous"])
    current = resolve_process_exr_path(config["current"])
    output = resolve_process_exr_path(config["output"])
    command = [
        sys.executable,
        _python_script("shadowmap_ops.py"),
        "diff",
        "--previous",
        str(previous),
        "--current",
        str(current),
        "--output",
        str(output),
    ]
    motion_vector = _get(config, "motion_vector", "motion-vector")
    if motion_vector:
        command.extend(["--motion-vector", str(resolve_process_exr_path(motion_vector))])
    for key, flag in (
        ("mv_x_channel", "--mv-x-channel"),
        ("mv_y_channel", "--mv-y-channel"),
        ("mv_sign_x", "--mv-sign-x"),
        ("mv_sign_y", "--mv-sign-y"),
        ("interpolation", "--interpolation"),
        ("border_value", "--border-value"),
    ):
        _append_value(command, flag, _get(config, key, key.replace("_", "-")))
    _append_bool(command, bool(_get(config, "invert_y", "invert-y", default=False)), "--invert-y")
    _append_bool(command, bool(_get(config, "signed", default=False)), "--signed")
    return (
        command,
        [
            ResourceRef.from_path("previous", previous, kind=ResourceKind.FILE, role="input"),
            ResourceRef.from_path("current", current, kind=ResourceKind.FILE, role="input"),
        ],
        [ResourceRef.from_path("output", output, kind=ResourceKind.FILE, role="output")],
        [SideEffect(MutationMode.WRITES_OUTPUT, description="写入 diff 输出 EXR")],
        {"previous": str(previous), "current": str(current), "output": str(output)},
    )


def _build_errormap(config: Mapping[str, Any]) -> Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]:
    input_dir = resolve_process_exr_path(_get(config, "input", "input_root"))
    output_dir = resolve_process_exr_path(_get(config, "output", "output_root"))
    command = [
        sys.executable,
        _python_script("batch_errormap.py"),
        "--input",
        str(input_dir),
        "--output",
        str(output_dir),
        "--image-contains",
        str(_get(config, "image_contains", "image-contains")),
        "--reference-contains",
        str(_get(config, "reference_contains", "reference-contains")),
        "--metric",
        str(_get(config, "metric", default="rae")),
    ]
    _append_value(command, "--epsilon", _get(config, "epsilon"))
    _append_value(command, "--suffix", _get(config, "suffix"))
    _append_bool(command, not bool(_get(config, "recursive", default=True)), "--no-recursive")
    _append_bool(command, bool(_get(config, "verbose", default=False)), "--verbose")
    return (
        command,
        [ResourceRef.from_path("input", input_dir, kind=ResourceKind.DIRECTORY, role="input")],
        [ResourceRef.from_path("output", output_dir, kind=ResourceKind.DIRECTORY, role="output")],
        [SideEffect(MutationMode.WRITES_OUTPUT, description="写入 errormap 输出目录")],
        {"input": str(input_dir), "output": str(output_dir)},
    )


def _build_alpha(config: Mapping[str, Any]) -> Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]:
    input_dir = resolve_process_exr_path(_get(config, "input", "input_root"))
    command = [sys.executable, _python_script("setAlphaToOne.py"), "--input", str(input_dir)]
    _append_value(command, "--contains", _get(config, "contains"))
    _append_bool(command, not bool(_get(config, "recursive", default=True)), "--no-recursive")
    return (
        command,
        [ResourceRef.from_path("input", input_dir, kind=ResourceKind.DIRECTORY, role="input")],
        [ResourceRef.from_path("modified_input", input_dir, kind=ResourceKind.DIRECTORY, role="output")],
        [SideEffect(MutationMode.IN_PLACE, target=ResourceRef.from_path("input", input_dir, kind=ResourceKind.DIRECTORY, role="target"), description="原地修改匹配 EXR 的 alpha 通道")],
        {"input": str(input_dir)},
    )


def _build_video(config: Mapping[str, Any]) -> Tuple[List[str], List[ResourceRef], List[ResourceRef], List[SideEffect], Dict[str, Any]]:
    folder = resolve_process_exr_path(_get(config, "folder", "input", "input_root"))
    output_name = _get(config, "output_name", "output-name")
    output_dir = PROCESS_EXR_DIR / "output"
    command = [sys.executable, _python_script("exr_to_video.py"), str(folder)]
    _append_value(command, "--output-name", output_name)
    _append_value(command, "--fps", _get(config, "fps"))
    _append_value(command, "--crf", _get(config, "crf"))
    _append_bool(command, bool(_get(config, "lossy", default=False)), "--lossy")
    _append_bool(command, bool(_get(config, "batch", default=False)), "--batch")
    _append_bool(command, bool(_get(config, "no_overwrite", "no-overwrite", default=False)), "--no-overwrite")
    return (
        command,
        [ResourceRef.from_path("folder", folder, kind=ResourceKind.DIRECTORY, role="input")],
        [ResourceRef.from_path("video_output_dir", output_dir, kind=ResourceKind.DIRECTORY, role="output")],
        [SideEffect(MutationMode.WRITES_OUTPUT, description="写入 process_exr/output 下的视频文件")],
        {"folder": str(folder), "video_output_dir": str(output_dir), "output_name": output_name},
    )


def _register_cli_tool_services(registry: ServiceRegistry) -> None:
    registry.register(
        ServiceDefinition(
            "tonemap",
            "Tonemap",
            "EXR/NPY 目录色彩映射",
            "toolbox",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("input", ResourceKind.DIRECTORY),),
            outputs=(OutputSpec("output", ResourceKind.DIRECTORY),),
            params=(
                p("input", "输入目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("output", "输出目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_TONEMAP_DIR, group=UiGroup.REQUIRED),
                p("operation", "操作", ParamType.ENUM, default="detonemap", enum_values=["detonemap", "tonemap", "gamma"], group=UiGroup.BASIC),
                p("pattern", "文件匹配", ParamType.STRING, default="*", group=UiGroup.BASIC),
                p("output_format", "输出格式", ParamType.ENUM, default="same", enum_values=["same", "exr", "npy"], group=UiGroup.BASIC),
                p("gamma", "Gamma", ParamType.FLOAT, default=None, minimum=0.01, step=0.1, group=UiGroup.ADVANCED),
                p("normalize", "归一化", ParamType.BOOLEAN, default=False, group=UiGroup.ADVANCED),
                p("recursive", "递归扫描", ParamType.BOOLEAN, default=True, group=UiGroup.ADVANCED),
                p("overwrite", "覆盖输出", ParamType.BOOLEAN, default=False, group=UiGroup.ADVANCED),
            ),
            default_config={
                "input": DEFAULT_INPUT_DIR,
                "output": DEFAULT_OUTPUT_TONEMAP_DIR,
                "operation": "detonemap",
                "output_format": "same",
                "pattern": "*",
                "normalize": False,
                "recursive": True,
                "overwrite": False,
            },
        ),
        _tool_handler("tonemap", _build_tonemap),
    )
    registry.register(
        ServiceDefinition(
            "shadowmap_dilate",
            "Shadowmap Dilate",
            "ShadowMap 二值膨胀",
            "toolbox",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("input", ResourceKind.FILE),),
            outputs=(OutputSpec("output", ResourceKind.FILE),),
            params=(
                p("input", "输入 EXR", ParamType.FILE, required=True, default="", group=UiGroup.REQUIRED),
                p("output", "输出 EXR", ParamType.FILE, required=True, default=DEFAULT_SHADOWMAP_DILATE_FILE, group=UiGroup.REQUIRED),
                p("radius", "膨胀半径", ParamType.INTEGER, required=True, default=5, minimum=1, step=1, group=UiGroup.BASIC),
                p("threshold", "二值阈值", ParamType.FLOAT, default=0.5, minimum=0, maximum=1, step=0.01, group=UiGroup.ADVANCED),
            ),
            default_config={"input": "", "output": DEFAULT_SHADOWMAP_DILATE_FILE, "radius": 5, "threshold": 0.5},
        ),
        _tool_handler("shadowmap_dilate", _build_shadowmap_dilate),
    )
    registry.register(
        ServiceDefinition(
            "shadowmap_diff",
            "Shadowmap Diff",
            "ShadowMap 差值，可选 MV warp",
            "toolbox",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("previous", ResourceKind.FILE), InputSpec("current", ResourceKind.FILE)),
            outputs=(OutputSpec("output", ResourceKind.FILE),),
            params=(
                p("previous", "上一帧 EXR", ParamType.FILE, required=True, default="", group=UiGroup.REQUIRED),
                p("current", "当前帧 EXR", ParamType.FILE, required=True, default="", group=UiGroup.REQUIRED),
                p("output", "输出 EXR", ParamType.FILE, required=True, default=DEFAULT_SHADOWMAP_DIFF_FILE, group=UiGroup.REQUIRED),
                p("motion_vector", "MotionVector EXR", ParamType.FILE, default="", group=UiGroup.BASIC),
                p("signed", "输出有符号差值", ParamType.BOOLEAN, default=False, group=UiGroup.BASIC),
                p("mv_x_channel", "MV X 通道", ParamType.INTEGER, default=2, minimum=0, group=UiGroup.ADVANCED),
                p("mv_y_channel", "MV Y 通道", ParamType.INTEGER, default=1, minimum=0, group=UiGroup.ADVANCED),
                p("mv_sign_x", "MV X 符号", ParamType.FLOAT, default=1.0, step=1.0, group=UiGroup.ADVANCED),
                p("mv_sign_y", "MV Y 符号", ParamType.FLOAT, default=1.0, step=1.0, group=UiGroup.ADVANCED),
                p("invert_y", "翻转 Y", ParamType.BOOLEAN, default=False, group=UiGroup.ADVANCED),
                p("interpolation", "插值", ParamType.ENUM, default="nearest", enum_values=["nearest", "linear"], group=UiGroup.ADVANCED),
                p("border_value", "边界值", ParamType.FLOAT, default=0.0, step=0.1, group=UiGroup.ADVANCED),
            ),
            default_config={
                "previous": "",
                "current": "",
                "motion_vector": "",
                "output": DEFAULT_SHADOWMAP_DIFF_FILE,
                "mv_x_channel": 2,
                "mv_y_channel": 1,
                "mv_sign_x": 1.0,
                "mv_sign_y": 1.0,
                "invert_y": False,
                "interpolation": "nearest",
                "border_value": 0.0,
                "signed": False,
            },
        ),
        _tool_handler("shadowmap_diff", _build_shadowmap_diff),
    )
    registry.register(
        ServiceDefinition(
            "batch_errormap",
            "Batch Errormap",
            "批量生成 tev 风格误差图",
            "toolbox",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("input", ResourceKind.DIRECTORY),),
            outputs=(OutputSpec("output", ResourceKind.DIRECTORY),),
            params=(
                p("input", "输入目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("output", "输出目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_ERRORMAP_DIR, group=UiGroup.REQUIRED),
                p("image_contains", "待评估关键词", ParamType.STRING, required=True, default="ours", group=UiGroup.BASIC),
                p("reference_contains", "参考关键词", ParamType.STRING, required=True, default="gt", group=UiGroup.BASIC),
                p("metric", "误差算法", ParamType.ENUM, default="rae", enum_values=["e", "ae", "se", "rae", "rse"], group=UiGroup.BASIC),
                p("epsilon", "Epsilon", ParamType.FLOAT, default=None, minimum=0, step=0.001, group=UiGroup.ADVANCED),
                p("suffix", "输出后缀", ParamType.STRING, default="", group=UiGroup.ADVANCED),
                p("recursive", "递归扫描", ParamType.BOOLEAN, default=True, group=UiGroup.ADVANCED),
                p("verbose", "详细日志", ParamType.BOOLEAN, default=False, group=UiGroup.DEBUG),
            ),
            default_config={
                "input": DEFAULT_INPUT_DIR,
                "output": DEFAULT_OUTPUT_ERRORMAP_DIR,
                "image_contains": "ours",
                "reference_contains": "gt",
                "metric": "rae",
                "recursive": True,
                "verbose": False,
            },
        ),
        _tool_handler("batch_errormap", _build_errormap),
    )
    registry.register(
        ServiceDefinition(
            "alpha_fix",
            "Alpha Fix",
            "将匹配 EXR 的 alpha 通道原地设为 1",
            "toolbox",
            MutationMode.IN_PLACE,
            inputs=(InputSpec("input", ResourceKind.DIRECTORY),),
            outputs=(OutputSpec("modified_input", ResourceKind.DIRECTORY),),
            params=(
                p("input", "输入目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("contains", "文件名包含", ParamType.STRING, default="", group=UiGroup.BASIC),
                p("recursive", "递归扫描", ParamType.BOOLEAN, default=True, group=UiGroup.ADVANCED),
            ),
            default_config={"input": DEFAULT_INPUT_DIR, "contains": "", "recursive": True},
        ),
        _tool_handler("alpha_fix", _build_alpha),
    )
    registry.register(
        ServiceDefinition(
            "video_export",
            "EXR To Video",
            "EXR 序列导出视频",
            "toolbox",
            MutationMode.WRITES_OUTPUT,
            inputs=(InputSpec("folder", ResourceKind.DIRECTORY),),
            outputs=(OutputSpec("video_output_dir", ResourceKind.DIRECTORY),),
            params=(
                p("folder", "EXR 序列目录", ParamType.DIRECTORY, required=True, default=DEFAULT_OUTPUT_TOWN_DIR, group=UiGroup.REQUIRED),
                p("output_name", "视频文件名", ParamType.STRING, default="preview.mp4", group=UiGroup.BASIC),
                p("fps", "帧率", ParamType.INTEGER, default=60, minimum=1, group=UiGroup.BASIC),
                p("crf", "CRF", ParamType.INTEGER, default=None, minimum=0, maximum=51, group=UiGroup.ADVANCED),
                p("lossy", "有损编码", ParamType.BOOLEAN, default=False, group=UiGroup.ADVANCED),
                p("batch", "批量导出子目录", ParamType.BOOLEAN, default=False, group=UiGroup.ADVANCED),
                p("no_overwrite", "禁止覆盖", ParamType.BOOLEAN, default=False, group=UiGroup.ADVANCED),
            ),
            default_config={"folder": DEFAULT_OUTPUT_TOWN_DIR, "output_name": "preview.mp4", "fps": 60, "lossy": False, "batch": False, "no_overwrite": False},
        ),
        _tool_handler("video_export", _build_video),
    )


def _iter_files(root: Path, recursive: bool) -> Iterable[Path]:
    if recursive:
        for current_root, _, names in os.walk(root):
            for name in names:
                yield Path(current_root) / name
        return
    for child in root.iterdir():
        if child.is_file():
            yield child


def _rename_handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
    root = resolve_process_exr_path(_get(config, "path", "input", "input_root"))
    old = str(_get(config, "old", "from"))
    new = str(_get(config, "new", "to"))
    recursive = bool(_get(config, "recursive", default=False))
    if not old:
        raise ValueError("rename.old 不能为空")
    changed: List[Dict[str, str]] = []
    skipped: List[str] = []
    if not context.dry_run:
        for file_path in _iter_files(root, recursive):
            if old not in file_path.name:
                continue
            target = file_path.with_name(file_path.name.replace(old, new))
            if target.exists():
                skipped.append(str(target))
                continue
            file_path.rename(target)
            changed.append({"from": str(file_path), "to": str(target)})
    else:
        for file_path in _iter_files(root, recursive):
            if old in file_path.name:
                changed.append({"from": str(file_path), "to": str(file_path.with_name(file_path.name.replace(old, new)))})

    summary_path = context.step_dir / "rename_summary.json"
    write_json(summary_path, {"changed": changed, "skipped": skipped, "dry_run": context.dry_run})
    return TaskResult(
        service_type="rename",
        status="dry_run" if context.dry_run else "success",
        summary={"changed_count": len(changed), "skipped_count": len(skipped)},
        inputs=[ResourceRef.from_path("path", root, kind=ResourceKind.DIRECTORY, role="input")],
        outputs=[ResourceRef.from_path("path", root, kind=ResourceKind.DIRECTORY, role="output")],
        artifacts=[make_artifact("summary", summary_path, ResourceKind.JSON, "summary")],
        side_effects=[SideEffect(MutationMode.IN_PLACE, target=ResourceRef.from_path("path", root, kind=ResourceKind.DIRECTORY, role="target"), description="原地重命名文件")],
    )


def _stats_handler(config: Mapping[str, Any], context: ServiceContext) -> TaskResult:
    try:
        from process_exr.statRGreaterThanXAvgCount import compute_avg_for_folder
    except ModuleNotFoundError:
        from statRGreaterThanXAvgCount import compute_avg_for_folder  # type: ignore

    folder = resolve_process_exr_path(_get(config, "folder", "input", "input_root"))
    contains = str(_get(config, "contains", default="ShadowMap"))
    recursive = bool(_get(config, "recursive", default=True))
    threshold = float(_get(config, "threshold", "threshold_x", default=0.5))
    limit_files = _get(config, "limit_files", default=None)
    result = None if context.dry_run else compute_avg_for_folder(str(folder), contains, recursive, threshold, limit_files)
    summary = {
        "folder": str(folder),
        "contains": contains,
        "recursive": recursive,
        "threshold": threshold,
        "limit_files": limit_files,
        "result": result,
        "dry_run": context.dry_run,
    }
    summary_path = context.step_dir / "stats_summary.json"
    write_json(summary_path, summary)
    return TaskResult(
        service_type="stats_r_threshold",
        status="dry_run" if context.dry_run else "success",
        summary=summary,
        inputs=[ResourceRef.from_path("folder", folder, kind=ResourceKind.DIRECTORY, role="input")],
        artifacts=[make_artifact("summary", summary_path, ResourceKind.JSON, "summary")],
        side_effects=[SideEffect(MutationMode.REPORT_ONLY, description="统计 R 通道阈值结果")],
    )


def _register_direct_services(registry: ServiceRegistry) -> None:
    registry.register(
        ServiceDefinition(
            "rename",
            "Rename Files",
            "批量替换文件名字符串",
            "toolbox",
            MutationMode.IN_PLACE,
            inputs=(InputSpec("path", ResourceKind.DIRECTORY),),
            outputs=(OutputSpec("path", ResourceKind.DIRECTORY),),
            params=(
                p("path", "目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("old", "替换前", ParamType.STRING, required=True, default="", group=UiGroup.REQUIRED),
                p("new", "替换后", ParamType.STRING, required=True, default="", group=UiGroup.REQUIRED),
                p("recursive", "递归扫描", ParamType.BOOLEAN, default=False, group=UiGroup.BASIC),
            ),
            default_config={"path": DEFAULT_INPUT_DIR, "old": "", "new": "", "recursive": False},
        ),
        _rename_handler,
    )
    registry.register(
        ServiceDefinition(
            "stats_r_threshold",
            "R Threshold Stats",
            "统计 R 通道大于阈值的像素比例",
            "toolbox",
            MutationMode.REPORT_ONLY,
            inputs=(InputSpec("folder", ResourceKind.DIRECTORY),),
            outputs=(OutputSpec("summary", ResourceKind.REPORT, required=False),),
            params=(
                p("folder", "输入目录", ParamType.DIRECTORY, required=True, default=DEFAULT_INPUT_DIR, group=UiGroup.REQUIRED),
                p("contains", "文件名包含", ParamType.STRING, default="ShadowMap", group=UiGroup.BASIC),
                p("threshold", "R 阈值", ParamType.FLOAT, default=0.5, minimum=0, maximum=1, step=0.01, group=UiGroup.BASIC),
                p("recursive", "递归扫描", ParamType.BOOLEAN, default=True, group=UiGroup.ADVANCED),
                p("limit_files", "最多处理文件数", ParamType.INTEGER, default=None, minimum=1, group=UiGroup.DEBUG),
            ),
            default_config={"folder": DEFAULT_INPUT_DIR, "contains": "ShadowMap", "recursive": True, "threshold": 0.5, "limit_files": None},
        ),
        _stats_handler,
    )


def _register_control_services(registry: ServiceRegistry) -> None:
    registry.register(
        ServiceDefinition(
            "foreach",
            "For Each",
            "遍历数组，将当前项与索引注入子步骤变量；用于消费目录数组、序列数组等集合结果",
            "workflow",
            MutationMode.READ_ONLY,
            node_kind="control",
            params=(
                p("items", "遍历数组", ParamType.ARRAY, required=True, default=[], group=UiGroup.REQUIRED, description="例如 {{steps.batch_scene_1.summary.input_roots}}"),
                p("item_name", "当前项变量名", ParamType.STRING, default="item", group=UiGroup.BASIC, description="子步骤里可用 {{item}} 或你自定义的变量名"),
                p("index_name", "索引变量名", ParamType.STRING, default="index", group=UiGroup.BASIC),
            ),
            default_config={"items": [], "item_name": "item", "index_name": "index"},
            config_style="control_node",
        ),
        _foreach_handler,
    )