from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from .contracts import TaskResult, to_plain_data
from .path_templates import preview_render, render_object, resolve_variable_defaults
from .services import (
    DEFAULT_RUN_ROOT,
    PROCESS_EXR_DIR,
    WORKSPACE_ROOT,
    ServiceContext,
    ServiceRegistry,
    deep_merge,
    get_default_registry,
    read_json,
    resolve_workspace_path,
    write_json,
)


WORKFLOW_LIBRARY_DIR = PROCESS_EXR_DIR / "workflows"
RunEventCallback = Callable[[Dict[str, Any]], None]


@dataclass
class WorkflowRun:
    workflow_id: str
    run_id: str
    run_dir: Path
    status: str = "pending"
    variables: Dict[str, Any] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return to_plain_data(self)


def load_workflow(path: str | Path) -> Dict[str, Any]:
    return normalize_workflow_definition(read_json(resolve_workspace_path(path)))


def _normalize_step_definition(step: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = json.loads(json.dumps(step))
    step_type = str(normalized.get("type") or "")
    config = dict(normalized.get("config") or {})
    if step_type == "scene_list":
        normalized["type"] = "folder_discovery"
        input_root = config.get("input_root", "")
        config = {
            "input_root": input_root if isinstance(input_root, list) else [input_root],
            "patterns": config.get("patterns") or config.get("scenes") or [],
            "suffixes": [],
            "include": "",
            "exclude": "",
            "include_root_when_no_children": True,
        }
    elif step_type == "sequence_discovery":
        normalized["type"] = "folder_discovery"
        config = {
            "input_root": config.get("input_root", []),
            "patterns": config.get("patterns") or [],
            "suffixes": config.get("suffixes") or [],
            "include": config.get("include", ""),
            "exclude": config.get("exclude", ""),
            "include_root_when_no_children": bool(config.get("include_root_when_no_children", True)),
        }
    normalized["config"] = config
    if isinstance(normalized.get("steps"), list):
        normalized["steps"] = [_normalize_step_definition(child) for child in normalized.get("steps", [])]
    return normalized


def normalize_workflow_definition(workflow: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = json.loads(json.dumps(workflow))
    normalized["steps"] = [_normalize_step_definition(step) for step in normalized.get("steps", [])]
    return normalized


def save_workflow(path: str | Path, workflow: Mapping[str, Any]) -> Path:
    target = resolve_workspace_path(path)
    write_json(target, workflow)
    return target


def list_workflows(directory: str | Path = WORKFLOW_LIBRARY_DIR) -> List[Dict[str, Any]]:
    root = resolve_workspace_path(directory)
    if not root.exists():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        try:
            payload = read_json(path)
        except Exception as exc:  # noqa: BLE001 - report invalid user workflow files
            items.append({"path": str(path), "status": "invalid", "error": str(exc)})
            continue
        items.append(
            {
                "id": payload.get("id") or path.stem,
                "name": payload.get("name") or path.stem,
                "path": str(path),
                "description": payload.get("description", ""),
                "step_count": len(payload.get("steps", [])),
                "status": "ok",
            }
        )
    return items


def delete_workflow(path: str | Path) -> None:
    target = resolve_workspace_path(path)
    if target.exists():
        target.unlink()


def make_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def workflow_id(workflow: Mapping[str, Any], workflow_path: Optional[Path] = None) -> str:
    raw = workflow.get("id") or workflow.get("name") or (workflow_path.stem if workflow_path else "workflow")
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in str(raw))
    return safe.strip("._") or "workflow"


def build_variables(
    workflow: Mapping[str, Any],
    run_dir: Path,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    builtins = {
        "workspace_root": str(WORKSPACE_ROOT),
        "process_exr_dir": str(PROCESS_EXR_DIR),
        "run_root": str(run_dir),
    }
    return resolve_variable_defaults(
        workflow.get("variables", {}),
        builtins=builtins,
        overrides=overrides,
    )


def result_to_context(result: TaskResult) -> Dict[str, Any]:
    payload = result.to_dict()
    return payload_to_context(payload)


def payload_to_context(payload: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = dict(payload)
    if isinstance(normalized.get("outputs"), list):
        normalized["outputs"] = {item["id"]: item for item in normalized.get("outputs", [])}
    if isinstance(normalized.get("artifacts"), list):
        normalized["artifacts"] = {item["id"]: item for item in normalized.get("artifacts", [])}
    return normalized


def load_step_preset(step: Mapping[str, Any], workflow_dir: Path) -> Dict[str, Any]:
    preset = step.get("preset")
    if not preset:
        return {}

    preset_path = Path(str(preset))
    if not preset_path.is_absolute():
        candidate = (workflow_dir / preset_path).resolve()
        if candidate.exists():
            preset_path = candidate
        else:
            preset_path = resolve_workspace_path(preset_path)
    return read_json(preset_path)


def build_step_config(
    step: Mapping[str, Any],
    workflow_dir: Path,
    variables: Mapping[str, Any],
) -> Dict[str, Any]:
    config = load_step_preset(step, workflow_dir)
    step_config = step.get("config", {})
    if isinstance(step_config, Mapping):
        deep_merge(config, dict(step_config))
    overrides = step.get("overrides", {})
    if isinstance(overrides, Mapping):
        deep_merge(config, dict(overrides))
    return render_object(config, variables, strict=True)


def _validate_steps(steps: List[Any], location: str, seen: set[str]) -> None:
    for index, step in enumerate(steps, start=1):
        step_location = f"{location}[{index}]"
        if not isinstance(step, Mapping):
            raise ValueError(f"{step_location} 必须是对象")
        step_id = str(step.get("id") or "").strip()
        step_type = str(step.get("type") or "").strip()
        if not step_id:
            raise ValueError(f"{step_location} 缺少 id")
        if step_id in seen:
            raise ValueError(f"workflow step id 重复: {step_id}")
        if not step_type:
            raise ValueError(f"{step_location} 缺少 type")
        seen.add(step_id)
        child_steps = step.get("steps", [])
        if child_steps:
            if step_type != "foreach":
                raise ValueError(f"{step_location} 只有 foreach 节点允许嵌套 steps")
            if not isinstance(child_steps, list):
                raise ValueError(f"{step_location}.steps 必须是数组")
            _validate_steps(child_steps, f"{step_location}.steps", seen)


def validate_workflow(workflow: Mapping[str, Any]) -> None:
    steps = workflow.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("workflow.steps 必须是非空数组")
    _validate_steps(steps, "workflow.steps", set())


def _preview_steps(
    steps: List[Mapping[str, Any]],
    *,
    workflow_dir: Path,
    variables: Mapping[str, Any],
    step_context: Dict[str, Any],
    previews: List[Dict[str, Any]],
    depth: int = 0,
) -> None:
    for step in steps:
        local_vars = {**variables, "steps": step_context}
        raw_config = dict(load_step_preset(step, workflow_dir))
        if isinstance(step.get("config", {}), Mapping):
            deep_merge(raw_config, dict(step.get("config", {})))
        if isinstance(step.get("overrides", {}), Mapping):
            deep_merge(raw_config, dict(step.get("overrides", {})))
        preview = preview_render(raw_config, local_vars)
        step_id = str(step["id"])
        preview_item = {
            "id": step_id,
            "type": step["type"],
            "depth": depth,
            "rendered_config": preview.rendered,
            "used_variables": sorted(preview.used_variables),
            "missing_variables": sorted(preview.missing_variables),
        }
        child_previews: List[Dict[str, Any]] = []
        if step.get("type") == "foreach":
            rendered = preview.rendered if isinstance(preview.rendered, Mapping) else {}
            items = rendered.get("items") if isinstance(rendered.get("items"), list) else []
            item_name = str(rendered.get("item_name") or "item")
            index_name = str(rendered.get("index_name") or "index")
            preview_item["children"] = child_previews
            loop_variables = dict(variables)
            if items:
                loop_variables[item_name] = items[0]
                loop_variables[index_name] = 0
                loop_variables["loop"] = {"item": items[0], "index": 0, "step_id": step_id}
            _preview_steps(
                list(step.get("steps", [])),
                workflow_dir=workflow_dir,
                variables=loop_variables,
                step_context=dict(step_context),
                previews=child_previews,
                depth=depth + 1,
            )
            step_context[step_id] = payload_to_context({
                "status": "preview",
                "summary": {"iteration_count": len(items), "item_name": item_name, "index_name": index_name},
                "outputs": [],
                "artifacts": [],
            })
        else:
            step_context[step_id] = {"outputs": {}, "artifacts": {}, "status": "preview"}
        previews.append(preview_item)


def preview_workflow(
    workflow: Mapping[str, Any],
    *,
    workflow_path: Optional[str | Path] = None,
    variables: Optional[Mapping[str, Any]] = None,
    run_root: Path = DEFAULT_RUN_ROOT,
) -> Dict[str, Any]:
    normalized_workflow = normalize_workflow_definition(workflow)
    workflow_file = resolve_workspace_path(workflow_path) if workflow_path else None
    workflow_name = workflow_id(normalized_workflow)
    run_dir = run_root / workflow_name / "preview"
    resolved_variables = build_variables(normalized_workflow, run_dir, variables)
    previews: List[Dict[str, Any]] = []
    step_context: Dict[str, Any] = {}
    workflow_dir = workflow_file.parent if workflow_file else WORKFLOW_LIBRARY_DIR

    _preview_steps(
        list(normalized_workflow.get("steps", [])),
        workflow_dir=workflow_dir,
        variables=resolved_variables,
        step_context=step_context,
        previews=previews,
    )

    return {"variables": resolved_variables, "steps": previews}


def _render_step_result(result: TaskResult) -> Dict[str, Any]:
    return result.to_dict()


def _emit_event(callback: Optional[RunEventCallback], event_type: str, **payload: Any) -> None:
    if not callback:
        return
    callback({"type": event_type, **payload})


def _run_step_list(
    steps: List[Mapping[str, Any]],
    *,
    workflow_dir: Path,
    variables: Mapping[str, Any],
    registry: ServiceRegistry,
    dry_run: bool,
    steps_dir: Path,
    step_context: Dict[str, Any],
    last_context: Dict[str, Any],
    event_callback: Optional[RunEventCallback] = None,
    cancel_event: Any = None,
    depth: int = 0,
) -> tuple[List[Dict[str, Any]], Dict[str, Any], Optional[str], Optional[str]]:
    results: List[Dict[str, Any]] = []
    current_last = dict(last_context)
    total_steps = len(steps)
    for index, raw_step in enumerate(steps, start=1):
        if cancel_event and cancel_event.is_set():
            return results, current_last, "运行已中止", "cancelled"
        step_id = str(raw_step["id"])
        step_type = str(raw_step["type"])
        fail_strategy = str(raw_step.get("fail_strategy", "stop"))
        step_dir = steps_dir / f"{index:02d}_{step_id}"
        local_variables = {**variables, "steps": step_context, "last": current_last}
        _emit_event(
            event_callback,
            "step_started",
            step_id=step_id,
            step_type=step_type,
            index=index,
            total=total_steps,
            depth=depth,
            message=f"步骤 {index}/{total_steps}: {step_id} ({step_type})",
        )

        if step_type == "foreach":
            try:
                rendered_config = build_step_config(raw_step, workflow_dir, local_variables)
                write_json(step_dir / "rendered_config.json", rendered_config)
                base_result = registry.run(
                    step_type,
                    rendered_config,
                    ServiceContext(step_id=step_id, step_dir=step_dir, dry_run=dry_run, cancel_event=cancel_event),
                )
                items = rendered_config.get("items") if isinstance(rendered_config, Mapping) else []
                if not isinstance(items, list):
                    raise ValueError("foreach.items 必须渲染为数组")
                item_name = str(rendered_config.get("item_name") or "item") if isinstance(rendered_config, Mapping) else "item"
                index_name = str(rendered_config.get("index_name") or "index") if isinstance(rendered_config, Mapping) else "index"
                iteration_results: List[Dict[str, Any]] = []
                foreach_error: Optional[str] = None
                foreach_status = base_result.status
                _emit_event(
                    event_callback,
                    "foreach_started",
                    step_id=step_id,
                    step_type=step_type,
                    item_count=len(items),
                    depth=depth,
                    message=f"{step_id} 将遍历 {len(items)} 项",
                )
                if foreach_status == "cancelled":
                    foreach_error = base_result.error or "运行已中止"
                for iteration_index, item in enumerate(items):
                    if cancel_event and cancel_event.is_set():
                        foreach_status = "cancelled"
                        foreach_error = "运行已中止"
                        break
                    iteration_dir = step_dir / f"iter_{iteration_index:03d}"
                    iteration_steps_dir = iteration_dir / "steps"
                    iteration_context = dict(step_context)
                    iteration_variables = {
                        **variables,
                        item_name: item,
                        index_name: iteration_index,
                        "loop": {"item": item, "index": iteration_index, "step_id": step_id},
                    }
                    _emit_event(
                        event_callback,
                        "foreach_iteration_started",
                        step_id=step_id,
                        iteration_index=iteration_index,
                        iteration_total=len(items),
                        depth=depth,
                        item=item,
                        message=f"{step_id} 迭代 {iteration_index + 1}/{len(items)}",
                    )
                    child_results, child_last, child_error, child_status = _run_step_list(
                        list(raw_step.get("steps", [])),
                        workflow_dir=workflow_dir,
                        variables=iteration_variables,
                        registry=registry,
                        dry_run=dry_run,
                        steps_dir=iteration_steps_dir,
                        step_context=iteration_context,
                        last_context={},
                        event_callback=event_callback,
                        cancel_event=cancel_event,
                        depth=depth + 1,
                    )
                    iteration_status = child_status or ("dry_run" if dry_run else "success")
                    iteration_results.append(
                        {
                            "index": iteration_index,
                            "item": item,
                            "status": iteration_status,
                            "steps": child_results,
                        }
                    )
                    _emit_event(
                        event_callback,
                        "foreach_iteration_completed",
                        step_id=step_id,
                        iteration_index=iteration_index,
                        iteration_total=len(items),
                        depth=depth,
                        status=iteration_status,
                        message=f"{step_id} 迭代 {iteration_index + 1}/{len(items)}: {iteration_status}",
                    )
                    if child_status in {"failed", "cancelled"} or child_error:
                        foreach_status = child_status or "failed"
                        foreach_error = child_error
                        break
                    current_last = dict(child_last)
                foreach_summary = {
                    **dict(base_result.summary),
                    "iteration_count": len(items),
                    "child_step_count": len(raw_step.get("steps", [])),
                }
                result_payload = _render_step_result(base_result)
                result_payload["status"] = foreach_status
                result_payload["summary"] = foreach_summary
                result_payload["iterations"] = iteration_results
                if foreach_error:
                    result_payload["error"] = foreach_error
            except Exception as exc:  # noqa: BLE001
                result_payload = {
                    "service_type": step_type,
                    "status": "failed",
                    "error": str(exc),
                    "summary": {},
                    "outputs": [],
                    "artifacts": [],
                    "iterations": [],
                }
        else:
            try:
                rendered_config = build_step_config(raw_step, workflow_dir, local_variables)
                write_json(step_dir / "rendered_config.json", rendered_config)
                result = registry.run(
                    step_type,
                    rendered_config,
                    ServiceContext(step_id=step_id, step_dir=step_dir, dry_run=dry_run, cancel_event=cancel_event),
                )
            except Exception as exc:  # noqa: BLE001 - persist workflow step error for UI
                result = TaskResult(service_type=step_type, status="failed", error=str(exc))
            result_payload = _render_step_result(result)
            if result.ok:
                current_last = result_to_context(result)

        write_json(step_dir / "result.json", result_payload)
        results.append({"id": step_id, "type": step_type, "result": result_payload})
        step_context[step_id] = payload_to_context(result_payload)
        _emit_event(
            event_callback,
            "step_completed",
            step_id=step_id,
            step_type=step_type,
            index=index,
            total=total_steps,
            depth=depth,
            status=result_payload.get("status"),
            message=f"步骤 {index}/{total_steps}: {step_id} -> {result_payload.get('status')}",
        )

        if result_payload.get("status") not in {"success", "dry_run"}:
            if result_payload.get("status") == "cancelled":
                return results, current_last, str(result_payload.get("error") or "运行已中止"), "cancelled"
            if fail_strategy == "stop":
                return results, current_last, str(result_payload.get("error") or f"步骤失败: {step_id}"), "failed"
            if fail_strategy == "warn":
                continue

    return results, current_last, None, None


def run_workflow(
    workflow: Mapping[str, Any],
    *,
    workflow_path: Optional[str | Path] = None,
    variables: Optional[Mapping[str, Any]] = None,
    dry_run: bool = False,
    run_id: Optional[str] = None,
    run_root: Path = DEFAULT_RUN_ROOT,
    registry: Optional[ServiceRegistry] = None,
    event_callback: Optional[RunEventCallback] = None,
    cancel_event: Any = None,
) -> WorkflowRun:
    workflow = normalize_workflow_definition(workflow)
    validate_workflow(workflow)
    workflow_file = resolve_workspace_path(workflow_path) if workflow_path else None
    workflow_name = workflow_id(workflow, workflow_file)
    selected_run_id = run_id or make_run_id()
    run_dir = run_root / workflow_name / selected_run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_variables = build_variables(workflow, run_dir, variables)
    workflow_dir = workflow_file.parent if workflow_file else WORKFLOW_LIBRARY_DIR
    registry = registry or get_default_registry()

    run = WorkflowRun(
        workflow_id=workflow_name,
        run_id=selected_run_id,
        run_dir=run_dir,
        status="running",
        variables=resolved_variables,
    )
    write_json(run_dir / "workflow_snapshot.json", workflow)
    _emit_event(
        event_callback,
        "workflow_started",
        workflow_id=workflow_name,
        run_id=selected_run_id,
        dry_run=dry_run,
        step_count=len(workflow.get("steps", [])),
        run_dir=str(run_dir),
        message=f"workflow 启动: {workflow_name} ({'dry-run' if dry_run else 'run'})",
    )

    step_context: Dict[str, Any] = {}
    step_results, _, error, terminal_status = _run_step_list(
        list(workflow["steps"]),
        workflow_dir=workflow_dir,
        variables=resolved_variables,
        registry=registry,
        dry_run=dry_run,
        steps_dir=run_dir / "steps",
        step_context=step_context,
        last_context={},
        event_callback=event_callback,
        cancel_event=cancel_event,
    )
    run.steps = step_results
    if error:
        run.status = terminal_status or "failed"
        run.error = error

    if run.status == "running":
        run.status = "dry_run" if dry_run else "success"
    write_json(run_dir / "run.json", run.to_dict())
    _emit_event(
        event_callback,
        "workflow_completed",
        workflow_id=workflow_name,
        run_id=selected_run_id,
        status=run.status,
        error=run.error,
        run_dir=str(run_dir),
        message=f"workflow 结束: {run.status}",
    )
    return run


def run_workflow_file(
    workflow_path: str | Path,
    *,
    variables: Optional[Mapping[str, Any]] = None,
    dry_run: bool = False,
    run_id: Optional[str] = None,
    event_callback: Optional[RunEventCallback] = None,
    cancel_event: Any = None,
) -> WorkflowRun:
    workflow_file = resolve_workspace_path(workflow_path)
    workflow = load_workflow(workflow_file)
    return run_workflow(
        workflow,
        workflow_path=workflow_file,
        variables=variables,
        dry_run=dry_run,
        run_id=run_id,
        event_callback=event_callback,
        cancel_event=cancel_event,
    )