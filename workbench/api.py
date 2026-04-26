from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
import threading
from typing import Any, Dict, Mapping, Optional
from uuid import uuid4

try:
    from fastapi import Body, FastAPI, HTTPException, Query
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ModuleNotFoundError as exc:  # pragma: no cover - import-time dependency guard
    raise RuntimeError(
        "Web workbench 需要安装 fastapi 和 uvicorn。请先安装 process_exr/requirements.txt。"
    ) from exc

from .services import (
    DEFAULT_RUN_ROOT,
    PROCESS_EXR_DIR,
    ServiceContext,
    deep_merge,
    get_default_registry,
    read_json,
    resolve_workspace_path,
    write_json,
)
from .workflow import (
    WORKFLOW_LIBRARY_DIR,
    delete_workflow,
    list_workflows,
    load_workflow,
    make_run_id,
    preview_workflow,
    run_workflow,
    run_workflow_file,
    save_workflow,
    validate_workflow,
)


STATIC_DIR = Path(__file__).resolve().parent / "static"
RUN_JOB_LOCK = threading.Lock()
RUN_JOBS: Dict[str, Dict[str, Any]] = {}
MAX_RUN_EVENTS = 400

app = FastAPI(title="process_exr Workbench", version="0.1.0")


class WorkflowPayload(BaseModel):
    workflow: Optional[Dict[str, Any]] = None
    workflow_path: Optional[str] = None
    variables: Dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = False
    run_id: Optional[str] = None


class SaveWorkflowPayload(BaseModel):
    path: str
    workflow: Dict[str, Any]


class CreateWorkflowPayload(BaseModel):
    name: str = "New Workflow"
    description: str = ""
    path: Optional[str] = None


class CloneWorkflowPayload(BaseModel):
    source_path: str
    name: Optional[str] = None
    path: Optional[str] = None


class ServiceRunPayload(BaseModel):
    config: Dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = True
    run_id: Optional[str] = None
    step_id: Optional[str] = None


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _payload_dump(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def _job_snapshot(job: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "dry_run": job["dry_run"],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "updated_at": job.get("updated_at"),
        "cancel_requested": bool(job.get("cancel_requested")),
        "result": deepcopy(job.get("result")),
        "error": job.get("error"),
        "events": deepcopy(job.get("events") or []),
    }


def _append_job_event(job_id: str, event: Mapping[str, Any]) -> None:
    with RUN_JOB_LOCK:
        job = RUN_JOBS.get(job_id)
        if not job:
            return
        events = list(job.get("events") or [])
        events.append({
            "timestamp": _now_iso(),
            "sequence": len(events) + 1,
            **dict(event),
        })
        job["events"] = events[-MAX_RUN_EVENTS:]
        job["updated_at"] = _now_iso()


def _update_job(job_id: str, **changes: Any) -> None:
    with RUN_JOB_LOCK:
        job = RUN_JOBS.get(job_id)
        if not job:
            return
        job.update(changes)
        job["updated_at"] = _now_iso()


def _get_job_or_404(job_id: str) -> Dict[str, Any]:
    with RUN_JOB_LOCK:
        job = RUN_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"未知运行任务: {job_id}")
        return _job_snapshot(job)


def _run_workflow_job(job_id: str, payload_data: Dict[str, Any]) -> None:
    with RUN_JOB_LOCK:
        job = RUN_JOBS.get(job_id)
        cancel_event = job.get("cancel_event") if job else None
    _update_job(job_id, status="running", started_at=_now_iso())
    _append_job_event(job_id, {"type": "job_started", "message": "后台任务已启动"})
    try:
        payload = WorkflowPayload(**payload_data)
        if payload.workflow_path and payload.workflow is None:
            run_result = run_workflow_file(
                payload.workflow_path,
                variables=payload.variables,
                dry_run=payload.dry_run,
                run_id=payload.run_id,
                event_callback=lambda event: _append_job_event(job_id, event),
                cancel_event=cancel_event,
            )
        else:
            workflow = _resolve_payload_workflow(payload)
            validate_workflow(workflow)
            run_result = run_workflow(
                workflow,
                workflow_path=payload.workflow_path,
                variables=payload.variables,
                dry_run=payload.dry_run,
                run_id=payload.run_id,
                event_callback=lambda event: _append_job_event(job_id, event),
                cancel_event=cancel_event,
            )
        _update_job(
            job_id,
            status=run_result.status,
            finished_at=_now_iso(),
            result=run_result.to_dict(),
            error=run_result.error,
        )
    except Exception as exc:  # noqa: BLE001 - background worker error boundary
        _append_job_event(job_id, {"type": "workflow_completed", "status": "failed", "message": f"workflow 结束: failed ({exc})"})
        _update_job(job_id, status="failed", finished_at=_now_iso(), error=str(exc), result=None)


def _create_run_job(payload: WorkflowPayload) -> Dict[str, Any]:
    job_id = f"job_{make_run_id()}_{uuid4().hex[:6]}"
    payload_data = _payload_dump(payload)
    job = {
        "job_id": job_id,
        "status": "pending",
        "dry_run": bool(payload.dry_run),
        "created_at": _now_iso(),
        "started_at": None,
        "finished_at": None,
        "updated_at": _now_iso(),
        "cancel_requested": False,
        "result": None,
        "error": None,
        "events": [{"timestamp": _now_iso(), "sequence": 1, "type": "queued", "message": "任务已进入队列"}],
        "cancel_event": threading.Event(),
        "payload": payload_data,
        "thread": None,
    }
    worker = threading.Thread(target=_run_workflow_job, args=(job_id, payload_data), daemon=True)
    job["thread"] = worker
    with RUN_JOB_LOCK:
        RUN_JOBS[job_id] = job
    worker.start()
    return _get_job_or_404(job_id)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "process_exr_dir": str(PROCESS_EXR_DIR)}


@app.get("/api/services")
def services() -> Dict[str, Any]:
    registry = get_default_registry()
    return {"items": [definition.to_dict() for definition in registry.list()]}


@app.get("/api/services/{service_type}")
def service_schema(service_type: str) -> Dict[str, Any]:
    try:
        definition = get_default_registry().get(service_type)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"service": definition.to_dict()}


@app.post("/api/services/{service_type}/run")
def run_service(service_type: str, payload: ServiceRunPayload) -> Dict[str, Any]:
    try:
        registry = get_default_registry()
        definition = registry.get(service_type)
        config = deepcopy(definition.default_config)
        deep_merge(config, payload.config)
        run_id = payload.run_id or make_run_id()
        step_id = payload.step_id or service_type
        step_dir = DEFAULT_RUN_ROOT / "_toolbox" / run_id / _safe_name(step_id)
        result = registry.run(
            service_type,
            config,
            ServiceContext(step_id=step_id, step_dir=step_dir, dry_run=payload.dry_run),
        )
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()


@app.get("/api/workflows")
def workflows() -> Dict[str, Any]:
    return {"items": list_workflows()}


@app.post("/api/workflows/new")
def create_workflow(payload: CreateWorkflowPayload) -> Dict[str, Any]:
    try:
        workflow_id = _safe_name(payload.name or "new_workflow")
        workflow = _empty_workflow(workflow_id, payload.name, payload.description)
        target = payload.path or str(_unique_workflow_path(workflow_id))
        saved_path = save_workflow(target, workflow)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "path": str(saved_path), "workflow": workflow}


@app.post("/api/workflows/clone")
def clone_workflow(payload: CloneWorkflowPayload) -> Dict[str, Any]:
    try:
        source = load_workflow(payload.source_path)
        name = payload.name or f"{source.get('name') or source.get('id') or 'workflow'} Copy"
        workflow_id = _safe_name(name)
        cloned = deepcopy(source)
        cloned["id"] = workflow_id
        cloned["name"] = name
        target = payload.path or str(_unique_workflow_path(workflow_id))
        saved_path = save_workflow(target, cloned)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "path": str(saved_path), "workflow": cloned}


@app.get("/api/workflows/read")
def read_workflow(path: str = Query(...)) -> Dict[str, Any]:
    try:
        workflow = load_workflow(path)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"workflow": workflow, "path": str(resolve_workspace_path(path))}


@app.post("/api/workflows/save")
def write_workflow(payload: SaveWorkflowPayload) -> Dict[str, Any]:
    try:
        target = save_workflow(payload.path, payload.workflow)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "path": str(target)}


@app.delete("/api/workflows")
def remove_workflow(path: str = Query(...)) -> Dict[str, Any]:
    try:
        delete_workflow(path)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "path": path}


@app.post("/api/workflows/validate")
def validate(payload: WorkflowPayload) -> Dict[str, Any]:
    try:
        workflow = _resolve_payload_workflow(payload)
        validate_workflow(workflow)
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok"}


@app.post("/api/workflows/preview")
def preview(payload: WorkflowPayload) -> Dict[str, Any]:
    try:
        workflow = _resolve_payload_workflow(payload)
        validate_workflow(workflow)
        result = preview_workflow(
            workflow,
            workflow_path=payload.workflow_path,
            variables=payload.variables,
        )
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


@app.post("/api/workflows/run")
def run(payload: WorkflowPayload) -> Dict[str, Any]:
    try:
        if payload.workflow_path and payload.workflow is None:
            run_result = run_workflow_file(
                payload.workflow_path,
                variables=payload.variables,
                dry_run=payload.dry_run,
                run_id=payload.run_id,
            )
        else:
            workflow = _resolve_payload_workflow(payload)
            validate_workflow(workflow)
            run_result = run_workflow(
                workflow,
                workflow_path=payload.workflow_path,
                variables=payload.variables,
                dry_run=payload.dry_run,
                run_id=payload.run_id,
            )
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return run_result.to_dict()


@app.post("/api/workflows/run/async")
def run_async(payload: WorkflowPayload) -> Dict[str, Any]:
    try:
        if payload.workflow is not None:
            validate_workflow(payload.workflow)
        elif payload.workflow_path:
            validate_workflow(load_workflow(payload.workflow_path))
        else:
            raise ValueError("必须提供 workflow 或 workflow_path")
        return _create_run_job(payload)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workflows/run/jobs/{job_id}")
def run_job_status(job_id: str) -> Dict[str, Any]:
    return _get_job_or_404(job_id)


@app.post("/api/workflows/run/jobs/{job_id}/cancel")
def cancel_run_job(job_id: str) -> Dict[str, Any]:
    with RUN_JOB_LOCK:
        job = RUN_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"未知运行任务: {job_id}")
        if job["status"] in {"success", "dry_run", "failed", "cancelled"}:
            return _job_snapshot(job)
        job["cancel_requested"] = True
        if job["status"] in {"pending", "running"}:
            job["status"] = "cancelling"
        job["updated_at"] = _now_iso()
        cancel_event = job.get("cancel_event")
        if cancel_event:
            cancel_event.set()
    _append_job_event(job_id, {"type": "cancel_requested", "message": "已请求中止，当前步骤会尽快停止"})
    return _get_job_or_404(job_id)


@app.get("/api/files/json")
def read_json_file(path: str = Query(...)) -> Dict[str, Any]:
    try:
        resolved = resolve_workspace_path(path)
        return {"path": str(resolved), "data": read_json(resolved)}
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/files/list")
def list_files(path: str = Query("."), limit: int = Query(200, ge=1, le=1000)) -> Dict[str, Any]:
    try:
        resolved_limit = limit if isinstance(limit, int) else 200
        resolved = resolve_workspace_path(path)
        root = resolved if resolved.is_dir() else resolved.parent
        items = []
        if root.exists():
            for child in sorted(root.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))[:resolved_limit]:
                items.append(
                    {
                        "name": child.name,
                        "path": str(child),
                        "is_dir": child.is_dir(),
                        "suffix": child.suffix.lower(),
                        "size": child.stat().st_size if child.is_file() else None,
                    }
                )
        return {
            "path": str(root),
            "parent": str(root.parent) if root.parent != root else str(root),
            "items": items,
        }
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/files/json")
def write_json_file(path: str = Query(...), data: Mapping[str, Any] = Body(...)) -> Dict[str, Any]:
    try:
        resolved = resolve_workspace_path(path)
        write_json(resolved, data)
        return {"status": "ok", "path": str(resolved)}
    except Exception as exc:  # noqa: BLE001 - API error boundary
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_payload_workflow(payload: WorkflowPayload) -> Dict[str, Any]:
    if payload.workflow is not None:
        return payload.workflow
    if payload.workflow_path:
        return load_workflow(payload.workflow_path)
    raise ValueError("必须提供 workflow 或 workflow_path")


def _safe_name(raw: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in raw.strip())
    return safe.strip("._") or "workflow"


def _unique_workflow_path(workflow_id: str) -> Path:
    target_dir = WORKFLOW_LIBRARY_DIR / "user"
    candidate = target_dir / f"{workflow_id}.json"
    index = 2
    while candidate.exists():
        candidate = target_dir / f"{workflow_id}_{index}.json"
        index += 1
    return candidate


def _default_workflow_variables() -> Dict[str, Dict[str, Any]]:
    return {
        "scene": {"default": "Town"},
        "input_root": {"default": str((PROCESS_EXR_DIR / "input").resolve())},
        "output_root": {"default": str((PROCESS_EXR_DIR / "output" / "{{scene}}").resolve())},
    }


def _empty_workflow(workflow_id: str, name: str, description: str = "") -> Dict[str, Any]:
    return {
        "id": workflow_id,
        "name": name,
        "description": description,
        "variables": _default_workflow_variables(),
        "steps": [],
    }


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")