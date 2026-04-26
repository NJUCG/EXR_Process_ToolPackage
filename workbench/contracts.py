from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


class ResourceKind(str, Enum):
    FILE = "file"
    DIRECTORY = "directory"
    DIRECTORY_LIST = "directory_list"
    SEQUENCE_ROOT = "sequence_root"
    SEQUENCE_LIST = "sequence_list"
    SEQUENCE_PAIR_LIST = "sequence_pair_list"
    BUFFER_SET = "buffer_set"
    SCENE_LIST = "scene_list"
    EXR_SEQUENCE = "exr_sequence"
    REPORT = "report"
    VIDEO = "video"
    JSON = "json"
    LOG = "log"
    UNKNOWN = "unknown"


class MutationMode(str, Enum):
    READ_ONLY = "read_only"
    WRITES_OUTPUT = "writes_output"
    IN_PLACE = "in_place"
    REPORT_ONLY = "report_only"


class PathPolicy(str, Enum):
    ABSOLUTE = "absolute"
    WORKSPACE_RELATIVE = "workspace_relative"
    PROCESS_EXR_RELATIVE = "process_exr_relative"
    RUN_RELATIVE = "run_relative"


class ParamType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    ENUM = "enum"
    PATH = "path"
    FILE = "file"
    DIRECTORY = "directory"
    ARRAY = "array"
    OBJECT = "object"


class UiGroup(str, Enum):
    REQUIRED = "required"
    BASIC = "basic"
    ADVANCED = "advanced"
    DEBUG = "debug"


class UiControl(str, Enum):
    TEXT = "text"
    NUMBER = "number"
    CHECKBOX = "checkbox"
    SELECT = "select"
    TEXTAREA = "textarea"
    PATH = "path"
    FILE = "file"
    DIRECTORY = "directory"


@dataclass(frozen=True)
class ResourceRef:
    id: str
    path: str
    kind: ResourceKind = ResourceKind.UNKNOWN
    role: str = ""
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_path(
        cls,
        resource_id: str,
        path: str | Path,
        *,
        kind: ResourceKind = ResourceKind.UNKNOWN,
        role: str = "",
        description: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "ResourceRef":
        return cls(
            id=resource_id,
            path=str(path),
            kind=kind,
            role=role,
            description=description,
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class InputSpec:
    id: str
    kind: ResourceKind
    required: bool = True
    description: str = ""
    path_policy: PathPolicy = PathPolicy.ABSOLUTE


@dataclass(frozen=True)
class OutputSpec:
    id: str
    kind: ResourceKind
    required: bool = True
    description: str = ""
    path_policy: PathPolicy = PathPolicy.ABSOLUTE


@dataclass(frozen=True)
class ParamSpec:
    id: str
    label: str
    param_type: ParamType = ParamType.STRING
    required: bool = False
    default: Any = None
    description: str = ""
    group: UiGroup = UiGroup.BASIC
    control: UiControl = UiControl.TEXT
    enum_values: List[str] = field(default_factory=list)
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    placeholder: str = ""
    path_policy: PathPolicy = PathPolicy.PROCESS_EXR_RELATIVE


@dataclass(frozen=True)
class PresetMetadata:
    id: str
    label: str
    description: str = ""
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArtifactBinding:
    target_param: str
    from_step: str
    output_id: str
    description: str = ""


@dataclass(frozen=True)
class ArtifactRef(ResourceRef):
    pass


@dataclass(frozen=True)
class SideEffect:
    kind: MutationMode
    target: Optional[ResourceRef] = None
    description: str = ""


@dataclass
class TaskResult:
    service_type: str
    status: str
    summary: Dict[str, Any] = field(default_factory=dict)
    inputs: List[ResourceRef] = field(default_factory=list)
    outputs: List[ResourceRef] = field(default_factory=list)
    artifacts: List[ArtifactRef] = field(default_factory=list)
    side_effects: List[SideEffect] = field(default_factory=list)
    return_code: Optional[int] = None
    command: List[str] = field(default_factory=list)
    stdout_log: Optional[str] = None
    stderr_log: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status in {"success", "dry_run"}

    def output_map(self) -> Dict[str, ResourceRef]:
        return {item.id: item for item in self.outputs}

    def artifact_map(self) -> Dict[str, ArtifactRef]:
        return {item.id: item for item in self.artifacts}

    def to_dict(self) -> Dict[str, Any]:
        return to_plain_data(self)


def to_plain_data(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {key: to_plain_data(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): to_plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_data(item) for item in value]
    return value