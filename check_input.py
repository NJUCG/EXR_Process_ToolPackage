import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from process import (
    discover_sequences,
    find_buffer,
    group_buffers_by_name,
    list_configs,
    load_buffer,
    relocate_input_to_staging,
    resolve_cli_path,
    resolve_config_path,
    resolve_input_staging_dir,
    resolve_runtime_path,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = SCRIPT_DIR / "configs" / "checks"
DEFAULT_REPORT_OUTPUT_DIR = SCRIPT_DIR / "output" / "check_reports"
SUPPORTED_RULE_TYPES = {
    "finite_ratio_min",
    "min_value",
    "value_range_ratio",
    "nonzero_pixel_ratio_min",
    "max_channel_std_min",
    "integer_like_ratio_min",
    "near_value_ratio_max",
    "vector_norm_range_ratio",
}


@dataclass
class Issue:
    sequence_name: str
    frame_id: str
    buffer_name: str
    rule_name: str
    severity: str
    observed: str
    message: str
    sequence_dir: str
    file_name: str
    file_path: str


class ExrStats:
    def __init__(self, image: np.ndarray):
        data = np.asarray(image, dtype=np.float32)
        if data.ndim == 2:
            data = data[:, :, np.newaxis]
        elif data.ndim != 3:
            raise ValueError(f"不支持的图像维度: {data.ndim}")

        self.data = data
        self.height, self.width, self.channel_count = data.shape
        self.finite_mask = np.isfinite(data)
        self.total_value_count = int(data.size)
        self.total_pixel_count = int(self.height * self.width)
        self.finite_value_count = int(np.count_nonzero(self.finite_mask))
        self.nonfinite_count = self.total_value_count - self.finite_value_count
        self.finite_ratio = (
            float(self.finite_value_count) / float(self.total_value_count)
            if self.total_value_count
            else 0.0
        )

    def _resolve_channels(self, channels: Optional[Sequence[int]]) -> List[int]:
        if channels is None:
            return list(range(self.channel_count))

        resolved: List[int] = []
        for channel in channels:
            if not isinstance(channel, int):
                raise ValueError(f"channels 必须是整数数组，当前值: {channel!r}")
            if channel < 0 or channel >= self.channel_count:
                raise ValueError(
                    f"channels 存在越界索引 {channel}，当前图像通道数: {self.channel_count}"
                )
            resolved.append(channel)
        return resolved

    def _select(self, channels: Optional[Sequence[int]]) -> np.ndarray:
        indices = self._resolve_channels(channels)
        return self.data[:, :, indices]

    def finite_values(self, channels: Optional[Sequence[int]] = None) -> np.ndarray:
        selected = self._select(channels)
        finite_mask = np.isfinite(selected)
        return selected[finite_mask]

    def min_value(self, channels: Optional[Sequence[int]] = None) -> float:
        values = self.finite_values(channels)
        if values.size == 0:
            return float("nan")
        return float(np.min(values))

    def value_range_ratio(
        self,
        min_value: float,
        max_value: float,
        channels: Optional[Sequence[int]] = None,
        tolerance: float = 0.0,
    ) -> float:
        values = self.finite_values(channels)
        if values.size == 0:
            return 0.0
        in_range = (values >= (min_value - tolerance)) & (values <= (max_value + tolerance))
        return float(np.count_nonzero(in_range)) / float(values.size)

    def nonzero_pixel_ratio(
        self,
        epsilon: float = 1e-6,
        channels: Optional[Sequence[int]] = None,
    ) -> float:
        selected = self._select(channels)
        finite_any = np.any(np.isfinite(selected), axis=2)
        valid_pixels = int(np.count_nonzero(finite_any))
        if valid_pixels == 0:
            return 0.0
        active = np.any(np.isfinite(selected) & (np.abs(selected) > epsilon), axis=2)
        return float(np.count_nonzero(active)) / float(valid_pixels)

    def max_channel_std(self, channels: Optional[Sequence[int]] = None) -> float:
        selected = self._select(channels)
        std_values: List[float] = []
        for index in range(selected.shape[2]):
            channel = selected[:, :, index]
            finite_values = channel[np.isfinite(channel)]
            if finite_values.size == 0:
                std_values.append(0.0)
                continue
            std_values.append(float(np.std(finite_values, dtype=np.float64)))
        return max(std_values, default=0.0)

    def integer_like_ratio(
        self,
        tolerance: float = 1e-4,
        channels: Optional[Sequence[int]] = None,
    ) -> float:
        values = self.finite_values(channels)
        if values.size == 0:
            return 0.0
        integer_like = np.abs(values - np.round(values)) <= tolerance
        return float(np.count_nonzero(integer_like)) / float(values.size)

    def near_value_ratio(
        self,
        target: float,
        tolerance: float = 1e-6,
        channels: Optional[Sequence[int]] = None,
    ) -> float:
        values = self.finite_values(channels)
        if values.size == 0:
            return 0.0
        near_value = np.abs(values - target) <= tolerance
        return float(np.count_nonzero(near_value)) / float(values.size)

    def vector_norm_range_ratio(
        self,
        min_norm: float,
        max_norm: float,
        channels: Optional[Sequence[int]] = None,
    ) -> float:
        selected = self._select(channels)
        finite_pixels = np.all(np.isfinite(selected), axis=2)
        valid_count = int(np.count_nonzero(finite_pixels))
        if valid_count == 0:
            return 0.0
        vectors = selected[finite_pixels]
        norms = np.linalg.norm(vectors, axis=1)
        in_range = (norms >= min_norm) & (norms <= max_norm)
        return float(np.count_nonzero(in_range)) / float(valid_count)


def display_sequence_name(sequence_name: str, sequence_input_dir: str) -> str:
    if sequence_name:
        return sequence_name
    base_name = Path(sequence_input_dir).name.strip()
    return base_name or "<root>"


def format_float(value: float) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.6f}"


def format_ratio(passed: int, total: int) -> str:
    if total <= 0:
        return "n/a"
    percent = (passed / total) * 100.0
    return f"{passed}/{total} ({percent:.1f}%)"


def normalize_rule(rule: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(rule)
    normalized.setdefault("name", normalized.get("type", "unnamed_rule"))
    normalized.setdefault("severity", "error")
    return normalized


def validate_rule(buffer_name: str, rule: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(rule, dict):
        raise ValueError(f"buffer {buffer_name} 的规则必须是对象")

    normalized = normalize_rule(rule)
    rule_type = normalized.get("type")
    if rule_type not in SUPPORTED_RULE_TYPES:
        raise ValueError(f"buffer {buffer_name} 使用了不支持的规则类型: {rule_type}")

    if not isinstance(normalized["name"], str) or not normalized["name"].strip():
        raise ValueError(f"buffer {buffer_name} 的规则 name 必须是非空字符串")

    severity = normalized["severity"]
    if severity not in {"error", "warning"}:
        raise ValueError(f"buffer {buffer_name} 的规则 {normalized['name']} severity 只能是 error 或 warning")

    channels = normalized.get("channels")
    if channels is not None:
        if not isinstance(channels, list) or not channels:
            raise ValueError(f"buffer {buffer_name} 的规则 {normalized['name']} channels 必须是非空整数数组")
        if not all(isinstance(item, int) and item >= 0 for item in channels):
            raise ValueError(f"buffer {buffer_name} 的规则 {normalized['name']} channels 必须是非负整数数组")

    return normalized


def load_check_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = ["input_root", "buffer_checks"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"检查配置缺少必填项: {missing}")

    sample_ratio = config.get("sample_ratio", 0.03)
    if not isinstance(sample_ratio, (int, float)) or sample_ratio <= 0 or sample_ratio > 1:
        raise ValueError("sample_ratio 必须是 (0, 1] 范围内的数字")
    config["sample_ratio"] = float(sample_ratio)

    min_samples = config.get("min_samples", 1)
    if not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError("min_samples 必须是 >= 1 的整数")
    config["min_samples"] = min_samples

    max_samples = config.get("max_samples")
    if max_samples is not None:
        if not isinstance(max_samples, int) or max_samples < 1:
            raise ValueError("max_samples 必须是 >= 1 的整数")

    sampling_mode = config.get("sampling_mode", "uniform")
    if sampling_mode != "uniform":
        raise ValueError("当前仅支持 sampling_mode = uniform")
    config["sampling_mode"] = sampling_mode

    print_top_issues = config.get("print_top_issues", 20)
    if not isinstance(print_top_issues, int) or print_top_issues < 0:
        raise ValueError("print_top_issues 必须是 >= 0 的整数")
    config["print_top_issues"] = print_top_issues

    report_output_dir = config.get("report_output_dir", str(DEFAULT_REPORT_OUTPUT_DIR))
    if not isinstance(report_output_dir, str) or not report_output_dir.strip():
        raise ValueError("report_output_dir 必须是非空字符串")
    config["report_output_dir"] = report_output_dir

    report_category_examples = config.get("report_category_examples", 10)
    if not isinstance(report_category_examples, int) or report_category_examples < 1:
        raise ValueError("report_category_examples 必须是 >= 1 的整数")
    config["report_category_examples"] = report_category_examples

    suffixes = config.get("subfolder_suffixes")
    if suffixes is not None:
        if not isinstance(suffixes, list) or not all(isinstance(item, str) for item in suffixes):
            raise ValueError("subfolder_suffixes 必须是字符串数组")

    relocate = config.get("relocate_input_before_run", False)
    if not isinstance(relocate, bool):
        raise ValueError("relocate_input_before_run 必须是布尔值")
    config["relocate_input_before_run"] = relocate

    if "input_staging_dir" in config:
        staging_dir = config["input_staging_dir"]
        if not isinstance(staging_dir, str) or not staging_dir.strip():
            raise ValueError("input_staging_dir 必须是非空字符串")

    buffer_checks = config["buffer_checks"]
    if not isinstance(buffer_checks, dict) or not buffer_checks:
        raise ValueError("buffer_checks 必须是非空对象")

    normalized_checks: Dict[str, Dict[str, Any]] = {}
    for buffer_name, buffer_config in buffer_checks.items():
        if not isinstance(buffer_name, str) or not buffer_name.strip():
            raise ValueError("buffer_checks 的键必须是非空字符串")
        if not isinstance(buffer_config, dict):
            raise ValueError(f"buffer {buffer_name} 的配置必须是对象")

        required_flag = buffer_config.get("required", True)
        if not isinstance(required_flag, bool):
            raise ValueError(f"buffer {buffer_name} 的 required 必须是布尔值")

        rules = buffer_config.get("rules", [])
        if not isinstance(rules, list):
            raise ValueError(f"buffer {buffer_name} 的 rules 必须是数组")

        normalized_checks[buffer_name] = {
            "required": required_flag,
            "rules": [validate_rule(buffer_name, rule) for rule in rules],
        }

    config["buffer_checks"] = normalized_checks
    return config


def sorted_frame_ids(grouped_files: Dict[str, List[str]]) -> List[str]:
    def frame_sort_key(frame_id: str) -> Tuple[int, str]:
        if frame_id.isdigit():
            return (0, f"{int(frame_id):010d}")
        return (1, frame_id)

    return sorted(grouped_files.keys(), key=frame_sort_key)


def choose_uniform_samples(frame_ids: Sequence[str], sample_count: int) -> List[str]:
    total = len(frame_ids)
    if total == 0 or sample_count <= 0:
        return []
    if sample_count >= total:
        return list(frame_ids)

    indices: List[int] = []
    used = set()
    for index in range(sample_count):
        candidate = int(((index + 0.5) * total) / sample_count)
        candidate = min(total - 1, max(0, candidate))
        while candidate in used and candidate < total - 1:
            candidate += 1
        while candidate in used and candidate > 0:
            candidate -= 1
        used.add(candidate)
        indices.append(candidate)

    return [frame_ids[index] for index in sorted(indices)]


def compute_sample_ids(frame_ids: Sequence[str], config: Dict[str, Any]) -> List[str]:
    total = len(frame_ids)
    if total == 0:
        return []

    sample_count = max(config["min_samples"], int(math.ceil(total * config["sample_ratio"])))
    max_samples = config.get("max_samples")
    if max_samples is not None:
        sample_count = min(sample_count, max_samples)
    sample_count = min(sample_count, total)
    return choose_uniform_samples(frame_ids, sample_count)


def init_sequence_summary(total_frames: int, sampled_frames: int) -> Dict[str, int]:
    return {
        "total_frames": total_frames,
        "sampled_frames": sampled_frames,
        "required_expected": 0,
        "present_count": 0,
        "read_success_count": 0,
        "rule_total": 0,
        "rule_pass": 0,
        "issue_count": 0,
    }


def init_buffer_summary() -> Dict[str, int]:
    return {
        "required_expected": 0,
        "present_count": 0,
        "read_success_count": 0,
        "rule_total": 0,
        "rule_pass": 0,
    }


def ensure_rule_summary(
    rule_summaries: Dict[Tuple[str, str], Dict[str, Any]],
    buffer_name: str,
    rule_name: str,
    severity: str,
) -> Dict[str, Any]:
    key = (buffer_name, rule_name)
    if key not in rule_summaries:
        rule_summaries[key] = {
            "severity": severity,
            "passed": 0,
            "total": 0,
            "example": "",
        }
    return rule_summaries[key]


def record_rule_result(
    sequence_summary: Dict[str, int],
    buffer_summary: Dict[str, int],
    rule_summary: Dict[str, Any],
    issues: List[Issue],
    sequence_name: str,
    frame_id: str,
    buffer_name: str,
    rule_name: str,
    severity: str,
    passed: bool,
    observed: str,
    message: str,
    sequence_dir: str,
    file_name: str,
    file_path: str,
) -> None:
    sequence_summary["rule_total"] += 1
    buffer_summary["rule_total"] += 1
    rule_summary["total"] += 1

    if passed:
        sequence_summary["rule_pass"] += 1
        buffer_summary["rule_pass"] += 1
        rule_summary["passed"] += 1
        return

    sequence_summary["issue_count"] += 1
    if not rule_summary["example"]:
        rule_summary["example"] = observed
    issues.append(
        Issue(
            sequence_name=sequence_name,
            frame_id=frame_id,
            buffer_name=buffer_name,
            rule_name=rule_name,
            severity=severity,
            observed=observed,
            message=message,
            sequence_dir=sequence_dir,
            file_name=file_name,
            file_path=file_path,
        )
    )


def build_issue_location(issue: Issue) -> str:
    if issue.file_path:
        return issue.file_path
    return f"{issue.sequence_dir} :: {issue.buffer_name}.{issue.frame_id}.exr"


def round_ratio(value: float) -> float:
    return round(value, 6)


def build_report_payload(
    config_path: str,
    config: Dict[str, Any],
    sequence_summaries: Dict[str, Dict[str, int]],
    buffer_summaries: Dict[str, Dict[str, int]],
    rule_summaries: Dict[Tuple[str, str], Dict[str, Any]],
    issues: List[Issue],
) -> Dict[str, Any]:
    total_frames = sum(item["total_frames"] for item in sequence_summaries.values())
    sampled_frames = sum(item["sampled_frames"] for item in sequence_summaries.values())
    total_rule_pass = sum(item["rule_pass"] for item in sequence_summaries.values())
    total_rule_total = sum(item["rule_total"] for item in sequence_summaries.values())
    pass_ratio = (float(total_rule_pass) / float(total_rule_total)) if total_rule_total else 0.0

    issue_categories: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    category_example_limit = config["report_category_examples"]
    for issue in issues:
        key = (issue.buffer_name, issue.rule_name, issue.severity, issue.message)
        if key not in issue_categories:
            issue_categories[key] = {
                "buffer_name": issue.buffer_name,
                "rule_name": issue.rule_name,
                "severity": issue.severity,
                "message": issue.message,
                "count": 0,
                "example_files": [],
            }
        entry = issue_categories[key]
        entry["count"] += 1
        location = build_issue_location(issue)
        if location not in entry["example_files"] and len(entry["example_files"]) < category_example_limit:
            entry["example_files"].append(location)

    serialized_rules: List[Dict[str, Any]] = []
    for (buffer_name, rule_name), summary in sorted(rule_summaries.items()):
        total = int(summary["total"])
        passed = int(summary["passed"])
        serialized_rules.append(
            {
                "buffer_name": buffer_name,
                "rule_name": rule_name,
                "severity": str(summary["severity"]),
                "passed": passed,
                "total": total,
                "pass_ratio": round_ratio((passed / total) if total else 0.0),
                "example": str(summary["example"]),
            }
        )

    serialized_issues = [
        {
            "sequence_name": issue.sequence_name,
            "frame_id": issue.frame_id,
            "buffer_name": issue.buffer_name,
            "rule_name": issue.rule_name,
            "severity": issue.severity,
            "message": issue.message,
            "observed": issue.observed,
            "sequence_dir": issue.sequence_dir,
            "file_name": issue.file_name,
            "file_path": issue.file_path,
        }
        for issue in issues
    ]

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": str(Path(config_path).resolve()),
        "input_root": str(resolve_runtime_path(config["input_root"])),
        "sample_ratio": config["sample_ratio"],
        "global_summary": {
            "sequence_count": len(sequence_summaries),
            "total_frames": total_frames,
            "sampled_frames": sampled_frames,
            "rule_pass": total_rule_pass,
            "rule_total": total_rule_total,
            "rule_pass_ratio": round_ratio(pass_ratio),
            "issue_count": len(issues),
        },
        "sequence_summaries": sequence_summaries,
        "buffer_summaries": buffer_summaries,
        "rule_summaries": serialized_rules,
        "issue_categories": sorted(
            issue_categories.values(),
            key=lambda item: (-int(item["count"]), item["buffer_name"], item["rule_name"]),
        ),
        "issues": serialized_issues,
    }


def write_json_report(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_issue_csv(path: Path, issues: List[Issue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "sequence_name",
        "frame_id",
        "buffer_name",
        "rule_name",
        "severity",
        "message",
        "observed",
        "sequence_dir",
        "file_name",
        "file_path",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for issue in issues:
            writer.writerow(
                {
                    "sequence_name": issue.sequence_name,
                    "frame_id": issue.frame_id,
                    "buffer_name": issue.buffer_name,
                    "rule_name": issue.rule_name,
                    "severity": issue.severity,
                    "message": issue.message,
                    "observed": issue.observed,
                    "sequence_dir": issue.sequence_dir,
                    "file_name": issue.file_name,
                    "file_path": issue.file_path,
                }
            )


def write_markdown_report(path: Path, payload: Dict[str, Any]) -> None:
    lines: List[str] = []
    lines.append("# EXR 检查报告")
    lines.append("")
    lines.append(f"- 生成时间: {payload['generated_at']}")
    lines.append(f"- 配置文件: {payload['config_path']}")
    lines.append(f"- 输入根目录: {payload['input_root']}")
    lines.append("")

    global_summary = payload["global_summary"]
    lines.append("## 全局汇总")
    lines.append("")
    lines.append(f"- 序列数: {global_summary['sequence_count']}")
    lines.append(f"- 总帧数: {global_summary['total_frames']}")
    lines.append(f"- 抽样帧数: {global_summary['sampled_frames']}")
    lines.append(
        f"- 规则通过率: {global_summary['rule_pass']}/{global_summary['rule_total']} "
        f"({global_summary['rule_pass_ratio'] * 100:.1f}%)"
    )
    lines.append(f"- 异常数量: {global_summary['issue_count']}")
    lines.append("")

    lines.append("## 错误分类")
    lines.append("")
    if payload["issue_categories"]:
        for category in payload["issue_categories"]:
            lines.append(
                f"### {category['buffer_name']}.{category['rule_name']} [{category['severity']}] x {category['count']}"
            )
            lines.append("")
            lines.append(f"- 说明: {category['message']}")
            if category["example_files"]:
                lines.append("- 相关文件:")
                for item in category["example_files"]:
                    lines.append(f"  - {item}")
            lines.append("")
    else:
        lines.append("未发现异常。")
        lines.append("")

    lines.append("## 异常明细")
    lines.append("")
    if payload["issues"]:
        for issue in payload["issues"]:
            file_text = issue["file_path"] or issue["sequence_dir"]
            lines.append(
                f"- 序列 {issue['sequence_name']}，帧 {issue['frame_id']}，buffer {issue['buffer_name']}，"
                f"规则 {issue['rule_name']} [{issue['severity']}]，文件: {file_text}，"
                f"观测: {issue['observed']}，原因: {issue['message']}"
            )
    else:
        lines.append("- 无异常")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report_files(
    config_path: str,
    config: Dict[str, Any],
    sequence_summaries: Dict[str, Dict[str, int]],
    buffer_summaries: Dict[str, Dict[str, int]],
    rule_summaries: Dict[Tuple[str, str], Dict[str, Any]],
    issues: List[Issue],
) -> Dict[str, str]:
    report_root = Path(resolve_runtime_path(config["report_output_dir"]))
    config_stem = Path(config_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = report_root / config_stem / timestamp
    payload = build_report_payload(
        config_path,
        config,
        sequence_summaries,
        buffer_summaries,
        rule_summaries,
        issues,
    )

    json_path = report_dir / "summary.json"
    csv_path = report_dir / "issues.csv"
    markdown_path = report_dir / "report.md"

    write_json_report(json_path, payload)
    write_issue_csv(csv_path, issues)
    write_markdown_report(markdown_path, payload)

    return {
        "report_dir": str(report_dir),
        "summary_json": str(json_path),
        "issues_csv": str(csv_path),
        "report_markdown": str(markdown_path),
    }


def evaluate_rule(stats: ExrStats, rule: Dict[str, Any]) -> Tuple[bool, str, str]:
    rule_type = rule["type"]
    channels = rule.get("channels")

    if rule_type == "finite_ratio_min":
        min_ratio = float(rule["min_ratio"])
        observed_value = stats.finite_ratio
        passed = observed_value >= min_ratio
        observed = f"finite_ratio={format_float(observed_value)}"
        message = f"有限值比例低于阈值 {format_float(min_ratio)}"
        return passed, observed, message

    if rule_type == "min_value":
        min_allowed = float(rule["min_allowed"])
        tolerance = float(rule.get("tolerance", 0.0))
        observed_value = stats.min_value(channels)
        passed = math.isfinite(observed_value) and observed_value >= (min_allowed - tolerance)
        observed = f"min_value={format_float(observed_value)}"
        message = f"最小值低于阈值 {format_float(min_allowed)}"
        return passed, observed, message

    if rule_type == "value_range_ratio":
        min_value = float(rule["min_value"])
        max_value = float(rule["max_value"])
        min_ratio = float(rule["min_ratio"])
        tolerance = float(rule.get("tolerance", 0.0))
        observed_value = stats.value_range_ratio(min_value, max_value, channels, tolerance)
        passed = observed_value >= min_ratio
        observed = f"in_range_ratio={format_float(observed_value)}"
        message = (
            f"落在区间 [{format_float(min_value)}, {format_float(max_value)}] 的比例低于 "
            f"{format_float(min_ratio)}"
        )
        return passed, observed, message

    if rule_type == "nonzero_pixel_ratio_min":
        min_ratio = float(rule["min_ratio"])
        epsilon = float(rule.get("epsilon", 1e-6))
        observed_value = stats.nonzero_pixel_ratio(epsilon, channels)
        passed = observed_value >= min_ratio
        observed = f"nonzero_pixel_ratio={format_float(observed_value)}"
        message = f"非零像素比例低于阈值 {format_float(min_ratio)}"
        return passed, observed, message

    if rule_type == "max_channel_std_min":
        min_value = float(rule["min_value"])
        observed_value = stats.max_channel_std(channels)
        passed = observed_value >= min_value
        observed = f"max_channel_std={format_float(observed_value)}"
        message = f"空间变化不足，最大通道标准差低于 {format_float(min_value)}"
        return passed, observed, message

    if rule_type == "integer_like_ratio_min":
        min_ratio = float(rule["min_ratio"])
        tolerance = float(rule.get("tolerance", 1e-4))
        observed_value = stats.integer_like_ratio(tolerance, channels)
        passed = observed_value >= min_ratio
        observed = f"integer_like_ratio={format_float(observed_value)}"
        message = f"近整数值比例低于阈值 {format_float(min_ratio)}"
        return passed, observed, message

    if rule_type == "near_value_ratio_max":
        target = float(rule["target"])
        max_ratio = float(rule["max_ratio"])
        tolerance = float(rule.get("tolerance", 1e-6))
        observed_value = stats.near_value_ratio(target, tolerance, channels)
        passed = observed_value <= max_ratio
        observed = f"near_{format_float(target)}_ratio={format_float(observed_value)}"
        message = f"接近 {format_float(target)} 的值比例高于阈值 {format_float(max_ratio)}"
        return passed, observed, message

    if rule_type == "vector_norm_range_ratio":
        min_norm = float(rule["min_norm"])
        max_norm = float(rule["max_norm"])
        min_ratio = float(rule["min_ratio"])
        observed_value = stats.vector_norm_range_ratio(min_norm, max_norm, channels)
        passed = observed_value >= min_ratio
        observed = f"norm_in_range_ratio={format_float(observed_value)}"
        message = (
            f"向量长度落在区间 [{format_float(min_norm)}, {format_float(max_norm)}] 的比例低于 "
            f"{format_float(min_ratio)}"
        )
        return passed, observed, message

    raise ValueError(f"未知规则类型: {rule_type}")


def inspect_sequence(
    sequence_name: str,
    sequence_input_dir: str,
    config: Dict[str, Any],
    sequence_summaries: Dict[str, Dict[str, int]],
    buffer_summaries: Dict[str, Dict[str, int]],
    rule_summaries: Dict[Tuple[str, str], Dict[str, Any]],
    issues: List[Issue],
) -> None:
    sequence_label = display_sequence_name(sequence_name, sequence_input_dir)
    input_sequence_name = sequence_name or Path(sequence_input_dir).name

    file_list = [name for name in Path(sequence_input_dir).iterdir() if name.is_file() and name.suffix.lower() == ".exr"]
    grouped_files = group_buffers_by_name([path.name for path in file_list])

    if not grouped_files:
        print(f"[跳过] 序列 {sequence_label} 未找到可检查帧")
        return

    frame_ids = sorted_frame_ids(grouped_files)
    sample_ids = compute_sample_ids(frame_ids, config)
    sequence_summary = init_sequence_summary(total_frames=len(frame_ids), sampled_frames=len(sample_ids))
    sequence_summaries[sequence_label] = sequence_summary

    print(
        f"检查序列: {sequence_label}，总帧数: {len(frame_ids)}，"
        f"抽样帧数: {len(sample_ids)}，抽样比例: {config['sample_ratio']:.2%}"
    )

    for frame_id in tqdm(sample_ids, desc=sequence_label, leave=False):
        files = grouped_files[frame_id]
        for buffer_name, buffer_config in config["buffer_checks"].items():
            buffer_summary = buffer_summaries.setdefault(buffer_name, init_buffer_summary())
            if buffer_config["required"]:
                sequence_summary["required_expected"] += 1
                buffer_summary["required_expected"] += 1

            matched_file = find_buffer(files, buffer_name, input_sequence_name)
            matched_path = str((Path(sequence_input_dir) / matched_file).resolve()) if matched_file else ""
            if buffer_config["required"]:
                file_present_summary = ensure_rule_summary(rule_summaries, buffer_name, "file_present", "error")
                is_present = matched_file is not None
                if is_present:
                    sequence_summary["present_count"] += 1
                    buffer_summary["present_count"] += 1
                record_rule_result(
                    sequence_summary,
                    buffer_summary,
                    file_present_summary,
                    issues,
                    sequence_label,
                    frame_id,
                    buffer_name,
                    "file_present",
                    "error",
                    is_present,
                    matched_file or "missing",
                    "未找到匹配的 buffer 文件",
                    sequence_input_dir,
                    matched_file or "",
                    matched_path,
                )
                if not is_present:
                    continue
            elif matched_file is None:
                continue
            else:
                sequence_summary["present_count"] += 1
                buffer_summary["present_count"] += 1

            image = load_buffer(sequence_input_dir, matched_file)
            read_success_summary = ensure_rule_summary(rule_summaries, buffer_name, "read_success", "error")
            read_success = image is not None
            if read_success:
                sequence_summary["read_success_count"] += 1
                buffer_summary["read_success_count"] += 1
            record_rule_result(
                sequence_summary,
                buffer_summary,
                read_success_summary,
                issues,
                sequence_label,
                frame_id,
                buffer_name,
                "read_success",
                "error",
                read_success,
                matched_file or "missing",
                "EXR 读取失败",
                sequence_input_dir,
                matched_file or "",
                matched_path,
            )
            if not read_success:
                continue

            try:
                stats = ExrStats(image)
            except ValueError as exc:
                shape_summary = ensure_rule_summary(rule_summaries, buffer_name, "shape_supported", "error")
                record_rule_result(
                    sequence_summary,
                    buffer_summary,
                    shape_summary,
                    issues,
                    sequence_label,
                    frame_id,
                    buffer_name,
                    "shape_supported",
                    "error",
                    False,
                    str(getattr(image, "shape", "unknown")),
                    str(exc),
                    sequence_input_dir,
                    matched_file or "",
                    matched_path,
                )
                continue

            for rule in buffer_config["rules"]:
                rule_name = str(rule["name"])
                severity = str(rule["severity"])
                rule_summary = ensure_rule_summary(rule_summaries, buffer_name, rule_name, severity)
                passed, observed, message = evaluate_rule(stats, rule)
                record_rule_result(
                    sequence_summary,
                    buffer_summary,
                    rule_summary,
                    issues,
                    sequence_label,
                    frame_id,
                    buffer_name,
                    rule_name,
                    severity,
                    passed,
                    observed,
                    message,
                    sequence_input_dir,
                    matched_file or "",
                    matched_path,
                )


def print_summary(
    config: Dict[str, Any],
    sequence_summaries: Dict[str, Dict[str, int]],
    buffer_summaries: Dict[str, Dict[str, int]],
    rule_summaries: Dict[Tuple[str, str], Dict[str, Any]],
    issues: List[Issue],
) -> None:
    total_frames = sum(item["total_frames"] for item in sequence_summaries.values())
    sampled_frames = sum(item["sampled_frames"] for item in sequence_summaries.values())
    total_rule_pass = sum(item["rule_pass"] for item in sequence_summaries.values())
    total_rule_total = sum(item["rule_total"] for item in sequence_summaries.values())

    print("\n=== 全局汇总 ===")
    print(f"序列数: {len(sequence_summaries)}")
    print(f"总帧数: {total_frames}")
    print(f"抽样帧数: {sampled_frames}")
    print(f"规则通过率: {format_ratio(total_rule_pass, total_rule_total)}")
    print(f"异常数量: {len(issues)}")

    print("\n=== 序列汇总 ===")
    for sequence_name, summary in sequence_summaries.items():
        print(
            f"- {sequence_name}: 抽样 {summary['sampled_frames']}/{summary['total_frames']}，"
            f"buffer 出现率 {format_ratio(summary['present_count'], summary['required_expected'])}，"
            f"读取成功率 {format_ratio(summary['read_success_count'], summary['present_count'])}，"
            f"规则通过率 {format_ratio(summary['rule_pass'], summary['rule_total'])}，"
            f"异常 {summary['issue_count']}"
        )

    print("\n=== Buffer 汇总 ===")
    for buffer_name in config["buffer_checks"].keys():
        summary = buffer_summaries.get(buffer_name, init_buffer_summary())
        print(
            f"- {buffer_name}: 出现率 {format_ratio(summary['present_count'], summary['required_expected'])}，"
            f"读取成功率 {format_ratio(summary['read_success_count'], summary['present_count'])}，"
            f"规则通过率 {format_ratio(summary['rule_pass'], summary['rule_total'])}"
        )

    print("\n=== 规则汇总 ===")
    built_in_rule_names = ["file_present", "read_success", "shape_supported"]
    for buffer_name, buffer_config in config["buffer_checks"].items():
        ordered_rule_names = list(built_in_rule_names)
        ordered_rule_names.extend(str(rule["name"]) for rule in buffer_config["rules"])
        seen = set()
        for rule_name in ordered_rule_names:
            if rule_name in seen:
                continue
            seen.add(rule_name)
            key = (buffer_name, rule_name)
            if key not in rule_summaries:
                continue
            summary = rule_summaries[key]
            example = f"，失败示例: {summary['example']}" if summary["example"] else ""
            print(
                f"- {buffer_name}.{rule_name} [{summary['severity']}]: "
                f"{format_ratio(summary['passed'], summary['total'])}{example}"
            )

    issue_limit = config["print_top_issues"]
    if issue_limit <= 0:
        return

    print(f"\n=== 异常示例（前 {min(issue_limit, len(issues))} 条） ===")
    for issue in issues[:issue_limit]:
        file_text = issue.file_path or issue.sequence_dir
        print(
            f"- 序列 {issue.sequence_name}，帧 {issue.frame_id}，buffer {issue.buffer_name}，"
            f"规则 {issue.rule_name} [{issue.severity}]，文件 {file_text}，"
            f"观测 {issue.observed}，原因: {issue.message}"
        )


def run(config_path: str) -> None:
    config = load_check_config(config_path)
    input_root = resolve_runtime_path(config["input_root"])

    suffixes = config.get("subfolder_suffixes")
    if isinstance(suffixes, list) and len(suffixes) == 0:
        suffixes = None

    print(f"配置: {config_path}")
    print(f"检查配置目录: {DEFAULT_CONFIG_DIR}")
    if suffixes:
        print(f"子文件夹后缀筛选: {suffixes}")

    if config.get("relocate_input_before_run"):
        staging_dir = resolve_input_staging_dir(config)
        print(f"[staging] 剪切目标目录: {staging_dir}")
        input_root, is_single_sequence = relocate_input_to_staging(input_root, staging_dir, suffixes)
        if is_single_sequence:
            sequences = discover_sequences(input_root, subfolder_suffixes=None)
        else:
            sequences = discover_sequences(input_root, subfolder_suffixes=suffixes)
    else:
        sequences = discover_sequences(input_root, subfolder_suffixes=suffixes)

    print(f"找到序列数: {len(sequences)}")
    if not sequences:
        print("[提示] 未找到可检查序列，请检查 input_root 和 subfolder_suffixes")
        return

    sequence_summaries: Dict[str, Dict[str, int]] = {}
    buffer_summaries: Dict[str, Dict[str, int]] = {}
    rule_summaries: Dict[Tuple[str, str], Dict[str, Any]] = {}
    issues: List[Issue] = []

    for sequence_name, sequence_input_dir in sequences:
        inspect_sequence(
            sequence_name,
            sequence_input_dir,
            config,
            sequence_summaries,
            buffer_summaries,
            rule_summaries,
            issues,
        )

    print_summary(config, sequence_summaries, buffer_summaries, rule_summaries, issues)
    report_paths = write_report_files(
        config_path,
        config,
        sequence_summaries,
        buffer_summaries,
        rule_summaries,
        issues,
    )
    print("\n=== 报告文件 ===")
    print(f"报告目录: {report_paths['report_dir']}")
    print(f"Markdown 报告: {report_paths['report_markdown']}")
    print(f"JSON 汇总: {report_paths['summary_json']}")
    print(f"CSV 明细: {report_paths['issues_csv']}")
    print("\n检查完成")


def run_from_cli(default_config_name: Optional[str] = None) -> None:
    parser = argparse.ArgumentParser(description="EXR 输入抽样检查工具")
    parser.add_argument("--config", help="检查配置文件路径（json）")
    parser.add_argument("--config-name", help="检查配置名（不带后缀），从 config-dir 中查找")
    parser.add_argument(
        "--config-dir",
        default=str(DEFAULT_CONFIG_DIR),
        help="检查配置目录，默认: process_exr/configs/checks",
    )
    parser.add_argument("--list-configs", action="store_true", help="列出可用检查配置并退出")
    args = parser.parse_args()

    config_dir = resolve_cli_path(args.config_dir)
    config_path_arg = resolve_cli_path(args.config) if args.config else None

    if args.list_configs:
        names = list_configs(config_dir)
        if not names:
            print("未找到检查配置文件")
            return
        print("可用检查配置:")
        for name in names:
            print(f"- {name}")
        return

    config_path = resolve_config_path(
        config_dir=config_dir,
        config=config_path_arg,
        config_name=args.config_name,
        default_config_name=default_config_name,
    )
    run(config_path)


if __name__ == "__main__":
    run_from_cli()