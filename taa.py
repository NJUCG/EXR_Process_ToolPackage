"""离线 TAA CLI。当前正式入口默认使用 V2 核心实现。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

try:
    from taa_core import TaaRuntimeConfig, TaaSequenceConfig, process_sequence_pair
except ModuleNotFoundError:
    from process_exr.taa_core import TaaRuntimeConfig, TaaSequenceConfig, process_sequence_pair


SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


def resolve_config_path(
    config_dir: Path,
    config: Optional[Path],
    config_name: Optional[str],
    default: Optional[str],
) -> Path:
    if config:
        return config

    selected = config_name or default
    if not selected:
        raise ValueError("请通过 --config 或 --config-name 指定配置")
    if not selected.endswith(".json"):
        selected = f"{selected}.json"
    return config_dir / selected


def list_configs(config_dir: Path) -> List[str]:
    if not config_dir.is_dir():
        return []
    return sorted(path.name for path in config_dir.iterdir() if path.is_file() and path.suffix == ".json")


def discover_sequences(input_root: Path) -> List[Tuple[str, Path]]:
    if not input_root.is_dir():
        raise ValueError(f"输入路径不存在或不是目录: {input_root}")
    children = sorted(child.name for child in input_root.iterdir() if child.is_dir())
    if not children:
        return [("", input_root)]
    return [(name, input_root / name) for name in children]


def _require_keys(cfg: dict, keys: List[str]) -> None:
    missing = [key for key in keys if key not in cfg]
    if missing:
        raise ValueError(f"配置缺少必填项: {missing}")


def _coerce_float(
    cfg: dict,
    key: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    value = cfg.get(key, default)
    if not isinstance(value, (int, float)):
        raise ValueError(f"{key} 必须是数字")
    value = float(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{key} 必须 >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{key} 必须 <= {maximum}")
    cfg[key] = value


def _coerce_int(cfg: dict, key: str, default: int, *, minimum: int | None = None) -> None:
    value = cfg.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{key} 必须是整数")
    if minimum is not None and value < minimum:
        raise ValueError(f"{key} 必须 >= {minimum}")
    cfg[key] = value


def _coerce_bool(cfg: dict, key: str, default: bool) -> None:
    value = cfg.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    cfg[key] = value


def _coerce_str(cfg: dict, key: str, default: str, *, allowed: set[str] | None = None) -> None:
    value = cfg.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"{key} 必须是字符串")
    value = value.strip()
    if allowed is not None and value not in allowed:
        raise ValueError(f"{key} 仅支持 {sorted(allowed)}")
    cfg[key] = value


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        cfg = json.load(file)

    _require_keys(cfg, ["color_input_root", "mv_input_root", "output_root"])

    cfg.setdefault("sequence_pairs", [])
    if not isinstance(cfg["sequence_pairs"], list):
        raise ValueError("sequence_pairs 必须是数组")

    _coerce_float(cfg, "history_weight", 0.92, minimum=0.0, maximum=1.0)
    _coerce_float(cfg, "min_history_weight", 0.5, minimum=0.0, maximum=1.0)
    _coerce_str(cfg, "clamp_mode", "ycocg_variance", allowed={"ycocg_variance", "rgb_aabb", "none"})
    _coerce_int(cfg, "clamp_radius", 1, minimum=0)
    _coerce_float(cfg, "clamp_gamma", 1.25, minimum=0.0)
    _coerce_float(cfg, "disocclusion_strength", 1.0, minimum=0.0)
    _coerce_float(cfg, "anti_ghosting_threshold", 0.0, minimum=0.0)
    _coerce_bool(cfg, "reset_on_cut", True)
    _coerce_float(cfg, "cut_threshold", 0.25, minimum=0.0)
    _coerce_str(cfg, "history_filter", "lanczos4", allowed={"lanczos4", "bicubic_catmullrom", "bilinear"})
    _coerce_bool(cfg, "luminance_weighting", True)
    _coerce_int(cfg, "mv_x_channel", 2, minimum=0)
    _coerce_int(cfg, "mv_y_channel", 1, minimum=0)
    _coerce_float(cfg, "mv_sign_x", -1.0)
    _coerce_float(cfg, "mv_sign_y", 1.0)
    _coerce_bool(cfg, "invert_y", False)
    _coerce_float(cfg, "border_value", 0.0)
    _coerce_float(cfg, "motion_ref_pixels", 8.0, minimum=0.0)
    _coerce_float(cfg, "edge_aware_strength", 0.0, minimum=0.0, maximum=1.0)
    _coerce_float(cfg, "edge_reference_std", 0.05, minimum=1e-4)
    _coerce_bool(cfg, "write_diagnostics", False)
    _coerce_str(cfg, "color_keyword", "Color")
    _coerce_str(cfg, "mv_keyword", "MotionVector")
    _coerce_str(cfg, "output_suffix", "Color")

    for pair in cfg["sequence_pairs"]:
        for key in ("color_sequence", "mv_sequence"):
            if not isinstance(pair.get(key), str) or not pair[key].strip():
                raise ValueError(f"sequence_pairs.{key} 必须是非空字符串")
        output_sequence_name = pair.get("output_sequence_name", pair["color_sequence"])
        if not isinstance(output_sequence_name, str) or not output_sequence_name.strip():
            raise ValueError("sequence_pairs.output_sequence_name 必须是非空字符串")
        pair["output_sequence_name"] = output_sequence_name.strip()

    return cfg


def build_pairs(
    cfg: dict,
    color_sequences: List[Tuple[str, Path]],
    mv_sequences: List[Tuple[str, Path]],
) -> List[Tuple[TaaSequenceConfig, Path, Path]]:
    color_lookup = {name: path for name, path in color_sequences if name}
    mv_lookup = {name: path for name, path in mv_sequences if name}

    if not cfg["sequence_pairs"]:
        if color_sequences == [("", color_sequences[0][1])] and mv_sequences == [("", mv_sequences[0][1])]:
            output_sequence_name = cfg.get("output_sequence_name") or color_sequences[0][1].name or "taa"
            return [(
                TaaSequenceConfig(
                    color_sequence="",
                    mv_sequence="",
                    output_sequence_name=output_sequence_name,
                    color_keyword=cfg["color_keyword"],
                    mv_keyword=cfg["mv_keyword"],
                    output_suffix=cfg["output_suffix"],
                ),
                color_sequences[0][1],
                mv_sequences[0][1],
            )]

        common = sorted(set(color_lookup) & set(mv_lookup))
        if not common:
            raise ValueError("未找到同名 color/mv 子序列，请显式指定 sequence_pairs")
        return [(
            TaaSequenceConfig(
                color_sequence=name,
                mv_sequence=name,
                output_sequence_name=name,
                color_keyword=cfg["color_keyword"],
                mv_keyword=cfg["mv_keyword"],
                output_suffix=cfg["output_suffix"],
            ),
            color_lookup[name],
            mv_lookup[name],
        ) for name in common]

    pairs: List[Tuple[TaaSequenceConfig, Path, Path]] = []
    for pair in cfg["sequence_pairs"]:
        color_sequence = pair["color_sequence"].strip()
        mv_sequence = pair["mv_sequence"].strip()
        color_dir = color_lookup.get(color_sequence)
        mv_dir = mv_lookup.get(mv_sequence)
        if color_sequence == "" and color_sequences == [("", color_sequences[0][1])]:
            color_dir = color_sequences[0][1]
        if mv_sequence == "" and mv_sequences == [("", mv_sequences[0][1])]:
            mv_dir = mv_sequences[0][1]
        if not color_dir:
            raise ValueError(f"找不到 color_sequence: {color_sequence}")
        if not mv_dir:
            raise ValueError(f"找不到 mv_sequence: {mv_sequence}")
        pairs.append((
            TaaSequenceConfig(
                color_sequence=color_sequence,
                mv_sequence=mv_sequence,
                output_sequence_name=pair["output_sequence_name"],
                color_keyword=pair.get("color_keyword", cfg["color_keyword"]).strip(),
                mv_keyword=pair.get("mv_keyword", cfg["mv_keyword"]).strip(),
                output_suffix=pair.get("output_suffix", cfg["output_suffix"]).strip(),
            ),
            color_dir,
            mv_dir,
        ))
    return pairs


def compile_runtime(cfg: dict, output_root: Path) -> TaaRuntimeConfig:
    return TaaRuntimeConfig(
        history_weight=cfg["history_weight"],
        min_history_weight=cfg["min_history_weight"],
        clamp_mode=cfg["clamp_mode"],
        clamp_radius=cfg["clamp_radius"],
        clamp_gamma=cfg["clamp_gamma"],
        disocclusion_strength=cfg["disocclusion_strength"],
        anti_ghosting_threshold=cfg["anti_ghosting_threshold"],
        reset_on_cut=cfg["reset_on_cut"],
        cut_threshold=cfg["cut_threshold"],
        history_filter=cfg["history_filter"],
        luminance_weighting=cfg["luminance_weighting"],
        mv_x_channel=cfg["mv_x_channel"],
        mv_y_channel=cfg["mv_y_channel"],
        mv_sign_x=cfg["mv_sign_x"],
        mv_sign_y=cfg["mv_sign_y"],
        invert_y=cfg["invert_y"],
        border_value=cfg["border_value"],
        motion_ref_pixels=cfg["motion_ref_pixels"],
        edge_aware_strength=cfg["edge_aware_strength"],
        edge_reference_std=cfg["edge_reference_std"],
        write_diagnostics=cfg["write_diagnostics"],
        diagnostics_root=output_root / "_diagnostics",
    )


def run(config_path: Path, frame_start: Optional[int] = None, frame_end: Optional[int] = None) -> None:
    cfg = load_config(config_path)
    color_root = resolve_path(cfg["color_input_root"])
    mv_root = resolve_path(cfg["mv_input_root"])
    output_root = resolve_path(cfg["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)

    if frame_start is None and isinstance(cfg.get("frame_start"), int):
        frame_start = cfg["frame_start"]
    if frame_end is None and isinstance(cfg.get("frame_end"), int):
        frame_end = cfg["frame_end"]

    color_sequences = discover_sequences(color_root)
    mv_sequences = discover_sequences(mv_root)
    pairs = build_pairs(cfg, color_sequences, mv_sequences)
    runtime = compile_runtime(cfg, output_root)

    print(f"[taa] 配置: {config_path}")
    print(f"[taa] clamp_mode={runtime.clamp_mode}, history_filter={runtime.history_filter}, luminance_weighting={runtime.luminance_weighting}")
    print(f"[taa] history_weight={runtime.history_weight}->{runtime.min_history_weight} (ref motion={runtime.motion_ref_pixels}px)")
    print(f"[taa] clamp_gamma={runtime.clamp_gamma}, edge_aware={runtime.edge_aware_strength} (ref_std={runtime.edge_reference_std})")
    if frame_start is not None or frame_end is not None:
        print(f"[taa] frame 范围: [{frame_start}, {frame_end}]（history 仍从首帧正常累积）")
    print(f"[taa] 待处理序列数: {len(pairs)}")
    for sequence_config, color_dir, mv_dir in pairs:
        print(f"[taa] color={sequence_config.color_sequence or color_dir.name}, mv={sequence_config.mv_sequence or mv_dir.name}, output={sequence_config.output_sequence_name}")
        summary = process_sequence_pair(
            color_sequence_dir=color_dir,
            mv_sequence_dir=mv_dir,
            output_root=output_root,
            sequence_config=sequence_config,
            runtime_config=runtime,
            frame_start=frame_start,
            frame_end=frame_end,
        )
        print(f"[taa] 完成: sequence={summary['sequence']}, frame_count={summary['frame_count']}, reset_count={summary['reset_count']}, output_dir={summary['output_dir']}")


def run_from_cli(default_config_name: Optional[str] = None) -> None:
    parser = argparse.ArgumentParser(description="离线 TAA：当前默认使用 V2 核心实现")
    parser.add_argument("--config", help="配置文件路径（json）")
    parser.add_argument("--config-name", help="配置名（不带后缀），从 --config-dir 中查找")
    parser.add_argument("--config-dir", default=str(SCRIPT_DIR / "configs" / "taa"), help="配置目录，默认: process_exr/configs/taa")
    parser.add_argument("--list-configs", action="store_true", help="列出可用配置")
    parser.add_argument("--frame-start", type=int, default=None, help="范围起始帧号（含）")
    parser.add_argument("--frame-end", type=int, default=None, help="范围结束帧号（含）")
    args = parser.parse_args()

    config_dir = resolve_path(args.config_dir)
    config_path_arg = resolve_path(args.config) if args.config else None

    if args.list_configs:
        names = list_configs(config_dir)
        if not names:
            print("未找到配置文件")
            return
        print("可用配置:")
        for name in names:
            print(f"- {name}")
        return

    config_path = resolve_config_path(config_dir, config_path_arg, args.config_name, default_config_name)
    run(config_path, frame_start=args.frame_start, frame_end=args.frame_end)


if __name__ == "__main__":
    run_from_cli("taa")