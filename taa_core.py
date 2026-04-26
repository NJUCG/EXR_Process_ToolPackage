"""当前正式 TAA 核心算法。

这套实现原先来自 V2，现在作为项目唯一保留的 TAA 系统。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2

try:
    from shadowmap_ops import read_exr, write_exr
except ModuleNotFoundError:
    from process_exr.shadowmap_ops import read_exr, write_exr


FRAME_PATTERN = re.compile(r"(\d+)\.exr$", re.IGNORECASE)


@dataclass(frozen=True)
class TaaSequenceConfig:
    color_sequence: str
    mv_sequence: str
    output_sequence_name: str
    color_keyword: str
    mv_keyword: str
    output_suffix: str


@dataclass(frozen=True)
class TaaRuntimeConfig:
    history_weight: float
    min_history_weight: float
    clamp_mode: str
    clamp_radius: int
    clamp_gamma: float
    disocclusion_strength: float
    anti_ghosting_threshold: float
    reset_on_cut: bool
    cut_threshold: float
    history_filter: str
    luminance_weighting: bool
    mv_x_channel: int
    mv_y_channel: int
    mv_sign_x: float
    mv_sign_y: float
    invert_y: bool
    border_value: float
    motion_ref_pixels: float
    edge_aware_strength: float
    edge_reference_std: float
    write_diagnostics: bool
    diagnostics_root: Path


@dataclass
class TaaFrameArtifacts:
    output: np.ndarray
    warped_history: np.ndarray
    clamped_history: np.ndarray
    effective_history_weight: np.ndarray
    disocclusion_mask: np.ndarray
    reset_history: bool


def group_files_by_frame(sequence_dir: Path) -> Dict[str, List[Path]]:
    groups: Dict[str, List[Path]] = {}
    for file_path in sequence_dir.iterdir():
        if not file_path.is_file() or file_path.suffix.lower() != ".exr":
            continue
        match = FRAME_PATTERN.search(file_path.name)
        if not match:
            continue
        groups.setdefault(match.group(1), []).append(file_path)
    return groups


def sort_frame_ids(frame_ids: List[str]) -> List[str]:
    return sorted(frame_ids, key=lambda value: int(value))


def select_group_file(files: List[Path], keyword: str) -> Optional[Path]:
    normalized = keyword.strip()
    if normalized:
        lowered = normalized.lower()
        return next((path for path in files if lowered in path.name.lower()), None)
    if len(files) == 1:
        return files[0]
    return None


def extract_stage_name(sequence_name: str, fallback: str) -> str:
    source_name = (sequence_name or fallback).strip()
    if not source_name:
        return "Sequence"
    return source_name.split("_", 1)[0] or source_name


def extract_output_subdirs(sequence_name: str, fallback: str) -> tuple[str, str]:
    source_name = (sequence_name or fallback).strip()
    if not source_name:
        return "Sequence", "default"
    if "_" in source_name:
        level1, level2 = source_name.split("_", 1)
        return (level1 or "Sequence"), (level2 or "default")
    return source_name, "default"


def rgb_to_ycocg(rgb: np.ndarray) -> np.ndarray:
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    luma = 0.25 * red + 0.5 * green + 0.25 * blue
    chroma_orange = 0.5 * red - 0.5 * blue
    chroma_green = -0.25 * red + 0.5 * green - 0.25 * blue
    return np.stack([luma, chroma_orange, chroma_green], axis=-1)


def ycocg_to_rgb(ycocg: np.ndarray) -> np.ndarray:
    luma = ycocg[..., 0]
    chroma_orange = ycocg[..., 1]
    chroma_green = ycocg[..., 2]
    red = luma + chroma_orange - chroma_green
    green = luma + chroma_green
    blue = luma - chroma_orange - chroma_green
    return np.stack([red, green, blue], axis=-1)


def _build_warp_maps(
    motion_vector: np.ndarray,
    mv_x_channel: int,
    mv_y_channel: int,
    mv_sign_x: float,
    mv_sign_y: float,
    invert_y: bool,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = motion_vector.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    delta_x = motion_vector[:, :, mv_x_channel].astype(np.float32) * float(mv_sign_x)
    delta_y = motion_vector[:, :, mv_y_channel].astype(np.float32) * float(mv_sign_y)
    if invert_y:
        delta_y = -delta_y
    return grid_x + delta_x, grid_y + delta_y


def _sample(source: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, interpolation: int, border_value: float) -> np.ndarray:
    channel_count = source.shape[2]
    return cv2.remap(
        source,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(float(border_value) for _ in range(channel_count)),
    )


def warp_history(history: np.ndarray, motion_vector: np.ndarray, config: TaaRuntimeConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    map_x, map_y = _build_warp_maps(
        motion_vector,
        config.mv_x_channel,
        config.mv_y_channel,
        config.mv_sign_x,
        config.mv_sign_y,
        config.invert_y,
    )
    if config.history_filter == "lanczos4":
        interpolation = cv2.INTER_LANCZOS4
    elif config.history_filter == "bicubic_catmullrom":
        interpolation = cv2.INTER_CUBIC
    elif config.history_filter == "bilinear":
        interpolation = cv2.INTER_LINEAR
    else:
        raise ValueError(f"未知 history_filter: {config.history_filter}")
    warped = _sample(history, map_x, map_y, interpolation, config.border_value)
    return warped.astype(np.float32, copy=False), map_x, map_y


def _box_mean(image: np.ndarray, radius: int) -> np.ndarray:
    kernel_size = radius * 2 + 1
    return cv2.boxFilter(image, -1, (kernel_size, kernel_size), normalize=True, borderType=cv2.BORDER_REPLICATE)


def ycocg_variance_clamp(
    history_rgb: np.ndarray,
    current_rgb: np.ndarray,
    radius: int,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    current_ycocg = rgb_to_ycocg(current_rgb)
    history_ycocg = rgb_to_ycocg(history_rgb)

    mean = _box_mean(current_ycocg, radius)
    mean_sq = _box_mean(current_ycocg * current_ycocg, radius)
    variance = np.maximum(mean_sq - mean * mean, 0.0)
    std_dev = np.sqrt(variance)

    lower = mean - gamma * std_dev
    upper = mean + gamma * std_dev

    clamped_ycocg = np.minimum(np.maximum(history_ycocg, lower), upper)
    delta = clamped_ycocg - history_ycocg
    clamp_distance = np.sqrt(np.sum(delta * delta, axis=-1, keepdims=True)).astype(np.float32)
    clamped_rgb = ycocg_to_rgb(clamped_ycocg)
    return clamped_rgb.astype(np.float32, copy=False), clamp_distance


def rgb_aabb_clamp(
    history_rgb: np.ndarray,
    current_rgb: np.ndarray,
    radius: int,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    mean = _box_mean(current_rgb, radius)
    mean_sq = _box_mean(current_rgb * current_rgb, radius)
    std_dev = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    lower = mean - gamma * std_dev
    upper = mean + gamma * std_dev
    clamped = np.minimum(np.maximum(history_rgb, lower), upper)
    delta = clamped - history_rgb
    distance = np.sqrt(np.sum(delta * delta, axis=-1, keepdims=True)).astype(np.float32)
    return clamped.astype(np.float32, copy=False), distance


def _luma(rgb: np.ndarray) -> np.ndarray:
    return 0.25 * rgb[..., 0:1] + 0.5 * rgb[..., 1:2] + 0.25 * rgb[..., 2:3]


def luminance_weighted_blend(current_rgb: np.ndarray, history_rgb: np.ndarray, history_weight: np.ndarray) -> np.ndarray:
    current_weight = 1.0 / (1.0 + _luma(current_rgb))
    history_weight_luma = 1.0 / (1.0 + _luma(history_rgb))
    amount = history_weight
    numerator = current_rgb * ((1.0 - amount) * current_weight) + history_rgb * (amount * history_weight_luma)
    denominator = (1.0 - amount) * current_weight + amount * history_weight_luma
    return (numerator / np.maximum(denominator, 1e-8)).astype(np.float32, copy=False)


def linear_blend(current: np.ndarray, history: np.ndarray, history_weight: np.ndarray) -> np.ndarray:
    return (current * (1.0 - history_weight) + history * history_weight).astype(np.float32, copy=False)


def compute_history_weight(
    current_rgb: np.ndarray,
    clamped_history_rgb: np.ndarray,
    clamp_distance: np.ndarray,
    motion_magnitude: np.ndarray,
    config: TaaRuntimeConfig,
) -> np.ndarray:
    base = float(config.history_weight)
    minimum = float(config.min_history_weight)

    motion_reference = max(float(config.motion_ref_pixels), 1e-3)
    motion_factor = np.clip(motion_magnitude / motion_reference, 0.0, 1.0)
    weight = base * (1.0 - motion_factor) + minimum * motion_factor

    if config.disocclusion_strength > 0.0:
        reference_clamp = 0.1
        disocclusion = np.clip(clamp_distance / reference_clamp, 0.0, 1.0) * float(config.disocclusion_strength)
        weight = weight * (1.0 - disocclusion)

    if config.anti_ghosting_threshold > 0.0:
        diff = np.max(np.abs(current_rgb - clamped_history_rgb), axis=-1, keepdims=True)
        rejection = np.clip(diff / float(config.anti_ghosting_threshold), 0.0, 1.0)
        weight = weight * (1.0 - rejection)

    if config.edge_aware_strength > 0.0:
        luma = _luma(current_rgb)
        mean_luma = cv2.boxFilter(luma, -1, (3, 3), normalize=True, borderType=cv2.BORDER_REPLICATE)
        mean_sq = cv2.boxFilter(luma * luma, -1, (3, 3), normalize=True, borderType=cv2.BORDER_REPLICATE)
        if mean_luma.ndim == 2:
            mean_luma = mean_luma[..., None]
            mean_sq = mean_sq[..., None]
        std_luma = np.sqrt(np.maximum(mean_sq - mean_luma * mean_luma, 0.0)).astype(np.float32)
        edge_reference = max(float(config.edge_reference_std), 1e-4)
        edge_factor = np.clip(std_luma / edge_reference, 0.0, 1.0) * float(config.edge_aware_strength)
        weight = weight * (1.0 - edge_factor)

    return np.clip(weight.astype(np.float32, copy=False), 0.0, 1.0)


def temporal_accumulate(current_color: np.ndarray, history_color: np.ndarray, motion_vector: np.ndarray, config: TaaRuntimeConfig) -> TaaFrameArtifacts:
    if current_color.shape != history_color.shape:
        raise ValueError(f"current/history shape 不一致: {current_color.shape} vs {history_color.shape}")

    warped_history, map_x, map_y = warp_history(history_color, motion_vector, config)

    rgb_channels = min(3, current_color.shape[2])
    current_rgb = current_color[..., :rgb_channels]
    history_rgb = warped_history[..., :rgb_channels]

    if config.clamp_mode == "ycocg_variance":
        clamped_rgb, clamp_distance = ycocg_variance_clamp(history_rgb, current_rgb, config.clamp_radius, config.clamp_gamma)
    elif config.clamp_mode == "rgb_aabb":
        clamped_rgb, clamp_distance = rgb_aabb_clamp(history_rgb, current_rgb, config.clamp_radius, config.clamp_gamma)
    elif config.clamp_mode == "none":
        clamped_rgb = history_rgb
        clamp_distance = np.zeros((current_rgb.shape[0], current_rgb.shape[1], 1), dtype=np.float32)
    else:
        raise ValueError(f"未知 clamp_mode: {config.clamp_mode}")

    clamped_full = warped_history.copy()
    clamped_full[..., :rgb_channels] = clamped_rgb

    delta_x = map_x - np.arange(map_x.shape[1], dtype=np.float32)[None, :]
    delta_y = map_y - np.arange(map_y.shape[0], dtype=np.float32)[:, None]
    motion_magnitude = np.sqrt(delta_x * delta_x + delta_y * delta_y).astype(np.float32)[..., None]

    history_weight = compute_history_weight(current_rgb, clamped_rgb, clamp_distance, motion_magnitude, config)

    reset_history = False
    if config.reset_on_cut:
        cut_metric = float(np.mean(np.abs(current_rgb - clamped_rgb)))
        if cut_metric >= config.cut_threshold:
            history_weight = np.zeros_like(history_weight)
            reset_history = True

    if config.luminance_weighting:
        blended_rgb = luminance_weighted_blend(current_rgb, clamped_rgb, history_weight)
    else:
        blended_rgb = linear_blend(current_rgb, clamped_rgb, history_weight)

    output = current_color.copy()
    output[..., :rgb_channels] = np.maximum(blended_rgb, 0.0)
    if output.shape[2] >= 4:
        output[..., 3] = current_color[..., 3]

    disocclusion_mask = np.clip(clamp_distance / 0.1, 0.0, 1.0).astype(np.float32)

    return TaaFrameArtifacts(
        output=output.astype(np.float32, copy=False),
        warped_history=warped_history.astype(np.float32, copy=False),
        clamped_history=clamped_full.astype(np.float32, copy=False),
        effective_history_weight=history_weight,
        disocclusion_mask=disocclusion_mask,
        reset_history=reset_history,
    )


def _write_exr(path: Path, image: np.ndarray) -> None:
    write_exr(path, image.astype(np.float32, copy=False))


def process_sequence_pair(
    color_sequence_dir: Path,
    mv_sequence_dir: Path,
    output_root: Path,
    sequence_config: TaaSequenceConfig,
    runtime_config: TaaRuntimeConfig,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> dict:
    color_groups = group_files_by_frame(color_sequence_dir)
    mv_groups = group_files_by_frame(mv_sequence_dir)
    color_frame_ids = sort_frame_ids(list(color_groups.keys()))
    mv_frame_ids = sort_frame_ids(list(mv_groups.keys()))

    common_frames = sorted(set(color_frame_ids) & set(mv_frame_ids), key=lambda value: int(value))
    if color_frame_ids and mv_frame_ids:
        first_color = color_frame_ids[0]
        if first_color not in common_frames and int(first_color) < int(mv_frame_ids[0]):
            common_frames = [first_color] + common_frames

    if not common_frames:
        raise ValueError("未找到可处理帧（color/mv 无交集）")

    lower_bound = frame_start if frame_start is not None else -(10 ** 12)
    upper_bound = frame_end if frame_end is not None else 10 ** 12

    def in_range(frame_id: str) -> bool:
        return lower_bound <= int(frame_id) <= upper_bound

    if frame_start is not None or frame_end is not None:
        if not any(in_range(frame_id) for frame_id in common_frames):
            raise ValueError(f"frame_start/frame_end 过滤后无帧可处理: [{frame_start}, {frame_end}]")

    fallback = color_sequence_dir.name
    level1, level2 = extract_output_subdirs(sequence_config.output_sequence_name, fallback)
    stage_name = extract_stage_name(sequence_config.output_sequence_name, fallback)
    sequence_output_dir = output_root / level1 / level2
    sequence_output_dir.mkdir(parents=True, exist_ok=True)

    diagnostics_dir = runtime_config.diagnostics_root / sequence_config.output_sequence_name
    if runtime_config.write_diagnostics:
        for subdir in ("warped_history", "clamped_history", "history_weight", "disocclusion"):
            (diagnostics_dir / subdir).mkdir(parents=True, exist_ok=True)

    history: Optional[np.ndarray] = None
    reset_count = 0
    processed = 0

    for frame_id in common_frames:
        color_file = select_group_file(color_groups.get(frame_id, []), sequence_config.color_keyword)
        if not color_file:
            continue
        current_color = read_exr(color_file)

        output_path = sequence_output_dir / f"{stage_name}{sequence_config.output_suffix}.{frame_id}.exr"
        should_write = in_range(frame_id)

        mv_files = mv_groups.get(frame_id, [])
        mv_file = select_group_file(mv_files, sequence_config.mv_keyword) if mv_files else None

        if history is None or mv_file is None:
            if should_write:
                _write_exr(output_path, current_color)
                processed += 1
            history = current_color.astype(np.float32, copy=False)
            continue

        motion_vector = read_exr(mv_file)
        artifacts = temporal_accumulate(current_color, history, motion_vector, runtime_config)

        if should_write:
            _write_exr(output_path, artifacts.output)
            processed += 1
        history = artifacts.output
        if artifacts.reset_history:
            reset_count += 1

        if runtime_config.write_diagnostics and should_write:
            _write_exr(diagnostics_dir / "warped_history" / f"{stage_name}WarpedHistory.{frame_id}.exr", artifacts.warped_history)
            _write_exr(diagnostics_dir / "clamped_history" / f"{stage_name}ClampedHistory.{frame_id}.exr", artifacts.clamped_history)
            weight_rgb = np.repeat(artifacts.effective_history_weight, 3, axis=2) if artifacts.effective_history_weight.shape[2] == 1 else artifacts.effective_history_weight
            _write_exr(diagnostics_dir / "history_weight" / f"{stage_name}HistoryWeight.{frame_id}.exr", weight_rgb)
            disocclusion_rgb = np.repeat(artifacts.disocclusion_mask, 3, axis=2) if artifacts.disocclusion_mask.shape[2] == 1 else artifacts.disocclusion_mask
            _write_exr(diagnostics_dir / "disocclusion" / f"{stage_name}Disocclusion.{frame_id}.exr", disocclusion_rgb)

    return {
        "sequence": sequence_config.output_sequence_name,
        "frame_count": processed,
        "output_dir": str(sequence_output_dir),
        "reset_count": reset_count,
    }