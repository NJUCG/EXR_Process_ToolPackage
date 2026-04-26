import os
from typing import Optional, Dict, Tuple

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = '1'
import cv2
import numpy as np
from tqdm import tqdm

# -----------------
# 配置区：按需修改
# -----------------
# 只跑 test1-60fps：这里配置四个场景对应目录
scene_paths: Dict[str, str] = {
    "Bunker": r"../MovieRenders/Bunker/test1-60fps",
    "EasternVillage": r"../MovieRenders/EasternVillage/test1-60fps",
    "Factory": r"../MovieRenders/Factory/test1-60fps",
    "WesternTown": r"../MovieRenders/WesternTown/test1-60fps",
    "RedWoodForest": r"../MovieRenders/RedWoodForest/test1-60fps",
    "MedievalDocks": r"../MovieRenders/MedievalDocks/test1-60fps",
}

contains = "ShadowMap"  # 只统计文件名包含该字符串的 exr
recursive = True  # 是否递归子文件夹
threshold_x = 0.5  # 阈值：统计 R > x 的像素数
# 可选：只抽样前 N 张做快速检查；None 表示全量
limit_files: Optional[int] = None  # 例如 100
# -----------------


def iter_matching_exr_files(root_dir: str, name_contains: str, recursive_scan: bool):
    if recursive_scan:
        for root, _, files in os.walk(root_dir):
            for name in files:
                if not name.lower().endswith('.exr'):
                    continue
                if name_contains not in name:
                    continue
                yield os.path.join(root, name)
    else:
        for name in os.listdir(root_dir):
            if not name.lower().endswith('.exr'):
                continue
            if name_contains not in name:
                continue
            yield os.path.join(root_dir, name)


def count_r_greater_than_x_with_total(exr_path: str, x: float) -> Optional[Tuple[int, int]]:
    """读取 EXR，取 R 通道，统计 (R > x) 的像素数量，并返回 (count, total_pixels)。

    返回 (count, total)；若读取失败返回 None。
    """
    img = cv2.imread(exr_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[skip] read failed: {exr_path}")
        return None

    if img.ndim == 2:
        r = img
    elif img.ndim == 3 and img.shape[2] >= 1:
        if img.shape[2] >= 3:
            r = img[:, :, 2]
        else:
            r = img[:, :, -1]
    else:
        print(f"[skip] unexpected shape: {img.shape} : {exr_path}")
        return None

    r = r.astype(np.float32, copy=False)
    total = int(r.shape[0] * r.shape[1])
    count = int(np.count_nonzero(r > float(x)))
    return count, total


# 保留旧函数，避免其他地方可能复用
def count_r_greater_than_x(exr_path: str, x: float) -> Optional[int]:
    ret = count_r_greater_than_x_with_total(exr_path, x)
    return None if ret is None else ret[0]


def compute_avg_for_folder(folder_path: str, name_contains: str, recursive_scan: bool, x: float,
                           limit: Optional[int]) -> Optional[Tuple[float, float]]:
    """返回 (avg_count, avg_percent)。percent 范围 0~100。"""
    if not os.path.exists(folder_path):
        print(f"[skip] folder not found: {folder_path}")
        return None

    files = list(iter_matching_exr_files(folder_path, name_contains, recursive_scan))
    if isinstance(limit, int) and limit > 0:
        files = files[:limit]

    print(f"  Matched {len(files)} .exr files")
    if not files:
        return None

    counts = []
    percents = []
    skipped = 0

    for p in tqdm(files, desc=f"Counting {os.path.basename(folder_path)}", leave=False):
        ret = count_r_greater_than_x_with_total(p, x)
        if ret is None:
            skipped += 1
            continue
        c, total = ret
        if total <= 0:
            skipped += 1
            continue
        counts.append(c)
        percents.append((c / total) * 100.0)

    if not counts:
        print(f"  No valid files. skipped={skipped}")
        return None

    avg_count = float(np.mean(np.array(counts, dtype=np.float64)))
    avg_percent = float(np.mean(np.array(percents, dtype=np.float64)))
    print(f"  valid={len(counts)}, skipped={skipped}, avg_count={avg_count}, avg_percent={avg_percent}%")
    return avg_count, avg_percent


if __name__ == "__main__":
    print(f"contains: {contains}")
    print(f"threshold: R > {threshold_x}")
    print(f"recursive: {recursive}")
    print(f"limit_files: {limit_files}")

    results: Dict[str, Optional[Tuple[float, float]]] = {}

    for scene, folder in scene_paths.items():
        print(f"\n[{scene}] {folder}")
        results[scene] = compute_avg_for_folder(folder, contains, recursive, threshold_x, limit_files)

    print("\n===== Summary (avg_count / avg_percent) =====")
    for scene, val in results.items():
        if val is None:
            print(f"{scene}: None")
        else:
            avg_count, avg_percent = val
            print(f"{scene}: avg_count={avg_count}, avg_percent={avg_percent}%")
