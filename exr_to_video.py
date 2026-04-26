"""
将指定文件夹内的 EXR 序列按名称排序后合成为视频。

结果保存在本脚本所在目录下的 output/ 中（不是序列目录下）。
多套序列时文件名会加上序列文件夹名前缀以防互相覆盖。
默认使用无损 FFV1（Matroska .mkv）；需要小体积可用 --lossy 使用 H.264。

支持两种输入：
- 目录内直接放 EXR：生成一个视频。
- 目录下仅有一层子文件夹、每个子文件夹内为一套 EXR：为每个子文件夹各生成一个视频
  （根目录无 EXR 时自动按子文件夹批量处理；也可用 --batch 强制只处理子文件夹）。

依赖：系统已安装 ffmpeg 并在 PATH 中可用。
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def safe_filename_component(name: str) -> str:
    """去掉 Windows 非法文件名字符，避免多套序列输出重名冲突。"""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(". ")
    return s or "sequence"


def natural_sort_key(path: Path) -> list:
    """按文件名分段排序：数字按数值比较，其余按小写字符串。"""

    name = path.name
    parts = re.split(r"(\d+)", name)
    key: list = []
    for p in parts:
        if p.isdigit():
            key.append(int(p))
        else:
            key.append(p.lower())
    return key


def find_exr_files(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".exr"]
    files.sort(key=natural_sort_key)
    return files


def list_immediate_subdirs(parent: Path) -> list[Path]:
    sub = [p for p in parent.iterdir() if p.is_dir()]
    sub.sort(key=natural_sort_key)
    return sub


def dirs_with_exr_one_level(parent: Path) -> list[Path]:
    """仅一层子目录，且目录内至少有一个 .exr 的文件夹，按名称排序。"""
    return [d for d in list_immediate_subdirs(parent) if find_exr_files(d)]


def resolve_sequence_dirs(root: Path, batch: bool) -> list[Path]:
    """
    决定要处理的「序列目录」列表（每个目录对应一个 output）。
    - batch=True：只处理 root 下一层子文件夹中有 EXR 的目录。
    - batch=False：若 root 内直接有 EXR，则只处理 root；否则若有子文件夹含 EXR，则批量处理这些子文件夹。
    """
    if batch:
        found = dirs_with_exr_one_level(root)
        if not found:
            print(
                f"错误: --batch 模式下在 {root} 的一层子文件夹中未找到包含 .exr 的目录。",
                file=sys.stderr,
            )
            sys.exit(1)
        return found

    if find_exr_files(root):
        return [root]

    found = dirs_with_exr_one_level(root)
    if found:
        return found

    print(
        f"错误: 在 {root} 中未找到 .exr，且一层子文件夹中也没有包含 .exr 的目录。",
        file=sys.stderr,
    )
    sys.exit(1)


def write_concat_list(paths: list[Path], list_path: Path) -> None:
    """
    写入 ffmpeg concat demuxer 列表。

    使用绝对路径（正斜杠），避免含中文时相对路径 ../ 被误解析。
    勿使用 UTF-8 BOM：首字节会破坏第一行，ffmpeg 会报 unknown keyword 'ffconcat'。
    """
    lines = ["ffconcat version 1.0", ""]
    for p in paths:
        posix = p.resolve().as_posix()
        escaped = posix.replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ffmpeg(
    concat_list: Path,
    out_path: Path,
    fps: float,
    *,
    lossy: bool,
    crf: int,
    overwrite: bool,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("错误: 未找到 ffmpeg，请先安装并加入 PATH。", file=sys.stderr)
        sys.exit(1)

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "warning",
    ]
    if overwrite:
        cmd.append("-y")
    cmd += [
        "-f",
        "concat",
        "-safe",
        "0",
        "-r",
        str(fps),
        "-fflags",
        "+genpts",
        "-i",
        str(concat_list),
    ]
    if lossy:
        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        # 数学无损：FFV1 + 4:4:4，无亮度/色度子采样；体积比「原始未压缩」小很多
        cmd += [
            "-c:v",
            "ffv1",
            "-level",
            "3",
            "-coder",
            "1",
            "-context",
            "1",
            "-slicecrc",
            "1",
            "-pix_fmt",
            "yuv444p",
        ]
    cmd.append(str(out_path))
    subprocess.run(cmd, check=True)


def process_one_sequence(
    seq_dir: Path,
    out_path: Path,
    concat_list: Path,
    fps: float,
    crf: int,
    lossy: bool,
    no_overwrite: bool,
    label: str | None = None,
) -> None:
    exrs = find_exr_files(seq_dir)
    if not exrs:
        print(f"错误: 在 {seq_dir} 中未找到 .exr 文件。", file=sys.stderr)
        sys.exit(1)

    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and no_overwrite:
        print(
            f"错误: 输出已存在: {out_path}（使用默认覆盖行为请去掉 --no-overwrite）",
            file=sys.stderr,
        )
        sys.exit(1)

    prefix = f"{label} " if label else ""
    write_concat_list(exrs, concat_list)
    print(f"{prefix}共 {len(exrs)} 帧，输出目录: {out_dir}")
    try:
        run_ffmpeg(
            concat_list,
            out_path,
            fps,
            lossy=lossy,
            crf=crf,
            overwrite=not no_overwrite,
        )
    finally:
        try:
            concat_list.unlink(missing_ok=True)
        except OSError:
            pass

    print(f"{prefix}完成: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="将文件夹内 EXR 按名称排序后合成 MP4")
    parser.add_argument(
        "folder",
        type=Path,
        help="包含 EXR 的文件夹，或仅有一层子文件夹、每套 EXR 占一个子文件夹时的父目录",
    )
    parser.add_argument(
        "-o",
        "--output-name",
        default=None,
        help="输出视频文件名（在本脚本目录下的 output/ 里）；多套序列时加序列文件夹名前缀。默认：无损为 sequence.mkv，--lossy 为 sequence.mp4",
    )
    parser.add_argument(
        "-r",
        "--fps",
        type=float,
        default=60.0,
        help="帧率，默认 60",
    )
    parser.add_argument(
        "--lossy",
        action="store_true",
        help="使用有损 H.264（libx264 + yuv420p），文件更小；默认使用无损 FFV1（yuv444p，数学无损）",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="仅 --lossy 时有效：libx264 CRF，越小质量越高，默认 18",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="若输出已存在则不覆盖（默认覆盖）",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="只处理 folder 下一层子文件夹：每个含 EXR 的子文件夹各输出一个视频（忽略根目录内的 EXR）",
    )
    args = parser.parse_args()
    if args.output_name is None:
        args.output_name = "sequence.mp4" if args.lossy else "sequence.mkv"

    folder = args.folder.resolve()
    if not folder.is_dir():
        print(f"错误: 不是有效文件夹: {folder}", file=sys.stderr)
        sys.exit(1)

    targets = resolve_sequence_dirs(folder, batch=args.batch)
    n = len(targets)
    script_out = SCRIPT_DIR / "output"
    multi = n > 1
    for i, seq_dir in enumerate(targets, start=1):
        label = f"[{i}/{n}] {seq_dir.name}" if n > 1 else None
        if multi:
            stem = safe_filename_component(seq_dir.name)
            out_path = script_out / f"{stem}_{args.output_name}"
        else:
            out_path = script_out / args.output_name
        concat_list = script_out / f"_concat_list_{i}.txt"
        process_one_sequence(
            seq_dir,
            out_path,
            concat_list,
            args.fps,
            args.crf,
            lossy=args.lossy,
            no_overwrite=args.no_overwrite,
            label=label,
        )


if __name__ == "__main__":
    main()
