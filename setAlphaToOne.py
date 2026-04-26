import argparse
import os
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent


def set_alpha_to_one_for_exr(file_path: str) -> bool:
    """把单个 EXR 的 alpha 通道设为 1.0。

    成功写入/修改返回 True；读取失败、无 alpha、写入失败返回 False。
    """
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[skip] read failed: {file_path}")
        return False

    if img.ndim != 3 or img.shape[2] < 4:
        ch = img.shape[2] if img.ndim == 3 else "n/a"
        print(f"[skip] no alpha channel (channels={ch}): {file_path}")
        return False

    out = img.copy()
    out[:, :, 3] = 1.0

    ok = cv2.imwrite(file_path, out)
    if not ok:
        print(f"[skip] write failed: {file_path}")
        return False

    return True


def iter_matching_exr_files(root_dir: str, name_contains: str, recursive_scan: bool):
    def match(name: str) -> bool:
        if not name_contains:
            return True
        return name_contains in name

    if recursive_scan:
        for root, _, files in os.walk(root_dir):
            for name in files:
                if not name.lower().endswith(".exr"):
                    continue
                if not match(name):
                    continue
                yield os.path.join(root, name)
    else:
        for name in os.listdir(root_dir):
            if not name.lower().endswith(".exr"):
                continue
            if not match(name):
                continue
            yield os.path.join(root_dir, name)


def parse_args() -> argparse.Namespace:
    default_input = SCRIPT_DIR / "input"
    p = argparse.ArgumentParser(description="将匹配条件的 EXR 的 alpha 通道设为 1.0（原地覆盖）")
    p.add_argument(
        "--input",
        type=Path,
        default=default_input,
        help=f"要扫描的目录，默认: {default_input}",
    )
    p.add_argument(
        "--contains",
        default="",
        metavar="STR",
        help="只处理文件名包含该子串的 .exr；留空表示全部 .exr",
    )
    p.add_argument(
        "--no-recursive",
        action="store_true",
        help="不递归子文件夹（默认递归）",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只列出匹配文件，不写入",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    input_path = os.path.normpath(str(args.input.resolve()))
    recursive = not args.no_recursive

    if not os.path.exists(input_path):
        raise SystemExit(f"input path not found: {input_path}")

    matches = list(iter_matching_exr_files(input_path, args.contains, recursive))
    print(f"Matched {len(matches)} .exr files under: {input_path}")

    if args.dry_run:
        for p in matches[:50]:
            print(p)
        if len(matches) > 50:
            print(f"... and {len(matches) - 50} more")
        raise SystemExit(0)

    changed = 0
    skipped = 0
    for path in tqdm(matches, desc="Setting alpha=1"):
        if set_alpha_to_one_for_exr(path):
            changed += 1
        else:
            skipped += 1

    print(f"Done. changed={changed}, skipped={skipped}")
