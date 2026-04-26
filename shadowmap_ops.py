import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2


SCRIPT_DIR = Path(__file__).resolve().parent


def read_exr(path: Path) -> np.ndarray:
    image = cv2.imread(os.path.normpath(str(path)), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"读取 EXR 失败: {path}")
    if image.ndim == 2:
        image = image[:, :, None]
    return image.astype(np.float32, copy=False)


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_exr(path: Path, image: np.ndarray) -> None:
    ensure_parent_dir(path)
    ok = cv2.imwrite(os.path.normpath(str(path)), image)
    if not ok:
        raise ValueError(f"写入 EXR 失败: {path}")


def build_binary_mask(image: np.ndarray, threshold: float) -> np.ndarray:
    if image.shape[2] == 1:
        source = image[:, :, 0]
    else:
        source = image[:, :, :3].max(axis=2)
    return (source >= threshold).astype(np.float32)


def expand_mask_to_image(mask: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if reference.shape[2] == 1:
        return mask[:, :, None]

    channels = reference.shape[2]
    output = np.zeros_like(reference, dtype=np.float32)
    rgb_channels = min(3, channels)
    for idx in range(rgb_channels):
        output[:, :, idx] = mask

    if channels >= 4:
        output[:, :, 3] = 1.0

    return output


def dilate_binary_image(image: np.ndarray, radius: int, threshold: float) -> np.ndarray:
    if radius < 0:
        raise ValueError("膨胀像素数必须 >= 0")

    mask = build_binary_mask(image, threshold)
    if radius == 0:
        dilated = mask
    else:
        kernel_size = radius * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        dilated = (dilated > 0).astype(np.float32)

    return expand_mask_to_image(dilated, image)


def resolve_border_value(channel_count: int, value: float) -> Tuple[float, ...]:
    return tuple(float(value) for _ in range(channel_count))


def warp_image_with_motion_vector(
    source: np.ndarray,
    motion_vector: np.ndarray,
    mv_x_channel: int,
    mv_y_channel: int,
    mv_sign_x: float,
    mv_sign_y: float,
    invert_y: bool,
    interpolation: int,
    border_value: float,
) -> np.ndarray:
    if source.shape[:2] != motion_vector.shape[:2]:
        raise ValueError("源图与运动矢量分辨率不一致")

    mv_channels = motion_vector.shape[2]
    if mv_x_channel < 0 or mv_x_channel >= mv_channels:
        raise ValueError(f"mv_x_channel 超出范围: {mv_x_channel}, 实际通道数={mv_channels}")
    if mv_y_channel < 0 or mv_y_channel >= mv_channels:
        raise ValueError(f"mv_y_channel 超出范围: {mv_y_channel}, 实际通道数={mv_channels}")

    height, width = source.shape[:2]
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )

    delta_x = motion_vector[:, :, mv_x_channel] * float(mv_sign_x)
    delta_y = motion_vector[:, :, mv_y_channel] * float(mv_sign_y)
    if invert_y:
        delta_y = -delta_y

    map_x = grid_x + delta_x
    map_y = grid_y + delta_y

    return cv2.remap(
        source,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=resolve_border_value(source.shape[2], border_value),
    )


def diff_images(
    previous: np.ndarray,
    current: np.ndarray,
    motion_vector: np.ndarray | None,
    mv_x_channel: int,
    mv_y_channel: int,
    mv_sign_x: float,
    mv_sign_y: float,
    invert_y: bool,
    interpolation: int,
    border_value: float,
    absolute: bool,
) -> np.ndarray:
    aligned_previous = previous
    if motion_vector is not None:
        aligned_previous = warp_image_with_motion_vector(
            source=previous,
            motion_vector=motion_vector,
            mv_x_channel=mv_x_channel,
            mv_y_channel=mv_y_channel,
            mv_sign_x=mv_sign_x,
            mv_sign_y=mv_sign_y,
            invert_y=invert_y,
            interpolation=interpolation,
            border_value=border_value,
        )

    if aligned_previous.shape != current.shape:
        raise ValueError("作差的两张图 shape 不一致")

    difference = aligned_previous - current
    if absolute:
        difference = np.abs(difference)

    if difference.shape[2] >= 4:
        difference[:, :, 3] = 1.0

    return difference.astype(np.float32, copy=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ShadowMap EXR 常用处理：01 图膨胀、可选 MV warp 后作差")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dilate_parser = subparsers.add_parser("dilate", help="对 01 图中值为 1 的区域做膨胀")
    dilate_parser.add_argument("--input", type=Path, required=True, help="输入 EXR")
    dilate_parser.add_argument("--output", type=Path, required=True, help="输出 EXR")
    dilate_parser.add_argument("--radius", type=int, required=True, help="膨胀半径，单位像素")
    dilate_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="二值阈值，默认 0.5；大于等于该值视为 1",
    )

    diff_parser = subparsers.add_parser("diff", help="两张图作差，可选先用运动矢量对前一张图做 warp")
    diff_parser.add_argument("--previous", type=Path, required=True, help="前一张 EXR")
    diff_parser.add_argument("--current", type=Path, required=True, help="当前 EXR")
    diff_parser.add_argument("--output", type=Path, required=True, help="输出 EXR")
    diff_parser.add_argument("--motion-vector", type=Path, help="运动矢量 EXR，不传则直接作差")
    diff_parser.add_argument(
        "--mv-x-channel",
        type=int,
        default=2,
        help="运动矢量 X 分量所在通道，默认 2",
    )
    diff_parser.add_argument(
        "--mv-y-channel",
        type=int,
        default=1,
        help="运动矢量 Y 分量所在通道，默认 1",
    )
    diff_parser.add_argument(
        "--mv-sign-x",
        type=float,
        default=1.0,
        help="X 分量乘数，默认 1.0；可设为 -1.0",
    )
    diff_parser.add_argument(
        "--mv-sign-y",
        type=float,
        default=1.0,
        help="Y 分量乘数，默认 1.0；可设为 -1.0",
    )
    diff_parser.add_argument(
        "--invert-y",
        action="store_true",
        help="如果你的运动矢量 Y 轴是笛卡尔坐标系向上增长，可开启该选项翻转 Y",
    )
    diff_parser.add_argument(
        "--interpolation",
        choices=["nearest", "linear"],
        default="nearest",
        help="warp 插值方式，默认 nearest，适合 01 mask",
    )
    diff_parser.add_argument(
        "--border-value",
        type=float,
        default=0.0,
        help="warp 采样到图外时的补边值，默认 0.0",
    )
    diff_parser.add_argument(
        "--signed",
        action="store_true",
        help="输出有符号差值 previous-current；默认输出绝对差值",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "dilate":
        input_image = read_exr(args.input)
        output_image = dilate_binary_image(input_image, radius=args.radius, threshold=args.threshold)
        write_exr(args.output, output_image)
        print(f"[done] dilate -> {args.output}")
        return

    previous = read_exr(args.previous)
    current = read_exr(args.current)
    motion_vector = read_exr(args.motion_vector) if args.motion_vector else None

    interpolation = cv2.INTER_NEAREST if args.interpolation == "nearest" else cv2.INTER_LINEAR
    output_image = diff_images(
        previous=previous,
        current=current,
        motion_vector=motion_vector,
        mv_x_channel=args.mv_x_channel,
        mv_y_channel=args.mv_y_channel,
        mv_sign_x=args.mv_sign_x,
        mv_sign_y=args.mv_sign_y,
        invert_y=args.invert_y,
        interpolation=interpolation,
        border_value=args.border_value,
        absolute=not args.signed,
    )
    write_exr(args.output, output_image)
    print(f"[done] diff -> {args.output}")


if __name__ == "__main__":
    main()