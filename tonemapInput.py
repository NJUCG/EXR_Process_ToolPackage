import argparse
import os
from pathlib import Path

import numpy as np

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2

try:
	from shadowmap_ops import write_exr
except ModuleNotFoundError:
	from process_exr.shadowmap_ops import write_exr


SCRIPT_DIR = Path(__file__).resolve().parent
SUPPORTED_EXTENSIONS = {".exr", ".npy"}
OPERATIONS = ("detonemap", "tonemap", "gamma")


def parse_args() -> argparse.Namespace:
	default_input = SCRIPT_DIR / "input"
	default_output = SCRIPT_DIR / "output" / "tonemap"

	parser = argparse.ArgumentParser(
		description="对目录下的 EXR/NPY 批量做 detonemap、tonemap 或 gamma 映射",
	)
	parser.add_argument(
		"--input",
		type=Path,
		default=default_input,
		help=f"输入目录，默认: {default_input}",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=default_output,
		help=f"输出目录，默认: {default_output}",
	)
	parser.add_argument(
		"--operation",
		choices=OPERATIONS,
		default="detonemap",
		help="处理类型：detonemap=exp(x)-1，tonemap=log(1+x)，gamma=x^(1/2.2)",
	)
	parser.add_argument(
		"--output-format",
		choices=("same", "exr", "npy"),
		default="same",
		help="输出格式，默认保留输入扩展名",
	)
	parser.add_argument(
		"--pattern",
		default="*",
		help="文件名匹配模式，默认 *；例如 *Color*.exr",
	)
	parser.add_argument(
		"--normalize",
		action="store_true",
		help="仅对 tonemap 生效：把 log(1+x) 结果按整张图最大值归一化到 0..1",
	)
	parser.add_argument(
		"--gamma",
		type=float,
		default=2.2,
		help="gamma 指数，默认 2.2；仅对 operation=gamma 生效",
	)
	parser.add_argument(
		"--no-recursive",
		action="store_true",
		help="不递归子目录，默认递归",
	)
	parser.add_argument(
		"--overwrite",
		action="store_true",
		help="允许覆盖已存在的输出文件",
	)
	return parser.parse_args()


def iter_input_files(root: Path, pattern: str, recursive: bool) -> list[Path]:
	if not root.exists():
		raise FileNotFoundError(f"输入目录不存在: {root}")
	if not root.is_dir():
		raise NotADirectoryError(f"输入路径不是目录: {root}")

	iterator = root.rglob(pattern) if recursive else root.glob(pattern)
	files = [
		path
		for path in iterator
		if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
	]
	files.sort()
	return files


def load_image(path: Path) -> np.ndarray:
	suffix = path.suffix.lower()
	if suffix == ".npy":
		image = np.load(path)
		return np.asarray(image, dtype=np.float32)

	image = cv2.imread(os.path.normpath(str(path)), cv2.IMREAD_UNCHANGED)
	if image is None:
		raise ValueError(f"读取 EXR 失败: {path}")
	if image.ndim == 2:
		image = image[:, :, None]
	return image.astype(np.float32, copy=False)


def save_image(path: Path, image: np.ndarray) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	suffix = path.suffix.lower()
	if suffix == ".npy":
		np.save(path, image.astype(np.float32, copy=False))
		return
	if suffix != ".exr":
		raise ValueError(f"不支持的输出格式: {path}")
	write_exr(path, image.astype(np.float32, copy=False))


def apply_scalar_operation(values: np.ndarray, operation: str, normalize: bool, gamma: float) -> np.ndarray:
	values = np.asarray(values, dtype=np.float32)
	values = np.clip(values, 0.0, None)

	if operation == "detonemap":
		return np.expm1(values).astype(np.float32, copy=False)

	if operation == "tonemap":
		mapped = np.log1p(values)
		if normalize:
			max_value = float(mapped.max())
			if max_value > 0.0:
				mapped = mapped / max_value
		return mapped.astype(np.float32, copy=False)

	if operation == "gamma":
		if gamma <= 0.0:
			raise ValueError("gamma 必须 > 0")
		mapped = np.power(values, 1.0 / float(gamma))
		return np.clip(mapped, 0.0, 1.0).astype(np.float32, copy=False)

	raise ValueError(f"不支持的 operation: {operation}")


def transform_image(image: np.ndarray, operation: str, normalize: bool, gamma: float) -> np.ndarray:
	output = np.asarray(image, dtype=np.float32).copy()

	if output.ndim == 2:
		return apply_scalar_operation(output, operation, normalize, gamma)

	if output.ndim != 3:
		raise ValueError(f"不支持的图像维度: shape={output.shape}")

	channels_to_process = min(3, output.shape[2])
	output[:, :, :channels_to_process] = apply_scalar_operation(
		output[:, :, :channels_to_process],
		operation=operation,
		normalize=normalize,
		gamma=gamma,
	)
	return output.astype(np.float32, copy=False)


def build_output_path(
	input_root: Path,
	output_root: Path,
	source_path: Path,
	output_format: str,
) -> Path:
	relative_path = source_path.relative_to(input_root)
	target_suffix = source_path.suffix.lower() if output_format == "same" else f".{output_format}"
	target_name = f"{source_path.stem}{target_suffix}"
	return output_root / relative_path.parent / target_name


def main() -> None:
	args = parse_args()
	input_root = args.input.resolve()
	output_root = args.output.resolve()
	recursive = not args.no_recursive

	files = iter_input_files(input_root, args.pattern, recursive)
	if not files:
		raise FileNotFoundError(
			f"没有找到可处理的 .exr/.npy 文件: input={input_root}, pattern={args.pattern}",
		)

	print(f"[INFO] input={input_root}")
	print(f"[INFO] output={output_root}")
	print(f"[INFO] operation={args.operation}, files={len(files)}")

	written_count = 0
	skipped_count = 0
	for source_path in files:
		target_path = build_output_path(
			input_root=input_root,
			output_root=output_root,
			source_path=source_path,
			output_format=args.output_format,
		)

		if target_path.exists() and not args.overwrite:
			skipped_count += 1
			print(f"[SKIP] 已存在: {target_path}")
			continue

		image = load_image(source_path)
		result = transform_image(
			image,
			operation=args.operation,
			normalize=args.normalize,
			gamma=args.gamma,
		)
		save_image(target_path, result)
		written_count += 1
		print(f"[WRITE] {source_path.relative_to(input_root)} -> {target_path.relative_to(output_root)}")

	print(f"[DONE] written={written_count}, skipped={skipped_count}")


if __name__ == "__main__":
	main()
