"""Simple local bounding-box annotation tool for the Phase 0 captures.

This module reads raw images without modifying them and writes YOLO labels under
data/labels/<tag>/. UI and unlabeled captures are intentionally excluded.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        f"Missing dependency: {exc.name}. Activate .venv and run "
        "python -m pip install -r requirements.txt"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
LABEL_ROOT = PROJECT_ROOT / "data" / "labels"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
EXPECTED_SIZE = (1920, 1080)
WINDOW_NAME = "YOLO Annotator"


@dataclass(frozen=True)
class Category:
    tag: str
    display_name: str
    class_id: int
    target_rule: str
    negative_rule: str


CATEGORIES = {
    "bear": Category(
        tag="bear",
        display_name="Bear",
        class_id=0,
        target_rule="Box only living/active Bears.",
        negative_rule=(
            "Dead Bear corpses are negatives. Do not box players, horses, UI, "
            "pelts, or dropped items."
        ),
    ),
    "gold": Category(
        tag="gold",
        display_name="Gold ore",
        class_id=1,
        target_rule="Box each visible gold-bearing ore rock.",
        negative_rule="Do not box loose items, UI, players, or non-gold rocks.",
    ),
    "iron": Category(
        tag="iron",
        display_name="Iron ore",
        class_id=2,
        target_rule="Box each visible iron-bearing ore rock.",
        negative_rule="Do not box loose items, UI, players, or non-iron rocks.",
    ),
    "silver": Category(
        tag="silver",
        display_name="Silver ore",
        class_id=3,
        target_rule="Box each visible silver-bearing ore rock.",
        negative_rule="Do not box loose items, UI, players, or non-silver rocks.",
    ),
    "player": Category(
        tag="player",
        display_name="Player",
        class_id=4,
        target_rule="Box each visible player character body.",
        negative_rule="Do not box horses, NPCs, UI, dropped items, or only a nameplate.",
    ),
}


@dataclass(frozen=True)
class Box:
    """A validated box in original-image pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def set_windows_dpi_awareness() -> None:
    """Use physical display pixels when calculating the preview size."""
    if sys.platform != "win32":
        return
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        setter = user32.SetProcessDpiAwarenessContext
        setter.argtypes = [ctypes.c_void_p]
        setter.restype = ctypes.c_bool
        if setter(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
            return
        if ctypes.get_last_error() == 5:  # already configured
            return
    except AttributeError:
        pass
    try:
        user32.SetProcessDPIAware()
    except AttributeError:
        pass


class Rect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def available_preview_size() -> tuple[int, int]:
    """Return a conservative image area that fits the primary work area."""
    if sys.platform != "win32":
        return 1280, 720
    rect = Rect()
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    # SPI_GETWORKAREA excludes the taskbar.
    if user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
        width = max(640, rect.right - rect.left - 40)
        height = max(360, rect.bottom - rect.top - 80)
        return width, height
    return 1280, 720


def calculate_preview_size(
    image_width: int,
    image_height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int, float, float]:
    if min(image_width, image_height, max_width, max_height) <= 0:
        raise ValueError("Image and preview dimensions must be positive")
    scale = min(max_width / image_width, max_height / image_height, 1.0)
    preview_width = max(1, int(round(image_width * scale)))
    preview_height = max(1, int(round(image_height * scale)))
    return (
        preview_width,
        preview_height,
        preview_width / image_width,
        preview_height / image_height,
    )


def validate_box(box: Box, image_width: int, image_height: int) -> bool:
    return (
        0 <= box.x1 < box.x2 <= image_width
        and 0 <= box.y1 < box.y2 <= image_height
        and box.width > 0
        and box.height > 0
    )


def display_drag_to_box(
    start: tuple[int, int],
    end: tuple[int, int],
    scale_x: float,
    scale_y: float,
    image_width: int,
    image_height: int,
) -> Box | None:
    """Map a display drag back to an original-image, boundary-safe box."""
    if scale_x <= 0 or scale_y <= 0:
        return None
    left, right = sorted((start[0], end[0]))
    top, bottom = sorted((start[1], end[1]))
    left = min(max(left, 0), max(0, round(image_width * scale_x)))
    right = min(max(right, 0), max(0, round(image_width * scale_x)))
    top = min(max(top, 0), max(0, round(image_height * scale_y)))
    bottom = min(max(bottom, 0), max(0, round(image_height * scale_y)))

    # Floor the leading edge and ceil the trailing edge so the selected pixels
    # are not lost through preview rounding.
    x1 = max(0, min(image_width, int(left / scale_x)))
    y1 = max(0, min(image_height, int(top / scale_y)))
    x2 = max(0, min(image_width, int(np.ceil(right / scale_x))))
    y2 = max(0, min(image_height, int(np.ceil(bottom / scale_y))))
    box = Box(x1=x1, y1=y1, x2=x2, y2=y2)
    return box if validate_box(box, image_width, image_height) else None


def box_to_yolo(
    box: Box,
    image_width: int,
    image_height: int,
    class_id: int = 0,
) -> str:
    if not validate_box(box, image_width, image_height):
        raise ValueError(f"Invalid box cannot be saved: {box}")
    center_x = (box.x1 + box.x2) / 2.0 / image_width
    center_y = (box.y1 + box.y2) / 2.0 / image_height
    width = box.width / image_width
    height = box.height / image_height
    values = (center_x, center_y, width, height)
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"Box produced invalid YOLO coordinates: {box}")
    if class_id < 0:
        raise ValueError(f"Class ID must not be negative: {class_id}")
    return f"{class_id} {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}"


def yolo_to_box(
    values: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> Box | None:
    center_x, center_y, width, height = values
    if (
        not all(np.isfinite(value) for value in values)
        or not 0.0 <= center_x <= 1.0
        or not 0.0 <= center_y <= 1.0
        or not 0.0 < width <= 1.0
        or not 0.0 < height <= 1.0
    ):
        return None
    x1 = int(round((center_x - width / 2.0) * image_width))
    y1 = int(round((center_y - height / 2.0) * image_height))
    x2 = int(round((center_x + width / 2.0) * image_width))
    y2 = int(round((center_y + height / 2.0) * image_height))
    box = Box(
        x1=max(0, min(image_width, x1)),
        y1=max(0, min(image_height, y1)),
        x2=max(0, min(image_width, x2)),
        y2=max(0, min(image_height, y2)),
    )
    return box if validate_box(box, image_width, image_height) else None


def load_labels(
    label_path: Path,
    image_width: int,
    image_height: int,
    expected_class_id: int = 0,
    class_name: str = "Bear",
) -> list[Box]:
    if not label_path.exists():
        return []
    boxes: list[Box] = []
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Could not read label file {label_path}: {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        fields = stripped.split()
        try:
            parsed_class_id = int(fields[0])
            values = tuple(float(value) for value in fields[1:])
        except (ValueError, IndexError):
            print(
                f"WARNING: Ignoring malformed label {label_path.name}:{line_number}",
                file=sys.stderr,
            )
            continue
        if parsed_class_id != expected_class_id or len(values) != 4:
            print(
                f"WARNING: Ignoring non-{class_name}/invalid label "
                f"{label_path.name}:{line_number}",
                file=sys.stderr,
            )
            continue
        box = yolo_to_box(values, image_width, image_height)  # type: ignore[arg-type]
        if box is None:
            print(
                f"WARNING: Ignoring zero-size or out-of-range label "
                f"{label_path.name}:{line_number}",
                file=sys.stderr,
            )
            continue
        boxes.append(box)
    return boxes


def write_labels_atomic(
    label_path: Path,
    boxes: list[Box],
    image_width: int,
    image_height: int,
    class_id: int = 0,
) -> None:
    """Atomically save labels; an empty box list creates a zero-byte label."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [box_to_yolo(box, image_width, image_height, class_id) for box in boxes]
    content = "" if not lines else "\n".join(lines) + "\n"
    temporary = label_path.with_name(f".{label_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, label_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def discover_images(image_dir: Path) -> list[Path]:
    images = sorted(
        (path for path in image_dir.iterdir() if path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )
    stems: dict[str, Path] = {}
    for image in images:
        key = image.stem.lower()
        if key in stems:
            raise RuntimeError(
                "Two raw images share a filename stem and would collide on one label: "
                f"{stems[key].name} and {image.name}"
            )
        stems[key] = image
    return images


def put_text_with_outline(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA
    )
    cv2.putText(
        image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )


class Annotator:
    def __init__(self, tag: str) -> None:
        if tag not in CATEGORIES:
            raise RuntimeError(f"Unsupported annotation category: {tag}")
        self.category = CATEGORIES[tag]
        self.tag = tag
        self.image_dir = (RAW_ROOT / tag).resolve()
        self.label_dir = (LABEL_ROOT / tag).resolve()
        if self.image_dir.parent != RAW_ROOT.resolve():
            raise RuntimeError("Unsafe tag path rejected")
        if self.label_dir.parent != LABEL_ROOT.resolve():
            raise RuntimeError("Unsafe label path rejected")
        if not self.image_dir.is_dir():
            raise RuntimeError(f"Raw image directory does not exist: {self.image_dir}")

        self.images = discover_images(self.image_dir)
        if not self.images:
            raise RuntimeError(
                f"No .png, .jpg, .jpeg, or .webp images found in {self.image_dir}"
            )
        self.index = 0
        self.original: np.ndarray | None = None
        self.boxes: list[Box] = []
        self.preview_size = (0, 0)
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.drag_start: tuple[int, int] | None = None
        self.drag_end: tuple[int, int] | None = None
        self.status = self.category.target_rule
        self.max_preview = available_preview_size()
        self.load_current()

    @property
    def image_path(self) -> Path:
        return self.images[self.index]

    @property
    def label_path(self) -> Path:
        return self.label_dir / f"{self.image_path.stem}.txt"

    def load_current(self) -> None:
        image = cv2.imread(os.fspath(self.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not decode raw image: {self.image_path}")
        height, width = image.shape[:2]
        if (width, height) != EXPECTED_SIZE:
            print(
                f"WARNING: {self.image_path.name} is {width}x{height}; "
                "coordinate conversion will use its actual dimensions.",
                file=sys.stderr,
            )
        preview_width, preview_height, scale_x, scale_y = calculate_preview_size(
            width, height, self.max_preview[0], self.max_preview[1]
        )
        self.original = image
        self.preview_size = (preview_width, preview_height)
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.boxes = load_labels(
            self.label_path,
            width,
            height,
            self.category.class_id,
            self.category.display_name,
        )
        self.drag_start = None
        self.drag_end = None

    def navigate(self, offset: int) -> None:
        self.index = (self.index + offset) % len(self.images)
        self.load_current()
        self.status = "Loaded existing label" if self.label_path.exists() else "Unlabeled image"

    def save(self, negative: bool = False) -> None:
        assert self.original is not None
        height, width = self.original.shape[:2]
        if negative:
            self.boxes.clear()
        write_labels_atomic(
            self.label_path,
            self.boxes,
            width,
            height,
            self.category.class_id,
        )
        if negative:
            self.status = f"Saved negative label: {self.image_path.name}"
        else:
            self.status = (
                f"Saved {len(self.boxes)} {self.category.display_name} "
                f"box(es): {self.image_path.name}"
            )
        print(self.status)
        self.navigate(1)

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        preview_width, preview_height = self.preview_size
        point = (
            min(max(x, 0), preview_width),
            min(max(y, 0), preview_height),
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = point
            self.drag_end = point
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = point
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.drag_end = point
            assert self.original is not None
            height, width = self.original.shape[:2]
            box = display_drag_to_box(
                self.drag_start,
                self.drag_end,
                self.scale_x,
                self.scale_y,
                width,
                height,
            )
            if box is None:
                self.status = (
                    f"Rejected zero-size box. Drag across the "
                    f"{self.category.display_name} target."
                )
            else:
                self.boxes.append(box)
                self.status = f"Added {self.category.display_name} box #{len(self.boxes)}"
            self.drag_start = None
            self.drag_end = None

    def render(self) -> np.ndarray:
        assert self.original is not None
        preview = cv2.resize(self.original, self.preview_size, interpolation=cv2.INTER_AREA)

        for number, box in enumerate(self.boxes, start=1):
            x1 = int(round(box.x1 * self.scale_x))
            y1 = int(round(box.y1 * self.scale_y))
            x2 = int(round(box.x2 * self.scale_x))
            y2 = int(round(box.y2 * self.scale_y))
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 3)
            put_text_with_outline(
                preview,
                f"{self.category.display_name} {self.category.class_id} #{number}",
                (x1 + 4, max(22, y1 - 6)),
                0.55,
                (0, 255, 0),
            )

        if self.drag_start is not None and self.drag_end is not None:
            cv2.rectangle(preview, self.drag_start, self.drag_end, (0, 255, 255), 2)

        overlay = preview.copy()
        cv2.rectangle(overlay, (0, 0), (preview.shape[1], 104), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.70, preview, 0.30, 0, preview)
        existing = "saved label loaded" if self.label_path.exists() else "not saved"
        put_text_with_outline(
            preview,
            f"{self.image_path.name}   [{self.index + 1}/{len(self.images)}]   "
            f"boxes: {len(self.boxes)}   {existing}",
            (12, 25),
            0.56,
        )
        put_text_with_outline(
            preview,
            f"Drag: add | S: save+next | N: no {self.category.display_name} | "
            "U: undo | R: clear",
            (12, 52),
            0.52,
        )
        put_text_with_outline(
            preview,
            "A: previous | D: next unchanged | Q/Esc: quit",
            (12, 77),
            0.52,
        )
        put_text_with_outline(preview, self.status, (12, 100), 0.50, (0, 220, 255))
        return preview

    def run(self) -> None:
        print(
            f"{self.category.display_name} annotation (class {self.category.class_id}): "
            f"{len(self.images)} images from {self.image_dir}"
        )
        print(f"Labels: {self.label_dir}")
        print(self.category.target_rule)
        print(self.category.negative_rule)
        print("Raw images are read-only and are never overwritten.")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self.mouse_callback)
        try:
            while True:
                cv2.imshow(WINDOW_NAME, self.render())
                key = cv2.waitKey(16) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("s"), ord("S")):
                    self.save(negative=False)
                elif key in (ord("n"), ord("N")):
                    self.save(negative=True)
                elif key in (ord("u"), ord("U")):
                    if self.boxes:
                        self.boxes.pop()
                        self.status = "Undid latest box"
                    else:
                        self.status = "Nothing to undo"
                elif key in (ord("r"), ord("R")):
                    self.boxes.clear()
                    self.status = "Cleared current boxes (press S to save)"
                elif key in (ord("a"), ord("A")):
                    self.navigate(-1)
                elif key in (ord("d"), ord("D")):
                    self.navigate(1)
        finally:
            cv2.destroyAllWindows()
        print("Annotation tool closed cleanly.")


def choose_category() -> str:
    categories = list(CATEGORIES.values())
    print("Choose the data type to annotate:")
    for index, category in enumerate(categories, start=1):
        image_dir = RAW_ROOT / category.tag
        image_count = (
            len(discover_images(image_dir)) if image_dir.is_dir() else 0
        )
        print(
            f"  {index}. {category.display_name:<10} "
            f"class {category.class_id}  ({image_count} images)"
        )
    print("UI and unlabeled folders are intentionally ignored.")
    while True:
        try:
            choice = input(f"Select 1-{len(categories)} (or Q to quit): ").strip()
        except EOFError as exc:
            raise RuntimeError(
                "No interactive input is available; pass --tag bear, gold, iron, "
                "silver, or player."
            ) from exc
        if choice.lower() == "q":
            raise KeyboardInterrupt
        try:
            selected = int(choice)
        except ValueError:
            print("Enter one of the displayed numbers.")
            continue
        if 1 <= selected <= len(categories):
            return categories[selected - 1].tag
        print("Selection is outside the displayed range.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw category boxes and save atomic YOLO labels."
    )
    parser.add_argument(
        "--tag",
        choices=tuple(CATEGORIES),
        help=(
            "data type under data/raw; omit to choose interactively "
            "(ui and unlabeled are excluded)"
        ),
    )
    args = parser.parse_args()
    if args.tag is None:
        try:
            args.tag = choose_category()
        except KeyboardInterrupt:
            print("No category selected.")
            raise SystemExit(0)
    return args


def main() -> int:
    args = parse_args()
    set_windows_dpi_awareness()
    try:
        Annotator(args.tag).run()
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
