"""Passive fullscreen capture tools for The Wild West dataset collection.

Phase 0 deliberately contains no input simulation, detection, or gameplay logic.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import queue
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


REQUIRED_PYTHON = (3, 12)
if sys.version_info[:2] != REQUIRED_PYTHON:
    raise SystemExit(
        "This project requires Python 3.12 exactly. "
        f"Current interpreter: {sys.version.split()[0]}. "
        "Activate .venv or run with py -3.12."
    )

try:
    import cv2
    import mss
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        f"Missing dependency: {exc.name}. Activate .venv and run "
        "python -m pip install -r requirements.txt"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
TAG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class CaptureError(RuntimeError):
    """An understandable screen-capture failure."""


def set_windows_dpi_awareness() -> str:
    """Enable physical-pixel coordinates before MSS enumerates monitors."""
    if sys.platform != "win32":
        raise CaptureError("This Phase 0 capture tool supports Windows only.")

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        set_context = user32.SetProcessDpiAwarenessContext
        set_context.argtypes = [ctypes.c_void_p]
        set_context.restype = ctypes.c_bool
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        if set_context(ctypes.c_void_p(-4)):
            return "per-monitor-v2"
        # ERROR_ACCESS_DENIED means awareness was already fixed for this process.
        if ctypes.get_last_error() == 5:
            return "already-configured"
    except AttributeError:
        pass

    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        set_awareness = shcore.SetProcessDpiAwareness
        set_awareness.argtypes = [ctypes.c_int]
        set_awareness.restype = ctypes.c_long
        result = set_awareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        if result in (0, -2147024891):  # S_OK or E_ACCESSDENIED/already set
            return "per-monitor"
    except (AttributeError, OSError):
        pass

    try:
        if user32.SetProcessDPIAware():
            return "system-aware"
    except AttributeError as exc:
        raise CaptureError("Windows DPI awareness could not be enabled.") from exc

    raise CaptureError("Windows DPI awareness could not be enabled safely.")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    except FileNotFoundError as exc:
        raise CaptureError(f"Configuration file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CaptureError(f"Invalid JSON in {path}: {exc}") from exc

    required = ("preview", "hotkeys", "health", "collection")
    missing = [name for name in required if name not in config]
    if missing:
        raise CaptureError(f"config.json is missing sections: {', '.join(missing)}")
    return config


def validate_tag(tag: str) -> str:
    if not TAG_PATTERN.fullmatch(tag):
        raise argparse.ArgumentTypeError(
            "tag must be 1-64 characters using only letters, digits, '-' or '_', "
            "must start with a letter or digit, and must not contain a path"
        )
    return tag


def positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seconds must be a number") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("seconds must be greater than zero")
    return seconds


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def timing_row(name: str, values: list[float], unit: str) -> str:
    average = sum(values) / len(values) if values else 0.0
    return (
        f"{name:<18} avg {average:8.3f} {unit} | "
        f"p50 {percentile(values, 0.50):8.3f} {unit} | "
        f"p95 {percentile(values, 0.95):8.3f} {unit}"
    )


class CaptureSession:
    """Own one MSS instance and return clean full-resolution BGR frames."""

    def __init__(self) -> None:
        self._sct: mss.MSS | None = None
        self.monitor: dict[str, int] | None = None

    def __enter__(self) -> "CaptureSession":
        try:
            self._sct = mss.MSS()
            if len(self._sct.monitors) < 2:
                raise CaptureError("MSS did not find a physical monitor.")
            self.monitor = dict(self._sct.monitors[1])
        except CaptureError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise CaptureError(f"Could not initialize fullscreen capture: {exc}") from exc

        width = int(self.monitor["width"])
        height = int(self.monitor["height"])
        print(f"Detected first physical monitor capture: {width}x{height}")
        if width <= 0 or height <= 0 or width > 16384 or height > 16384:
            self.close()
            raise CaptureError(
                f"Unsafe monitor dimensions reported by MSS: {width}x{height}."
            )
        if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
            print(
                "WARNING: Expected 1920x1080, but MSS detected "
                f"{width}x{height}. Frames will remain at the detected physical size; "
                "nothing will be resized silently.",
                file=sys.stderr,
            )
        return self

    def grab(self) -> tuple[np.ndarray, float]:
        if self._sct is None or self.monitor is None:
            raise CaptureError("Capture session is not open.")
        started_ns = time.perf_counter_ns()
        try:
            screenshot = self._sct.grab(self.monitor)
            bgra = np.asarray(screenshot)
            frame = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        except Exception as exc:
            raise CaptureError(f"Fullscreen capture failed: {exc}") from exc
        finished_ns = time.perf_counter_ns()

        expected_shape = (self.monitor["height"], self.monitor["width"], 3)
        if frame.shape != expected_shape:
            raise CaptureError(
                f"Unexpected frame shape {frame.shape}; expected {expected_shape}."
            )
        return frame, (finished_ns - started_ns) / 1_000_000.0

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            finally:
                self._sct = None

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class FrameHealthMonitor:
    """Warn about sustained black or unchanged capture without retaining frames."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.sample_interval_ns = int(float(config["sample_interval_seconds"]) * 1e9)
        self.black_seconds = float(config["black_warning_seconds"])
        self.unchanged_seconds = float(config["unchanged_warning_seconds"])
        self.black_max_value = int(config["black_max_pixel_value"])
        self.unchanged_mean_diff = float(config["unchanged_mean_difference"])
        self.last_sample_ns = 0
        self.previous_sample: np.ndarray | None = None
        self.black_since_ns: int | None = None
        self.unchanged_since_ns: int | None = None
        self.black_warned = False
        self.unchanged_warned = False

    def inspect(self, frame: np.ndarray, now_ns: int) -> None:
        if now_ns - self.last_sample_ns < self.sample_interval_ns:
            return
        self.last_sample_ns = now_ns
        sample = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)

        is_black = int(sample.max()) <= self.black_max_value
        self.black_since_ns, self.black_warned = self._track_condition(
            is_black,
            self.black_since_ns,
            self.black_warned,
            self.black_seconds,
            now_ns,
            "WARNING: Captured frames appear completely black. Fullscreen capture "
            "may be blocked; no setting was changed automatically.",
        )

        is_unchanged = False
        if self.previous_sample is not None:
            difference = cv2.absdiff(sample, self.previous_sample)
            is_unchanged = float(difference.mean()) <= self.unchanged_mean_diff
        self.unchanged_since_ns, self.unchanged_warned = self._track_condition(
            is_unchanged,
            self.unchanged_since_ns,
            self.unchanged_warned,
            self.unchanged_seconds,
            now_ns,
            "WARNING: Captured frames have remained nearly unchanged for an abnormal "
            "amount of time. Confirm that fullscreen capture is updating.",
        )
        self.previous_sample = sample

    @staticmethod
    def _track_condition(
        condition: bool,
        since_ns: int | None,
        warned: bool,
        threshold_seconds: float,
        now_ns: int,
        message: str,
    ) -> tuple[int | None, bool]:
        if not condition:
            return None, False
        if since_ns is None:
            return now_ns, warned
        if not warned and (now_ns - since_ns) / 1e9 >= threshold_seconds:
            print(message, file=sys.stderr)
            return since_ns, True
        return since_ns, warned


class IntervalStats:
    def __init__(self) -> None:
        self.started_ns = time.perf_counter_ns()
        self.capture_ms: list[float] = []
        self.loop_ms: list[float] = []

    def add(self, capture_ms: float, loop_ms: float) -> None:
        self.capture_ms.append(capture_ms)
        self.loop_ms.append(loop_ms)

    def ready(self, now_ns: int) -> bool:
        return now_ns - self.started_ns >= 1_000_000_000

    def report_and_reset(self, now_ns: int) -> str:
        elapsed = (now_ns - self.started_ns) / 1e9
        fps = len(self.loop_ms) / elapsed if elapsed else 0.0
        capture_avg = sum(self.capture_ms) / len(self.capture_ms) if self.capture_ms else 0.0
        loop_avg = sum(self.loop_ms) / len(self.loop_ms) if self.loop_ms else 0.0
        message = (
            f"FPS {fps:6.1f} | capture {capture_avg:7.3f} ms avg "
            f"(p95 {percentile(self.capture_ms, 0.95):7.3f}) | "
            f"loop {loop_avg:7.3f} ms avg "
            f"(p95 {percentile(self.loop_ms, 0.95):7.3f})"
        )
        self.started_ns = now_ns
        self.capture_ms.clear()
        self.loop_ms.clear()
        return message


VK_CODES = {
    **{f"F{number}": 0x6F + number for number in range(1, 25)},
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "SPACE": 0x20,
    "PAUSE": 0x13,
}


def virtual_key(name: str) -> int:
    normalized = name.strip().upper()
    if normalized in VK_CODES:
        return VK_CODES[normalized]
    if len(normalized) == 1 and normalized.isalnum():
        return ord(normalized)
    raise CaptureError(
        f"Unsupported hotkey {name!r}. Use F1-F24, A-Z, 0-9, Esc, Space, or Pause."
    )


class HotkeyReader:
    """Read global key state; this never injects keyboard or mouse input."""

    def __init__(self, keys: dict[str, int]) -> None:
        self.keys = keys
        self.was_down = {action: False for action in keys}
        self.get_async_key_state = ctypes.WinDLL("user32").GetAsyncKeyState
        self.get_async_key_state.argtypes = [ctypes.c_int]
        self.get_async_key_state.restype = ctypes.c_short

    def pressed(self, action: str) -> bool:
        down = bool(self.get_async_key_state(self.keys[action]) & 0x8000)
        rising_edge = down and not self.was_down[action]
        self.was_down[action] = down
        return rising_edge


@dataclass
class SaveTask:
    path: Path
    frame: np.ndarray


class PngWriter:
    """Small bounded writer queue that is fully drained on clean shutdown."""

    def __init__(self, max_queue: int, png_compression: int) -> None:
        if max_queue < 1 or max_queue > 32:
            raise CaptureError("collection.writer_queue_size must be between 1 and 32")
        if png_compression < 0 or png_compression > 9:
            raise CaptureError("collection.png_compression must be between 0 and 9")
        self.tasks: queue.Queue[SaveTask | None] = queue.Queue(maxsize=max_queue)
        self.png_compression = png_compression
        self.thread = threading.Thread(target=self._run, name="png-writer", daemon=False)
        self.thread.start()

    def submit(self, path: Path, clean_frame: np.ndarray) -> bool:
        # The copy isolates the queued clean frame from the live capture variable.
        task = SaveTask(path=path, frame=clean_frame.copy())
        try:
            self.tasks.put(task, timeout=0.25)
            return True
        except queue.Full:
            print(
                "WARNING: PNG writer queue is full; this requested screenshot was not saved.",
                file=sys.stderr,
            )
            return False

    def _run(self) -> None:
        while True:
            task = self.tasks.get()
            try:
                if task is None:
                    return
                started_ns = time.perf_counter_ns()
                ok = cv2.imwrite(
                    os.fspath(task.path),
                    task.frame,
                    [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression],
                )
                save_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
                if ok:
                    print(
                        f"Saved: {task.path} | PNG write {save_ms:.3f} ms "
                        "(separate background timing)"
                    )
                else:
                    print(f"ERROR: OpenCV could not save {task.path}", file=sys.stderr)
            except Exception as exc:
                path = task.path if task is not None else "unknown"
                print(f"ERROR: Could not save {path}: {exc}", file=sys.stderr)
            finally:
                self.tasks.task_done()

    def close(self) -> None:
        self.tasks.put(None)
        self.tasks.join()
        self.thread.join()


def new_capture_path(output_dir: Path, tag: str) -> Path:
    timestamp_ms = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    unique_suffix = uuid.uuid4().hex[:8]
    return output_dir / f"{tag}_{timestamp_ms}_{unique_suffix}.png"


def format_mib(byte_count: int) -> str:
    return f"{byte_count / (1024 * 1024):.2f} MiB"


def run_compress(tag: str, apply_changes: bool) -> None:
    """Convert PNG captures to pixel-identical lossless WebP files offline."""
    source_dir = (DATA_ROOT / tag).resolve()
    if source_dir.parent != DATA_ROOT.resolve():
        raise CaptureError("Unsafe compression path rejected.")
    if not source_dir.is_dir():
        raise CaptureError(f"Capture tag directory does not exist: {source_dir}")

    png_paths = sorted(source_dir.glob("*.png"))
    if not png_paths:
        print(f"No PNG captures found under {source_dir}")
        return

    mode = "APPLY" if apply_changes else "DRY RUN"
    print(f"Lossless compression {mode}: {len(png_paths)} PNG files under {source_dir}")
    print(
        "Each WebP is decoded and compared pixel-for-pixel before an original PNG "
        "can be removed. Full 1920x1080 resolution is preserved."
    )
    if not apply_changes:
        print("No dataset files will be changed. Add --apply to replace verified PNGs.")

    original_total = 0
    compressed_total = 0
    converted_count = 0
    skipped_count = 0
    started_ns = time.perf_counter_ns()

    for index, png_path in enumerate(png_paths, start=1):
        webp_path = png_path.with_suffix(".webp")
        temp_path = png_path.with_name(f".{png_path.stem}.{uuid.uuid4().hex}.tmp.webp")
        if webp_path.exists():
            print(f"[{index}/{len(png_paths)}] SKIP: destination exists: {webp_path.name}")
            skipped_count += 1
            continue

        original_size = png_path.stat().st_size
        original = cv2.imread(os.fspath(png_path), cv2.IMREAD_COLOR)
        if original is None:
            print(f"[{index}/{len(png_paths)}] ERROR: cannot decode {png_path.name}", file=sys.stderr)
            skipped_count += 1
            continue
        if original.shape != (EXPECTED_HEIGHT, EXPECTED_WIDTH, 3):
            print(
                f"[{index}/{len(png_paths)}] SKIP: {png_path.name} has shape "
                f"{original.shape}, expected (1080, 1920, 3)",
                file=sys.stderr,
            )
            skipped_count += 1
            continue

        file_started_ns = time.perf_counter_ns()
        try:
            ok = cv2.imwrite(
                os.fspath(temp_path),
                original,
                [cv2.IMWRITE_WEBP_QUALITY, 101],  # >100 selects lossless WebP
            )
            if not ok:
                raise CaptureError("OpenCV encoder returned failure")
            decoded = cv2.imread(os.fspath(temp_path), cv2.IMREAD_COLOR)
            if decoded is None:
                raise CaptureError("encoded WebP could not be decoded")
            if decoded.shape != original.shape or not np.array_equal(decoded, original):
                raise CaptureError("pixel-equality verification failed")

            compressed_size = temp_path.stat().st_size
            saved_percent = (original_size - compressed_size) / original_size * 100.0
            elapsed_ms = (time.perf_counter_ns() - file_started_ns) / 1_000_000.0
            original_total += original_size
            compressed_total += compressed_size

            if apply_changes:
                os.replace(temp_path, webp_path)
                # Delete only after the final WebP exists and was verified from temp.
                png_path.unlink()
                action = "CONVERTED"
                converted_count += 1
            else:
                temp_path.unlink()
                action = "WOULD CONVERT"

            print(
                f"[{index}/{len(png_paths)}] {action}: {png_path.name} | "
                f"{format_mib(original_size)} -> {format_mib(compressed_size)} | "
                f"saved {saved_percent:.1f}% | verify+encode {elapsed_ms:.1f} ms"
            )
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink()
            print(f"[{index}/{len(png_paths)}] ERROR: {png_path.name}: {exc}", file=sys.stderr)
            skipped_count += 1

    elapsed_seconds = (time.perf_counter_ns() - started_ns) / 1e9
    savings = original_total - compressed_total
    savings_percent = savings / original_total * 100.0 if original_total else 0.0
    print("\nLossless compression summary")
    print(
        f"Verified: {len(png_paths) - skipped_count} | skipped/errors: {skipped_count} | "
        f"elapsed: {elapsed_seconds:.1f} s"
    )
    print(
        f"{format_mib(original_total)} -> {format_mib(compressed_total)} | "
        f"savings: {format_mib(savings)} ({savings_percent:.1f}%)"
    )
    if apply_changes:
        print(f"Replaced {converted_count} verified PNG files with lossless WebP files.")
    else:
        print("Dry run complete; no dataset files were changed.")


def run_benchmark(seconds: float, health_config: dict[str, Any]) -> None:
    capture_times: list[float] = []
    loop_times: list[float] = []
    health = FrameHealthMonitor(health_config)
    started_ns = time.perf_counter_ns()
    deadline_ns = started_ns + int(seconds * 1e9)

    print(
        f"Benchmarking the capture/pipeline for {seconds:g} seconds without a preview."
    )
    print("These measurements are not true input latency.")
    with CaptureSession() as capture:
        while time.perf_counter_ns() < deadline_ns:
            loop_started_ns = time.perf_counter_ns()
            frame, capture_ms = capture.grab()
            now_ns = time.perf_counter_ns()
            health.inspect(frame, now_ns)
            loop_ms = (time.perf_counter_ns() - loop_started_ns) / 1_000_000.0
            capture_times.append(capture_ms)
            loop_times.append(loop_ms)

    elapsed_seconds = (time.perf_counter_ns() - started_ns) / 1e9
    fps_values = [1000.0 / value for value in loop_times if value > 0]
    overall_fps = len(loop_times) / elapsed_seconds if elapsed_seconds else 0.0
    print("\nCapture/pipeline benchmark results")
    print(f"Frames: {len(loop_times)} | elapsed: {elapsed_seconds:.3f} s")
    print(timing_row("Capture pipeline", capture_times, "ms"))
    print(timing_row("Total loop", loop_times, "ms"))
    print(timing_row("Per-frame FPS", fps_values, "fps"))
    print(f"Overall throughput: {overall_fps:.3f} FPS")
    print("Reminder: these are capture/pipeline processing times, not input latency.")


def draw_preview_overlay(
    preview: np.ndarray, fps: float, capture_ms: float, loop_ms: float
) -> None:
    lines = (
        f"FPS: {fps:.1f}",
        f"Capture: {capture_ms:.3f} ms",
        f"Loop: {loop_ms:.3f} ms",
    )
    for index, line in enumerate(lines):
        y = 32 + index * 30
        cv2.putText(
            preview,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            line,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def run_preview(
    preview_config: dict[str, Any],
    health_config: dict[str, Any],
    seconds: float | None,
) -> None:
    width = int(preview_config["width"])
    height = int(preview_config["height"])
    if (width, height) != (960, 540):
        raise CaptureError("Preview dimensions must remain 960x540 for Phase 0.")

    print("Diagnostic preview only. Press Q or Esc while its window has focus to exit.")
    print(
        "WARNING: On one monitor, this window may steal focus, cover Roblox, and appear "
        "inside subsequent fullscreen captures. Do not collect clean data in preview mode."
    )
    health = FrameHealthMonitor(health_config)
    started_ns = time.perf_counter_ns()
    deadline_ns = started_ns + int(seconds * 1e9) if seconds is not None else None
    frame_count = 0
    fps = 0.0
    previous_loop_ms = 0.0
    fps_window_ns = started_ns
    fps_window_frames = 0

    try:
        with CaptureSession() as capture:
            while deadline_ns is None or time.perf_counter_ns() < deadline_ns:
                loop_started_ns = time.perf_counter_ns()
                raw_frame, capture_ms = capture.grab()
                health.inspect(raw_frame, time.perf_counter_ns())

                # Resize into a separate array. The clean raw_frame is never overlaid.
                preview = cv2.resize(
                    raw_frame, (width, height), interpolation=cv2.INTER_AREA
                )
                draw_preview_overlay(preview, fps, capture_ms, previous_loop_ms)
                cv2.imshow("Phase 0 Fullscreen Capture Preview", preview)
                key = cv2.waitKey(1) & 0xFF

                now_ns = time.perf_counter_ns()
                frame_count += 1
                fps_window_frames += 1
                fps_elapsed = (now_ns - fps_window_ns) / 1e9
                if fps_elapsed >= 0.5:
                    fps = fps_window_frames / fps_elapsed
                    fps_window_ns = now_ns
                    fps_window_frames = 0
                previous_loop_ms = (now_ns - loop_started_ns) / 1_000_000.0
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cv2.destroyAllWindows()
    elapsed = (time.perf_counter_ns() - started_ns) / 1e9
    print(f"Preview closed cleanly after {frame_count} frames ({elapsed:.3f} s).")


def run_collection(
    tag: str,
    hotkey_config: dict[str, Any],
    health_config: dict[str, Any],
    collection_config: dict[str, Any],
    seconds: float | None,
) -> None:
    save_name = str(hotkey_config["save"])
    stop_name = str(hotkey_config["stop"])
    save_vk = virtual_key(save_name)
    stop_vk = virtual_key(stop_name)
    if save_vk == stop_vk:
        raise CaptureError("Save and stop hotkeys must be different.")

    output_dir = DATA_ROOT / tag
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve()
    if output_dir.parent != DATA_ROOT.resolve():
        raise CaptureError("Unsafe output path rejected.")

    hotkeys = HotkeyReader({"save": save_vk, "stop": stop_vk})
    health = FrameHealthMonitor(health_config)
    stats = IntervalStats()
    writer = PngWriter(
        max_queue=int(collection_config["writer_queue_size"]),
        png_compression=int(collection_config["png_compression"]),
    )
    deadline_ns = (
        time.perf_counter_ns() + int(seconds * 1e9) if seconds is not None else None
    )

    print(f"Collecting clean fullscreen frames under tag {tag!r}: {output_dir}")
    print(f"{save_name}: save latest clean frame | {stop_name}: stop | Ctrl+C: stop")
    print("No preview window is opened, and no keyboard or mouse input is injected.")
    try:
        with CaptureSession() as capture:
            while deadline_ns is None or time.perf_counter_ns() < deadline_ns:
                loop_started_ns = time.perf_counter_ns()
                raw_frame, capture_ms = capture.grab()
                now_ns = time.perf_counter_ns()
                health.inspect(raw_frame, now_ns)

                if hotkeys.pressed("save"):
                    path = new_capture_path(output_dir, tag)
                    writer.submit(path, raw_frame)
                if hotkeys.pressed("stop"):
                    print(f"Stop hotkey {stop_name} pressed.")
                    break

                finished_ns = time.perf_counter_ns()
                stats.add(capture_ms, (finished_ns - loop_started_ns) / 1_000_000.0)
                if stats.ready(finished_ns):
                    print(stats.report_and_reset(finished_ns))
    finally:
        print("Finishing queued PNG writes...")
        writer.close()
        print("Collection stopped cleanly.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Passive, full-resolution Windows screen capture foundation."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    benchmark = subparsers.add_parser(
        "benchmark", help="Measure headless capture/pipeline performance"
    )
    benchmark.add_argument("--seconds", type=positive_seconds, default=30.0)

    preview = subparsers.add_parser(
        "preview", help="Show a diagnostic 960x540 OpenCV preview"
    )
    preview.add_argument(
        "--seconds",
        type=positive_seconds,
        default=None,
        help="optional automatic stop for diagnostics",
    )

    collect = subparsers.add_parser(
        "collect", help="Collect clean fullscreen PNG screenshots by hotkey"
    )
    collect.add_argument("--tag", type=validate_tag, required=True)
    collect.add_argument(
        "--seconds",
        type=positive_seconds,
        default=None,
        help="optional automatic stop for diagnostics",
    )

    compress = subparsers.add_parser(
        "compress", help="Verify and convert collected PNGs to lossless WebP offline"
    )
    compress.add_argument("--tag", type=validate_tag, required=True)
    compress.add_argument(
        "--apply",
        action="store_true",
        help="replace PNGs only after lossless pixel-equality verification",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        dpi_mode = set_windows_dpi_awareness()
        print(f"Windows DPI awareness: {dpi_mode}")
        config = load_config()
        if args.mode == "benchmark":
            run_benchmark(args.seconds, config["health"])
        elif args.mode == "preview":
            run_preview(config["preview"], config["health"], args.seconds)
        elif args.mode == "collect":
            run_collection(
                args.tag,
                config["hotkeys"],
                config["health"],
                config["collection"],
                args.seconds,
            )
        elif args.mode == "compress":
            run_compress(args.tag, args.apply)
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by Ctrl+C; shutting down cleanly.")
        return 130
    except CaptureError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
