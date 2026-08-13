"""Build a deterministic, balanced Bear YOLO dataset from reviewed labels."""

from __future__ import annotations

import os
import random
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "bear"
LABEL_DIR = PROJECT_ROOT / "data" / "labels" / "bear"
DATASET_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_DIR = DATASET_ROOT / "bear_ready"
YAML_PATH = DATASET_ROOT / "bear.yaml"
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SEED = 42
TRAIN_FRACTION = 0.80


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    positive: bool


def discover_samples() -> tuple[list[Sample], int, int]:
    if not RAW_DIR.is_dir():
        raise RuntimeError(f"Raw Bear directory does not exist: {RAW_DIR}")
    if not LABEL_DIR.is_dir():
        raise RuntimeError(f"Bear label directory does not exist: {LABEL_DIR}")

    images: dict[str, Path] = {}
    for path in RAW_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        key = path.stem.lower()
        if key in images:
            raise RuntimeError(
                "Two Bear images share a filename stem and would collide in the "
                f"dataset: {images[key].name} and {path.name}"
            )
        images[key] = path

    samples: list[Sample] = []
    for key, image_path in sorted(images.items()):
        label_path = LABEL_DIR / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        try:
            positive = bool(label_path.read_text(encoding="utf-8").strip())
        except OSError as exc:
            raise RuntimeError(f"Could not read label {label_path}: {exc}") from exc
        samples.append(Sample(image=image_path, label=label_path, positive=positive))

    if not samples:
        raise RuntimeError("No Bear images have matching label files.")
    positive_count = sum(sample.positive for sample in samples)
    negative_count = len(samples) - positive_count
    if positive_count == 0:
        raise RuntimeError("No non-empty positive Bear labels were found.")
    return samples, positive_count, negative_count


def validation_count(item_count: int) -> int:
    """Return a practical 20% validation count for one stratum."""
    if item_count < 2:
        return 0
    return max(1, int(item_count * (1.0 - TRAIN_FRACTION) + 0.5))


def stratified_split(samples: list[Sample]) -> dict[str, list[Sample]]:
    positives = sorted(
        (sample for sample in samples if sample.positive),
        key=lambda sample: sample.image.name.lower(),
    )
    negatives = sorted(
        (sample for sample in samples if not sample.positive),
        key=lambda sample: sample.image.name.lower(),
    )

    rng = random.Random(SEED)
    rng.shuffle(positives)
    rng.shuffle(negatives)

    # Retain at most one negative for every positive. Shuffling before slicing
    # makes any required downsampling deterministic under seed 42.
    negatives = negatives[: len(positives)]

    positive_val_count = validation_count(len(positives))
    negative_val_count = validation_count(len(negatives))
    positive_val = positives[:positive_val_count]
    positive_train = positives[positive_val_count:]
    negative_val = negatives[:negative_val_count]
    negative_train = negatives[negative_val_count:]

    train = positive_train + negative_train
    val = positive_val + negative_val
    # Shuffle the combined strata as well so their copied order is not grouped
    # by label status. File membership remains deterministic.
    rng.shuffle(train)
    rng.shuffle(val)
    return {"train": train, "val": val}


def yaml_content() -> str:
    # Ultralytics otherwise resolves a relative `path` through its global
    # datasets_dir setting, which may point outside this project on Windows.
    dataset_path = OUTPUT_DIR.resolve().as_posix()
    return (
        f"path: {dataset_path}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: bear\n"
    )


def build_staging_tree(splits: dict[str, list[Sample]], staging: Path) -> None:
    for split_name in ("train", "val"):
        image_output = staging / "images" / split_name
        label_output = staging / "labels" / split_name
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)
        for sample in splits[split_name]:
            shutil.copy2(sample.image, image_output / sample.image.name)
            shutil.copy2(sample.label, label_output / sample.label.name)


def publish_dataset(staging: Path) -> None:
    """Replace only generated dataset outputs after staging succeeds."""
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    yaml_temporary = DATASET_ROOT / f".bear.yaml.{uuid.uuid4().hex}.tmp"
    yaml_temporary.write_text(yaml_content(), encoding="utf-8", newline="\n")

    backup: Path | None = None
    published = False
    try:
        if OUTPUT_DIR.exists():
            backup = DATASET_ROOT / f".bear-ready.backup.{uuid.uuid4().hex}"
            OUTPUT_DIR.rename(backup)
        staging.rename(OUTPUT_DIR)
        published = True
        os.replace(yaml_temporary, YAML_PATH)
        if backup is not None:
            shutil.rmtree(backup)
    except Exception:
        if yaml_temporary.exists():
            yaml_temporary.unlink()
        if published and OUTPUT_DIR.exists():
            shutil.rmtree(OUTPUT_DIR)
        if backup is not None and backup.exists():
            backup.rename(OUTPUT_DIR)
        raise


def count_by_status(samples: list[Sample]) -> tuple[int, int]:
    positives = sum(sample.positive for sample in samples)
    return positives, len(samples) - positives


def main() -> int:
    staging: Path | None = None
    try:
        samples, available_positives, available_negatives = discover_samples()
        splits = stratified_split(samples)
        DATASET_ROOT.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".bear-build-", dir=DATASET_ROOT))
        build_staging_tree(splits, staging)
        publish_dataset(staging)
        staging = None

        train_positive, train_negative = count_by_status(splits["train"])
        val_positive, val_negative = count_by_status(splits["val"])
        selected_negatives = train_negative + val_negative
        print(
            f"Matched labels: {len(samples)} "
            f"({available_positives} positive, {available_negatives} negative)"
        )
        if available_negatives > selected_negatives:
            print(
                f"Balanced negatives with seed {SEED}: selected "
                f"{selected_negatives} of {available_negatives}"
            )
        print(
            f"Train: {train_positive} positive, {train_negative} negative, "
            f"{len(splits['train'])} total"
        )
        print(
            f"Val:   {val_positive} positive, {val_negative} negative, "
            f"{len(splits['val'])} total"
        )
        print(f"Dataset: {OUTPUT_DIR}")
        print(f"YAML: {YAML_PATH}")
        return 0
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    raise SystemExit(main())
