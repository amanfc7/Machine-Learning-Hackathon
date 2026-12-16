"""Dataset adapters: remote fetching, candidate discovery, and (validation-only) GT lookup.

Three datasets share one representation: a ``VolumeEntry`` with an image path and
K candidate label paths. 2D FIB-SEM images are handled as volumes of depth 1.

Ground-truth firewall: ``discover`` never opens or returns ground truth for
FIB-SEM (whose proofread slot is only known from key.csv), and the pipeline's
method stages never read ``VolumeEntry.ground_truth_path``. Only
``ground_truth_paths`` (called by the validation stage) resolves GT.
"""

from __future__ import annotations

import os
import re
import time
import urllib.request
from pathlib import Path

import pandas as pd

from .config import CRFQAConfig
from .loaders import VolumeEntry

PREDICTION = re.compile(r"^(?P<vid>.+?)_pred_(?P<cid>\d+)\.tiff?$", re.IGNORECASE)
GROUND_TRUTH = re.compile(r"^(?P<vid>.+?)_gt\.tiff?$", re.IGNORECASE)
SLOTS = ("A", "B", "C", "D")


# --------------------------------------------------------------------------- #
# Remote fetching (HTTP range requests into the Zenodo zips; resumable)
# --------------------------------------------------------------------------- #
def fetch_zip_members(url: str, pattern: str, destination: Path, attempts: int = 12) -> int:
    """Download zip members matching ``pattern`` into ``destination/<parent dir>/<file>``.

    Library version of ``src/fetch_zip_members.py``: only the selected members are
    transferred, files already present with the right size are skipped, and
    Zenodo's intermittent 5xx errors are retried with back-off.
    """
    from remotezip import RemoteZip

    regex = re.compile(pattern)
    destination = Path(destination)
    for attempt in range(attempts):
        try:
            with RemoteZip(url) as archive:
                members = [
                    info for info in archive.infolist()
                    if not info.is_dir() and "__MACOSX" not in info.filename and regex.search(info.filename)
                ]
                for info in members:
                    folder = destination / info.filename.split("/")[-2]
                    folder.mkdir(parents=True, exist_ok=True)
                    target = folder / os.path.basename(info.filename)
                    if target.exists() and target.stat().st_size == info.file_size:
                        continue
                    partial = target.with_suffix(target.suffix + ".part")
                    with archive.open(info) as source, partial.open("wb") as sink:
                        while chunk := source.read(1 << 22):
                            sink.write(chunk)
                    os.replace(partial, target)
            return len(members)
        except Exception as error:  # network errors: retry
            wait = 10 * (attempt + 1)
            print(f"  remote fetch retry {attempt + 1}/{attempts} ({type(error).__name__}); waiting {wait}s",
                  flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Could not fetch {pattern!r} from {url}")


def _fetch_file(url: str, target: Path) -> None:
    if target.is_file() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "crfqa-hackathon-client"})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as sink:
        sink.write(response.read())


def ensure_local(config: CRFQAConfig) -> Path:
    """Make sure the dataset is on disk, fetching only the needed zip members."""
    root = Path(config.data.root)
    data = config.data
    for name in data.remote_files:
        _fetch_file(f"https://zenodo.org/api/records/{data.record_id}/files/{name}/content", root / name)
    if data.remote_zip and not _looks_complete(config):
        url = f"https://zenodo.org/api/records/{data.record_id}/files/{data.remote_zip}/content"
        print(f"Fetching {data.remote_zip} members matching {data.remote_members!r} into {root / data.zip_subdir}")
        fetch_zip_members(url, data.remote_members, root / data.zip_subdir)
    return root


def _looks_complete(config: CRFQAConfig) -> bool:
    try:
        return len(discover(config)) > 0 and not _missing_files(config)
    except (FileNotFoundError, ValueError, KeyError):
        return False


def _missing_files(config: CRFQAConfig) -> list[Path]:
    missing = []
    for entry in discover(config, check=False):
        for path in (entry.image_path, *(p for _, p in entry.predictions)):
            if not path.is_file():
                missing.append(path)
    return missing


# --------------------------------------------------------------------------- #
# Discovery (method side: images + candidates only)
# --------------------------------------------------------------------------- #
def _discover_volume_folder(root: Path, check: bool = True) -> list[VolumeEntry]:
    """``image/<id>.tif``, ``segmentations/<id>_pred_<n>.tif`` (CryoET, placenta)."""
    image_dir, prediction_dir, gt_dir = root / "image", root / "segmentations", root / "sample_groundtruth"
    if not image_dir.is_dir() or not prediction_dir.is_dir():
        raise FileNotFoundError(f"Expected image/ and segmentations/ under {root}.")
    predictions: dict[str, list[tuple[str, Path]]] = {}
    for path in prediction_dir.glob("*.tif*"):
        match = PREDICTION.match(path.name)
        if match:
            predictions.setdefault(match["vid"], []).append((match["cid"], path))
    ground_truth = {}
    for path in gt_dir.glob("*.tif*") if gt_dir.is_dir() else []:
        match = GROUND_TRUTH.match(path.name)
        if match:
            ground_truth[match["vid"]] = path
    entries = []
    for image_path in sorted(image_dir.glob("*.tif*")):
        candidates = sorted(predictions.get(image_path.stem, []))
        if len(candidates) < 2:
            if check:
                raise ValueError(f"{image_path.stem} has fewer than two candidate segmentations.")
            continue
        entries.append(VolumeEntry(image_path.stem, image_path, tuple(candidates),
                                   ground_truth.get(image_path.stem)))
    if not entries:
        raise FileNotFoundError(f"No volumes found under {image_dir}.")
    return entries


def _fibsem_path(root: Path, relative: str) -> Path:
    """Zip paths are ``.../batch_xx/adaptive_polish/sem-A/img.tif``; stored as ``raw/sem-A/img.tif``."""
    parts = Path(relative).parts
    return root / "raw" / parts[-2] / parts[-1]


def _discover_fibsem(root: Path, check: bool = True) -> list[VolumeEntry]:
    """FIB-SEM: data.csv lists the image and the four anonymous label slots A-D."""
    table = pd.read_csv(root / "data.csv")
    entries = []
    for row in table.itertuples(index=False):
        candidates = tuple((slot, _fibsem_path(root, getattr(row, f"label_{slot}"))) for slot in SLOTS)
        entry = VolumeEntry(row.image_id, _fibsem_path(root, row.image), candidates, None)
        if check and not all(path.is_file() for path in (entry.image_path, *(p for _, p in candidates))):
            continue
        entries.append(entry)
    if check and not entries:
        raise FileNotFoundError(f"No FIB-SEM images found under {root / 'raw'}.")
    return entries


def discover(config: CRFQAConfig, check: bool = True) -> list[VolumeEntry]:
    root = Path(config.data.root)
    if config.data.dataset == "fibsem":
        return _discover_fibsem(root, check)
    return _discover_volume_folder(root, check)


# --------------------------------------------------------------------------- #
# Ground truth (VALIDATION ONLY)
# --------------------------------------------------------------------------- #
def ground_truth_paths(config: CRFQAConfig, entries: list[VolumeEntry]) -> dict[str, Path]:
    """Map volume id -> GT label path. Only the validation stage may call this."""
    root = Path(config.data.root)
    if config.data.dataset == "fibsem":
        key_path = root / "key.csv"
        if not key_path.is_file():
            return {}
        key = pd.read_csv(key_path).set_index("image_id")
        result = {}
        for entry in entries:
            if entry.volume_id in key.index:
                slots = [slot for slot in SLOTS if key.loc[entry.volume_id, slot] == "proofread"]
                if len(slots) == 1:
                    result[entry.volume_id] = dict(entry.predictions)[slots[0]]
        return result
    gt_dir = root / "sample_groundtruth"
    result = {}
    for path in gt_dir.glob("*.tif*") if gt_dir.is_dir() else []:
        match = GROUND_TRUTH.match(path.name)
        if match:
            result[match["vid"]] = path
    return {entry.volume_id: result[entry.volume_id] for entry in entries if entry.volume_id in result}


def candidate_roles(config: CRFQAConfig) -> dict[tuple[str, str], str]:
    """FIB-SEM only: (image id, slot) -> 'proofread'/'model_n'. Validation/reporting only."""
    key_path = Path(config.data.root) / "key.csv"
    if config.data.dataset != "fibsem" or not key_path.is_file():
        return {}
    key = pd.read_csv(key_path).set_index("image_id")
    return {(image_id, slot): key.loc[image_id, slot] for image_id in key.index for slot in SLOTS}
