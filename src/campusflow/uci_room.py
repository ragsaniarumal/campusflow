from __future__ import annotations

from pathlib import Path
import urllib.request
import zipfile

UCI_ZIP = "https://archive.ics.uci.edu/static/public/864/room+occupancy+estimation.zip"


def download_uci_room_occupancy(target_dir: str | Path = "data/uci_room") -> Path:
    """Download the optional UCI Room Occupancy Estimation dataset."""
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "room_occupancy_estimation.zip"
    urllib.request.urlretrieve(UCI_ZIP, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
    return target
