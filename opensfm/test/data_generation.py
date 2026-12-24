# pyre-strict
import hashlib
import os
import shutil
import urllib.request
import zipfile
from typing import Any, Dict

import sys

import opensfm.dataset
import pytest
import yaml
from opensfm import io


try:
    from libfb.py import parutil

    DATA_PATH: str = parutil.get_dir_path("mapillary/opensfm/opensfm/test/data")
except ImportError:
    DATA_PATH = os.path.abspath("data")


# Test data too large to commit is attached to a GitHub release.
TEST_ASSETS_URL = "https://github.com/OpenSfM/OpenSfM/releases/download/v1.1"
COLMAP_PROJECT_ZIP = "colmap_berlin.zip"
COLMAP_PROJECT_SHA256 = "5aaa9aff8574d470620d58fb92ca53508acd6bb78183b4d4877fd1b26e1af0cf"


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fetch_test_asset(name: str, sha256: str) -> str:
    """Path to a release asset, downloaded once into $OPENSFM_TEST_CACHE
    (~/.cache/opensfm by default). Skips the test if it can't be downloaded."""
    cache = os.environ.get("OPENSFM_TEST_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "opensfm"
    )
    path = os.path.join(cache, name)
    if os.path.isfile(path) and _sha256(path) == sha256:
        return path
    url = f"{TEST_ASSETS_URL}/{name}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except OSError as e:
        pytest.skip(f"Can't download {url}: {e}")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{url} doesn't have the expected SHA-256")
    os.makedirs(cache, exist_ok=True)
    partial = f"{path}.{os.getpid()}"
    with open(partial, "wb") as f:
        f.write(data)
    os.replace(partial, path)
    return path


def extract_colmap_project(dst: str) -> str:
    """Extract a tiny real COLMAP project (database.db, sparse/0, images/ of
    the three berlin images downscaled 8x) into dst; return its folder."""
    with zipfile.ZipFile(fetch_test_asset(COLMAP_PROJECT_ZIP, COLMAP_PROJECT_SHA256)) as z:
        z.extractall(dst)
    return os.path.join(dst, "colmap")


def create_berlin_test_folder(tmpdir: Any) -> opensfm.dataset.DataSet:
    src = os.path.join(DATA_PATH, "berlin")
    dst = str(tmpdir.mkdir("berlin"))
    files = ["images", "masks", "config.yaml", "ground_control_points.json"]
    for filename in files:
        src_path = os.path.join(src, filename)
        dst_path = os.path.join(dst, filename)
        if sys.platform == "win32":
            if os.path.isdir(src_path):
                os.mkdir(dst_path)
                for f in os.listdir(src_path):
                    shutil.copyfile(os.path.join(src_path, f), os.path.join(dst_path, f))
            else:
                shutil.copyfile(src_path, dst_path)
        else:
            os.symlink(src_path, dst_path)
    return opensfm.dataset.DataSet(dst)


def save_config(config: Dict[str, Any], path: str) -> None:
    with io.open_wt(os.path.join(path, "config.yaml")) as fout:
        yaml.safe_dump(config, fout, default_flow_style=False)
