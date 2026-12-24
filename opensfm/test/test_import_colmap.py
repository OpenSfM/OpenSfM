# pyre-strict
"""Tests for importing COLMAP projects.

They use colmap_berlin.zip, a real COLMAP 4.2.1 project of the three
berlin images downscaled 8x (408x306), attached to a GitHub release (see
data_generation.extract_colmap_project). It was made with:

    colmap feature_extractor --database_path database.db --image_path images \
        --ImageReader.camera_model PINHOLE --ImageReader.single_camera 1 \
        --ImageReader.camera_params 396.67,396.67,204,153 \
        --SiftExtraction.max_num_features 300
    colmap exhaustive_matcher --database_path database.db
    colmap mapper --database_path database.db --image_path images \
        --output_path sparse --Mapper.ba_refine_focal_length 0 \
        --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0

The intrinsics are fixed to the EXIF focal length so that such a small
reconstruction stays well-posed.
"""

import importlib.util
import os
import shutil
import sqlite3
import sys
from types import ModuleType
from typing import Dict

import numpy as np
import pytest
from numpy.typing import NDArray
from opensfm import dataset
from opensfm.test import data_generation

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "bin", "import_colmap.py")
IMAGES = ["01.jpg", "02.jpg", "03.jpg"]
WIDTH, HEIGHT = 408, 306
NUM_POINTS = 42
FOCAL = 396.67


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("import_colmap", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def workspace(tmp_path: str) -> str:
    """The COLMAP project: database.db, sparse/0 and images/."""
    return data_generation.extract_colmap_project(str(tmp_path))


def run_script(workspace: str, monkeypatch: pytest.MonkeyPatch) -> dataset.DataSet:
    """Run bin/import_colmap.py, which looks for the model next to the database."""
    for name in os.listdir(os.path.join(workspace, "sparse", "0")):
        shutil.copy(os.path.join(workspace, "sparse", "0", name), workspace)
    script = load_script()
    database = os.path.join(workspace, "database.db")
    monkeypatch.setattr(sys, "argv", ["import_colmap.py", database, os.path.join(workspace, "images")])
    script.main()
    return dataset.DataSet(os.path.join(workspace, "opensfm_export"))


def database_keypoints(workspace: str) -> Dict[str, NDArray]:
    """Keypoints of each image, read straight from the database (COLMAP pixels)."""
    db = sqlite3.connect(os.path.join(workspace, "database.db"))
    rows = db.execute(
        "SELECT images.name, keypoints.rows, keypoints.cols, keypoints.data "
        "FROM keypoints JOIN images ON keypoints.image_id = images.image_id"
    ).fetchall()
    db.close()
    return {name: np.frombuffer(data, np.float32).reshape(r, c) for name, r, c, data in rows}


def test_import_workspace(workspace: str, monkeypatch: pytest.MonkeyPatch) -> None:
    data = run_script(workspace, monkeypatch)

    assert sorted(data.images()) == IMAGES
    assert list(data.load_camera_models()) == ["1"]
    keypoints = database_keypoints(workspace)
    for name in IMAGES:
        assert len(data.load_features(name).points) == len(keypoints[name])
        assert data.load_matches(name) is not None
    rec = data.load_reconstruction()[0]
    assert sorted(rec.shots) == IMAGES
    assert len(rec.points) == NUM_POINTS
    assert len(data.load_tracks_manager().get_track_ids()) == NUM_POINTS
    assert os.path.isfile(os.path.join(data.data_path, "undistorted", "reconstruction.json"))
