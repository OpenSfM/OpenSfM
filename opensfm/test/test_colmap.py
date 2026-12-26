# pyre-strict
"""Tests for import/export of COLMAP projects.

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

import os
import shutil
import sqlite3
import subprocess
import sys
from struct import calcsize, unpack
from typing import Any, BinaryIO, Dict, FrozenSet, Tuple

import numpy as np
import pytest
from numpy.typing import NDArray
from opensfm import dataset
from opensfm.actions import export_colmap
from opensfm.test import data_generation

IMPORT_SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "bin", "import_colmap.py")
IMAGES = ["01.jpg", "02.jpg", "03.jpg"]
WIDTH, HEIGHT = 408, 306
NUM_POINTS = 42


@pytest.fixture
def workspace(tmp_path: str) -> str:
    """The COLMAP project: database.db, sparse/0 and images/."""
    return data_generation.extract_colmap_project(str(tmp_path))


@pytest.fixture
def original(workspace: str) -> Dict[str, NDArray]:
    """Keypoints made by COLMAP."""
    return database_keypoints(os.path.join(workspace, "database.db"))


@pytest.fixture
def data(workspace: str) -> dataset.DataSet:
    """The COLMAP project imported into OpenSfM."""
    # The script looks for the model next to the database.
    shutil.copytree(os.path.join(workspace, "sparse", "0"), workspace, dirs_exist_ok=True)
    database = os.path.join(workspace, "database.db")
    images = os.path.join(workspace, "images")
    subprocess.run([sys.executable, IMPORT_SCRIPT, database, images], check=True)
    return dataset.DataSet(os.path.join(workspace, "opensfm_export"))


def database_keypoints(path: str) -> Dict[str, NDArray]:
    """Keypoints of each image, read straight from the database."""
    db = sqlite3.connect(path)
    rows = db.execute(
        "SELECT images.name, keypoints.rows, keypoints.cols, keypoints.data "
        "FROM keypoints JOIN images ON keypoints.image_id = images.image_id"
    ).fetchall()
    db.close()
    return {name: np.frombuffer(blob, np.float32).reshape(r, c) for name, r, c, blob in rows}


def read(f: BinaryIO, fmt: str) -> Tuple[Any, ...]:
    return unpack("<" + fmt, f.read(calcsize("<" + fmt)))


def read_camera(model: str) -> Tuple[Any, ...]:
    """Width, height and parameters of the only camera in cameras.bin."""
    num_params = {1: 4, 3: 5}  # PINHOLE, RADIAL
    with open(os.path.join(model, "cameras.bin"), "rb") as f:
        _, _, camera_type, width, height = read(f, "Q2i2Q")
        return width, height, *read(f, f"{num_params[camera_type]}d")


def read_points(model: str) -> Dict[FrozenSet[Tuple[str, int]], Tuple[Any, ...]]:
    """Position and color of each point, by track: its (image, keypoint index) pairs.

    Point ids change on export, tracks don't."""
    names = {}
    keypoint_points = {}
    with open(os.path.join(model, "images.bin"), "rb") as f:
        for _ in range(read(f, "Q")[0]):
            image_id = read(f, "I7dI")[0]
            names[image_id] = b"".join(iter(lambda: f.read(1), b"\0")).decode()
            keypoint_points[image_id] = [read(f, "2dQ")[2] for _ in range(read(f, "Q")[0])]

    points = {}
    with open(os.path.join(model, "points3D.bin"), "rb") as f:
        for _ in range(read(f, "Q")[0]):
            point_id, x, y, z, red, green, blue, _, length = read(f, "Q3d3BdQ")
            track = [read(f, "2I") for _ in range(length)]
            assert all(keypoint_points[image][index] == point_id for image, index in track)
            points[frozenset((names[image], index) for image, index in track)] = (x, y, z, red, green, blue)
    return points


def test_import(data: dataset.DataSet, original: Dict[str, NDArray]) -> None:
    assert sorted(data.images()) == IMAGES
    assert list(data.load_camera_models()) == ["1"]
    for name in IMAGES:
        assert len(data.load_features(name).points) == len(original[name])
        assert data.load_matches(name) is not None
    rec = data.load_reconstruction()[0]
    assert sorted(rec.shots) == IMAGES
    assert len(rec.points) == NUM_POINTS
    assert len(data.load_tracks_manager().get_track_ids()) == NUM_POINTS
    assert os.path.isfile(os.path.join(data.data_path, "undistorted", "reconstruction.json"))


def test_keypoints_follow_colmap_pixel_convention(data: dataset.DataSet, original: Dict[str, NDArray]) -> None:
    """COLMAP puts the center of the first pixel at 0.5, OpenSfM at 0"""
    for name in IMAGES:
        expected = (original[name][:, :2] - [WIDTH / 2, HEIGHT / 2]) / max(WIDTH, HEIGHT)
        assert np.allclose(data.load_features(name).points[:, :2], expected, atol=1e-6)


def test_observations_match_keypoints(data: dataset.DataSet) -> None:
    tracks_manager = data.load_tracks_manager()
    for name in IMAGES:
        points = data.load_features(name).points
        for obs in tracks_manager.get_shot_observations(name).values():
            assert np.allclose(obs.point, points[obs.id, :2], atol=1e-6)


def test_observations_match_projections(data: dataset.DataSet) -> None:
    rec = data.load_reconstruction()[0]
    tracks_manager = data.load_tracks_manager()
    errors = [
        np.linalg.norm(shot.project(rec.points[track_id].coordinates) - obs.point) * WIDTH
        for name, shot in rec.shots.items()
        for track_id, obs in tracks_manager.get_shot_observations(name).items()
    ]
    # COLMAP reports a mean reprojection error of ~0.54 px for this model.
    assert np.median(errors) < 1.0


def test_import_export(workspace: str, data: dataset.DataSet, original: Dict[str, NDArray]) -> None:
    # data is imported from COLMAP
    export_colmap.run_dataset(data, binary=True)
    orig_model = os.path.join(workspace, "sparse", "0")
    exported_model = os.path.join(data.data_path, "colmap_export")

    exported = database_keypoints(os.path.join(exported_model, "colmap_database.db"))
    for name in IMAGES:
        assert np.allclose(exported[name][:, :2], original[name][:, :2], atol=1e-3)

    points, exported_points = read_points(orig_model), read_points(exported_model)
    assert len(points) == NUM_POINTS
    assert points.keys() == exported_points.keys()
    for track in points:
        assert np.allclose(exported_points[track], points[track])
