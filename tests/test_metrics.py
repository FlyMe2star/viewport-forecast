"""Unit tests for orthodromic distance, spherical FoV IoU, tile hit rate, and aggregation."""

import numpy as np

from vpf.metrics import (
    aggregate_horizon_metrics,
    fibonacci_sphere,
    fov_mask_rectilinear,
    orthodromic_distance_deg,
    orthodromic_distance_rad,
    spherical_fov_iou,
    tile_grid_ids,
    tile_hit_rate,
)
from vpf.protocol import eulerian_to_cartesian, normalize_xyz


def test_orthodromic_analytic_cases():
    p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(orthodromic_distance_rad(p, p * 2.5), 0.0, atol=1e-12)
    assert np.allclose(orthodromic_distance_rad(p, -p), np.pi, atol=1e-12)
    assert np.allclose(orthodromic_distance_deg(p, -p), 180.0, atol=1e-10)
    assert np.allclose(
        orthodromic_distance_rad(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        0.5 * np.pi,
        atol=1e-12,
    )


def test_fibonacci_sphere_and_pole_fallback():
    q = fibonacci_sphere(2048)
    assert q.shape == (2048, 3)
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-12)
    assert np.all(np.abs(np.mean(q, axis=0)) < 1e-2)

    eq = fov_mask_rectilinear(np.array([[1.0, 0.0, 0.0]]), q)[0]
    npole = fov_mask_rectilinear(np.array([[0.0, 0.0, 1.0]]), q)[0]
    spole = fov_mask_rectilinear(np.array([[0.0, 0.0, -1.0]]), q)[0]
    assert abs(int(npole.sum()) - int(eq.sum())) <= 5
    assert abs(int(spole.sum()) - int(eq.sum())) <= 5


def test_fov_iou_properties_and_azimuth_invariance():
    rng = np.random.default_rng(7)
    a = normalize_xyz(rng.normal(size=(16, 3)))
    b = normalize_xyz(rng.normal(size=(16, 3)))

    assert np.allclose(spherical_fov_iou(a, a), 1.0, atol=1e-12)
    assert np.allclose(spherical_fov_iou(a, -a), 0.0, atol=1e-12)

    iou_ab = spherical_fov_iou(a, b)
    iou_ba = spherical_fov_iou(b, a)
    assert np.allclose(iou_ab, iou_ba, atol=1e-12)
    assert np.all((iou_ab >= 0.0) & (iou_ab <= 1.0))

    # Azimuth rotation around z preserves FoV IoU up to discrete 2048-point lattice quantization.
    ang = 0.73
    rot = np.array(
        [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]]
    )
    iou_rot = spherical_fov_iou(a @ rot.T, b @ rot.T)
    assert np.max(np.abs(iou_ab - iou_rot)) < 0.03


def test_tile_grid_and_hit_rate():
    q = fibonacci_sphere(2048)
    ids = tile_grid_ids(q, rows=4, cols=8)
    assert ids.shape == (2048,)
    assert set(ids.tolist()) == set(range(32))

    p1 = eulerian_to_cartesian(0.2, 1.2)
    p2 = eulerian_to_cartesian(0.5, 1.4)
    assert np.isclose(tile_hit_rate(p1, p1), 1.0, atol=1e-12)
    assert np.isclose(tile_hit_rate(p1, -p1), 0.0, atol=1e-12)
    hit, f1 = tile_hit_rate(p1, p2, return_f1=True)
    assert 0.0 <= float(hit) <= 1.0
    assert 0.0 <= float(f1) <= 1.0


def test_aggregate_horizon_metrics():
    rng = np.random.default_rng(11)
    true = normalize_xyz(rng.normal(size=(6, 25, 3)))
    pred = true.copy()
    agg = aggregate_horizon_metrics(
        pred,
        true,
        video_ids=["v1", "v1", "v1", "v2", "v2", "v2"],
        user_ids=["u1", "u1", "u2", "u1", "u2", "u2"],
    )
    arrays = agg["arrays"]
    summary = agg["summary"]
    assert arrays["horizons_sec"].shape == (25,)
    assert np.allclose(arrays["ortho_rad_mean"], 0.0, atol=1e-12)
    assert np.allclose(arrays["ortho_rad_video_macro"], 0.0, atol=1e-12)
    assert np.allclose(arrays["fov_iou_mean"], 1.0, atol=1e-12)
    assert np.allclose(arrays["tile_hit_mean"], 1.0, atol=1e-12)
    assert arrays["trace_ortho_rad_mean"].shape == (4, 25)
    assert summary["ortho_rad_5s"] == 0.0
    assert summary["fov_iou_5s"] == 1.0
