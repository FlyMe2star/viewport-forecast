"""Unit tests for Stage S0 simple spherical viewport baselines."""

import numpy as np

from vpf.baselines import BASELINES, predict_linear_1step, predict_linear_ls, predict_static
from vpf.metrics import orthodromic_distance_rad
from vpf.protocol import normalize_xyz


def _great_circle_trajectory(p0: np.ndarray, axis: np.ndarray, omega: float, n_steps: int, dt: float = 0.2) -> np.ndarray:
    """Rodrigues rotation around unit `axis` orthogonal to `p0`."""
    p0 = normalize_xyz(p0)
    axis = normalize_xyz(axis - np.dot(axis, p0) * p0)
    tangent = np.cross(axis, p0)
    angles = np.arange(n_steps, dtype=np.float64) * (omega * dt)
    return np.cos(angles)[:, None] * p0[None, :] + np.sin(angles)[:, None] * tangent[None, :]


def test_predict_static_2d_and_3d():
    rng = np.random.default_rng(5)
    hist2d = normalize_xyz(rng.normal(size=(6, 3)))
    pred2d = predict_static(hist2d, horizon=25)
    assert pred2d.shape == (25, 3)
    assert np.allclose(pred2d, hist2d[-1][None, :], atol=1e-12)

    hist3d = normalize_xyz(rng.normal(size=(4, 6, 3)))
    pred3d = predict_static(hist3d, horizon=25)
    assert pred3d.shape == (4, 25, 3)
    assert np.allclose(pred3d, hist3d[:, -1:, :], atol=1e-12)


def test_linear_ls5_exact_geodesic_recovery():
    # Crossing theta=0/2pi seam and inclined plane near pole.
    cases = [
        (np.array([1.0, -0.2, 0.1]), np.array([0.0, 0.1, 1.0]), 0.35),
        (np.array([0.1, 0.2, 0.97]), np.array([1.0, -0.4, 0.0]), 0.25),
    ]
    for p0, axis, omega in cases:
        traj = _great_circle_trajectory(p0, axis, omega=omega, n_steps=31, dt=0.2)
        hist = traj[:6]
        future = traj[6:]
        pred = predict_linear_ls(hist, horizon=25, dt=0.2, k=5)
        err = orthodromic_distance_rad(pred, future)
        assert np.max(err) < 1e-12
        assert np.allclose(np.linalg.norm(pred, axis=1), 1.0, atol=1e-12)

    # Verify batch parity against single-sample outputs.
    batch_hist = np.stack([_great_circle_trajectory(p0, ax, om, 31)[:6] for p0, ax, om in cases], axis=0)
    batch_pred = BASELINES["linear_ls5"](batch_hist, 25, 0.2)
    assert batch_pred.shape == (2, 25, 3)
    for idx, (p0, ax, om) in enumerate(cases):
        traj = _great_circle_trajectory(p0, ax, om, 31)
        assert np.max(orthodromic_distance_rad(batch_pred[idx], traj[6:])) < 1e-12


def test_linear_edge_cases_and_noise_robustness():
    # Stationary history -> static output, finite unit vectors.
    stat_hist = np.tile(np.array([[0.0, 0.0, 1.0]]), (6, 1))
    pred_stat = predict_linear_ls(stat_hist, horizon=25, dt=0.2, k=5)
    assert np.all(np.isfinite(pred_stat))
    assert np.allclose(pred_stat, stat_hist[-1][None, :], atol=1e-12)

    # Near-antipodal jump in history -> safe fallback without NaN/Inf.
    jump_hist = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    pred_jump = predict_linear_ls(jump_hist, horizon=25, dt=0.2, k=5)
    assert np.all(np.isfinite(pred_jump))
    assert np.allclose(np.linalg.norm(pred_jump, axis=1), 1.0, atol=1e-12)

    # Smooth motion: both linear predictors beat static at h=1 (0.2s), and ls5 beats 1-step under jitter.
    rng = np.random.default_rng(42)
    clean = _great_circle_trajectory(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), omega=0.4, n_steps=31)
    noisy_hist = normalize_xyz(clean[:6] + rng.normal(scale=0.015, size=(6, 3)))
    future = clean[6:]

    err_static_h1 = float(orthodromic_distance_rad(predict_static(clean[:6], 25)[0], future[0]))
    err_ls5_h1 = float(orthodromic_distance_rad(predict_linear_ls(clean[:6], 25, 0.2, k=5)[0], future[0]))
    err_1step_h1 = float(orthodromic_distance_rad(predict_linear_1step(clean[:6], 25, 0.2)[0], future[0]))
    assert err_ls5_h1 < err_static_h1
    assert err_1step_h1 < err_static_h1

    err_ls5_5s = float(orthodromic_distance_rad(predict_linear_ls(noisy_hist, 25, 0.2, k=5)[-1], future[-1]))
    err_1step_5s = float(orthodromic_distance_rad(predict_linear_1step(noisy_hist, 25, 0.2)[-1], future[-1]))
    assert err_ls5_5s < err_1step_5s
