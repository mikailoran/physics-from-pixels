import numpy as np
import pytest

from pfp.identify import fit_ballistic

P0 = np.array([0.0, 0.0, 1.0])
V0 = np.array([2.0, 0.3, 4.0])
A = np.array([0.0, 0.0, -9.81])
TIMES = np.arange(52) / 60.0


def parabola(t: np.ndarray, a: np.ndarray = A) -> np.ndarray:
    """Exact positions p0 + v0 t + a t^2 / 2 at times ``t``."""
    return P0 + V0 * t[:, None] + 0.5 * a * t[:, None] ** 2


def test_exact_samples_recover_the_motion() -> None:
    # SPEC 7.3: exact parabola samples give a within 1e-9 relative.
    fit = fit_ballistic(TIMES, parabola(TIMES))
    assert np.linalg.norm(fit.a - A) / np.linalg.norm(A) < 1e-9
    np.testing.assert_allclose(fit.p0, P0, atol=1e-10)
    np.testing.assert_allclose(fit.v0, V0, atol=1e-9)
    assert fit.g_est == pytest.approx(9.81, rel=1e-9)
    assert fit.angle_to_down_deg == pytest.approx(0.0, abs=1e-6)
    assert fit.residual_rms < 1e-12 and fit.n_points == 52


def test_angle_to_down_and_fitted_positions() -> None:
    tilted = np.array([9.81 * np.sin(np.radians(3.0)), 0.0, -9.81 * np.cos(np.radians(3.0))])
    fit = fit_ballistic(TIMES, parabola(TIMES, tilted))
    assert fit.angle_to_down_deg == pytest.approx(3.0, abs=1e-6)
    np.testing.assert_allclose(fit.position(TIMES[:3]), parabola(TIMES[:3], tilted), atol=1e-12)
    np.testing.assert_allclose(fit.position(0.0), [P0], atol=1e-12)


@pytest.mark.parametrize("sigma", [0.001, 0.004])
def test_noise_error_matches_least_squares_theory(sigma: float) -> None:
    # SPEC 7.3: with Gaussian noise, the spread of a matches sigma * sqrt((X^T X)^-1)_aa.
    design = np.column_stack([np.ones_like(TIMES), TIMES, 0.5 * TIMES**2])
    expected_std = sigma * np.sqrt(np.linalg.inv(design.T @ design)[2, 2])
    rng = np.random.default_rng(int(sigma * 1e6))
    exact = parabola(TIMES)
    errors = np.array(
        [
            fit_ballistic(TIMES, exact + rng.normal(0.0, sigma, exact.shape)).a - A
            for _ in range(2000)
        ]
    )
    assert np.abs(errors.mean(axis=0)).max() < 4 * expected_std / np.sqrt(2000)
    np.testing.assert_allclose(errors.std(axis=0), expected_std, rtol=0.06)


def test_missing_frames_are_skipped() -> None:
    points = parabola(TIMES)
    points[[3, 10, 11]] = np.nan
    fit = fit_ballistic(TIMES, points)
    assert fit.n_points == 49
    assert fit.g_est == pytest.approx(9.81, rel=1e-9)


def test_needs_three_distinct_times() -> None:
    points = parabola(TIMES)
    points[2:] = np.nan
    with pytest.raises(ValueError, match="3 distinct times, got 2"):
        fit_ballistic(TIMES, points)
    with pytest.raises(ValueError, match="3 distinct times, got 1"):
        fit_ballistic(np.zeros(5), parabola(np.zeros(5)))


def test_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="expected times"):
        fit_ballistic(TIMES, parabola(TIMES)[:-1])


def test_fit_vectors_are_read_only() -> None:
    fit = fit_ballistic(TIMES, parabola(TIMES))
    with pytest.raises(ValueError, match="read-only"):
        fit.a[2] = 0.0
