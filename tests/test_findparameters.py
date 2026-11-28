import logging

import numpy as np
import pytest

import pypendentdrop as ppd

from conftest import make_synthetic_drop


class TestProfile:
    @pytest.mark.parametrize('tip_radius', [0.3, 0.6, 0.9])
    def test_nondimensional_profile(self, tip_radius):
        R, Z = ppd.compute_nondimensional_profile(tip_radius)
        assert R[0] == 0 and Z[0] == 0 # starts at the tip
        assert np.all(R[1:] > 0)
        assert np.all(np.diff(Z) >= 0) and Z[-1] > 0 # goes up monotonically
        # near the tip, the profile is a circle of radius tip_radius: R^2 + (Z - tip_radius)^2 = tip_radius^2
        near_tip = Z < 0.05 * tip_radius
        np.testing.assert_allclose(R[near_tip] ** 2 + (Z[near_tip] - tip_radius) ** 2, tip_radius ** 2,
                                   rtol=1e-2)

    def test_small_drop_is_spherical(self):
        """For a small Bond number (here 0.0025), gravity is negligible and the drop is nearly a sphere."""
        tip_radius = 0.05
        R, Z = ppd.compute_nondimensional_profile(tip_radius)
        np.testing.assert_allclose(np.hypot(R, Z - tip_radius), tip_radius, rtol=1e-2)

    def test_integrated_contour_placement(self):
        params = ppd.Parameters()
        params.set_px_density(50.)
        params.set_a_deg(0.)
        params.set_xy_px((120., 300.))
        params.set_r_mm(1.5)
        params.set_l_mm(2.5)
        x, y = ppd.integrated_contour(params)
        # the tip is the lowest point (largest y in image coordinates), the profile is symmetric around x_tip
        assert y.max() == pytest.approx(300.)
        assert x[np.argmax(y)] == pytest.approx(120.)
        np.testing.assert_allclose(x - 120., -(x - 120.)[::-1])

    def test_integrated_contour_rotation(self):
        params = ppd.Parameters()
        params.set_px_density(50.)
        params.set_xy_px((120., 300.))
        params.set_r_mm(1.5)
        params.set_l_mm(2.5)
        params.set_a_deg(0.)
        x0, y0 = ppd.integrated_contour(params)
        params.set_a_deg(10.)
        x1, y1 = ppd.integrated_contour(params)
        x_back, y_back = ppd.rotate_and_scale([x1, y1], angle=-np.deg2rad(10.), centre=(120., 300.))
        np.testing.assert_allclose(x_back, x0, atol=1e-9)
        np.testing.assert_allclose(y_back, y0, atol=1e-9)

    def test_gap_of_exact_profile_is_zero(self):
        params = ppd.Parameters()
        params.set_px_density(50.)
        params.set_a_deg(3.)
        params.set_xy_px((120., 300.))
        params.set_r_mm(1.5)
        params.set_l_mm(2.5)
        contour = ppd.integrated_contour(params)
        assert ppd.compute_gap_dimensionless(contour, params) == pytest.approx(0, abs=1e-8)
        # and moving the profile increases the gap
        params.set_x_px(122.)
        assert ppd.compute_gap_dimensionless(contour, params) > 1e-4


@pytest.mark.parametrize('px_per_mm, r0_mm, lcap_mm', [
    (57., 1.6, 2.7),  # water-like
    (80., 1.2, 2.0),  # liquids with a smaller capillary length (the initial guess is always 2.7 mm)
    (100., 0.9, 1.5), # (this one made the fit hang, drifting towards very small tip radii)
    (30., 3.6, 6.0),  # a liquid with a larger capillary length
    (57., 1.3, 2.7),  # a smaller drop
])
def test_recovers_known_parameters_of_synthetic_drop(px_per_mm, r0_mm, lcap_mm, caplog):
    image, (x_tip, y_tip) = make_synthetic_drop(px_per_mm=px_per_mm, r0_mm=r0_mm, lcap_mm=lcap_mm)
    threshold = ppd.auto_threshold(image)
    contour = ppd.detect_main_contour(image, threshold)

    estimated = ppd.estimate_parameters(image, contour, px_per_mm)
    # the coarse estimation takes the lowest point of the contour, anywhere on the nearly flat bottom of the drop
    assert estimated.get_x_px() == pytest.approx(x_tip, abs=0.1 * r0_mm * px_per_mm)
    assert estimated.get_y_px() == pytest.approx(y_tip, abs=1)
    assert estimated.get_r_mm() == pytest.approx(r0_mm, rel=0.15)
    assert estimated.get_a_deg() == pytest.approx(0, abs=1)

    with caplog.at_level(logging.WARNING, logger='pypendentdrop'):
        success, optimized = ppd.optimize_profile(contour, estimated)
    assert success
    assert 'far from the contour' not in caplog.text
    assert optimized.get_r_mm() == pytest.approx(r0_mm, rel=0.01)
    assert optimized.get_l_mm() == pytest.approx(lcap_mm, rel=0.01)
    assert optimized.get_x_px() == pytest.approx(x_tip, abs=0.5)
    assert optimized.get_y_px() == pytest.approx(y_tip, abs=0.5)
    assert optimized.get_a_deg() == pytest.approx(0, abs=0.2)
    # physical parameters are carried over from the initial guess
    assert optimized.get_px_density() == px_per_mm
    assert optimized.get_g() == estimated.get_g()
    assert optimized.get_d() == estimated.get_d()


@pytest.fixture(scope='module')
def synthetic():
    image, _ = make_synthetic_drop()
    contour = ppd.detect_main_contour(image, ppd.auto_threshold(image))
    return contour, ppd.estimate_parameters(image, contour, 57.)


@pytest.mark.parametrize('fixed', range(5))
def test_to_fit_keeps_fixed_parameter(synthetic, fixed):
    """Each entry of to_fit controls the parameter at the same position in get_fitparams."""
    contour, estimated = synthetic
    initial = estimated.get_fitparams()
    initial[fixed] *= 1.01 # move it a little away from the estimation, so that a fit would change it
    guess = ppd.Parameters()
    guess.set_px_density(estimated.get_px_density())
    guess.set_a_rad(initial[0]); guess.set_x_px(initial[1]); guess.set_y_px(initial[2])
    guess.set_r_px(initial[3]); guess.set_l_px(initial[4])

    to_fit = [True] * 5
    to_fit[fixed] = False
    success, optimized = ppd.optimize_profile(contour, guess, to_fit=to_fit)

    assert success
    final = optimized.get_fitparams()
    assert final[fixed] == pytest.approx(initial[fixed], rel=1e-9, abs=1e-12)
    for i in set(range(5)) - {fixed}:
        assert final[i] != initial[i]


def guess_from(estimated, r0_mm=None, lcap_mm=None):
    """A copy of the estimated parameters, with the given tip radius and/or capillary length."""
    guess = ppd.Parameters()
    guess.set_px_density(estimated.get_px_density())
    guess.set_a_rad(estimated.get_a_rad())
    guess.set_xy_px(estimated.get_xy_px())
    guess.set_r_mm(estimated.get_r_mm() if r0_mm is None else r0_mm)
    guess.set_l_mm(estimated.get_l_mm() if lcap_mm is None else lcap_mm)
    return guess


@pytest.mark.parametrize('lcap_mm_initial', [1.5, 4.0, 6.0, 10.0])
def test_fit_converges_from_a_distant_capillary_length(synthetic, lcap_mm_initial):
    """The fit used to drift towards infinite capillary lengths (and report success) when starting above ~4 mm."""
    contour, estimated = synthetic
    success, optimized = ppd.optimize_profile(contour, guess_from(estimated, lcap_mm=lcap_mm_initial))
    assert success
    assert optimized.get_l_mm() == pytest.approx(2.7, rel=0.01)
    assert optimized.get_r_mm() == pytest.approx(1.6, rel=0.01)


def test_fit_converges_from_a_small_tip_radius(synthetic):
    """The fit used to hang when starting from a too small tip radius."""
    contour, estimated = synthetic
    success, optimized = ppd.optimize_profile(contour, guess_from(estimated, r0_mm=0.6))
    assert success
    assert optimized.get_l_mm() == pytest.approx(2.7, rel=0.01)
    assert optimized.get_r_mm() == pytest.approx(1.6, rel=0.01)


def test_wrong_minimum_is_reported(synthetic, caplog):
    """From a very poor initial tip radius (5x too small), the fit may end in a wrong local minimum: it must say so."""
    contour, estimated = synthetic
    with caplog.at_level(logging.WARNING, logger='pypendentdrop'):
        success, optimized = ppd.optimize_profile(contour, guess_from(estimated, r0_mm=0.3))
    assert success
    fit_is_correct = optimized.get_l_mm() == pytest.approx(2.7, rel=0.01)
    warned = 'far from the contour' in caplog.text
    assert fit_is_correct != warned


@pytest.mark.parametrize('r0_mm, lcap_mm', [
    (0.05, 2.7),  # tip radius / capillary length below 0.05
    (0., 2.7),
    (1.6, 0.),
])
def test_unusable_initial_guess_fails(synthetic, r0_mm, lcap_mm, caplog):
    contour, estimated = synthetic
    guess = guess_from(estimated, r0_mm=r0_mm, lcap_mm=lcap_mm)
    with caplog.at_level(logging.WARNING, logger='pypendentdrop'):
        success, optimized = ppd.optimize_profile(contour, guess)
    assert not success
    assert optimized is guess
    assert 'initial guess cannot be used' in caplog.text


def test_incomplete_initial_guess_fails(synthetic):
    contour, estimated = synthetic
    guess = guess_from(estimated)
    guess.set_x_px(None)
    success, optimized = ppd.optimize_profile(contour, guess)
    assert not success
    assert optimized is guess


def test_large_gravity_angle_is_rejected(caplog):
    """The drop is assumed to be nearly vertical: a detected angle above 15 deg is reset to 0."""
    params = ppd.Parameters()
    params.set_px_density(57.)
    params.set_a_deg(25.)
    params.set_xy_px((200., 300.))
    params.set_r_mm(1.6)
    params.set_l_mm(2.7)
    contour = ppd.integrated_contour(params)
    with caplog.at_level(logging.WARNING, logger='pypendentdrop'):
        estimated = ppd.estimate_parameters(np.zeros((400, 400)), contour, 57.)
    assert estimated.get_a_deg() == 0
    assert 'put it back to 0 deg' in caplog.text


def test_optimization_failure_returns_initial_guess(synthetic):
    contour, estimated = synthetic
    success, optimized = ppd.optimize_profile(contour, estimated, maxiter=2)
    assert not success
    assert optimized is estimated
