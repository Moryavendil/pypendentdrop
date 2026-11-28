import warnings

import numpy as np
import pytest

import pypendentdrop as ppd


@pytest.fixture
def params():
    p = ppd.Parameters()
    p.set_px_density(50.)
    p.set_a_deg(2.)
    p.set_xy_px((100., 200.))
    p.set_r_mm(1.5)
    p.set_l_mm(2.5)
    return p


def test_defaults():
    p = ppd.Parameters()
    assert p.get_g() == 9.81
    assert p.get_d() == 1.00
    assert p.get_px_density() is None
    assert p.get_fitparams() == [None] * 5


def test_unit_conversions(params):
    assert params.get_r_px() == pytest.approx(75.)
    assert params.get_l_px() == pytest.approx(125.)
    assert params.get_r_mm() == pytest.approx(1.5)
    assert params.get_tipradius_mm() == pytest.approx(1.5)
    assert params.get_caplength_mm() == pytest.approx(2.5)
    assert params.get_a_rad() == pytest.approx(np.deg2rad(2.))
    assert params.get_angleofgravity_deg() == pytest.approx(2.)


def test_pixel_spacing():
    p = ppd.Parameters()
    p.set_px_spacing(0.02)
    assert p.get_px_density() == pytest.approx(50.)
    assert p.get_px_spacing() == pytest.approx(0.02)
    p.set_px_spacing(0)
    assert p.get_px_density() is None


def test_fitparams_order(params):
    """optimize_profile relies on this order for its to_fit argument (and the GUI and CLI build to_fit with it)."""
    a, x, y, r, l = params.get_fitparams()
    assert (a, x, y, r, l) == (params.get_a_rad(), 100., 200., params.get_r_px(), params.get_l_px())


def test_bond_and_surface_tension(params):
    assert params.get_bond() == pytest.approx((1.5 / 2.5) ** 2)
    assert params.get_dimensionlessTipRadius() == pytest.approx(1.5 / 2.5)
    # gamma = delta_rho * g * lcap^2 : 1000 kg/m^3 * 9.81 m/s^2 * (2.5e-3 m)^2 = 61.3 mN/m
    assert params.get_surface_tension_mN() == pytest.approx(9.81 * 2.5 ** 2)
    params.set_densitycontrast(0.8)
    params.set_gravityacc(9.78)
    assert params.get_surface_tension_mN() == pytest.approx(0.8 * 9.78 * 2.5 ** 2)


def test_length_in_mm_needs_pixel_density():
    p = ppd.Parameters()
    for setter in [p.set_r_mm, p.set_tipradius_mm, p.set_l_mm, p.set_caplength_mm]:
        with pytest.warns(UserWarning, match='pixel density is not set'):
            setter(1.5)
    assert p.get_r_px() is None
    assert p.get_l_px() is None


def test_setting_none_in_mm_does_not_warn():
    p = ppd.Parameters()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        p.set_r_mm(None)
        p.set_l_mm(None)


def test_zero_pixel_density_is_unset(params):
    params.set_px_density(0)
    assert params.get_r_mm() is None
    assert params.get_l_mm() is None
    assert params.get_surface_tension_mN() is None
    assert not params.can_estimate()
    assert not params.can_optimize()


def test_copy(params):
    params.set_gravityacc(9.78)
    params.set_densitycontrast(0.8)
    clone = params.copy()
    assert clone is not params
    assert type(clone) is ppd.Parameters
    assert clone.get_fitparams() == params.get_fitparams()
    assert (clone.get_px_density(), clone.get_g(), clone.get_d()) == (50., 9.78, 0.8)
    assert clone.get_surface_tension_mN() == params.get_surface_tension_mN()


def test_copy_is_independent(params):
    clone = params.copy()
    clone.set_x_px(0.)
    clone.set_r_mm(2.)
    clone.set_px_density(10.)
    clone.set_g(1.)
    assert params.get_x_px() == 100.
    assert params.get_r_mm() == pytest.approx(1.5)
    assert params.get_px_density() == 50.
    assert params.get_g() == 9.81
    # and the other way around
    params.set_a_deg(-3.)
    assert clone.get_a_deg() == pytest.approx(2.)


def test_copy_of_empty_parameters():
    clone = ppd.Parameters().copy()
    assert clone.get_fitparams() == [None] * 5
    assert clone.get_px_density() is None
    assert (clone.get_g(), clone.get_d()) == (9.81, 1.00)


def test_can_estimate_and_optimize(params):
    assert params.can_estimate()
    assert params.can_optimize()
    assert not ppd.Parameters().can_optimize()
