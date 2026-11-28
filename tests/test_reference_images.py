"""Regression tests on the experimental images in tests/testdata.

The expected values are the results of the current implementation (not independent measurements):
these tests detect unintended changes of the results.
"""
import pytest


def test_water_2(water_2):
    assert water_2.threshold == 117
    assert water_2.success
    p = water_2.optimized
    assert p.get_l_mm() == pytest.approx(2.690, rel=2e-3)
    assert p.get_r_mm() == pytest.approx(1.588, rel=2e-3)
    assert p.get_bond() == pytest.approx(0.348, rel=5e-3)
    assert p.get_a_deg() == pytest.approx(-0.08, abs=0.1)
    # water/air with the default delta rho = 1 kg/L and g = 9.81 m/s^2
    assert p.get_surface_tension_mN() == pytest.approx(70.96, rel=5e-3)


def test_water_2_rotated_matches_water_2(water_2, water_2_rotated):
    """The same drop, rotated by ~5 deg: the tilt is detected and the result is unchanged."""
    assert water_2_rotated.success
    rotated, upright = water_2_rotated.optimized, water_2.optimized
    assert rotated.get_a_deg() == pytest.approx(4.9, abs=0.2)
    assert rotated.get_a_deg() - upright.get_a_deg() == pytest.approx(5., abs=0.2)
    assert rotated.get_l_mm() == pytest.approx(upright.get_l_mm(), rel=5e-3)
    assert rotated.get_r_mm() == pytest.approx(upright.get_r_mm(), rel=5e-3)
    assert rotated.get_surface_tension_mN() == pytest.approx(upright.get_surface_tension_mN(), rel=1e-2)


def test_water_1(water_1):
    assert water_1.threshold == 109
    assert water_1.success
    p = water_1.optimized
    assert p.get_l_mm() == pytest.approx(2.478, rel=2e-3)
    assert p.get_r_mm() == pytest.approx(1.463, rel=2e-3)
    assert p.get_bond() == pytest.approx(0.348, rel=5e-3)
    assert p.get_a_deg() == pytest.approx(-0.28, abs=0.1)
    # 95 px/mm, with the default delta rho = 1 kg/L and g = 9.81 m/s^2
    assert p.get_surface_tension_mN() == pytest.approx(60.25, rel=5e-3)
