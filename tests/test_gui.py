"""Tests of the graphical interface, run headless (QT_QPA_PLATFORM=offscreen, see conftest.py).

They are skipped if pyqtgraph or a Qt binding is not installed.
"""
import numpy as np
import pytest

pytest.importorskip('pyqtgraph')
pytest.importorskip('pyqtgraph.Qt') # fails if no Qt binding is installed

import pypendentdrop as ppd

from conftest import TESTDATA


@pytest.fixture(scope='module')
def qapp():
    import pyqtgraph as pg
    return pg.mkQApp('PyPendentDrop tests')


@pytest.fixture
def window(qapp):
    from pypendentdrop.gui.mainwindow import ppd_mainwindow
    win = ppd_mainwindow()
    yield win
    win.close()
    win.deleteLater()


def load(window, path):
    window.imageFileLineEdit.setText(str(path))
    window.try_to_load_image()


@pytest.mark.parametrize('checkbox, index', [
    ('anglegCheckBox', 0), ('tipxCheckBox', 1), ('tipyCheckBox', 2), ('r0CheckBox', 3), ('caplengthCheckBox', 4),
])
def test_fit_checkboxes_follow_fitparams_order(window, checkbox, index):
    assert window.get_to_fit() == [True] * 5
    getattr(window, checkbox).setChecked(False)
    expected = [True] * 5
    expected[index] = False
    assert window.get_to_fit() == expected


def test_load_image(window):
    assert not window.analysisTabs.isTabEnabled(1)
    load(window, TESTDATA / 'water_2.tif')
    assert window.analysisTabs.isTabEnabled(1)
    assert window.displayStackedWidget.currentIndex() == 1


def test_load_missing_image(window, tmp_path):
    load(window, tmp_path / 'does_not_exist.png')
    assert not window.analysisTabs.isTabEnabled(1)
    assert window.displayStackedWidget.currentIndex() == 0


def test_auto_threshold_8bit(window):
    load(window, TESTDATA / 'water_2.tif')
    spinbox = window.customThresholdSpinBox
    assert (spinbox.minimum(), spinbox.maximum()) == (0, 255)
    iso = window.plotWidget.iso
    assert spinbox.value() == ppd.auto_threshold(iso.data, iso.roi)
    assert iso.level == spinbox.value()


def test_auto_threshold_16bit(window, image_16bit_path):
    load(window, image_16bit_path)
    spinbox = window.customThresholdSpinBox
    iso = window.plotWidget.iso
    assert spinbox.maximum() >= iso.data.max() > 255
    expected = ppd.auto_threshold(iso.data, iso.roi)
    assert expected > 255
    assert spinbox.value() == expected # not clipped to 255
    assert iso.level == expected


def test_pixel_spacing_and_density_are_synchronised(window):
    window.pixelSizeSpinbox.setValue(0.02)
    window.pixelSpacingChanged()
    assert window.pixelDensitySpinBox.value() == pytest.approx(50.)
    window.pixelDensitySpinBox.setValue(40.)
    window.pixelDensityChanged()
    assert window.pixelSizeSpinbox.value() == pytest.approx(0.025)


def prepare_measurement(window):
    load(window, TESTDATA / 'water_2.tif')
    window.pixelDensitySpinBox.setValue(57.)
    window.pixelDensityChanged()
    assert window.autoGuessPushButton.isEnabled()
    window.guessParameters()
    assert window.optimizePushButton.isEnabled()


def test_estimate_and_optimize(window):
    prepare_measurement(window)
    window.optimizeParameters()
    assert window.parameters.get_l_mm() == pytest.approx(2.69, rel=1e-2)
    assert window.gammaSpinBox.value() == pytest.approx(70.96, rel=1e-2)
    assert window.bondSpinBox.value() == pytest.approx(window.parameters.get_bond(), abs=1e-3)


@pytest.mark.parametrize('fixed, free', [('x', 'y'), ('y', 'x')])
def test_unticked_tip_coordinate_is_not_fitted(window, fixed, free):
    prepare_measurement(window)
    getattr(window, f'tip{fixed}CheckBox').setChecked(False)
    before = {'x': window.parameters.get_x_px(), 'y': window.parameters.get_y_px()}

    window.optimizeParameters()

    after = {'x': window.parameters.get_x_px(), 'y': window.parameters.get_y_px()}
    assert after[fixed] == before[fixed]
    assert after[free] != before[free]
