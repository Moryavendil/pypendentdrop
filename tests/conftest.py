import logging
import os
from pathlib import Path

# Headless defaults, set before matplotlib or Qt can be imported by a test
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PIL import Image, ImageDraw

import pypendentdrop as ppd

TESTDATA = Path(__file__).parent / 'testdata'

# Reference experimental images: (file name, pixel density in px/mm, ROI)
WATER_1 = ('water_1.jpg', 95.0, None)
WATER_2 = ('water_2.tif', 57.0, [10, 40, 300, 335])
WATER_2_ROTATED = ('water_2_rotated.tif', 57.0, None)


class DropAnalysis:
    """The result of running the whole pipeline on an image."""
    def __init__(self, image, px_per_mm, roi=None):
        self.image = image
        self.px_per_mm = px_per_mm
        self.roi = roi
        self.threshold = ppd.auto_threshold(image, roi=roi)
        self.contour = ppd.detect_main_contour(image, self.threshold, roi=roi)
        self.estimated = ppd.estimate_parameters(image, self.contour, px_per_mm)
        self.success, self.optimized = ppd.optimize_profile(self.contour, self.estimated)


def analyse_file(name, px_per_mm, roi):
    success, image = ppd.import_image(str(TESTDATA / name))
    assert success, f'could not import {name}'
    return DropAnalysis(image, px_per_mm, roi)


def make_synthetic_drop(px_per_mm=57.0, r0_mm=1.6, lcap_mm=2.7, needle_px=30, margin_px=30, oversample=4,
                        dark=20, bright=230):
    """Renders an anti-aliased image of a dark pendent drop with known parameters on a bright background.

    The drop hangs from a vertical needle reaching the top of the image, with gravity pointing down.
    Returns the image (2D float array) and the tip position (x, y) in px.
    """
    params = ppd.Parameters()
    params.set_px_density(px_per_mm)
    params.set_a_rad(0.)
    params.set_xy_px((0., 0.))
    params.set_r_mm(r0_mm)
    params.set_l_mm(lcap_mm)
    x, y = ppd.integrated_contour(params) # tip at (0, 0), the drop extends towards negative y

    width = int(np.ceil(2 * (np.abs(x).max() + margin_px)))
    height = int(np.ceil(-y.min() + needle_px + margin_px))
    x_tip, y_tip = width / 2, height - margin_px

    polygon = [(x_tip + x[0], 0.)] + list(zip(x_tip + x, y_tip + y)) + [(x_tip + x[-1], 0.)]
    # pixel i covers [i - 1/2, i + 1/2]: map the coordinates to the oversampled canvas accordingly
    polygon = [((u + .5) * oversample - .5, (v + .5) * oversample - .5) for u, v in polygon]
    canvas = Image.new('L', (width * oversample, height * oversample), bright)
    ImageDraw.Draw(canvas).polygon(polygon, fill=dark)
    image = np.asarray(canvas.resize((width, height), Image.BOX), dtype=float)
    return image, (x_tip, y_tip)


@pytest.fixture(autouse=True)
def reset_logging():
    """Undoes logfacility.set_verbose (called by the CLI) after each test, so that tests do not depend on each other."""
    yield
    from pypendentdrop import logfacility
    if getattr(logfacility, '_console_handler', None) is not None:
        ppd.logger.removeHandler(logfacility._console_handler)
        logfacility._console_handler = None
    ppd.logger.setLevel(logging.NOTSET)


@pytest.fixture(scope='session')
def water_1():
    return analyse_file(*WATER_1)

@pytest.fixture(scope='session')
def water_2():
    return analyse_file(*WATER_2)

@pytest.fixture(scope='session')
def water_2_rotated():
    return analyse_file(*WATER_2_ROTATED)

@pytest.fixture(scope='session')
def water_2_image():
    success, image = ppd.import_image(str(TESTDATA / WATER_2[0]))
    assert success
    return image

@pytest.fixture
def image_16bit_path(tmp_path):
    """water_2.tif converted to a 16-bit grayscale PNG (values multiplied by 257)."""
    data = np.asarray(Image.open(TESTDATA / WATER_2[0])).astype(np.uint16) * 257
    path = tmp_path / 'water_2_16bit.png'
    Image.fromarray(data).save(path)
    assert Image.open(path).mode == 'I;16'
    return path
