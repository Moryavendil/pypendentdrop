import logging

import numpy as np
import pytest
from PIL import Image

import pypendentdrop as ppd

from conftest import TESTDATA


@pytest.fixture
def square():
    """A 50x50 8-bit image: black background with a 30x30 square of gray level 200."""
    data = np.zeros((50, 50), np.uint8)
    data[10:40, 10:40] = 200
    return data


def save(tmp_path, image, name):
    path = tmp_path / name
    image.save(path)
    return str(path)


@pytest.mark.parametrize('name', ['water_1.jpg', 'water_2.tif', 'water_2_rotated.tif'])
def test_import_test_images(name):
    success, data = ppd.import_image(str(TESTDATA / name))
    assert success
    assert data.ndim == 2
    assert data.dtype == float
    assert 0 <= data.min() < data.max() <= 255


@pytest.mark.parametrize('mode', ['L', 'RGB', 'RGBA', 'LA', 'P'])
def test_colour_modes_give_gray_levels(tmp_path, square, mode):
    if mode == 'P':
        # an adaptive palette: the pixel values are palette indices (0, 1...), not gray levels
        image = Image.fromarray(square).convert('RGB').convert('P', palette=Image.ADAPTIVE, colors=4)
        assert set(np.unique(np.asarray(image))) != {0, 200}
    else:
        image = Image.fromarray(square).convert(mode)
    path = save(tmp_path, image, f'square_{mode}.png')
    assert Image.open(path).mode == mode

    success, data = ppd.import_image(path)

    assert success
    assert data.shape == square.shape
    # gray levels are preserved: no palette indices (P) and no alpha channel averaged in (RGBA, LA)
    np.testing.assert_allclose(data, square, atol=1)


def test_rgb_is_averaged(tmp_path):
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 30, 60, 90
    success, data = ppd.import_image(save(tmp_path, Image.fromarray(rgb), 'rgb.png'))
    assert success
    np.testing.assert_allclose(data, 60)


def test_binary_image_uses_full_range(tmp_path, square):
    success, data = ppd.import_image(save(tmp_path, Image.fromarray(square > 100), 'binary.png'))
    assert success
    assert set(np.unique(data)) == {0., 255.}


def test_16bit_image_keeps_its_bit_depth(image_16bit_path):
    success, data = ppd.import_image(str(image_16bit_path))
    assert success
    assert data.dtype == float
    assert data.max() > 255 * 200 # not scaled down to 8 bits


def test_file_object(tmp_path, square):
    """The CLI passes an open file object (argparse.FileType) rather than a path."""
    path = save(tmp_path, Image.fromarray(square), 'square.png')
    with open(path, 'rb') as file:
        success, data = ppd.import_image(file)
        assert success
        np.testing.assert_allclose(data, square)
        # importing twice from the same file object works too
        success, _ = ppd.import_image(file)
        assert success


def test_missing_file_returns_placeholder_and_logs_reason(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='pypendentdrop'):
        success, data = ppd.import_image(str(tmp_path / 'does_not_exist.png'))
    assert not success
    assert data.shape == (128, 128)
    assert data.dtype == float
    assert 'FileNotFoundError' in caplog.text


def test_not_an_image(tmp_path, caplog):
    path = tmp_path / 'not_an_image.png'
    path.write_text('this is not an image')
    with caplog.at_level(logging.WARNING, logger='pypendentdrop'):
        success, _ = ppd.import_image(str(path))
    assert not success
    assert 'UnidentifiedImageError' in caplog.text


def test_none_path():
    success, data = ppd.import_image(None)
    assert not success
    assert data.shape == (128, 128)
