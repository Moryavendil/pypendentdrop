import numpy as np
import pytest
from PIL import Image

import pypendentdrop as ppd


@pytest.fixture
def image():
    """A 100 (height) x 200 (width) image."""
    return np.zeros((100, 200))


class TestFormatRoi:
    def test_none(self, image):
        assert ppd.format_roi(image, None) == [0, 0, None, None]
        assert ppd.format_roi(image, [None, None, None, None]) == [0, 0, None, None]

    def test_valid_roi_is_kept(self, image):
        assert ppd.format_roi(image, [10, 20, 150, 90]) == [10, 20, 150, 90]
        assert ppd.format_roi(image, [0, 0, 200, 100]) == [0, 0, 200, 100]

    @pytest.mark.parametrize('roi, expected', [
        ([-1, 20, 150, 90], [0, 20, 150, 90]),     # TLx < 0
        ([200, 20, None, 90], [0, 20, None, 90]),  # TLx >= width
        ([10, -5, 150, 90], [10, 0, 150, 90]),     # TLy < 0
        ([10, 100, 150, None], [10, 0, 150, None]),  # TLy >= height
        ([10, 20, 201, 90], [10, 20, None, 90]),   # BRx > width
        ([10, 20, 5, 90], [10, 20, None, 90]),     # BRx <= TLx
        ([10, 20, 150, 101], [10, 20, 150, None]), # BRy > height: BRx must be kept
        ([10, 20, 150, 15], [10, 20, 150, None]),  # BRy <= TLy: BRx must be kept
    ])
    def test_out_of_range_corners_are_reset(self, image, roi, expected):
        assert ppd.format_roi(image, roi) == expected


class TestThreshold:
    def test_otsu_bimodal(self):
        rng = np.random.default_rng(0)
        dark, bright = rng.normal(50, 5, 5000), rng.normal(200, 5, 5000)
        image = np.concatenate([dark, bright]).reshape(100, 100)
        # the threshold separates the two classes (pixels above the threshold are the bright ones),
        # to within the histogram resolution (bins of width 1 centred on integers)
        assert dark.max() - 0.5 <= ppd.threshold_otsu(image) < bright.min()

    @pytest.mark.parametrize('darkest', [0., 0.2, 0.33, 0.5, 0.67, 0.9])
    @pytest.mark.parametrize('brightest', [200., 200.2, 200.33, 200.5, 200.67, 200.9])
    def test_otsu_non_integer_extremes(self, darkest, brightest):
        """The extremes of the image need not be integers (colour images are averaged into thirds)."""
        image = np.ones((10, 10))
        image[5:] = 200.
        image[0, 0] = darkest
        image[9, 9] = brightest
        assert 0 <= ppd.threshold_otsu(image) < 200

    def test_auto_threshold_colour_image_with_fractional_maximum(self, tmp_path, water_2_image):
        """Averaging the R, G, B channels of a single pixel to 250.33 used to make the threshold jump to 250."""
        rgb = np.stack([water_2_image.astype(np.uint8)] * 3, axis=-1)
        rgb[0, 0] = (251, 250, 250)
        path = tmp_path / 'colour.png'
        Image.fromarray(rgb).save(path)
        success, image = ppd.import_image(str(path))
        assert success and image.max() == pytest.approx(250 + 1/3)
        assert ppd.auto_threshold(image) == ppd.auto_threshold(water_2_image)

    def test_otsu_uniform_image(self):
        assert ppd.threshold_otsu(np.full((10, 10), 42.)) == 42.

    def test_auto_threshold_without_roi(self, water_2_image):
        assert ppd.auto_threshold(water_2_image) == int(np.rint(ppd.threshold_otsu(water_2_image)))

    def test_auto_threshold_uses_the_roi_rows_and_columns(self):
        # Left part of the image (columns < 40) is bimodal 0/100, the right part is bimodal 150/250.
        image = np.zeros((60, 200))
        image[:, :40] = 0
        image[:30, :40] = 100
        image[:, 40:] = 150
        image[:30, 40:] = 250
        # The threshold separates the two gray levels inside the ROI (pixels above it are the bright ones).
        # A tall and narrow ROI on the left part: x in [0, 40), y in [0, 60)
        threshold = ppd.auto_threshold(image, roi=[0, 0, 40, 60])
        assert 0 <= threshold < 100
        # A wide ROI on the right part: x in [40, 200), y in [0, 60)
        threshold = ppd.auto_threshold(image, roi=[40, 0, 200, 60])
        assert 150 <= threshold < 250

    def test_auto_threshold_with_roi_on_real_image(self, water_2_image):
        tlx, tly, brx, bry = [10, 40, 300, 335]
        expected = int(np.rint(ppd.threshold_otsu(water_2_image[tly:bry, tlx:brx])))
        assert ppd.auto_threshold(water_2_image, roi=[tlx, tly, brx, bry]) == expected


class TestContour:
    @pytest.fixture
    def disk(self):
        """A bright disk of radius 20 px centred on (x=70, y=40) in a 100 x 150 image."""
        y, x = np.mgrid[0:100, 0:150]
        return 255. * ((x - 70) ** 2 + (y - 40) ** 2 < 20 ** 2)

    def test_main_contour_of_a_disk(self, disk):
        contour = ppd.detect_main_contour(disk, 127)
        assert contour.shape[0] == 2
        x, y = contour
        np.testing.assert_allclose([x.mean(), y.mean()], [70, 40], atol=0.5)
        np.testing.assert_allclose(np.hypot(x - 70, y - 40), 20, atol=1)

    def test_roi_offset(self, disk):
        """Contours found in a ROI are expressed in the coordinates of the full image."""
        contour = ppd.detect_main_contour(disk, 127, roi=[30, 10, 120, 80])
        np.testing.assert_allclose([contour[0].mean(), contour[1].mean()], [70, 40], atol=0.5)

    def test_main_contour_is_the_longest(self, disk):
        disk[80:85, 10:15] = 255 # a small square, far from the disk
        lines = ppd.detect_contourlines(disk, 127)
        assert len(lines) == 2
        contour = ppd.detect_main_contour(disk, 127)
        assert contour.shape[1] == max(len(line) for line in lines)
