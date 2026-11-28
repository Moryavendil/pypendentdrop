from typing import Tuple, Union, Optional, Dict, Any, List
import numpy as np
from PIL import Image

from .. import error, warning, info, debug, trace

# Modes that numpy can read directly as a single-channel grayscale image (8-bit, 16-bit, 32-bit int or float)
_GRAYSCALE_MODES = ('L', 'I', 'I;16', 'I;16L', 'I;16B', 'I;16N', 'F')
# Multi-channel modes whose non-alpha channels can be averaged to get a grayscale image
_AVERAGEABLE_MODES = ('LA', 'RGB', 'RGBA')

def _to_grayscale_array(imagedata: Image.Image) -> np.ndarray:
    """Converts a PIL image to a 2D float array, keeping the original bit depth of grayscale images."""
    if imagedata.mode == '1': # binary image: use 0-255 instead of 0-1
        imagedata = imagedata.convert('L')
    elif imagedata.mode not in _GRAYSCALE_MODES + _AVERAGEABLE_MODES:
        # palette (P, PA), CMYK, YCbCr, ... : the raw values are not luminosities
        trace(f'import_image: converting image from mode {imagedata.mode} to RGBA')
        imagedata = imagedata.convert('RGBA')

    data = np.asarray(imagedata, dtype=float)
    if data.ndim > 2: # go to gray, ignoring the alpha (transparency) channel
        colour_channels = [i for i, band in enumerate(imagedata.getbands()) if band != 'A']
        data = np.mean(data[:, :, colour_channels], axis=2)
    return data

# import image and threshold
def import_image(file_path:Optional[str] = None) -> Tuple[bool, np.ndarray]:
    """Imports an image in grayscale.

    Tries to import the image at `file_path`.
    Returns True and the image in grayscale if the import succeeded.
    Returns False and a random 128 x 128 matrix with values 0-255 if the import failed.

    Colour images are converted to grayscale by averaging their colour channels (the alpha channel is ignored),
    and palette images are converted using their palette.
    Grayscale images keep their bit depth: values are in 0-255 for 8-bit images, 0-65535 for 16-bit images...

    Parameters
    ----------
    file_path : str
        The path to the file to open. Can be None.

    Returns
    -------
    success : bool
        Whether of not the image could be imported.

    data : ndarray
        The image in grayscale, as a 2D float array.

    """
    success = False
    data = None
    if file_path is None:
        debug('import_image: File path provided is None. Failing to import')
    else:
        try:
            with Image.open(file_path) as imagedata:
                trace(f'import_image: image mode is {imagedata.mode}')
                data = _to_grayscale_array(imagedata)
            success = True
        except Exception as e:
            warning(f'pypendentdrop.import_image: Could not import the image at path "{file_path}" ({type(e).__name__}: {e})')
    if not success:
        data = np.random.randint(0, 255, (128, 128)).astype(float)
    trace(f'import_image: Imported image {file_path} with success: {success}')
    return success, data
