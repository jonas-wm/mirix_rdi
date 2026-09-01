
from oakley import *
from .fft_utils import align_image, find_star_position, shift_image, crop_to
from .psf_utils import get_psf
import numpy as np



# ------------------- #
# !-- Single Flux --! # 
# ------------------- #

def measure_flux(image_array2d:np.ndarray, filter:str, center:bool = True) -> float:
    """
    Measures the flux in a given image for a given filter. Should not be used with the coronograph.
    The background should already be subtracted.
    
    Parameters
    ----------
    image_array2d : np.ndarray
        2D image array containing the source. In units of flux/pixel.
    filter : str
        Filter name.
    center : bool, optional
        Whether to center the star before measuring flux, by default True. If False, the flux of the center of the image is measured.
    
    Returns
    -------
    float
        Measured flux. In the same units as the input image.
    """
    if center:
        # 0. Find star position
        x, y = find_star_position(image_array2d, centered=True, pixel2arcsec=1)
        image_array2d = shift_image(image_array2d, -x, -y, no_subpix=True) # we rool the image to put star at center approximately.
    # 1. Get the PSF
    psf = get_psf(filter, fov_pixels=np.min(image_array2d.shape[-2:]), _remove_coronagraphic_mask=True) # in pixels
    image_array2d = crop_to(image_array2d, psf.shape) # crop to psf size
    
    # 2. Align PSF on image
    psf = align_image(psf, image_array2d)
    # 3. Fit scale factor
    flux = np.sum(image_array2d * psf) / np.sum(psf**2)
    
    return flux

