
from oakley import *
from .fft_utils import align_image, find_star_position, shift_image, crop_to
from .psf_utils import get_psf
import numpy as np
from scipy.signal import fftconvolve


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


def measure_flux_at(
    image_array2d:np.ndarray, filter:str, mask: np.ndarray = None, n_subpix:int = 3
) -> float:
    """
    Measures the flux on the whole image by cross correlation with the PSF.
    Takes the maximum flux value in the specified mask.
    Should not be used with the coronograph. The background should already be subtracted.

    Parameters
    ----------
    image_array2d : np.ndarray
        2D image array containing the source.
    filter : str
        Filter name. Used to generate the PSF.
    mask : np.ndarray, optional
        2D boolean array of the same shape as image_array2d. True values indicate where to measure the flux. If None, the whole image is used.
        The maximum flux value in the mask is returned. By default None.
    n_subpix : int, optional
        The correlation is done `n_subpix` times with subpixel shifts to improve accuracy. By default 3.
    
    Returns
    -------
    float
        Measured flux. In the same units as the input image.

    Notes
    -----
    The difference with `measure_flux` is that here we do not fit for the position
    of the star on the detector, but rather measure the flux at all positions and return the maximum value.
    This function should be faster but might be slightly less accurate.
    """
    # 1. Get the PSF
    fov_pixels = np.min(image_array2d.shape[-2:])
    fov_pixels -= fov_pixels % 2 + 1 # make sure it's odd
    psf = get_psf(filter, fov_pixels=fov_pixels, _remove_coronagraphic_mask=True) # in pixels

    # 2. Define subpixel shifts
    shifts = np.linspace(-0.5, 0.5, n_subpix)

    # 3. Cross correlate with PSF
    flux_map = np.zeros_like(image_array2d)
    for dx in shifts:
        for dy in shifts:
            shifted_psf = shift_image(psf[::-1, ::-1], dx, dy, no_subpix=True)
            cc_map = fftconvolve(image_array2d, shifted_psf, mode='same')
            flux_map = np.maximum(flux_map, cc_map)
    norm = np.sum(psf**2)
    flux_map /= norm

    # 4. Apply mask if provided
    if mask is not None:
        flux_map = np.where(mask, flux_map, -np.inf)

    # 5. Return the maximum flux value
    return np.max(flux_map)
