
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
    psf = get_psf(filter, fov_pixels=np.min(image_array2d.shape[-2:]), _remove_coronographic_mask=True) # in pixels
    image_array2d = crop_to(image_array2d, psf.shape) # crop to psf size
    
    # 2. Align PSF on image
    psf = align_image(psf, image_array2d)
    # 3. Fit scale factor
    flux = np.sum(image_array2d * psf) / np.sum(psf**2)
    
    return flux


# ---------------- #
# !-- Flux Map --! #
# ---------------- #

def get_flux(image_array2d: np.ndarray, filter:str, subpixel_n:int = 11, correct_for_aperture:bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Measures the flux at every pixel in the image, by convolving with a PSF, basically 
    doing a weighted average of the flux in the image, at each pixel position.

    Parameters
    ----------
    image_array2d : np.ndarray
        Residuals.
    filter : str
        Filter name.
    subpixel_n : int, optional
        Number of subpixel shifts to consider for each pixel. Must be odd. Default is 11 (0.1 pixel accuracy).
    correct_for_aperture : bool, optional
        Whether to correct for the aperture throughput. Default is True. If set to False,
        this function will basically return `convolve(residuals, kernel)`, which doesn't correspond
        to flux. Setting it to True is only correct if you otherwise correct for aperture throughput.
    
    Returns
    -------
    flux_map : np.ndarray
        2D array of flux values, in the same units as the input image.
    optimal_shifts : np.ndarray
        3D array of shape (H, W, 2), containing the optimal subpixel shifts for each pixel in the image, in units of pixels. The last dimension contains the (x, y) shifts.
    """
    # 1. Get the PSF
    psf = get_psf(filter, fov_pixels=183, _remove_coronographic_mask=True)
    psf /= psf.sum() # no choice but to do this due to how stpsf handles throughput when generating PSFs

    # 2. Get the kernel
    kernel = psf if not correct_for_aperture else get_corrected_kernel(psf, filter)
    kernel = kernel[::-1, ::-1] # shift it right away so that future convolutions are actually cross-correlations

    # 2. Define subpixel shifts
    assert subpixel_n > 0, "subpixel_n must be > 0"
    assert subpixel_n % 2 == 1, "subpixel_n must be odd, otherwise 'no shift' is not included in the shifts"
    if subpixel_n == 1:
        subpixel_shifts = np.array([0])
    else:
        subpixel_shifts = np.linspace(-0.5, 0.5, subpixel_n)
    # meshgrid
    subpixel_shifts_x, subpixel_shifts_y = np.meshgrid(subpixel_shifts, subpixel_shifts) # shape (subpixel_n, subpixel_n)
    subpixel_shifts = np.stack([subpixel_shifts_x.flatten(), subpixel_shifts_y.flatten()], axis=-1) # shape (subpixel_n**2, 2)

    # 3. Convolve with the image
    with Task("Computing flux map for different pixel shifts"):
        from scipy.signal import fftconvolve
        flux_maps = []
        for shift in ProgressBar(subpixel_shifts):
            shifted_kernel = shift_image(kernel, shift[0], shift[1], no_subpix=False)
            flux_maps.append(fftconvolve(image_array2d, shifted_kernel, mode='same')) # convolution flips the kernel, we actually want cross-correlation

    # 4. Find 'optimal shift' by looking for maximal flux
    flux_maps = np.stack(flux_maps, axis=0) # shape (subpixel_n**2, H, W)
    flux_map = np.max(flux_maps, axis=0) # shape (H, W)
    max_flux_indices = np.argmax(flux_maps, axis=0) # shape (H, W)
    optimal_shifts = subpixel_shifts[max_flux_indices] # shape (H, W, 2)
    
    return flux_map, optimal_shifts


def get_corrected_kernel(
    kernel: np.ndarray,
    filter: str
) -> np.ndarray:
    """
    Returns the kernel corrected for aperture throughput.
    """
    assert kernel.ndim == 2, f"Kernel must be 2D. Got {kernel.shape}"
    assert kernel.shape[0] % 2 == 1 and kernel.shape[1] % 2 == 1, f"Kernel must have odd dimensions. Got {kernel.shape}"
    psf_size = max(183, kernel.shape[0], kernel.shape[1])
    psf = get_psf(filter, fov_pixels=psf_size, _remove_coronographic_mask=True)
    psf = psf / np.sum(psf)
    psf = crop_to(psf, kernel)
    return kernel / np.sum(psf * kernel)

